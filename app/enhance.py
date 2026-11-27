# -*- coding: utf-8 -*-
"""模型推理层：画面 4 倍增强 + 文字检测 / 增强 / 柔和融合。

只做像素运算，不读写 KFX、不管界面。约定见 ``docs/模块契约.md`` 第 5 节：

- 输入必须是**原始页图**（不是缩略图、不是已增强图）。
- 画面：整页 [0,1] → MangaJaNai 4 倍（配置指定的分块与上下文），每个完整横带
  统一水平 Lanczos，拼成中间图后统一纵向 Lanczos。禁止独立缩放每个网络块。
- 文字：从**原图**裁框（不从画面增强结果裁），保持原方向（竖排中文绝不旋转），
  短边 64、双线性、[-1,1] 归一化，TextBSR 4 倍，映射到最终 2 倍尺度，
  外缘高斯羽化后贴回，避免矩形白块与硬缝。
- 阈值全部来自 :mod:`app.config`（唯一真值来源），本模块不定义第二套阈值。
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageDraw, ImageChops, ImageOps

from . import config as app_config
from . import imageutils, paths

# ---------------------------------------------------------------- 固定常量

#: 两个网络的固定放大倍数（MangaJaNai 与 TextBSR 都是 x4 结构）
ART_SCALE = 4
TEXT_SCALE = 4

#: 检测模型固定的推理参数。这是已认可样书配方的一部分，改动会改变检出框集合，
#: 因此不放进 EnhanceConfig，也不允许调用方随手改。
DET_LIMIT_SIDE_LEN = app_config.DET_MIN_SIDE
DET_LIMIT_TYPE = "min"
DET_INTRA_THREADS = 4
DET_INTER_THREADS = 1

#: 显存不足重试时的分块下限；再小就没有上下文可用了
MIN_TILE = 64

#: 日志回调类型：接收一行中文文本
Log = Callable[[str], None]

#: 分块推理的返回值类型
Tiled = TypeVar("Tiled")


# ---------------------------------------------------------------- 配置与结果


@dataclass(frozen=True)
class EnhanceConfig(app_config.EnhanceConfig):
    """增强参数。

    字段与默认值全部继承 :class:`app.config.EnhanceConfig`，也就是
    ``app.config.DEFAULT_ENHANCE`` 的同一份定义——这里不会出现第二套阈值来源。
    ``EnhanceConfig()`` 与 ``DEFAULT_ENHANCE`` 等价，``signature()`` 仍由父类提供，
    缓存键不受本模块影响。
    """


#: 默认配置（与 app.config.DEFAULT_ENHANCE 等价）
DEFAULT_CONFIG = EnhanceConfig()


def make_config(**overrides: Any) -> EnhanceConfig:
    """在默认配置上覆盖若干字段，字段名写错会立刻报错。"""
    return replace(DEFAULT_CONFIG, **overrides)


@dataclass
class EnhanceResult:
    """单页增强结果。"""

    #: 增强后的页面（无彩色页为 ``L``，彩色页为 ``RGB``）
    image: Image.Image
    #: 被文字增强覆盖的**原图**坐标框 ``[x0, y0, x1, y1]``，按检测顺序
    regions: list[list[int]]
    #: 原页是否无彩色（决定输出灰度）
    mono: bool
    #: 检测候选框总数（含未被采纳的）
    text_boxes: int
    #: 分段耗时（秒）：art / detect / text
    timings: dict[str, float]
    #: 运行期实际情况（实际分块、设备、是否因显存缩块等），供日志与缓存观测
    notes: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- 内部工具


def _as_rgb(page: Image.Image) -> Image.Image:
    """统一成 RGB，避免 L / P / RGBA 页在张量转换时维度不一致。"""
    if not isinstance(page, Image.Image):
        raise TypeError("enhance() 需要 PIL.Image.Image 形式的原始页图")
    result = imageutils.flatten_alpha(page)
    return result if result.mode == "RGB" else result.convert("RGB")


def _is_mono(rgb: np.ndarray) -> bool:
    """按 app.config.MONO_CHANNEL_TOLERANCE 判断是否无彩色页。"""
    tol = float(app_config.MONO_CHANNEL_TOLERANCE)
    red = rgb[:, :, 0].astype(np.int16)
    green = rgb[:, :, 1].astype(np.int16)
    blue = rgb[:, :, 2].astype(np.int16)
    return bool(np.max(np.abs(red - green)) <= tol and np.max(np.abs(green - blue)) <= tol)


def _is_oom(exc: BaseException) -> bool:
    """判断是否显存不足（torch 有时把 CUDA OOM 包成普通 RuntimeError）。"""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _art_to_uint8(pred: torch.Tensor) -> np.ndarray:
    """画面网络输出 → uint8 RGB 图块（先转 FP32 再四舍五入，保证 BF16 下量化无偏差）。"""
    clipped = pred[0].float().clamp_(0, 1)
    return clipped.mul_(255).round_().byte().permute(1, 2, 0).cpu().numpy()


def _text_to_uint8(pred: torch.Tensor) -> np.ndarray:
    """文字网络输出（[-1,1] 之外的浮点）→ ``*0.5+0.5`` 后量化到 uint8。"""
    values = pred[0].permute(1, 2, 0).float().cpu().numpy()
    return np.uint8(np.clip(values * 0.5 + 0.5, 0, 1) * 255 + 0.5)


def _text_batch_to_uint8(pred: torch.Tensor) -> np.ndarray:
    """批版本：``(N,C,H,W)`` → ``(N,H,W,3)`` uint8，量化口径与单张完全一致。"""
    values = pred.permute(0, 2, 3, 1).float().cpu().numpy()
    return np.uint8(np.clip(values * 0.5 + 0.5, 0, 1) * 255 + 0.5)


# ---------------------------------------------------------------- 主体


class Enhancer:
    """画面 + 文字增强器。

    用法::

        with Enhancer(cfg, log=print) as enhancer:
            result = enhancer.enhance(page_image)

    模型只在 ``__init__`` 里加载一次，``enhance()`` 可反复调用。
    """

    def __init__(
        self, cfg: app_config.EnhanceConfig | None = None, log: Log | None = None, cancel=None
    ) -> None:
        self._cancel = cancel
        self._check_cancel()
        #: 接受 app.config.EnhanceConfig 本身，也接受本模块的 EnhanceConfig 子类
        self.cfg: app_config.EnhanceConfig = DEFAULT_CONFIG if cfg is None else cfg
        self._log: Log = log if log is not None else print
        self._device: str = self._pick_device()
        self._configure_cuda_budget()
        #: 只有 CUDA 才用 FP16/BF16；CPU 上半精度既慢又不准
        self._half: bool = bool(self.cfg.fp16) and self._device == "cuda"
        self._art_bf16: bool = (
            bool(getattr(self.cfg, "art_bf16", False))
            and self._device == "cuda"
            and not self._half
            and self._bf16_supported()
        )
        self._text_bf16: bool = (
            bool(getattr(self.cfg, "text_bf16", False))
            and self._device == "cuda"
            and self._bf16_supported()
        )
        self._text_native_bf16: bool = False
        if self._device == "cpu":
            # 与基线一致：CPU 上 4 线程性价比最好
            torch.set_num_threads(4)
        self._art_tile: int = int(getattr(self.cfg, "art_tile", app_config.ART_TILE) or app_config.ART_TILE)
        self._art_pad: int = int(app_config.ART_PAD)
        self._text_tile: int = int(self.cfg.text_tile)
        self._text_pad: int = int(self.cfg.text_pad)
        self._det_has_scores: bool = True
        self._art: Any = None
        self._text: Any = None
        self._det: Any = None
        self._load_models()
        art_prec = "FP16" if self._half else ("BF16" if self._art_bf16 else "FP32")
        self._log(
            f"图像增强设备：{self._device}（{art_prec}）；"
            f"文字检测：PP-OCRv4（仅检测）；输出尺寸：原图 {self.cfg.output_scale:g} 倍"
        )

    # ------------------------------------------------------------ 生命周期

    def _check_cancel(self):
        callback = getattr(self, "_cancel", None)
        if callback is not None:
            callback()

    def __enter__(self) -> "Enhancer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """释放模型与显存。可重复调用。"""
        self._art = None
        self._text = None
        self._det = None
        self._free_cuda()

    @property
    def device(self) -> str:
        """实际使用的设备（``cuda`` 或 ``cpu``）。"""
        return self._device

    # ------------------------------------------------------------ 模型

    def _load_models(self) -> None:
        self._art = None if self.cfg.source_art else self._load_art_model()
        self._check_cancel()
        self._text = self._load_text_model() if self.cfg.text_enable else None
        self._check_cancel()
        # 关掉文字增强时不必白占 67 MB 和一次检测器初始化
        if self.cfg.text_enable:
            self._det = self._build_detector()

    @staticmethod
    def _model_file(name: str) -> Path:
        path = paths.MODELS / name
        if not path.is_file():
            raise RuntimeError(f"找不到模型文件：{path}；请检查 runtime\\models 是否完整")
        return path

    def _load_art_model(self) -> Any:
        try:
            from spandrel import ModelLoader
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "缺少 spandrel（应在 runtime\\deps\\spandrel），无法加载画面增强模型"
            ) from exc
        model_name = str(getattr(self.cfg, "art_model", "") or app_config.ART_MODEL_FILE)
        path = self._model_file(model_name)
        try:
            model = ModelLoader().load_from_file(str(path)).to(self._device).eval()
        except (RuntimeError, OSError, ValueError) as exc:
            raise RuntimeError(f"加载画面增强模型失败：{path}；{exc}") from exc
        if self._half:
            model = model.half()
        elif self._art_bf16:
            inner = getattr(model, "model", None)
            if inner is not None and hasattr(inner, "to"):
                inner.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
            else:
                model = model.to(dtype=torch.bfloat16)
        return model

    def _load_text_model(self) -> Any:
        try:
            import textbsr_arch
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "缺少 textbsr_arch（应在 runtime\\textbsr_arch.py），无法加载文字增强模型"
            ) from exc
        path = self._model_file(app_config.TEXT_MODEL_FILE)
        network = textbsr_arch.RRDBNet()
        try:
            state = torch.load(str(path), map_location="cpu", weights_only=True)
            network.load_state_dict(state["params_ema"], strict=True)
        except (KeyError, RuntimeError, OSError) as exc:
            raise RuntimeError(f"加载文字增强模型失败：{path}；{exc}") from exc
        # 支持 BF16 的显卡直接转原生 BF16 + NHWC（零误差提速约 26%）；否则保持 FP32
        if self._text_bf16:
            self._text_native_bf16 = True
            return network.to(
                device=self._device, dtype=torch.bfloat16, memory_format=torch.channels_last
            ).eval()
        self._text_native_bf16 = False
        return network.to(self._device).eval()

    def _build_detector(self) -> Any:
        try:
            import rapidocr_onnxruntime
            import yaml
            from rapidocr_onnxruntime.ch_ppocr_det import TextDetector
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "缺少 rapidocr_onnxruntime 或 PyYAML（应在 runtime\\deps），无法做文字检测"
            ) from exc
        package = Path(rapidocr_onnxruntime.__file__).resolve().parent
        config_path = package / "config.yaml"
        if config_path.is_file():
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            det_cfg = dict(raw.get("Det") or {})
        else:
            self._log(f"未找到检测配置 {config_path}，改用内置默认阈值")
            det_cfg = {
                "thresh": 0.3,
                "box_thresh": 0.5,
                "max_candidates": 1000,
                "unclip_ratio": 1.6,
                "use_dilation": True,
                "score_mode": "fast",
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
            }
        det_cfg.update(
            model_path=str(self._det_model_path(package)),
            intra_op_num_threads=DET_INTRA_THREADS,
            inter_op_num_threads=DET_INTER_THREADS,
            limit_side_len=DET_LIMIT_SIDE_LEN,
            limit_type=DET_LIMIT_TYPE,
            use_cuda=False,  # 检测模型很小，放 CPU 不抢显存，也与基线一致
        )
        for key in ("use_dml",):
            det_cfg.pop(key, None)
        detector = TextDetector(det_cfg)
        self._det_has_scores = all(
            hasattr(detector, name) for name in ("infer", "get_preprocess", "postprocess_op")
        )
        if not self._det_has_scores:
            self._log("当前 rapidocr 没有暴露置信度接口，det_score_min 不生效（统一按 1.0 计）")
        return detector

    def _det_model_path(self, package: Path) -> Path:
        """检测模型优先用 runtime\\models，缺了就退回 rapidocr 自带副本。"""
        primary = paths.MODELS / app_config.DET_MODEL_FILE
        if primary.is_file():
            return primary
        bundled = package / "models" / app_config.DET_MODEL_FILE
        if bundled.is_file():
            self._log(
                f"runtime\\models 缺少检测模型 {app_config.DET_MODEL_FILE}，"
                f"临时使用 rapidocr 自带副本：{bundled}"
            )
            return bundled
        raise RuntimeError(
            f"找不到文字检测模型 {app_config.DET_MODEL_FILE}："
            f"既不在 {paths.MODELS}，也不在 {package / 'models'}"
        )

    def _pick_device(self) -> str:
        want = str(self.cfg.device or "auto").strip().lower()
        if want not in ("auto", "cuda", "cpu"):
            self._log(f"设备设置「{want}」无法识别，按 auto 处理")
            want = "auto"
        available = False
        reason = "torch.cuda.is_available() 返回 False"
        try:
            available = torch.cuda.is_available()
        except (RuntimeError, OSError, AssertionError) as exc:
            reason = f"初始化 CUDA 失败：{exc}"
            available = False
        if want == "cuda" and not available:
            raise RuntimeError(f"已指定 CUDA，但 CUDA 不可用：{reason}")
        if want == "cuda":
            return "cuda"
        if want == "cpu":
            if available:
                self._log("按配置强制使用 CPU（CUDA 可用但未启用）")
            return "cpu"
        if available:
            return "cuda"
        self._log(f"未检测到可用 CUDA（{reason}），使用 CPU 处理；CPU 会慢很多")
        return "cpu"

    @staticmethod
    def _bf16_supported() -> bool:
        try:
            checker = getattr(torch.cuda, "is_bf16_supported", None)
            return bool(checker()) if callable(checker) else False
        except (RuntimeError, AssertionError):
            return False

    def _free_cuda(self) -> None:
        if self._device == "cuda":
            torch.cuda.empty_cache()

    def _configure_cuda_budget(self) -> None:
        """限制本工作进程的 PyTorch 显存池，给驱动和其他程序留余量。"""
        if self._device != "cuda":
            return
        fraction = float(app_config.CUDA_MEMORY_FRACTION)
        if not 0.05 <= fraction <= 1.0:
            raise RuntimeError(f"CUDA_MEMORY_FRACTION 必须在 0.05—1.0 之间，当前为 {fraction}")
        try:
            torch.cuda.set_per_process_memory_fraction(fraction, device=0)
            total = int(torch.cuda.get_device_properties(0).total_memory)
            self._log(f"显存保护：本工具最多使用 {fraction:.0%}（约 {total * fraction / 1024**3:.1f} GiB）")
        except (RuntimeError, AssertionError) as exc:
            raise RuntimeError(f"无法设置显存保护上限：{exc}") from exc

    # ------------------------------------------------------------ 分块推理
    def _tiled(
        self,
        model: Any,
        data: torch.Tensor,
        tile: int,
        pad: int,
        scale: int,
        convert: Callable[[torch.Tensor], np.ndarray],
    ) -> np.ndarray:
        """带上下文的分块推理，返回整张 ``scale`` 倍结果（uint8 RGB）。

        每块上下左右各多吃 ``pad`` 像素再送进网络：网络看到的边缘不再是硬切的，
        相当于给了它一点邻居信息，接缝处的亮度台阶才会消掉。多吃的部分算完就丢掉，
        只写回实算区——把上下文也写回去、和邻居按距离平均的版本实测更差。
        """
        height, width = int(data.shape[-2]), int(data.shape[-1])
        out = np.zeros((height * scale, width * scale, 3), dtype=np.uint8)
        for top in range(0, height, tile):
            for left in range(0, width, tile):
                bottom = min(top + tile, height)
                right = min(left + tile, width)
                y0 = max(0, top - pad)
                x0 = max(0, left - pad)
                y1 = min(height, bottom + pad)
                x1 = min(width, right + pad)
                # 只把实算区写回去：上下文只用来让网络「看得到」邻居，
                # 不参与混合——实测把上下文也写回去、与邻居按距离平均，接缝反而更脏
                # （pad=32 平均差 0.12 → 0.30），因为相邻块给出的第二份估计本身就缺上下文。
                self._check_cancel()
                pred = model(data[:, :, y0:y1, x0:x1])
                self._check_cancel()
                block = convert(pred)[
                    (top - y0) * scale : (bottom - y0) * scale,
                    (left - x0) * scale : (right - x0) * scale,
                ]
                out[top * scale : bottom * scale, left * scale : right * scale] = block
        return out

    def _tiled_batch(
        self,
        model: Any,
        data: torch.Tensor,
        tile: int,
        pad: int,
        scale: int,
        convert: Callable[[torch.Tensor], np.ndarray],
    ) -> np.ndarray:
        """``_tiled`` 的批版本：N 张同尺寸图一次前向，返回 ``(N, H*scale, W*scale, 3)``。

        同尺寸的文字条带合成一批后只调一次网络，省掉每块一次的内核启动与
        主机/显存往返；扩大批次可能产生浮点微差，因此保留已验证的批次上限策略。
        """
        count = int(data.shape[0])
        height, width = int(data.shape[-2]), int(data.shape[-1])
        out = np.zeros((count, height * scale, width * scale, 3), dtype=np.uint8)
        for top in range(0, height, tile):
            for left in range(0, width, tile):
                bottom = min(top + tile, height)
                right = min(left + tile, width)
                y0 = max(0, top - pad)
                x0 = max(0, left - pad)
                y1 = min(height, bottom + pad)
                x1 = min(width, right + pad)
                self._check_cancel()
                pred = model(data[:, :, y0:y1, x0:x1])
                self._check_cancel()
                block = convert(pred)[
                    :,
                    (top - y0) * scale : (bottom - y0) * scale,
                    (left - x0) * scale : (right - x0) * scale,
                ]
                out[:, top * scale : bottom * scale, left * scale : right * scale, :] = block
        return out

    def _with_oom_retry(
        self, run: Callable[[int], Tiled], tile: int, label: str
    ) -> tuple[Tiled, int]:
        """跑一次分块推理；显存不足时把分块减半重试一次，并回报实际分块。"""
        while True:
            self._check_cancel()
            try:
                return run(tile), tile
            except Exception as exc:
                self._check_cancel()
                if not _is_oom(exc) or tile <= MIN_TILE:
                    raise
                tile = max(MIN_TILE, tile // 2)
                self._log(f"{label}显存不足，缩至 {tile} 重试")
                self._free_cuda()

    @torch.inference_mode()
    def _art_tiled_resize(self, data: torch.Tensor, tile: int, target: tuple[int, int]) -> Image.Image:
        """完整横带水平滤波，再全局纵向滤波，避免整页四倍 RGB 的双份缓冲。

        保持旧版分块前向的输入、顺序及量化方式。Pillow RGB Lanczos 先水平再纵向；
        横带覆盖整行，水平滤波没有块边界，纵向滤波只在整张中间图上进行。
        """
        height, width = int(data.shape[-2]), int(data.shape[-1])
        scale = ART_SCALE
        # 整页可一次前向且输出正是 4 倍原尺寸时直接出图，免去中间横带分配与拷贝
        if tile >= width and tile >= height and target == (width * scale, height * scale):
            self._check_cancel()
            pred = self._art(data)
            self._check_cancel()
            converted = _art_to_uint8(pred)
            del pred
            return Image.fromarray(converted)
        intermediate = Image.new("RGB", (target[0], height * scale))
        try:
            for top in range(0, height, tile):
                self._check_cancel()
                bottom = min(top + tile, height)
                band = np.zeros(((bottom - top) * scale, width * scale, 3), dtype=np.uint8)
                try:
                    for left in range(0, width, tile):
                        right = min(left + tile, width)
                        y0, y1 = max(0, top - self._art_pad), min(height, bottom + self._art_pad)
                        x0, x1 = max(0, left - self._art_pad), min(width, right + self._art_pad)
                        self._check_cancel()
                        pred = self._art(data[:, :, y0:y1, x0:x1])
                        self._check_cancel()
                        converted = _art_to_uint8(pred)
                        band[:, left * scale:right * scale] = converted[
                            (top - y0) * scale:(bottom - y0) * scale,
                            (left - x0) * scale:(right - x0) * scale,
                        ]
                        del pred, converted
                    with Image.fromarray(band) as row:
                        if target[0] == row.width:
                            intermediate.paste(row, (0, top * scale))
                        else:
                            with row.resize((target[0], row.height), Image.Resampling.LANCZOS) as shrunk:
                                intermediate.paste(shrunk, (0, top * scale))
                finally:
                    del band
            self._check_cancel()
            if intermediate.size == target:
                result, intermediate = intermediate, None
                return result
            result = intermediate.resize(target, Image.Resampling.LANCZOS)
            try:
                self._check_cancel()
            except BaseException:
                result.close()
                raise
            return result
        finally:
            if intermediate is not None:
                intermediate.close()

    @torch.inference_mode()
    def _art_upscale(self, rgb: Image.Image) -> tuple[Image.Image, int]:
        """画面：4 倍增强，完整横带水平滤波后整页纵向缩到 OUTPUT_SCALE 倍。"""
        if self.cfg.source_art:
            target = tuple(max(1, round(side * self.cfg.output_scale)) for side in rgb.size)
            unsharp = ImageFilter.UnsharpMask(
                radius=float(app_config.SOURCE_ART_UNSHARP_RADIUS),
                percent=int(app_config.SOURCE_ART_UNSHARP_PERCENT),
                threshold=int(app_config.SOURCE_ART_UNSHARP_THRESHOLD),
            )
            clamp = int(app_config.SOURCE_ART_CLAMP_SIZE)
            with rgb.filter(unsharp) as sharpened:
                with rgb.filter(ImageFilter.MinFilter(clamp)) as low, rgb.filter(ImageFilter.MaxFilter(clamp)) as high:
                    with ImageChops.lighter(sharpened, low) as raised, ImageChops.darker(raised, high) as bounded:
                        resized = bounded.resize(target, Image.Resampling.LANCZOS)
                        if resized.mode == "L":
                            with resized:
                                return resized.convert("RGB"), self._art_tile
                        return resized, self._art_tile
        channels = np.asarray(rgb).transpose(2, 0, 1)
        array = np.empty(channels.shape, dtype=np.float32)
        np.divide(channels, np.float32(255), out=array)
        data = torch.from_numpy(array).unsqueeze(0).to(self._device, non_blocking=True)
        del channels, array
        if self._half:
            data = data.half()
        elif getattr(self, "_art_bf16", False):
            data = data.to(dtype=torch.bfloat16, memory_format=torch.channels_last)

        width, height = rgb.size
        target = (
            max(1, round(width * self.cfg.output_scale)),
            max(1, round(height * self.cfg.output_scale)),
        )
        image, used_tile = self._with_oom_retry(
            lambda tile: self._art_tiled_resize(data, tile, target), self._art_tile, "画面增强"
        )
        self._art_tile = used_tile
        return image, used_tile

    @torch.inference_mode()
    def _text_strip(self, crop: Image.Image, tile: int) -> Image.Image:
        """文字：短边归一化条带 → 4 倍 → 回到条带 4 倍尺寸（调用方再缩到目标尺度）。"""
        strip_size = self._strip_size(crop)
        strip = crop.resize(strip_size, Image.Resampling.BILINEAR)
        array = np.asarray(strip, dtype=np.float32) / 127.5 - 1
        data = torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0).to(self._device)
        out = self._tiled(self._text, data, tile, self._text_pad, TEXT_SCALE, _text_to_uint8)
        return Image.fromarray(out)

    def _text_patch(
        self, crop: Image.Image, scale_x: float, scale_y: float
    ) -> tuple[Image.Image, int]:
        """裁框增强后的贴片，尺寸已经对齐到最终输出尺度。"""
        target = (
            max(1, round(crop.width * scale_x)),
            max(1, round(crop.height * scale_y)),
        )
        strip, used_tile = self._with_oom_retry(
            lambda tile: self._text_strip(crop, tile), self._text_tile, "文字增强"
        )
        return strip.resize(target, Image.Resampling.LANCZOS), used_tile

    def _strip_size(self, crop: Image.Image) -> tuple[int, int]:
        """条带尺寸：短边默认 ``text_short_side``；启用大字保护时不把宽框预先缩小。"""
        width, height = crop.size
        short = int(self.cfg.text_short_side)
        if getattr(self.cfg, "preserve_large_text", False):
            short = min(int(app_config.TEXT_MAX_SHORT_SIDE), max(short, min(width, height)))
        if height > width:
            return (short, max(1, round(height * short / width)))
        return (max(1, round(width * short / height)), short)

    def _bucket_size(self, strip_size: tuple[int, int]) -> tuple[int, int]:
        """按分桶步长向上对齐长边，把近似尺寸的对白条带合进同一批次。"""
        bucket = int(getattr(self.cfg, "text_bucket_step", 0) or 0)
        if bucket <= 0:
            return strip_size
        sw, sh = strip_size
        vert = sh > sw
        short_s, long_s = (sw, sh) if vert else (sh, sw)
        step = bucket if long_s <= 256 else bucket * 2
        b_long = ((long_s + step - 1) // step) * step
        return (short_s, b_long) if vert else (b_long, short_s)

    @torch.inference_mode()
    def _text_strips_same_size(self, crops: list[Image.Image], tile: int) -> list[Image.Image]:
        """同尺寸条带一批算完（一张条带都比 tile 小，通常只前向一次）。"""
        size = self._strip_size(crops[0])
        strips = [crop.resize(size, Image.Resampling.BILINEAR) for crop in crops]
        arrays = [
            (np.asarray(strip, dtype=np.float32) / 127.5 - 1).transpose(2, 0, 1)
            for strip in strips
        ]
        data = torch.from_numpy(np.stack(arrays)).to(self._device)
        out = self._tiled_batch(self._text, data, tile, self._text_pad, TEXT_SCALE, _text_batch_to_uint8)
        return [Image.fromarray(out[index]) for index in range(out.shape[0])]

    @torch.inference_mode()
    def _text_strips_bucket_forward(
        self,
        crops: list[Image.Image],
        strip_sizes: list[tuple[int, int]],
        bucket_size: tuple[int, int],
        tile: int,
    ) -> list[Image.Image]:
        """将同桶对白条带用镜像（越界时退回边缘）补齐到统一尺寸后合批前向，再裁回原尺寸。"""
        bw, bh = bucket_size
        arrays = []
        for crop, (sw, sh) in zip(crops, strip_sizes):
            strip = crop.resize((sw, sh), Image.Resampling.BILINEAR)
            arr = np.asarray(strip, dtype=np.float32) / 127.5 - 1.0
            pw, ph = bw - sw, bh - sh
            if pw > 0 or ph > 0:
                pad_mode = "reflect" if (pw < sw and ph < sh) else "edge"
                arr = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode=pad_mode)
            arrays.append(arr.transpose(2, 0, 1))
        if getattr(self, "_text_native_bf16", False):
            data = torch.from_numpy(np.stack(arrays)).to(
                device=self._device,
                dtype=torch.bfloat16,
                memory_format=torch.channels_last,
                non_blocking=True,
            )
            out = self._tiled_batch(self._text, data, tile, self._text_pad, TEXT_SCALE, _text_batch_to_uint8)
        else:
            data = torch.from_numpy(np.stack(arrays)).to(self._device, non_blocking=True)
            if getattr(self, "_text_bf16", False):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = self._tiled_batch(self._text, data, tile, self._text_pad, TEXT_SCALE, _text_batch_to_uint8)
            else:
                out = self._tiled_batch(self._text, data, tile, self._text_pad, TEXT_SCALE, _text_batch_to_uint8)
        result: list[Image.Image] = []
        for index, (sw, sh) in enumerate(strip_sizes):
            cropped = out[index, : sh * TEXT_SCALE, : sw * TEXT_SCALE, :]
            result.append(Image.fromarray(cropped))
        return result

    def _text_bucket_batch_size(self, bucket_size: tuple[int, int]) -> int:
        bw, bh = bucket_size
        output_bytes = bw * bh * TEXT_SCALE * TEXT_SCALE * 3
        return max(
            1,
            min(
                int(app_config.TEXT_MAX_BATCH),
                int(getattr(self, "_text_batch_limit", app_config.TEXT_MAX_BATCH)),
                max(1, int(app_config.TEXT_BATCH_OUTPUT_BYTES) // output_bytes),
            ),
        )

    def _text_strips_bucketed(
        self,
        crops: list[Image.Image],
        strip_sizes: list[tuple[int, int]],
        bucket_size: tuple[int, int],
        tile: int,
    ) -> tuple[list[Image.Image], int]:
        self._check_cancel()
        if not crops:
            return [], tile
        limit = min(self._text_bucket_batch_size(bucket_size), getattr(self, "_text_batch_limit", len(crops)))
        if len(crops) > limit:
            result: list[Image.Image] = []
            for start in range(0, len(crops), limit):
                part, tile = self._text_strips_bucketed(
                    crops[start : start + limit],
                    strip_sizes[start : start + limit],
                    bucket_size,
                    tile,
                )
                result.extend(part)
            return result, tile
        try:
            patches, used = self._with_oom_retry(
                lambda t: self._text_strips_bucket_forward(crops, strip_sizes, bucket_size, t),
                tile,
                "文字增强",
            )
            self._text_tile = used
            return patches, used
        except Exception as exc:
            self._check_cancel()
            if not _is_oom(exc):
                raise
            if len(crops) == 1:
                patch, used = self._with_oom_retry(
                    lambda t: self._text_strips_bucket_forward(crops, strip_sizes, strip_sizes[0], t),
                    tile,
                    "文字增强",
                )
                self._text_tile = used
                return patch, used
            self._text_batch_limit = max(1, len(crops) // 2)
            return self._text_strips_bucketed(crops, strip_sizes, bucket_size, tile)

    def _feather_mask(self, size, blur_radius: float | None = None):
        width, height = size
        radius = float(self.cfg.feather_px) if blur_radius is None else float(blur_radius)
        pad = max(4, int(round(radius * 3)) + 2)
        padded = Image.new("L", (width + pad * 2, height + pad * 2), 0)
        padded.paste(Image.new("L", size, 255), (pad, pad))
        return padded.filter(ImageFilter.GaussianBlur(radius)).crop((pad, pad, width + pad, height + pad))

    def _compose_mask(
        self,
        crop_rgb: Image.Image,
        row: dict[str, Any],
        patch_size: tuple[int, int],
        scale_x: float,
        scale_y: float,
    ) -> Image.Image:
        """构建文字贴回遮罩：支持尺度自适应羽化与形态学闭运算白底/白描边内域保护。"""
        feather_scale = bool(getattr(self.cfg, "feather_scale", False))
        morph_close = bool(getattr(self.cfg, "morph_close_halo", False))
        x0, y0 = int(row["box"][0]), int(row["box"][1])
        scale = min(scale_x, scale_y)

        if not feather_scale and not morph_close:
            mask = self._feather_mask(patch_size)
            if row.get("polygon"):
                region_mask = Image.new("L", patch_size, 0)
                points = [((px - x0) * scale_x, (py - y0) * scale_y) for px, py in row["polygon"]]
                ImageDraw.Draw(region_mask).polygon(points, fill=255)
                region_mask = region_mask.filter(ImageFilter.MaxFilter(13))
                mask = ImageChops.multiply(mask, region_mask)
            return mask

        pw, ph = patch_size
        blur_r = max(1.0, float(self.cfg.feather_px) * (scale if feather_scale else 1.0))
        pad = max(4, int(round(blur_r * 3)) + 4)
        padded = Image.new("L", (pw + pad * 2, ph + pad * 2), 0)
        if row.get("polygon"):
            pts = [((px - x0) * scale_x + pad, (py - y0) * scale_y + pad) for px, py in row["polygon"]]
            poly_im = Image.new("L", (pw + pad * 2, ph + pad * 2), 0)
            ImageDraw.Draw(poly_im).polygon(pts, fill=255)
            dil = max(3, int(round(3 * scale)) | 1)
            poly_im = poly_im.filter(ImageFilter.MaxFilter(dil))
            box_im = Image.new("L", (pw + pad * 2, ph + pad * 2), 0)
            box_im.paste(255, (pad, pad, pad + pw, pad + ph))
            padded = ImageChops.multiply(poly_im, box_im)
        else:
            padded.paste(255, (pad, pad, pad + pw, pad + ph))
        geom_mask = padded.filter(ImageFilter.GaussianBlur(blur_r)).crop((pad, pad, pad + pw, pad + ph))

        if not morph_close:
            return geom_mask

        gray_1x = np.asarray(crop_rgb.convert("L"), dtype=np.uint8)
        if float((gray_1x > int(self.cfg.det_white_level)).mean()) >= 0.78:
            return geom_mask

        import cv2

        white_bin = (gray_1x >= int(app_config.MORPH_CLOSE_WHITE_LEVEL)).astype(np.uint8) * 255
        ksize = max(3, int(app_config.MORPH_CLOSE_KERNEL) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        closed = cv2.morphologyEx(white_bin, cv2.MORPH_CLOSE, kern)
        halo_mask = Image.fromarray(closed, mode="L").resize((pw, ph), Image.Resampling.BILINEAR)
        halo_mask = halo_mask.filter(ImageFilter.GaussianBlur(max(1.0, 0.85 * scale)))
        return ImageChops.multiply(geom_mask, halo_mask)

    def _text_batch_size(self, crop):
        width, height = self._strip_size(crop)
        output_bytes = width * height * TEXT_SCALE * TEXT_SCALE * 3
        return max(1, min(int(app_config.TEXT_MAX_BATCH),
                          int(getattr(self, "_text_batch_limit", app_config.TEXT_MAX_BATCH)),
                          max(1, int(app_config.TEXT_BATCH_OUTPUT_BYTES) // output_bytes)))

    def _text_strips(self, crops, tile):
        self._check_cancel()
        if not crops:
            return [], tile
        limit = min(self._text_batch_size(crops[0]), getattr(self, "_text_batch_limit", len(crops)))
        if len(crops) > limit:
            result = []
            for start in range(0, len(crops), limit):
                part, tile = self._text_strips(crops[start:start+limit], tile)
                result.extend(part)
            return result, tile
        try:
            patches, used = self._with_oom_retry(lambda t: self._text_strips_same_size(crops,t), tile, "文字增强")
            self._text_tile = used
            self._text_batch_limit = min(limit, len(crops))
            return patches, used
        except Exception as exc:
            self._check_cancel()
            if not _is_oom(exc):
                raise
            if len(crops) == 1:
                patch, used = self._with_oom_retry(lambda t: self._text_strip(crops[0],t),tile,"文字增强")
                self._text_tile = used
                return [patch], used
            self._text_batch_limit = max(1,len(crops)//2)
            return self._text_strips(crops,tile)

    # ------------------------------------------------------------ 检测

    def _ensure_detector(self) -> Any:
        if self._det is None:
            self._det = self._build_detector()
        return self._det

    @staticmethod
    def _split_hollow_mask(sub_mask: np.ndarray, depth: int = 0) -> list[tuple[int, int, np.ndarray]]:
        """递归沿低占空比谷底切分连体 L/U 形多列文字连通域（如错位气泡或浅色水印搭桥）。"""
        import cv2

        height, width = sub_mask.shape
        area = float(np.count_nonzero(sub_mask))
        if area < 16:
            return []
        fill = area / max(1.0, float(height * width))
        if depth >= 4 or fill >= 0.50 or (width < 42 and height < 42):
            return [(0, 0, sub_mask)]

        best_axis = -1
        best_pos = -1
        best_ratio = 1.0

        if height >= 60:
            margin_y = max(12, height // 6)
            row_occ = (sub_mask[margin_y : height - margin_y] > 0).mean(axis=1)
            if len(row_occ) > 0:
                idx = int(np.argmin(row_occ))
                val = float(row_occ[idx])
                if val < 0.28 and val < best_ratio:
                    best_ratio, best_axis, best_pos = val, 0, margin_y + idx

        if width >= 48:
            margin_x = max(10, width // 6)
            col_occ = (sub_mask[:, margin_x : width - margin_x] > 0).mean(axis=0)
            if len(col_occ) > 0:
                idx = int(np.argmin(col_occ))
                val = float(col_occ[idx])
                if val < 0.28 and val < best_ratio:
                    best_ratio, best_axis, best_pos = val, 1, margin_x + idx

        if best_axis == -1:
            return [(0, 0, sub_mask)]

        parts = (
            [(0, 0, sub_mask[:best_pos, :]), (0, best_pos, sub_mask[best_pos:, :])]
            if best_axis == 0
            else [(0, 0, sub_mask[:, :best_pos]), (best_pos, 0, sub_mask[:, best_pos:])]
        )
        pieces: list[tuple[int, int, np.ndarray]] = []
        for ox, oy, part in parts:
            cnt_res = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = cnt_res[0] if len(cnt_res) == 2 else cnt_res[1]
            for cnt in cnts:
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                if cw < 4 or ch < 4:
                    continue
                cmask = np.zeros((ch, cw), dtype=np.uint8)
                c_local = cnt.copy()
                c_local[:, 0, 0] -= cx
                c_local[:, 0, 1] -= cy
                cv2.drawContours(cmask, [c_local], -1, 255, -1)
                for sx, sy, sm in Enhancer._split_hollow_mask(cmask, depth + 1):
                    pieces.append((ox + cx + sx, oy + cy + sy, sm))
        return pieces

    def _detect_raw(self, rgb: Image.Image) -> list[tuple[np.ndarray, float]]:
        """跑检测网络，返回 ``(顺时针四点框, 置信度)``，顺序与检测器输出一致。"""
        imageutils.check_enhance_size(rgb.size, text_enable=True)
        detector = self._ensure_detector()
        bgr = np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])
        height, width = bgr.shape[:2]
        if not self._det_has_scores:
            boxes, _ = detector(bgr)
            result: list[tuple[np.ndarray, float]] = []
            for box in [] if boxes is None else boxes:
                result.append((np.asarray(box, dtype=np.float32), 1.0))
            return result
        preprocess = detector.get_preprocess(max(height, width))
        prepared = preprocess(bgr)
        if prepared is None:
            return []
        preds = detector.infer(prepared)[0]
        score_mode = str(getattr(self.cfg, "det_score_mode", "fast") or "fast")
        split_hollow = bool(getattr(self.cfg, "det_split_hollow", False))
        if score_mode == "fast" and not split_hollow:
            boxes, scores = detector.postprocess_op(preds, (height, width))
            result = []
            for box, score in zip(boxes, scores):
                polygon = detector.order_points_clockwise(np.asarray(box))
                polygon = detector.clip_det_res(polygon, height, width)
                rect_w = int(np.linalg.norm(polygon[0] - polygon[1]))
                rect_h = int(np.linalg.norm(polygon[0] - polygon[3]))
                if rect_w <= 3 or rect_h <= 3:
                    # 与 rapidocr 自己的几何过滤同口径，保证候选框次序与基线逐条对齐
                    continue
                result.append((polygon, float(score)))
            return result

        import cv2
        from rapidocr_onnxruntime.ch_ppocr_det.utils import DBPostProcess

        prob = preds[0, 0]
        ph, pw = prob.shape
        base_post = detector.postprocess_op
        thresh = float(getattr(base_post, "thresh", 0.3))
        box_thresh = float(getattr(base_post, "box_thresh", 0.5))
        base_unclip = float(getattr(base_post, "unclip_ratio", 1.6))
        max_cands = int(getattr(base_post, "max_candidates", 1000))
        use_dil = getattr(base_post, "dilation_kernel", None) is not None

        post = DBPostProcess(
            thresh=thresh,
            box_thresh=box_thresh,
            max_candidates=max_cands,
            unclip_ratio=base_unclip,
            use_dilation=use_dil,
            score_mode=score_mode,
        )
        seg = (prob > thresh).astype(np.uint8)
        mask = cv2.dilate(seg, np.ones((2, 2), dtype=np.uint8)) if use_dil else seg
        cnt_res = cv2.findContours(mask * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = cnt_res[0] if len(cnt_res) == 2 else cnt_res[1]

        raw_candidates: list[tuple[np.ndarray, float]] = []

        def emit_cnt(cnt: np.ndarray) -> None:
            points, sside = post.get_mini_boxes(cnt)
            if sside < post.min_size:
                return
            score = post.box_score_slow(prob, cnt) if score_mode == "slow" else post.box_score_fast(prob, points.reshape(-1, 2))
            if score < post.box_thresh:
                return
            cnt_area = max(1.0, float(cv2.contourArea(cnt)))
            rect_area = max(1.0, float(cv2.contourArea(np.asarray(points, dtype=np.float32))))
            post.unclip_ratio = max(0.6, base_unclip * min(1.0, (cnt_area / rect_area) * 1.25)) if split_hollow else base_unclip
            box = post.unclip(points)
            box, sside = post.get_mini_boxes(box)
            if sside < post.min_size + 2:
                return
            box[:, 0] = np.clip(np.round(box[:, 0] / pw * width), 0, width)
            box[:, 1] = np.clip(np.round(box[:, 1] / ph * height), 0, height)
            poly = detector.order_points_clockwise(box.astype(np.float32))
            poly = detector.clip_det_res(poly, height, width)
            rw = int(np.linalg.norm(poly[0] - poly[1]))
            rh = int(np.linalg.norm(poly[0] - poly[3]))
            if rw > 3 and rh > 3:
                raw_candidates.append((poly, float(score)))

        for cnt in contours[:max_cands]:
            if split_hollow:
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                carea = float(cv2.contourArea(cnt))
                if (cw >= 48 or ch >= 60) and carea / max(1.0, float(cw * ch)) < 0.50:
                    cmask = np.zeros((ch, cw), dtype=np.uint8)
                    c_local = cnt.copy()
                    c_local[:, 0, 0] -= cx
                    c_local[:, 0, 1] -= cy
                    cv2.drawContours(cmask, [c_local], -1, 255, -1)
                    pieces = self._split_hollow_mask(cmask)
                    if len(pieces) > 1:
                        for px, py, pm in pieces:
                            p_res = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            pcnts = p_res[0] if len(p_res) == 2 else p_res[1]
                            for pc in pcnts:
                                pc[:, 0, 0] += cx + px
                                pc[:, 0, 1] += cy + py
                                emit_cnt(pc)
                        continue
            emit_cnt(cnt)

        if not split_hollow:
            return raw_candidates

        kept: list[tuple[np.ndarray, float]] = []
        ordered = sorted(
            raw_candidates,
            key=lambda item: float(
                (item[0][:, 0].max() - item[0][:, 0].min()) * (item[0][:, 1].max() - item[0][:, 1].min())
            ),
            reverse=True,
        )
        for poly, sc in ordered:
            ax0, ay0 = poly.min(axis=0)
            ax1, ay1 = poly.max(axis=0)
            a_area = max(1.0, float((ax1 - ax0) * (ay1 - ay0)))
            inside = False
            for kpoly, _ in kept:
                kx0, ky0 = kpoly.min(axis=0)
                kx1, ky1 = kpoly.max(axis=0)
                ix = max(0.0, min(ax1, kx1) - max(ax0, kx0))
                iy = max(0.0, min(ay1, ky1) - max(ay0, ky0))
                if (ix * iy) / a_area > 0.80:
                    inside = True
                    break
            if not inside:
                kept.append((poly, sc))
        return kept

    def _candidates(self, rgb: Image.Image) -> list[dict[str, Any]]:
        """检测 + 全部筛选指标。``enhance()`` 与 ``analyze_boxes()`` 共用这条路径。"""
        width, height = rgb.size
        cfg = self.cfg
        rows: list[dict[str, Any]] = []
        for polygon, score in self._detect_raw(rgb):
            det_x0, det_y0 = (int(v) for v in np.floor(polygon.min(axis=0)))
            det_x1, det_y1 = (int(v) for v in np.ceil(polygon.max(axis=0)))
            box_w = det_x1 - det_x0
            box_h = det_y1 - det_y0
            short = min(box_w, box_h)
            long = max(box_w, box_h)
            aspect = (long / short) if short > 0 else math.inf

            x0 = max(0, det_x0 - int(cfg.pad_left))
            y0 = max(0, det_y0 - int(cfg.pad_top))
            x1 = min(width, det_x1 + int(cfg.pad_right))
            y1 = min(height, det_y1 + int(cfg.pad_bottom))

            reason = ""
            white = 0.0
            dark = 0.0
            inverted = False
            if short <= 0:
                reason = "退化框（宽或高为 0）"
            elif short < cfg.det_min_short:
                reason = f"短边 {short} < {cfg.det_min_short}"
            elif long < cfg.det_min_long:
                reason = f"长边 {long} < {cfg.det_min_long}"
            elif aspect > cfg.det_max_aspect:
                reason = f"长宽比 {aspect:.1f} > {cfg.det_max_aspect}"
            elif score < cfg.det_score_min:
                reason = f"置信度 {score:.3f} < {cfg.det_score_min}"
            else:
                # 白/黑占比只对几何通过的框有意义，省掉无关裁切
                p90 = 255.0
                p90_min = int(getattr(cfg, "det_white_p90_min", 0) or 0)
                gray = None
                if x1 > x0 and y1 > y0:
                    gray = np.asarray(rgb.crop((x0, y0, x1, y1)).convert("L"))
                    white = float((gray > int(cfg.det_white_level)).mean())
                    dark = float((gray < int(cfg.det_dark_level)).mean())
                    if p90_min > 0:
                        p90 = float(np.percentile(gray, 90))
                if white < cfg.det_white_min:
                    reason = f"白底占比 {white:.3f} < {cfg.det_white_min}"
                elif p90_min > 0 and p90 < p90_min:
                    reason = f"白底高亮分位 {p90:.0f} < {p90_min}"
                elif not cfg.det_dark_min < dark < cfg.det_dark_max:
                    reason = (
                        f"笔画占比 {dark:.3f} 不在区间 "
                        f"({cfg.det_dark_min}, {cfg.det_dark_max}) 内"
                    )
                if reason and getattr(cfg, "inverted_text_enable", False) and gray is not None and score >= app_config.INV_TEXT_SCORE_MIN:
                    dark_bg = float((gray < int(app_config.INV_TEXT_DARK_LEVEL)).mean())
                    bright_fg = float((gray > int(app_config.INV_TEXT_BRIGHT_LEVEL)).mean())
                    p10 = float(np.percentile(gray, 10))
                    p95 = float(np.percentile(gray, 95))
                    if (
                        dark_bg >= app_config.INV_TEXT_DARK_MIN
                        and app_config.INV_TEXT_BRIGHT_MIN <= bright_fg <= app_config.INV_TEXT_BRIGHT_MAX
                        and p10 <= app_config.INV_TEXT_P10_MAX
                        and p95 >= app_config.INV_TEXT_P95_MIN
                    ):
                        reason = ""
                        inverted = True
            rows.append(
                {
                    "box": [x0, y0, x1, y1],
                    "det_box": [det_x0, det_y0, det_x1, det_y1],
                    "polygon": polygon.tolist(),
                    "size": [x1 - x0, y1 - y0],
                    "white": round(white, 4),
                    "dark": round(dark, 4),
                    "aspect": round(aspect, 3) if math.isfinite(aspect) else 0.0,
                    "score": round(score, 4),
                    "accepted": not reason,
                    "inverted": inverted,
                    "reason": reason,
                }
            )
        return rows

    def analyze_boxes(self, page: Image.Image) -> list[dict[str, Any]]:
        """列出所有检测候选框及其指标，供调参使用。

        每个 dict 含：``box``（含 pad 的最终裁切框）、``det_box``（检测原框）、
        ``size``、``white``（近白占比）、``dark``（近黑占比）、``aspect``（长宽比）、
        ``score``（置信度）、``accepted``（是否采纳）、``reason``（拒绝原因）。
        顺序与检测器返回顺序一致。
        """
        return [dict(row) for row in self._candidates(_as_rgb(page))]

    def detect_candidates(self, page: Image.Image) -> tuple[list[dict[str, Any]], float]:
        """仅执行文字检测并返回候选框与耗时，供跨页预取使用。"""
        if not isinstance(page, Image.Image):
            raise TypeError("detect_candidates() 需要 PIL.Image.Image 形式的原始页图")
        imageutils.check_enhance_size(page.size, text_enable=True)
        rgb = _as_rgb(page)
        started = time.perf_counter()
        rows = self._candidates(rgb)
        return rows, time.perf_counter() - started

    # ------------------------------------------------------------ 主流程

    def enhance(
        self,
        page: Image.Image,
        cancel=None,
        *,
        precomputed_candidates: tuple[list[dict[str, Any]], float] | None = None,
    ) -> EnhanceResult:
        previous = getattr(self, "_cancel", None)
        if cancel is not None:
            self._cancel = cancel
        try:
            self._check_cancel()
            return self._enhance(page, precomputed_candidates=precomputed_candidates)
        finally:
            self._cancel = previous

    def _enhance(
        self,
        page: Image.Image,
        *,
        precomputed_candidates: tuple[list[dict[str, Any]], float] | None = None,
    ) -> EnhanceResult:
        """增强一页原图，返回增强图与文字区域等元信息。"""
        if not isinstance(page, Image.Image):
            raise TypeError("enhance() 需要 PIL.Image.Image 形式的原始页图")
        imageutils.check_enhance_size(page.size, self.cfg.text_enable)
        imageutils.check_output_size(page.size, self.cfg.output_scale)
        rgb = _as_rgb(page)
        plain_gray = page.mode == "L" and "transparency" not in page.info
        mono = plain_gray or _is_mono(np.asarray(rgb))
        art_input = page if plain_gray and self.cfg.source_art else rgb
        timings: dict[str, float] = {"art": 0.0, "detect": 0.0, "text": 0.0}
        notes: dict[str, Any] = {
            "device": self._device,
            "fp16": self._half,
            "art_bf16": bool(getattr(self, "_art_bf16", False)),
            "text_bf16": bool(getattr(self, "_text_bf16", False)),
            "text_channels_last": bool(getattr(self, "_text_native_bf16", False)),
            "text_bucket_step": int(getattr(self.cfg, "text_bucket_step", 0) or 0),
        }

        start = time.perf_counter()
        requested_art_tile = self._art_tile
        candidates: list[dict[str, Any]] = []
        if self.cfg.text_enable and precomputed_candidates is not None:
            candidates, detect_seconds = precomputed_candidates
            base, art_tile = self._art_upscale(art_input)
            timings["art"] = time.perf_counter() - start
            timings["detect"] = float(detect_seconds)
            notes["detect_overlapped"] = True
            notes["detect_prefetched"] = True
        elif self.cfg.text_enable:
            # 检测在 CPU（onnx），画面在 GPU，两边互不抢资源：让检测跟画面同时跑，
            # 一页能省掉检测那 0.5~0.7 秒
            with ThreadPoolExecutor(max_workers=1) as pool:
                def timed_detect() -> tuple[list[dict[str, Any]], float]:
                    started = time.perf_counter()
                    rows = self._candidates(rgb)
                    return rows, time.perf_counter() - started

                pending = pool.submit(timed_detect)
                base, art_tile = self._art_upscale(art_input)
                timings["art"] = time.perf_counter() - start
                candidates, detect_seconds = pending.result()
                timings["detect"] = detect_seconds
                notes["detect_overlapped"] = True
        else:
            base, art_tile = self._art_upscale(art_input)
            timings["art"] = time.perf_counter() - start
            timings["detect"] = 0.0
        notes["art_tile"] = art_tile
        notes["art_pad"] = self._art_pad
        notes["art_tile_requested"] = requested_art_tile
        notes["art_tile_reduced"] = art_tile < requested_art_tile

        self._check_cancel()
        scale_x = base.width / rgb.width
        scale_y = base.height / rgb.height

        regions: list[list[int]] = []
        text_tiles: list[int] = []
        start = time.perf_counter()
        accepted = [row for row in candidates if row["accepted"]]
        raw_crops = [rgb.crop(tuple(int(value) for value in row["box"])) for row in accepted]
        # 黑底白字对白先反色为白底黑字送入 TextBSR，推理后再反色贴回，并与普通对白共享分桶合批
        crops = [
            ImageOps.invert(crop) if row.get("inverted") else crop
            for row, crop in zip(accepted, raw_crops)
        ]
        strip_sizes = [self._strip_size(crop) for crop in crops]
        use_bucket = int(getattr(self.cfg, "text_bucket_step", 0) or 0) > 0 or bool(getattr(self, "_text_bf16", False))
        # 同尺寸（或分桶补齐后同尺寸）的条带合批，减少每次内核启动与显存往返
        groups: dict[tuple[int, int], list[int]] = {}
        for index, s_size in enumerate(strip_sizes):
            key = self._bucket_size(s_size) if use_bucket else s_size
            groups.setdefault(key, []).append(index)
        patches: list[Image.Image | None] = [None] * len(crops)
        micro_batches = 0
        for bucket_key, indexes in groups.items():
            start_index = 0
            while start_index < len(indexes):
                self._check_cancel()
                if use_bucket:
                    limit = self._text_bucket_batch_size(bucket_key)
                    batch = indexes[start_index : start_index + limit]
                    strips, used_tile = self._text_strips_bucketed(
                        [crops[i] for i in batch],
                        [strip_sizes[i] for i in batch],
                        bucket_key,
                        self._text_tile,
                    )
                else:
                    limit = self._text_batch_size(crops[indexes[start_index]])
                    batch = indexes[start_index : start_index + limit]
                    strips, used_tile = self._text_strips([crops[i] for i in batch], self._text_tile)
                text_tiles.append(used_tile)
                micro_batches += 1
                for stripe, index in zip(strips, batch):
                    crop = crops[index]
                    target = (
                        max(1, round(crop.width * scale_x)),
                        max(1, round(crop.height * scale_y)),
                    )
                    patch = stripe.resize(target, Image.Resampling.LANCZOS)
                    if accepted[index].get("inverted"):
                        patch = ImageOps.invert(patch)
                    if mono and self.cfg.text_edge_percent > 0:
                        patch = patch.filter(ImageFilter.UnsharpMask(
                            radius=0.35 * min(scale_x, scale_y),
                            percent=self.cfg.text_edge_percent, threshold=4,
                        ))
                    patches[index] = patch
                start_index += len(batch)
        for row, crop, patch in zip(accepted, crops, patches):
            if patch is None:  # 理论上不可能，留个短路以免 None 流下去
                continue
            x0, y0, x1, y1 = (int(value) for value in row["box"])
            # 注意：对于反色框，crop 已是反色图（原黑底变为白底），直接复用白底闭运算保护黑底内域
            mask = self._compose_mask(crop, row, patch.size, scale_x, scale_y)
            base.paste(patch, (round(x0 * scale_x), round(y0 * scale_y)), mask)
            regions.append([x0, y0, x1, y1])
        timings["text"] = time.perf_counter() - start
        notes["text_tile"] = max(text_tiles) if text_tiles else self._text_tile
        notes["text_batches"] = len(groups)
        notes["text_micro_batches"] = micro_batches
        if text_tiles and min(text_tiles) < self._text_tile:
            notes["text_tile_reduced"] = True
        notes["text_regions"] = len(regions)
        notes["inverted_text_regions"] = sum(1 for row in accepted if row.get("inverted"))
        notes["text_candidates"] = len(candidates)

        # 无彩色页输出 8 位灰度，彩色页保留 RGB
        image = base.convert("L") if mono else base
        return EnhanceResult(
            image=image,
            regions=regions,
            mono=mono,
            text_boxes=len(candidates),
            timings=timings,
            notes=notes,
        )

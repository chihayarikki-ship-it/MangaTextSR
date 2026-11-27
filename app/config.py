# -*- coding: utf-8 -*-
"""全部可调参数与版本号的唯一真值来源。

任何模块需要的阈值、路径无关的常量都从这里取，不要在业务代码里写死。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

# ---------------------------------------------------------------- 版本

PIPELINE_VERSION = "3.3.0"
APP_NAME = "KFX漫画增强工具"
APP_VERSION = "3.4.0"

# ---------------------------------------------------------------- 模型

ART_MODEL_FILE = "4x_MangaJaNai_1300p_V1_ESRGAN_75k.pth"
ART_MODEL_SHA256 = "eacf8210543446f3573d4ea1625f6fc11a3b2a5e18b38978873944be146417a8"
TABLET_ART_MODEL_FILE = "realesr-animevideov3.pth"
TABLET_ART_MODEL_SHA256 = "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d"
ART_MODEL_FILES = (ART_MODEL_FILE, TABLET_ART_MODEL_FILE)
TEXT_MODEL_FILE = "textbsr-official.pth"
TEXT_MODEL_SHA256 = "e09528c1b52e2b04d1e9cd421ebfdacb92b58df4ad881382388e6d57a275a8c2"
DET_MODEL_FILE = "ch_PP-OCRv4_det_infer.onnx"
# RapidOCR 1.4.4 自带检测模型（runtime\deps\rapidocr_onnxruntime\models），无上游公开常量，取自本地实测。
# 进缓存键：换检测模型后旧缓存自动失效。
DET_MODEL_SHA256 = "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"

ART_MODEL_DESC = "MangaJaNai 4x（4x_MangaJaNai_1300p_V1_ESRGAN_75k）4 倍增强后 Lanczos 缩到原图 2 倍"
TABLET_ART_MODEL_DESC = "Real-ESRGAN animevideov3 4x（SRVGGNet Compact，连续灰阶/网点保真超分）"
TEXT_MODEL_DESC = "TextBSR 官方 bsrgan_text_256（release 0.2.0）"
DET_MODEL_DESC = "RapidOCR 分发的 PP-OCRv4 文字检测（仅检测，不识别）"

# ---------------------------------------------------------------- 输出尺度

OUTPUT_SCALE = 2.0  # 页高/页宽统一放大到原图 2 倍

# 在像素解码和推理前限制整页缓冲：横带缩放降低峰值，但仍保留整张中间图。
# 输出为原图 2 倍边长，因此通用解码上限为源图的 4 倍像素。
MAX_ENHANCE_PIXELS = 12_000_000
MAX_ENHANCE_SIDE = 8192
MAX_DECODE_PIXELS = 48_000_000
MAX_DECODE_SIDE = 16384
MAX_CACHE_METADATA_BYTES = 4 * 1024 * 1024
DET_MIN_SIDE = 1280
MAX_DETECT_PIXELS = 16_000_000
MAX_DETECT_SIDE = 8192

# ---------------------------------------------------------------- 画面增强

# 分块与上下文：768 块减少大页的前向次数；上下文与模型、倍率均不变。
# 每块上下左右各多吃 ART_PAD 像素的上下文再送进网络，算完只写回实算区。
# 实测（768×768 裁块、整块一次前向当参照）：不吃上下文平均差 1.27 级、差>8 级占 2.43%；
# 32 像素 → 0.053 级（最大差 134，单页 3.85 秒）；48 像素 → 0.027 级（最大 20，4.05 秒）；
# 64 像素 → 0.025 级（最大 21，4.25 秒）。48 已把台阶压到看不见，再往上只多花时间。
ART_TILE = 768
TABLET_ART_TILE = 1536
ART_PAD = 48
TEXT_MAX_BATCH = 8
TEXT_BATCH_OUTPUT_BYTES = 64 * 1024 * 1024
# 缓存只是为断点重跑服务，输出另走其既定编码。低压缩 PNG 解码后像素完全相同，
# 但能显著缩短逐页缓存落盘，避免 GPU 在等磁盘和 CPU 压缩。
CACHE_PNG_COMPRESS_LEVEL = 1
BALANCED_GRAY_LEVELS = 128
BALANCED_COLOR_QUALITY = 90

# 资源保护：为桌面、浏览器和显卡驱动保留余量。触及 CUDA 分配器上限时，
# 增强器会走已有的缩块重试，不会改变模型、倍率或编码配方。
CUDA_MEMORY_FRACTION = 0.75
MIN_AVAILABLE_RAM_BYTES = 6 * 1024 * 1024 * 1024
RAM_GUARD_POLL_SECONDS = 2.0


@dataclass(frozen=True)
class EnhanceConfig:
    """文字检测、裁切、融合参数。

    这些都是样书经验值，不是通用规则；改动会进缓存键，旧缓存自动失效。
    """

    # 检测框筛选
    det_min_short: int = 14  # 短边下限
    det_min_long: int = 25  # 长边下限
    det_max_aspect: float = 35.0  # 长边/短边上限，排除细长噪声
    det_white_min: float = 0.50  # 框内近白像素占比下限（白底对白）
    det_dark_min: float = 0.035  # 框内近黑像素占比下限（有笔画）
    det_dark_max: float = 0.45  # 框内近黑像素占比上限（避免整块网点/黑块）
    det_white_level: int = 220
    det_dark_level: int = 100
    # 检测置信度下限：与 PP-OCRv4 det 自带 box_thresh(0.5) 对齐，不再二次砍框。
    # 样书实测 0.60 会额外剔掉 5 个真对白框（5/27 页各 2、3 个），文字区域变成 25/34/16，
    # 与已验收的 27/37/16 不符；因此默认 0.50。
    det_score_min: float = 0.50

    # 裁切与融合
    pad_left: int = 2
    pad_top: int = 2
    pad_right: int = 3
    pad_bottom: int = 3
    feather_px: float = 1.0  # 高斯羽化半径，避免矩形白块与拼缝

    # 文字条带
    text_short_side: int = 64
    # 512 时绝大多数对白条带一次前向就算完，实测整页文字从 1.87 秒降到 1.63 秒
    text_tile: int = 512
    text_pad: int = 32

    # 设备与画面模型
    device: str = "auto"  # auto | cuda | cpu
    fp16: bool = True
    text_enable: bool = True
    output_scale: float = 2.0
    text_edge_percent: int = 55  # 黑白对白的局部反差增强，0 恢复旧效果

    art_model: str = ART_MODEL_FILE
    art_tile: int = ART_TILE
    art_bf16: bool = False
    source_art: bool = False
    det_white_p90_min: int = 0
    det_score_mode: str = "fast"
    det_split_hollow: bool = False
    feather_scale: bool = False
    morph_close_halo: bool = False
    preserve_large_text: bool = False
    text_bucket_step: int = 0
    text_bf16: bool = False
    inverted_text_enable: bool = False

    def signature(self) -> dict:
        data = asdict(self)
        data["output_scale"] = float(self.output_scale)
        data["source_art"] = bool(self.source_art)
        data["art_tile"] = int(self.art_tile)
        data["art_pad"] = ART_PAD
        data["art_bf16"] = bool(self.art_bf16)
        if self.source_art:
            data["source_art_params"] = {
                "unsharp_radius": SOURCE_ART_UNSHARP_RADIUS,
                "unsharp_percent": SOURCE_ART_UNSHARP_PERCENT,
                "unsharp_threshold": SOURCE_ART_UNSHARP_THRESHOLD,
                "clamp_size": SOURCE_ART_CLAMP_SIZE,
            }
        if self.inverted_text_enable:
            data["inverted_text_params"] = {
                "score_min": INV_TEXT_SCORE_MIN,
                "dark_level": INV_TEXT_DARK_LEVEL,
                "dark_min": INV_TEXT_DARK_MIN,
                "bright_level": INV_TEXT_BRIGHT_LEVEL,
                "bright_min": INV_TEXT_BRIGHT_MIN,
                "bright_max": INV_TEXT_BRIGHT_MAX,
                "p10_max": INV_TEXT_P10_MAX,
                "p95_min": INV_TEXT_P95_MIN,
            }
        return data


SOURCE_ART_UNSHARP_RADIUS = 1.2
SOURCE_ART_UNSHARP_PERCENT = 140
SOURCE_ART_UNSHARP_THRESHOLD = 4
SOURCE_ART_CLAMP_SIZE = 3
MORPH_CLOSE_WHITE_LEVEL = 212
MORPH_CLOSE_KERNEL = 13
TEXT_MAX_SHORT_SIDE = 256
INV_TEXT_SCORE_MIN = 0.78
INV_TEXT_DARK_LEVEL = 90
INV_TEXT_DARK_MIN = 0.45
INV_TEXT_BRIGHT_LEVEL = 180
INV_TEXT_BRIGHT_MIN = 0.06
INV_TEXT_BRIGHT_MAX = 0.48
INV_TEXT_P10_MAX = 18
INV_TEXT_P95_MIN = 215


def tablet_enhance_config(*, device: str = "auto") -> EnhanceConfig:
    """平板 4 倍保真画面超分 + 全召回闭运算柔融文字配方。"""
    return EnhanceConfig(
        det_min_short=12,
        det_min_long=20,
        det_white_min=0.34,
        det_dark_min=0.03,
        det_dark_max=0.52,
        det_white_level=215,
        det_dark_level=105,
        det_white_p90_min=235,
        det_score_mode="slow",
        det_split_hollow=True,
        pad_left=3,
        pad_top=3,
        pad_right=4,
        pad_bottom=4,
        feather_px=1.25,
        feather_scale=True,
        morph_close_halo=True,
        preserve_large_text=True,
        text_bucket_step=32,
        text_bf16=True,
        inverted_text_enable=True,
        device=device,
        fp16=False,
        text_enable=True,
        output_scale=4.0,
        art_model=TABLET_ART_MODEL_FILE,
        art_tile=TABLET_ART_TILE,
        art_bf16=True,
        source_art=False,
    )


DEFAULT_ENHANCE = EnhanceConfig()

# ---------------------------------------------------------------- 图片编码

JPEG_QUALITY = 100
JPEG_SUBSAMPLING = 0  # 4:4:4 彩色，避免色度抽样吃掉文字边缘
JPEG_PROGRESSIVE = False
# 熵编码优化：只替换 Huffman 表，不重量化，解码像素与优化前完全一致（能省约 19%）。
JPEG_OPTIMIZE = True
# 纯灰阶页写成单通道 JPEG：三通道本来逐像素相同，丢掉两份重复通道不影响任何像素。
GRAYSCALE_WHEN_MONO = True
THUMB_JPEG_QUALITY = 95
MONO_CHANNEL_TOLERANCE = 2  # RGB 三通道平均差小于该值视为无彩色页

# ---------------------------------------------------------------- 运行控制

CANCEL_GRACE_SECONDS = 20.0
CACHE_SCHEMA = 2
LOG_TAIL_CHARS = 400_000

# kfxlib 认为「部分设备可能装不下」的容器上限（yj_container.MAX_KFX_CONTAINER_SIZE）。
# 超过它仍然能生成、也能本地重新解析，但要在日志与记录里明确警告，不能假装没这回事。
MAX_KFX_CONTAINER_BYTES = 16 * 1024 * 1024

# ---------------------------------------------------------------- 模型清单

MODELS = (
    {"file": ART_MODEL_FILE, "sha256": ART_MODEL_SHA256, "desc": ART_MODEL_DESC},
    {"file": TABLET_ART_MODEL_FILE, "sha256": TABLET_ART_MODEL_SHA256, "desc": TABLET_ART_MODEL_DESC},
    {"file": TEXT_MODEL_FILE, "sha256": TEXT_MODEL_SHA256, "desc": TEXT_MODEL_DESC},
    {"file": DET_MODEL_FILE, "sha256": DET_MODEL_SHA256, "desc": DET_MODEL_DESC},
)

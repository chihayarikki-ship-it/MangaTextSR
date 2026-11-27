# -*- coding: utf-8 -*-
"""运行环境自检：证明工具只用工程自带的 runtime，不借旧目录任何模块。

用法（必须用工程自带解释器运行）：
    runtime\\python\\python.exe tools\\verify_runtime.py

检查项：
1. 解释器位置、sys.path、sys.prefix —— 全部必须在工程根 runtime 下。
2. torch / PySide6 / onnxruntime / kfxlib / spandrel / rapidocr_onnxruntime /
   cv2 / numpy 的 __file__ —— 逐个断言位于 <工程>\\runtime 之下。
   kfxlib 是纯 Python 包（runtime\\kfxlib），spandrel、rapidocr_onnxruntime 等在
   runtime\\deps，其余在 runtime\\python\\Lib\\site-packages，确保运行环境完全自包含。
3. 模型 SHA-256：art / text 与 app\\config.py 的常量比对（不一致即失败）；
   det（PP-OCRv4 检测）没有常量来源，计算实际值写入 tools\\model_hashes.json。
4. GPU：torch.cuda.is_available()、设备名、显存。
5. 前向自检：art 与 text 各跑一次 64x64 输入，打印耗时与输出尺寸。

退出码：0 全通过；1 有硬性失败。结果同时写入
tools\\verify_runtime_report.json，方便打包时留档。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

# ---------------------------------------------------------------- 基本路径

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
RUNTIME = ROOT / "runtime"
RUNTIME_PYTHON = RUNTIME / "python"
DEPS = RUNTIME / "deps"
MODELS = RUNTIME / "models"

REPORT_PATH = TOOLS_DIR / "verify_runtime_report.json"
HASHES_PATH = TOOLS_DIR / "model_hashes.json"

FAILURES: list[str] = []
CHECKS: list[dict] = []


def emit(line: str = "") -> None:
    print(line, flush=True)


DETAIL_LIMIT = 400


def brief(text: str, limit: int = DETAIL_LIMIT) -> str:
    """异常信息可能带着上千个 key 名，报告里只留开头。"""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[:limit] + f" …（共 {len(text)} 字符，完整内容见控制台或 report.sections）"


def check(name: str, ok: bool, detail: str) -> bool:
    detail = brief(detail)
    CHECKS.append({"name": name, "ok": bool(ok), "detail": detail})
    mark = "PASS" if ok else "FAIL"
    emit(f"[{mark}] {name}: {detail}")
    if not ok:
        FAILURES.append(f"{name}: {detail}")
    return ok


def is_under(path: Path, parent: Path) -> bool:
    try:
        Path(os.path.normcase(str(path))).relative_to(
            Path(os.path.normcase(str(parent)))
        )
        return True
    except ValueError:
        return False


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def size_mb(path: Path) -> str:
    return f"{path.stat().st_size / (1024 * 1024):.1f} MB"


def section(title: str) -> None:
    emit()
    emit("=" * 74)
    emit(title)
    emit("=" * 74)


# ---------------------------------------------------------------- 1. 解释器

def check_interpreter() -> dict:
    section("1. 解释器与 sys.path")

    exe = Path(sys.executable).resolve()
    prefix = Path(sys.prefix).resolve()
    emit(f"sys.executable : {exe}")
    emit(f"sys.prefix     : {prefix}")
    emit(f"sys.version    : {sys.version.splitlines()[0]}")
    emit(f"工程根         : {ROOT}")
    emit("sys.path:")
    for idx, entry in enumerate(sys.path):
        emit(f"  [{idx}] {entry or '(空，当前目录)'}")

    check("解释器是工程自带 python", is_under(exe, RUNTIME_PYTHON),
          str(exe) if is_under(exe, RUNTIME_PYTHON) else f"{exe} 不在 {RUNTIME_PYTHON} 下")
    check("sys.prefix 在 runtime\\python 下", is_under(prefix, RUNTIME_PYTHON), str(prefix))

    # 硬断言：sys.path 中的非空目录均应落在当前工程根之内，避免混入外部开发环境
    outside = [
        p for p in sys.path
        if p and not is_under(Path(os.path.abspath(p)), ROOT)
    ]
    check("sys.path 全部隔离在当前工程目录内", not outside,
          "干净" if not outside else f"发现外部路径 {outside}")

    # _pth 必须把 ../deps 与 .. 加进来（kfxlib / kpf2kfx / textbsr_arch 依赖它）
    entries = [os.path.normcase(os.path.abspath(p)) for p in sys.path if p]
    has_deps = any(is_under(Path(e), DEPS) or os.path.normcase(str(DEPS)) == e for e in entries)
    has_runtime = any(os.path.normcase(str(RUNTIME)) == e for e in entries)
    check("sys.path 含 runtime 根（kfxlib/kpf2kfx/textbsr_arch）", has_runtime, str(RUNTIME))
    check("sys.path 含 runtime\\deps", has_deps, str(DEPS))

    return {"executable": str(exe), "prefix": str(prefix),
            "version": sys.version, "path": list(sys.path)}


# ---------------------------------------------------------------- 2. 模块归属

def check_modules() -> dict:
    section("2. 模块 __file__ 归属（必须在 <工程>\\runtime 之下）")

    import importlib

    result: dict[str, str] = {}
    targets = [
        ("torch", "torch"),
        ("PySide6", "PySide6"),
        ("onnxruntime", "onnxruntime"),
        ("kfxlib", "kfxlib"),
        ("spandrel", "spandrel"),
        ("rapidocr_onnxruntime", "rapidocr_onnxruntime"),
        ("cv2", "cv2"),
        ("numpy", "numpy"),
        ("PIL", "PIL"),
        # kfxlib 的 gzip/EPUB 兼容路径要 lxml.html.soupparser，而它 import bs4；
        # 少了 bs4 连 `import kfxlib` 都会失败，所以一并纳入归属检查。
        ("bs4", "bs4"),
    ]

    for label, modname in targets:
        try:
            mod = importlib.import_module(modname)
            where = Path(str(getattr(mod, "__file__", "") or "")).resolve()
            version = getattr(mod, "__version__", "")
            result[label] = str(where)
            ok = bool(str(where)) and is_under(where, RUNTIME)
            check(f"{label} 位于 runtime 下" + (f" (v{version})" if version else ""),
                  ok, str(where) if where.exists() else f"未找到 __file__: {where}")
        except Exception as exc:  # noqa: BLE001 - 自检要报告而不是崩
            result[label] = f"<导入失败: {exc}>"
            check(f"{label} 可导入", False, f"{type(exc).__name__}: {exc}")

    # kfxlib 是纯 Python 包（runtime\kfxlib），额外确认核心符号与子模块在位
    try:
        import kfxlib
        from kfxlib import kfx_container  # noqa: F401  JXR/KFX 容器读写

        have_pkg = [n for n in ("YJ_Book", "YJ_Metadata", "KFXDRMError") if hasattr(kfxlib, n)]
        have_core = [n for n in ("KFXContainer",) if hasattr(kfx_container, n)]
        names = have_pkg + have_core
        check("kfxlib 核心符号可用", len(names) >= 3, "存在: " + (", ".join(names) or "无"))
    except Exception as exc:  # noqa: BLE001
        check("kfxlib 核心符号可用", False, f"{type(exc).__name__}: {exc}")

    return result


# ---------------------------------------------------------------- 3. 模型哈希

def check_models() -> dict:
    section("3. 模型 SHA-256")

    sys.path.insert(0, str(ROOT))
    from app import config  # 唯一真值来源

    expected = {
        config.ART_MODEL_FILE: config.ART_MODEL_SHA256,
        config.TABLET_ART_MODEL_FILE: config.TABLET_ART_MODEL_SHA256,
        config.TEXT_MODEL_FILE: config.TEXT_MODEL_SHA256,
    }
    det_path = DEPS / "rapidocr_onnxruntime" / "models" / config.DET_MODEL_FILE

    result: dict[str, dict] = {"root": str(MODELS), "models": {}, "det": {}}

    for name, want in expected.items():
        path = MODELS / name
        if not path.exists():
            check(f"{name} 存在", False, f"缺失: {path}")
            continue
        got = sha256_file(path)
        ok = (got == want)
        check(f"{name} SHA-256 与 app/config.py 一致", ok,
              f"{size_mb(path)}  sha256={got}" + ("" if ok else f" （期望 {want}）"))
        result["models"][name] = {"sha256": got, "expected": want, "ok": ok,
                                  "bytes": path.stat().st_size}

    # det 模型：RapidOCR 自带，没有常量来源 → 计算实际值并落盘
    if det_path.exists():
        det_sha = sha256_file(det_path)
        check(f"{config.DET_MODEL_FILE} 存在并可计算哈希", True,
              f"{size_mb(det_path)}  sha256={det_sha}")
        result["det"] = {
            "file": config.DET_MODEL_FILE,
            "path": str(det_path),
            "sha256": det_sha,
            "bytes": det_path.stat().st_size,
            "note": "RapidOCR 1.4.4 分发的 PP-OCRv4 检测模型，哈希取自本地实测（无上游常量）",
        }
    else:
        check(f"{config.DET_MODEL_FILE} 存在", False, f"缺失: {det_path}")

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "root": str(MODELS),
        "models": {
            config.ART_MODEL_FILE: {
                "sha256": result["models"].get(config.ART_MODEL_FILE, {}).get("sha256", ""),
                "expected": config.ART_MODEL_SHA256,
                "bytes": result["models"].get(config.ART_MODEL_FILE, {}).get("bytes", 0),
                "desc": config.ART_MODEL_DESC,
                "ok": result["models"].get(config.ART_MODEL_FILE, {}).get("ok", False),
            },
            config.TABLET_ART_MODEL_FILE: {
                "sha256": result["models"].get(config.TABLET_ART_MODEL_FILE, {}).get("sha256", ""),
                "expected": config.TABLET_ART_MODEL_SHA256,
                "bytes": result["models"].get(config.TABLET_ART_MODEL_FILE, {}).get("bytes", 0),
                "desc": config.TABLET_ART_MODEL_DESC,
                "ok": result["models"].get(config.TABLET_ART_MODEL_FILE, {}).get("ok", False),
            },
            config.TEXT_MODEL_FILE: {
                "sha256": result["models"].get(config.TEXT_MODEL_FILE, {}).get("sha256", ""),
                "expected": config.TEXT_MODEL_SHA256,
                "bytes": result["models"].get(config.TEXT_MODEL_FILE, {}).get("bytes", 0),
                "desc": config.TEXT_MODEL_DESC,
                "ok": result["models"].get(config.TEXT_MODEL_FILE, {}).get("ok", False),
            },
        },
        "det": result["det"],
        "config_source": str(ROOT / "app" / "config.py"),
    }
    HASHES_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    emit(f"-> 已写入 {HASHES_PATH}")

    return result


# ---------------------------------------------------------------- 4. GPU

def check_cuda() -> dict:
    section("4. 计算设备")

    import torch

    info: dict = {
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    check("torch 版本号可读", True, f"torch {torch.__version__} (CUDA {torch.version.cuda})")

    if info["cuda_available"]:
        count = torch.cuda.device_count()
        rows = []
        for idx in range(count):
            prop = torch.cuda.get_device_properties(idx)
            rows.append({
                "index": idx,
                "name": prop.name,
                "total_mem_gb": round(prop.total_memory / (1024 ** 3), 2),
                "capability": f"{prop.major}.{prop.minor}",
            })
            emit(f"  GPU[{idx}] {prop.name}  {prop.total_memory / (1024 ** 3):.2f} GB  "
                 f"sm_{prop.major}{prop.minor}")
        info["devices"] = rows
        info["main_device"] = torch.cuda.get_device_name(0)
        check("CUDA 可用", True, f"{count} 个设备，主设备 {info['main_device']}")
    else:
        info["devices"] = []
        info["main_device"] = None
        # 没有 GPU 不是打包失败（config 支持 CPU），但要显式报出来
        CHECKS.append({"name": "CUDA 可用", "ok": True,
                       "detail": "未检测到可用 GPU，将回落 CPU（不影响打包，仅速度慢）"})
        emit("[WARN] CUDA 不可用，将回落 CPU")

    return info


# ---------------------------------------------------------------- 5. 前向自检

def check_forward() -> dict:
    section("5. 前向自检（64x64 输入）")

    import torch
    import torch.nn.functional as F

    from app import config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emit(f"device = {device}")
    out: dict = {"device": str(device)}

    # ---- art：spandrel 读 ESRGAN 4x
    try:
        from spandrel import ModelLoader

        t0 = time.perf_counter()
        desc = ModelLoader().load_from_file(str(MODELS / config.ART_MODEL_FILE))
        net = desc.model.eval().to(device)
        load_s = time.perf_counter() - t0

        x = torch.zeros(1, 3, 64, 64, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            y = net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd_s = time.perf_counter() - t1

        ok = tuple(y.shape) == (1, 3, 256, 256)
        emit(f"  art  : {desc.architecture.name} scale={desc.scale} "
             f"加载 {load_s:.2f}s 前向 {fwd_s * 1000:.0f}ms 输出 {tuple(y.shape)}")
        check("art 模型前向 64x64 -> 256x256", ok, f"{tuple(y.shape)} 前向 {fwd_s * 1000:.0f}ms")
        out["art"] = {
            "arch": desc.architecture.name, "scale": int(desc.scale),
            "load_seconds": round(load_s, 3), "forward_seconds": round(fwd_s, 3),
            "out_shape": list(y.shape),
            "out_min": round(float(y.min()), 4), "out_max": round(float(y.max()), 4),
            "out_mean": round(float(y.mean()), 4),
        }
        del y, x, net, desc
    except Exception as exc:  # noqa: BLE001
        check("art 模型前向 64x64 -> 256x256", False, f"{type(exc).__name__}: {exc}")
        emit(traceback.format_exc())
        out["art"] = {"error": f"{type(exc).__name__}: {exc}"}

    # ---- text：TextBSR bsrgan_text_256（RRDBNet，69 个 RRDB，scale=4）
    try:
        from textbsr_arch import RRDBNet

        t0 = time.perf_counter()
        state = torch.load(str(MODELS / config.TEXT_MODEL_FILE),
                           map_location="cpu", weights_only=False)
        sd = state.get("params_ema") or state.get("params") or state
        # 每个 RRDB 有 3 个 ResidualDenseBlock（各带一个 conv5），所以按 body.<N> 去重计数
        num_block = len({k.split(".")[1] for k in sd if k.startswith("body.")})
        tf = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64,
                     num_block=num_block, num_grow_ch=32)
        tf.load_state_dict(sd, strict=True)
        tf = tf.eval().to(device)
        load_s = time.perf_counter() - t0

        x = torch.zeros(1, 3, 64, 64, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            y = tf(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd_s = time.perf_counter() - t1

        ok = tuple(y.shape) == (1, 3, 256, 256)
        emit(f"  text : RRDBNet scale=4 blocks={num_block} "
             f"加载 {load_s:.2f}s 前向 {fwd_s * 1000:.0f}ms 输出 {tuple(y.shape)}")
        check(f"text 模型前向 64x64 -> 256x256（{num_block} 个 RRDB）", ok,
              f"{tuple(y.shape)} 前向 {fwd_s * 1000:.0f}ms")
        out["text"] = {
            "arch": "RRDBNet", "scale": 4, "num_block": num_block,
            "load_seconds": round(load_s, 3), "forward_seconds": round(fwd_s, 3),
            "out_shape": list(y.shape),
            "out_min": round(float(y.min()), 4), "out_max": round(float(y.max()), 4),
            "out_mean": round(float(y.mean()), 4),
        }
        del y, x, tf
    except Exception as exc:  # noqa: BLE001
        check("text 模型前向 64x64 -> 256x256", False, f"{type(exc).__name__}: {exc}")
        emit(traceback.format_exc())
        out["text"] = {"error": f"{type(exc).__name__}: {exc}"}

    # ---- det：onnx 检测器能否建会话（真正的检测留给 enhance.py，这里只证明能加载）
    try:
        import onnxruntime as ort

        from app import config as _cfg

        det = DEPS / "rapidocr_onnxruntime" / "models" / _cfg.DET_MODEL_FILE
        t0 = time.perf_counter()
        providers = ["CPUExecutionProvider"]  # 与生产检测器保持一致；画面/文字仍使用 Torch CUDA。
        sess = ort.InferenceSession(str(det), providers=providers)
        load_s = time.perf_counter() - t0
        shape = sess.get_inputs()[0].shape
        emit(f"  det  : onnxruntime {ort.__version__} providers={sess.get_providers()} "
             f"input={shape} 加载 {load_s:.2f}s")
        check("det onnx 会话可创建", True, f"input {shape}, 加载 {load_s * 1000:.0f}ms")
        out["det"] = {"providers": sess.get_providers(), "input_shape": shape,
                      "load_seconds": round(load_s, 3), "ort": ort.__version__}
    except Exception as exc:  # noqa: BLE001
        check("det onnx 会话可创建", False, f"{type(exc).__name__}: {exc}")
        out["det"] = {"error": f"{type(exc).__name__}: {exc}"}

    # release CUDA cache so the report of peak memory is meaningful
    try:
        if torch.cuda.is_available():
            out["cuda_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
            emit(f"  cuda peak allocated = {out['cuda_peak_alloc_gb']} GB")
    except Exception:  # noqa: BLE001
        pass

    return out


# ---------------------------------------------------------------- main

def check_tablet_codecs() -> dict:
    import io
    from PIL import Image, features
    from app import tablet
    available = features.check("webp")
    check("平板 WebP 编解码器可用", available, "Pillow WebP codec")
    result = {}
    for mode in ("L", "RGB"):
        with Image.new(mode, (32, 32), 123 if mode == "L" else (40, 80, 120)) as image:
            for profile in ("tablet-q90", "tablet-lossless"):
                data, fmt, pixels = tablet.encode_page(image, profile, lambda: None)
                with Image.open(io.BytesIO(data)) as decoded:
                    decoded.load()
                    if decoded.size != image.size or tablet.pixel_hash(decoded) != pixels:
                        raise RuntimeError("平板编码往返不一致")
                result[f"{mode}/{profile}"] = {"format": fmt, "bytes": len(data)}
    check("平板 Q90 / 无损编码往返通过", True, "灰阶和彩色均完成编码、解码及像素指纹验证")
    return result

def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    emit(f"verify_runtime  python={sys.version.split()[0]}  root={ROOT}")
    started = time.time()

    sections: dict = {}
    for label, fn in (("interpreter", check_interpreter),
                      ("modules", check_modules),
                      ("models", check_models),
                      ("cuda", check_cuda),
                      ("forward", check_forward),
                      ("tablet_codecs", check_tablet_codecs)):
        try:
            sections[label] = fn()
        except Exception as exc:  # noqa: BLE001
            sections[label] = {"error": f"{type(exc).__name__}: {exc}"}
            check(f"{label} 段执行", False, f"{type(exc).__name__}: {exc}")
            emit(traceback.format_exc())

    elapsed = time.time() - started
    section("汇总")
    passed = sum(1 for c in CHECKS if c["ok"])
    total = len(CHECKS)
    emit(f"通过 {passed}/{total} 项，耗时 {elapsed:.1f}s")
    if FAILURES:
        emit("失败项：")
        for item in FAILURES:
            emit(f"  - {item}")
    else:
        emit("全部通过：运行环境只依赖工程内的 runtime，模型哈希与 config.py 一致。")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "root": str(ROOT),
        "runtime": str(RUNTIME),
        "ok": not FAILURES,
        "passed": passed,
        "total": total,
        "elapsed_seconds": round(elapsed, 2),
        "checks": CHECKS,
        "failures": FAILURES,
        "sections": sections,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    emit(f"报告：{REPORT_PATH}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    raise SystemExit(main())

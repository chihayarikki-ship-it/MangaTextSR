# -*- coding: utf-8 -*-
"""app/enhance.py 的实测脚本（无需 pytest，直接运行）。

用法::

    python tests\\test_enhance.py
    python tests\\test_enhance.py --pages 5,27,64 --device cuda
    python tests\\test_enhance.py --det-score-min 0.60      # 对照组：确认剔除的是哪 5 个框

做四件事：

1. 从样书抽出指定页的原图（第一次写 ``tests\\enhance_runs\\src-XXX.png``，之后复用）。
2. 用默认配置跑 ``Enhancer.enhance()``，把结果写 ``tests\\enhance_runs\\out-XXX.png``，
   核对尺寸、文字区域数、输出模式。
3. 与旧流水线缓存 ``...\\data\\manga-cache\\87d5ad4b2a478ac7d8cf\\<key>.png`` 做逐像素比较，
   报告平均绝对差、最大绝对差、差异像素占比。
4. 用 ``det_score_min=0.60`` 再跑一遍检测，列出被额外剔除的框（给以后调参留证据），
   并用一小块图验证 CPU 回落路径（含“CUDA 不可用”的中文提示）。

结果汇总写入 ``tests\\enhance_runs\\report.json``；任一项不符则退出码为 1。
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(__file__).resolve().parent / "enhance_runs"

# 可选真书与基线缓存路径（通过环境变量注入，未配置时自动跳过慢速对比测试）
SAMPLE = Path(os.environ["KFX_TEST_BOOK"]) if os.environ.get("KFX_TEST_BOOK") else Path("__no_sample__.kfx")
OLD_CACHE = Path(os.environ["KFX_BASELINE_CACHE"]) if os.environ.get("KFX_BASELINE_CACHE") else Path("__no_cache__")
DEV_DEPS = Path(os.environ["KFX_DEV_DEPS"]) if os.environ.get("KFX_DEV_DEPS") else Path("__no_deps__")

# 验收口径：页 → (输出尺寸, 文字区域数)
EXPECTED: dict[int, tuple[tuple[int, int], int]] = {
    5: ((1688, 2560), 27),
    27: ((1740, 2560), 37),
    64: ((1692, 2560), 16),
}

# 旧流水线的缓存键配方：只用于在缓存目录里找回对应页，与本模块逻辑无关
BASELINE_RECIPE = {
    "version": "1.1",
    "art": "MangaJaNai 4x1300pV1 -> Lanczos2x",
    "text": "TextBSR + PP-OCRv4 plain dialogue",
}


# ---------------------------------------------------------------- 环境准备


def prepare_sys_path() -> Path:
    """把 runtime、工程根、deps 放进 sys.path；返回实际使用的 deps 目录。"""
    deps = ROOT / "runtime" / "deps"
    if not deps.is_dir():
        deps = Path(os.environ.get("KFX_MANGA_DEV_DEPS", str(DEV_DEPS)))
    for entry in (str(ROOT / "runtime"), str(ROOT)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    if deps.is_dir() and str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    return deps


def extract_pages(pages: list[int]) -> dict[int, Path]:
    """从样书抽出原图页；已存在就复用。"""
    import kpf2kfx

    kpf2kfx.install_calibre_stub()
    from PIL import Image
    from kfxlib import YJ_Book

    missing = [page for page in pages if not (RUNS / f"src-{page:03d}.png").is_file()]
    if missing:
        book = YJ_Book(str(SAMPLE))
        book.decode_book()
        resources, _, _ = book.get_ordered_image_resources()
        for page in missing:
            fragment = book.fragments.get(ftype="$164", fid=resources[page - 1])
            raw = book.fragments.get(ftype="$417", fid=fragment.value["$165"])
            with Image.open(io.BytesIO(raw.value.tobytes())) as image:
                image.load()
                image.convert("RGB").save(RUNS / f"src-{page:03d}.png")
    return {page: RUNS / f"src-{page:03d}.png" for page in pages}


def source_sha256() -> str:
    with SAMPLE.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def baseline_cache_png(page: int, page_bytes: bytes) -> Path | None:
    """按旧流水线的键找回缓存 PNG。"""
    recipe = dict(BASELINE_RECIPE, source_sha256=source_sha256())
    key = hashlib.sha256(
        json.dumps(recipe, sort_keys=True).encode() + hashlib.sha256(page_bytes).hexdigest().encode()
    ).hexdigest()
    candidate = OLD_CACHE / (key + ".png")
    return candidate if candidate.is_file() else None


def page_payload(page: int) -> bytes:
    """取原图页的原始字节（算缓存键用）。"""
    import kpf2kfx

    kpf2kfx.install_calibre_stub()
    from kfxlib import YJ_Book

    book = YJ_Book(str(SAMPLE))
    book.decode_book()
    resources, _, _ = book.get_ordered_image_resources()
    fragment = book.fragments.get(ftype="$164", fid=resources[page - 1])
    raw = book.fragments.get(ftype="$417", fid=fragment.value["$165"])
    return raw.value.tobytes()


# ---------------------------------------------------------------- 比对工具


def pixel_diff(left, right) -> dict[str, float]:
    """逐像素比较（模式与尺寸必须一致），返回平均/最大绝对差与差异占比。"""
    import numpy as np

    if left.size != right.size:
        return {"error": f"尺寸不一致：{left.size} vs {right.size}"}
    if left.mode != right.mode:
        return {"error": f"模式不一致：{left.mode} vs {right.mode}"}
    a = np.asarray(left, dtype=np.int16)
    b = np.asarray(right, dtype=np.int16)
    delta = np.abs(a - b)
    return {
        "mean_abs": float(delta.mean()),
        "max_abs": float(delta.max()),
        "gt8_ratio": float((delta > 8).mean()),
        "gt32_ratio": float((delta > 32).mean()),
    }


def peak_cuda_mb(reset: bool = False) -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    if reset:
        torch.cuda.reset_peak_memory_stats()
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


# ---------------------------------------------------------------- 主流程


def main() -> int:
    parser = argparse.ArgumentParser(description="app/enhance.py 实测与基线比对")
    parser.add_argument("--pages", default="5,27,64", help="页码，逗号分隔")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--det-score-min", type=float, default=None, help="覆盖 det_score_min 做对照")
    parser.add_argument("--skip-cpu-check", action="store_true", help="跳过 CPU 回落验证")
    parser.add_argument("--skip-unit-checks", action="store_true", help="跳过彩色页/显存重试等小检查")
    args = parser.parse_args()

    deps = prepare_sys_path()
    RUNS.mkdir(parents=True, exist_ok=True)
    pages = [int(part) for part in args.pages.split(",") if part.strip()]

    import numpy as np
    import torch
    from PIL import Image

    from app import config as app_config
    from app import enhance as enhance_mod

    print(f"工程根：{ROOT}")
    print(f"依赖目录：{deps}")
    print(f"解释器：{sys.executable}")
    print(f"torch {torch.__version__}，CUDA 可用：{torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU：{torch.cuda.get_device_name(0)}")

    sources = extract_pages(pages)
    cfg = enhance_mod.DEFAULT_CONFIG
    if args.device != "auto":
        cfg = enhance_mod.make_config(device=args.device)
    if args.det_score_min is not None:
        cfg = enhance_mod.make_config(det_score_min=args.det_score_min, device=cfg.device)
    print(
        f"配置：device={cfg.device} fp16={cfg.fp16} det_score_min={cfg.det_score_min} "
        f"feather={cfg.feather_px} art={app_config.ART_TILE}/{app_config.ART_PAD}"
    )

    started = time.perf_counter()
    enhancer = enhance_mod.Enhancer(cfg, log=lambda text: print(f"  [enhance] {text}"))
    load_seconds = time.perf_counter() - started
    print(f"模型加载完成：{load_seconds:.1f} 秒，设备 {enhancer.device}")

    report: dict = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": enhancer.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "config": cfg.signature(),
        "model_load_seconds": round(load_seconds, 2),
        "pages": [],
    }

    failures: list[str] = []
    try:
        for page in pages:
            source = sources[page]
            with Image.open(source) as handle:
                page_image = handle.convert("RGB")
            expected_size, expected_regions = EXPECTED[page]

            peak_cuda_mb(reset=True)
            start = time.perf_counter()
            result = enhancer.enhance(page_image)
            seconds = time.perf_counter() - start
            peak = peak_cuda_mb()

            out_path = RUNS / f"out-{page:03d}.png"
            result.image.save(out_path)

            entry: dict = {
                "page": page,
                "source_size": list(page_image.size),
                "size": list(result.image.size),
                "expected_size": list(expected_size),
                "mode": result.image.mode,
                "mono": result.mono,
                "regions": len(result.regions),
                "expected_regions": expected_regions,
                "text_boxes": result.text_boxes,
                "seconds": round(seconds, 2),
                "timings": {key: round(value, 3) for key, value in result.timings.items()},
                "notes": result.notes,
                "cuda_peak_mb": round(peak, 1),
                "output": str(out_path),
            }

            if result.image.size != expected_size:
                failures.append(
                    f"第{page}页尺寸 {result.image.size} ≠ 期望 {expected_size}"
                )
            if len(result.regions) != expected_regions:
                failures.append(
                    f"第{page}页文字区域 {len(result.regions)} ≠ 期望 {expected_regions}"
                )
            if result.mono and result.image.mode != "L":
                failures.append(f"第{page}页是无彩色页，但输出模式是 {result.image.mode}")
            if not result.mono and result.image.mode != "RGB":
                failures.append(f"第{page}页是彩色页，但输出模式是 {result.image.mode}")
            for box in result.regions:
                if len(box) != 4 or not all(isinstance(value, int) for value in box):
                    failures.append(f"第{page}页区域格式异常：{box}")
                    break
                x0, y0, x1, y1 = box
                if not (0 <= x0 < x1 <= page_image.width and 0 <= y0 < y1 <= page_image.height):
                    failures.append(f"第{page}页区域越界：{box}")
                    break

            cached = baseline_cache_png(page, page_payload(page))
            if cached is None:
                entry["diff"] = {"error": "未找到旧缓存 PNG"}
                failures.append(f"第{page}页未找到旧缓存 PNG，无法做逐像素比较")
            else:
                with Image.open(cached) as handle:
                    handle.load()
                    cached_image = handle.copy()
                diff = pixel_diff(result.image, cached_image)
                entry["diff"] = diff
                entry["cache"] = str(cached)
                if "error" in diff:
                    failures.append(f"第{page}页与旧缓存不可比：{diff['error']}")
                elif diff["mean_abs"] >= 2.0:
                    failures.append(
                        f"第{page}页与旧缓存平均绝对差 {diff['mean_abs']:.3f} ≥ 2/255"
                    )

            boxes = enhancer.analyze_boxes(page_image)
            entry["analyze"] = {
                "candidates": len(boxes),
                "accepted": sum(1 for row in boxes if row["accepted"]),
                "keys": sorted(boxes[0].keys()) if boxes else [],
            }
            if entry["analyze"]["accepted"] != len(result.regions):
                failures.append(
                    f"第{page}页 analyze_boxes 采纳数 {entry['analyze']['accepted']} "
                    f"与 regions {len(result.regions)} 不一致"
                )
            (RUNS / f"boxes-{page:03d}.json").write_text(
                json.dumps(boxes, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            print(
                f"[第{page}页] {result.image.width}×{result.image.height} "
                f"模式 {result.image.mode} 区域 {len(result.regions)} "
                f"候选 {result.text_boxes} 耗时 {seconds:.2f}s "
                f"（art {result.timings['art']:.2f}s / det {result.timings['detect']:.2f}s / "
                f"text {result.timings['text']:.2f}s）显存峰值 {peak:.0f} MB"
            )
            if "mean_abs" in entry.get("diff", {}):
                print(
                    f"    与旧缓存：平均绝对差 {entry['diff']['mean_abs']:.4f}，"
                    f"最大绝对差 {entry['diff']['max_abs']:.0f}，"
                    f">8 的像素占比 {entry['diff']['gt8_ratio']:.4%}"
                )
            report["pages"].append(entry)

        # ------------------------------------------------ 对照：det_score_min=0.60
        print("\n对照：把 det_score_min 提到 0.60，统计被额外剔除的框")
        strict = enhance_mod.make_config(det_score_min=0.60, device=cfg.device, text_enable=False)
        strict_report: list[dict] = []
        for page in pages:
            with Image.open(sources[page]) as handle:
                page_image = handle.convert("RGB")
            loose = enhancer.analyze_boxes(page_image)
            strict_enhancer = clone_with_cfg(enhancer, strict)
            tight = strict_enhancer.analyze_boxes(page_image)
            dropped = [
                {
                    "box": row["box"],
                    "score": row["score"],
                    "white": row["white"],
                    "dark": row["dark"],
                    "size": row["size"],
                }
                for row in loose
                if row["accepted"] and row["score"] < strict.det_score_min
            ]
            accepted_strict = sum(1 for row in tight if row["accepted"])
            accepted_loose = sum(1 for row in loose if row["accepted"])
            print(
                f"  第{page}页：默认上限 {cfg.det_score_min} → 采纳 {accepted_loose}；"
                f"0.60 → 采纳 {accepted_strict}；被剔除 {len(dropped)} 个"
            )
            for row in dropped:
                print(
                    f"      剔除 {row['box']} 置信度 {row['score']:.4f} "
                    f"白 {row['white']:.3f} 黑 {row['dark']:.3f}"
                )
            strict_report.append(
                {
                    "page": page,
                    "accepted_default": accepted_loose,
                    "accepted_strict": accepted_strict,
                    "dropped": dropped,
                }
            )
        report["det_score_min_0_60"] = strict_report

        # ------------------------------------------------ 小检查
        if not args.skip_unit_checks:
            print("\n小检查：配置派生、路径洁净、彩色页、显存重试")
            run_unit_checks(enhance_mod, torch, Image, np, enhancer, failures, report)
            for key, value in report["unit_checks"].items():
                print(f"  {key}: {value}")

        # ------------------------------------------------ CPU 回落
        if not args.skip_cpu_check:
            print("\n验证 CPU 回落与中文提示")
            original_is_available = torch.cuda.is_available
            torch.cuda.is_available = lambda: False  # type: ignore[assignment]
            try:
                messages: list[str] = []
                cpu_cfg = enhance_mod.make_config(device="cuda", text_enable=False)
                cpu_enhancer = enhance_mod.Enhancer(cpu_cfg, log=messages.append)
                matched = [text for text in messages if "回落到 CPU" in text]
                print(f"  设备：{cpu_enhancer.device}，FP16：{cpu_enhancer._half}")
                for text in messages:
                    print(f"    [enhance] {text}")
                if cpu_enhancer.device != "cpu":
                    failures.append("CUDA 不可用时没有回落到 CPU")
                if not matched:
                    failures.append("CUDA 不可用时没有输出中文回落提示")
                if cpu_enhancer._half:
                    failures.append("CPU 上不应启用 FP16")
                with Image.open(sources[pages[0]]) as handle:
                    small = handle.convert("RGB").crop((0, 0, 96, 128))
                start = time.perf_counter()
                cpu_result = cpu_enhancer.enhance(small)
                cpu_seconds = time.perf_counter() - start
                ok_size = cpu_result.image.size == (small.width * 2, small.height * 2)
                print(
                    f"  小图 {small.size} → {cpu_result.image.size}，{cpu_seconds:.1f} 秒，"
                    f"模式 {cpu_result.image.mode}"
                )
                if not ok_size:
                    failures.append(f"CPU 小图输出尺寸 {cpu_result.image.size} 不是 2 倍")
                report["cpu_fallback"] = {
                    "device": cpu_enhancer.device,
                    "half": bool(cpu_enhancer._half),
                    "seconds": round(cpu_seconds, 2),
                    "size": list(cpu_result.image.size),
                    "messages": messages,
                }
                cpu_enhancer.close()
            finally:
                torch.cuda.is_available = original_is_available  # type: ignore[assignment]
    finally:
        enhancer.close()

    report["failures"] = failures
    (RUNS / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    print("\n=== 汇总 ===")
    for entry in report["pages"]:
        diff = entry.get("diff", {})
        mean = f"{diff['mean_abs']:.4f}" if "mean_abs" in diff else "n/a"
        worst = f"{diff['max_abs']:.0f}" if "max_abs" in diff else "n/a"
        print(
            f"第{entry['page']}页 {entry['size'][0]}×{entry['size'][1]} "
            f"区域 {entry['regions']}/{entry['expected_regions']} "
            f"平均差 {mean} 最大差 {worst} 耗时 {entry['seconds']}s"
        )
    if failures:
        print("\n未通过：")
        for item in failures:
            print(f"  - {item}")
        print(f"\n报告：{RUNS / 'report.json'}")
        return 1
    print(f"\n全部通过。报告：{RUNS / 'report.json'}")
    return 0


def clone_with_cfg(like, cfg):
    """共享已加载模型的轻量副本，只换配置（避免重复加载 100 MB 权重）。"""
    clone = object.__new__(type(like))
    clone.__dict__.update(like.__dict__)
    clone.cfg = cfg
    return clone


def run_unit_checks(enhance_mod, torch, Image, np, enhancer, failures, report) -> None:
    """不依赖样书的几条小检查：配置派生、路径洁净、彩色页、显存重试与错误文案。"""
    checks: dict[str, object] = {}

    # 1) 默认配置必须来自 app.config（不能自带第二套阈值）
    same = enhance_mod.DEFAULT_CONFIG.signature() == enhance_mod.app_config.DEFAULT_ENHANCE.signature()
    checks["config_derived_from_app_config"] = same
    if not same:
        failures.append("EnhanceConfig 默认值与 app.config.DEFAULT_ENHANCE 不一致")

    # 2) 代码里不允许出现开发期绝对路径
    source = Path(enhance_mod.__file__).read_text(encoding="utf-8")
    dirty = [needle for needle in ("D:\\lhy", "C:\\Users", "manga-engine") if needle in source]
    checks["no_dev_paths"] = not dirty
    if dirty:
        failures.append(f"app\\enhance.py 里出现了开发期绝对路径：{dirty}")

    # 3) 彩色页必须输出 RGB，无彩色页必须输出 L
    colored = np.zeros((80, 64, 3), dtype=np.uint8)
    colored[:, :, 0] = 210
    colored[:, :, 1] = 40
    colored[:, :, 2] = 90
    gray = np.full((80, 64, 3), 128, dtype=np.uint8)
    gray[10:20, 10:30] = 20
    cheap = enhance_mod.make_config(text_enable=False, device=enhancer.device)
    probe = clone_with_cfg(enhancer, cheap)
    colored_result = probe.enhance(Image.fromarray(colored))
    gray_result = probe.enhance(Image.fromarray(gray))
    checks["colored_mode"] = colored_result.image.mode
    checks["gray_mode"] = gray_result.image.mode
    if colored_result.mono or colored_result.image.mode != "RGB":
        failures.append(f"彩色页应输出 RGB，实际 mono={colored_result.mono} mode={colored_result.image.mode}")
    if not gray_result.mono or gray_result.image.mode != "L":
        failures.append(f"无彩色页应输出 L，实际 mono={gray_result.mono} mode={gray_result.image.mode}")

    # 4) 显存不足：分块 256 → 128 重试一次要成功，并把实际分块暴露出来
    retry = clone_with_cfg(enhancer, cheap)
    retry_log: list[str] = []
    retry._log = retry_log.append
    real_tiled = retry._art_tiled_resize

    def flaky(data, tile, target):
        if tile > 128:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real_tiled(data, tile, target)

    retry._art_tiled_resize = flaky
    small_page = Image.fromarray(gray)
    retry_result = retry.enhance(small_page)
    checks["oom_retry_log"] = retry_log
    checks["oom_retry_notes"] = retry_result.notes.get("art_tile"), retry_result.notes.get("art_tile_reduced")
    if retry_result.notes.get("art_tile") != 128:
        failures.append(f"显存不足重试后实际分块应为 128，实际 {retry_result.notes.get('art_tile')}")
    if not retry_result.notes.get("art_tile_reduced"):
        failures.append("显存不足缩小分块后没有在 notes 里标记 art_tile_reduced")
    if not any("分块 256 → 128" in line for line in retry_log):
        failures.append(f"显存不足时没有输出中文降块日志：{retry_log}")

    # 5) 一直不足时要给中文错误，而不是把 CUDA 原文抛给用户
    always = clone_with_cfg(enhancer, cheap)

    def boom(data, tile, target):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    always._art_tiled_resize = boom
    try:
        always.enhance(small_page)
    except RuntimeError as exc:
        checks["oom_error"] = str(exc)
        if "仍然显存不足" not in str(exc):
            failures.append(f"反复显存不足时的中文错误不清晰：{exc}")
    else:
        failures.append("密集显存不足时没有抛出错误")

    report["unit_checks"] = checks


if __name__ == "__main__":
    raise SystemExit(main())

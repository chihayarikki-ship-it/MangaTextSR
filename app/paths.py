# -*- coding: utf-8 -*-
"""目录解析。所有路径都从本文件位置推导，禁止出现机器绝对路径。"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent


def _env_override(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else None


RUNTIME = ROOT / "runtime"
RUNTIME_PYTHON = RUNTIME / "python"
DEPS = RUNTIME / "deps"
MODELS = RUNTIME / "models"
KFX_LIB = RUNTIME / "kfxlib"

DATA = _env_override("KFX_MANGA_DATA") or (ROOT / "data")
CACHE = DATA / "cache"
LOGS = DATA / "logs"
STATE = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "KFXMangaEnhancer"
OUTPUT_LOCKS = STATE / "output-locks"
DOCS = ROOT / "docs"
TESTS = ROOT / "tests"
BACKUPS = ROOT / "backups"


def ensure_dirs() -> None:
    for path in (DATA, CACHE, LOGS):
        path.mkdir(parents=True, exist_ok=True)


def python_exe(windowed: bool = False) -> Path:
    return RUNTIME_PYTHON / ("pythonw.exe" if windowed else "python.exe")


def setup_sys_path() -> None:
    """把 runtime（kfxlib / kpf2kfx / textbsr_arch）与 app 包根放进 sys.path。"""
    import sys

    for entry in (str(RUNTIME), str(ROOT)):
        if entry not in sys.path:
            sys.path.insert(0, entry)


PROFILES = ("kindle", "tablet-q90", "tablet-lossless", "tablet-png", "tablet-balanced")
SUPPORTED_INPUT_SUFFIXES = (".kfx", ".epub", ".mobi", ".azw3", ".cbz")
OUTPUT_SUFFIXES = (
    "_增强.kfx",
    "_平板4倍FP32_Q90.cbz",
    "_平板4倍FP32_快速无损PNG.cbz",
    "_平板4倍_画面与文字增强无损.cbz",
    "_平板4倍FP32_无损.cbz",
)


def is_supported_input(path: Path | str) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_INPUT_SUFFIXES


def format_output_dir(folder: Path, profile: str = "kindle") -> Path:
    if profile not in PROFILES:
        raise ValueError(f"不支持的制作模式：{profile}")
    subdir = "KFX" if profile == "kindle" else "CBZ"
    if folder.name.casefold() == subdir.casefold():
        return folder
    return folder / subdir


def default_output_dir(source: Path, profile: str = "kindle") -> Path:
    return source.parent / ("KFX" if profile == "kindle" else "CBZ")


def output_path_for(source: Path, output_dir: Path, profile: str = "kindle") -> Path:
    folder = format_output_dir(output_dir, profile)
    if profile == "kindle":
        suffix = "_增强.kfx"
    elif profile == "tablet-q90":
        suffix = "_平板4倍FP32_Q90.cbz"
    elif profile == "tablet-png":
        suffix = "_平板4倍FP32_快速无损PNG.cbz"
    elif profile == "tablet-balanced":
        suffix = "_平板4倍_画面与文字增强无损.cbz"
    else:
        suffix = "_平板4倍FP32_无损.cbz"
    return folder / (source.stem + suffix)


def input_args(argv) -> list[Path]:
    result = []
    for raw in list(argv or [])[1:]:
        text = str(raw).strip().strip('"').strip("'")
        if text and not text.startswith("-"):
            candidate = Path(text).expanduser()
            if candidate.is_dir() or is_supported_input(candidate):
                result.append(candidate)
    return result


def first_kfx_arg(argv) -> Path | None:
    """从命令行参数里挑出第一个受支持的漫画输入文件（.kfx / .epub / .mobi / .azw3 / .cbz）。

    拖到 exe 上、右键「打开方式」、或 shell 里把路径当参数传进来时，
    系统只是把路径塞进 argv；这里负责认出来（跳过 argv[0] 与 -开头的开关）。
    """
    for raw in list(argv or [])[1:]:
        text = str(raw).strip().strip('"').strip("'")
        if not text or text.startswith("-"):
            continue
        candidate = Path(text).expanduser()
        if is_supported_input(candidate):
            return candidate
    return None


def prune_logs(keep: int = 40, folder: Path | None = None) -> list[Path]:
    """只保留最近 `keep` 个日志，删除更早的；返回删掉的文件列表。

    日志是一任务一个文件，长期用下去会堆成几百个；这里在每次任务启动时收一下。
    """
    target = folder or LOGS
    try:
        files = [p for p in target.iterdir() if p.is_file() and p.suffix.lower() in (".log", ".txt")]
    except OSError:
        return []
    if len(files) <= keep:
        return []
    def _stamp(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    files.sort(key=_stamp, reverse=True)
    removed: list[Path] = []
    for path in files[max(0, keep) :]:
        try:
            path.unlink()
            removed.append(path)
        except OSError:
            continue
    return removed

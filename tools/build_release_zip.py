# -*- coding: utf-8 -*-
"""打包 GitHub Release 单文件成品 .zip（含 exe、源码、全部 4 个模型、kfxlib、deps 与自动引导脚本）。

用法：
    runtime\\python\\python.exe -B -X utf8 tools\\build_release_zip.py
"""
from __future__ import annotations

import hashlib
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOP_FOLDER = "KFX漫画增强工具"

INCLUDE_TOP_FILES = (
    "KFX漫画增强工具.exe",
    "README.md",
    "LICENSE",
    "requirements.txt",
)
INCLUDE_DIRS = (
    "app",
    "docs",
    "launcher",
    "tools",
    "tests",
    "runtime/models",
    "runtime/kfxlib",
    "runtime/deps",
)
INCLUDE_RUNTIME_FILES = (
    "runtime/kpf2kfx.py",
    "runtime/textbsr_arch.py",
    "runtime/THIRD_PARTY.md",
    "runtime/TextBSR_README.md",
    "runtime/PYTHON-LICENSE.txt",
)
SKIP_NAMES = {"__pycache__", "verify_runtime_report.json", "model_hashes.json", "enhance_runs"}
SKIP_EXTS = {".pyc", ".pyo"}


def read_version() -> str:
    cfg = (ROOT / "app" / "config.py").read_text(encoding="utf-8")
    m = re.search(r'APP_VERSION\s*=\s*"([^"]+)"', cfg)
    return m.group(1) if m else "dev"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_zip(out_dir: Path | None = None) -> Path:
    version = read_version()
    target_dir = out_dir or (ROOT.parent / "outputs" / "Release")
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / f"KFX漫画增强工具-v{version}-Win64.zip"
    if zip_path.exists():
        zip_path.unlink()

    count = 0
    raw_bytes = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        def add_file(path: Path) -> None:
            nonlocal count, raw_bytes
            if not path.is_file():
                raise FileNotFoundError(f"打包缺少必要文件：{path}")
            if path.suffix.lower() in SKIP_EXTS or path.name in SKIP_NAMES:
                return
            rel = path.relative_to(ROOT).as_posix()
            zf.write(path, f"{TOP_FOLDER}/{rel}")
            count += 1
            raw_bytes += path.stat().st_size

        for rel in INCLUDE_TOP_FILES + INCLUDE_RUNTIME_FILES:
            add_file(ROOT / rel)

        for rel_dir in INCLUDE_DIRS:
            base = ROOT / rel_dir
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file():
                    continue
                if any(part in SKIP_NAMES for part in p.relative_to(ROOT).parts):
                    continue
                if p.suffix.lower() in SKIP_EXTS:
                    continue
                add_file(p)

    zip_mb = zip_path.stat().st_size / 1048576
    sha = file_sha256(zip_path)
    print(f"PACKED_FILES={count}  RAW_MB={raw_bytes / 1048576:.2f}  ZIP_MB={zip_mb:.2f}")
    print(f"ZIP_PATH={zip_path}")
    print(f"ZIP_SHA256={sha}")
    return zip_path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    build_zip(out)

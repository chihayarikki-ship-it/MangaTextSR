# -*- coding: utf-8 -*-
"""可续接缓存：键计算、原子写入、读取校验、任务锁。

缓存目录布局（见 docs/模块契约.md 第 7 节）：

    data\\cache\\<source_sha256 前 20 位>\\<key>.png
    data\\cache\\<source_sha256 前 20 位>\\<key>.json
    data\\cache\\<source_sha256 前 20 位>\\.lock

设计要点：
* 只有“页原始字节 + 完整配方”完全相同才复用，任何参数或模型变化都会自动失效；
* 先写 PNG 再写 JSON，JSON 存在即代表这一页完整，进程被杀也不会留下半成品；
* 读取时重新校验 PNG 的 SHA-256 与尺寸，校验不过就当作未命中重算，绝不把坏缓存塞进成书。
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import config, imageutils, paths

log = logging.getLogger(__name__)

CHUNK = 4 * 1024 * 1024


# ------------------------------------------------------------------ 哈希


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | os.PathLike[str], *, cancel_check=None) -> str:
    digest = hashlib.sha256()
    if cancel_check is not None:
        cancel_check()
    with open(path, "rb") as handle:
        while True:
            if cancel_check is not None:
                cancel_check()
            chunk = handle.read(CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    if cancel_check is not None:
        cancel_check()
    return digest.hexdigest()


# ------------------------------------------------------------------ 原子写入


def _fsync_replace(tmp: Path, final: Path) -> None:
    # 用可写句柄 fsync，只读句柄在 Windows 上会 EBADF。
    with open(tmp, "rb+") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, final)


def atomic_write_bytes(path: Path, data: bytes, *, cancel_check=None) -> None:
    """写到同目录临时文件再原子替换，避免断电/取消留下半截文件。"""
    if cancel_check is not None:
        cancel_check()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as handle:
            view = memoryview(data)
            for start in range(0, len(data), CHUNK):
                if cancel_check is not None:
                    cancel_check()
                handle.write(view[start:start + CHUNK])
        if cancel_check is not None:
            cancel_check()
        _fsync_replace(tmp, path)
        if cancel_check is not None:
            cancel_check()
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_json_atomic(path: Path, value: Any) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False).encode("utf-8")
    atomic_write_bytes(path, payload)


def _read_bounded(path: Path, maximum: int) -> bytes:
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > maximum:
            raise ValueError(f"文件超出 {maximum:,} 字节预算")
        # 按实际长度申请缓冲；多读一字节用于发现并发增长，始终不超过上限+1。
        payload = stream.read(size + 1)
        if len(payload) > size:
            raise ValueError("读取期间文件长度发生变化")
        return payload


def read_json(path: Path, default: Any = None, *, max_bytes: int | None = None) -> Any:
    try:
        if max_bytes is not None:
            payload = _read_bounded(path, max_bytes)
            return json.loads(payload.decode("utf-8"))
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, ValueError) as exc:
        log.warning("读取 JSON 失败 %s：%s", path, exc)
        return default


# ------------------------------------------------------------------ 配方与键


def recipe(cfg: config.EnhanceConfig) -> dict:
    """进入缓存键的全部影响因素。新增「改变增强结果」的参数必须加到这里，否则旧缓存会被错误复用。

    注意：JPEG 编码参数（质量/子采样/渐进/灰度/熵优化）**故意不在这里**——
    缓存存的是增强后的 PNG，编码是最后一步，换编码档位时应该复用缓存、只重新编码，
    而不是把几十分钟的推理重做一遍。编码档位写在输出记录里（`encode` 字段）。
    """
    return {
        "cache_schema": config.CACHE_SCHEMA,
        "pipeline_version": config.PIPELINE_VERSION,
        "detector_config_sha256": file_sha256(paths.DEPS / "rapidocr_onnxruntime/config.yaml") if (paths.DEPS / "rapidocr_onnxruntime/config.yaml").is_file() else "built-in-defaults",
        "enhance": cfg.signature(),
        "models": {m["file"]: m["sha256"] for m in config.MODELS},
        "art": {
            "model": None if cfg.source_art else cfg.art_model,
            "source_art": bool(cfg.source_art),
            "tile": config.ART_TILE,
            "pad": config.ART_PAD,
            "out_scale": float(cfg.output_scale),
        },
        "mono_tolerance": config.MONO_CHANNEL_TOLERANCE,
    }


def encode_profile(encoding="jpeg", profile="kindle") -> dict:
    """当前使用的页面编码档位（写进输出记录，方便追溯与复现）。"""
    if profile != "kindle":
        q90 = profile == "tablet-q90"
        if profile == "tablet-balanced":
            return {"profile": profile, "mode": "png-fast", "lossless": True,
                    "art_model": config.TABLET_ART_MODEL_FILE, "quality": None,
                    "output_scale": 4, "fp16": False, "jpeg_intermediate": False}
        if profile == "tablet-png":
            return {"profile": profile, "mode": "png-fast", "lossless": True, "quality": None,
                    "output_scale": 4, "fp16": False, "jpeg_intermediate": False}
        return {"profile": profile, "mode": "webp-q90" if q90 else "lossless-small",
                "quality": 90 if q90 else None, "lossless": profile == "tablet-lossless",
                "output_scale": 4, "fp16": False, "jpeg_intermediate": False}
    return {
        "mode": encoding,
        "lossless_reference": "current-jpeg-decoded-pixels" if encoding == "lossless-small" else "",
        "jpeg_quality": config.JPEG_QUALITY,
        "jpeg_subsampling": config.JPEG_SUBSAMPLING,
        "jpeg_progressive": config.JPEG_PROGRESSIVE,
        "jpeg_optimize": config.JPEG_OPTIMIZE,
        "grayscale_when_mono": config.GRAYSCALE_WHEN_MONO,
    }


def recipe_digest(recipe_dict: dict) -> str:
    blob = json.dumps(recipe_dict, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def page_key(recipe_dict: dict, raw_sha256: str) -> str:
    """key = sha256(配方 JSON + 页原始字节哈希)。"""
    body = json.dumps(recipe_dict, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(body + raw_sha256.encode("ascii")).hexdigest()


# ------------------------------------------------------------------ 缓存条目


@dataclass
class CacheEntry:
    key: str
    png_path: Path
    png_bytes: bytes
    sha256: str
    size: tuple[int, int]
    regions: list[list[int]]
    mono: bool
    text_boxes: int
    seconds: float
    # 已完成哈希/尺寸校验并解码的本页，避免调用方再解码同一份 PNG。
    image: Any = field(default=None, repr=False, compare=False)


class PageCache:
    """按书分目录的页级缓存。"""

    def __init__(self, source_sha256: str, recipe_dict: dict, root: Path | None = None) -> None:
        self.source_sha256 = source_sha256
        self.recipe = recipe_dict
        self.recipe_digest = recipe_digest(recipe_dict)
        self.root = (root or paths.CACHE) / source_sha256[:20]

    # -- 路径 ---------------------------------------------------------
    def png_path(self, key: str) -> Path:
        return self.root / f"{key}.png"

    def meta_path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    # -- 读 -----------------------------------------------------------
    def lookup(self, key: str, *, expected_size: tuple[int, int] | None = None) -> CacheEntry | None:
        png = self.png_path(key)
        meta = self.meta_path(key)
        if not (png.is_file() and meta.is_file()):
            return None
        info = read_json(meta, None, max_bytes=config.MAX_CACHE_METADATA_BYTES)
        if not isinstance(info, dict):
            log.info("缓存元数据不可读，重新计算：%s", meta.name)
            return None
        if info.get("cache_schema") != config.CACHE_SCHEMA:
            log.info("缓存结构版本不同，重新计算：%s", meta.name)
            return None
        if info.get("recipe") != self.recipe_digest:
            log.info("缓存配方不同，重新计算：%s", meta.name)
            return None
        try:
            # L/RGB PNG 不应超过解码像素预算对应的原始 RGBA 字节量及少量头开销。
            maximum_bytes = config.MAX_DECODE_PIXELS * 4 + 1024 * 1024
            data = _read_bounded(png, maximum_bytes)
        except (OSError, ValueError) as exc:
            log.warning("缓存图片读取失败 %s：%s", png.name, exc)
            return None
        actual = bytes_sha256(data)
        if actual != info.get("sha256"):
            log.warning("缓存图片哈希不符，重新计算：%s", png.name)
            return None
        try:
            from PIL import Image

            with Image.open(io.BytesIO(data)) as handle:
                size = handle.size
                imageutils.check_decode_size(size)
                if handle.format != "PNG" or handle.mode not in ("L", "RGB") or "transparency" in handle.info:
                    log.warning("缓存图片类型/透明度无效，重新计算：%s", png.name)
                    return None
                declared = info.get("size")
                if (not isinstance(declared, (list, tuple)) or len(declared) != 2
                        or any(type(value) is not int for value in declared) or tuple(declared) != size):
                    log.warning("缓存尺寸与记录不符，重新计算：%s", png.name)
                    return None
                if expected_size is not None and size != tuple(expected_size):
                    log.warning("缓存尺寸与源页放大目标不符，重新计算：%s", png.name)
                    return None
                handle.load()
                decoded = handle.copy()
        except Exception as exc:  # 损坏的 PNG 只当作未命中
            log.warning("缓存图片损坏 %s：%s", png.name, exc)
            return None
        mono = info.get("mono", False)
        if type(mono) is not bool or (mono and not imageutils.is_gray(decoded)):
            log.warning("缓存灰阶标记与实际图片不符，重新计算：%s", png.name)
            return None
        try:
            regions = [[int(v) for v in box] for box in (info.get("regions") or [])]
            text_boxes = int(info.get("text_boxes", 0))
            seconds = float(info.get("seconds", 0.0))
            if text_boxes < 0 or not math.isfinite(seconds) or seconds < 0:
                raise ValueError("计数/耗时必须为非负有限值")
        except (TypeError, ValueError, OverflowError) as exc:
            # 元数据被手改/写坏时只是未命中，不能让整本书崩在这里
            log.warning("缓存元数据字段损坏，重新计算：%s（%s）", meta.name, exc)
            return None
        return CacheEntry(
            key=key,
            png_path=png,
            png_bytes=data,
            sha256=actual,
            size=(int(size[0]), int(size[1])),
            regions=regions,
            mono=mono,
            text_boxes=text_boxes,
            seconds=seconds,
            image=decoded,
        )

    # -- 写 -----------------------------------------------------------
    def store(
        self,
        key: str,
        png_bytes: bytes,
        size: tuple[int, int],
        regions: list[list[int]],
        mono: bool,
        text_boxes: int,
        seconds: float,
    ) -> CacheEntry:
        self.ensure()
        png = self.png_path(key)
        atomic_write_bytes(png, png_bytes)
        sha = bytes_sha256(png_bytes)
        info = {
            "cache_schema": config.CACHE_SCHEMA,
            "recipe": self.recipe_digest,
            "recipe_body": self.recipe,
            "sha256": sha,
            "size": [int(size[0]), int(size[1])],
            "regions": [[int(v) for v in box] for box in regions],
            "mono": bool(mono),
            "text_boxes": int(text_boxes),
            "seconds": round(float(seconds), 3),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        write_json_atomic(self.meta_path(key), info)
        return CacheEntry(
            key=key,
            png_path=png,
            png_bytes=png_bytes,
            sha256=sha,
            size=(int(size[0]), int(size[1])),
            regions=info["regions"],
            mono=bool(mono),
            text_boxes=int(text_boxes),
            seconds=float(seconds),
        )

    # -- 维护 ---------------------------------------------------------
    def entries(self) -> list[Path]:
        return sorted(self.root.glob("*.png")) if self.root.is_dir() else []

    def size_bytes(self) -> int:
        total = 0
        for path in self.root.glob("*") if self.root.is_dir() else []:
            try:
                total += path.stat().st_size
            except OSError:
                pass
        return total


# ------------------------------------------------------------------ 任务锁


class LockBusy(RuntimeError):
    """同一个缓存目录已经有别的进程在写。"""


class CacheUnavailable(LockBusy):
    """锁目录/元数据无法写入；区别于已有任务真正持锁。"""


class CacheLock:
    """进程级排他锁：进程崩溃时操作系统自动释放，不会留下永久死锁。

    Windows 下用 msvcrt.locking 锁住 1 个字节；其他平台退化为 O_EXCL 文件锁。
    """

    def __init__(self, root: Path, *, probe: bool = False) -> None:
        self.path = Path(root) / ".lock"
        self._handle: Any = None
        self._probe = probe

    def acquire(self) -> None:
        for attempt in range(3):
            try:
                if not self._probe:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                handle = open(self.path, "rb" if self._probe else "a+b")
                break
            except FileNotFoundError as exc:
                if self._probe:
                    return
                if attempt == 2:
                    raise CacheUnavailable(f"缓存目录正被清理，请重试：{self.path.parent}") from exc
            except OSError as exc:
                raise CacheUnavailable(f"无法打开任务锁：{self.path}（{exc}）") from exc
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:  # pragma: no cover - 该工具只在 Windows 发布
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise LockBusy(f"另一任务正在处理同一本书（锁文件 {self.path}）") from exc
        if self._probe:
            self._handle = handle
            return
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(
                json.dumps(
                    {"pid": os.getpid(), "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                    ensure_ascii=False,
                ).encode("utf-8")
            )
            handle.flush()
        except OSError as exc:
            # 写不了锁内容就当拿锁失败，别留一个状态不明的句柄
            handle.close()
            raise CacheUnavailable(f"初始化锁文件失败：{self.path}（{exc}）") from exc
        self._handle = handle

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            handle.close()

    def __enter__(self) -> "CacheLock":
        self.acquire()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()


def prune_obsolete_cache(
    cache_root: Path | None = None,
    current_version: str | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """扫描并清理旧流水线版本（!= current_version）的缓存条目，跳过正在持锁的书籍目录。"""
    root = Path(cache_root or paths.CACHE)
    keep_ver = str(current_version or config.PIPELINE_VERSION)
    summary: dict[str, Any] = {
        "current_version": keep_ver,
        "dry_run": bool(dry_run),
        "books_scanned": 0,
        "books_locked": 0,
        "books_removed": 0,
        "entries_obsolete": 0,
        "entries_kept": 0,
        "bytes_freed": 0,
        "failed_files": 0,
    }
    if not root.is_dir():
        return summary
    try:
        resolved_root = root.resolve()
        folders = [
            p for p in root.iterdir()
            if p.is_dir() and not p.is_symlink() and not p.is_junction() and p.resolve().parent == resolved_root
        ]
    except OSError:
        return summary

    for folder in folders:
        summary["books_scanned"] += 1
        lock = CacheLock(folder, probe=True)
        try:
            lock.acquire()
        except Exception:  # noqa: BLE001 - 锁被占用时跳过，绝不打断正在运行的任务
            summary["books_locked"] += 1
            continue
        try:
            obsolete_pairs: list[tuple[Path, Path]] = []
            kept_any = False
            for meta in folder.glob("*.json"):
                if meta.is_symlink() or not meta.is_file():
                    continue
                info = read_json(meta, None, max_bytes=config.MAX_CACHE_METADATA_BYTES)
                ver = (info.get("recipe_body") or {}).get("pipeline_version") if isinstance(info, dict) else None
                if ver == keep_ver:
                    summary["entries_kept"] += 1
                    kept_any = True
                else:
                    obsolete_pairs.append((meta, meta.with_suffix(".png")))
            # 孤立 PNG（没有对应 JSON 的半成品或坏缓存）也归入可清理项
            known_pngs = {p.name for p in folder.glob("*.json")}
            orphan_pngs = [
                p for p in folder.glob("*.png")
                if not p.is_symlink() and p.is_file() and (p.stem + ".json") not in known_pngs
            ]

            for meta, png in obsolete_pairs:
                summary["entries_obsolete"] += 1
                for item in (png, meta):
                    if not item.exists() or item.is_symlink():
                        continue
                    try:
                        size = item.stat().st_size
                    except OSError:
                        size = 0
                    if dry_run:
                        summary["bytes_freed"] += size
                    else:
                        try:
                            item.unlink()
                            summary["bytes_freed"] += size
                        except OSError:
                            summary["failed_files"] += 1
            for png in orphan_pngs:
                summary["entries_obsolete"] += 1
                try:
                    size = png.stat().st_size
                except OSError:
                    size = 0
                if dry_run:
                    summary["bytes_freed"] += size
                else:
                    try:
                        png.unlink()
                        summary["bytes_freed"] += size
                    except OSError:
                        summary["failed_files"] += 1
            # 若该书目录已无任何有效缓存文件，删掉空目录（先放锁再删）
            should_drop_dir = not kept_any and bool(obsolete_pairs or orphan_pngs)
        finally:
            lock.release()
        if should_drop_dir:
            if dry_run:
                summary["books_removed"] += 1
            else:
                try:
                    lock_file = folder / ".lock"
                    if lock_file.exists() and not lock_file.is_symlink():
                        try:
                            os.chmod(lock_file, 0o666)
                        except OSError:
                            pass
                        lock_file.unlink(missing_ok=True)
                    if not any(folder.iterdir()):
                        folder.rmdir()
                        summary["books_removed"] += 1
                except OSError:
                    pass
    return summary

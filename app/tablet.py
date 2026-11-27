"""平板 CBZ 适配器：复用原流水线，负责逐页编码、顺序直写暂存 CBZ 与并发验证。"""
from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
import shutil
import uuid
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image, ImageChops
from . import bookio, cache, config, imageutils, kfxio


def pixel_hash(image, cancel_check=None):
    """按 RGB 归一化计算像素 SHA-256（灰阶用 OpenCV SIMD 扩展，与原 PIL 口径逐字节一致）。"""
    digest = hashlib.sha256(f"RGB:{image.width}:{image.height}:".encode("ascii"))
    mode = image.mode
    if mode in ("RGB", "L"):
        import cv2

        arr = np.asarray(image)
        for top in range(0, image.height, 512):
            if cancel_check:
                cancel_check()
            band = arr[top : min(top + 512, image.height)]
            if mode == "L":
                digest.update(cv2.cvtColor(band, cv2.COLOR_GRAY2RGB))
            else:
                digest.update(np.ascontiguousarray(band))
        return digest.hexdigest()
    for top in range(0, image.height, 128):
        if cancel_check:
            cancel_check()
        with image.crop((0, top, image.width, min(top + 128, image.height))) as band:
            with band.convert("RGB") as rgb:
                digest.update(rgb.tobytes())
    return digest.hexdigest()


WEBP_MAX_SIDE = 16383


def limit_gray_detail(image, original, cancel_check):
    """以原图的 Lanczos 放大为参考，限制模型生成的异常明暗跳变。"""
    with original.convert("L") as gray:
        for top in range(0, image.height, 128):
            cancel_check()
            bottom = min(top + 128, image.height)
            scale = gray.height / image.height
            region = (0, top * scale, gray.width, bottom * scale)
            box = (0, top, image.width, bottom)
            with gray.resize((image.width, bottom - top), Image.Resampling.LANCZOS, box=region) as reference:
                with reference.point(lambda x: max(0, x - 12)) as low, reference.point(lambda x: min(255, x + 12)) as high:
                    with image.crop(box) as patch, ImageChops.lighter(patch, low) as raised:
                        with ImageChops.darker(raised, high) as limited:
                            image.paste(limited, box)


def check_webp_size(long_side, page=None):
    if long_side > WEBP_MAX_SIDE:
        prefix = f"第 {page} 页" if page is not None else "页面"
        raise ValueError(f"{prefix}增强后长边为 {long_side:g} 像素，超过 WebP 上限 {WEBP_MAX_SIDE}。请选择平板无损模式以 PNG 保存。")


def encode_page(image, profile, cancel_check):
    cancel_check()
    lossless = profile in ("tablet-lossless", "tablet-png", "tablet-balanced")
    data, fmt = None, "webp"
    if profile in ("tablet-png", "tablet-balanced"):
        data, fmt = imageutils.fast_png(image), "png"
    elif not lossless or max(image.size) <= WEBP_MAX_SIDE:
        check_webp_size(max(image.size))
        method = 4 if lossless else 2
        with io.BytesIO() as buffer:
            image.save(buffer, format="WEBP", lossless=lossless, quality=90, method=method)
            data = buffer.getvalue()
    cancel_check()
    if profile == "tablet-lossless":
        png = kfxio._encode_png(image)
        cancel_check()
        if data is None or len(png) < len(data):
            data, fmt = png, "png"
    with Image.open(io.BytesIO(data)) as decoded:
        decoded.load()
        if decoded.size != image.size:
            raise kfxio.ValidationError("编码后图片尺寸发生变化")
        pixels = pixel_hash(decoded, cancel_check)
    if lossless and pixels != pixel_hash(image, cancel_check):
        raise kfxio.ValidationError("无损编码后的像素不一致")
    cancel_check()
    return data, fmt, pixels


class TabletBook:
    """与 pipeline 的书籍写出协议兼容；顺序流式直写暂存 CBZ，避免整本二次搬运。"""

    def __init__(self, source, output, profile, require_space):
        self.original = bookio.open_source_book(source)
        self.output = Path(output)
        self.profile = profile
        self.require_space = require_space
        self._staging_path: Path | None = None
        self._staging_zip: zipfile.ZipFile | None = None
        self._next_index = 1
        self._written_indexes: set[int] = set()
        self.manifest = []
        self.metadata = {}
        self._cancel = None

    def __getattr__(self, name):
        return getattr(self.original, name)

    def open(self, *args, **kwargs):
        self._cancel = kwargs.get("cancel_check")
        kwargs["regenerate_identity"] = False
        info = self.original.open(*args, **kwargs)
        self.metadata = {"Title": str(info.title or self.original.path.stem), "Writer": str(info.authors or ""),
                         "PageCount": str(info.pages), "Notes": f"4x {config.TABLET_ART_MODEL_FILE} + TextBSR; {self.profile}"}
        underlying = getattr(self.original, "book", None)
        get = getattr(underlying, "get_metadata_value", lambda *a, **kw: None)
        language = get("language")
        if language:
            self.metadata["LanguageISO"] = str(language)
        for key in ("reading_direction", "page-progression-direction", "direction"):
            direction = str(get(key) or "").casefold()
            if direction in ("rtl", "right-to-left"):
                self.metadata["Manga"] = "YesAndRightToLeft"
                break
            if direction in ("ltr", "left-to-right"):
                self.metadata["Manga"] = "No"
                break
        return info

    def _checkpoint(self):
        if self._cancel:
            self._cancel()

    def _metadata_bytes(self) -> bytes:
        root = ET.Element("ComicInfo")
        for key, value in self.metadata.items():
            ET.SubElement(root, key).text = value
        return ET.tostring(root, encoding="utf-8", xml_declaration=True)

    def _ensure_staging_zip(self) -> zipfile.ZipFile:
        if self._staging_zip is None:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self._staging_path = self.output.parent / f".cbz-pages-{uuid.uuid4().hex}.tmp"
            self._staging_zip = zipfile.ZipFile(
                self._staging_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True
            )
            self._staging_zip.writestr("ComicInfo.xml", self._metadata_bytes())
        return self._staging_zip

    def _write_stream(self, archive: zipfile.ZipFile, name: str, data: bytes) -> None:
        self._checkpoint()
        if len(data) <= 8 * 1024 * 1024:
            archive.writestr(name, data)
            self._checkpoint()
            return
        view = memoryview(data)
        with archive.open(name, "w", force_zip64=True) as destination:
            for start in range(0, len(data), 4 * 1024 * 1024):
                self._checkpoint()
                destination.write(view[start : start + 4 * 1024 * 1024])

    def _flush_untouched_until(self, stop_index: int) -> None:
        if self._next_index >= stop_index:
            return
        archive = self._ensure_staging_zip()
        all_pages = self.pages()
        while self._next_index < stop_index:
            self._checkpoint()
            ref = all_pages[self._next_index - 1]
            data = self.original.page_bytes(ref)
            with Image.open(io.BytesIO(data)) as image:
                fmt = {"JPEG": "jpg", "PNG": "png", "GIF": "gif", "WEBP": "webp"}.get(image.format)
                if not fmt:
                    raise kfxio.ValidationError("未增强页格式不支持")
                size = list(image.size)
            name = f"{ref.index:04d}.{fmt}"
            archive.writestr(name, data)
            row = {"name": name, "size": size, "bytes": len(data), "sha256": cache.bytes_sha256(data),
                   "page": ref.index, "format": fmt, "pixels_sha256": "", "untouched": True}
            self.manifest.append(row)
            self._next_index += 1

    def prepare_page_image(self, image, prepared_png=None):
        """纯 CPU 编码与像素指纹计算（线程安全，不碰暂存 ZIP 或清单）。"""
        if prepared_png is None:
            return encode_page(image, self.profile, self._checkpoint)
        return prepared_png, "png", pixel_hash(image, self._checkpoint)

    def set_page_image(self, ref, image, encoding="jpeg", mono=None, prepared_png=None, encoded=None):
        if ref.index < self._next_index:
            raise kfxio.ValidationError(f"CBZ 页面写出顺序异常：第 {ref.index} 页晚于第 {self._next_index} 页")
        if encoded is not None:
            data, fmt, pixels = encoded
        elif prepared_png is None:
            data, fmt, pixels = encode_page(image, self.profile, self._checkpoint)
        else:
            # verify() decodes the staged archive and compares against this pixel hash.
            data, fmt, pixels = prepared_png, "png", pixel_hash(image, self._checkpoint)
        self.require_space(self.output.parent, len(data) * 2)
        self._flush_untouched_until(ref.index)
        archive = self._ensure_staging_zip()
        name = f"{ref.index:04d}.{fmt}"
        self._write_stream(archive, name, data)
        row = {"name": name, "size": list(image.size), "format": fmt, "pixels_sha256": pixels,
               "bytes": len(data), "sha256": cache.bytes_sha256(data), "page": ref.index, "resource": ref.name}
        self.manifest.append(row)
        self._written_indexes.add(ref.index)
        self._next_index = ref.index + 1
        return row.copy()

    def sync_thumbnail(self, ref, image):
        return None  # CBZ 使用正文首图，不另生成低分辨率缩略图。

    def write_single_kfx(self, target, *, before_write=None):
        """名称兼容原 pipeline 写出协议，补齐剩余未增强页后原子移交为候选 CBZ。"""
        all_pages = self.pages()
        trailing_bytes = sum(
            len(self.original.page_bytes(ref)) for ref in all_pages[self._next_index - 1 :]
        )
        estimate = trailing_bytes + 65536 + len(all_pages) * 512
        if before_write:
            before_write(estimate)
        self._ensure_staging_zip()
        self._flush_untouched_until(len(all_pages) + 1)
        assert self._staging_zip is not None and self._staging_path is not None
        self._staging_zip.close()
        self._staging_zip = None
        staging = self._staging_path
        self._staging_path = None
        self._checkpoint()
        target_path = Path(target)
        try:
            os.replace(staging, target_path)
        except OSError:
            shutil.move(str(staging), str(target_path))
        return target_path.stat().st_size

    def close(self):
        try:
            self.original.close()
        finally:
            if self._staging_zip is not None:
                try:
                    self._staging_zip.close()
                except OSError:
                    pass
                self._staging_zip = None
            if self._staging_path is not None:
                try:
                    if self._staging_path.exists():
                        self._staging_path.unlink()
                except OSError:
                    pass
                self._staging_path = None


def _verify_entry(row: dict, data: bytes, cancel_check) -> None:
    if cancel_check:
        cancel_check()
    if cache.bytes_sha256(data) != row["sha256"]:
        raise kfxio.ValidationError("CBZ 页面数据哈希不一致")
    with Image.open(io.BytesIO(data)) as image:
        imageutils.check_decode_size(image.size)
        if list(image.size) != row["size"] or image.format.lower().replace("jpeg", "jpg") != row["format"]:
            raise kfxio.ValidationError("CBZ 图片尺寸或实际格式不一致")
        image.load()
        if row.get("pixels_sha256") and pixel_hash(image, cancel_check) != row["pixels_sha256"]:
            raise kfxio.ValidationError("CBZ 图片解码像素不一致")
    if cancel_check:
        cancel_check()


def verify(candidate, manifest, metadata, source_sha256, source_path, cancel_check=None):
    def check():
        if cancel_check:
            cancel_check()
    check()
    if cache.file_sha256(Path(source_path), cancel_check=check) != source_sha256:
        raise kfxio.ValidationError("处理期间原文件发生变化")
    workers = max(1, min(8, os.cpu_count() or 4, len(manifest) or 1))
    with zipfile.ZipFile(candidate) as archive:
        wanted = ["ComicInfo.xml"] + [row["name"] for row in manifest]
        if archive.namelist() != wanted:
            raise kfxio.ValidationError("CBZ 页序、数量或文件列表不一致")
        if archive.getinfo("ComicInfo.xml").file_size > 65536:
            raise kfxio.ValidationError("CBZ 元数据过大")
        actual = ET.fromstring(archive.read("ComicInfo.xml"))
        if {element.tag: element.text or "" for element in actual} != metadata:
            raise kfxio.ValidationError("CBZ 书名、阅读方向等元数据不一致")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            inflight: deque = deque()
            try:
                for row in manifest:
                    check()
                    name = row["name"]
                    if Path(name).name != name or "\\" in name:
                        raise kfxio.ValidationError("CBZ 页面路径无效")
                    header = archive.getinfo(name)
                    if header.file_size != row["bytes"] or header.file_size > config.MAX_DECODE_PIXELS * 4 + 1048576:
                        raise kfxio.ValidationError("CBZ 页面字节数不符或超出预算")
                    data = archive.read(name)  # read 同时校验 CRC，所有条目均读取验证。
                    inflight.append(pool.submit(_verify_entry, row, data, check))
                    if len(inflight) >= workers:
                        inflight.popleft().result()
                while inflight:
                    check()
                    inflight.popleft().result()
            except Exception:
                for pending in inflight:
                    pending.cancel()
                raise
    return {"input_unchanged": True, "page_count": len(manifest), "page_images_decoded": len(manifest),
            "page_order_and_references": True, "page_order_verified": True, "reading_direction_matches": True,
            "archive_crc_verified": True, "images_checked": len(manifest), "thumbnail_images_decoded": 0,
            "reading_direction": metadata.get("Manga", "reader-default"),
            "page_pixels_checked": sum(bool(row.get("pixels_sha256")) for row in manifest),
            "untouched_checked": sum(bool(row.get("untouched")) for row in manifest),
            "container_bytes": Path(candidate).stat().st_size, "kindle_device_tested": False,
            "tablet_device_tested": False, "kfx_navigation_preserved": False}

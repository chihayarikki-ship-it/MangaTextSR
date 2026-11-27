# -*- coding: utf-8 -*-
"""KFX 适配层：解析、换图、缩略图、导航快照、重新解析校验。

这一层只做“容器与结构”的事，不碰模型推理。它必须在任何时刻保证：

1. 只替换正文页图片资源（$164 的 $165 → $417 字节），不动页序、section、阅读方向、目录树；
2. 替换图片后同步资源描述里的像素宽高（$422/$423）与格式（$161/$162），否则 Kindle 会按错误尺寸布局；
3. 缩略图资源同步刷新，保持它原本的像素尺寸（锁屏与书架显示用）；
4. 发布前重新解析候选文件，逐项核对页序、导航结构、图片字节与尺寸。

注：导入 kfxlib 之前必须先装 calibre 桩，见 `_bootstrap()`。
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import random
import re
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from . import cache, config, imageutils, paths
from .control import JobCancelled

log = logging.getLogger(__name__)

# 这些片段类型装的是原始图片/字体字节，内容本来就要变，不参与结构比对。
RAW_FRAGMENT_TYPES = {"$417", "$418"}
# 资源描述里允许我们改写的字段：格式符号、MIME、像素宽高。
MUTABLE_RESOURCE_FIELDS = {"$161", "$162", "$422", "$423"}
JPEG_SYMBOL = "$285"
JPEG_MIME = "image/jpg"
PAGE_ENCODINGS = {
    "jpeg": (JPEG_SYMBOL, (JPEG_MIME, "image/jpeg"), "JPEG"),
    "png": ("$284", ("image/png",), "PNG"),
}
SUPPORTED_SOURCE_SYMBOLS = {"$285", "$284", "$286"}  # jpg / png / gif


class KfxError(RuntimeError):
    """KFX 处理的通用错误（用户可见中文消息）。"""


class UnsupportedBook(KfxError):
    """结构不受支持（多容器、DRM、分块图片等）。"""


class ReflowableBook(UnsupportedBook):
    """按屏幕重排的文字书，不适合整页图增强。"""


class ValidationError(KfxError):
    """发布前校验失败。"""


# ------------------------------------------------------------------ 引导


def _bootstrap() -> tuple[Any, Any, Any, Any]:
    """按正确顺序导入 kfxlib。返回 (YJ_Book, YJ_Metadata, IonBLOB, IS)。"""
    paths.setup_sys_path()
    try:
        import kpf2kfx

        kpf2kfx.install_calibre_stub()
    except Exception as exc:  # 没有桩时 kfxlib 会因为 calibre 裸导入失败
        raise KfxError(f"初始化 KFX 解析组件失败：{exc}") from exc
    try:
        from kfxlib import YJ_Book, YJ_Metadata
        from kfxlib.ion import IonBLOB, IS
    except Exception as exc:
        raise KfxError(f"导入 KFX 解析组件失败：{exc}") from exc
    return YJ_Book, YJ_Metadata, IonBLOB, IS


_YJ_BOOK = None
_YJ_METADATA = None
_ION_BLOB = None
_ION_SYMBOL = None


def _kfx():
    global _YJ_BOOK, _YJ_METADATA, _ION_BLOB, _ION_SYMBOL
    if _YJ_BOOK is None:
        _YJ_BOOK, _YJ_METADATA, _ION_BLOB, _ION_SYMBOL = _bootstrap()
    return _YJ_BOOK, _YJ_METADATA, _ION_BLOB, _ION_SYMBOL


# ------------------------------------------------------------------ 数据结构


@dataclass
class PageRef:
    """一页正文图（阅读顺序）。"""

    index: int  # 1 起
    fid: Any  # $164 资源描述 fid
    location: str  # $165 原始字节定位符
    size: tuple[int, int]  # 原图像素宽高
    symbol: str  # $161 格式符号
    section: str | None = None
    thumbnail_fid: Any = None

    @property
    def name(self) -> str:
        return str(self.fid)


@dataclass
class BookInfo:
    path: Path
    pages: int = 0
    title: str = ""
    authors: str = ""
    cde_content_type: str = ""
    language: str = ""
    features: dict = field(default_factory=dict)
    containers: int = 1


# ------------------------------------------------------------------ 主体


def _looks_gray(image) -> bool:
    """RGB 三通道是否逐像素相等（纯灰阶页）。只读一次像素，代价很低。"""
    return imageutils.is_gray(image)


def _encode_jpeg(image, mono: bool | None = None) -> bytes:
    """页面 JPEG 编码。

    灰度页写成单通道 JPEG：三通道逐像素相同时，丢掉两份重复通道不改变任何像素，
    文件却能小两成；`optimize=True` 只换 Huffman 表，同样不动画面。
    `mono=None` 时自动探测，避免调用方漏传。
    """
    if mono is None:
        mono = config.GRAYSCALE_WHEN_MONO and _looks_gray(image)
    if mono:
        if image.mode != "L":
            image = image.convert("L")
    elif image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    buffer = io.BytesIO()
    try:
        image.save(
            buffer,
            format="JPEG",
            quality=config.JPEG_QUALITY,
            subsampling=config.JPEG_SUBSAMPLING,
            progressive=config.JPEG_PROGRESSIVE,
            optimize=config.JPEG_OPTIMIZE,
        )
    except OSError as exc:
        if "broken data stream when writing image file" not in str(exc):
            raise
        # Pillow 10.4 的优化 JPEG 缓冲估算为 2 B/px，高熵 RGB q100 可能超过。
        # 重用刚建立的 encoderconfig，给本次编码更大缓冲；不修改全局 MAXBLOCK，
        # 不改变质量/采样/优化，也不影响其他线程。该私有调用由随包版本和回归固定。
        from PIL import ImageFile
        buffer = io.BytesIO()
        ImageFile._save(image, buffer, [("jpeg", (0, 0) + image.size, 0, image.mode)],
                        image.width * image.height * 8 + 65536)
    return buffer.getvalue()


def _decode_image(data: bytes, *, enhancement: bool = False, text_enable: bool = True):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as handle:
        imageutils.check_decode_size(handle.size)
        if enhancement:
            imageutils.check_enhance_size(handle.size, text_enable)
        handle.load()
        result = imageutils.flatten_alpha(handle)
        return result.copy() if result is handle else result


def _pixel_sha256(image, cancel_check=None) -> str:
    """原生像素指纹：按横带读，避免整页 RGB/tobytes 临时副本。"""
    digest = hashlib.sha256(f"{image.mode}:{image.width}:{image.height}:".encode("ascii"))
    for top in range(0, image.height, 128):
        if cancel_check is not None:
            cancel_check()
        with image.crop((0, top, image.width, min(top + 128, image.height))) as band:
            digest.update(band.tobytes())
    return digest.hexdigest()


def _encode_png(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True, compress_level=9)
    return buffer.getvalue()


def _encode_page(image, encoding="jpeg", mono=None, cancel_check=None) -> dict:
    if encoding not in ("jpeg", "lossless-small"):
        raise KfxError(f"不支持的编码：{encoding}")
    def checkpoint():
        if cancel_check is not None:
            cancel_check()
    checkpoint()
    jpeg = _encode_jpeg(image, mono=mono)
    checkpoint()
    result = {"data": jpeg, "format": "jpeg", "reference_jpeg_bytes": len(jpeg), "pixels_sha256": ""}
    if encoding == "lossless-small":
        # 基于当前 JPEG 的解码像素，保证与旧成品严格一致，不对增强 PNG 二次取舍量化。
        with _decode_image(jpeg) as decoded:
            result["pixels_sha256"] = _pixel_sha256(decoded, cancel_check)
            png = _encode_png(decoded)
        checkpoint()
        if len(png) < len(jpeg):
            result.update(data=png, format="png")
    return result


def _resource_image_size(book, fid, index, *, error_type=UnsupportedBook, enhancement=False, text_enable=True,
                         expected_image=None, cancel_check=None):
    """以实际图片为准校验资源；不保留整本解码图，限制单页峰值内存。"""
    desc = book.fragments.get(ftype="$164", fid=fid)
    if desc is None:
        raise error_type(f"第 {index} 页图片资源描述缺失（{fid}）。")
    raw = book.fragments.get(ftype="$417", fid=desc.value.get("$165"))
    if raw is None:
        raise error_type(f"第 {index} 页图片字节缺失（{fid}）。")
    try:
        if expected_image is not None:
            from PIL import Image
            fmt = expected_image.get("format", "jpeg")
            if fmt not in PAGE_ENCODINGS:
                raise ValueError(f"不支持的期望图片格式：{fmt}")
            symbol, mimes, actual_format = PAGE_ENCODINGS[fmt]
            with Image.open(io.BytesIO(raw.value.tobytes())) as header:
                if header.format != actual_format:
                    raise ValueError(f"图片实际格式 {header.format} 与期望 {actual_format} 不符")
            if str(desc.value.get("$161") or "") != symbol or str(desc.value.get("$162") or "") not in mimes:
                raise ValueError("图片格式符号或 MIME 与实际编码不符")
        with _decode_image(raw.value.tobytes(), enhancement=enhancement, text_enable=text_enable) as image:
            size = image.size
            if expected_image and expected_image.get("pixels_sha256"):
                if _pixel_sha256(image, cancel_check) != expected_image["pixels_sha256"]:
                    raise ValueError("解码像素与参考 JPEG 不一致")
        declared = (int(desc.value.get("$422") or 0), int(desc.value.get("$423") or 0))
    except JobCancelled:
        raise
    except Exception as exc:
        raise error_type(f"第 {index} 页图片无法解码（{fid}）：{exc}") from exc
    if any(value and value != actual for value, actual in zip(declared, size)):
        raise error_type(f"第 {index} 页图片描述尺寸与实际像素不符（{fid}）：{declared} != {size}")
    return size


def _has_reflowable_metadata(path):
    """单容器 KFX 只解码版式元数据，避免遍历长篇小说的每一段正文。"""
    book_class, *_ = _kfx()
    from kfxlib.kfx_container import KfxContainer

    book = book_class(str(path))
    container = book.get_container(book.datafile)
    if not isinstance(container, KfxContainer):
        return False
    container.deserialize()
    for entity in container.entities:
        if entity.type_idnum in (258, 490):
            book.fragments.append(entity.deserialize())
    return book.has_metadata() and not book.is_fixed_layout


def classify_input(path, cancel_check):
    book = KfxBook(path)
    try:
        cancel_check()
        if not book._companions(book.path) and _has_reflowable_metadata(book.path):
            return "text", 0, "可重排文字书"
        info = book.open(regenerate_identity=False, cancel_check=cancel_check)
        return "comic", info.pages, ""
    except JobCancelled:
        raise
    except ReflowableBook:
        return "text", 0, "可重排文字书"
    except Exception as exc:
        return "unsupported", 0, str(exc)
    finally:
        book.close()


class KfxBook:
    """一本 KFX 漫画的可改写视图。"""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).resolve()
        self.book = None
        self._pages: list[PageRef] = []
        self._resource_desc: dict[str, Any] = {}
        self._opened = False
        self._identity: dict[str, str] = {}
        self._cancel_check = None

    def _checkpoint(self):
        if self._cancel_check is not None:
            self._cancel_check()

    # -- 打开 ---------------------------------------------------------
    def open(self, regenerate_identity: bool = True, set_metadata: Any = None,
             *, enhancement: bool = False, text_enable: bool = True, cancel_check=None) -> BookInfo:
        self._cancel_check = cancel_check
        self._checkpoint()
        YJ_Book, YJ_Metadata, _IonBLOB, _IS = _kfx()
        if not self.path.is_file():
            raise KfxError(f"找不到输入文件：{self.path}")
        if self.path.suffix.lower() != ".kfx":
            raise UnsupportedBook(f"输入不是 .kfx 文件：{self.path.name}")
        try:
            if self.path.stat().st_size == 0:
                raise UnsupportedBook(
                    f"这个文件是 0 字节（空文件），不可能是完整的 KFX：{self.path.name}。"
                    "请重新拷贝或重新下载这本书。"
                )
        except OSError:
            pass

        companions = self._companions(self.path, cancel_check=self._cancel_check)
        if companions:
            raise UnsupportedBook(
                "这本 KFX 由多个伴随文件组成（{0}）：{1}。"
                "第一版只支持单文件 KFX，请先用原转换器合并为单个 .kfx 后再试。".format(
                    len(companions), "、".join(p.name for p in companions[:3])
                )
            )

        try:
            book = YJ_Book(str(self.path))
        except Exception as exc:
            raise UnsupportedBook(f"无法打开 KFX（可能受 DRM 保护或文件损坏）：{exc}") from exc
        self.book = book
        try:
            try:
                self._checkpoint()
                book.decode_book(set_metadata=set_metadata)
            except JobCancelled:
                raise
            except UnsupportedBook:
                raise
            except Exception as exc:
                # 底层抛的是 "Unable to determine KFX container type … (6e 6f 74 …)" 这类
                # 十六进制天书，用户看不出该怎么办；这里统一换成能看懂的话。
                detail = str(exc).strip()
                detail = re.sub(r"\(\s*\)\s*$", "", detail).strip()
                detail = detail or "底层没有给出更多信息"
                raise UnsupportedBook(
                    f"无法解析这本 KFX 的内容（可能不是真正的 KFX、已损坏，或受 DRM 保护）：{detail}"
                ) from exc
            self._checkpoint()
            if not book.is_fixed_layout:
                raise ReflowableBook("这本 KFX 不是固定版式（fixed-layout），没有可替换的正文整页图。")
            if getattr(book, "is_dictionary", False):
                raise UnsupportedBook("词典类 KFX 不适用于本工具。")
            if regenerate_identity:
                self._regenerate_identity()
            self._detach_shared_payloads()
            resources, _pids, _pos = book.get_ordered_image_resources()
            self._build_pages(resources, enhancement=enhancement, text_enable=text_enable)
        except Exception:
            # 打不开就立刻放开文件句柄，避免界面上来回选书把句柄耗光
            self.close()
            raise
        self._opened = True
        return self.info()

    def _detach_shared_payloads(self):
        from kfxlib.yj_container import YJFragment
        from kfxlib.ion import IonBLOB, IS
        import uuid
        seen = set()
        changed = False
        for desc in self.book.fragments.get_all("$164"):
            self._checkpoint()
            location = desc.value.get("$165")
            if location is None:
                continue
            if str(location) not in seen:
                seen.add(str(location))
                continue
            raw = self.book.fragments.get(ftype="$417", fid=location)
            if raw is None:
                continue
            import base64
            new_location = "resource/" + base64.urlsafe_b64encode(uuid.uuid4().bytes).decode().rstrip("=")
            self.book.create_local_symbol(new_location)
            self.book.fragments.append(YJFragment(ftype="$417", fid=new_location, value=IonBLOB(raw.value.tobytes())))
            desc.value[IS("$165")] = new_location
            changed = True
        if changed:
            self.book.check_fragment_usage(rebuild=True)
            self.book.check_symbol_table(rebuild=True)

    def close(self) -> None:
        """释放底层书籍对象（失败路径也会调用，重复调用安全）。"""
        self._cancel_check = None
        book, self.book = self.book, None
        self._opened = False
        if book is None:
            return
        closer = getattr(book, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:  # 关闭失败不该盖住真正的错误
                log.debug("关闭 KFX 失败", exc_info=True)

    @staticmethod
    def _companions(path: Path | None = None, *, cancel_check=None) -> list[Path]:
        """同名 `.sdr` 目录里的容器意味着这本书由多个文件拼成。

        kfxlib 的 locate_book_datafiles 会把它们一起读进来，但本工具只写单文件，
        提前发现并明确拒绝，好过写出一本缺页的书。判据保守：只认 `<原名>.sdr` 目录。
        """
        if path is None:
            return []
        if cancel_check is not None:
            cancel_check()
        sidecar = path.parent / (path.stem + ".sdr")
        if not sidecar.is_dir():
            return []
        result = []
        for candidate in sidecar.rglob("*"):
            if cancel_check is not None:
                cancel_check()
            if (candidate.is_file() and not candidate.name.startswith("._")
                    and candidate.name.lower() != "bookmanifest.kfx"
                    and (candidate.suffix.lower() in {".kfx", ".azw", ".res", ".md", ".azw8", ".azw9", ".yj"}
                         or candidate.name.lower() == "nbk")):
                result.append(candidate)
        return sorted(result)


    def _regenerate_identity(self) -> None:
        """写一个全新的 ASIN/content_id，避免设备复用原书的图片缓存。"""
        _YJ_Book, YJ_Metadata, _IonBLOB, _IS = _kfx()
        book = self.book
        metadata = YJ_Metadata()
        original = {
            "title": self._meta("title"),
            "author": self._meta("author"),
            "type": self._meta("cde_content_type"),
        }
        # 自己生成 32 位标识，写进元数据并用同一串记到 identity；不依赖回读（回读键名区分大小写）。
        asin = "".join(random.choice(string.ascii_uppercase + string.digits) for _ in range(32))
        metadata.asin = asin
        metadata.cde_content_type = original["type"] or "PDOC"
        try:
            book.set_yj_metadata_to_book(metadata)
        except Exception as exc:
            raise KfxError(f"写入内容标识失败：{exc}") from exc
        echo = self._meta("ASIN") or self._meta("content_id")
        if echo and str(echo) != asin:
            raise KfxError(f"内容标识写入后回读不一致：{echo} != {asin}")
        self._identity = {
            "asin": asin,
            "cde_content_type": str(self._meta("cde_content_type") or original["type"] or "PDOC"),
            "title": str(self._meta("title") or original["title"] or ""),
        }
        log.info("内容标识：ASIN=%s 类型=%s 书名=%s", self._identity["asin"], self._identity["cde_content_type"], self._identity["title"])

    def _meta(self, key: str) -> Any:
        try:
            return self.book.get_metadata_value(key)
        except Exception:
            return None

    def _build_pages(self, resources: Iterable[Any], *, enhancement=False, text_enable=True) -> None:
        pages: list[PageRef] = []
        checked_thumbs = set()
        for index, fid in enumerate(resources, 1):
            self._checkpoint()
            fragment = self.book.fragments.get(ftype="$164", fid=fid)
            if fragment is None:
                raise UnsupportedBook(f"第 {index} 页的资源描述缺失（{fid}）。")
            value = fragment.value
            location = value.get("$165")
            if location is None or not isinstance(location, str):
                raise UnsupportedBook(f"第 {index} 页没有可替换的完整图片数据（$165 缺失）。")
            if "$636" in value:
                raise UnsupportedBook(
                    f"第 {index} 页使用了分块（HDV tiles）结构，第一版不替换此类页面，以免破坏版式。"
                )
            symbol = str(value.get("$161") or "")
            if symbol and symbol not in SUPPORTED_SOURCE_SYMBOLS:
                raise UnsupportedBook(f"第 {index} 页图片格式不受支持：{symbol}")
            width, height = _resource_image_size(
                self.book, fid, index, enhancement=enhancement, text_enable=text_enable
            )
            self._checkpoint()
            thumb = value.get("$214")
            if thumb is not None and str(thumb) not in checked_thumbs:
                _resource_image_size(self.book, thumb, index)
                self._checkpoint()
                checked_thumbs.add(str(thumb))
            pages.append(
                PageRef(
                    index=index,
                    fid=fragment.fid,
                    location=location,
                    size=(width, height),
                    symbol=symbol,
                    thumbnail_fid=value.get("$214"),
                )
            )
            self._resource_desc[str(fragment.fid)] = fragment
        if not pages:
            raise UnsupportedBook("这本 KFX 没有可增强的正文图片页。")
        self._pages = pages

    # -- 信息 ---------------------------------------------------------
    def info(self) -> BookInfo:
        return BookInfo(
            path=self.path,
            pages=len(self._pages),
            title=str(self._meta("title") or ""),
            authors=str(self._meta("author") or ""),
            cde_content_type=str(self._meta("cde_content_type") or ""),
            language=str(self._meta("language") or ""),
            features=dict(getattr(self.book, "features", {}) or {}) if self.book else {},
            containers=1,
        )

    @property
    def identity(self) -> dict[str, str]:
        return dict(self._identity)

    def pages(self) -> list[PageRef]:
        if not self._opened:
            raise KfxError("请先调用 open()。")
        return list(self._pages)

    def page_count(self) -> int:
        return len(self._pages)

    # -- 读页 ---------------------------------------------------------
    def _raw(self, location: str):
        raw = self.book.fragments.get(ftype="$417", fid=location)
        if raw is None:
            raise KfxError(f"图片字节缺失：{location}")
        return raw

    def page_bytes(self, ref: PageRef) -> bytes:
        return self._raw(ref.location).value.tobytes()

    def page_image(self, ref: PageRef):
        return _decode_image(self.page_bytes(ref))

    # -- 换图 ---------------------------------------------------------
    def set_page_image(self, ref: PageRef, image, encoding: str = "jpeg",
                       mono: bool | None = None) -> dict:
        """把一页替换成增强后的图片，并同步资源描述。返回该页的校验期望。

        `mono=True` 时按单通道灰度写入；传 None 自动探测。lossless-small 逐页选择
        更小的 PNG / JPEG，保持参考 JPEG 的解码像素，缩略图仍独立刷新。
        """
        _YJ_Book, _YJ_Metadata, IonBLOB, IS = _kfx()
        encoded = _encode_page(image, encoding, mono, self._checkpoint)
        data = encoded["data"]
        symbol, mimes, _format = PAGE_ENCODINGS[encoded["format"]]
        width, height = image.size
        raw = self._raw(ref.location)
        raw.value = IonBLOB(data)
        desc = self._resource_desc[ref.name]
        desc.value[IS("$161")] = IS(symbol)
        desc.value[IS("$162")] = mimes[0]
        desc.value[IS("$422")] = int(width)
        desc.value[IS("$423")] = int(height)
        return {
            "page": ref.index,
            "resource": ref.name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": [int(width), int(height)],
            "bytes": len(data),
            "format": encoded["format"],
            "reference_jpeg_bytes": encoded["reference_jpeg_bytes"],
            "bytes_saved": encoded["reference_jpeg_bytes"] - len(data),
            "pixels_sha256": encoded["pixels_sha256"],
        }

    def sync_thumbnail(self, ref: PageRef, image) -> dict | None:
        """按缩略图原有像素尺寸重绘缩略图，保持锁屏/书架一致。"""
        _YJ_Book, _YJ_Metadata, IonBLOB, IS = _kfx()
        thumb_fid = ref.thumbnail_fid
        if thumb_fid is None:
            return None
        if str(thumb_fid) == ref.name:
            log.warning("第 %s 页的缩略图指向自身，跳过缩略图刷新。", ref.index)
            return None
        page_names = {page.name for page in self._pages}
        if str(thumb_fid) in page_names:
            log.warning("缩略图资源 %s 同时被当作正文页，跳过缩略图刷新以免破坏页面。", thumb_fid)
            return None
        desc = self.book.fragments.get(ftype="$164", fid=thumb_fid)
        if desc is None:
            log.warning("找不到缩略图资源 %s，跳过。", thumb_fid)
            return None
        location = desc.value.get("$165")
        if not isinstance(location, str):
            log.warning("缩略图资源 %s 没有图片字节，跳过。", thumb_fid)
            return None
        raw = self.book.fragments.get(ftype="$417", fid=location)
        if raw is None:
            log.warning("缩略图资源 %s 的字节缺失，跳过。", thumb_fid)
            return None
        try:
            original = _decode_image(raw.value.tobytes())
            target_size = original.size
        except Exception:
            target_size = (int(desc.value.get("$422") or 0), int(desc.value.get("$423") or 0))
            if not all(target_size):
                log.warning("缩略图 %s 无法确定尺寸，跳过。", thumb_fid)
                return None
        from PIL import Image

        thumb = image.resize(target_size, Image.Resampling.LANCZOS)
        if thumb.mode not in ("RGB", "L"):
            thumb = thumb.convert("RGB")
        buffer = io.BytesIO()
        thumb.save(buffer, format="JPEG", quality=config.THUMB_JPEG_QUALITY, subsampling=0, optimize=False)
        data = buffer.getvalue()
        raw.value = IonBLOB(data)
        desc.value[IS("$161")] = IS(JPEG_SYMBOL)
        desc.value[IS("$162")] = JPEG_MIME
        desc.value[IS("$422")] = int(target_size[0])
        desc.value[IS("$423")] = int(target_size[1])
        return {
            "page": ref.index,
            "resource": str(thumb_fid),
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": [int(target_size[0]), int(target_size[1])],
            "bytes": len(data),
        }

    # -- 结构快照 -----------------------------------------------------
    def navigation_snapshot(self) -> dict:
        """把“页面内容之外的一切结构”压成可比对的指纹。

        覆盖：reading_orders、sections、目录树（book_navigation / nav container）、
        section/content 定位数据（决定阅读方向与面板导航）、元数据、资源描述（除宽高格式）。
        不含：$417/$418 原始字节（本来就要变）。
        """
        entries: dict[str, str] = {}
        by_type: dict[str, int] = {}
        for fragment in self.book.fragments:
            self._checkpoint()
            ftype = str(fragment.ftype)
            if ftype in RAW_FRAGMENT_TYPES:
                continue
            key = f"{ftype}|{fragment.fid}"
            entries[key] = hashlib.sha256(_structure_blob(fragment).encode("utf-8")).hexdigest()[:32]
            by_type[ftype] = by_type.get(ftype, 0) + 1
        digest = hashlib.sha256(
            json.dumps(entries, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return {
            "digest": digest,
            "count": len(entries),
            "by_type": dict(sorted(by_type.items())),
            "entries": entries,
            "pages": [page.name for page in self._pages],
        }

    # -- 输出 ---------------------------------------------------------
    def write_single_kfx(self, path: Path, *, before_write=None) -> int:
        self._checkpoint()
        data = self.book.convert_to_single_kfx()
        self._checkpoint()
        if not data:
            raise KfxError("重新封装 KFX 失败：没有生成内容。")
        if not data.startswith(b"CONT"):
            raise KfxError("重新封装 KFX 失败：输出不是合法容器。")
        if len(data) > config.MAX_KFX_CONTAINER_BYTES:
            log.warning(
                "输出容器 %s 字节，超过 kfxlib 建议上限 %s 字节（%.1f MiB），部分设备可能拒绝加载。",
                f"{len(data):,}",
                f"{config.MAX_KFX_CONTAINER_BYTES:,}",
                len(data) / 1048576,
            )
        if before_write is not None:
            before_write(len(data))
        cache.atomic_write_bytes(path, data, cancel_check=self._cancel_check)
        return len(data)


def _structure_blob(fragment) -> str:
    """把片段值序列化成稳定字符串；资源描述里允许变化的字段先剔除。"""
    value = fragment.value
    ftype = str(fragment.ftype)
    if ftype == "$164":
        try:
            value = {
                str(k): v
                for k, v in value.items()
                if str(k) not in MUTABLE_RESOURCE_FIELDS
            }
        except AttributeError:
            pass
    return repr(value)


# ------------------------------------------------------------------ 校验


def verify(
    candidate: Path,
    expected: dict,
    nav_before: dict,
    source_sha256: str,
    source_path: str | os.PathLike[str] | None = None,
    *, cancel_check=None,
) -> dict:
    """重新解析候选文件，逐项核对后才允许发布。任一项不符抛 ValidationError。"""
    def checkpoint():
        if cancel_check is not None:
            cancel_check()
    checkpoint()
    candidate = Path(candidate)
    if not candidate.is_file():
        raise ValidationError(f"候选文件不存在：{candidate}")
    with candidate.open("rb") as handle:
        head = handle.read(4)
    if head != b"CONT":
        raise ValidationError("候选文件开头不是 CONT，重新封装结果无效。")

    if source_path is not None:
        if cache.file_sha256(source_path, cancel_check=cancel_check) != source_sha256:
            raise ValidationError("处理期间原文件发生变化，已停止发布。")

    YJ_Book, _YJ_Metadata, _IonBLOB, _IS = _kfx()
    try:
        check = YJ_Book(str(candidate))
        check.decode_book()
        checkpoint()
        resources, _pids, _pos = check.get_ordered_image_resources()
        resources = list(resources)
    except JobCancelled:
        raise
    except Exception as exc:
        raise ValidationError(f"候选文件无法重新解析：{exc}") from exc

    after_pages = [str(fid) for fid in resources]
    want_pages = list(expected.get("pages") or [])
    if after_pages != want_pages:
        raise ValidationError(
            f"页序或页面引用不一致：期望 {len(want_pages)} 页，实际 {len(after_pages)} 页。"
        )

    # 包括未增强页和失败后保留的原图；相同坏字节不代表有效图片。
    all_thumbs = set()
    validated_sizes = {}
    page_expectations = expected.get("images") or {}
    thumb_expectations = expected.get("thumbs") or {}
    for index, fid in enumerate(resources, 1):
        checkpoint()
        if str(fid) not in validated_sizes:
            validated_sizes[str(fid)] = _resource_image_size(check, fid, index, error_type=ValidationError,
                expected_image=page_expectations.get(str(fid)), cancel_check=checkpoint)
        checkpoint()
        desc = check.fragments.get(ftype="$164", fid=fid)
        thumb = desc.value.get("$214")
        if thumb is not None and str(thumb) not in all_thumbs:
            if str(thumb) not in validated_sizes:
                validated_sizes[str(thumb)] = _resource_image_size(check, thumb, index, error_type=ValidationError,
                    expected_image=page_expectations.get(str(thumb), thumb_expectations.get(str(thumb))), cancel_check=checkpoint)
                checkpoint()
            all_thumbs.add(str(thumb))

    want_asin = str(expected.get("asin") or "")
    if want_asin:
        try:
            got_asin = check.get_metadata_value("ASIN") or check.get_metadata_value("content_id") or ""
        except Exception:
            got_asin = ""
        if str(got_asin) != want_asin:
            raise ValidationError(f"内容标识没有落进候选文件：期望 {want_asin}，实际 {got_asin or '空'}")

    entries = {}
    by_type: dict[str, int] = {}
    for fragment in check.fragments:
        checkpoint()
        ftype = str(fragment.ftype)
        if ftype in RAW_FRAGMENT_TYPES:
            continue
        entries[f"{ftype}|{fragment.fid}"] = hashlib.sha256(_structure_blob(fragment).encode("utf-8")).hexdigest()[:32]
        by_type[ftype] = by_type.get(ftype, 0) + 1
    want_entries = nav_before.get("entries") or {}
    if entries != want_entries:
        diff = _diff_keys(want_entries, entries)
        raise ValidationError(f"版式/目录/阅读方向结构发生变化：{diff}")
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    images: dict[str, dict] = expected.get("images") or {}
    thumbs: dict[str, dict] = expected.get("thumbs") or {}
    checked_pages = 0
    checked_thumbs = 0
    checked_thumb_ids = set()
    skipped_thumbs = 0
    for fid in resources:
        checkpoint()
        if str(fid) not in images:
            continue
        want = images[str(fid)]
        fragment = check.fragments.get(ftype="$164", fid=fid)
        if fragment is None:
            raise ValidationError(f"第 {want.get('page')} 页资源描述缺失。")
        value = fragment.value
        location = value.get("$165")
        raw = check.fragments.get(ftype="$417", fid=location)
        if raw is None:
            raise ValidationError(f"第 {want.get('page')} 页图片字节缺失。")
        data = raw.value.tobytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != want["sha256"]:
            raise ValidationError(f"第 {want.get('page')} 页图片数据与写入内容不一致。")
        size = list(validated_sizes[str(fid)])
        if size != [int(v) for v in want["size"]]:
            raise ValidationError(f"第 {want.get('page')} 页图片尺寸不符：{size} != {want['size']}")
        declared = [int(value.get("$422") or 0), int(value.get("$423") or 0)]
        if declared != size:
            raise ValidationError(f"第 {want.get('page')} 页图片描述尺寸与实际像素不符：{declared} != {size}")
        want_symbol, want_mimes, _format = PAGE_ENCODINGS[want.get("format", "jpeg")]
        if str(value.get("$161") or "") != want_symbol:
            raise ValidationError(f"第 {want.get('page')} 页图片格式符号未同步：{value.get('$161')}")
        if str(value.get("$162") or "") not in want_mimes:
            raise ValidationError(f"第 {want.get('page')} 页 MIME 未同步：{value.get('$162')}")
        checked_pages += 1

        thumb_fid = value.get("$214")
        if thumb_fid is None:
            continue
        want_thumb = thumbs.get(str(thumb_fid))
        if want_thumb is None:
            # 缩略图资源没有刷新（与正文共用资源 / 指向自身），没有可核对的期望值。
            skipped_thumbs += 1
            continue
        if str(want_thumb.get("page_fids") or "") and str(fid) not in [str(v) for v in want_thumb["page_fids"]]:
            raise ValidationError(
                f"第 {want.get('page')} 页的缩略图引用被改到了别的页面（当前指向 {thumb_fid}）。"
            )
        if str(thumb_fid) in checked_thumb_ids:
            continue
        tdesc = check.fragments.get(ftype="$164", fid=thumb_fid)
        if tdesc is None:
            raise ValidationError(f"第 {want.get('page')} 页缩略图资源缺失（{thumb_fid}）。")
        traw = check.fragments.get(ftype="$417", fid=tdesc.value.get("$165"))
        if traw is None:
            raise ValidationError(f"第 {want.get('page')} 页缩略图字节缺失。")
        tdata = traw.value.tobytes()
        if hashlib.sha256(tdata).hexdigest() != want_thumb["sha256"]:
            raise ValidationError(f"第 {want.get('page')} 页缩略图数据不一致。")
        tsize = list(validated_sizes[str(thumb_fid)])
        tdeclared = [int(tdesc.value.get("$422") or 0), int(tdesc.value.get("$423") or 0)]
        if tdeclared != tsize:
            raise ValidationError(f"第 {want.get('page')} 页缩略图描述尺寸与实际不符：{tdeclared} != {tsize}")
        if str(tdesc.value.get("$161") or "") != JPEG_SYMBOL:
            raise ValidationError(f"第 {want.get('page')} 页缩略图格式符号未同步：{tdesc.value.get('$161')}")
        checked_thumbs += 1
        checked_thumb_ids.add(str(thumb_fid))

    if checked_pages != len(images):
        raise ValidationError(f"核对页数不足：写了 {len(images)} 页，只核对到 {checked_pages} 页。")
    if checked_thumbs != len(thumbs):
        raise ValidationError(
            f"核对缩略图不足：写了 {len(thumbs)} 张，只核对到 {checked_thumbs} 张（跳过 {skipped_thumbs} 张）。"
        )

    # 这次没增强的页也要逐字节核对：重封装不能顺手把别人的图改了（结构比对覆盖不到图片字节）
    untouched: dict[str, dict] = expected.get("untouched") or {}
    checked_untouched = 0
    for fid, want in untouched.items():
        checkpoint()
        fragment = check.fragments.get(ftype="$164", fid=fid)
        if fragment is None:
            raise ValidationError(f"第 {want.get('page')} 页（未增强）资源描述在重封装后丢失。")
        value = fragment.value
        raw = check.fragments.get(ftype="$417", fid=value.get("$165"))
        if raw is None:
            raise ValidationError(f"第 {want.get('page')} 页（未增强）图片字节在重封装后丢失。")
        actual = hashlib.sha256(raw.value.tobytes()).hexdigest()
        if actual != want["sha256"]:
            raise ValidationError(f"第 {want.get('page')} 页（未增强）的图片字节被改动了。")
        if str(value.get("$161") or "") != str(want.get("symbol") or ""):
            raise ValidationError(
                f"第 {want.get('page')} 页（未增强）的图片格式被改成 {value.get('$161')}。"
            )
        checked_untouched += 1
    if checked_untouched != len(untouched):
        raise ValidationError(
            f"核对未增强页不足：应核对 {len(untouched)} 页，只核对到 {checked_untouched} 页。"
        )

    checkpoint()
    container_bytes = candidate.stat().st_size
    return {
        "input_unchanged": True,
        "page_count": len(after_pages),
        "page_images_decoded": len(resources),
        "thumbnail_images_decoded": len(all_thumbs),
        "page_order_and_references": True,
        "layout_navigation_digest": digest,
        "navigation_matches": digest == nav_before.get("digest"),
        "images_checked": checked_pages,
        "page_pixels_checked": sum(bool(row.get("pixels_sha256")) for row in images.values()),
        "untouched_checked": checked_untouched,
        "thumbnails_checked": checked_thumbs,
        "thumbnails_skipped": skipped_thumbs,
        "container_bytes": container_bytes,
        "container_over_suggested_limit": container_bytes > config.MAX_KFX_CONTAINER_BYTES,
        "kindle_device_tested": False,  # 结构可解析不等于设备已验收，如实记录
    }


def _diff_keys(want: dict[str, str], got: dict[str, str], limit: int = 8) -> str:
    only_before = [k for k in want if k not in got][:limit]
    only_after = [k for k in got if k not in want][:limit]
    changed = [k for k in want if k in got and want[k] != got[k]][:limit]
    parts = []
    if only_before:
        parts.append("转换后缺失：" + ", ".join(only_before))
    if only_after:
        parts.append("转换后新增：" + ", ".join(only_after))
    if changed:
        parts.append("内容变化：" + ", ".join(changed))
    return "；".join(parts) or "未知差异"

# -*- coding: utf-8 -*-
"""多格式漫画源书适配层：统一封装 KFX / EPUB / MOBI / AZW3 / CBZ 只读解包。

每个适配器都实现与 ``kfxio.KfxBook`` 一致的只读协议：
  - ``open(regenerate_identity=False, *, enhancement=False, text_enable=True, cancel_check=None) -> BookInfo``
  - ``info() -> BookInfo`` / ``pages() -> list[PageRef]`` / ``page_count() -> int``
  - ``page_bytes(ref) -> bytes`` / ``page_image(ref) -> PIL.Image.Image``
  - ``book.get_metadata_value(key)``（供 TabletBook 提取语言与阅读方向）
  - ``identity`` / ``navigation_snapshot()`` / ``close()``
"""
from __future__ import annotations

import io
import os
import posixpath
import re
import struct
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

from . import imageutils, kfxio, paths
from .control import JobCancelled

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
_FORMAT_SYMBOLS = {
    "JPEG": "$285",
    "PNG": "$284",
    "GIF": "$286",
    "WEBP": "$285",
    "BMP": "$285",
}
_NATURAL_RE = re.compile(r"(\d+)")
_TAG_RE = re.compile(r"<[^>]+>", re.S)
_IMG_REF_RE = re.compile(
    r"""(?:recindex|mediarecindex)\s*=\s*["']?(\d+)["']?|kindle:embed:([0-9a-fA-F]+)""",
    re.I,
)
_MOBI_NON_IMAGE_MAGICS = (
    b"FLIS",
    b"FCIS",
    b"BOUNDARY",
    b"SRCS",
    b"DATP",
    b"FDST",
    b"INDX",
    b"FONT",
    b"RESC",
    b"AUDI",
    b"VIDE",
    b"CONT",
    b"\xe9\x8e\r\n",
)
_FONT_OBFUSCATION_ALGS = {
    "http://www.idpf.org/2008/embedding",
    "http://ns.adobe.com/pdf/enc#RC",
}
_MAX_HTML_BYTES = 4 * 1024 * 1024
_MAX_XML_BYTES = 2 * 1024 * 1024


class _SimpleMetadataProxy:
    """提供与 kfxlib.YJ_Book.get_metadata_value 兼容的元数据读取接口。"""

    def __init__(self, values: dict[str, Any]) -> None:
        self._values = dict(values)

    def get_metadata_value(self, key: str) -> Any:
        return self._values.get(key)


def _natural_key(name: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.casefold() for part in _NATURAL_RE.split(name)]


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _probe_image(
    data: bytes,
    index: int,
    label: str,
    *,
    enhancement: bool = False,
    text_enable: bool = True,
) -> tuple[tuple[int, int], str]:
    try:
        with Image.open(io.BytesIO(data)) as handle:
            size = tuple(int(v) for v in handle.size)
            fmt = str(handle.format or "").upper()
            imageutils.check_decode_size(size)
            if enhancement:
                imageutils.check_enhance_size(size, text_enable)
    except Exception as exc:
        raise kfxio.UnsupportedBook(f"第 {index} 页图片无法解码（{label}）：{exc}") from exc
    return (size[0], size[1]), _FORMAT_SYMBOLS.get(fmt, "$285")


def _extract_image_payload(record: bytes) -> bytes | None:
    """判断一条 MOBI/AZW3 记录是否为图片（兼容 Kindle HD CRES 封装），返回原始图片字节。"""
    if len(record) < 16:
        return None
    if record.startswith(_MOBI_NON_IMAGE_MAGICS):
        return None
    payload = record
    if record.startswith(b"CRES"):
        # KindleGen HD 图片容器：12 字节头之后是真实 JPEG/PNG 字节
        if len(record) <= 16:
            return None
        payload = record[12:]
    if (
        payload.startswith(b"\xff\xd8\xff")
        or payload.startswith(b"\x89PNG\r\n\x1a\n")
        or payload.startswith((b"GIF87a", b"GIF89a"))
        or (len(payload) >= 12 and payload[:4] == b"RIFF" and payload[8:12] == b"WEBP")
    ):
        return payload
    return None


def _palmdoc_decompress(data: bytes) -> bytes:
    """PalmDOC LZ77 解压（MOBI compression=2）。"""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        c = data[i]
        i += 1
        if c == 0 or 9 <= c <= 0x7F:
            out.append(c)
        elif 1 <= c <= 8:
            out.extend(data[i : i + c])
            i += c
        elif c >= 0xC0:
            out.append(0x20)
            out.append(c ^ 0x80)
        else:
            if i >= n:
                break
            pair = (c << 8) | data[i]
            i += 1
            dist = (pair >> 3) & 0x07FF
            length = (pair & 0x0007) + 3
            if dist == 0 or dist > len(out):
                continue
            for _ in range(length):
                out.append(out[-dist])
    return bytes(out)


def _strip_trailing_entries(record: bytes, extra_flags: int) -> bytes:
    """去除 MOBI 正文记录尾部的多字节/重叠标记，避免干扰 LZ77 解压。"""
    if not extra_flags:
        return record
    buf = record
    flags = extra_flags >> 1
    while flags:
        if flags & 1:
            if not buf:
                break
            # 尾部变长整数（backward VWI）
            size = 0
            shift = 0
            pos = len(buf) - 1
            while pos >= 0 and shift < 28:
                b = buf[pos]
                size |= (b & 0x7F) << shift
                shift += 7
                pos -= 1
                if b & 0x80:
                    break
            if 0 < size <= len(buf):
                buf = buf[:-size]
        flags >>= 1
    if extra_flags & 1 and buf:
        overlap = (buf[-1] & 0x03) + 1
        if overlap <= len(buf):
            buf = buf[:-overlap]
    return buf


class _BaseReadOnlyBook:
    """只读源书公共基类（EPUB / MOBI / AZW3 / CBZ 共用）。"""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).resolve()
        self.book: Any = _SimpleMetadataProxy({})
        self._pages: list[kfxio.PageRef] = []
        self._info: kfxio.BookInfo = kfxio.BookInfo(path=self.path)
        self._opened = False
        self._identity: dict[str, str] = {}
        self._cancel_check = None

    def _checkpoint(self) -> None:
        if self._cancel_check is not None:
            self._cancel_check()

    @property
    def identity(self) -> dict[str, str]:
        return dict(self._identity)

    def info(self) -> kfxio.BookInfo:
        if not self._opened:
            raise kfxio.KfxError("请先调用 open()。")
        return self._info

    def pages(self) -> list[kfxio.PageRef]:
        if not self._opened:
            raise kfxio.KfxError("请先调用 open()。")
        return list(self._pages)

    def page_count(self) -> int:
        return len(self.pages())

    def page_bytes(self, ref: kfxio.PageRef) -> bytes:
        raise NotImplementedError

    def page_image(self, ref: kfxio.PageRef) -> Image.Image:
        return kfxio._decode_image(self.page_bytes(ref))

    def navigation_snapshot(self) -> dict[str, Any]:
        return {"count": 0, "digest": ""}

    def close(self) -> None:
        self._opened = False


# ------------------------------------------------------------------ EPUB


class EpubBook(_BaseReadOnlyBook):
    """标准 EPUB 漫画只读适配器（零新增依赖：zipfile + ElementTree/bs4）。"""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        super().__init__(path)
        self._zip: zipfile.ZipFile | None = None

    def open(
        self,
        regenerate_identity: bool = False,
        set_metadata: Any = None,
        *,
        enhancement: bool = False,
        text_enable: bool = True,
        cancel_check=None,
    ) -> kfxio.BookInfo:
        del regenerate_identity, set_metadata
        self._cancel_check = cancel_check
        self._checkpoint()
        if not self.path.is_file():
            raise kfxio.KfxError(f"找不到输入文件：{self.path}")
        if self.path.stat().st_size == 0:
            raise kfxio.UnsupportedBook(f"文件是 0 字节（空文件）：{self.path.name}")
        try:
            zf = zipfile.ZipFile(self.path, "r")
        except (zipfile.BadZipFile, OSError) as exc:
            raise kfxio.UnsupportedBook(f"无法打开 EPUB 文件（压缩包损坏）：{exc}") from exc
        self._zip = zf
        try:
            self._parse_epub(zf, enhancement=enhancement, text_enable=text_enable)
            self._opened = True
            return self._info
        except Exception:
            self.close()
            raise

    def _check_drm(self, zf: zipfile.ZipFile) -> None:
        if "META-INF/encryption.xml" not in zf.namelist():
            return
        raw = zf.read("META-INF/encryption.xml")[:_MAX_XML_BYTES]
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            raise kfxio.UnsupportedBook("这本 EPUB 包含加密清单，无法确认是否受 DRM 保护。")
        for elem in root.iter():
            if _strip_ns(elem.tag) == "EncryptedData":
                alg = ""
                for child in elem.iter():
                    if _strip_ns(child.tag) == "EncryptionMethod":
                        alg = str(child.attrib.get("Algorithm") or "")
                        break
                if alg not in _FONT_OBFUSCATION_ALGS:
                    raise kfxio.UnsupportedBook("这本 EPUB 受 DRM 加密保护，无法读取。")

    def _find_opf_path(self, zf: zipfile.ZipFile) -> str:
        names = set(zf.namelist())
        if "META-INF/container.xml" in names:
            try:
                root = ET.fromstring(zf.read("META-INF/container.xml")[:_MAX_XML_BYTES])
                for elem in root.iter():
                    if _strip_ns(elem.tag) == "rootfile":
                        full = elem.attrib.get("full-path")
                        if full and full in names:
                            return full
            except ET.ParseError:
                pass
        for name in sorted(names):
            if name.lower().endswith(".opf"):
                return name
        raise kfxio.UnsupportedBook("这本 EPUB 缺少 OPF 目录清单，无法解析页序。")

    @staticmethod
    def _resolve_zip_path(base_dir: str, href: str) -> str | None:
        clean = urllib.parse.unquote(href.split("#", 1)[0].split("?", 1)[0]).strip()
        if not clean or "://" in clean or clean.startswith("data:"):
            return None
        joined = posixpath.normpath(posixpath.join(base_dir, clean)) if base_dir else posixpath.normpath(clean)
        joined = joined.lstrip("/")
        if joined.startswith("..") or "/../" in joined:
            return None
        return joined

    def _extract_html_images(self, html_bytes: bytes, base_dir: str, names_set: set[str]) -> tuple[list[str], int]:
        images: list[str] = []
        text_chars = 0
        # 优先 bs4（对非严格 XHTML 漫画兼容性最好），兜底 ElementTree
        try:
            import warnings
            from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
                soup = BeautifulSoup(html_bytes, "lxml")
            for tag in soup.find_all(["img", "image"]):
                href = tag.get("src") or tag.get("xlink:href") or tag.get("href") or ""
                resolved = self._resolve_zip_path(base_dir, str(href))
                if resolved and resolved in names_set and resolved not in images:
                    images.append(resolved)
            body = soup.body or soup
            for noise in body.find_all(["script", "style", "title"]):
                noise.decompose()
            text_chars = len(re.sub(r"\s+", "", body.get_text(" ")))
            return images, text_chars
        except Exception:
            pass

        try:
            root = ET.fromstring(html_bytes)
            for elem in root.iter():
                tag = _strip_ns(elem.tag).lower()
                if tag in ("img", "image"):
                    href = ""
                    for k, v in elem.attrib.items():
                        if _strip_ns(k).lower() in ("src", "href"):
                            href = v
                            break
                    resolved = self._resolve_zip_path(base_dir, href)
                    if resolved and resolved in names_set and resolved not in images:
                        images.append(resolved)
            text = _TAG_RE.sub("", html_bytes.decode("utf-8", "ignore"))
            text_chars = len(re.sub(r"\s+", "", text))
        except Exception:
            pass
        return images, text_chars

    def _parse_epub(self, zf: zipfile.ZipFile, *, enhancement: bool, text_enable: bool) -> None:
        self._check_drm(zf)
        opf_path = self._find_opf_path(zf)
        opf_dir = posixpath.dirname(opf_path)
        names_set = set(zf.namelist())
        try:
            opf_root = ET.fromstring(zf.read(opf_path)[:_MAX_XML_BYTES])
        except ET.ParseError as exc:
            raise kfxio.UnsupportedBook(f"无法解析 EPUB 清单（{opf_path}）：{exc}") from exc

        title = ""
        authors: list[str] = []
        language = ""
        fixed_layout = False
        direction = ""

        manifest: dict[str, tuple[str, str]] = {}
        spine_ids: list[str] = []

        for elem in opf_root.iter():
            tag = _strip_ns(elem.tag).lower()
            if tag == "title" and not title and elem.text:
                title = elem.text.strip()
            elif tag == "creator" and elem.text:
                authors.append(elem.text.strip())
            elif tag == "language" and not language and elem.text:
                language = elem.text.strip()
            elif tag == "meta":
                prop = str(elem.attrib.get("property") or elem.attrib.get("name") or "").lower()
                val = str(elem.text or elem.attrib.get("content") or "").strip().lower()
                if prop == "rendition:layout" and val == "pre-paginated":
                    fixed_layout = True
                elif prop == "fixed-layout" and val == "true":
                    fixed_layout = True
                elif prop == "primary-writing-mode" and not direction:
                    if "rl" in val:
                        direction = "rtl"
                    elif "lr" in val:
                        direction = "ltr"
            elif tag == "item":
                item_id = elem.attrib.get("id")
                href = elem.attrib.get("href")
                mtype = str(elem.attrib.get("media-type") or "").lower()
                if item_id and href:
                    resolved = self._resolve_zip_path(opf_dir, href)
                    if resolved:
                        manifest[item_id] = (resolved, mtype)
            elif tag == "spine":
                ppd = str(elem.attrib.get("page-progression-direction") or "").strip().lower()
                if ppd in ("rtl", "ltr"):
                    direction = ppd
            elif tag == "itemref":
                idref = elem.attrib.get("idref")
                if idref:
                    spine_ids.append(idref)

        page_entries: list[str] = []
        total_text_chars = 0
        for idref in spine_ids:
            self._checkpoint()
            entry = manifest.get(idref)
            if not entry:
                continue
            target, mtype = entry
            if target not in names_set:
                continue
            if mtype.startswith("image/"):
                page_entries.append(target)
                continue
            if mtype in ("application/xhtml+xml", "text/html") or target.lower().endswith((".xhtml", ".html", ".htm")):
                info = zf.getinfo(target)
                if info.file_size > _MAX_HTML_BYTES:
                    continue
                imgs, chars = self._extract_html_images(zf.read(target), posixpath.dirname(target), names_set)
                total_text_chars += chars
                page_entries.extend(imgs)

        # 若某些奇葩漫画 EPUB 的 spine 没引用到图但明确标了固定版式，回退到 manifest 图片序
        if not page_entries and fixed_layout:
            for resolved, mtype in manifest.values():
                if mtype.startswith("image/") and resolved in names_set:
                    page_entries.append(resolved)

        if not page_entries:
            raise kfxio.ReflowableBook("这本 EPUB 没有漫画页图，属于纯文字书。")
        if not fixed_layout:
            if len(page_entries) < 3 and total_text_chars > 1500:
                raise kfxio.ReflowableBook("这本 EPUB 是带少量插图的可重排文字书，不适合整页漫画增强。")
            if total_text_chars / max(1, len(page_entries)) > 600:
                raise kfxio.ReflowableBook("这本 EPUB 正文以可重排文字为主，不适合整页漫画增强。")

        pages: list[kfxio.PageRef] = []
        for idx, member in enumerate(page_entries, 1):
            self._checkpoint()
            raw = zf.read(member)
            size, symbol = _probe_image(raw, idx, member, enhancement=enhancement, text_enable=text_enable)
            pages.append(kfxio.PageRef(index=idx, fid=f"epub-{idx:04d}", location=member, size=size, symbol=symbol))

        self._pages = pages
        self._info = kfxio.BookInfo(
            path=self.path,
            pages=len(pages),
            title=title or self.path.stem,
            authors="、".join(authors),
            language=language,
            features={"format": "epub", "fixed_layout": fixed_layout},
        )
        self.book = _SimpleMetadataProxy(
            {
                "title": self._info.title,
                "language": language,
                "reading_direction": direction,
                "page-progression-direction": direction,
            }
        )

    def page_bytes(self, ref: kfxio.PageRef) -> bytes:
        if not self._opened or self._zip is None:
            raise kfxio.KfxError("请先调用 open()。")
        return self._zip.read(ref.location)

    def close(self) -> None:
        if self._zip is not None:
            try:
                self._zip.close()
            except OSError:
                pass
            self._zip = None
        super().close()


# ------------------------------------------------------------------ MOBI / AZW3


class MobiBook(_BaseReadOnlyBook):
    """无 DRM 的 MOBI / AZW3 (KF8) 漫画只读适配器（纯 Python PalmDB 解包）。"""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        super().__init__(path)
        self._data: bytes = b""
        self._page_slices: dict[str, bytes] = {}

    def open(
        self,
        regenerate_identity: bool = False,
        set_metadata: Any = None,
        *,
        enhancement: bool = False,
        text_enable: bool = True,
        cancel_check=None,
    ) -> kfxio.BookInfo:
        del regenerate_identity, set_metadata
        self._cancel_check = cancel_check
        self._checkpoint()
        if not self.path.is_file():
            raise kfxio.KfxError(f"找不到输入文件：{self.path}")
        if self.path.stat().st_size == 0:
            raise kfxio.UnsupportedBook(f"文件是 0 字节（空文件）：{self.path.name}")
        raw = self.path.read_bytes()
        try:
            self._parse_mobi(raw, enhancement=enhancement, text_enable=text_enable)
            self._opened = True
            return self._info
        except Exception:
            self.close()
            raise

    @staticmethod
    def _parse_header_record(rec0: bytes) -> dict[str, Any]:
        if len(rec0) < 16:
            raise kfxio.UnsupportedBook("MOBI/AZW3 头部损坏，无法读取。")
        compression, _, text_length, text_rec_count, _, encryption = struct.unpack(">HHIHHH", rec0[:14])
        if encryption != 0:
            raise kfxio.UnsupportedBook("这本 MOBI/AZW3 受 DRM 加密保护，无法读取。")
        meta: dict[str, Any] = {
            "compression": compression,
            "text_length": text_length,
            "text_rec_count": text_rec_count,
            "encoding": "utf-8",
            "title": "",
            "authors": [],
            "language": "",
            "direction": "",
            "fixed_layout": False,
            "first_image_index": None,
            "cover_offset": None,
            "thumb_offset": None,
            "kf8_boundary": None,
            "extra_flags": 0,
        }
        if len(rec0) < 32 or rec0[16:20] != b"MOBI":
            return meta
        hdr_len = struct.unpack(">I", rec0[20:24])[0]
        enc_code = struct.unpack(">I", rec0[28:32])[0]
        meta["encoding"] = "utf-8" if enc_code == 65001 else "cp1252"
        if len(rec0) >= 92:
            fn_off, fn_len = struct.unpack(">II", rec0[84:92])
            if fn_len > 0 and fn_off + fn_len <= len(rec0):
                meta["title"] = rec0[fn_off : fn_off + fn_len].decode(meta["encoding"], "replace").strip("\x00 ")
        if len(rec0) >= 112:
            first_img = struct.unpack(">I", rec0[108:112])[0]
            if first_img != 0xFFFFFFFF:
                meta["first_image_index"] = first_img
        if hdr_len >= 228 and len(rec0) >= 244:
            meta["extra_flags"] = struct.unpack(">I", rec0[240:244])[0]
        exth_flags = struct.unpack(">I", rec0[128:132])[0] if len(rec0) >= 132 else 0
        exth_off = 16 + hdr_len
        if (exth_flags & 0x40) and exth_off + 12 <= len(rec0) and rec0[exth_off : exth_off + 4] == b"EXTH":
            rec_count = struct.unpack(">I", rec0[exth_off + 8 : exth_off + 12])[0]
            pos = exth_off + 12
            for _ in range(rec_count):
                if pos + 8 > len(rec0):
                    break
                rtype, rlen = struct.unpack(">II", rec0[pos : pos + 8])
                if rlen < 8 or pos + rlen > len(rec0):
                    break
                val = rec0[pos + 8 : pos + rlen]
                pos += rlen
                if rtype == 100:
                    author = val.decode(meta["encoding"], "replace").strip("\x00 ")
                    if author:
                        meta["authors"].append(author)
                elif rtype == 121 and len(val) == 4:
                    b_idx = struct.unpack(">I", val)[0]
                    if b_idx != 0xFFFFFFFF:
                        meta["kf8_boundary"] = b_idx
                elif rtype == 201 and len(val) == 4:
                    v = struct.unpack(">I", val)[0]
                    if v != 0xFFFFFFFF:
                        meta["cover_offset"] = v
                elif rtype == 202 and len(val) == 4:
                    v = struct.unpack(">I", val)[0]
                    if v != 0xFFFFFFFF:
                        meta["thumb_offset"] = v
                elif rtype == 503:
                    updated = val.decode(meta["encoding"], "replace").strip("\x00 ")
                    if updated:
                        meta["title"] = updated
                elif rtype == 524:
                    meta["language"] = val.decode("ascii", "ignore").strip("\x00 ")
                elif rtype == 527:
                    d = val.decode("ascii", "ignore").strip("\x00 ").lower()
                    if "rtl" in d or "right" in d:
                        meta["direction"] = "rtl"
                    elif "ltr" in d or "left" in d:
                        meta["direction"] = "ltr"
                elif rtype == 531:
                    if val.decode("ascii", "ignore").strip("\x00 ").lower() == "true":
                        meta["fixed_layout"] = True
        return meta

    def _parse_mobi(self, raw: bytes, *, enhancement: bool, text_enable: bool) -> None:
        if len(raw) < 78:
            raise kfxio.UnsupportedBook(f"不是有效的 MOBI/AZW3 文件：{self.path.name}")
        pdb_type = raw[60:64]
        pdb_creator = raw[64:68]
        if pdb_type != b"BOOK" or pdb_creator != b"MOBI":
            raise kfxio.UnsupportedBook(f"不支持的 PalmDB 类型（需要 BOOK/MOBI）：{self.path.name}")
        num_records = struct.unpack(">H", raw[76:78])[0]
        if num_records < 2 or 78 + num_records * 8 > len(raw):
            raise kfxio.UnsupportedBook("MOBI/AZW3 记录索引表损坏。")

        offsets = [struct.unpack(">I", raw[78 + i * 8 : 82 + i * 8])[0] for i in range(num_records)]
        offsets.append(len(raw))

        def rec(index: int) -> bytes:
            start, end = offsets[index], offsets[index + 1]
            return raw[start:end] if 0 <= start <= end <= len(raw) else b""

        meta = self._parse_header_record(rec(0))
        # Dual-MOBI（同时含 MOBI6 与 KF8）：优先合并 KF8 段的固定版式与方向元数据
        boundary = meta.get("kf8_boundary")
        text_base = 1
        if boundary is not None and 0 < boundary < num_records - 1 and rec(boundary).startswith(b"BOUNDARY"):
            kf8_meta = self._parse_header_record(rec(boundary + 1))
            for key in ("title", "language", "direction"):
                if kf8_meta.get(key):
                    meta[key] = kf8_meta[key]
            if kf8_meta.get("authors"):
                meta["authors"] = kf8_meta["authors"]
            if kf8_meta.get("fixed_layout"):
                meta["fixed_layout"] = True
            for key in ("cover_offset", "thumb_offset"):
                if kf8_meta.get(key) is not None:
                    meta[key] = kf8_meta[key]
            if kf8_meta.get("first_image_index") is not None and meta.get("first_image_index") is None:
                meta["first_image_index"] = kf8_meta["first_image_index"]
            if kf8_meta.get("compression") in (1, 2):
                meta["compression"] = kf8_meta["compression"]
                meta["text_rec_count"] = kf8_meta["text_rec_count"]
                meta["text_length"] = kf8_meta["text_length"]
                meta["extra_flags"] = kf8_meta["extra_flags"]
                text_base = boundary + 2

        first_img = meta.get("first_image_index")
        if first_img is None or first_img <= 0 or first_img >= num_records:
            # 退回到正文记录之后扫描
            first_img = min(num_records, text_base + int(meta.get("text_rec_count") or 1))

        # 1. 扫描全部有效图片记录，保留 0-based 图片索引（与 EXTH cover_offset / thumb_offset 及 HTML recindex 对应）
        images_by_idx: dict[int, bytes] = {}
        ordered_indices: list[int] = []
        for r_idx in range(first_img, num_records):
            self._checkpoint()
            payload = _extract_image_payload(rec(r_idx))
            if payload is not None:
                img_idx = r_idx - first_img
                images_by_idx[img_idx] = payload
                ordered_indices.append(img_idx)

        thumb_off = meta.get("thumb_offset")
        if thumb_off is not None and thumb_off in images_by_idx and len(images_by_idx) > 1:
            images_by_idx.pop(thumb_off, None)
            ordered_indices = [i for i in ordered_indices if i != thumb_off]

        # 2. 若正文为未压缩或 PalmDOC LZ77，解压正文获取精确 HTML 引用顺序与文字书判别
        html_order: list[int] = []
        text_chars = 0
        comp = int(meta.get("compression") or 1)
        if comp in (1, 2):
            chunks: list[bytes] = []
            read_bytes = 0
            rec_count = int(meta.get("text_rec_count") or 0)
            extra_flags = int(meta.get("extra_flags") or 0)
            for k in range(rec_count):
                if text_base + k >= num_records or read_bytes >= 2 * 1024 * 1024:
                    break
                self._checkpoint()
                part = _strip_trailing_entries(rec(text_base + k), extra_flags)
                if comp == 2:
                    part = _palmdoc_decompress(part)
                chunks.append(part)
                read_bytes += len(part)
            html_text = b"".join(chunks).decode(meta["encoding"], "ignore")
            seen_html: set[int] = set()
            for match in _IMG_REF_RE.finditer(html_text):
                if match.group(1):
                    idx0 = int(match.group(1)) - 1  # HTML recindex 是 1-based
                else:
                    idx0 = int(match.group(2), 16) - 1  # kindle:embed:XXXX 是 1-based 十六进制
                if idx0 in images_by_idx and idx0 not in seen_html:
                    seen_html.add(idx0)
                    html_order.append(idx0)
            plain = _TAG_RE.sub("", html_text)
            text_chars = len(re.sub(r"\s+", "", plain))
        else:
            # HUFF/CDIC 等无法直接解压的压缩方式，用 text_length 估算文字书
            if not meta["fixed_layout"] and int(meta.get("text_length") or 0) > 20000:
                if not images_by_idx or int(meta["text_length"]) / max(1, len(images_by_idx)) > 4000:
                    raise kfxio.ReflowableBook("这本 MOBI/AZW3 正文为可重排文字书，不适合整页漫画增强。")

        if not images_by_idx:
            raise kfxio.ReflowableBook("这本 MOBI/AZW3 没有漫画页图，属于纯文字书。")
        if not meta["fixed_layout"] and comp in (1, 2):
            if len(images_by_idx) < 3 and text_chars > 1500:
                raise kfxio.ReflowableBook("这本 MOBI/AZW3 是带少量插图的可重排文字书，不适合整页漫画增强。")
            if text_chars / max(1, len(images_by_idx)) > 600:
                raise kfxio.ReflowableBook("这本 MOBI/AZW3 正文以可重排文字为主，不适合整页漫画增强。")

        # 决定最终页序：优先 HTML 引用顺序（若覆盖足够多页）；否则按记录顺序（封面置顶）
        if html_order and len(html_order) >= max(1, int(len(ordered_indices) * 0.5)):
            final_indices = list(html_order)
            cover_off = meta.get("cover_offset")
            if cover_off is not None and cover_off in images_by_idx and cover_off not in final_indices:
                final_indices.insert(0, cover_off)
        else:
            final_indices = list(ordered_indices)
            cover_off = meta.get("cover_offset")
            if cover_off is not None and cover_off in final_indices:
                final_indices.remove(cover_off)
                final_indices.insert(0, cover_off)

        pages: list[kfxio.PageRef] = []
        page_slices: dict[str, bytes] = {}
        for pos, img_idx in enumerate(final_indices, 1):
            self._checkpoint()
            payload = images_by_idx[img_idx]
            loc = f"mobi-img-{img_idx:04d}"
            size, symbol = _probe_image(payload, pos, loc, enhancement=enhancement, text_enable=text_enable)
            pages.append(kfxio.PageRef(index=pos, fid=loc, location=loc, size=size, symbol=symbol))
            page_slices[loc] = payload

        self._pages = pages
        self._page_slices = page_slices
        self._info = kfxio.BookInfo(
            path=self.path,
            pages=len(pages),
            title=meta["title"] or self.path.stem,
            authors="、".join(meta["authors"]),
            language=meta["language"],
            features={"format": self.path.suffix.lower().lstrip("."), "fixed_layout": meta["fixed_layout"]},
        )
        self.book = _SimpleMetadataProxy(
            {
                "title": self._info.title,
                "language": meta["language"],
                "reading_direction": meta["direction"],
                "page-progression-direction": meta["direction"],
            }
        )

    def page_bytes(self, ref: kfxio.PageRef) -> bytes:
        if not self._opened:
            raise kfxio.KfxError("请先调用 open()。")
        return self._page_slices[ref.location]

    def close(self) -> None:
        self._page_slices.clear()
        self._data = b""
        super().close()


# ------------------------------------------------------------------ CBZ


class CbzBook(_BaseReadOnlyBook):
    """CBZ 漫画包只读适配器（自然排序 + 继承 ComicInfo.xml 元数据）。"""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        super().__init__(path)
        self._zip: zipfile.ZipFile | None = None

    def open(
        self,
        regenerate_identity: bool = False,
        set_metadata: Any = None,
        *,
        enhancement: bool = False,
        text_enable: bool = True,
        cancel_check=None,
    ) -> kfxio.BookInfo:
        del regenerate_identity, set_metadata
        self._cancel_check = cancel_check
        self._checkpoint()
        if not self.path.is_file():
            raise kfxio.KfxError(f"找不到输入文件：{self.path}")
        if self.path.stat().st_size == 0:
            raise kfxio.UnsupportedBook(f"文件是 0 字节（空文件）：{self.path.name}")
        try:
            zf = zipfile.ZipFile(self.path, "r")
        except (zipfile.BadZipFile, OSError) as exc:
            raise kfxio.UnsupportedBook(f"无法打开 CBZ 文件（压缩包损坏）：{exc}") from exc
        self._zip = zf
        try:
            self._parse_cbz(zf, enhancement=enhancement, text_enable=text_enable)
            self._opened = True
            return self._info
        except Exception:
            self.close()
            raise

    def _parse_cbz(self, zf: zipfile.ZipFile, *, enhancement: bool, text_enable: bool) -> None:
        title = ""
        writer = ""
        language = ""
        direction = ""
        members: list[str] = []
        comic_info_name: str | None = None

        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            parts = Path(name).parts
            if any(p == "__MACOSX" or p.startswith(".") for p in parts):
                continue
            if Path(name).name.casefold() == "comicinfo.xml" and comic_info_name is None:
                comic_info_name = name
                continue
            if Path(name).suffix.lower() in _IMAGE_EXTS:
                members.append(name)

        if comic_info_name:
            try:
                root = ET.fromstring(zf.read(comic_info_name)[:_MAX_XML_BYTES])
                for elem in root:
                    tag = _strip_ns(elem.tag).lower()
                    text = (elem.text or "").strip()
                    if tag == "title" and text:
                        title = text
                    elif tag == "writer" and text:
                        writer = text
                    elif tag == "languageiso" and text:
                        language = text
                    elif tag == "manga" and text:
                        low = text.lower()
                        if "righttoleft" in low or low == "yes":
                            direction = "rtl"
                        elif low == "no":
                            direction = "ltr"
            except ET.ParseError:
                pass

        members.sort(key=_natural_key)
        if not members:
            raise kfxio.UnsupportedBook(f"这本 CBZ 里没有可增强的图片页：{self.path.name}")

        pages: list[kfxio.PageRef] = []
        for idx, member in enumerate(members, 1):
            self._checkpoint()
            raw = zf.read(member)
            size, symbol = _probe_image(raw, idx, member, enhancement=enhancement, text_enable=text_enable)
            pages.append(kfxio.PageRef(index=idx, fid=f"cbz-{idx:04d}", location=member, size=size, symbol=symbol))

        self._pages = pages
        self._info = kfxio.BookInfo(
            path=self.path,
            pages=len(pages),
            title=title or self.path.stem,
            authors=writer,
            language=language,
            features={"format": "cbz"},
        )
        self.book = _SimpleMetadataProxy(
            {
                "title": self._info.title,
                "language": language,
                "reading_direction": direction,
                "page-progression-direction": direction,
            }
        )

    def page_bytes(self, ref: kfxio.PageRef) -> bytes:
        if not self._opened or self._zip is None:
            raise kfxio.KfxError("请先调用 open()。")
        return self._zip.read(ref.location)

    def close(self) -> None:
        if self._zip is not None:
            try:
                self._zip.close()
            except OSError:
                pass
            self._zip = None
        super().close()


# ------------------------------------------------------------------ 统一工厂与分类


def open_source_book(path: str | os.PathLike[str]) -> Any:
    """按扩展名创建对应的源书只读视图对象（尚未 open）。"""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix == ".kfx":
        return kfxio.KfxBook(target)
    if suffix == ".epub":
        return EpubBook(target)
    if suffix in (".mobi", ".azw3"):
        return MobiBook(target)
    if suffix == ".cbz":
        return CbzBook(target)
    supported = " / ".join(paths.SUPPORTED_INPUT_SUFFIXES)
    raise kfxio.UnsupportedBook(f"不支持的输入格式：{target.name}（支持 {supported}）")


def classify_input(path: str | os.PathLike[str], cancel_check) -> tuple[str, int, str]:
    """区分漫画、文字书与无法处理的文件；支持 KFX / EPUB / MOBI / AZW3 / CBZ。"""
    target = Path(path)
    if target.suffix.lower() == ".kfx":
        return kfxio.classify_input(target, cancel_check)
    try:
        book = open_source_book(target)
    except Exception as exc:
        return "unsupported", 0, str(exc)
    try:
        cancel_check()
        info = book.open(regenerate_identity=False, cancel_check=cancel_check)
        return "comic", info.pages, ""
    except JobCancelled:
        raise
    except kfxio.ReflowableBook as exc:
        return "text", 0, str(exc) or "可重排文字书"
    except Exception as exc:
        return "unsupported", 0, str(exc)
    finally:
        book.close()

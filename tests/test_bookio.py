# -*- coding: utf-8 -*-
"""多格式漫画输入适配测试（EPUB / MOBI / AZW3 / CBZ）与端到端平板流水线验证。"""
from __future__ import annotations

import io
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for _entry in (str(ROOT), str(ROOT / "runtime")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from app import bookio, enhance, paths, pipeline, queue  # noqa: E402


def _make_img_bytes(color: tuple[int, int, int], size: tuple[int, int] = (48, 64), fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def _build_epub(
    path: Path,
    *,
    pages: list[tuple[str, bytes]],
    fixed_layout: bool = True,
    direction: str = "rtl",
    extra_text: str = "",
    drm_alg: str | None = None,
) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            "</container>",
        )
        if drm_alg:
            zf.writestr(
                "META-INF/encryption.xml",
                f'<?xml version="1.0"?><encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                f'<EncryptedData xmlns="http://www.w3.org/2001/04/xmlenc#">'
                f'<EncryptionMethod Algorithm="{drm_alg}"/></EncryptedData></encryption>',
            )
        manifest_items = []
        spine_items = []
        for idx, (name, raw) in enumerate(pages, 1):
            img_href = f"images/{name}"
            mtype = "image/jpeg" if name.lower().endswith((".jpg", ".jpeg")) else "image/png"
            zf.writestr(f"OEBPS/{img_href}", raw)
            manifest_items.append(f'<item id="img{idx}" href="{img_href}" media-type="{mtype}"/>')
            xhtml_href = f"text/p{idx}.xhtml"
            if idx % 2 == 1:
                body = f'<img src="../{img_href}" alt="p{idx}"/>'
            else:
                body = f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"><image xlink:href="../{img_href}"/></svg>'
            zf.writestr(
                f"OEBPS/{xhtml_href}",
                f'<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml"><body>{body}<p>{extra_text}</p></body></html>',
            )
            manifest_items.append(f'<item id="p{idx}" href="{xhtml_href}" media-type="application/xhtml+xml"/>')
            spine_items.append(f'<itemref idref="p{idx}"/>')

        layout_meta = '<meta property="rendition:layout">pre-paginated</meta>' if fixed_layout else ""
        opf = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            "<dc:title>测试EPUB漫画</dc:title><dc:creator>作者甲</dc:creator><dc:language>ja</dc:language>"
            f"{layout_meta}</metadata>"
            f'<manifest>{"".join(manifest_items)}</manifest>'
            f'<spine page-progression-direction="{direction}">{"".join(spine_items)}</spine>'
            "</package>"
        )
        zf.writestr("OEBPS/content.opf", opf)
    return path


def _build_mobi(
    path: Path,
    *,
    html: str,
    images: list[bytes],
    encryption: int = 0,
    fixed_layout: bool = True,
    direction: str = "rtl",
    cover_offset: int | None = None,
    thumb_offset: int | None = None,
) -> Path:
    html_bytes = html.encode("utf-8")
    exth_entries: list[tuple[int, bytes]] = [
        (100, "漫画家乙".encode("utf-8")),
        (503, "测试MOBI漫画".encode("utf-8")),
        (524, b"zh"),
        (527, direction.encode("ascii")),
    ]
    if fixed_layout:
        exth_entries.append((531, b"true"))
    if cover_offset is not None:
        exth_entries.append((201, struct.pack(">I", cover_offset)))
    if thumb_offset is not None:
        exth_entries.append((202, struct.pack(">I", thumb_offset)))

    exth_body = bytearray()
    for rtype, val in exth_entries:
        exth_body.extend(struct.pack(">II", rtype, 8 + len(val)))
        exth_body.extend(val)
    exth = b"EXTH" + struct.pack(">II", 12 + len(exth_body), len(exth_entries)) + bytes(exth_body)

    hdr_len = 232
    first_image_index = 2  # rec 0 = header, rec 1 = html text, rec 2+ = images
    palmdoc = struct.pack(">HHIHHH", 1, 0, len(html_bytes), 1, 4096, encryption) + b"\x00\x00"
    mobi_hdr = bytearray(hdr_len)
    mobi_hdr[0:4] = b"MOBI"
    struct.pack_into(">I", mobi_hdr, 4, hdr_len)
    struct.pack_into(">I", mobi_hdr, 8, 2)  # mobi_type
    struct.pack_into(">I", mobi_hdr, 12, 65001)  # UTF-8
    struct.pack_into(">I", mobi_hdr, 92, first_image_index)
    struct.pack_into(">I", mobi_hdr, 112, 0x40)  # EXTH flag
    rec0 = palmdoc + bytes(mobi_hdr) + exth

    records = [rec0, html_bytes] + list(images)
    num_rec = len(records)
    pdb_hdr = bytearray(78)
    pdb_hdr[0:10] = b"TestManga\x00"
    pdb_hdr[60:64] = b"BOOK"
    pdb_hdr[64:68] = b"MOBI"
    struct.pack_into(">H", pdb_hdr, 76, num_rec)

    offset = 78 + num_rec * 8 + 2
    rec_table = bytearray()
    for i, r in enumerate(records):
        rec_table.extend(struct.pack(">IB3s", offset, 0, i.to_bytes(3, "big")))
        offset += len(r)
    path.write_bytes(bytes(pdb_hdr) + bytes(rec_table) + b"\x00\x00" + b"".join(records))
    return path


def _build_cbz(path: Path, pages: list[tuple[str, bytes]], comic_info: str = "") -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        if comic_info:
            zf.writestr("ComicInfo.xml", comic_info)
        zf.writestr("__MACOSX/._ghost.png", b"junk")
        for name, raw in pages:
            zf.writestr(name, raw)
    return path


class _FakeEnhancer:
    def __init__(self, cfg, log=None, cancel=None):
        self.cfg = cfg
        self.device = "cpu"

    def enhance(self, page: Image.Image, cancel=None):
        w = max(1, round(page.width * self.cfg.output_scale))
        h = max(1, round(page.height * self.cfg.output_scale))
        out = page.convert("RGB").resize((w, h), Image.Resampling.NEAREST)
        return enhance.EnhanceResult(image=out, regions=[], mono=False, text_boxes=0, timings={}, notes={})

    def close(self):
        pass


class BookIoTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_epub_comic_order_metadata_and_font_obfuscation(self) -> None:
        p1 = _make_img_bytes((220, 20, 20), (40, 60), "PNG")
        p2 = _make_img_bytes((20, 220, 20), (44, 60), "JPEG")
        epub = _build_epub(
            self.root / "manga.epub",
            pages=[("01.png", p1), ("02.jpg", p2)],
            drm_alg="http://www.idpf.org/2008/embedding",
        )
        kind, count, reason = bookio.classify_input(epub, lambda: None)
        self.assertEqual((kind, count, reason), ("comic", 2, ""))
        book = bookio.open_source_book(epub)
        try:
            info = book.open(cancel_check=lambda: None)
            self.assertEqual(info.title, "测试EPUB漫画")
            self.assertEqual(info.authors, "作者甲")
            self.assertEqual(info.pages, 2)
            self.assertEqual(book.book.get_metadata_value("reading_direction"), "rtl")
            self.assertEqual([p.size for p in book.pages()], [(40, 60), (44, 60)])
        finally:
            book.close()

    def test_epub_rejects_drm_and_reflowable_novel(self) -> None:
        p1 = _make_img_bytes((120, 120, 120))
        drm_epub = _build_epub(
            self.root / "drm.epub",
            pages=[("01.png", p1)],
            drm_alg="http://www.w3.org/2001/04/xmlenc#aes128-cbc",
        )
        kind, _, msg = bookio.classify_input(drm_epub, lambda: None)
        self.assertEqual(kind, "unsupported")
        self.assertIn("DRM", msg)

        novel_epub = _build_epub(
            self.root / "novel.epub",
            pages=[("cover.png", p1)],
            fixed_layout=False,
            extra_text="这是一段非常长的纯文字小说正文内容" * 120,
        )
        kind, _, _ = bookio.classify_input(novel_epub, lambda: None)
        self.assertEqual(kind, "text")

    def test_mobi_and_azw3_order_cres_thumbnail_skip_and_drm(self) -> None:
        img0 = _make_img_bytes((10, 10, 200), (40, 50), "PNG")
        img1 = b"CRES" + b"\x00" * 8 + _make_img_bytes((200, 10, 10), (42, 52), "JPEG")
        thumb = _make_img_bytes((99, 99, 99), (16, 16), "JPEG")
        # HTML 引用顺序故意为 img1 在前、img0 在后，并标明 img2 是缩略图
        mobi = _build_mobi(
            self.root / "comic.azw3",
            html='<html><body><img recindex="00002"/><img recindex="00001"/></body></html>',
            images=[img0, img1, thumb],
            thumb_offset=2,
        )
        kind, count, _ = bookio.classify_input(mobi, lambda: None)
        self.assertEqual((kind, count), ("comic", 2))
        book = bookio.open_source_book(mobi)
        try:
            info = book.open(cancel_check=lambda: None)
            self.assertEqual(info.title, "测试MOBI漫画")
            self.assertEqual(info.authors, "漫画家乙")
            self.assertEqual(book.book.get_metadata_value("reading_direction"), "rtl")
            self.assertEqual([p.size for p in book.pages()], [(42, 52), (40, 50)])
        finally:
            book.close()

        drm_mobi = _build_mobi(
            self.root / "locked.mobi",
            html="<html><body></body></html>",
            images=[img0],
            encryption=2,
        )
        kind, _, msg = bookio.classify_input(drm_mobi, lambda: None)
        self.assertEqual(kind, "unsupported")
        self.assertIn("DRM", msg)

        novel_mobi = _build_mobi(
            self.root / "novel.mobi",
            html="<html><body>" + ("纯文字小说章节内容" * 260) + "</body></html>",
            images=[img0],
            fixed_layout=False,
        )
        kind, _, _ = bookio.classify_input(novel_mobi, lambda: None)
        self.assertEqual(kind, "text")

    def test_cbz_natural_sort_metadata_and_queue_output_guard(self) -> None:
        p1 = _make_img_bytes((10, 20, 30), (30, 40), "PNG")
        p2 = _make_img_bytes((40, 50, 60), (32, 40), "PNG")
        p10 = _make_img_bytes((70, 80, 90), (34, 40), "PNG")
        cbz = _build_cbz(
            self.root / "vol1.cbz",
            pages=[("page10.png", p10), ("page2.png", p2), ("page1.png", p1)],
            comic_info="<ComicInfo><Title>自然排序漫画</Title><Writer>画师丙</Writer><Manga>YesAndRightToLeft</Manga></ComicInfo>",
        )
        book = bookio.open_source_book(cbz)
        try:
            info = book.open(cancel_check=lambda: None)
            self.assertEqual(info.title, "自然排序漫画")
            self.assertEqual(info.authors, "画师丙")
            self.assertEqual(book.book.get_metadata_value("reading_direction"), "rtl")
            self.assertEqual([p.size for p in book.pages()], [(30, 40), (32, 40), (34, 40)])
        finally:
            book.close()

        # 队列接受多格式，且自动拒绝工具自身的 CBZ 成品
        own_cbz = self.root / "vol1_平板4倍_画面与文字增强无损.cbz"
        own_cbz.write_bytes(b"PK")
        q = queue.JobQueue()
        res = q.add([cbz, own_cbz])
        self.assertEqual((res.added, res.rejected), (1, 1))
        self.assertEqual(paths.first_kfx_arg(["exe", str(cbz)]), cbz)

    def test_pipeline_end_to_end_epub_and_mobi_to_tablet_cbz(self) -> None:
        p1 = _make_img_bytes((240, 240, 240), (32, 48), "PNG")
        p2 = _make_img_bytes((200, 180, 160), (32, 48), "JPEG")
        epub = _build_epub(self.root / "demo.epub", pages=[("01.png", p1), ("02.jpg", p2)])
        mobi = _build_mobi(
            self.root / "demo.mobi",
            html='<html><body><img recindex="00001"/><img recindex="00002"/></body></html>',
            images=[p1, p2],
        )

        # 非 KFX 选 kindle 档必须明确拒收
        with self.assertRaises(pipeline.JobFailed) as ctx:
            pipeline.run_job(input_path=epub, output_path=self.root / "bad.kfx", profile="kindle", force=True)
        self.assertIn("仅支持 .kfx", str(ctx.exception))

        # EPUB & MOBI 走平板 CBZ 完整端到端增强 + verify
        with mock.patch.object(enhance, "Enhancer", _FakeEnhancer), \
             mock.patch.object(pipeline, "_check_models", return_value=[]):
            for src, out_name in ((epub, "epub_out.cbz"), (mobi, "mobi_out.cbz")):
                out_cbz = self.root / out_name
                res = pipeline.run_job(
                    input_path=src,
                    output_path=out_cbz,
                    profile="tablet-balanced",
                    force=True,
                    device="cpu",
                )
                self.assertTrue(res["ok"])
                self.assertTrue(out_cbz.is_file())
                self.assertEqual(res["pages"], 2)
                self.assertEqual(res["checks"]["reading_direction"], "YesAndRightToLeft")
                self.assertEqual(res["checks"]["page_pixels_checked"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

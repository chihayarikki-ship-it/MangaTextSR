# -*- coding: utf-8 -*-
r"""app.kfxio 的真书回归：结构快照、重封装、以及校验器必须拦住的坏文件。

默认用本机样书，路径可用环境变量覆盖：

    set KFX_TEST_BOOK=D:\books\样书.kfx
    runtime\python\python.exe -X utf8 tests\test_kfxio.py -v

只做结构操作（不加载模型、不换图），单次打开约 0.3 s。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import cache, kfxio  # noqa: E402

_RAW_SAMPLE = os.environ.get("KFX_TEST_BOOK", "").strip()
SAMPLE = Path(_RAW_SAMPLE) if _RAW_SAMPLE else Path("__no_sample__.kfx")
HAS_SAMPLE = SAMPLE.is_file()


@unittest.skipUnless(HAS_SAMPLE, f"样书不存在：{SAMPLE}")
class OpenTest(unittest.TestCase):
    def test_open_reports_pages_and_identity(self) -> None:
        book = kfxio.KfxBook(SAMPLE)
        try:
            info = book.open()
            self.assertEqual(info.pages, 95)
            self.assertEqual(book.page_count(), 95)
            self.assertTrue(info.title)
            first = book.pages()[0]
            self.assertEqual(first.name, "e6")
            self.assertEqual(first.size, (960, 1280))
            self.assertEqual(first.symbol, "$285")
            self.assertEqual(str(first.thumbnail_fid), "e6-thumb")
            self.assertEqual(len(book.identity.get("asin", "")), 32)
        finally:
            book.close()

    def test_navigation_digest_is_stable_across_opens(self) -> None:
        first = kfxio.KfxBook(SAMPLE)
        second = kfxio.KfxBook(SAMPLE)
        try:
            first.open(regenerate_identity=False)
            second.open(regenerate_identity=False)
            a = first.navigation_snapshot()
            b = second.navigation_snapshot()
            self.assertEqual(a["digest"], b["digest"])
            self.assertEqual(a["count"], b["count"])
            self.assertGreater(a["count"], 500)
            self.assertEqual(a["pages"], [page.name for page in first.pages()])
            self.assertIn("$389", a["by_type"])
            self.assertIn("$538", a["by_type"])
        finally:
            first.close()
            second.close()

    def test_companion_containers_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            book_dir = Path(tmp)
            book = book_dir / "sample.kfx"
            book.write_bytes(b"CONT")
            sidecar = book_dir / "sample.sdr"
            sidecar.mkdir()
            (sidecar / "part1.kfx").write_bytes(b"CONT")
            found = kfxio.KfxBook._companions(book)
            self.assertEqual([p.name for p in found], ["part1.kfx"])
            self.assertEqual(kfxio.KfxBook._companions(book_dir / "other.kfx"), [])

    def test_missing_and_wrong_suffix(self) -> None:
        with self.assertRaises(kfxio.KfxError):
            kfxio.KfxBook(ROOT / "不存在.kfx").open()
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "book.epub"
            other.write_bytes(b"x")
            with self.assertRaises(kfxio.UnsupportedBook):
                kfxio.KfxBook(other).open()

    def test_garbage_content_is_reported_in_chinese(self) -> None:
        """`.kfx` 里装的不是真正的 KFX 时，用户不该看到 "6e 6f 74 20 61 20 6b 66"。"""
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "假书.kfx"
            fake.write_bytes(b"not a kfx at all")
            with self.assertRaises(kfxio.UnsupportedBook) as ctx:
                kfxio.KfxBook(fake).open()
            message = str(ctx.exception)
            self.assertIn("无法解析", message)
            self.assertIn("DRM", message)

    def test_empty_file_does_not_end_with_an_empty_colon(self) -> None:
        """0 字节文件要直接说清"空文件"，别把提示写成"…：）"这种半截话。"""
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "空的.kfx"
            fake.write_bytes(b"")
            with self.assertRaises(kfxio.UnsupportedBook) as ctx:
                kfxio.KfxBook(fake).open()
            message = str(ctx.exception)
            self.assertIn("0 字节", message)
            self.assertIn("空的.kfx", message)
            self.assertFalse(message.rstrip().endswith("：）"), message)
            self.assertGreater(len(message), 20)


@unittest.skipUnless(HAS_SAMPLE, f"样书不存在：{SAMPLE}")
class RoundtripTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def build(self) -> tuple[Path, dict, dict]:
        """只改内容标识、不换图，写一份候选文件并返回 (候选, expected, nav)。"""
        book = kfxio.KfxBook(SAMPLE)
        try:
            book.open()
            nav = book.navigation_snapshot()
            out = self.tmp / "candidate.kfx"
            book.write_single_kfx(out)
            expected = {
                "pages": [page.name for page in book.pages()],
                "images": {},
                "thumbs": {},
                "asin": book.identity.get("asin", ""),
            }
        finally:
            book.close()
        return out, expected, nav

    def test_clean_roundtrip_passes(self) -> None:
        candidate, expected, nav = self.build()
        checks = kfxio.verify(
            candidate=candidate,
            expected=expected,
            nav_before=nav,
            source_sha256=cache.file_sha256(SAMPLE),
            source_path=SAMPLE,
        )
        self.assertEqual(checks["page_count"], 95)
        self.assertTrue(checks["navigation_matches"])
        self.assertTrue(checks["page_order_and_references"])
        self.assertEqual(checks["images_checked"], 0)
        self.assertFalse(checks["kindle_device_tested"])
        self.assertTrue(candidate.read_bytes()[:4] == b"CONT")

    def test_bad_header_is_rejected(self) -> None:
        candidate, expected, nav = self.build()
        candidate.write_bytes(b"XXXX" + candidate.read_bytes()[4:])
        with self.assertRaises(kfxio.ValidationError):
            kfxio.verify(candidate, expected, nav, cache.file_sha256(SAMPLE), SAMPLE)

    def test_truncated_container_is_rejected(self) -> None:
        candidate, expected, nav = self.build()
        data = candidate.read_bytes()
        candidate.write_bytes(data[: int(len(data) * 0.8)])
        with self.assertRaises(kfxio.ValidationError):
            kfxio.verify(candidate, expected, nav, cache.file_sha256(SAMPLE), SAMPLE)

    def test_wrong_asin_is_rejected(self) -> None:
        candidate, expected, nav = self.build()
        expected["asin"] = "B" * 32
        with self.assertRaises(kfxio.ValidationError):
            kfxio.verify(candidate, expected, nav, cache.file_sha256(SAMPLE), SAMPLE)

    def test_changed_source_is_rejected(self) -> None:
        candidate, expected, nav = self.build()
        with self.assertRaises(kfxio.ValidationError):
            kfxio.verify(candidate, expected, nav, "0" * 64, SAMPLE)

    def _page2_fingerprint(self) -> dict:
        book = kfxio.KfxBook(SAMPLE)
        try:
            book.open(regenerate_identity=False)
            ref = book.pages()[1]
            return {
                str(ref.fid): {
                    "page": 2,
                    "sha256": cache.bytes_sha256(book.page_bytes(ref)),
                    "symbol": str(ref.symbol),
                }
            }
        finally:
            book.close()

    def test_untouched_pages_are_checked_byte_for_byte(self) -> None:
        candidate, expected, nav = self.build()
        expected["untouched"] = self._page2_fingerprint()
        checks = kfxio.verify(candidate, expected, nav, cache.file_sha256(SAMPLE), SAMPLE)
        self.assertEqual(checks["untouched_checked"], 1)

    def test_tampered_untouched_page_is_rejected(self) -> None:
        from PIL import Image

        untouched = self._page2_fingerprint()
        book = kfxio.KfxBook(SAMPLE)
        try:
            book.open()
            nav = book.navigation_snapshot()
            ref = book.pages()[1]
            solid = Image.new("RGB", (int(ref.size[0]), int(ref.size[1])), (255, 255, 255))
            book.set_page_image(ref, solid)  # 偷偷把第 2 页换了
            candidate = self.tmp / "tampered.kfx"
            book.write_single_kfx(candidate)
            expected = {
                "pages": [page.name for page in book.pages()],
                "images": {},
                "thumbs": {},
                "untouched": untouched,  # 却声称第 2 页没动
                "asin": book.identity.get("asin", ""),
            }
        finally:
            book.close()
        with self.assertRaises(kfxio.ValidationError) as ctx:
            kfxio.verify(candidate, expected, nav, cache.file_sha256(SAMPLE), SAMPLE)
        self.assertIn("未增强", str(ctx.exception))


@unittest.skipUnless(HAS_SAMPLE, f"样书不存在：{SAMPLE}")
class PageImageTest(unittest.TestCase):
    def test_set_page_image_updates_description_and_bytes(self) -> None:
        book = kfxio.KfxBook(SAMPLE)
        try:
            book.open()
            ref = book.pages()[0]
            original = book.page_image(ref)
            bigger = original.resize((original.size[0] * 2, original.size[1] * 2))
            written = book.set_page_image(ref, bigger)
            self.assertEqual(written["size"], [1920, 2560])
            self.assertEqual(written["page"], 1)
            desc = book.book.fragments.get(ftype="$164", fid=ref.fid)
            self.assertEqual(int(desc.value.get("$422")), 1920)
            self.assertEqual(int(desc.value.get("$423")), 2560)
            self.assertEqual(str(desc.value.get("$161")), "$285")
            self.assertEqual(str(desc.value.get("$162")), "image/jpg")
            self.assertEqual(len(book.page_bytes(ref)), written["bytes"])
            with self.assertRaises(kfxio.KfxError):
                book.set_page_image(ref, bigger, encoding="webp")
        finally:
            book.close()

    def test_grayscale_page_is_written_as_single_channel_without_changing_pixels(self) -> None:
        """灰阶页写单通道 JPEG：字节更少，解出来的画面必须与三通道版逐像素一样。"""
        from PIL import ImageChops

        book = kfxio.KfxBook(SAMPLE)
        try:
            book.open()
            ref = book.pages()[0]
            rgb = book.page_image(ref).convert("L").convert("RGB")
            self.assertTrue(kfxio._looks_gray(rgb), "三通道相等的页应当被认成灰阶")

            color_bytes = kfxio._encode_jpeg(rgb, mono=False)
            gray_bytes = kfxio._encode_jpeg(rgb, mono=True)
            self.assertLess(len(gray_bytes), len(color_bytes), "灰度版必须更小")

            color_decoded = kfxio._decode_image(color_bytes).convert("L")
            gray_decoded = kfxio._decode_image(gray_bytes)
            self.assertEqual(gray_decoded.mode, "L", "灰度页要解成单通道")
            worst = ImageChops.difference(color_decoded, gray_decoded).getextrema()[1]
            self.assertEqual(worst, 0, "灰度编码解出来的像素必须与彩色编码完全一致")

            written = book.set_page_image(ref, rgb, mono=True)
            self.assertEqual(written["bytes"], len(gray_bytes))
            self.assertEqual(book.page_image(ref).mode, "L")
        finally:
            book.close()

    def test_colored_page_is_not_flattened(self) -> None:
        from PIL import Image

        banded = Image.new("RGB", (32, 32), (10, 200, 30))
        self.assertFalse(kfxio._looks_gray(banded), "有彩色就不能当灰阶压掉通道")

    def test_thumbnail_keeps_original_size(self) -> None:
        book = kfxio.KfxBook(SAMPLE)
        try:
            book.open()
            ref = book.pages()[0]
            desc = book.book.fragments.get(ftype="$164", fid=ref.thumbnail_fid)
            raw = book.book.fragments.get(ftype="$417", fid=desc.value.get("$165"))
            original = kfxio._decode_image(raw.value.tobytes())

            image = book.page_image(ref)
            bigger = image.resize((image.size[0] * 2, image.size[1] * 2))
            thumb = book.sync_thumbnail(ref, bigger)
            self.assertIsNotNone(thumb)
            self.assertEqual(thumb["resource"], "e6-thumb")
            self.assertEqual(thumb["size"], list(original.size), "缩略图必须保持原有像素尺寸")
            self.assertEqual(int(desc.value.get("$422")), original.size[0])
            self.assertEqual(int(desc.value.get("$423")), original.size[1])
            self.assertEqual(str(desc.value.get("$161")), "$285")
        finally:
            book.close()



class CompanionOpenTest(unittest.TestCase):
    def test_open_rejects_companions_before_decoder(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "漫画.kfx"
            source.write_bytes(b"CONT")
            part = source.with_suffix(".sdr") / "nested" / "part.res"
            part.parent.mkdir(parents=True)
            part.write_bytes(b"CONT")
            decoder = mock.Mock(side_effect=AssertionError("不应进入 decoder"))
            with mock.patch.object(kfxio, "_kfx", return_value=(decoder, None, None, None)):
                with self.assertRaisesRegex(kfxio.UnsupportedBook, "伴随文件"):
                    kfxio.KfxBook(source).open()
            decoder.assert_not_called()

    def test_companions_match_recursive_container_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "漫画.kfx"
            source.write_bytes(b"CONT")
            sidecar = source.with_suffix(".sdr")
            expected = ["nested/part.RES", "part.azw8", "nbk", "metadata.md"]
            ignored = ["bookmanifest.kfx", "._junk.kfx", "nested/page.jpg", "note.txt", "nbk-journal"]
            for name in expected + ignored:
                target = sidecar / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"CONT")
            found = {p.relative_to(sidecar).as_posix() for p in kfxio.KfxBook._companions(source)}
            self.assertEqual(found, set(expected))


@unittest.skipUnless(HAS_SAMPLE, f"样书不存在：{SAMPLE}")
class SharedResourceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def fixture(self, *, payload=False, thumbnail=False) -> Path:
        source = kfxio.KfxBook(SAMPLE)
        try:
            source.open(regenerate_identity=False)
            refs = source.pages()
            first = refs[0]
            second = next(p for p in reversed(refs) if p.size == first.size and p.fid != first.fid)
            a = source.book.fragments.get(ftype="$164", fid=first.fid)
            b = source.book.fragments.get(ftype="$164", fid=second.fid)
            _, _, _, IS = kfxio._kfx()
            if payload:
                b.value[IS("$165")] = a.value["$165"]
            if thumbnail:
                b.value[IS("$214")] = a.value["$214"]
            # Rebuild once: fixture should not retain abandoned original resources.
            source.book.check_fragment_usage(rebuild=True, ignore_extra=False)
            source.book.check_symbol_table(rebuild=True)
            target = self.root / ("payload.kfx" if payload else "thumbnail.kfx")
            source.write_single_kfx(target)
            self.first_name, self.second_name = first.name, second.name
            return target
        finally:
            source.close()

    def test_shared_payload_stays_original_for_other_page(self) -> None:
        source = self.fixture(payload=True)
        book = kfxio.KfxBook(source)
        try:
            book.open()
            refs = {p.name: p for p in book.pages()}
            a, b = refs[self.first_name], refs[self.second_name]
            original = book.page_bytes(b)
            expected_size = b.size
            bigger = book.page_image(a).resize((a.size[0] * 2, a.size[1] * 2))
            book.set_page_image(a, bigger)
            self.assertEqual(book.page_bytes(b), original)
            self.assertEqual(book.page_image(b).size, expected_size)
            self.assertNotEqual(a.location, b.location)
        finally:
            book.close()

    def test_shared_payload_can_roundtrip_after_both_pages_enhanced(self) -> None:
        source = self.fixture(payload=True)
        book = kfxio.KfxBook(source)
        try:
            book.open()
            nav = book.navigation_snapshot()
            refs = {p.name: p for p in book.pages()}
            expected_images = {}
            for name in [self.first_name, self.second_name]:
                ref = refs[name]
                original = book.page_image(ref)
                self.assertEqual(original.size, ref.size)
                bigger = original.resize((ref.size[0] * 2, ref.size[1] * 2))
                expected_images[name] = book.set_page_image(ref, bigger)
            candidate = self.root / "enhanced.kfx"
            book.write_single_kfx(candidate)
            expected = {"pages": [p.name for p in book.pages()], "images": expected_images,
                        "thumbs": {}, "asin": book.identity["asin"]}
        finally:
            book.close()
        checks = kfxio.verify(candidate, expected, nav, cache.file_sha256(source), source)
        self.assertEqual(checks["images_checked"], 2)
        self.assertTrue(checks["navigation_matches"])

    def test_shared_thumbnail_checked_once_and_each_reference_verified(self) -> None:
        source = self.fixture(thumbnail=True)
        book = kfxio.KfxBook(source)
        try:
            book.open()
            nav = book.navigation_snapshot()
            refs = {p.name: p for p in book.pages()}
            images = {}
            thumbs = {}
            for name in [self.first_name, self.second_name]:
                ref = refs[name]
                image = book.page_image(ref).resize((ref.size[0] * 2, ref.size[1] * 2))
                images[name] = book.set_page_image(ref, image)
                key = str(ref.thumbnail_fid)
                if key in thumbs:
                    thumbs[key]["page_fids"].append(name)
                else:
                    thumb = book.sync_thumbnail(ref, image)
                    thumb["page_fids"] = [name]
                    thumbs[key] = thumb
            candidate = self.root / "shared-thumb-output.kfx"
            book.write_single_kfx(candidate)
            expected = {"pages": [p.name for p in book.pages()], "images": images,
                        "thumbs": thumbs, "asin": book.identity["asin"]}
        finally:
            book.close()
        checks = kfxio.verify(candidate, expected, nav, cache.file_sha256(source), source)
        self.assertEqual(checks["thumbnails_checked"], 1)
        key = next(iter(thumbs))
        thumbs[key]["page_fids"] = [self.first_name]
        with self.assertRaisesRegex(kfxio.ValidationError, "缩略图引用"):
            kfxio.verify(candidate, expected, nav, cache.file_sha256(source), source)


if __name__ == "__main__":
    unittest.main(verbosity=2)

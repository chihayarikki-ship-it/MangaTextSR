"""损坏输入、透明背景与大图预算的回归；真实容器只在临时目录构造。"""
from __future__ import annotations

import hashlib
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime")]

from PIL import Image
from app import cache, config, kfxio, pipeline
from tests.test_kfxio import SAMPLE, HAS_SAMPLE


class TransparencyTest(unittest.TestCase):
    def decoded(self, image, fmt="PNG"):
        stream = io.BytesIO()
        image.save(stream, format=fmt)
        return kfxio._decode_image(stream.getvalue())

    def test_rgba_is_composited_on_white(self):
        image = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
        image.putpixel((1, 0), (255, 0, 0, 128))
        result = self.decoded(image)
        self.assertEqual(result.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(result.getpixel((1, 0)), (255, 127, 127))

    def test_la_alpha_is_respected(self):
        image = Image.new("LA", (2, 1), (0, 0))
        image.putpixel((1, 0), (0, 128))
        result = self.decoded(image)
        self.assertEqual(result.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(result.getpixel((1, 0)), (127, 127, 127))

    def test_palette_transparency_png_and_gif(self):
        image = Image.new("P", (2, 1), 0)
        image.putpalette([0, 0, 0, 20, 50, 100] + [0] * (768 - 6))
        image.putpixel((1, 0), 1)
        image.info["transparency"] = 0
        for fmt in ("PNG", "GIF"):
            with self.subTest(fmt=fmt):
                result = self.decoded(image, fmt)
                self.assertEqual(result.getpixel((0, 0)), (255, 255, 255))
                self.assertEqual(result.getpixel((1, 0)), (20, 50, 100))

    def test_rgb_transparent_key_is_respected(self):
        image = Image.new("RGB", (2, 1), (0, 0, 0))
        image.putpixel((1, 0), (20, 50, 100))
        image.info["transparency"] = (0, 0, 0)
        result = self.decoded(image)
        self.assertEqual(result.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(result.getpixel((1, 0)), (20, 50, 100))

    def test_gray_pixels_are_preserved(self):
        result = self.decoded(Image.new("L", (2, 2), 123))
        self.assertEqual(result.mode, "L")
        self.assertEqual(result.getpixel((0, 0)), 123)

    def test_enhancer_uses_the_same_alpha_conversion(self):
        from app.enhance import _as_rgb
        self.assertEqual(_as_rgb(Image.new("RGBA", (2, 2), (0, 0, 0, 0))).getpixel((0, 0)), (255, 255, 255))


@unittest.skipUnless(HAS_SAMPLE, f"样书不存在：{SAMPLE}")
class ContainerIntegrityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def mutate(self, name, transform):
        target = self.folder / name
        target.write_bytes(transform(SAMPLE.read_bytes()))
        return target

    @staticmethod
    def wrong_sha(data):
        header = struct.unpack_from("<L", data, 6)[0]
        sha = hashlib.sha1(data[header:]).hexdigest().encode("ascii")
        offset = data.find(sha)
        assert offset >= 0
        return data[:offset] + (b"0" if data[offset:offset + 1] != b"0" else b"1") + data[offset + 1:]

    def test_wrong_container_checksum_rejected(self):
        path = self.mutate("bad-sha.kfx", self.wrong_sha)
        book = kfxio.KfxBook(path)
        self.addCleanup(book.close)
        with self.assertRaisesRegex(kfxio.UnsupportedBook, "校验|SHA|sha"):
            book.open()

    def test_unknown_container_version_rejected(self):
        path = self.mutate("bad-version.kfx", lambda data: data[:4] + struct.pack("<H", 99) + data[6:])
        book = kfxio.KfxBook(path)
        self.addCleanup(book.close)
        with self.assertRaisesRegex(kfxio.UnsupportedBook, "版本|version"):
            book.open()

    def damaged_book(self, *, wrong_size=False):
        book = kfxio.KfxBook(SAMPLE)
        book.open()
        self.addCleanup(book.close)
        ref = book.pages()[0]
        if wrong_size:
            _, _, _, IS = kfxio._kfx()
            book.book.fragments.get(ftype="$164", fid=ref.fid).value[IS("$422")] += 1
        else:
            IonBLOB = kfxio._kfx()[2]
            book._raw(ref.location).value = IonBLOB(b"not an image")
        nav = book.navigation_snapshot()
        expected = {"pages": [r.name for r in book.pages()], "images": {}, "thumbs": {},
                    "untouched": {ref.name: {"page": 1, "sha256": cache.bytes_sha256(book.page_bytes(ref)), "symbol": ref.symbol}},
                    "asin": book.identity["asin"]}
        path = self.folder / ("wrong-size.kfx" if wrong_size else "bad-image.kfx")
        book.write_single_kfx(path)
        return path, expected, nav

    def test_bad_embedded_image_rejected_by_precheck(self):
        path, _, _ = self.damaged_book()
        with self.assertRaisesRegex(kfxio.UnsupportedBook, "第 1 页.*图片"):
            pipeline.run_job(path, self.folder / "unused.kfx", inspect=True)
        self.assertFalse((self.folder / "unused.kfx").exists())

    def test_bad_untouched_image_rejected_by_verify(self):
        path, expected, nav = self.damaged_book()
        with self.assertRaisesRegex(kfxio.ValidationError, "第 1 页.*图片"):
            kfxio.verify(path, expected, nav, cache.file_sha256(SAMPLE), SAMPLE)

    def test_wrong_declared_size_rejected_by_open(self):
        path, _, _ = self.damaged_book(wrong_size=True)
        book = kfxio.KfxBook(path)
        self.addCleanup(book.close)
        with self.assertRaisesRegex(kfxio.UnsupportedBook, "第 1 页.*尺寸"):
            book.open()

    def test_wrong_declared_size_rejected_by_verify(self):
        path, expected, nav = self.damaged_book(wrong_size=True)
        with self.assertRaisesRegex(kfxio.ValidationError, "第 1 页.*尺寸"):
            kfxio.verify(path, expected, nav, cache.file_sha256(SAMPLE), SAMPLE)

    def test_referenced_bad_thumbnail_is_rejected(self):
        book = kfxio.KfxBook(SAMPLE)
        book.open()
        self.addCleanup(book.close)
        refs = book.pages()
        thumb = book.book.fragments.get(ftype="$164", fid=refs[0].thumbnail_fid)
        raw = book.book.fragments.get(ftype="$417", fid=thumb.value.get("$165"))
        raw.value = kfxio._kfx()[2](b"bad thumbnail")
        nav = book.navigation_snapshot()
        expected = {"pages": [r.name for r in refs], "images": {}, "thumbs": {}, "asin": book.identity["asin"]}
        path = self.folder / "bad-thumb.kfx"
        book.write_single_kfx(path)
        incoming = kfxio.KfxBook(path)
        self.addCleanup(incoming.close)
        with self.assertRaisesRegex(kfxio.UnsupportedBook, "thumb.*图片|图片.*thumb"):
            incoming.open()
        with self.assertRaisesRegex(kfxio.ValidationError, "thumb.*图片|图片.*thumb"):
            kfxio.verify(path, expected, nav, cache.file_sha256(SAMPLE), SAMPLE)

    def test_transparent_png_and_gif_pages_in_real_kfx(self):
        for fmt, symbol, mime in (("PNG", "$284", "image/png"), ("GIF", "$286", "image/gif")):
            with self.subTest(format=fmt):
                book = kfxio.KfxBook(SAMPLE)
                book.open()
                self.addCleanup(book.close)
                ref = book.pages()[0]
                picture = Image.new("RGBA", ref.size, (0, 0, 0, 0))
                picture.paste((0, 0, 0, 255), (20, 20, 80, 80))
                stream = io.BytesIO()
                picture.save(stream, format=fmt)
                _, _, IonBLOB, IS = kfxio._kfx()
                book._raw(ref.location).value = IonBLOB(stream.getvalue())
                desc = book.book.fragments.get(ftype="$164", fid=ref.fid)
                desc.value[IS("$161")] = IS(symbol)
                desc.value[IS("$162")] = mime
                path = self.folder / (fmt.lower() + ".kfx")
                book.write_single_kfx(path)
                incoming = kfxio.KfxBook(path)
                self.addCleanup(incoming.close)
                info = incoming.open(enhancement=True)
                self.assertEqual(info.pages, 95)
                image = incoming.page_image(incoming.pages()[0])
                self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
                self.assertEqual(image.getpixel((40, 40)), (0, 0, 0))

    def test_gui_precheck_applies_enhancement_budget(self):
        from app import worker
        events = []
        with mock.patch.object(config, "MAX_ENHANCE_PIXELS", 100), mock.patch.object(worker, "emit", events.append):
            worker.run_precheck(str(SAMPLE))
        results = [event for event in events if event.get("t") == "stage" and "ok" in event]
        self.assertFalse(results[-1]["ok"])
        self.assertIn("内存预算", results[-1]["message"])

    def test_budget_rejection_precedes_model_checks(self):
        with mock.patch.object(config, "MAX_ENHANCE_PIXELS", 100):
            with mock.patch.object(pipeline, "_check_models", side_effect=AssertionError("model preflight started")) as models:
                with self.assertRaisesRegex(kfxio.UnsupportedBook, "内存预算"):
                    pipeline.run_job(SAMPLE, self.folder / "unused.kfx")
        models.assert_not_called()
        self.assertFalse((self.folder / "unused.kfx").exists())

    def test_verify_decodes_replaced_resources_only_once(self):
        book = kfxio.KfxBook(SAMPLE)
        book.open()
        self.addCleanup(book.close)
        refs = book.pages()
        nav = book.navigation_snapshot()
        ref = refs[0]
        image = book.page_image(ref)
        written = book.set_page_image(ref, image)
        thumb = book.sync_thumbnail(ref, image)
        path = self.folder / "valid.kfx"
        book.write_single_kfx(path)
        expected = {"pages": [r.name for r in refs], "images": {ref.name: written},
                    "thumbs": {str(ref.thumbnail_fid): thumb}, "asin": book.identity["asin"]}
        with mock.patch.object(kfxio, "_decode_image", wraps=kfxio._decode_image) as decode:
            checks = kfxio.verify(path, expected, nav, cache.file_sha256(SAMPLE), SAMPLE)
        unique_thumbs = {str(r.thumbnail_fid) for r in refs if r.thumbnail_fid is not None}
        self.assertEqual(decode.call_count, len(refs) + len(unique_thumbs))
        self.assertEqual(checks["page_images_decoded"], 95)


class AllocationGuardTest(unittest.TestCase):
    def test_invalid_enhance_input_still_reports_type_error(self):
        from tests.test_enhance_guards import bare
        with self.assertRaisesRegex(TypeError, "PIL"):
            bare().enhance("not an image")

    def test_decoder_checks_header_before_loading_pixels(self):
        image = Image.new("RGB", (10, 10))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        with mock.patch.object(config, "MAX_DECODE_PIXELS", 99, create=True):
            with mock.patch("PIL.PngImagePlugin.PngImageFile.load", side_effect=AssertionError("pixels loaded")):
                with self.assertRaisesRegex(ValueError, "像素|内存|尺寸"):
                    kfxio._decode_image(stream.getvalue())

    def test_enhancer_checks_before_converting_or_inference(self):
        from tests.test_enhance_guards import bare
        engine = bare(text=False)
        engine._art_upscale = mock.Mock(side_effect=AssertionError("inference started"))
        with mock.patch.object(config, "MAX_ENHANCE_PIXELS", 99, create=True):
            with self.assertRaisesRegex(ValueError, "像素|内存|尺寸"):
                engine.enhance(Image.new("RGB", (10, 10)))
        engine._art_upscale.assert_not_called()

    def test_extremely_narrow_image_does_not_expand_detector_unbounded(self):
        from tests.test_enhance_guards import bare
        engine = bare(text=True)
        engine._art_upscale = mock.Mock(side_effect=AssertionError("inference started"))
        engine._detect_raw = mock.Mock(return_value=[])
        with self.assertRaisesRegex(ValueError, "检测|尺寸|内存"):
            engine.enhance(Image.new("RGB", (8, 1000)))
        engine._art_upscale.assert_not_called()


if __name__ == "__main__":
    unittest.main()

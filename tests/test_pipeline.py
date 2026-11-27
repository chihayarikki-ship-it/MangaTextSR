# -*- coding: utf-8 -*-
r"""app.pipeline / app.cache 的快速回归（不加载模型、不用 GPU）。

用工程自带解释器跑：
    runtime\python\python.exe -X utf8 tests\test_pipeline.py -v
"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import cache, config, pipeline  # noqa: E402


class ParsePagesTest(unittest.TestCase):
    def test_all_pages_when_empty(self) -> None:
        self.assertEqual(pipeline.parse_pages(None, 3), [1, 2, 3])
        self.assertEqual(pipeline.parse_pages("", 3), [1, 2, 3])

    def test_comma_list(self) -> None:
        self.assertEqual(pipeline.parse_pages("5,27,64", 95), [5, 27, 64])
        self.assertEqual(pipeline.parse_pages("64,5,27", 95), [5, 27, 64])  # 乱序输入要排好再处理

    def test_range_and_mix(self) -> None:
        self.assertEqual(pipeline.parse_pages("1-3,7", 10), [1, 2, 3, 7])

    def test_chinese_comma_and_dash(self) -> None:
        self.assertEqual(pipeline.parse_pages("4，6—8", 10), [4, 6, 7, 8])

    def test_sequence_dedup_sorted(self) -> None:
        self.assertEqual(pipeline.parse_pages([27, 5, 27], 95), [5, 27])

    def test_out_of_range(self) -> None:
        with self.assertRaises(pipeline.JobFailed):
            pipeline.parse_pages("0,5", 95)
        with self.assertRaises(pipeline.JobFailed):
            pipeline.parse_pages("96", 95)

    def test_garbage_is_job_failed_not_value_error(self) -> None:
        for bad in ("abc", "1-", "-3", "1,,x", "3-1", "5-100000"):
            with self.subTest(bad=bad):
                with self.assertRaises(pipeline.JobFailed):
                    pipeline.parse_pages(bad, 95)

    def test_list_with_junk(self) -> None:
        with self.assertRaises(pipeline.JobFailed):
            pipeline.parse_pages([1, "x"], 95)
        with self.assertRaises(pipeline.JobFailed):
            pipeline.parse_pages([None], 95)

    def test_empty_book(self) -> None:
        with self.assertRaises(pipeline.JobFailed):
            pipeline.parse_pages(None, 0)

    def test_whitespace_and_dash_variants(self) -> None:
        self.assertEqual(pipeline.parse_pages(" 5 , 7 ", 10), [5, 7])
        self.assertEqual(pipeline.parse_pages("3—4", 10), [3, 4])
        self.assertEqual(pipeline.parse_pages("3 - 5", 10), [3, 4, 5])


class DescribeFileTest(unittest.TestCase):
    def test_missing_file_returns_empty(self) -> None:
        self.assertEqual(pipeline._describe_file(Path(r"C:\definitely\missing\file.kfx")), "")

    def test_existing_file_mentions_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "a.kfx"
            target.write_bytes(b"x" * 2048)
            text = pipeline._describe_file(target)
            self.assertIn("MB", text)
            self.assertRegex(text, r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}")


class OutputPathTest(unittest.TestCase):
    def test_default_is_sibling_kfx_dir(self) -> None:
        source = Path(r"C:\books\卷1.kfx")
        target = pipeline.output_for(source)
        self.assertEqual(target.name, "卷1_增强.kfx")
        self.assertEqual(target.parent.name, "KFX")

    def test_custom_dir_keeps_name(self) -> None:
        source = Path(r"C:\books\卷1.kfx")
        with tempfile.TemporaryDirectory() as tmp:
            target = pipeline.output_for(source, tmp)
            self.assertEqual(target.name, "卷1_增强.kfx")
            self.assertEqual(target.parent, Path(tmp).resolve() / "KFX")

    def test_custom_file_without_suffix(self) -> None:
        source = Path(r"C:\books\卷1.kfx")
        target = pipeline.output_for(source, r"D:\out\成品")
        self.assertEqual(target.name, "成品_增强.kfx")


class RecipeTest(unittest.TestCase):
    def test_recipe_stable(self) -> None:
        cfg = config.EnhanceConfig()
        self.assertEqual(cache.recipe_digest(cache.recipe(cfg)), cache.recipe_digest(cache.recipe(cfg)))

    def test_recipe_tracks_param(self) -> None:
        base = cache.recipe_digest(cache.recipe(config.EnhanceConfig()))
        changed = cache.recipe_digest(cache.recipe(config.EnhanceConfig(det_score_min=0.6)))
        self.assertNotEqual(base, changed)

    def test_recipe_tracks_models(self) -> None:
        recipe = cache.recipe(config.EnhanceConfig())
        self.assertEqual(len(recipe["models"]), len(config.MODELS))
        for name, sha in recipe["models"].items():
            self.assertTrue(sha, f"模型 {name} 没有哈希，缓存无法随模型变化失效")

    def test_page_key_depends_on_both(self) -> None:
        cfg = config.EnhanceConfig()
        recipe = cache.recipe(cfg)
        raw = "a" * 64
        key = cache.page_key(recipe, raw)
        self.assertEqual(key, cache.page_key(recipe, raw))
        self.assertNotEqual(key, cache.page_key(cache.recipe(config.EnhanceConfig(feather_px=2.0)), raw))
        self.assertNotEqual(key, cache.page_key(recipe, "b" * 64))

    def test_encode_settings_stay_out_of_the_cache_key(self) -> None:
        """换编码档位（质量/优化/灰度）只该重新编码，不该让几十分钟的推理重做。"""
        before = cache.recipe_digest(cache.recipe(config.EnhanceConfig()))
        with mock.patch.object(config, "JPEG_QUALITY", 95), \
                mock.patch.object(config, "JPEG_OPTIMIZE", False), \
                mock.patch.object(config, "JPEG_PROGRESSIVE", True):
            after = cache.recipe_digest(cache.recipe(config.EnhanceConfig()))
            profile = cache.encode_profile()
        self.assertEqual(before, after)
        self.assertEqual(profile["jpeg_quality"], 95)
        self.assertFalse(profile["jpeg_optimize"])
        self.assertTrue(profile["jpeg_progressive"])


class AtomicWriteTest(unittest.TestCase):
    def test_bytes_roundtrip_and_no_tmp_left(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sub" / "blob.bin"
            cache.atomic_write_bytes(target, b"hello")
            self.assertEqual(target.read_bytes(), b"hello")
            leftovers = [p.name for p in target.parent.iterdir() if p.name != target.name]
            self.assertEqual(leftovers, [])

    def test_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "x.json"
            cache.write_json_atomic(target, {"页": 95, "n": [1, 2]})
            self.assertEqual(cache.read_json(target)["页"], 95)
            self.assertEqual(cache.read_json(Path(tmp) / "missing.json"), None)


class PageCacheTest(unittest.TestCase):
    def test_store_lookup_and_png_sha(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            store = cache.PageCache("f" * 20, cache.recipe(config.EnhanceConfig()), Path(tmp))
            store.ensure()
            buffer = io.BytesIO()
            Image.new("L", (8, 6), 128).save(buffer, format="PNG")
            png = buffer.getvalue()
            key = cache.page_key(cache.recipe(config.EnhanceConfig()), "c" * 64)
            entry = store.store(key, png, (8, 6), [[0, 0, 4, 3]], True, 3, 1.5)
            hit = store.lookup(key)
            self.assertIsNotNone(hit)
            self.assertEqual(hit.size, (8, 6))
            self.assertEqual(entry.sha256, hit.sha256)
            self.assertGreater(store.size_bytes(), 0)

            # 图片被截断 → 视为未命中，不能拿坏缓存去封装
            Path(entry.png_path).write_bytes(png[: len(png) // 2])
            self.assertIsNone(store.lookup(key))


class OutputPathMoreTest(unittest.TestCase):
    def test_file_with_kfx_suffix_is_used_as_is(self) -> None:
        source = Path(r"C:\books\卷1.kfx")
        target = pipeline.output_for(source, r"D:\out\成品.kfx")
        self.assertEqual(target.name, "成品.kfx")

    def test_existing_dir_wins_over_suffix(self) -> None:
        source = Path(r"C:\books\卷1.kfx")
        with tempfile.TemporaryDirectory() as tmp:
            target = pipeline.output_for(source, tmp)
            self.assertEqual(target.name, "卷1_增强.kfx")
            self.assertEqual(target.parent, Path(tmp).resolve() / "KFX")

    def test_dir_like_string_without_suffix(self) -> None:
        source = Path(r"C:\books\卷1.kfx")
        target = pipeline.output_for(source, r"D:\out\成品")
        self.assertTrue(target.name.endswith("_增强.kfx"))

    def test_dir_named_like_a_file_is_rejected(self) -> None:
        """名字像 .kfx 文件、实际是目录：不能悄悄把成品塞进去。"""
        source = Path(r"C:\books\卷1.kfx")
        with tempfile.TemporaryDirectory() as tmp:
            weird = Path(tmp) / "成品.kfx"
            weird.mkdir()
            with self.assertRaises(pipeline.JobFailed) as ctx:
                pipeline.output_for(source, weird)
            self.assertIn("是个目录", str(ctx.exception))
            self.assertIn("不以 .kfx 结尾", str(ctx.exception))


class CacheLockTest(unittest.TestCase):
    def test_busy_then_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = cache.CacheLock(root)
            first.acquire()
            try:
                with self.assertRaises(cache.LockBusy):
                    cache.CacheLock(root).acquire()
            finally:
                first.release()
            second = cache.CacheLock(root)
            second.acquire()
            second.release()

    def test_lock_file_records_pid(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = cache.CacheLock(root)
            lock.acquire()
            try:
                # 锁住的那 1 个字节读不到（Windows 会报拒绝访问），释放后再看
                self.assertIsNone(cache.read_json(root / ".lock", None))
            finally:
                lock.release()
            info = cache.read_json(root / ".lock", {})
            self.assertEqual(info.get("pid"), os.getpid())


class CorruptCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        from PIL import Image

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = cache.PageCache("e" * 20, cache.recipe(config.EnhanceConfig()), Path(self._tmp.name))
        buffer = io.BytesIO()
        Image.new("RGB", (5, 4), (1, 2, 3)).save(buffer, format="PNG")
        self.key = cache.page_key(cache.recipe(config.EnhanceConfig()), "f" * 64)
        self.entry = self.store.store(self.key, buffer.getvalue(), (5, 4), [[0, 0, 2, 2]], False, 1, 0.5)

    def test_bad_regions_are_a_miss(self) -> None:
        info = cache.read_json(self.store.meta_path(self.key))
        info["regions"] = [["x", "y"]]
        cache.write_json_atomic(self.store.meta_path(self.key), info)
        self.assertIsNone(self.store.lookup(self.key))

    def test_bad_counters_are_a_miss(self) -> None:
        info = cache.read_json(self.store.meta_path(self.key))
        info["text_boxes"] = "很多"
        cache.write_json_atomic(self.store.meta_path(self.key), info)
        self.assertIsNone(self.store.lookup(self.key))

    def test_missing_meta_is_a_miss(self) -> None:
        self.store.meta_path(self.key).unlink()
        self.assertIsNone(self.store.lookup(self.key))

    def test_other_recipe_is_a_miss(self) -> None:
        other = cache.PageCache("e" * 20, cache.recipe(config.EnhanceConfig(feather_px=3.0)), Path(self._tmp.name))
        self.assertIsNone(other.lookup(self.key))


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""缓存和清理流程的正确性、并发与资源预算回归，全部使用临时数据。"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from PIL import Image
from app import cache, config
from tests.test_pipeline_flow import Harness
from tests import test_tools_clean as cleaner_tests
import clean_data

run = cleaner_tests.run


class CachePayloadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = cache.PageCache("a" * 64, cache.recipe(config.DEFAULT_ENHANCE), Path(tmp.name))
        self.image = Image.new("RGB", (10, 10), (255, 0, 0))
        self.put(self.image, mono=False)

    def put(self, image, mono):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        self.store.store("key", buf.getvalue(), image.size, [], mono, 0, 0)

    def edit(self, **changes):
        info = cache.read_json(self.store.meta_path("key"))
        info.update(changes)
        cache.write_json_atomic(self.store.meta_path("key"), info)

    def test_pixel_budget_checked_before_cache_load(self):
        with mock.patch.object(config, "MAX_DECODE_PIXELS", 99):
            with mock.patch("PIL.PngImagePlugin.PngImageFile.load", side_effect=AssertionError("loaded pixels")) as load:
                self.assertIsNone(self.store.lookup("key"))
                load.assert_not_called()

    def test_string_mono_flag_is_a_miss(self):
        self.edit(mono="False")
        self.assertIsNone(self.store.lookup("key"))

    def test_color_image_with_mono_flag_is_a_miss(self):
        self.edit(mono=True)
        self.assertIsNone(self.store.lookup("key"))

    def test_transparent_cache_image_is_a_miss(self):
        self.put(Image.new("RGBA", (10, 10), (0, 0, 0, 0)), mono=False)
        self.assertIsNone(self.store.lookup("key"))

    def test_nonfinite_and_negative_counters_are_misses(self):
        for changes in ({"seconds": float("nan")}, {"seconds": float("inf")}, {"seconds": -1}, {"text_boxes": -1}):
            with self.subTest(changes=changes):
                self.put(self.image, mono=False)
                self.edit(**changes)
                self.assertIsNone(self.store.lookup("key"))

    def test_gray_cache_remains_usable(self):
        self.put(Image.new("L", (10, 10), 100), mono=True)
        hit = self.store.lookup("key")
        self.assertIsNotNone(hit)
        self.assertEqual(hit.image.mode, "L")

    def test_oversized_but_valid_json_metadata_is_a_miss(self):
        path = self.store.meta_path("key")
        path.write_bytes(b" " * (4 * 1024 * 1024) + path.read_bytes())
        self.assertIsNone(self.store.lookup("key"))

    def test_small_cache_files_do_not_request_maximum_sized_buffers(self):
        original = Path.open
        requested = []
        class Reader:
            def __init__(self, stream, size): self.stream, self.size = stream, size
            def __enter__(self): return self
            def __exit__(self, *args): self.stream.close()
            def fileno(self): return self.stream.fileno()
            def read(self, size=-1):
                requested.append((size, self.size))
                return self.stream.read(size)
        def opening(path, mode="r", *args, **kwargs):
            stream = original(path, mode, *args, **kwargs)
            return Reader(stream, path.stat().st_size) if mode == "rb" else stream
        with mock.patch.object(Path, "open", opening):
            self.assertIsNotNone(self.store.lookup("key"))
        self.assertTrue(requested)
        self.assertTrue(all(0 < size <= file_size + 1 for size, file_size in requested), requested)


class PipelineCacheSizeTest(Harness):
    def test_self_consistent_but_wrong_output_size_is_recomputed(self):
        self.run_job()
        from app import paths
        store = cache.PageCache(cache.file_sha256(self.source), cache.recipe(config.DEFAULT_ENHANCE))
        ref = self.book.pages()[0]
        key = cache.page_key(store.recipe, cache.bytes_sha256(self.book.page_bytes(ref)))
        buf = io.BytesIO()
        Image.new("L", (2, 2), 100).save(buf, format="PNG")
        store.store(key, buf.getvalue(), (2, 2), [], True, 0, 0)
        result = self.run_job(force=True)
        self.assertEqual(result["cached_pages"], 2)
        self.assertEqual(self.book.writes[0]["size"], [ref.size[0] * 2, ref.size[1] * 2])


class CleanerSafetyTest(unittest.TestCase):
    setUp = cleaner_tests.CleanDataTest.setUp
    make_logs = cleaner_tests.CleanDataTest.make_logs
    make_book = cleaner_tests.CleanDataTest.make_book
    def test_dry_run_does_not_create_lock_or_refresh_age(self):
        folder = self.make_book("old", 40)
        before = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
        directory_time = folder.stat().st_mtime_ns
        run(["--cache-days", "30"])
        self.assertEqual({p.name: p.stat().st_mtime_ns for p in folder.iterdir()}, before)
        self.assertEqual(folder.stat().st_mtime_ns, directory_time)

    def test_dry_run_does_not_rewrite_existing_lock(self):
        folder = self.make_book("old", 40)
        lock = cache.CacheLock(folder)
        lock.acquire(); lock.release()
        old = time.time() - 40 * 86400
        os.utime(folder / ".lock", (old, old))
        before = (folder / ".lock").read_bytes(), (folder / ".lock").stat().st_mtime_ns
        run(["--cache-days", "30"])
        self.assertEqual(((folder / ".lock").read_bytes(), (folder / ".lock").stat().st_mtime_ns), before)

    def test_deleted_large_book_does_not_consume_retained_budget(self):
        self.make_book("recent-large", 1, 3_000_000)
        self.make_book("older-small", 2, 1_000_000)
        run(["-y", "--cache-max-mb", "2"])
        self.assertTrue((self.cache_root / "older-small").is_dir())
        self.assertFalse((self.cache_root / "recent-large").exists())

    @unittest.skipUnless(os.name == "nt", "依赖 Windows 对打开文件的重命名保护")
    def test_new_worker_between_probe_and_delete_is_not_deleted(self):
        folder = self.make_book("race", 40)
        worker_lock = cache.CacheLock(folder)
        real_remove = clean_data.remove
        def racing_remove(path, dry_run):
            worker_lock.acquire()
            self.addCleanup(worker_lock.release)
            return real_remove(path, dry_run)
        with mock.patch.object(clean_data, "remove", side_effect=racing_remove):
            run(["-y", "--cache-days", "30"])
        self.assertTrue((folder / "page.png").exists(), "新任务已经拿到锁，不能先删缓存再失败")

    def test_failed_log_delete_is_not_reported_as_freed(self):
        self.make_logs(1)
        original = Path.unlink
        def fail(path, *args, **kwargs):
            if path.parent == self.logs:
                raise PermissionError("busy")
            return original(path, *args, **kwargs)
        with mock.patch.object(Path, "unlink", fail):
            text = run(["-y", "--logs-keep", "0"])
        self.assertIn("日志 0.0 B", text)

    def test_nonfinite_budget_arguments_rejected(self):
        for args in (["--cache-max-mb", "nan"], ["--cache-days", "inf"]):
            with self.subTest(args=args):
                with self.assertRaises(SystemExit) as raised:
                    run(args)
                self.assertEqual(raised.exception.code, 2)

    def test_remove_refuses_folder_outside_cache_root(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep", encoding="utf-8")
        self.assertFalse(clean_data.remove(outside, dry_run=False))
        self.assertTrue((outside / "keep.txt").exists())

    @unittest.skipUnless(os.name == "nt", "Windows 文件共享与目录联接")
    def test_worker_starting_exactly_at_rename_is_preserved(self):
        folder = self.make_book("at-rename", 40)
        worker_lock = cache.CacheLock(folder)
        self.addCleanup(worker_lock.release)
        original = Path.rename
        def racing_rename(path, target):
            if path == folder:
                worker_lock.acquire()
            return original(path, target)
        with mock.patch.object(Path, "rename", racing_rename):
            self.assertFalse(clean_data.remove(folder, dry_run=False))
        self.assertTrue((folder / "page.png").exists())
        self.assertTrue((folder / "meta.json").exists())

    def test_long_book_directory_can_be_isolated(self):
        folder = self.make_book("b" * 220, 40)
        self.assertTrue(clean_data.remove(folder, dry_run=False))
        self.assertFalse(folder.exists())

    def test_readonly_idle_lock_does_not_block_cleanup(self):
        folder = self.make_book("readonly-lock", 40)
        lock = cache.CacheLock(folder)
        lock.acquire(); lock.release()
        lock_file = folder / ".lock"
        lock_file.chmod(0o444)
        self.addCleanup(lambda: lock_file.chmod(0o666) if lock_file.exists() else None)
        self.assertTrue(clean_data.remove(folder, dry_run=False))
        self.assertFalse(folder.exists())

    @unittest.skipUnless(os.name == "nt", "Windows 目录联接")
    def test_stats_and_cleanup_do_not_follow_nested_junctions(self):
        import subprocess
        folder = self.make_book("with-junction", 40)
        outside = self.root / "external"
        outside.mkdir()
        (outside / "keep.bin").write_bytes(b"x" * 20000)
        link = folder / "external-link"
        done = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(outside)], capture_output=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        total, _stamp = clean_data.dir_stats(folder)
        self.assertEqual(total, (folder / "page.png").stat().st_size + (folder / "meta.json").stat().st_size)
        self.assertTrue(clean_data.remove(folder, dry_run=False))
        self.assertEqual((outside / "keep.bin").stat().st_size, 20000)


class CacheLockRaceTest(unittest.TestCase):
    def test_writer_retries_when_cleaner_moves_directory_before_open(self):
        import builtins
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "book"
            folder.mkdir()
            original_open = builtins.open
            moved = []
            def racing_open(path, *args, **kwargs):
                if Path(path) == folder / ".lock" and not moved:
                    folder.rename(Path(tmp) / ".clean-book")
                    moved.append(True)
                return original_open(path, *args, **kwargs)
            with mock.patch("builtins.open", side_effect=racing_open):
                with cache.CacheLock(folder):
                    self.assertTrue((folder / ".lock").exists())

    def test_prune_obsolete_cache_keeps_current_and_skips_locked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, ver in (("old_book", "3.1.1"), ("cur_book", config.PIPELINE_VERSION), ("busy_book", "3.1.1")):
                d = root / name
                d.mkdir()
                (d / "a.png").write_bytes(b"PNG" * 200)
                (d / "a.json").write_text(
                    json.dumps({"recipe_body": {"pipeline_version": ver}}),
                    encoding="utf-8",
                )
            lock = cache.CacheLock(root / "busy_book")
            lock.acquire()
            try:
                dry = cache.prune_obsolete_cache(root, config.PIPELINE_VERSION, dry_run=True)
                self.assertEqual(dry["entries_obsolete"], 1)
                self.assertEqual(dry["entries_kept"], 1)
                self.assertEqual(dry["books_locked"], 1)
                self.assertTrue((root / "old_book").exists())
                real = cache.prune_obsolete_cache(root, config.PIPELINE_VERSION, dry_run=False)
                self.assertEqual(real["entries_obsolete"], 1)
                self.assertEqual(real["books_removed"], 1)
                self.assertFalse((root / "old_book").exists())
                self.assertTrue((root / "cur_book" / "a.png").exists())
                self.assertTrue((root / "busy_book" / "a.png").exists())
            finally:
                lock.release()


if __name__ == "__main__":
    unittest.main()

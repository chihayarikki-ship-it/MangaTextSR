# -*- coding: utf-8 -*-
"""tools\\clean_data.py 与 app.paths 里几个小工具的回归。

全是临时目录，不碰真缓存：

    runtime\\python\\python.exe -X utf8 tests\\test_tools_clean.py -v
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from app import cache, paths  # noqa: E402

import clean_data  # noqa: E402


def run(args: list[str]) -> str:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        clean_data.main(args)
    return buffer.getvalue()


class PathHelpersTest(unittest.TestCase):
    def test_first_kfx_arg_picks_book(self) -> None:
        self.assertEqual(
            paths.first_kfx_arg(["tool.exe", r"D:\书\某漫画.kfx"]),
            Path(r"D:\书\某漫画.kfx"),
        )

    def test_first_kfx_arg_ignores_flags_and_other_files(self) -> None:
        self.assertEqual(paths.first_kfx_arg(["tool.exe ", "-console", "readme.txt"]), None)
        self.assertEqual(
            paths.first_kfx_arg(["tool.exe", "-console", r"D:\a.KFX"]),
            Path(r"D:\a.KFX"),
        )

    def test_first_kfx_arg_handles_quotes_and_empty(self) -> None:
        self.assertEqual(paths.first_kfx_arg([]), None)
        self.assertEqual(paths.first_kfx_arg(None), None)
        self.assertEqual(
            paths.first_kfx_arg(["tool.exe", '"D:\\有 空格\\漫画.kfx"']),
            Path(r"D:\有 空格\漫画.kfx"),
        )

    def test_prune_logs_keeps_newest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            made = []
            for index in range(5):
                path = folder / f"log-{index}.log"
                path.write_text(str(index), encoding="utf-8")
                os.utime(path, (time.time() - (10 - index) * 60, time.time() - (10 - index) * 60))
                made.append(path)
            removed = paths.prune_logs(keep=2, folder=folder)
            self.assertEqual(len(removed), 3)
            left = sorted(p.name for p in folder.iterdir())
            self.assertEqual(left, ["log-3.log", "log-4.log"])

    def test_prune_logs_tolerates_missing_folder(self) -> None:
        self.assertEqual(paths.prune_logs(keep=3, folder=Path(r"C:\肯定不存在的目录\logs")), [])


class CleanDataTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.logs = self.root / "logs"
        self.cache_root = self.root / "cache"
        self.logs.mkdir()
        self.cache_root.mkdir()
        for patcher in (
            mock.patch.object(paths, "DATA", self.root),
            mock.patch.object(paths, "LOGS", self.logs),
            mock.patch.object(paths, "CACHE", self.cache_root),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_logs(self, count: int) -> list[Path]:
        made = []
        for index in range(count):
            path = self.logs / f"job-{index}.log"
            path.write_text("x" * 100, encoding="utf-8")
            os.utime(path, (time.time() - (count - index) * 60, time.time() - (count - index) * 60))
            made.append(path)
        return made

    def make_book(self, name: str, age_days: float, payload: int = 2048) -> Path:
        folder = self.cache_root / name
        folder.mkdir()
        (folder / "page.png").write_bytes(b"P" * payload)
        (folder / "meta.json").write_text("{}", encoding="utf-8")
        stamp = time.time() - age_days * 86400
        for item in folder.iterdir():
            os.utime(item, (stamp, stamp))
        os.utime(folder, (stamp, stamp))
        return folder

    def test_dry_run_deletes_nothing(self) -> None:
        self.make_logs(6)
        folder = self.make_book("book-old", age_days=40)
        text = run(["--logs-keep", "2", "--cache-days", "30"])
        self.assertIn("干跑", text)
        self.assertEqual(len(list(self.logs.glob("*.log"))), 6)
        self.assertTrue(folder.exists())

    def test_yes_prunes_logs_and_old_cache(self) -> None:
        self.make_logs(6)
        old = self.make_book("book-old", age_days=40)
        fresh = self.make_book("book-fresh", age_days=1)
        text = run(["-y", "--logs-keep", "2", "--cache-days", "30"])
        self.assertEqual(len(list(self.logs.glob("*.log"))), 2)
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists())
        self.assertNotIn("没有需要删的缓存目录", text)

    def test_size_budget_keeps_newest(self) -> None:
        self.make_book("book-1", age_days=3, payload=1_400_000)
        self.make_book("book-2", age_days=2, payload=1_400_000)
        self.make_book("book-3", age_days=1, payload=1_400_000)
        run(["-y", "--cache-max-mb", "2"])
        left = sorted(p.name for p in self.cache_root.iterdir())
        self.assertEqual(left, ["book-3"], "预算只够一本时，留最近用过的")

    def test_readonly_files_are_removed(self) -> None:
        """缓存文件被标成只读（复制/解压过的目录常见）也要能删掉。"""
        folder = self.make_book("book-readonly", age_days=40)
        page = folder / "page.png"
        page.chmod(0o444)
        self.addCleanup(lambda: page.chmod(0o666) if page.exists() else None)
        text = run(["-y", "--cache-days", "30"])
        self.assertFalse(folder.exists(), text)
        self.assertIn("合计", text)

    def test_locked_book_is_skipped(self) -> None:
        folder = self.make_book("book-busy", age_days=40)
        lock = cache.CacheLock(folder)
        lock.acquire()
        try:
            # 拿锁会新建 .lock，把目录的「最近使用」时间蹭成今天；这里按真实情况把它改回老旧
            stamp = time.time() - 40 * 86400
            for item in folder.iterdir():
                os.utime(item, (stamp, stamp))
            os.utime(folder, (stamp, stamp))
            text = run(["-y", "--cache-days", "30"])
        finally:
            lock.release()
        self.assertIn("正在使用，跳过", text)
        self.assertTrue(folder.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

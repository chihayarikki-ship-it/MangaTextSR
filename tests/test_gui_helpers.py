# -*- coding: utf-8 -*-
"""界面里那几个纯函数（不建窗口，跑得飞快）。

    runtime\\python\\python.exe -X utf8 tests\\test_gui_helpers.py -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import gui  # noqa: E402


class HumanDurationTest(unittest.TestCase):
    def test_under_one_minute(self) -> None:
        self.assertEqual(gui.human_duration(0), "0 秒")
        self.assertEqual(gui.human_duration(1.2), "1 秒")
        self.assertEqual(gui.human_duration(59.4), "59 秒")
        self.assertEqual(gui.human_duration(59.6), "1 分 00 秒")

    def test_minutes(self) -> None:
        self.assertEqual(gui.human_duration(60), "1 分 00 秒")
        self.assertEqual(gui.human_duration(200), "3 分 20 秒")

    def test_hours(self) -> None:
        self.assertEqual(gui.human_duration(3600), "1 小时 00 分")
        self.assertEqual(gui.human_duration(7325), "2 小时 02 分")

    def test_negative_and_none_are_clamped(self) -> None:
        self.assertEqual(gui.human_duration(None), "0 秒")
        self.assertEqual(gui.human_duration(-5), "0 秒")


class HumanSizeTest(unittest.TestCase):
    def test_units(self) -> None:
        self.assertEqual(gui.human_size(0), "0 B")
        self.assertEqual(gui.human_size(1023), "1023 B")
        self.assertEqual(gui.human_size(2048), "2.0 KB")
        self.assertEqual(gui.human_size(232007088), "221.3 MB")


class OutputDirProblemTest(unittest.TestCase):
    def test_empty_is_rejected(self) -> None:
        self.assertIn("不能为空", gui.output_dir_problem("   "))

    def test_file_path_is_explained(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / "成品.kfx"
            book.write_bytes(b"x")
            message = gui.output_dir_problem(str(book))
            self.assertIn("这是个文件", message)

    def test_existing_dir_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(gui.output_dir_problem(tmp), "")

    def test_missing_nested_dir_is_created(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            deep = Path(tmp) / "a" / "b" / "KFX"
            self.assertEqual(gui.output_dir_problem(str(deep)), "")
            self.assertTrue(deep.is_dir())


if __name__ == "__main__":
    unittest.main(verbosity=2)

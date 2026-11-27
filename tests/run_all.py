# -*- coding: utf-8 -*-
"""一次跑完所有测试（embedded python 禁用 PYTHONPATH，所以自己补 sys.path）。

    runtime\\python\\python.exe -X utf8 tests\\run_all.py
    runtime\\python\\python.exe -X utf8 tests\\run_all.py -k kfxio     # 只跑匹配的
    runtime\\python\\python.exe -X utf8 tests\\run_all.py --fast       # 跳过真书用例

退出码 0 表示全过，1 表示有失败/错误。
"""
from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for entry in (str(ROOT), str(TESTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)


def main() -> int:
    parser = argparse.ArgumentParser(description="跑 KFX 漫画增强工具的全部测试")
    parser.add_argument("-k", dest="pattern", default="", help="只跑名字里含该片段的用例")
    parser.add_argument("--fast", action="store_true", help="跳过需要真样书的用例（KFX_TEST_BOOK）")
    parser.add_argument("-q", dest="quiet", action="store_true", help="少输出")
    args = parser.parse_args()

    if args.fast:
        import os

        os.environ.setdefault("KFX_TEST_BOOK", str(ROOT / "不存在的样书.kfx"))

    loader = unittest.TestLoader()
    suite = loader.discover(str(TESTS), pattern="test_*.py", top_level_dir=str(ROOT))
    if args.pattern:
        suite = unittest.TestSuite(
            case for case in _iter_cases(suite) if args.pattern.lower() in case.id().lower()
        )
    verbosity = 1 if args.quiet else 2
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    print(
        f"\n合计 {result.testsRun} 个用例："
        f"失败 {len(result.failures)}，错误 {len(result.errors)}，跳过 {len(result.skipped)}"
    )
    return 0 if result.wasSuccessful() else 1


def _iter_cases(suite: unittest.TestSuite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_cases(item)
        else:
            yield item


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""待处理清单的单元测试：去重、展开目录、跳自己的输出、推进与汇总。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import queue  # noqa: E402


def touch(path: Path, size: int = 16) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"K" * size)
    return path


class AddTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_adds_kfx_files_in_order(self) -> None:
        first = touch(self.root / "a.kfx")
        second = touch(self.root / "b.kfx")
        book_queue = queue.JobQueue()
        result = book_queue.add([first, second])
        self.assertEqual(result.added, 2)
        self.assertEqual([item.source for item in book_queue], [first, second])
        self.assertEqual(book_queue[0].state, queue.PENDING)

    def test_duplicate_paths_are_added_once(self) -> None:
        book = touch(self.root / "a.kfx")
        book_queue = queue.JobQueue()
        book_queue.add([book])
        result = book_queue.add([book])
        self.assertEqual(result.added, 0)
        self.assertEqual(result.duplicates, 1)
        self.assertEqual(len(book_queue), 1)

    def test_windows_case_variants_count_as_the_same_book(self) -> None:
        book = touch(self.root / "Same.KFX")
        book_queue = queue.JobQueue()
        book_queue.add([book])
        again = self.root / "same.kfx"
        # 大小写不同的写法指向同一个文件（Windows 上）
        result = book_queue.add([again])
        self.assertIn(result.added + result.duplicates, (0, 1))
        self.assertEqual(len(book_queue), 1, "同一本不能排两次")

    def test_our_own_output_is_rejected(self) -> None:
        mine = touch(self.root / "某漫画_增强.kfx")
        book_queue = queue.JobQueue()
        result = book_queue.add([mine])
        self.assertEqual(result.added, 0)
        self.assertEqual(result.rejected, 1)
        self.assertTrue(any("输出" in reason for reason in result.reasons))
        self.assertEqual(len(book_queue), 0)

    def test_non_kfx_and_missing_are_rejected(self) -> None:
        other = touch(self.root / "note.txt")
        missing = self.root / "nope.kfx"
        book_queue = queue.JobQueue()
        result = book_queue.add([other, missing])
        self.assertEqual(result.added, 0)
        self.assertEqual(result.rejected, 2)

    def test_folder_is_expanded_and_sorted(self) -> None:
        touch(self.root / "book b.kfx")
        touch(self.root / "book A.kfx")
        touch(self.root / "readme.md")
        touch(self.root / "sub" / "deep.kfx")
        book_queue = queue.JobQueue()
        result = book_queue.add([self.root])
        self.assertEqual(result.added, 2, "默认不递归，只收这一层的 .kfx")
        self.assertEqual([item.name for item in book_queue], ["book A.kfx", "book b.kfx"])

    def test_recursive_expansion_when_asked(self) -> None:
        touch(self.root / "top.kfx")
        touch(self.root / "sub" / "deep.kfx")
        book_queue = queue.JobQueue()
        book_queue.add([self.root], recursive=True)
        self.assertEqual(len(book_queue), 2)

    def test_index_of_finds_the_book(self) -> None:
        first = touch(self.root / "a.kfx")
        second = touch(self.root / "b.kfx")
        book_queue = queue.JobQueue()
        book_queue.add([first, second])
        self.assertEqual(book_queue.index_of(second), 1)
        self.assertEqual(book_queue.index_of(self.root / "missing.kfx"), -1)

    def test_clear_empties_and_allows_readding(self) -> None:
        book = touch(self.root / "a.kfx")
        book_queue = queue.JobQueue()
        book_queue.add([book])
        book_queue.clear()
        self.assertEqual(len(book_queue), 0)
        self.assertEqual(book_queue.add([book]).added, 1)


class AdvanceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.queue_obj = queue.JobQueue()
        self.queue_obj.add([touch(self.root / f"{name}.kfx") for name in "abcd"])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_first_pending_walks_forward(self) -> None:
        self.assertEqual(self.queue_obj.first_pending(), 0)
        self.queue_obj.mark(0, queue.DONE)
        self.assertEqual(self.queue_obj.first_pending(), 1)
        self.assertEqual(self.queue_obj.first_pending(2), 2)

    def test_first_pending_is_minus_one_when_nothing_left(self) -> None:
        for index in range(len(self.queue_obj)):
            self.queue_obj.mark(index, queue.SKIPPED)
        self.assertEqual(self.queue_obj.first_pending(), -1)

    def test_cancel_rest_only_touches_pending(self) -> None:
        self.queue_obj.mark(0, queue.DONE)
        self.queue_obj.mark(1, queue.FAILED)
        changed = self.queue_obj.cancel_rest(1)
        self.assertEqual(changed, 2, "第 3、4 本要变成已取消")
        self.assertEqual([item.state for item in self.queue_obj],
                         [queue.DONE, queue.FAILED, queue.CANCELLED, queue.CANCELLED])
        self.assertEqual(self.queue_obj.cancel_rest(0), 0, "没有待处理的就不该再改")

    def test_mark_rejects_out_of_range(self) -> None:
        with self.assertRaises(IndexError):
            self.queue_obj.mark(9, queue.DONE)

    def test_mark_keeps_previous_message_when_empty(self) -> None:
        self.queue_obj.mark(0, queue.FAILED, "第一次")
        self.queue_obj.mark(0, queue.FAILED)
        self.assertEqual(self.queue_obj[0].message, "第一次")

    def test_summary_counts_and_total_bytes(self) -> None:
        self.queue_obj.mark(0, queue.DONE, output_bytes=1000, seconds=10)
        self.queue_obj.mark(1, queue.DONE, output_bytes=500, seconds=5)
        self.queue_obj.mark(2, queue.SKIPPED)
        counts = self.queue_obj.summary()
        self.assertEqual(counts["total"], 4)
        self.assertEqual(counts[queue.DONE], 2)
        self.assertEqual(counts[queue.SKIPPED], 1)
        self.assertEqual(counts[queue.PENDING], 1)
        self.assertEqual(counts["success_bytes"], 1500)
        self.assertEqual(counts["seconds"], 15)

    def test_label_mentions_position_state_and_size(self) -> None:
        self.queue_obj.mark(0, queue.DONE, output_bytes=187_848_410)
        text = self.queue_obj.label(0, human=lambda value: f"{value // 1024 // 1024}MB")
        self.assertIn("1/4", text)
        self.assertIn("完成", text)
        self.assertIn("MB", text)
        self.assertIn("a.kfx", text)

    def test_label_works_without_human_formatter(self) -> None:
        text = self.queue_obj.label(1)
        self.assertIn("等待", text)
        self.assertIn("B", text)


class ExpandHelperTest(unittest.TestCase):
    def test_expand_keeps_files_and_scans_folders(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            book = touch(root / "a.kfx")
            touch(root / "b.kfx")
            found = queue.expand([book, root])
            self.assertEqual([path.name for path in found], ["a.kfx", "a.kfx", "b.kfx"])

    def test_looks_like_output_is_case_insensitive(self) -> None:
        self.assertTrue(queue.looks_like_output(Path("x_增强.KFX")))
        self.assertFalse(queue.looks_like_output(Path("x.kfx")))

    def test_folder_without_books_is_explained(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "空文件夹"
            empty.mkdir()
            (empty / "说明.txt").write_text("hi", encoding="utf-8")
            files, reasons = queue.expand_with_reasons([empty])
            self.assertEqual(files, [])
            self.assertEqual(len(reasons), 1)
            self.assertIn("空文件夹", reasons[0])
            self.assertIn("没有 .kfx", reasons[0])

    def test_folder_with_books_has_no_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            touch(root / "a.kfx")
            files, reasons = queue.expand_with_reasons([root])
            self.assertEqual([p.name for p in files], ["a.kfx"])
            self.assertEqual(reasons, [])

    def test_recursive_folder_reason_mentions_subfolders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "空文件夹"
            (empty / "sub").mkdir(parents=True)
            _, reasons = queue.expand_with_reasons([empty], recursive=True)
            self.assertIn("子文件夹", reasons[0])



class RetryStatisticsTest(unittest.TestCase):
    def test_requeued_item_does_not_keep_previous_run_totals(self):
        with tempfile.TemporaryDirectory() as folder:
            source = touch(Path(folder) / "漫画.kfx")
            q = queue.JobQueue()
            q.add([source])
            q.mark(0, queue.DONE, output_bytes=300, seconds=90, pages=95)
            q.add([source])
            self.assertEqual((q[0].seconds, q[0].pages, q[0].output_bytes), (0.0, 0, 0))

    def test_remove_at_and_retry_failed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a, b, c = touch(root / "a.kfx"), touch(root / "b.kfx"), touch(root / "c.kfx")
            q = queue.JobQueue()
            q.add([a, b, c])
            q.mark(0, queue.DONE, output_bytes=123)
            q.mark(1, queue.FAILED, "损坏")
            q.mark(2, queue.CANCELLED, "已取消")
            removed = q.remove_at(0)
            self.assertIsNotNone(removed)
            self.assertEqual(removed.source, a)
            self.assertEqual(q.index_of(b), 0)
            self.assertEqual(q.index_of(c), 1)
            reset = q.retry_failed()
            self.assertEqual(reset, 2)
            self.assertEqual([item.state for item in q], [queue.PENDING, queue.PENDING])
            self.assertEqual([item.message for item in q], ["", ""])

    def test_worker_batch_reuses_shared_engine_and_isolates_failures(self):
        import json
        from unittest import mock
        from app import worker

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a, b, c = touch(root / "a.kfx"), touch(root / "b.kfx"), touch(root / "c.kfx")
            out_a, out_b, out_c = root / "a.cbz", root / "b.cbz", root / "c.cbz"
            out_b.write_bytes(b"existing")
            manifest = root / "batch.json"
            manifest.write_text(
                json.dumps(
                    [
                        {"index": 0, "input": str(a), "output": str(out_a), "profile": "tablet-balanced"},
                        {"index": 1, "input": str(b), "output": str(out_b), "profile": "tablet-balanced"},
                        {"index": 2, "input": str(c), "output": str(out_c), "profile": "tablet-balanced"},
                    ]
                ),
                encoding="utf-8",
            )
            seen_shared = []
            closed = []

            class DummyEnh:
                def close(self):
                    closed.append(True)

            class FakePipeline:
                @staticmethod
                def run_job(spec, emit_fn):
                    holder = spec["shared_engine"]
                    if holder["enhancer"] is None:
                        holder["enhancer"] = DummyEnh()
                    seen_shared.append(id(holder["enhancer"]))
                    if Path(spec["input"]) == c:
                        raise RuntimeError("boom on c")
                    Path(spec["output"]).write_bytes(b"ok")
                    return {"ok": True, "output": spec["output"], "bytes": 2, "seconds": 1.0, "pages": 1}

            events = []
            args = worker.parse_args(["--batch", str(manifest), "--profile", "tablet-balanced"])
            with mock.patch.object(worker, "_load_pipeline", return_value=FakePipeline), \
                 mock.patch.object(worker, "emit", side_effect=events.append), \
                 mock.patch.object(worker, "_lower_process_priority"):
                worker._CANCEL.clear()
                code = worker.run_batch(args)

            self.assertEqual(code, worker.EXIT_OK)
            self.assertEqual(len(seen_shared), 2)
            self.assertEqual(seen_shared[0], seen_shared[1])  # 同一 shared_engine 实例跨书复用
            self.assertEqual(closed, [True])  # 整批结束后统一释放一次
            item_states = {
                ev["index"]: ev["state"]
                for ev in events
                if ev.get("t") == "batch_item" and ev.get("state") != "running"
            }
            self.assertEqual(item_states, {0: "done", 1: "skipped", 2: "failed"})


if __name__ == "__main__":
    unittest.main(verbosity=2)

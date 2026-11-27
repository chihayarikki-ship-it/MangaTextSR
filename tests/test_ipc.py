# -*- coding: utf-8 -*-
"""app\\ipc.py 的单元测试 + worker 事件流的集成测试。

单独跑：  python tests\\test_ipc.py
模块跑：  python -m unittest tests.test_ipc
集成部分会用 tests\\fake_pipeline.py 起真的子进程，验证事件流与取消路径。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for entry in (str(ROOT), str(ROOT / "runtime")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from app import ipc, worker  # noqa: E402

WORKER = ROOT / "app" / "worker.py"
FAKE = ROOT / "tests" / "fake_pipeline.py"


# ---------------------------------------------------------------- 协议单元测试


class EncodeTest(unittest.TestCase):
    def test_roundtrip_keeps_unicode_and_fields(self):
        event = {"t": "stage", "name": "增强页面", "detail": "第 5/95 页", "pages": 95}
        line = ipc.encode_event(event)
        self.assertTrue(line.startswith("#EVT# "))
        self.assertEqual(ipc.parse_line(line), event)

    def test_line_has_single_line(self):
        line = ipc.encode_event({"t": "log", "text": "第一行\n第二行"})
        self.assertNotIn("\n", line)
        self.assertEqual(ipc.parse_line(line)["text"], "第一行\n第二行")

    def test_encode_accepts_path_bytes_set(self):
        line = ipc.encode_event(
            {"t": "log", "path": Path("C:/漫画/a.kfx"), "raw": b"abc", "tags": {"b", "a"}}
        )
        data = ipc.parse_line(line)
        self.assertIsNotNone(data)
        self.assertEqual(data["path"], str(Path("C:/漫画/a.kfx")))
        self.assertEqual(data["raw"], "abc")
        self.assertEqual(data["tags"], ["a", "b"])

    def test_encode_nan_does_not_raise(self):
        line = ipc.encode_event({"t": "progress", "value": float("nan")})
        self.assertIsInstance(ipc.parse_line(line), dict)

    def test_encode_line_returns_utf8_bytes(self):
        blob = ipc.encode_line({"t": "log", "text": "中文"})
        self.assertIsInstance(blob, bytes)
        self.assertTrue(blob.endswith(b"\n"))
        self.assertIn("中文".encode("utf-8"), blob)

    def test_non_mapping_event_still_produces_line(self):
        line = ipc.encode_event(["不是字典"])  # type: ignore[arg-type]
        data = ipc.parse_line(line)
        self.assertEqual(data["t"], "log")


class ParseTest(unittest.TestCase):
    def test_non_event_line_returns_none(self):
        self.assertIsNone(ipc.parse_line("普通输出一行"))
        self.assertIsNone(ipc.parse_line("[stderr] Traceback ..."))
        self.assertIsNone(ipc.parse_line(""))

    def test_prefix_without_payload(self):
        self.assertIsNone(ipc.parse_line("#EVT#"))
        self.assertIsNone(ipc.parse_line("#EVT#   "))

    def test_broken_json(self):
        self.assertIsNone(ipc.parse_line('#EVT# {"t":"log",'))
        self.assertIsNone(ipc.parse_line("#EVT# 不是 json"))

    def test_non_object_payload(self):
        self.assertIsNone(ipc.parse_line("#EVT# [1,2,3]"))
        self.assertIsNone(ipc.parse_line('#EVT# "字符串"'))

    def test_unknown_type_and_fields_survive(self):
        data = ipc.parse_line('#EVT# {"t":"heartbeat","seq":3,"嵌套":{"a":[1,2]}}')
        self.assertEqual(data["t"], "heartbeat")
        self.assertEqual(data["嵌套"], {"a": [1, 2]})

    def test_missing_t_becomes_empty_string(self):
        data = ipc.parse_line('#EVT# {"value":0.5}')
        self.assertEqual(data["t"], "")
        self.assertEqual(data["value"], 0.5)

    def test_crlf_and_leading_space(self):
        data = ipc.parse_line('  #EVT# {"t":"log","text":"x"}\r\n')
        self.assertEqual(data["t"], "log")

    def test_bytes_input(self):
        data = ipc.parse_line(ipc.encode_line({"t": "page", "index": 3}))
        self.assertEqual(data["index"], 3)


class LineBufferTest(unittest.TestCase):
    def test_split_across_chunks(self):
        buffer = ipc.LineBuffer()
        line = ipc.encode_event({"t": "log", "text": "分块到达"}) + "\n"
        blob = line.encode("utf-8")
        out: list[str] = []
        for index in range(len(blob)):  # 逐字节喂，最恶劣的分块
            out.extend(buffer.feed(blob[index : index + 1]))
        self.assertEqual(len(out), 1)
        self.assertEqual(ipc.parse_line(out[0])["text"], "分块到达")

    def test_multibyte_never_broken(self):
        buffer = ipc.LineBuffer()
        blob = (ipc.encode_event({"t": "log", "text": "汉字测试"}) + "\n").encode("utf-8")
        lines = buffer.feed(blob[: len(blob) // 2]) + buffer.feed(blob[len(blob) // 2 :])
        self.assertEqual(ipc.parse_line(lines[0])["text"], "汉字测试")

    def test_multiple_lines_one_chunk(self):
        buffer = ipc.LineBuffer()
        blob = b'#EVT# {"t":"log","text":"a"}\n#EVT# {"t":"log","text":"b"}\n'
        lines = buffer.feed(blob)
        self.assertEqual([ipc.parse_line(x)["text"] for x in lines], ["a", "b"])

    def test_partial_tail_kept(self):
        buffer = ipc.LineBuffer()
        self.assertEqual(buffer.feed(b'#EVT# {"t":"log"'), [])
        self.assertGreater(buffer.pending, 0)
        self.assertEqual(len(buffer.feed(b',"text":"tail"}\n')), 1)

    def test_flush_returns_tail(self):
        buffer = ipc.LineBuffer()
        buffer.feed(b"no newline")
        self.assertEqual(buffer.flush(), ["no newline"])
        self.assertEqual(buffer.flush(), [])

    def test_overflow_is_dropped(self):
        buffer = ipc.LineBuffer(max_bytes=1024)
        out = buffer.feed(b"x" * 4096)
        self.assertEqual(len(out), 1)
        self.assertIn("丢弃超长", out[0])
        self.assertEqual(buffer.pending, 0)

    def test_crlf_stripped(self):
        buffer = ipc.LineBuffer()
        self.assertEqual(buffer.feed(b'#EVT# {"t":"log"}\r\n'), ['#EVT# {"t":"log"}'])


class ValueHelperTest(unittest.TestCase):
    def test_as_int(self):
        self.assertEqual(ipc.as_int(5), 5)
        self.assertEqual(ipc.as_int("12"), 12)
        self.assertEqual(ipc.as_int("12.7"), 12)
        self.assertEqual(ipc.as_int(None, 3), 3)
        self.assertEqual(ipc.as_int("abc", 7), 7)
        self.assertEqual(ipc.as_int(True), 1)

    def test_as_float(self):
        self.assertAlmostEqual(ipc.as_float("0.42"), 0.42)
        self.assertEqual(ipc.as_float(float("nan"), 1.5), 1.5)
        self.assertEqual(ipc.as_float(object(), 2.0), 2.0)

    def test_as_bool(self):
        self.assertTrue(ipc.as_bool("true"))
        self.assertTrue(ipc.as_bool(1))
        self.assertFalse(ipc.as_bool("0"))
        self.assertFalse(ipc.as_bool(None))
        self.assertTrue(ipc.as_bool("maybe", True))

    def test_progress_ratio_variants(self):
        self.assertAlmostEqual(ipc.progress_ratio({"t": "progress", "value": 0.42}), 0.42)
        self.assertAlmostEqual(ipc.progress_ratio({"t": "progress", "value": 42}), 0.42)
        self.assertAlmostEqual(ipc.progress_ratio({"t": "progress", "page": 40, "pages": 95}), 40 / 95)
        self.assertIsNone(ipc.progress_ratio({"t": "progress"}))
        # 1.0 是“满”，1.7 只是 1.7% —— 大于 1 的一律当百分数
        self.assertEqual(ipc.progress_ratio({"t": "progress", "value": 1.0}), 1.0)
        self.assertAlmostEqual(ipc.progress_ratio({"t": "progress", "value": 1.7}), 0.017)
        self.assertEqual(ipc.progress_ratio({"t": "progress", "value": 100}), 1.0)
        self.assertEqual(ipc.progress_ratio({"t": "progress", "value": 170}), 1.0)
        self.assertEqual(ipc.progress_ratio({"t": "progress", "value": -3}), 0.0)

    def test_pages_and_page(self):
        self.assertEqual(ipc.pages_of({"t": "stage", "pages": 95}), 95)
        self.assertEqual(ipc.pages_of({"t": "log"}), 0)
        self.assertEqual(ipc.page_of({"t": "page", "index": 5}), 5)
        self.assertEqual(ipc.page_of({"t": "log"}), 0)

    def test_log_text_fallback(self):
        self.assertEqual(ipc.log_text({"t": "log", "level": "warn", "text": "注意"}), ("warn", "注意"))
        self.assertEqual(ipc.log_text({"t": "error", "message": "炸了"})[1], "炸了")
        self.assertEqual(ipc.log_text({"t": "log"}), ("info", ""))

    def test_format_event_never_raises(self):
        for event in (
            {"t": "stage", "name": "增强", "detail": "1/2"},
            {"t": "progress", "value": 0.5},
            {"t": "page", "index": 1, "pages": 2, "cached": True},
            {"t": "log", "text": "x"},
            {"t": "result", "output": "a.kfx"},
            {"t": "error", "message": "boom"},
            {"t": "cancelled", "pages_done": 3},
            {"t": "heartbeat"},
            {},
        ):
            self.assertIsInstance(ipc.format_event(event), str)

    def test_log_file_name(self):
        name = ipc.log_file_name('坏:名*字?"<>|', "20260101-000000")
        self.assertTrue(name.startswith("20260101-000000-"))
        self.assertTrue(name.endswith(".log"))
        for bad in ':*?"<>|':
            self.assertNotIn(bad, name)
        self.assertIn("未命名", ipc.log_file_name("   ", "20260101-000000"))
        self.assertLessEqual(len(ipc.log_file_name("长" * 300)), 120)


class IterEventsTest(unittest.TestCase):
    def test_iter_skips_non_event_lines(self):
        chunks = [
            "杂项输出\n".encode("utf-8"),
            (ipc.encode_event({"t": "log", "text": "a"}) + "\n").encode("utf-8"),
            b"#EVT# broken\n",
            (ipc.encode_event({"t": "result", "ok": True}) + "\n").encode("utf-8"),
        ]
        events = ipc.iter_events(chunks)
        self.assertEqual([e["t"] for e in events], ["log", "result"])


# ---------------------------------------------------------------- 集成测试


def _python() -> str:
    return sys.executable or "python"


@unittest.skipUnless(WORKER.is_file() and FAKE.is_file(), "worker.py / fake_pipeline.py 不存在")
class WorkerIntegrationTest(unittest.TestCase):
    def _run(self, workdir: Path, pages: int, extra_env: dict[str, str] | None = None):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["FAKE_PAGE_SECONDS"] = "0.01"
        env.update(extra_env or {})
        out = workdir / "out" / "样例_增强.kfx"
        cmd = [
            _python(),
            "-u",
            "-X",
            "utf8",
            str(WORKER),
            "--input",
            str(workdir / "样例.kfx"),
            "--output",
            str(out),
            "--pipeline",
            str(FAKE),
            "--expect-pages",
            str(pages),
        ]
        return cmd, env, out

    def test_full_event_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            (workdir / "样例.kfx").write_bytes(b"fake kfx input")
            cmd, env, out = self._run(workdir, 5)
            done = subprocess.run(cmd, env=env, capture_output=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace"))

            text = done.stdout.decode("utf-8", "replace")
            non_event = [line for line in text.splitlines() if line.strip() and not line.startswith("#EVT#")]
            self.assertEqual(non_event, [], "stdout 上不应出现非事件行（fd1 应已重定向）")
            events = ipc.iter_events([done.stdout])
            types = [e.get("t") for e in events]
            for expected in ("stage", "progress", "page", "log", "result"):
                self.assertIn(expected, types)
            self.assertIn("heartbeat", types)  # 未知 t 也要出现在流里，由界面忽略

            result = [e for e in events if e["t"] == "result"][-1]
            self.assertTrue(result["ok"])
            self.assertEqual(result["pages"], 5)
            self.assertTrue(out.is_file())
            self.assertEqual(result["bytes"], out.stat().st_size)

            # 页面索引连续
            indexes = [e["index"] for e in events if e["t"] == "page"]
            self.assertEqual(indexes, [1, 2, 3, 4, 5])
            # 进度单调不降（前 90% 区域）
            values = [e["value"] for e in events if e["t"] == "progress"]
            self.assertEqual(values, sorted(values))

            # 日志文件里应该有那条带 print 的杂项输出
            log_file = Path(result.get("log_file") or "")
            if not log_file.is_file():
                logs = sorted((ROOT / "data" / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime)
                log_file = logs[-1] if logs else log_file
            self.assertTrue(log_file.is_file(), "worker 应把 fd1 重定向到 data\\logs")
            content = log_file.read_text(encoding="utf-8", errors="replace")
            self.assertIn("没有事件前缀", content)

    def test_import_error_emits_error_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            (workdir / "样例.kfx").write_bytes(b"x")
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            cmd = [
                _python(),
                "-u",
                "-X",
                "utf8",
                str(WORKER),
                "--input",
                str(workdir / "样例.kfx"),
                "--output",
                str(workdir / "out" / "x.kfx"),
                "--pipeline",
                str(workdir / "不存在.py"),
            ]
            done = subprocess.run(cmd, env=env, capture_output=True, timeout=120)
            self.assertEqual(done.returncode, 1, "流水线模块不可用必须以退出码 1 结束")
            events = ipc.iter_events([done.stdout])
            errors = [e for e in events if e.get("t") == "error"]
            self.assertTrue(errors, "必须发 error 事件而不是静默退出")
            self.assertIn("流水线模块不可用", errors[-1]["message"])

    def test_cancel_exits_2_and_keeps_no_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            (workdir / "样例.kfx").write_bytes(b"fake kfx input")
            cmd, env, out = self._run(workdir, 200)
            env["FAKE_PAGE_SECONDS"] = "0.05"
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.assertIsNotNone(proc.stdin)
            time.sleep(1.0)
            proc.stdin.write(b"CANCEL\n")
            proc.stdin.flush()
            stdout, stderr = proc.communicate(timeout=60)
            self.assertEqual(proc.returncode, 2, stderr.decode("utf-8", "replace"))
            events = ipc.iter_events([stdout])
            types = [e.get("t") for e in events]
            self.assertIn("cancelled", types)
            self.assertNotIn("result", types)
            cancelled = [e for e in events if e["t"] == "cancelled"][-1]
            self.assertGreater(cancelled["pages_done"], 0)
            self.assertLess(cancelled["pages_done"], 200)
            self.assertFalse(out.exists(), "取消后不应发布最终文件")
            self.assertFalse((out.parent / (out.stem + ".partial.kfx")).exists(), "取消后应删掉 partial")

    def test_precheck_reports_pages_or_degrades(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            (workdir / "样例.kfx").write_bytes(b"x")
            cmd = [_python(), "-u", "-X", "utf8", str(WORKER), "--precheck", str(workdir / "样例.kfx")]
            done = subprocess.run(cmd, capture_output=True, timeout=120)
            self.assertEqual(done.returncode, 0)
            events = ipc.iter_events([done.stdout])
            stage = [e for e in events if e.get("t") == "stage"]
            self.assertTrue(stage, "预检必须回传一个 stage 事件")
            self.assertIn("预检", stage[-1]["name"])


class WorkerPageSpecTest(unittest.TestCase):
    """worker 的页码解析：看不懂必须报错，不能静默当成整本。"""

    def test_empty_means_all_pages(self):
        for text in (None, "", "   "):
            self.assertIsNone(worker.parse_pages(text), f"{text!r} 应表示全部页")

    def test_lists_ranges_and_full_width_dash(self):
        self.assertEqual(worker.parse_pages("5,27,64"), [5, 27, 64])
        self.assertEqual(worker.parse_pages(" 5 , 7 "), [5, 7])
        self.assertEqual(worker.parse_pages("1-3"), [1, 2, 3])
        self.assertEqual(worker.parse_pages("3—4"), [3, 4])
        self.assertEqual(worker.parse_pages("3 - 5"), [3, 4, 5])
        self.assertEqual(worker.parse_pages("64,5,27"), [5, 27, 64], "要去重并排序")

    def test_typos_raise_instead_of_silently_running_everything(self):
        for text in ("x,y", "5,x", "5-", "-3", "5-3", "5-100000", "0", "abc", " , "):
            with self.subTest(text=text):
                with self.assertRaises(worker.PageSpecError):
                    worker.parse_pages(text)

    def test_worker_stops_on_bad_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            (workdir / "样例.kfx").write_bytes(b"fake kfx input")
            out = workdir / "out" / "样例_增强.kfx"
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            env["FAKE_PAGE_SECONDS"] = "0.01"
            cmd = [
                _python(),
                "-u",
                "-X",
                "utf8",
                str(WORKER),
                "--input",
                str(workdir / "样例.kfx"),
                "--output",
                str(out),
                "--pipeline",
                str(FAKE),
                "--pages",
                "x,y",
            ]
            done = subprocess.run(cmd, env=env, capture_output=True, timeout=120)
            self.assertEqual(done.returncode, 1, done.stderr.decode("utf-8", "replace"))
            events = ipc.iter_events([done.stdout])
            errors = [e for e in events if e.get("t") == "error"]
            self.assertTrue(errors, "应该有 error 事件")
            self.assertIn("页码", errors[-1]["message"])
            self.assertFalse(out.is_file(), "页码写错时不该产生输出")


if __name__ == "__main__":
    unittest.main(verbosity=2)



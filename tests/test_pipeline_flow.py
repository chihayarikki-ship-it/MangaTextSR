# -*- coding: utf-8 -*-
r"""app.pipeline 的编排回归：用假书 + 假增强器跑完整流程，不碰 torch / 真 KFX。

覆盖：进度单调、缓存命中、记录文件内容、取消的四个位置、输出已存在、
共享缩略图只刷一次、校验失败回滚、磁盘空间预检、「同一个文件」判定。

    runtime\python\python.exe -X utf8 tests\test_pipeline_flow.py -v
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from app import cache, config, kfxio, paths, pipeline  # noqa: E402


# ------------------------------------------------------------------ 假对象


class FakeRef:
    def __init__(self, index: int, fid: str, size: tuple[int, int], thumb: str | None) -> None:
        self.index = index
        self.fid = fid
        self.location = f"loc_{fid}"
        self.size = size
        self.thumbnail_fid = thumb
        self.section = "s1"
        self.symbol = "$285"

    @property
    def name(self) -> str:
        return str(self.fid)


class FakeBook:
    """只实现 pipeline 用到的那几个方法。"""

    def __init__(self, path, pages: int = 3, shared_thumb: bool = False) -> None:
        self.path = Path(path)
        self.closed = False
        self.writes: list[dict] = []
        self.thumb_calls: list[str] = []
        self._refs = [
            FakeRef(
                index,
                f"e{index}",
                (20 + index, 30 + index),
                "T1" if shared_thumb and index <= 2 else (f"T{index}" if index != 3 else None),
            )
            for index in range(1, pages + 1)
        ]

    # 打开 / 信息
    def open(self, regenerate_identity: bool = True, set_metadata=None, *, enhancement=False, text_enable=True, cancel_check=None):
        self._cancel_check = cancel_check
        if cancel_check is not None:
            cancel_check()
        return SimpleNamespace(title="测试书", authors="作者", pages=len(self._refs))

    def page_count(self) -> int:
        return len(self._refs)

    def pages(self) -> list[FakeRef]:
        return list(self._refs)

    @property
    def identity(self) -> dict:
        return {"asin": "A" * 32, "cde_content_type": "PDOC", "title": "测试书"}

    # 读页
    def page_bytes(self, ref: FakeRef) -> bytes:
        return f"raw-{ref.fid}".encode()

    def page_image(self, ref: FakeRef):
        return Image.new("L", ref.size, 180)

    def navigation_snapshot(self) -> dict:
        return {
            "digest": "d" * 64,
            "count": 5,
            "by_type": {"$260": 3},
            "entries": {"$260|a": "x"},
            "pages": [ref.name for ref in self._refs],
        }

    # 写页
    def set_page_image(self, ref: FakeRef, image, encoding: str = "jpeg",
                       mono: bool | None = None) -> dict:
        data = image.tobytes()
        record = {
            "page": ref.index,
            "resource": ref.name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": [image.size[0], image.size[1]],
            "bytes": len(data),
            "mono": mono,
        }
        self.writes.append(record)
        return record

    def sync_thumbnail(self, ref: FakeRef, image):
        self.thumb_calls.append(ref.name)
        if ref.thumbnail_fid is None:
            return None
        data = image.resize((10, 10)).tobytes()
        return {
            "page": ref.index,
            "resource": str(ref.thumbnail_fid),
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": [10, 10],
            "bytes": len(data),
        }

    def write_single_kfx(self, path: Path, *, before_write=None) -> int:
        if getattr(self, "write_error", None) is not None:
            raise self.write_error
        data = b"CONT" + b"\x00" * 200
        if getattr(self, "_cancel_check", None) is not None:
            self._cancel_check()
        if before_write is not None:
            before_write(len(data))
        Path(path).write_bytes(data)
        return len(data)

    def close(self) -> None:
        self.closed = True


class FakeEnhancer:
    def __init__(self, cfg=None, log=None, cancel=None) -> None:
        self.cfg = cfg
        self.log = log
        self.device = "cpu"
        self.closed = False

    def enhance(self, image):
        regions = [[0, 0, 10, 10], [5, 5, 15, 20]]
        return SimpleNamespace(
            image=image.resize((image.size[0] * 2, image.size[1] * 2)),
            regions=regions,
            mono=True,
            text_boxes=4,
        )

    def close(self) -> None:
        self.closed = True


def fake_enhance_module() -> types.ModuleType:
    module = types.ModuleType("app.enhance")
    module.Enhancer = FakeEnhancer  # type: ignore[attr-defined]
    return module


class Harness(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.source = self.tmp / "测试书.kfx"
        self.source.write_bytes(b"CONT" + b"source-bytes")
        self.out_dir = self.tmp / "out"
        self.out_dir.mkdir()
        (self.out_dir / "KFX").mkdir()
        self.events: list[dict] = []

        patcher = mock.patch.object(paths, "CACHE", self.tmp / "cache")
        patcher.start()
        self.addCleanup(patcher.stop)
        state_patcher = mock.patch.object(paths, "OUTPUT_LOCKS", self.tmp / "state" / "output-locks")
        state_patcher.start()
        self.addCleanup(state_patcher.stop)
        self.addCleanup(self._tmp.cleanup)

        self.book: FakeBook | None = None
        self.verify_calls: list[dict] = []
        self.verify_error: Exception | None = None
        self.write_error: Exception | None = None

        def book_factory(path, *a, **kw):
            self.book = FakeBook(path, pages=self.pages, shared_thumb=self.shared_thumb)
            self.book.write_error = self.write_error
            return self.book

        def verify(**kwargs):
            self.verify_calls.append(kwargs)
            if kwargs.get("cancel_check") is not None:
                kwargs["cancel_check"]()
            if self.verify_error is not None:
                raise self.verify_error
            return {
                "input_unchanged": True,
                "page_count": 3,
                "page_order_and_references": True,
                "navigation_matches": True,
                "images_checked": len(kwargs["expected"]["images"]),
                "thumbnails_checked": len(kwargs["expected"]["thumbs"]),
                "thumbnails_skipped": 0,
                "container_bytes": 204,
                "container_over_suggested_limit": False,
                "kindle_device_tested": False,
            }

        for patcher in (
            mock.patch.object(kfxio, "KfxBook", book_factory),
            mock.patch.object(kfxio, "verify", verify),
            mock.patch.dict(sys.modules, {"app.enhance": fake_enhance_module()}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

        self.pages = 3
        self.shared_thumb = False

    def run_job(self, **kwargs):
        kwargs.setdefault("emit", self.events.append)
        return pipeline.run_job(str(self.source), self.out_dir, **kwargs)

    def output_path(self) -> Path:
        return self.out_dir / "KFX" / (self.source.stem + "_增强.kfx")

    def record_path(self) -> Path:
        return self.out_dir / "KFX" / (self.source.stem + "_增强.增强记录.json")


class HappyPathTest(Harness):
    def test_full_run_writes_output_record_and_cache(self) -> None:
        result = self.run_job()

        self.assertTrue(result["ok"])
        self.assertEqual(result["pages"], 3)
        self.assertEqual(result["enhanced_pages"], 3)
        self.assertTrue(self.output_path().is_file())
        self.assertFalse(self.output_path().with_name(self.output_path().stem + ".partial.kfx").exists())

        record = json.loads(self.record_path().read_text(encoding="utf-8"))
        self.assertEqual(record["enhanced_pages"], 3)
        self.assertEqual(record["text_regions"], 6)  # 每页 2 个
        self.assertEqual(record["text_candidates"], 12)  # 每页 4 个候选
        self.assertEqual(record["device"], "cpu")
        self.assertEqual(record["identity"]["asin"], "A" * 32)
        self.assertIn("kindle_device_tested", record["checks"])
        self.assertFalse(record["checks"]["kindle_device_tested"])
        self.assertEqual(record["records"][0]["text_candidates"], 4)

        pngs = list((self.tmp / "cache").rglob("*.png"))
        self.assertEqual(len(pngs), 3, "每页都应落一份缓存")
        self.assertTrue(self.book.closed, "书对象要关掉，否则界面反复选书会漏句柄")

    def test_progress_is_monotonic_and_ends_at_one(self) -> None:
        self.run_job()
        values = [e["value"] for e in self.events if e.get("t") == "progress"]
        self.assertTrue(values)
        self.assertEqual(values, sorted(values))
        self.assertEqual(values[-1], 1.0)
        self.assertLessEqual(max(values), 1.0)
        self.assertGreaterEqual(min(values), 0.0)

    def test_page_events_carry_remaining_time(self) -> None:
        self.run_job()
        pages = [e for e in self.events if e.get("t") == "page"]
        self.assertEqual(len(pages), 3)
        self.assertTrue(all("eta" in e for e in pages), "每页都要带预计剩余时间")
        self.assertTrue(all(e["eta"] >= 0 for e in pages))
        self.assertEqual(pages[-1]["eta"], 0.0, "最后一页不该还说剩余时间")

    def test_record_lists_encode_profile(self) -> None:
        self.run_job()
        record = json.loads(self.record_path().read_text(encoding="utf-8"))
        encode = record["encode"]
        self.assertEqual(encode["jpeg_quality"], config.JPEG_QUALITY)
        self.assertTrue(encode["jpeg_optimize"], "默认应当开启熵编码优化（不改一个像素）")
        self.assertNotIn("encode", record["recipe"], "编码档位不该进缓存键，否则换档要重跑推理")

    def test_mono_pages_are_handed_to_the_encoder(self) -> None:
        self.run_job()
        self.assertTrue(self.book.writes, "应当写过页面")
        self.assertTrue(all(w["mono"] is True for w in self.book.writes),
                        "假增强器返回 mono=True，管线必须把它传给编码器")

    def test_second_run_hits_cache(self) -> None:
        self.run_job()
        self.events.clear()
        result = self.run_job(force=True)
        self.assertEqual(result["cached_pages"], 3)
        self.assertEqual(result["enhanced_pages"], 3)
        page_events = [e for e in self.events if e.get("t") == "page"]
        self.assertTrue(all(e["cached"] for e in page_events))

    def test_subset_pages(self) -> None:
        result = self.run_job(pages="1,3")
        self.assertEqual(result["enhanced_pages"], 2)
        self.assertEqual([w["page"] for w in self.book.writes], [1, 3])
        self.assertEqual(len(self.verify_calls[0]["expected"]["images"]), 2)

    def test_untouched_pages_are_handed_to_verify(self) -> None:
        self.run_job(pages="1,3")
        untouched = self.verify_calls[0]["expected"]["untouched"]
        self.assertEqual(sorted(untouched), ["e2"], "没增强的页要交给校验逐字节核对")
        self.assertEqual(untouched["e2"]["page"], 2)
        self.assertEqual(len(untouched["e2"]["sha256"]), 64)
        self.assertEqual(untouched["e2"]["symbol"], "$285")

    def test_no_untouched_pages_when_all_enhanced(self) -> None:
        self.run_job()
        self.assertEqual(self.verify_calls[0]["expected"]["untouched"], {})


class ThumbnailTest(Harness):
    def test_shared_thumbnail_is_written_once(self) -> None:
        self.shared_thumb = True
        self.pages = 3
        self.run_job(pages="1,2")
        self.assertEqual(self.book.thumb_calls, ["e1"], "共用缩略图只应刷新一次")
        thumbs = self.verify_calls[0]["expected"]["thumbs"]
        self.assertEqual(len(thumbs), 1)
        self.assertEqual(thumbs["T1"]["page_fids"], ["e1", "e2"])

    def test_missing_thumbnail_is_skipped(self) -> None:
        self.run_job()
        # 第 3 页源书没有缩略图：sync_thumbnail 会被调用但返回 None，不该进期望表
        self.assertEqual(self.book.thumb_calls, ["e1", "e2", "e3"])
        self.assertEqual(sorted(self.verify_calls[0]["expected"]["thumbs"]), ["T1", "T2"])


class CancelTest(Harness):
    def after_event(self, predicate):
        state = {"stop": False}
        def emit(event):
            self.events.append(event)
            if predicate(event):
                state["stop"] = True
        return lambda: state["stop"], emit

    def test_cancel_before_first_page(self) -> None:
        with self.assertRaises(pipeline.JobCancelled):
            self.run_job(cancel=lambda: True)
        self.assertFalse(self.output_path().exists())
        self.assertEqual(list(self.out_dir.rglob("*.partial.kfx")), [])
        self.assertEqual(list((self.tmp / "cache").rglob("*.png")), [])

    def test_cancel_mid_way_keeps_cache_and_no_output(self) -> None:
        cancel, emit = self.after_event(lambda e: e.get("t") == "page" and e.get("done") == 2)
        with self.assertRaises(pipeline.JobCancelled):
            self.run_job(cancel=cancel, emit=emit)
        self.assertFalse(self.output_path().exists())
        self.assertEqual(len(self.book.writes), 2, "取消后不应继续写页面")
        cached = list((self.tmp / "cache").rglob("*.png"))
        self.assertEqual(len(cached), 2, "取消前完成的页必须留在缓存里")

    def test_cancel_before_packaging(self) -> None:
        cancel, emit = self.after_event(lambda e: e.get("t") == "page" and e.get("done") == 3)
        with self.assertRaises(pipeline.JobCancelled) as ctx:
            self.run_job(cancel=cancel, emit=emit)
        self.assertIn("封装前", str(ctx.exception))
        self.assertFalse(self.output_path().exists())
        self.assertEqual(len(list((self.tmp / "cache").rglob("*.png"))), 3)

    def test_cancel_before_publish(self) -> None:
        cancel, emit = self.after_event(lambda e: e.get("t") == "progress" and e.get("value") == 0.99)
        with self.assertRaises(pipeline.JobCancelled) as ctx:
            self.run_job(cancel=cancel, emit=emit)
        self.assertIn("发布前", str(ctx.exception))
        self.assertFalse(self.output_path().exists())
        self.assertEqual(list(self.out_dir.rglob("*.partial.kfx")), [])


class FailureTest(Harness):
    def test_disk_full_while_writing_output_is_reported_in_chinese(self) -> None:
        self.write_error = OSError(28, "No space left on device")
        with self.assertRaises(pipeline.JobFailed) as ctx:
            self.run_job()
        message = str(ctx.exception)
        self.assertIn("磁盘可能满了", message)
        self.assertIn("没有写入权限", message)
        self.assertFalse(self.output_path().exists())
        self.assertEqual(list(self.out_dir.rglob("*.partial.kfx")), [])

    def test_expect_pages_mismatch_is_rejected(self) -> None:
        with self.assertRaises(pipeline.JobFailed) as ctx:
            self.run_job(expect_pages=5)
        message = str(ctx.exception)
        self.assertIn("预检 5 页", message)
        self.assertIn("现在 3 页", message)
        self.assertFalse(self.output_path().exists(), "页数不对时不该产出文件")
        self.assertTrue(self.book.closed, "拒绝后要放开句柄")

    def test_expect_pages_matching_is_accepted(self) -> None:
        result = self.run_job(expect_pages=3)
        self.assertTrue(result["ok"])

    def test_missing_model_is_reported_before_any_page(self) -> None:
        bogus = ({"file": "没有这个模型.pth", "sha256": "0" * 64, "desc": "测试用"},)
        with mock.patch.object(config, "MODELS", config.MODELS + bogus):
            with self.assertRaises(pipeline.JobFailed) as ctx:
                self.run_job()
        message = str(ctx.exception)
        self.assertIn("模型文件不完整", message)
        self.assertIn("没有这个模型.pth", message)
        self.assertFalse(self.output_path().exists())

    def test_det_model_falls_back_to_rapidocr_copy(self) -> None:
        """只有检测模型缺失时不该拦任务——enhance 里本来就会退到 deps 里那份。"""
        fake_root = self.tmp / "fake-models"
        fake_root.mkdir()
        for entry in config.MODELS:
            if entry["file"] == config.DET_MODEL_FILE:
                continue
            import shutil
            shutil.copyfile(paths.MODELS / entry["file"], fake_root / entry["file"])
        fallback = paths.DEPS / "rapidocr_onnxruntime" / "models" / config.DET_MODEL_FILE
        self.assertTrue(fallback.is_file(), "rapidocr 自带检测模型应该在 deps 里")
        with mock.patch.object(paths, "MODELS", fake_root):
            logs: list[dict] = []
            pipeline._check_models(logs.append)  # 不抛=通过
        self.assertTrue(any("rapidocr" in str(item.get("message", "")) for item in logs))

    def test_output_exists_requires_force(self) -> None:
        self.output_path().write_bytes(b"old")
        with self.assertRaises(pipeline.OutputExists):
            self.run_job()
        result = self.run_job(force=True)
        self.assertTrue(result["ok"])
        self.assertNotEqual(self.output_path().read_bytes(), b"old")

    def test_output_same_as_input_is_rejected(self) -> None:
        with self.assertRaises(pipeline.JobFailed):
            pipeline.run_job(str(self.source), str(self.source))

    def test_verify_failure_cleans_partial_and_keeps_cache(self) -> None:
        self.verify_error = kfxio.ValidationError("第 2 页图片数据与写入内容不一致。")
        with self.assertRaises(kfxio.ValidationError):
            self.run_job()
        self.assertFalse(self.output_path().exists())
        self.assertEqual(list(self.out_dir.rglob("*.partial.kfx")), [])
        self.assertEqual(len(list((self.tmp / "cache").rglob("*.png"))), 3)

    def test_missing_input(self) -> None:
        with self.assertRaises(pipeline.JobFailed):
            pipeline.run_job(str(self.tmp / "没有这本.kfx"), self.out_dir)

    def test_directory_input_says_it_is_a_folder(self) -> None:
        folder = self.tmp / "漫画文件夹.kfx"
        folder.mkdir()
        with self.assertRaises(pipeline.JobFailed) as ctx:
            pipeline.run_job(str(folder), self.out_dir)
        self.assertIn("文件夹", str(ctx.exception))

    def test_wrong_suffix(self) -> None:
        other = self.tmp / "book.epub"
        other.write_bytes(b"x")
        with self.assertRaises(pipeline.JobFailed):
            pipeline.run_job(str(other), self.out_dir)

    def test_inspect_does_not_touch_output(self) -> None:
        result = self.run_job(inspect=True)
        self.assertTrue(result["inspect"])
        self.assertEqual(result["pages"], 3)
        self.assertFalse(self.output_path().exists())
        self.assertEqual(self.book.writes, [])
        self.assertTrue(self.book.closed)


class LockTest(Harness):
    def lock_root(self) -> Path:
        return Path(self.tmp / "cache") / cache.file_sha256(self.source)[:20]

    def test_second_job_on_same_book_is_refused(self) -> None:
        with cache.CacheLock(self.lock_root()):
            with self.assertRaises(cache.LockBusy):
                self.run_job()

    def test_lock_released_after_failure(self) -> None:
        self.verify_error = kfxio.ValidationError("坏")
        with self.assertRaises(kfxio.ValidationError):
            self.run_job()
        lock = cache.CacheLock(self.lock_root())
        lock.acquire()
        lock.release()  # 再拿一次不应该被上次失败卡住


class SpaceAndPathTest(Harness):
    """空间预检与「同一个文件」判定：都不能误伤正常任务。"""

    def test_same_path_detects_hardlink(self) -> None:
        hardlink = self.tmp / "同一个文件.kfx"
        try:
            os.link(self.source, hardlink)
        except OSError as exc:
            self.skipTest(f"文件系统不支持硬链接：{exc}")
        self.assertTrue(pipeline._same_path(self.source, hardlink))

    @unittest.skipUnless(os.name == "nt", "只在 Windows 上验证大小写不敏感")
    def test_same_path_ignores_case_on_windows(self) -> None:
        alias = Path(str(self.source.parent).upper()) / self.source.name
        self.assertTrue(pipeline._same_path(self.source, alias))

    def test_same_path_false_for_different_files(self) -> None:
        other = self.tmp / "另一本.kfx"
        other.write_bytes(b"CONT")
        self.assertFalse(pipeline._same_path(self.source, other))

    def test_estimate_grows_with_pixels(self) -> None:
        small = pipeline._estimate_output_bytes([FakeRef(1, "e1", (100, 200), None)])
        big = pipeline._estimate_output_bytes([FakeRef(1, "e1", (200, 400), None)])
        self.assertGreater(big, small)
        self.assertGreater(pipeline._estimate_output_bytes([]), 0)  # 空列表也要留余量

    def test_tight_disk_only_warns(self) -> None:
        tight = SimpleNamespace(total=10**12, used=10**12 - 1024, free=1024)
        with mock.patch.object(pipeline.shutil, "disk_usage", return_value=tight):
            result = self.run_job()
        self.assertTrue(result["ok"])
        texts = [e["text"] for e in self.events if e.get("t") == "log" and e.get("level") == "warning"]
        self.assertTrue(any("磁盘剩余" in text for text in texts), texts)
        self.assertTrue(self.output_path().exists())

    def test_disk_usage_failure_is_not_fatal(self) -> None:
        with mock.patch.object(pipeline.shutil, "disk_usage", side_effect=OSError("没有这个盘")):
            result = self.run_job()
        self.assertTrue(result["ok"])

    def test_roomy_disk_stays_quiet(self) -> None:
        roomy = SimpleNamespace(total=10**12, used=0, free=10**12)
        with mock.patch.object(pipeline.shutil, "disk_usage", return_value=roomy):
            self.run_job()
        texts = [e["text"] for e in self.events if e.get("t") == "log" and e.get("level") == "warning"]
        self.assertFalse(any("磁盘剩余" in text for text in texts), texts)

class PageResilienceTest(Harness):
    """单页出事（模型炸了、显卡抽风）不能把整本拖死。"""

    def broken_enhancer(self, fail_on: int, error: Exception):
        original = FakeEnhancer.enhance
        state = {"count": 0}

        def enhance(self, image):
            state["count"] += 1
            if state["count"] == fail_on:
                raise error
            return original(self, image)

        return enhance

    def test_one_bad_page_keeps_original_and_finishes(self) -> None:
        broken = self.broken_enhancer(2, ValueError("模型内部炸了"))
        with mock.patch.object(FakeEnhancer, "enhance", broken):
            result = self.run_job(force=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["failed_pages"], [2])
        self.assertEqual(result["enhanced_pages"], 2)
        self.assertTrue(self.output_path().exists())
        expected = self.verify_calls[-1]["expected"]
        self.assertIn("e2", expected["untouched"])
        self.assertEqual(expected["untouched"]["e2"]["page"], 2)
        self.assertNotIn("e2", expected["images"])
        warnings = [e["text"] for e in self.events if e.get("t") == "log" and e.get("level") == "warning"]
        self.assertTrue(any("第 2 页没增强成功" in text for text in warnings), warnings)
        failed_events = [e for e in self.events if e.get("t") == "page" and e.get("failed")]
        self.assertEqual([e["index"] for e in failed_events], [2])

    def test_cuda_trouble_falls_back_to_cpu_and_still_finishes(self) -> None:
        built: list[str] = []

        class CudaEnhancer(FakeEnhancer):
            def __init__(self, cfg=None, log=None, cancel=None) -> None:
                super().__init__(cfg, log, cancel)
                built.append(str(getattr(cfg, "device", "")))
                self.device = "cuda" if str(getattr(cfg, "device", "")) != "cpu" else "cpu"
                self.attempt = 0

            def enhance(self, image):
                self.attempt += 1
                if self.device == "cuda" and self.attempt >= 2:
                    raise RuntimeError("CUDA error: device-side assert triggered")
                return super().enhance(image)

        module = types.ModuleType("app.enhance")
        module.Enhancer = CudaEnhancer  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"app.enhance": module}):
            result = self.run_job(force=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["failed_pages"], [])
        self.assertEqual(result["enhanced_pages"], 3)
        self.assertEqual(built[0], "auto")
        self.assertEqual(built[-1], "cpu")
        self.assertEqual(result["record"] and cache.read_json(Path(result["record"])).get("device"), "cpu")

    def test_engine_that_cannot_start_falls_back_to_cpu(self) -> None:
        """显卡初始化就炸（不是跑到一半才炸）也要能降级，别整本连第一页都算不了。"""
        built: list[str] = []

        class DeadCuda(FakeEnhancer):
            def __init__(self, cfg=None, log=None, cancel=None) -> None:
                device = str(getattr(cfg, "device", ""))
                built.append(device)
                if device != "cpu":
                    raise RuntimeError("CUDA driver initialization failed: cudaErrorInsufficientDriver")
                super().__init__(cfg, log, cancel)

        module = types.ModuleType("app.enhance")
        module.Enhancer = DeadCuda  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"app.enhance": module}):
            result = self.run_job(force=True)
        self.assertTrue(result["ok"])
        self.assertEqual(built, ["auto", "cpu"])
        self.assertEqual(result["failed_pages"], [])
        self.assertEqual(result["enhanced_pages"], 3)

    def test_every_page_failing_aborts_instead_of_publishing(self) -> None:
        """一页都没算成时不能把「原书复制一遍」当成品发出去。"""

        def always_broken(self, image):
            raise ValueError("模型内部炸了")

        with mock.patch.object(FakeEnhancer, "enhance", always_broken):
            with self.assertRaises(pipeline.JobFailed) as ctx:
                self.run_job(force=True)
        message = str(ctx.exception)
        self.assertIn("所有页面都没能增强成功", message)
        self.assertIn("模型内部炸了", message)
        self.assertFalse(self.output_path().exists())
        self.assertEqual(list(self.out_dir.rglob("*.partial.kfx")), [])



class OptimizationRegressionTest(Harness):
    def test_spec_without_input_keeps_friendly_validation_error(self) -> None:
        with self.assertRaisesRegex(pipeline.JobFailed, "没有指定输入文件"):
            pipeline.run_job({"pages": [1]})

    def test_long_output_name_does_not_overflow_temporary_filename(self) -> None:
        target = self.out_dir / (("漫" * 230) + ".kfx")
        result = pipeline.run_job(self.source, target)
        self.assertTrue(result["ok"])
        self.assertTrue(target.is_file())
        self.assertEqual(list(self.out_dir.rglob("*.partial.kfx")), [])

    def test_cached_pages_decode_only_once(self) -> None:
        self.run_job()
        original_open = Image.open
        with mock.patch("PIL.Image.open", wraps=original_open) as opened:
            result = self.run_job(force=True)
        self.assertEqual(result["cached_pages"], self.pages)
        self.assertEqual(opened.call_count, self.pages, "缓存验证后的同一页不应再次完整解码")

    def test_different_books_cannot_write_same_output_concurrently(self) -> None:
        other = self.tmp / "另一本.kfx"
        other.write_bytes(b"CONTother-book")
        blocked = []

        def emit(event):
            if event.get("t") == "stage" and event.get("name") == "重新封装" and not blocked:
                try:
                    pipeline.run_job(other, self.output_path())
                except cache.LockBusy:
                    blocked.append(True)
                else:
                    blocked.append(False)

        self.run_job(emit=emit)
        self.assertEqual(blocked, [True], "不同源书写相同目标也必须互斥")

    def test_lock_rejection_does_not_delete_someone_elses_staging_file(self) -> None:
        staging = self.output_path().with_name(self.output_path().stem + ".partial.kfx")
        staging.write_bytes(b"other writer is still using this")
        sha = cache.file_sha256(self.source)
        lock_root = cache.PageCache(sha, cache.recipe(config.DEFAULT_ENHANCE)).root
        with cache.CacheLock(lock_root):
            with self.assertRaises(cache.LockBusy):
                self.run_job()
        self.assertEqual(staging.read_bytes(), b"other writer is still using this")

    def test_output_appearing_during_verification_is_not_overwritten(self) -> None:
        original_verify = kfxio.verify

        def verify(**kwargs):
            checks = original_verify(**kwargs)
            self.output_path().write_bytes(b"created by another application")
            return checks

        with mock.patch.object(kfxio, "verify", side_effect=verify):
            with self.assertRaises(pipeline.OutputExists):
                self.run_job()
        self.assertEqual(self.output_path().read_bytes(), b"created by another application")
        self.assertEqual(list(self.out_dir.rglob("*.partial.kfx")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

# -*- coding: utf-8 -*-
"""假流水线：不做任何真推理，只按契约第 4 节发事件。

用途：验证 `worker.py → gui.py` 的整条事件流、进度条、取消路径，
不依赖 torch / 模型 / 真实 KFX。用法（测试或手工）：

    python app\\worker.py --input 样例.kfx --output 输出\\样例_增强.kfx ^
        --pipeline tests/fake_pipeline.py --expect-pages 30

环境变量：
    FAKE_PAGES          页数（缺省取 spec["expect_pages"]，再缺省 24）
    FAKE_PAGE_SECONDS   每页耗时秒数，用来留出取消的时间窗（缺省 0.08）
    FAKE_FAIL           设为 1 时在收尾阶段抛校验错误，用来验证退出码 3
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping


def _is_cancelled(spec: Mapping[str, Any]) -> bool:
    event = spec.get("cancel_event")
    if event is not None and hasattr(event, "is_set") and event.is_set():
        return True
    check = spec.get("cancel_check") or spec.get("should_cancel")
    if callable(check):
        try:
            return bool(check())
        except Exception:  # noqa: BLE001 - 假流水线不该因为取消检查抛错
            return False
    return False


def _cleanup_partial(output: Path) -> None:
    partial = output.with_suffix(".partial" + output.suffix)
    for candidate in (partial, output.parent / (output.stem + ".partial.kfx")):
        try:
            if candidate.exists():
                candidate.unlink()
        except OSError:
            pass


def run_job(spec: Mapping[str, Any], emit: Callable[[Mapping[str, Any]], None]) -> dict[str, Any]:
    """模拟一次完整任务：预检 → 逐页 → 封装 → 校验 → 发布。"""
    source = Path(str(spec.get("input") or "样例.kfx"))
    output = Path(str(spec.get("output") or "输出/样例_增强.kfx"))
    try:
        total = int(spec.get("expect_pages") or os.environ.get("FAKE_PAGES") or 24)
    except (TypeError, ValueError):
        total = 24
    total = max(1, total)
    try:
        delay = float(os.environ.get("FAKE_PAGE_SECONDS", "0.08"))
    except ValueError:
        delay = 0.08

    emit({"t": "log", "level": "info", "text": f"（假流水线）输入：{source}"})
    emit({"t": "log", "level": "info", "text": f"（假流水线）输出：{output}"})
    emit({"t": "stage", "name": "预检", "detail": f"共 {total} 页", "pages": total})
    emit({"t": "progress", "value": 0.01, "page": 0, "pages": total})

    # 故意不带 #EVT# 前缀：应当只落到日志文件，界面上看不到
    print("（假流水线）这一行没有事件前缀，应当只出现在 data\\logs 里", flush=True)

    # 未知 t 与未知字段：界面必须忽略而不是崩
    emit({"t": "heartbeat", "seq": 1, "note": "未知事件类型，界面应忽略"})

    emit({"t": "stage", "name": "增强页面", "detail": f"0/{total} 页", "pages": total})
    started = time.monotonic()
    done = 0
    for index in range(1, total + 1):
        if _is_cancelled(spec):
            _cleanup_partial(output)
            emit({"t": "log", "level": "warn", "text": "（假流水线）取消：保留缓存，删除 partial"})
            emit({"t": "cancelled", "pages_done": done, "pages": total})
            return {"ok": False, "cancelled": True, "pages_done": done}

        time.sleep(delay)
        done = index
        width, height = 1688, 2560
        emit(
            {
                "t": "page",
                "index": index,
                "pages": total,
                "size": [width, height],
                "regions": 12 + index % 7,
                "cached": index % 5 == 0,
                "seconds": round(delay, 3),
                "unknown_field": "界面应原样忽略",
            }
        )
        emit({"t": "progress", "value": 0.05 + 0.85 * index / total, "page": index, "pages": total})
        if index % 4 == 0 or index == total:
            emit({"t": "stage", "name": "增强页面", "detail": f"第 {index}/{total} 页", "pages": total})

    if os.environ.get("FAKE_FAIL") == "1":
        raise RuntimeError("（假流水线）故意制造的收尾失败，用于验证退出码 1")

    emit({"t": "stage", "name": "封装", "detail": "写 KFX 容器"})
    emit({"t": "progress", "value": 0.93, "page": total, "pages": total})
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = f"FAKE KFX {source.name} pages={total}\n".encode("utf-8") * 64
    partial = output.parent / (output.stem + ".partial.kfx")
    partial.write_bytes(payload)
    os.replace(partial, output)

    emit({"t": "stage", "name": "校验", "detail": "重新解析候选文件"})
    emit({"t": "progress", "value": 0.99, "page": total, "pages": total})
    emit(
        {
            "t": "result",
            "ok": True,
            "output": str(output),
            "bytes": output.stat().st_size,
            "pages": total,
            "enhanced_pages": total,
            "checks": {"fake": True},
            "seconds": round(time.monotonic() - started, 2),
        }
    )
    return {"ok": True, "output": str(output), "pages": total, "enhanced_pages": total}


if __name__ == "__main__":  # 手工跑：直接看事件输出
    import json

    def _emit(event: Mapping[str, Any]) -> None:
        print("#EVT# " + json.dumps(dict(event), ensure_ascii=False))

    run_job({"input": "样例.kfx", "output": "输出/样例_增强.kfx", "expect_pages": 4}, _emit)

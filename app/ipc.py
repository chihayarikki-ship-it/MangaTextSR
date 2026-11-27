# -*- coding: utf-8 -*-
"""事件行协议（worker → gui），契约第 4 节。

约定：worker 启动后把 fd 1 重定向到日志文件，另存一份原始管道专门发事件，
所以 GUI 在 stdout 上读到的每一行都应该是 `#EVT# {json}`：

    #EVT# {"t":"stage","name":"增强页面","detail":"第 5/95 页"}
    #EVT# {"t":"progress","value":0.42,"page":40,"pages":95}
    #EVT# {"t":"page","index":5,"pages":95,"size":[1688,2560],"regions":27,"cached":false,"seconds":11.4}
    #EVT# {"t":"log","level":"info","text":"..."}
    #EVT# {"t":"result","ok":true,"output":"...","bytes":232180114,"checks":{...}}
    #EVT# {"t":"error","message":"...","detail":"traceback"}
    #EVT# {"t":"cancelled","pages_done":12}

本模块只做三件事：编码一行、把字节流切成完整行、容错解析。
业务语义一律不在这里判断——未知字段原样保留，未知 `t` 也照常返回 dict，
由界面按需忽略，绝不抛异常。
"""
from __future__ import annotations

import json
import os
from math import isfinite
from pathlib import Path
from typing import Any, Iterable, Mapping

# ---------------------------------------------------------------- 常量

EVENT_PREFIX = "#EVT#"

# 契约里定义的 t；界面按此分派，出现别的 t 只记日志不报错。
EVENT_TYPES: tuple[str, ...] = (
    "stage",
    "progress",
    "page",
    "log",
    "result",
    "error",
    "cancelled",
)

# 单行上限：异常输出（例如某库一次性 print 了巨大对象）不应该把界面吃掉。
MAX_LINE_BYTES = 4 * 1024 * 1024

# 进度条范围（契约第 4 节），界面只做钳制，不按时间估算。
PROGRESS_MIN = 0.0
PROGRESS_MAX = 1.0


# ---------------------------------------------------------------- 编码


def _json_default(value: Any) -> Any:
    """让 Path / bytes / set 这类常见对象也能进事件，避免 emit 时炸掉。"""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    if isinstance(value, tuple):
        return list(value)
    return repr(value)


def encode_event(event: Mapping[str, Any]) -> str:
    """把事件字典编码为一行（含前缀，不含换行符）。"""
    payload: Mapping[str, Any]
    if isinstance(event, Mapping):
        payload = event
    else:  # 调用方传了奇怪的东西，也别让 worker 死
        payload = {"t": "log", "level": "error", "text": f"无效事件：{event!r}"}
    try:
        body = json.dumps(
            dict(payload),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
            default=_json_default,
        )
    except (TypeError, ValueError):
        # 循环引用 / NaN 等：退化成一条可读的 log，事件本身不丢
        body = json.dumps(
            {"t": "log", "level": "error", "text": f"事件无法序列化：{payload!r}"},
            ensure_ascii=False,
            separators=(",", ":"),
            default=repr,
        )
    return f"{EVENT_PREFIX} {body}"


def encode_line(event: Mapping[str, Any]) -> bytes:
    """编码成可直接写进管道的 UTF-8 字节（含换行）。"""
    return (encode_event(event) + "\n").encode("utf-8", "replace")


# ---------------------------------------------------------------- 解析


def is_event_line(line: str | bytes) -> bool:
    if isinstance(line, (bytes, bytearray)):
        return bytes(line).lstrip().startswith(EVENT_PREFIX.encode("utf-8"))
    return str(line).lstrip().startswith(EVENT_PREFIX)


def parse_line(line: str | bytes | bytearray | None) -> dict[str, Any] | None:
    """解析一行。非事件行 / 坏 JSON / 非对象 → None，绝不抛异常。"""
    if line is None:
        return None
    if isinstance(line, (bytes, bytearray)):
        try:
            text = bytes(line).decode("utf-8", "replace")
        except Exception:  # 理论上不会，但协议层不允许崩
            return None
    else:
        text = str(line)

    text = text.rstrip("\r\n")
    stripped = text.lstrip()
    if not stripped or not stripped.startswith(EVENT_PREFIX):
        return None
    body = stripped[len(EVENT_PREFIX) :].strip()
    if not body:
        return None
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None

    raw_t = data.get("t")
    if not isinstance(raw_t, str):
        # t 缺失或类型不对：保留为字符串，界面会当未知类型忽略掉。
        data["t"] = "" if raw_t is None else str(raw_t)
    return data


class LineBuffer:
    """把 QProcess / pipe 的任意分块字节流切成完整行。

    只在完整行边界解码 UTF-8，所以中文不会被分块切成乱码；
    未成行的尾巴留在内部，直到下个 chunk 或 flush()。
    """

    def __init__(self, max_bytes: int = MAX_LINE_BYTES) -> None:
        self._buf = bytearray()
        self._max = max(1024, int(max_bytes))
        self._overflow_reported = False

    def feed(self, chunk: bytes | bytearray | str | None) -> list[str]:
        if chunk is None:
            return []
        if isinstance(chunk, str):
            data = chunk.encode("utf-8", "replace")
        else:
            data = bytes(chunk)
        if not data:
            return []
        self._buf.extend(data)
        if len(self._buf) > self._max and b"\n" not in self._buf:
            # 超长单行：整段当成一行丢弃，避免内存无限增长
            self._buf.clear()
            if not self._overflow_reported:
                self._overflow_reported = True
                return ["[ipc] 丢弃超长未成行数据（超过 %d 字节）" % self._max]
            return []

        lines: list[str] = []
        while True:
            index = self._buf.find(b"\n")
            if index < 0:
                break
            raw = bytes(self._buf[:index])
            del self._buf[: index + 1]
            if raw.endswith(b"\r"):
                raw = raw[:-1]
            lines.append(raw.decode("utf-8", "replace"))
        return lines

    def flush(self) -> list[str]:
        """EOF 时把残留的半行也吐出来（正常不会发生，纯防御）。"""
        if not self._buf:
            return []
        raw = bytes(self._buf)
        self._buf.clear()
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        return [raw.decode("utf-8", "replace")]

    @property
    def pending(self) -> int:
        return len(self._buf)


def split_lines(text: str) -> list[str]:
    """纯文本切行（测试与日志面板用）。"""
    return [line.rstrip("\r") for line in str(text).split("\n")]


def iter_events(chunks: Iterable[bytes | str]) -> list[dict[str, Any]]:
    """把一串 chunk 变成事件列表，跳过非事件行（测试与离线诊断用）。"""
    buffer = LineBuffer()
    events: list[dict[str, Any]] = []
    for chunk in chunks:
        for line in buffer.feed(chunk):
            event = parse_line(line)
            if event is not None:
                events.append(event)
    for line in buffer.flush():
        event = parse_line(line)
        if event is not None:
            events.append(event)
    return events


# ---------------------------------------------------------------- 取值助手
# 协议是松的（可能缺字段、可能是字符串），所以取数值一律走下面几个函数。


def as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if isfinite(value) else default
    if isinstance(value, str):
        try:
            return int(float(value.strip()))
        except (ValueError, TypeError):
            return default
    return default


def as_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value) if isfinite(float(value)) else default
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except (ValueError, TypeError):
            return default
        return number if isfinite(number) else default
    return default


def as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y", "on", "是"}:
            return True
        if text in {"0", "false", "no", "n", "off", "否"}:
            return False
        return default
    return default


def clamp(value: float, low: float = PROGRESS_MIN, high: float = PROGRESS_MAX) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def progress_ratio(event: Mapping[str, Any]) -> float | None:
    """从事件里取总体进度（0..1）。取不到就返回 None，让界面保持原样。

    兼容三种写法：value=0.42（契约）、value=42（百分数）、page/pages。
    """
    if "value" in event:
        raw = as_float(event.get("value"), float("nan"))
        if isfinite(raw):
            if raw > 1.0:  # 大于 1 的一律当百分数：42 -> 0.42，170 -> 1.0
                raw = raw / 100.0 if raw <= 100.0 else 1.0
            return clamp(max(raw, PROGRESS_MIN))
    page = as_int(event.get("page"), -1)
    pages = as_int(event.get("pages"), 0)
    if pages > 0 and page >= 0:
        return clamp(page / float(pages))
    return None


def pages_of(event: Mapping[str, Any]) -> int:
    """任何事件里带的页数（stage 预检 / page / progress 都可能带）。"""
    for key in ("pages", "total", "total_pages", "expect_pages"):
        value = as_int(event.get(key), 0)
        if value > 0:
            return value
    return 0


def page_of(event: Mapping[str, Any]) -> int:
    for key in ("page", "index", "current"):
        value = as_int(event.get(key), 0)
        if value > 0:
            return value
    return 0


def log_text(event: Mapping[str, Any]) -> tuple[str, str]:
    """(级别, 文本)，用于日志面板着色。"""
    level = str(event.get("level") or "info").strip().lower() or "info"
    text = event.get("text")
    if text is None:
        text = event.get("message") or event.get("detail") or ""
    return level, str(text)


def format_event(event: Mapping[str, Any]) -> str:
    """事件 → 一行给人看的中文描述（日志面板 / 调试输出用）。"""
    kind = event.get("t")
    if kind == "stage":
        name = str(event.get("name") or "")
        detail = str(event.get("detail") or "")
        return f"[阶段] {name} {detail}".rstrip()
    if kind == "progress":
        ratio = progress_ratio(event)
        percent = "--" if ratio is None else f"{ratio * 100:.0f}%"
        return f"[进度] {percent}"
    if kind == "page":
        index = as_int(event.get("index"), as_int(event.get("page"), 0))
        pages = pages_of(event)
        cached = "缓存" if as_bool(event.get("cached")) else "计算"
        return f"[页] {index}/{pages or '?'}（{cached}）"
    if kind == "log":
        return f"[日志] {log_text(event)[1]}"
    if kind == "result":
        return f"[完成] {event.get('output', '')}"
    if kind == "error":
        return f"[错误] {event.get('message', '')}"
    if kind == "cancelled":
        return f"[取消] 已完成 {as_int(event.get('pages_done'))} 页"
    return f"[{kind}]"


def log_file_name(stem: str | None, when: str | None = None) -> str:
    """生成 `data/logs/<时间>-<书名>.log` 的文件名（Windows 非法字符已清理）。"""
    import datetime as _dt
    import re

    stamp = when or _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    raw = (stem or "").strip() or "未命名"
    safe = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", raw)
    safe = re.sub(r"\s+", " ", safe).strip(" .") or "未命名"
    if len(safe) > 60:
        safe = safe[:60].rstrip(" .")
    return f"{stamp}-{safe}.log"


def log_dir() -> Path:
    """日志目录，优先读 paths.LOGS，导入失败时退回到工程 data\\logs。"""
    try:
        from . import paths

        return paths.LOGS
    except Exception:
        return Path(__file__).resolve().parent.parent / "data" / "logs"


def is_windows() -> bool:
    return os.name == "nt"

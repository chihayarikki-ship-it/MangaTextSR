# -*- coding: utf-8 -*-
"""待处理清单：多本排队、去重、跳过本工具自己的输出。

只放纯逻辑（不碰 Qt、不碰 KFX），方便单元测试；界面只负责显示与推进。
三条规则，都是为了避免“批量拖进去反而更糟”：

1. 同名同路径只排一次（`D:\\a.kfx` 与 `d:\\A.KFX` 在 Windows 上是同一本）。
2. 名字以 `_增强.kfx` 结尾的文件一律不收——那是我自己的产物，
   再排进去就是拿增强图当原图再增强一遍，越搞越糊。
3. 拖进来的目录按里面的 `*.kfx` 展开（不递归，避免把一个盘都翻一遍）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

from . import paths

PENDING = "pending"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
SKIPPED = "skipped"
CANCELLED = "cancelled"

OUTPUT_SUFFIX = "_增强.kfx"

STATE_LABELS: dict[str, str] = {
    PENDING: "等待",
    RUNNING: "处理中",
    DONE: "完成",
    FAILED: "失败",
    SKIPPED: "跳过",
    CANCELLED: "已取消",
}


@dataclass
class QueueItem:
    """清单里的一本。`source` 是输入，输出路径由界面按当前输出目录算。"""

    source: Path
    state: str = PENDING
    message: str = ""
    output_bytes: int = 0
    seconds: float = 0.0
    pages: int = 0

    @property
    def name(self) -> str:
        return self.source.name

    @property
    def finished(self) -> bool:
        return self.state in {DONE, FAILED, SKIPPED, CANCELLED}


@dataclass
class AddResult:
    """一次 add() 的结果，给界面写日志用。"""

    added: int = 0
    duplicates: int = 0
    rejected: int = 0
    reasons: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.reasons is None:
            self.reasons = []

    @property
    def total_seen(self) -> int:
        return self.added + self.duplicates + self.rejected


def normalize(path: Path | str) -> str:
    """同一本文件在 Windows 上的判定键：绝对路径 + 统一大小写。"""
    return os.path.normcase(os.path.abspath(str(path)))


def looks_like_output(path: Path) -> bool:
    low = path.name.lower()
    return any(low.endswith(suffix.lower()) for suffix in paths.OUTPUT_SUFFIXES)


def expand_with_reasons(
    paths_in: Sequence[Path | str], recursive: bool = False
) -> tuple[list[Path], list[str]]:
    """摊平成文件列表，同时把「这个目录里一本受支持的漫画都没有」记成原因。

    只展开不解释的话，用户拖进来一个没有漫画的文件夹，界面什么都不说，
    看起来像工具没反应。
    """
    found: list[Path] = []
    reasons: list[str] = []
    for raw in paths_in:
        path = Path(raw)
        if path.is_dir():
            iterator = path.rglob("*") if recursive else path.iterdir()
            children = sorted(
                (p for p in iterator if p.is_file() and paths.is_supported_input(p)),
                key=lambda p: p.name.casefold(),
            )
            if not children:
                hint = "子文件夹也不会自动找" if not recursive else "连子文件夹里也没有"
                reasons.append(
                    f"文件夹里没有 .kfx / .epub / .mobi / .azw3 / .cbz：{path.name}（{hint}）"
                )
            found.extend(children)
        else:
            found.append(path)
    return found, reasons


def expand(paths_in: Sequence[Path | str], recursive: bool = False) -> list[Path]:
    """把文件与目录摊平成文件列表：目录取里面的 *.kfx，按文件名排序。"""
    return expand_with_reasons(paths_in, recursive=recursive)[0]


class JobQueue:
    """按加入顺序排队的一串书。索引稳定，推进由界面调用。"""

    def __init__(self) -> None:
        self._items: list[QueueItem] = []
        self._seen: dict[str, int] = {}

    # ---------------------------------------------------------- 基本查询
    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[QueueItem]:
        return iter(self._items)

    def __getitem__(self, index: int) -> QueueItem:
        return self._items[index]

    def items(self) -> list[QueueItem]:
        return list(self._items)

    def clear(self) -> None:
        self._items.clear()
        self._seen.clear()

    def remove_at(self, index: int) -> QueueItem | None:
        if not 0 <= index < len(self._items):
            return None
        removed = self._items.pop(index)
        self._seen = {normalize(item.source): idx for idx, item in enumerate(self._items)}
        return removed

    def retry_failed(self) -> int:
        """把失败或已取消的条目重置为等待状态，返回重置数量。"""
        count = 0
        for item in self._items:
            if item.state in {FAILED, CANCELLED}:
                item.state = PENDING
                item.message = ""
                item.output_bytes = 0
                item.seconds = 0.0
                item.pages = 0
                count += 1
        return count

    def index_of(self, path: Path | str) -> int:
        return self._seen.get(normalize(path), -1)

    # ---------------------------------------------------------- 加入
    def add(self, paths_in: Sequence[Path | str], recursive: bool = False) -> AddResult:
        result = AddResult()
        files, folder_reasons = expand_with_reasons(paths_in, recursive=recursive)
        result.rejected += len(folder_reasons)
        result.reasons.extend(folder_reasons)
        for path in files:
            if not path.is_file():
                result.rejected += 1
                result.reasons.append(f"不是文件：{path}")
                continue
            if not paths.is_supported_input(path):
                result.rejected += 1
                result.reasons.append(f"不支持的格式：{path.name}")
                continue
            if looks_like_output(path):
                result.rejected += 1
                result.reasons.append(f"这是本工具的输出，跳过：{path.name}")
                continue
            key = normalize(path)
            if key in self._seen:
                index = self._seen[key]
                item = self._items[index]
                if item.state in {DONE, FAILED, SKIPPED, CANCELLED}:
                    # 已经跑过/跳过的书又被拖进来：当“重新排一次”，别默默无视
                    item.state = PENDING
                    item.message = ""
                    item.output_bytes = 0
                    item.seconds = 0.0
                    item.pages = 0
                    result.added += 1
                else:
                    result.duplicates += 1
                continue
            self._seen[key] = len(self._items)
            self._items.append(QueueItem(source=path))
            result.added += 1
        return result

    # ---------------------------------------------------------- 推进
    def first_pending(self, start: int = 0) -> int:
        for index in range(max(0, start), len(self._items)):
            if self._items[index].state == PENDING:
                return index
        return -1

    def mark(
        self,
        index: int,
        state: str,
        message: str = "",
        output_bytes: int = 0,
        seconds: float = 0.0,
        pages: int = 0,
    ) -> None:
        if not 0 <= index < len(self._items):
            raise IndexError(f"清单里没有第 {index + 1} 本")
        item = self._items[index]
        item.state = state
        if message:
            item.message = message
        if output_bytes:
            item.output_bytes = output_bytes
        if seconds:
            item.seconds = seconds
        if pages:
            item.pages = pages

    def cancel_rest(self, start: int = 0, message: str = "队列已取消") -> int:
        """把 start 之后还没开跑的标成已取消，返回改了几本。"""
        changed = 0
        for item in self._items[max(0, start) :]:
            if item.state == PENDING:
                item.state = CANCELLED
                item.message = message
                changed += 1
        return changed

    def summary(self) -> dict[str, int]:
        counts = {key: 0 for key in STATE_LABELS}
        for item in self._items:
            counts[item.state] = counts.get(item.state, 0) + 1
        counts["total"] = len(self._items)
        counts["success_bytes"] = sum(i.output_bytes for i in self._items if i.state == DONE)
        counts["seconds"] = int(round(sum(i.seconds for i in self._items)))
        return counts

    def label(self, index: int, human: Callable[[int], str] | None = None) -> str:
        """界面上的一行：`2/5  名字 · 19.4 MB · 完成 187.8 MB`。

        `human` 是格式化字节的回调（界面把 `gui.human_size` 传进来），
        不给就退成裸字节数——这样这个模块不依赖 Qt。
        """
        item = self._items[index]
        fmt = human or (lambda value: f"{value} B")
        parts = [f"{index + 1}/{len(self._items)}", item.name]
        try:
            parts.append(fmt(item.source.stat().st_size))
        except OSError:
            parts.append("大小未知")
        parts.append(STATE_LABELS.get(item.state, item.state))
        if item.state == DONE and item.output_bytes:
            parts.append(fmt(item.output_bytes))
        elif item.message:
            parts.append(item.message)
        return " · ".join(parts)

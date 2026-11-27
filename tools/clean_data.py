# -*- coding: utf-8 -*-
"""清理 data\\cache 与 data\\logs：按天数或总体积删除最久没用过的书目录。

默认是「干跑」——只打印会删什么，不动文件。确认后加 -y 才真删。

    runtime\\python\\python.exe tools\\clean_data.py              # 看
    runtime\\python\\python.exe tools\\clean_data.py -y           # 删（日志留最近 40 个，缓存不按天数删）
    runtime\\python\\python.exe tools\\clean_data.py -y --cache-days 30
    runtime\\python\\python.exe tools\\clean_data.py -y --cache-max-mb 2000

规则：
  * `data\\logs` 永远只保留最近 --logs-keep 个（默认 40），比这更早的删掉；
  * `data\\cache\\<书指纹>\\` 整个目录按「最近一次使用时间」算年龄，超过 --cache-days 才删；
  * 给了 --cache-max-mb 时，按最近使用时间从新到旧保留，超出预算的旧书删掉；
  * 正在被别的进程算着的书（锁被占）一律跳过，绝不强删。
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "runtime") not in sys.path:
    sys.path.insert(0, str(ROOT / "runtime"))

from app import cache, paths  # noqa: E402


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def dir_stats(folder: Path) -> tuple[int, float]:
    total = 0
    newest = 0.0
    for current, directories, files in os.walk(folder, topdown=True, followlinks=False):
        base = Path(current)
        directories[:] = [name for name in directories
                          if not (base / name).is_symlink() and not (base / name).is_junction()]
        for name in files:
            item = base / name
            try:
                if not item.is_symlink() and item.is_file():
                    stat = item.stat()
                    total += stat.st_size
                    newest = max(newest, stat.st_mtime)
            except OSError:
                continue
    if newest == 0.0:
        try:
            newest = folder.stat().st_mtime
        except OSError:
            newest = 0.0
    return total, newest


def book_dirs() -> list[dict]:
    root = paths.CACHE
    try:
        folders = [p for p in root.iterdir() if _safe_folder(p)]
    except OSError:
        return []
    rows = []
    for folder in folders:
        size, newest = dir_stats(folder)
        rows.append({"path": folder, "size": size, "mtime": newest})
    rows.sort(key=lambda row: row["mtime"], reverse=True)
    return rows


def lock_free(folder: Path) -> bool:
    """锁被占就说明有任务在算这本书，别动它。"""
    try:
        handle = cache.CacheLock(folder, probe=True)
        handle.acquire()
    except Exception:  # noqa: BLE001 - LockBusy 或权限问题都按「别动」处理
        return False
    try:
        handle.release()
    except Exception:  # noqa: BLE001
        pass
    return True


def _clear_readonly(func, path, exc) -> None:  # noqa: ANN001 - rmtree 的回调签名
    """只读文件在 Windows 上删不掉；去掉只读位再试一次。"""
    try:
        if Path(path).is_symlink() or Path(path).is_junction():
            raise exc
        os.chmod(path, 0o666)
        func(path)
    except OSError:
        pass


def _safe_folder(folder: Path) -> bool:
    try:
        return (folder.is_dir() and not folder.is_symlink() and not folder.is_junction()
                and folder.resolve().parent == paths.CACHE.resolve())
    except OSError:
        return False


def remove(folder: Path, dry_run: bool) -> bool:
    """真的删掉这个目录；返回是否确实没了（只读文件也能处理）。"""
    folder = Path(folder)
    if not _safe_folder(folder) or not lock_free(folder):
        return False
    if dry_run:
        return True
    # Windows 会拒绝重命名持有打开文件/任务锁的目录；失败时原位置一字不删。
    isolated = folder.with_name(f".clean-{uuid.uuid4().hex}")
    try:
        folder.rename(isolated)
    except OSError as exc:
        print(f"    ! 目录正在使用或发生变化，保留原位置：{exc}")
        return False
    try:
        shutil.rmtree(isolated, onexc=_clear_readonly)
    except OSError as exc:
        print(f"    ! 隔离目录未能删除：{isolated.name}（{exc}）")
    if isolated.exists():
        print(f"    ! 保留隔离目录供下次清理：{isolated.name}")
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="清理缓存与旧日志（默认只看不删）")
    parser.add_argument("-y", "--yes", action="store_true", help="真的删除；不加就是干跑")
    parser.add_argument("--logs-keep", type=int, default=40, help="日志保留个数，默认 40")
    parser.add_argument("--cache-days", type=float, default=0.0, help="缓存目录闲置多少天后删除（0=不按天数）")
    parser.add_argument("--cache-max-mb", type=float, default=0.0, help="缓存总预算 MB（0=不限制）")
    parser.add_argument("--obsolete-cache", action="store_true", help="仅清理与当前流水线版本不符的旧缓存条目")
    args = parser.parse_args(argv)
    if args.logs_keep < 0:
        parser.error("--logs-keep 不能是负数（0 表示日志全删）")
    if not math.isfinite(args.cache_days) or args.cache_days < 0:
        parser.error("--cache-days 必须是非负有限数（0 表示不按闲置天数删）")
    if not math.isfinite(args.cache_max_mb) or args.cache_max_mb < 0:
        parser.error("--cache-max-mb 必须是非负有限数（0 表示不限制）")

    dry_run = not args.yes
    now = time.time()
    print(f"数据目录：{paths.DATA}")
    print("模式：" + ("干跑（不会删任何东西，加 -y 才删）" if dry_run else "真实删除"))

    # ---- 日志
    logs = sorted(
        [p for p in paths.LOGS.glob("*") if p.is_file() and not p.is_symlink()],
        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
        reverse=True,
    ) if paths.LOGS.exists() else []
    doomed_logs = logs[max(0, args.logs_keep) :]
    planned_logs = sum(p.stat().st_size for p in doomed_logs if p.exists())
    freed_logs = planned_logs if dry_run else 0
    print(f"\n[日志] 共 {len(logs)} 个，保留最近 {args.logs_keep} 个，将删除 {len(doomed_logs)} 个（{human(planned_logs)}）")
    for path in doomed_logs[:10]:
        print(f"  - {path.name}")
    if len(doomed_logs) > 10:
        print(f"  … 还有 {len(doomed_logs) - 10} 个")
    if not dry_run:
        for path in doomed_logs:
            try:
                size = path.stat().st_size
                path.unlink()
                freed_logs += size
            except OSError as exc:
                print(f"  ! 删不掉 {path.name}：{exc}")

    # ---- 缓存
    rows = book_dirs()
    total = sum(row["size"] for row in rows)
    print(f"\n[缓存] 共 {len(rows)} 本书，占 {human(total)}")
    to_delete: list[dict] = []
    kept_locked: list[Path] = []
    if args.cache_days > 0:
        limit = args.cache_days * 86400
        for row in rows:
            if now - row["mtime"] > limit:
                if lock_free(row["path"]):
                    to_delete.append(row)
                else:
                    kept_locked.append(row["path"])
    if args.cache_max_mb > 0:
        budget = args.cache_max_mb * 1048576
        kept: list[dict] = []
        for row in rows:
            if row in to_delete:
                continue
            kept.append(row)
        running = 0.0
        for row in kept:
            if running + row["size"] > budget and row not in to_delete:
                if lock_free(row["path"]):
                    to_delete.append(row)
                else:
                    kept_locked.append(row["path"])
                    running += row["size"]
            else:
                running += row["size"]
    freed_cache = 0
    failed_cache: list[Path] = []
    if args.obsolete_cache:
        obs = cache.prune_obsolete_cache(paths.CACHE, dry_run=dry_run)
        freed_cache += int(obs["bytes_freed"])
        print(
            f"  [旧版缓存] 保留当前 {obs['current_version']} 共 {obs['entries_kept']} 页；"
            f"{'将清理' if dry_run else '已清理'}旧版 {obs['entries_obsolete']} 页"
            f"（{human(obs['bytes_freed'])}，空目录 {obs['books_removed']} 个，锁定跳过 {obs['books_locked']} 本）"
        )
    if not to_delete and not kept_locked and not args.obsolete_cache:
        print("  没有需要删的缓存目录。")
    for row in to_delete:
        stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(row["mtime"])) if row["mtime"] else "未知"
        print(f"  - {row['path'].name}  {human(row['size'])}  最近使用 {stamp}")
        if remove(row["path"], dry_run):
            freed_cache += row["size"]
        else:
            failed_cache.append(row["path"])
            print("    ! 没删干净（文件可能被占用或只读），下次再试")
    for path in kept_locked:
        print(f"  ~ {path.name} 正在使用，跳过")

    print(f"\n{'预计' if dry_run else '实际释放'}合计：日志 {human(freed_logs)} + 缓存 {human(freed_cache)} = {human(freed_logs + freed_cache)}")
    if failed_cache:
        print(f"有 {len(failed_cache)} 个缓存目录没删干净，先用任务管理器看看有没有本工具在跑。")
    if dry_run:
        print("这只是预演；确认无误后加 -y 再跑一次。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

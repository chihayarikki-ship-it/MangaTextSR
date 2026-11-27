# -*- coding: utf-8 -*-
"""任务编排：读 KFX → 逐页增强 → 换图 → 封装 → 重新解析校验 → 原子发布。

对外只有两个入口：

    run_job(input_path, output_path=None, pages=None, force=False, device="auto",
            emit=None, cancel=None, inspect=False)
    run_job(spec_dict, emit)          # spec 支持的键同上

`emit` 收到的事件字典遵循 docs/模块契约.md 第 4 节；进度只来自真实页数。
"""
from __future__ import annotations

import logging
import os
import shutil
import time
import uuid
from collections import deque
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace as dataclass_replace
from pathlib import Path
import threading
from typing import Any, Callable

from . import cache, config, kfxio, paths, imageutils
from .control import JobCancelled

log = logging.getLogger(__name__)


class OutputExists(Exception):
    """输出文件已存在且未确认覆盖。"""


class JobFailed(Exception):
    """带中文消息的失败。"""


def _device_trouble(exc: BaseException) -> bool:
    """判断是不是显卡这边出的故障（显存、驱动、cuDNN、kernel 崩）。

    这类错误往往整页算不出来，但 CPU 一定能算，所以值得退回 CPU 再试一次；
    其余异常（模型文件缺失、图片坏掉）退回 CPU 也没用，直接记为该页失败。
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "cuda",
        "cudnn",
        "cublas",
        "device-side assert",
        "no kernel image",
        "out of memory",
        "illegal memory access",
        "driver shutting down",
    )
    return any(marker in text for marker in markers)


# ------------------------------------------------------------------ 小工具


def parse_pages(spec: Any, total: int) -> list[int]:
    """把 "5,27,64" / "1-10" / [5,27] / None 解析成 1 起页号列表。"""
    if total < 1:
        raise JobFailed("这本书没有可增强的正文页面。")
    if spec is None or spec == "":
        return list(range(1, total + 1))
    if isinstance(spec, (list, tuple, set)):
        try:
            wanted = sorted({int(v) for v in spec})
        except (TypeError, ValueError) as exc:
            raise JobFailed(f"页码列表里有无法识别的项：{spec}") from exc
    else:
        wanted = sorted(_parse_page_string(str(spec)))
    if not wanted:
        raise JobFailed("没有指定要增强的页码。")
    if min(wanted) < 1 or max(wanted) > total:
        raise JobFailed(f"页码必须在 1—{total} 之间，收到 {min(wanted)}—{max(wanted)}。")
    return wanted


def _parse_page_string(text: str) -> set[int]:
    result: set[int] = set()
    for part in text.replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part or "—" in part:
            begin, _, end = part.replace("—", "-").partition("-")
            try:
                start, stop = int(begin.strip()), int(end.strip())
            except ValueError as exc:
                raise JobFailed(f"页码区间看不懂：{part}（应写成 3-8 这种）") from exc
            if stop < start:
                raise JobFailed(f"页码区间写反了：{part}")
            if stop - start > 10_000:
                raise JobFailed(f"页码区间太大：{part}")
            result.update(range(start, stop + 1))
        else:
            try:
                result.add(int(part))
            except ValueError as exc:
                raise JobFailed(f"页码看不懂：{part}（应写成 5 或 3-8）") from exc
    return result



def _emit(emit: Callable[[dict], None] | None, **event: Any) -> None:
    if emit is None:
        return
    try:
        emit(event)
    except Exception:  # 事件通道异常不能影响主流程
        log.exception("发送事件失败：%s", event.get("t"))


def _same_path(a: Path, b: Path) -> bool:
    """判断是不是同一个文件：已存在就用 samefile（能认出硬链接/软链接），否则比规范路径。"""
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))


def _estimate_output_bytes(refs, output_scale=2) -> int:
    """粗估输出体积：2 倍边长后每像素约 0.5 字节（JPEG q100 的漫画页实测值），再加 16 MB 余量。"""
    pixels = 0
    for ref in refs:
        try:
            width, height = ref.size
        except (TypeError, ValueError):
            continue
        pixels += int(width) * int(height) * output_scale ** 2
    return int(pixels * 0.5) + 16 * 1024 * 1024


def _check_models(emit=None, cfg=None, cancel_check=None):
    verified = {}
    for entry in config.MODELS:
        if cancel_check is not None:
            cancel_check()
        name = entry["file"]
        if cfg is not None and name in config.ART_MODEL_FILES:
            if cfg.source_art or name != cfg.art_model:
                continue
        if cfg is not None and not cfg.text_enable and name in (config.TEXT_MODEL_FILE,config.DET_MODEL_FILE):
            continue
        target = paths.MODELS / name
        if not target.exists() and name == config.DET_MODEL_FILE:
            target = paths.DEPS / "rapidocr_onnxruntime" / "models" / name
            _emit(emit,t="log",message=f"检测模型使用 rapidocr 副本：{target}")
        if not target.is_file():
            raise JobFailed(f"模型文件不完整：{name}")
        actual = cache.file_sha256(target, cancel_check=cancel_check)
        if actual != entry["sha256"]:
            raise JobFailed(f"模型 SHA-256 校验失败：{name}，请恢复正确权重")
        verified[name] = actual
    return verified


def _describe_file(path: Path) -> str:
    try:
        stat = path.stat()
    except OSError:
        return ""
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime))
    return f"{stat.st_size / 1048576:.1f} MB，{stamp}"


def _write_container(book: Any, partial: Path) -> int:
    """把重新封装好的容器写到临时文件；磁盘满/没权限要翻成人话。"""
    try:
        return int(book.write_single_kfx(partial, before_write=lambda size: _require_output_space(partial.parent, size)))
    except OSError as exc:
        raise JobFailed(
            f"写不出输出文件（磁盘可能满了，或者这个目录没有写入权限）："
            f"{partial.parent}（{exc}）"
        ) from exc


def output_for(source: Path, output_path: Any = None, profile="kindle") -> Path:
    """输出路径：给目录就按 原名_增强.kfx 生成；给文件就按文件（缺 _增强 时补上）。"""
    if profile != "kindle":
        if profile not in paths.PROFILES:
            raise JobFailed(f"不支持的制作模式：{profile}")
        if output_path:
            target = Path(output_path)
            if target.is_dir() or not target.suffix:
                return paths.output_path_for(source, target, profile).resolve()
            if target.suffix.lower() != ".cbz":
                raise JobFailed("平板模式的输出文件必须以 .cbz 结尾")
            return target.resolve()
        return paths.output_path_for(source, paths.default_output_dir(source, profile), profile).resolve()
    if output_path:
        target = Path(output_path)
        if target.is_dir():
            if target.suffix.lower() == ".kfx":
                # 名字像文件、实际是目录：多半是用户把"输出文件"指到了一个同名文件夹上
                raise JobFailed(
                    f"输出位置是个目录，不是文件：{target}。"
                    "请删掉它，或者换一个名字不以 .kfx 结尾的目录。"
                )
            return paths.output_path_for(source, target).resolve()
        if target.suffix.lower() != ".kfx":
            target = target.with_name(target.stem + "_增强.kfx")
        return target.resolve()
    return paths.output_path_for(source, paths.default_output_dir(source)).resolve()


# ------------------------------------------------------------------ 主流程


def _cancel_source(cancel, spec):
    if cancel is not None:
        return cancel.is_set if hasattr(cancel, "is_set") else cancel
    for name in ("cancel_check", "should_cancel", "cancel_event"):
        candidate = spec.get(name)
        if candidate is not None:
            return candidate.is_set if hasattr(candidate, "is_set") else candidate
    return None


def _requested(cancel):
    if cancel is None:
        return False
    try:
        return bool(cancel())
    except Exception:
        log.exception("读取取消状态失败")
        return False


def _existing_parent(folder):
    current = Path(folder).resolve()
    while not current.exists() and current.parent != current:
        current = current.parent
    return current


def _volume_id(folder):
    return _existing_parent(folder).stat().st_dev


def _free_bytes(folder):
    try:
        return int(shutil.disk_usage(str(_existing_parent(folder))).free)
    except OSError:
        return None


def _available_ram_bytes() -> int | None:
    """Windows 可用物理内存；读不到时不以猜测阻断任务。"""
    if os.name != "nt":
        return None
    try:
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                       ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                       ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                       ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                       ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = _Status()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
    except Exception:  # noqa: BLE001 - 资源观测失败不能影响制作
        pass
    return None


def _wait_for_ram(check_cancel, emit=None) -> None:
    """低内存时在页边界等待，避免继续分配把整机拖进换页或驱动崩溃。"""
    minimum = int(config.MIN_AVAILABLE_RAM_BYTES)
    warned = False
    while True:
        check_cancel()
        available = _available_ram_bytes()
        if available is None or available >= minimum:
            return
        if not warned:
            _emit(emit, t="log", level="warning", text=(
                f"资源保护：可用内存仅 {available / 1024**3:.1f} GiB，"
                f"低于保留线 {minimum / 1024**3:.1f} GiB；将在页边界等待释放内存。"
            ))
            warned = True
        time.sleep(float(config.RAM_GUARD_POLL_SECONDS))


def _plan_space(output_dir, cache_dir, source_bytes, refs, emit=None, output_scale=2, staging=False):
    pixels = [int(ref.size[0]) * int(ref.size[1]) * output_scale ** 2 for ref in refs]
    output_estimate = int(source_bytes + _estimate_output_bytes(refs, output_scale)) * (2 if staging else 1)
    cache_estimate = int(sum(pixels) + max(pixels, default=0) + 1024 * 1024)
    output_free, cache_free = _free_bytes(output_dir), _free_bytes(cache_dir)
    try:
        same_volume = _volume_id(output_dir) == _volume_id(cache_dir)
    except OSError:
        same_volume = False
    if output_free is not None and output_free < output_estimate:
        _emit(emit, t="log", level="warning", text=f"输出盘磁盘剩余 {output_free / 1048576:.1f} MB，预计候选文件约需 {output_estimate / 1048576:.1f} MB；实际写入前会再次检查。")
    available_cache = output_free - output_estimate if same_volume and output_free is not None else cache_free
    cache_write = available_cache is None or available_cache >= cache_estimate
    if not cache_write:
        _emit(emit, t="log", level="warning", text="缓存盘空间预算不足，本次仅复用已有缓存，新页面不写缓存，优先保留输出空间。")
    return {"output_estimate_bytes": output_estimate, "cache_estimate_bytes": cache_estimate,
            "same_volume": same_volume, "output_free_bytes": output_free, "cache_free_bytes": cache_free,
            "cache_write": cache_write}


def _require_output_space(folder, size):
    free = _free_bytes(folder)
    if free is not None and free < size:
        raise JobFailed(f"输出空间不足：候选文件需要 {size:,} 字节，输出盘仅剩 {free:,} 字节。请清理输出盘或更换输出目录。")


@contextmanager
def _cache_access(page_cache, allow_write, emit, check_cancel):
    access = {"read": True, "write": bool(allow_write)}
    lock = None
    check_cancel()
    if allow_write:
        try:
            page_cache.ensure()
            lock = cache.CacheLock(page_cache.root)
            lock.acquire()
        except (OSError, cache.CacheUnavailable) as exc:
            if lock is not None:
                lock.release()
                lock = None
            access["write"] = False
            _emit(emit, t="log", level="warning", text=f"缓存不可写，已改为只读缓存，输出继续；新页面不保存缓存：{exc}")
        # 真正的 LockBusy 不属于缓存不可用，必须继续向外报告。
    try:
        yield access
    finally:
        if lock is not None:
            lock.release()


def _cache_mode(access):
    return "read-write" if access["write"] else ("read-only" if access["read"] else "disabled")


def run_job(
    input_path: Any = None,
    output_path: Any = None,
    pages: Any = None,
    force: bool = False,
    device: str = "auto",
    emit: Callable[[dict], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    inspect: bool = False,
    expect_pages: int | None = None,
    spec: dict | None = None,
    cfg: config.EnhanceConfig | None = None,
    encoding: str = "jpeg",
    profile: str = "kindle",
) -> dict:
    # 独立按输出路径加锁，覆盖打开、封装、发布、记录写入的完整生命周期。
    # 缓存锁只能阻止同一本书；不同源书仍可能写向同一个目标。
    effective = dict(input_path) if isinstance(input_path, dict) else (spec or {})
    if _requested(_cancel_source(cancel, effective)):
        raise JobCancelled("开始前收到取消请求")
    source_arg = effective.get("input", None if isinstance(input_path, dict) else input_path)
    output_arg = effective.get("output", None if isinstance(input_path, dict) and callable(output_path) else output_path)
    inspect_arg = bool(effective.get("inspect", inspect))
    forwarded = dict(input_path=input_path, output_path=output_path, pages=pages,
                     force=force, device=device, emit=emit, cancel=cancel,
                     inspect=inspect, expect_pages=expect_pages, spec=spec, cfg=cfg, encoding=encoding, profile=profile)
    # 无效输入和只读检查交给原流程报告，避免为它们创建写入锁目录。
    if inspect_arg or not source_arg:
        return _run_job(**forwarded)
    source = Path(source_arg).resolve()
    if not source.is_file() or not paths.is_supported_input(source):
        return _run_job(**forwarded)
    output = output_for(source, output_arg, effective.get("profile", profile))
    if _same_path(source, output):
        return _run_job(**forwarded)
    key = cache.bytes_sha256(os.path.normcase(str(output)).encode("utf-8"))
    with cache.CacheLock(paths.OUTPUT_LOCKS / key):
        return _run_job(**forwarded)


def _run_job(
    input_path: Any = None,
    output_path: Any = None,
    pages: Any = None,
    force: bool = False,
    device: str = "auto",
    emit: Callable[[dict], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    inspect: bool = False,
    expect_pages: int | None = None,
    spec: dict | None = None,
    cfg: config.EnhanceConfig | None = None,
    encoding: str = "jpeg",
    profile: str = "kindle",
) -> dict:
    # 兼容 run_job(spec_dict, emit) 的调用形式（worker.py 用的是这个）
    if isinstance(input_path, dict):
        spec = dict(input_path)
        input_path = None
        if emit is None and callable(output_path):
            emit = output_path
            output_path = None
    shared_engine: dict[str, Any] | None = None
    if spec:
        input_path = spec.get("input", input_path)
        output_path = spec.get("output", output_path)
        pages = spec.get("pages", pages)
        force = bool(spec.get("force", force))
        device = spec.get("device", device)
        encoding = spec.get("encoding", encoding)
        profile = spec.get("profile", profile)
        inspect = bool(spec.get("inspect", inspect))
        expect_pages = spec.get("expect_pages", expect_pages) or expect_pages
        cfg = spec.get("cfg", cfg) or cfg
        if isinstance(spec.get("shared_engine"), dict):
            shared_engine = spec["shared_engine"]
        if cancel is None:
            for key in ("cancel_check", "should_cancel", "cancel_event"):
                candidate = spec.get(key)
                if candidate is None:
                    continue
                if hasattr(candidate, "is_set"):
                    cancel = candidate.is_set
                elif callable(candidate):
                    cancel = candidate
                if cancel is not None:
                    break

    cancel = _cancel_source(cancel, {})
    if _requested(cancel):
        raise JobCancelled("开始前收到取消请求")
    if encoding not in ("jpeg", "lossless-small"):
        raise JobFailed(f"不支持的图片编码模式：{encoding}")
    if profile not in paths.PROFILES:
        raise JobFailed(f"不支持的制作模式：{profile}")
    if not input_path:
        raise JobFailed("没有指定输入文件。")
    source = Path(input_path).resolve()
    if not source.exists():
        raise JobFailed(f"输入文件不存在：{source}")
    if not source.is_file():
        raise JobFailed(f"输入应该是一个漫画文件，而不是文件夹：{source}")
    if not paths.is_supported_input(source):
        supported = " / ".join(paths.SUPPORTED_INPUT_SUFFIXES)
        raise JobFailed(f"不支持的输入格式：{source.name}（支持 {supported}）")
    if profile == "kindle" and source.suffix.lower() != ".kfx":
        raise JobFailed(
            f"Kindle KFX 兼容模式仅支持 .kfx 原书回写；{source.name} 请选择平板 CBZ 制作模式。"
        )

    output = output_for(source, output_path, profile)
    if _same_path(source, output):
        raise JobFailed(f"输出路径与原文件相同，请换个文件名：{output}")
    if output.exists() and not force and not inspect:
        raise OutputExists(f"输出已存在：{output.name}（{_describe_file(output)}）；确认覆盖后才能继续。")

    user_cfg = cfg is not None
    is_tablet = profile != "kindle"
    if is_tablet and not user_cfg:
        cfg = config.tablet_enhance_config(device=device)
    else:
        cfg = cfg or config.EnhanceConfig(device=device)
        if is_tablet:
            cfg = dataclass_replace(cfg, output_scale=4, fp16=False)
    started = time.monotonic()

    def cancelled() -> bool:
        return _requested(cancel)

    def check_cancel():
        if cancelled():
            raise JobCancelled("收到取消请求，任务已停止")

    # ---------------- 0.00–0.02 打开解析
    _emit(emit, t="stage", name="打开解析", detail=source.name)
    _emit(emit, t="progress", value=0.005)
    check_cancel()
    source_sha = cache.file_sha256(source, cancel_check=check_cancel)
    if is_tablet:
        from . import tablet
        book = tablet.TabletBook(source, output, profile, _require_output_space)
    else:
        book = kfxio.KfxBook(source)
    info = book.open(regenerate_identity=not inspect, enhancement=True, text_enable=cfg.text_enable, cancel_check=check_cancel)
    total = book.page_count()
    if expect_pages and int(expect_pages) != total:
        # 界面上的页数是预检时读到的；文件被换掉/选错时这里必须拦住，
        # 否则会拿旧页数去核校验，最后报一个莫名其妙的错。
        book.close()
        raise JobFailed(
            f"页数和预检时不一样（预检 {int(expect_pages)} 页，现在 {total} 页）："
            "可能选错了文件，或者文件在处理前被换掉了。"
        )
    try:
        wanted = parse_pages(pages, total)
        for position in wanted:
            size = book.pages()[position - 1].size
            imageutils.check_output_size(size, cfg.output_scale)
            if profile == "tablet-q90":
                tablet.check_webp_size(max(size) * cfg.output_scale, page=position)
    except Exception:
        book.close()
        raise
    wanted_set = set(wanted)
    _emit(emit, t="progress", value=0.02, pages=total)
    _emit(
        emit,
        t="log",
        level="info",
        text=f"输入：{source.name}（{source.stat().st_size / 1048576:.2f} MB）"
        f"；书名：{info.title or '（未知）'}；正文 {total} 页；本次增强 {len(wanted)} 页",
    )
    if inspect:
        state = {
            "ok": True,
            "inspect": True,
            "input": str(source),
            "title": info.title,
            "authors": info.authors,
            "pages": total,
            "output": str(output),
            "output_exists": output.exists(),
            "output_state": _describe_file(output) if output.exists() else "",
        }
        book.close()
        return state

    # ---------------- 0.02–0.05 预检
    _emit(emit, t="stage", name="预检", detail=f"{total} 页")
    _emit(emit, t="progress", value=0.03, pages=total)
    try:
        verified_models = _check_models(emit, cfg, cancel_check=check_cancel)
    except Exception:
        book.close()
        raise
    recipe = cache.recipe(cfg)
    page_cache = cache.PageCache(source_sha, recipe)
    partial = output.with_name(f".kfx-{uuid.uuid4().hex}.partial" + (".cbz" if is_tablet else ".kfx"))
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        book.close()
        raise JobFailed(f"无法创建输出目录（{exc}）。请换一个可写的输出位置。") from exc
    space_args = {"output_scale": cfg.output_scale, "staging": True} if is_tablet else {}
    space_plan = _plan_space(output.parent, page_cache.root, source.stat().st_size,
                             [book.pages()[i - 1] for i in wanted], emit, **space_args)
    _emit(emit, t="progress", value=0.05, pages=total)

    enhancer = None
    images: dict[str, dict] = {}
    thumbs: dict[str, dict] = {}
    records: list[dict] = []
    enhanced = 0
    reused = 0
    total_regions = 0
    total_candidates = 0

    nav_before: dict = {}
    thumb_uses: dict[str, int] = {}
    engine: dict[str, Any] = {"enhancer": None, "device": ""}
    encoder_pool = None
    detect_pool = None
    prefetched: dict[str, Any] = {"index": None, "future": None}
    pending_queue: deque = deque()
    cache_write_lock = threading.Lock()

    def discard_pending() -> None:
        while pending_queue:
            item = pending_queue.popleft()
            future = item[-1]
            outcome_item = item[3]
            if future is not None:
                future.cancel()
                try:
                    future.result(timeout=0.5)
                except Exception:
                    pass
            img_obj = outcome_item.get("image") if isinstance(outcome_item, dict) else None
            if img_obj is not None:
                try:
                    img_obj.close()
                except Exception:
                    pass

    def discard_prefetch() -> None:
        future = prefetched["future"]
        prefetched["index"] = None
        prefetched["future"] = None
        if future is None:
            return
        try:
            item = future.result()
            if item is not None and item[0] is not None:
                item[0].close()
        except Exception:
            pass
    try:
        with _cache_access(page_cache, space_plan["cache_write"], emit, check_cancel) as cache_access:
            if cancelled():
                raise JobCancelled("开始前收到取消请求")
            for page in book.pages():
                check_cancel()
                if page.thumbnail_fid is not None:
                    key = str(page.thumbnail_fid)
                    thumb_uses[key] = thumb_uses.get(key, 0) + 1
            nav_before = book.navigation_snapshot()
            untouched: dict[str, dict] = {}
            for position, page in enumerate(book.pages(), 1):
                check_cancel()
                if position in wanted_set:
                    continue
                untouched[str(page.fid)] = {
                    "page": position,
                    "sha256": cache.bytes_sha256(book.page_bytes(page)),
                    "symbol": str(page.symbol),
                }
            _emit(
                emit,
                t="log",
                level="info",
                text=("平板 CBZ 将核对完整页序、图片和阅读方向元数据；KFX 交互目录不写入 CBZ。" if is_tablet else
                      f"结构指纹：{nav_before['count']} 个片段，目录/版式/阅读方向将逐一比对（{nav_before['digest'][:16]}…）"),
            )
            if untouched:
                _emit(
                    emit,
                    t="log",
                    level="info",
                    text=f"另外 {len(untouched)} 页保持原样，发布前会逐字节核对没被改动。",
                )

            # ---------------- 0.05–0.90 逐页增强
            _emit(emit, t="stage", name="增强页面", detail=f"0/{len(wanted)}")
            measured_seconds = 0.0
            measured_pages = 0
            failed_pages: list[int] = []
            failure_reasons: list[str] = []

            def build_engine() -> Any:
                """建一次引擎：跨书批处理时优先复用已加载模型；显卡建不起来退回 CPU。"""
                from .enhance import Enhancer  # 延迟导入：预检/取消路径不加载 torch

                log_fn = lambda text: _emit(emit, t="log", level="info", text=text)  # noqa: E731
                cfg_sig = cfg.signature()
                if shared_engine is not None and shared_engine.get("enhancer") is not None:
                    if shared_engine.get("signature") == cfg_sig:
                        reused_enh = shared_engine["enhancer"]
                        if hasattr(reused_enh, "_log"):
                            reused_enh._log = log_fn
                        if hasattr(reused_enh, "_cancel"):
                            reused_enh._cancel = check_cancel
                        engine["device"] = str(shared_engine.get("device") or "")
                        _emit(emit, t="log", level="info", text="批量模式：复用已加载的增强模型（免重复初始化）")
                        return reused_enh
                    try:
                        shared_engine["enhancer"].close()
                    except Exception:
                        log.exception("释放旧共享模型失败")
                    shared_engine.update(enhancer=None, device="", signature=None)

                _emit(emit, t="stage", name="加载模型", detail="画面 + 文字 + 检测")
                try:
                    built = Enhancer(cfg, log=log_fn, cancel=check_cancel)
                except Exception as exc:  # noqa: BLE001 — 只有看着像显卡问题才降级
                    if isinstance(exc, JobCancelled) or not _device_trouble(exc) or cfg.device != "auto":
                        raise
                    log.warning("显卡建不起来（%s），改用 CPU。", exc)
                    _emit(emit, t="log", level="warning", text=f"显卡用不了，改用 CPU 跑：{exc}")
                    built = Enhancer(dataclass_replace(cfg, device="cpu"), log=log_fn, cancel=check_cancel)
                    cfg_sig = dataclass_replace(cfg, device="cpu").signature()
                resolved = getattr(built, "device", "")
                engine["device"] = str(resolved() if callable(resolved) else resolved) if resolved else ""
                if shared_engine is not None:
                    shared_engine["enhancer"] = built
                    shared_engine["device"] = engine["device"]
                    shared_engine["signature"] = cfg_sig
                return built

            def schedule_prefetch(next_index: int) -> None:
                nonlocal detect_pool
                if (
                    prefetched["future"] is not None
                    or not cfg.text_enable
                    or engine["enhancer"] is None
                    or engine.get("device") != "cuda"
                    or not hasattr(engine["enhancer"], "detect_candidates")
                ):
                    return
                available = _available_ram_bytes()
                if available is not None and available < config.MIN_AVAILABLE_RAM_BYTES + 256 * 1024 * 1024:
                    return
                next_ref = book.pages()[next_index - 1]
                next_raw = book.page_bytes(next_ref)
                next_key = cache.page_key(recipe, cache.bytes_sha256(next_raw))
                if cache_access["read"] and page_cache.png_path(next_key).is_file():
                    return
                enh = engine["enhancer"]
                if detect_pool is None:
                    detect_pool = ThreadPoolExecutor(max_workers=1)

                def _worker(raw_bytes: bytes, active_enh: Any):
                    img = kfxio._decode_image(raw_bytes)
                    try:
                        cands, det_s = active_enh.detect_candidates(img)
                    except Exception:
                        img.close()
                        raise
                    return img, (cands, det_s)

                prefetched["index"] = next_index
                prefetched["future"] = detect_pool.submit(_worker, next_raw, enh)

            def store_page_cache(
                raw_key: str,
                picture: Any,
                areas: list[list[int]],
                is_mono: bool,
                boxes: int,
                spent_page: float,
            ) -> bytes | None:
                if not cache_access["write"]:
                    return None
                png_bytes = None
                try:
                    png_bytes = _to_png(picture)
                    check_cancel()
                    with cache_write_lock:
                        if not cache_access["write"]:
                            return png_bytes
                        free_cache = _free_bytes(page_cache.root)
                        output_reserve = space_plan["output_estimate_bytes"] if space_plan["same_volume"] else 0
                        if free_cache is not None and free_cache < len(png_bytes) + 1024 * 1024 + output_reserve:
                            cache_access["write"] = False
                            _emit(emit, t="log", level="warning", text="运行期间缓存空间收紧，已停止写缓存，优先保留输出所需空间。")
                        else:
                            page_cache.store(
                                key=raw_key,
                                png_bytes=png_bytes,
                                size=picture.size,
                                regions=areas,
                                mono=is_mono,
                                text_boxes=boxes,
                                seconds=spent_page,
                            )
                except OSError as exc:  # 缓存只是加速手段，写不进去也要照常出成品
                    with cache_write_lock:
                        cache_access["write"] = False
                    log.warning("缓存写不进去，这次照样出成品：%s", exc)
                    _emit(emit, t="log", level="warning", text=f"缓存写入失败，后续不再写缓存，输出继续：{exc}")
                return png_bytes

            def compute_page(
                reference: Any,
                raw_key: str,
                started_at: float,
                next_index: int | None = None,
                defer_cache: bool = False,
            ) -> dict[str, Any]:
                """算一页：缓存优先，没命中才加载模型推理；返回统一的结果字典。"""
                expected_size = tuple(max(1, round(side * cfg.output_scale)) for side in reference.size)
                check_cancel()
                try:
                    hit = page_cache.lookup(raw_key, expected_size=expected_size) if cache_access["read"] else None
                except OSError as exc:
                    cache_access.update(read=False, write=False)
                    hit = None
                    _emit(emit, t="log", level="warning", text=f"缓存无法读取，本次停用缓存，输出继续：{exc}")
                check_cancel()
                if hit is not None:
                    if prefetched["index"] == reference.index:
                        discard_prefetch()
                    picture = getattr(hit, "image", None)
                    if picture is None:  # 兼容只提供 PNG 字节的替代缓存实现
                        picture = kfxio._decode_image(hit.png_bytes)
                    return {
                        "image": picture,
                        "regions": hit.regions,
                        "mono": hit.mono,
                        "text_boxes": hit.text_boxes,
                        "seconds": 0.0,
                        "cached": True,
                        "prepared_png": hit.png_bytes if profile in ("tablet-balanced", "tablet-png") else None,
                        "defer_cache": False,
                        "cache_key": raw_key,
                    }
                if engine["enhancer"] is None:
                    engine["enhancer"] = build_engine()
                source_image = None
                precomputed = None
                if prefetched["index"] == reference.index and prefetched["future"] is not None:
                    future = prefetched["future"]
                    prefetched["index"] = None
                    prefetched["future"] = None
                    try:
                        source_image, precomputed = future.result()
                    except Exception:
                        source_image = None
                        precomputed = None
                elif prefetched["future"] is not None:
                    discard_prefetch()
                if source_image is None:
                    source_image = book.page_image(reference)
                if next_index is not None:
                    schedule_prefetch(next_index)
                inference_start = time.monotonic()
                if precomputed is not None:
                    result = engine["enhancer"].enhance(source_image, precomputed_candidates=precomputed)
                else:
                    result = engine["enhancer"].enhance(source_image)
                inference_seconds = round(time.monotonic() - inference_start, 3)
                del source_image
                picture = result.image
                if picture.size != expected_size:
                    picture.close()
                    raise JobFailed(f"增强图片尺寸与目标不符：期望 {expected_size}")
                areas = [list(map(int, box)) for box in result.regions]
                is_mono = bool(getattr(result, "mono", False))
                boxes = int(getattr(result, "text_boxes", len(areas)))
                spent_page = round(time.monotonic() - started_at, 2)
                png_bytes = None
                if not defer_cache:
                    png_bytes = store_page_cache(raw_key, picture, areas, is_mono, boxes, spent_page)
                check_cancel()
                return {
                    "image": picture,
                    "regions": areas,
                    "mono": is_mono,
                    "text_boxes": boxes,
                    "seconds": spent_page,
                    "cached": False,
                    "prepared_png": png_bytes if profile in ("tablet-balanced", "tablet-png") else None,
                    "defer_cache": defer_cache and cache_access["write"],
                    "cache_key": raw_key,
                    "inference_seconds": inference_seconds,
                    "stage_seconds": {key: round(value, 3) for key, value in getattr(result, "timings", {}).items()},
                    "inference_details": dict(getattr(result, "notes", {})),
                }

            can_parallel_encode = is_tablet and hasattr(book, "prepare_page_image")
            max_encode_workers = min(4, max(2, (os.cpu_count() or 4) // 2)) if can_parallel_encode else 1

            def encode_bg(ref, outcome):
                start = time.monotonic()
                png_bytes = outcome["prepared_png"]
                if outcome.get("defer_cache"):
                    cached_png = store_page_cache(
                        outcome["cache_key"],
                        outcome["image"],
                        outcome["regions"],
                        outcome["mono"],
                        outcome["text_boxes"],
                        outcome["seconds"],
                    )
                    if profile in ("tablet-balanced", "tablet-png") and cached_png is not None:
                        png_bytes = cached_png
                if can_parallel_encode:
                    encoded = book.prepare_page_image(outcome["image"], prepared_png=png_bytes)
                    return "encoded", encoded, round(time.monotonic() - start, 2)
                options = {"encoding": encoding, "mono": outcome["mono"]}
                if png_bytes is not None:
                    options["prepared_png"] = png_bytes
                written = book.set_page_image(ref, outcome["image"], **options)
                return "written", written, round(time.monotonic() - start, 2)

            def finish(done, index, ref, outcome, page_started, future):
                nonlocal reused, enhanced, total_regions, total_candidates, measured_seconds, measured_pages
                nonlocal previous_finish
                image = outcome["image"]
                regions = outcome["regions"]
                mono = outcome["mono"]
                text_boxes = outcome["text_boxes"]
                seconds = outcome["seconds"]
                cached = outcome["cached"]
                if cached:
                    reused += 1

                kind, payload, encode_seconds = future.result() if future else encode_bg(ref, outcome)
                if kind == "encoded":
                    written = book.set_page_image(ref, image, encoding=encoding, mono=mono, encoded=payload)
                else:
                    written = payload
                thumb = None
                thumb_key = str(ref.thumbnail_fid) if ref.thumbnail_fid is not None else ""
                if thumb_key and thumb_uses.get(thumb_key, 0) > 1 and thumb_key in thumbs:
                    # 多页共用一张缩略图：只按第一页刷一次，后面几页只登记，不覆盖
                    log.warning("缩略图资源 %s 被 %s 页共用，只刷新一次。", thumb_key, thumb_uses[thumb_key])
                    thumbs[thumb_key]["page_fids"].append(str(ref.fid))
                else:
                    thumb = book.sync_thumbnail(ref, image)
                    if thumb is not None:
                        thumb["page_fids"] = [str(ref.fid)]
                        thumbs[thumb_key] = thumb
                try:
                    image.close()
                except Exception:
                    pass
                images[str(ref.fid)] = written
                enhanced += 1
                total_regions += len(regions)
                total_candidates += text_boxes
                record = {
                    "page": index,
                    "resource": str(ref.fid),
                    "source_size": list(ref.size),
                    "output_size": written["size"],
                    "jpeg_bytes": written["bytes"] if written.get("format", "jpeg") == "jpeg" else 0,
                    "image_bytes": written["bytes"],
                    "image_format": written.get("format", "jpeg"),
                    "reference_jpeg_bytes": written.get("reference_jpeg_bytes", written["bytes"]),
                    "encoding_bytes_saved": written.get("bytes_saved", 0),
                    "text_regions": len(regions),
                    "text_candidates": text_boxes,
                    "cached": cached,
                    "enhance_seconds": seconds,
                    "encode_seconds": encode_seconds,
                }
                if thumb is not None:
                    record["thumbnail"] = {"resource": thumb["resource"], "size": thumb["size"]}
                if not cached:
                    record["inference_seconds"] = outcome["inference_seconds"]
                    record["stage_seconds"] = outcome["stage_seconds"]
                    record["inference_details"] = outcome["inference_details"]
                records.append(record)
                finished_at = time.monotonic()
                spent = round(finished_at - page_started, 2)
                if not cached:
                    measured_seconds += finished_at - max(previous_finish, page_started)
                    measured_pages += 1
                previous_finish = finished_at
                # 剩余时间只按「真算过的页」估，缓存命中的 0.0s 会把平均值拉低到没意义
                eta = round(measured_seconds / measured_pages * (len(wanted) - done), 1) if measured_pages else 0.0
                _emit(
                    emit,
                    t="page",
                    index=index,
                    pages=total,
                    done=done,
                    size=written["size"],
                    regions=len(regions),
                    cached=cached,
                    seconds=spent,
                    eta=eta,
                )
                _emit(emit, t="progress", value=0.05 + 0.85 * done / len(wanted), page=index, pages=total)

            previous_finish = time.monotonic()
            for done, index in enumerate(wanted, 1):
                if cancelled():
                    raise JobCancelled(f"第 {index} 页前收到取消请求")
                ref = book.pages()[index - 1]
                while pending_queue and pending_queue[0][-1].done():
                    finish(*pending_queue.popleft())
                if pending_queue:
                    available = _available_ram_bytes()
                    next_pixels = ref.size[0] * ref.size[1] * cfg.output_scale ** 2
                    while pending_queue and (
                        len(pending_queue) >= max_encode_workers
                        or available is None
                        or available < config.MIN_AVAILABLE_RAM_BYTES + (len(pending_queue) + 1) * 32 * next_pixels
                    ):
                        finish(*pending_queue.popleft())
                        available = _available_ram_bytes()
                _wait_for_ram(check_cancel, emit)
                raw_sha = cache.bytes_sha256(book.page_bytes(ref))
                key = cache.page_key(recipe, raw_sha)
                page_started = time.monotonic()
                outcome: dict[str, Any] | None = None
                failure: Exception | None = None
                next_index = wanted[done] if done < len(wanted) else None
                use_async_cache = bool(is_tablet)
                try:
                    outcome = compute_page(ref, key, page_started, next_index=next_index, defer_cache=use_async_cache)
                except JobCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001 — 单页失败不该毁掉整本
                    if cfg.device == "cuda" and _device_trouble(exc):
                        raise JobFailed(f"强制 CUDA 模式失败：{exc}") from exc
                    if _device_trouble(exc) and engine["device"] == "cuda":
                        log.warning("第 %s 页显卡出错（%s），改用 CPU 重算这一页。", index, exc)
                        _emit(
                            emit,
                            t="log",
                            level="warning",
                            text=f"第 {index} 页显卡出错，改用 CPU 重算这一页：{exc}",
                        )
                        discard_prefetch()
                        if engine["enhancer"] is not None:
                            engine["enhancer"].close()
                        from .enhance import Enhancer

                        try:
                            cpu_cfg = dataclass_replace(cfg, device="cpu")
                            engine["enhancer"] = Enhancer(cpu_cfg, log=lambda text: _emit(emit,t="log",level="info",text=text),cancel=check_cancel)
                            engine["device"] = "cpu"
                            if shared_engine is not None:
                                shared_engine.update(enhancer=engine["enhancer"], device="cpu", signature=cpu_cfg.signature())
                            outcome = compute_page(ref, key, page_started, defer_cache=use_async_cache)
                        except JobCancelled:
                            raise
                        except Exception as second:
                            failure = second
                    else:
                        failure = exc
                if outcome is None:
                    while pending_queue:
                        finish(*pending_queue.popleft())
                    reason = f"{type(failure).__name__}: {failure}" if failure else "未知错误"
                    log.warning("第 %s 页没增强成功，保留原图：%s", index, reason)
                    _emit(
                        emit,
                        t="log",
                        level="warning",
                        text=f"第 {index} 页没增强成功，保留原图继续下一张：{reason}",
                    )
                    untouched[str(ref.fid)] = {
                        "page": index,
                        "sha256": raw_sha,
                        "symbol": str(ref.symbol),
                    }
                    failed_pages.append(index)
                    failure_reasons.append(reason)
                    records.append(
                        {
                            "page": index,
                            "resource": str(ref.fid),
                            "source_size": list(ref.size),
                            "failed": True,
                            "reason": reason,
                        }
                    )
                    eta_failed = (
                        round(measured_seconds / measured_pages * (len(wanted) - done), 1)
                        if measured_pages
                        else 0.0
                    )
                    _emit(
                        emit,
                        t="page",
                        index=index,
                        pages=total,
                        done=done,
                        size=list(ref.size),
                        regions=0,
                        cached=False,
                        seconds=0.0,
                        failed=True,
                        eta=eta_failed,
                    )
                    _emit(emit, t="progress", value=0.05 + 0.85 * done / len(wanted), page=index, pages=total)
                    continue
                image = outcome["image"]
                available = _available_ram_bytes() if is_tablet else None
                headroom = config.MIN_AVAILABLE_RAM_BYTES + (len(pending_queue) + 1) * 32 * image.width * image.height
                args = (done, index, ref, outcome, page_started)
                if is_tablet and available is not None and available > headroom:
                    if encoder_pool is None:
                        encoder_pool = ThreadPoolExecutor(max_workers=max_encode_workers)
                    pending_queue.append((*args, encoder_pool.submit(encode_bg, ref, outcome)))
                else:
                    while pending_queue:
                        finish(*pending_queue.popleft())
                    finish(*args, None)
                del args, outcome, image
            while pending_queue:
                finish(*pending_queue.popleft())

            # ---------------- 0.90–0.96 重新封装
            if failed_pages and len(failed_pages) == len(wanted):
                # 一页都没算成，多半是模型/驱动/显存整体不可用：别把「原书复制一遍」冒充成品
                raise JobFailed(
                    "所有页面都没能增强成功，没有生成输出。最后一处错误："
                    + (failure_reasons[-1] if failure_reasons else "未知错误")
                )
            if cancelled():
                raise JobCancelled("封装前收到取消请求")
            _emit(emit, t="stage", name="重新封装", detail="写入 KFX 容器")
            _emit(emit, t="progress", value=0.90, pages=total)
            if cache.file_sha256(source, cancel_check=check_cancel) != source_sha:
                raise JobFailed("处理期间原文件发生变化，已停止发布（原文件未被修改）。")
            written_bytes = _write_container(book, partial)
            _emit(
                emit,
                t="log",
                level="info",
                text=f"容器已写出：{written_bytes / 1048576:.1f} MB，开始重新解析校验",
            )

            # ---------------- 0.96–1.00 校验与发布
            _emit(emit, t="stage", name="校验并发布", detail="重新解析候选文件")
            _emit(emit, t="progress", value=0.96, pages=total)
            if is_tablet:
                checks = tablet.verify(partial, book.manifest, book.metadata, source_sha, source, check_cancel)
            else:
                checks = kfxio.verify(
                    candidate=partial,
                    expected={
                        "pages": [page.name for page in book.pages()],
                        "images": images,
                        "thumbs": thumbs,
                        "untouched": untouched,
                        "asin": book.identity.get("asin", ""),
                    },
                    nav_before=nav_before,
                    source_sha256=source_sha,
                    source_path=source,
                    cancel_check=check_cancel,
                )
            _emit(emit, t="progress", value=0.99, pages=total)
            if cancelled():
                raise JobCancelled("发布前收到取消请求")
            try:
                if force:
                    os.replace(partial, output)
                elif os.name == "nt":
                    # Windows rename 原子地拒绝已有目标；不能只先 exists() 再 replace()。
                    os.rename(partial, output)
                else:  # 非 Windows 测试环境：硬链接也是原子的“不覆盖”发布。
                    os.link(partial, output)
                    partial.unlink()
            except FileExistsError as exc:
                raise OutputExists(f"处理期间输出已被创建，未覆盖：{output.name}；确认替换后再试。") from exc
            except OSError as exc:
                raise JobFailed(f"无法写入输出文件（可能被其他程序占用）：{output.name}（{exc}）") from exc
            if partial.exists():  # os.replace 后不应存在
                try:
                    partial.unlink()
                except OSError as exc:  # 已经发布成功，残留文件只记日志，不能报失败
                    log.warning("发布后清理临时文件失败 %s：%s", partial, exc)
    except JobCancelled:
        _cleanup(partial)
        _emit(emit, t="log", level="warning", text="已取消；可用缓存保留，未缓存的新页面下次需要重新计算。")
        raise
    except Exception:
        _cleanup(partial)
        raise
    finally:
        discard_prefetch()
        discard_pending()
        if detect_pool is not None:
            detect_pool.shutdown(wait=True)
        if encoder_pool is not None:
            encoder_pool.shutdown(wait=True)
        if engine.get("enhancer") is not None:
            is_shared = shared_engine is not None and engine["enhancer"] is shared_engine.get("enhancer")
            if is_shared:
                if hasattr(engine["enhancer"], "_cancel"):
                    engine["enhancer"]._cancel = None
            else:
                try:
                    engine["enhancer"].close()
                except Exception:
                    log.exception("释放模型失败")
        try:
            book.close()
        except Exception:
            log.exception("释放书籍对象失败")
        if cancel is not None and partial.exists():
            _cleanup(partial)

    elapsed = round(time.monotonic() - started, 2)
    image_formats = {}
    for row in records:
        if row.get("image_format"):
            fmt = row["image_format"]
            image_formats[fmt] = image_formats.get(fmt, 0) + 1
    encoding_bytes_saved = sum(row.get("encoding_bytes_saved", 0) for row in records)
    compatibility_notes = []
    if image_formats.get("png") and not is_tablet:
        compatibility_notes.append("PNG 正文属于实验编码；部分漫画版式会被 kfxlib 标记为 unexpected PNG，尚未进行 Kindle 实机验收。")
        _emit(emit, t="log", level="warning", text=compatibility_notes[0])
    output_sha = cache.file_sha256(output)
    record = {
        "tool": config.APP_NAME,
        "app_version": config.APP_VERSION,
        "pipeline_version": config.PIPELINE_VERSION,
        "profile": profile,
        "cache_mode": _cache_mode(cache_access),
        "space_plan": space_plan,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(source),
        "source_sha256": source_sha,
        "source_bytes": source.stat().st_size,
        "output": str(output),
        "output_sha256": output_sha,
        "output_bytes": output.stat().st_size,
        "title": info.title,
        "authors": info.authors,
        "identity": book.identity,
        "pages": total,
        "enhanced_pages": enhanced,
        "cached_pages": reused,
        "text_regions": total_regions,
        "text_candidates": total_candidates,
        "device": engine.get("device") or cfg.device,
        "recipe": recipe,
        "verified_models": verified_models,
        "encode": cache.encode_profile(encoding, profile) if is_tablet else cache.encode_profile(encoding),
        "tablet_manifest": book.manifest if is_tablet else [],
        "tablet_metadata": book.metadata if is_tablet else {},
        "image_formats": image_formats,
        "encoding_bytes_saved": encoding_bytes_saved,
        "compatibility_notes": compatibility_notes,
        "checks": checks,
        "elapsed_seconds": elapsed,
        "failed_pages": failed_pages,
        "slowest_inference_pages": [
            row["page"] for row in sorted(
                (row for row in records if "inference_seconds" in row),
                key=lambda row: row["inference_seconds"], reverse=True,
            )[:10]
        ],
        "records": records,
        "notes": "结构可重新解析并通过逐项比对；尚未在 Kindle 实机验收。",
    }
    record_path = output.with_name(output.stem + ".增强记录.json")
    try:
        cache.write_json_atomic(record_path, record)
    except OSError as exc:
        log.warning("写增强记录失败：%s", exc)
        record_path = None
    _emit(emit, t="progress", value=1.0, pages=total)
    _emit(
        emit,
        t="result",
        ok=True,
        output=str(output),
        bytes=record["output_bytes"],
        pages=total,
        enhanced_pages=enhanced,
        cached_pages=reused,
        text_regions=total_regions,
        elapsed=elapsed,
        seconds=elapsed,
        record=str(record_path) if record_path else "",
        checks=checks,
        failed_pages=failed_pages,
        image_formats=image_formats,
        encoding_bytes_saved=encoding_bytes_saved,
        compatibility_notes=compatibility_notes,
    )
    return {
        "ok": True,
        "image_formats": image_formats,
        "encoding_bytes_saved": encoding_bytes_saved,
        "compatibility_notes": compatibility_notes,
        "cache_mode": _cache_mode(cache_access),
        "space_plan": space_plan,
        "output": str(output),
        "bytes": record["output_bytes"],
        "seconds": elapsed,
        "pages": total,
        "enhanced_pages": enhanced,
        "cached_pages": reused,
        "text_regions": total_regions,
        "checks": checks,
        "record": str(record_path) if record_path else "",
        "records": records,
        "failed_pages": failed_pages,
        "notes": "页面失败会保留原图，不影响其他页与发布。" if failed_pages else "",
    }


def _to_png(image) -> bytes:
    return imageutils.fast_png(image)


def _cleanup(partial: Path) -> None:
    try:
        if partial.exists():
            partial.unlink()
    except OSError as exc:
        log.warning("删除临时文件失败 %s：%s", partial, exc)

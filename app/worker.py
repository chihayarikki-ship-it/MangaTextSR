# -*- coding: utf-8 -*-
"""工作进程：真正跑推理的子进程。

启动顺序（契约第 4 节）：

1. 保存一份 stdout 原始管道的副本（`os.dup(1)`）；
2. 把 fd 1 重定向到 `data\\logs\\<时间>-<书名>.log`，于是所有 `print` / 库输出都进日志文件；
3. 之后只用那份副本写 `#EVT# {json}` 事件行，GUI 在 stdout 上读到的就只剩事件；
4. 起读 stdin 的线程，收到 `CANCEL` 就置位取消事件（pipeline 在页边界检查）。

退出码：0 成功 / 2 取消 / 3 校验失败 / 1 其它异常。
"""
from __future__ import annotations

import argparse
import faulthandler
import io
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent

for _entry in (str(ROOT), str(ROOT / "runtime")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from app import ipc, paths  # noqa: E402

# ---------------------------------------------------------------- 退出码

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CANCELLED = 2
EXIT_INVALID = 3

# ---------------------------------------------------------------- 全局状态

_PIPE_FD: int | None = None
_PIPE_LOCK = threading.Lock()
_SEEN_TYPES: set[str] = set()
_CANCEL = threading.Event()
_START = time.monotonic()
_LOG_PATH: Path | None = None
_STDIN_MAX_PENDING = 64 * 1024
_STDIN_POLL_SECONDS = 0.05


def _lower_process_priority() -> None:
    """把耗时推理降到低于正常优先级，避免把桌面和驱动调度饿死。"""
    if os.name != "nt":
        return
    try:
        import ctypes

        below_normal = 0x00004000
        ok = ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), below_normal)
        if not ok:
            raise ctypes.WinError()
        log_line("资源保护：工作进程已设为低于正常优先级")
    except Exception as exc:  # noqa: BLE001 - 优先级保护失败不阻断任务
        log_line(f"资源保护：无法调整进程优先级（继续运行）：{exc}")


# ---------------------------------------------------------------- 事件发送


def emit(event: Mapping[str, Any]) -> None:
    """把事件写到原始 stdout 管道（一行一条）。任何异常都不许冒泡。"""
    kind = str(event.get("t") or "")
    with _PIPE_LOCK:
        if kind:
            _SEEN_TYPES.add(kind)
        data = ipc.encode_line(event)
        fd = _PIPE_FD
        try:
            if fd is not None:
                os.write(fd, data)
            else:  # 管道副本没拿到：退回 fd 1（此时已指向日志文件）
                os.write(1, data)
        except (OSError, ValueError):
            # 管道断掉说明 GUI 没了，任务继续跑也没意义，但也不许在这里抛。
            pass


def log_line(text: str) -> None:
    """写一行到日志文件（stdout 已重定向），同时发一条 log 事件。"""
    stamp = time.strftime("%H:%M:%S")
    try:
        print(f"[{stamp}] {text}", flush=True)
    except (OSError, ValueError):
        pass
    emit({"t": "log", "level": "info", "text": text})


# ---------------------------------------------------------------- 流重定向


def _setup_streams(title: str) -> Path | None:
    """fd1 → 日志文件；留下原始管道副本。返回日志文件路径。"""
    global _PIPE_FD, _LOG_PATH

    try:
        _PIPE_FD = os.dup(1)
    except OSError:
        _PIPE_FD = None

    log_path: Path | None = None
    target_dir = ipc.log_dir()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        import tempfile

        target_dir = Path(tempfile.gettempdir())

    try:  # 每个任务一个日志文件，攒多了就只留最近 40 个
        from app import paths

        paths.prune_logs(keep=40, folder=target_dir)
    except Exception:  # noqa: BLE001 - 清理失败不影响跑任务
        pass

    try:
        log_path = target_dir / ipc.log_file_name(title)
        fd = os.open(
            str(log_path),
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0),
            0o644,
        )
        os.dup2(fd, 1)
        os.close(fd)
        dup = os.dup(1)
        sys.stdout = io.TextIOWrapper(
            os.fdopen(dup, "wb"), encoding="utf-8", errors="replace", newline="", line_buffering=True
        )
    except OSError:
        log_path = None

    _LOG_PATH = log_path
    return log_path


def _install_excepthook() -> None:
    def _hook(exc_type, exc, tb) -> None:  # noqa: ANN001
        if issubclass(exc_type, KeyboardInterrupt):
            return
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            print(text, flush=True)
        except (OSError, ValueError):
            pass
        emit({"t": "error", "message": f"{exc_type.__name__}: {exc}", "detail": text})

    sys.excepthook = _hook


def _install_watchdog() -> None:
    """调试用：KFX_WORKER_WATCHDOG=<秒> 时，超时把各线程栈打到 stderr 并退出。

    生产默认不开；排“卡住但不出事件”的问题时用它拿到确切的阻塞点。
    """
    raw = os.environ.get("KFX_WORKER_WATCHDOG", "").strip()
    if not raw:
        return
    try:
        seconds = float(raw)
    except ValueError:
        return
    if seconds <= 0:
        return
    faulthandler.dump_traceback_later(seconds, exit=True)


# ---------------------------------------------------------------- stdin 取消


def _stdin_watch() -> None:
    """读 stdin；`CANCEL` 置位取消事件，其它内容记日志。EOF 直接退出。

    两个坑，都是实测踩出来的：

    1. 不能用 `sys.stdin.buffer.readline()`：daemon 线程卡在缓冲对象里时，解释器
       收尾会撞 `_enter_buffered_busy` fatal error（进程 0xC0000005 结束），所以
       直接在 fd 0 上 `os.read`。
    2. 也不能让它**阻塞**在 `os.read`：Windows 上阻塞的管道读会握着 GIL 不撒手，
       主线程连 import 都推进不了——整个进程假死（实测：precheck 卡在
       `kfxio.open()` 里一动不动，CPU 却几乎为 0）。所以把 fd 设成非阻塞，
       没数据就 `BlockingIOError` → 睡一小会儿再看，GIL 始终让得出来。
    """
    try:
        fd = sys.stdin.fileno() if sys.stdin is not None else 0
    except (OSError, ValueError, AttributeError):
        fd = 0
    try:
        os.set_blocking(fd, False)
        nonblocking = True
    except (OSError, ValueError, AttributeError):
        nonblocking = False
    pending = b""
    while True:
        try:
            chunk = os.read(fd, 4096)
        except BlockingIOError:
            if not nonblocking:
                return
            time.sleep(_STDIN_POLL_SECONDS)
            continue
        except (OSError, ValueError):
            if globals().get("_GUI_CONTROLLED", False):
                _CANCEL.set()
            return
        if not chunk:  # 父进程关掉了管道，或 Ctrl+Z
            if nonblocking:
                # 非阻塞模式下的 0 字节是真空管道，再确认一次就退出
                time.sleep(_STDIN_POLL_SECONDS)
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    continue
                except (OSError, ValueError):
                    return
                if not chunk:
                    break
            else:
                break
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            _handle_stdin_token(line.decode("utf-8", "replace"))
        if len(pending) > _STDIN_MAX_PENDING:  # 没人发换行就丢掉，别喂爆内存
            pending = b""
    if globals().get("_GUI_CONTROLLED", False):
        _CANCEL.set()
    if pending.strip():
        _handle_stdin_token(pending.decode("utf-8", "replace"))


def _handle_stdin_token(text: str) -> None:
    token = text.strip().upper()
    if not token:
        return
    if token == "CANCEL":
        if not _CANCEL.is_set():
            _CANCEL.set()
            log_line("收到取消请求：当前页跑完后停止，已完成的缓存保留。")
        return
    if token == "PING":
        return
    log_line(f"未知控制指令（已忽略）：{text.strip()[:120]}")


# ---------------------------------------------------------------- 流水线加载


def _load_pipeline(override: str | None):
    """加载 pipeline 模块；支持 `app.pipeline`、模块名和 .py 路径三种形式。"""
    name = (override or os.environ.get("KFX_MANGA_PIPELINE") or "app.pipeline").strip()
    looks_like_path = name.lower().endswith(".py") or "/" in name or "\\" in name
    if looks_like_path:
        path = Path(name).expanduser()
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        return _load_pipeline_from_path(path)

    import importlib

    return importlib.import_module(name)


def _load_pipeline_from_path(path: Path):
    import importlib.util

    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"流水线模块文件不存在：{path}")
    mod_name = f"_kfx_worker_pipeline_{abs(hash(str(path))) & 0xFFFFFF:x}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法从 {path} 载入流水线模块")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- 参数


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="worker.py",
        description="KFX漫画增强工具 工作进程（由图形界面用 QProcess 启动，也可单独跑）",
    )
    parser.add_argument("--gui-controlled", action="store_true", help="GUI 控制管道断开时取消")
    parser.add_argument("--input", help="输入 KFX 文件")
    parser.add_argument("--output", help="最终输出 KFX 绝对路径（缺省由输出目录推导）")
    parser.add_argument("--output-dir", dest="output_dir", help="输出目录（缺省 输入同级\\KFX）")
    parser.add_argument("--pages", help="只处理指定页，如 1,3,5-9（缺省全部）")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的输出")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"), help="推理设备")
    parser.add_argument("--encoding", default="jpeg", choices=("jpeg", "lossless-small"), help="正文编码：兼容 JPEG 或像素无损缩小")
    parser.add_argument("--profile", default="kindle", choices=paths.PROFILES, help="Kindle 或平板 4 倍 FP32 制作模式")
    parser.add_argument("--expect-pages", dest="expect_pages", type=int, default=None, help="期望页数（校验用）")
    parser.add_argument("--classify", nargs="+", help="筛选单文件 KFX 漫画")
    parser.add_argument("--precheck", help="只预检：读出页数后退出")
    parser.add_argument("--batch", help="批量清单 JSON 路径（单进程顺序处理多本并复用 GPU 模型）")
    parser.add_argument("--pipeline", help="覆盖流水线模块（模块名或 .py 路径，测试用）")
    parser.add_argument("--title", help="日志文件名里的书名（缺省用输入文件名）")
    return parser.parse_args(argv)


class PageSpecError(ValueError):
    """页码写法看不懂。

    以前这里是「看不懂就跳过、一个都看不懂就当整本」，结果 `--pages x,y`
    会**静默增强整本书**（五个页号敲错，等于白跑五页、还可能覆盖输出）。
    现在一律报错，让调用方把话说明白。
    """


def parse_pages(text: str | None) -> list[int] | None:
    """`1,3,5-9` → [1,3,5,6,7,8,9]；空 → None（表示全部页）。看不懂就抛 PageSpecError。"""
    if text is None or not str(text).strip():
        return None
    cleaned = str(text).replace("，", ",").replace("—", "-").replace("–", "-")
    pages: list[int] = []
    for chunk in cleaned.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            head, _, tail = chunk.partition("-")
            head, tail = head.strip(), tail.strip()
            try:
                start, end = int(head), int(tail)
            except ValueError:
                raise PageSpecError(f"页码区间看不懂：{chunk!r}，应该写成 5-9。") from None
            if start > end:
                raise PageSpecError(f"页码区间写反了：{chunk!r}，应该是 {end}-{start}。")
            if end - start > 10000:
                raise PageSpecError(f"页码区间太大：{chunk!r}，一次最多 10000 页。")
            pages.extend(range(start, end + 1))
        else:
            try:
                pages.append(int(chunk))
            except ValueError:
                raise PageSpecError(f"页码看不懂：{chunk!r}，应该写成 5 或 5-9。") from None
    unique = sorted({page for page in pages if page > 0})
    if not unique:
        raise PageSpecError(f"页码看不懂：{text!r}")
    return unique


def build_spec(args: argparse.Namespace) -> dict[str, Any]:
    from app import paths

    source = Path(args.input).expanduser()
    try:
        source = source.resolve()
    except OSError:
        source = source.absolute()

    if args.output:
        output = Path(args.output).expanduser()
    else:
        profile = getattr(args, "profile", "kindle")
        out_dir = Path(args.output_dir).expanduser() if args.output_dir else paths.default_output_dir(source, profile)
        output = paths.output_path_for(source, out_dir, profile)

    try:
        output = output.resolve()
    except OSError:
        output = output.absolute()

    spec: dict[str, Any] = {
        "input": str(source),
        "output": str(output),
        "output_dir": str(output.parent),
        "pages": parse_pages(args.pages),
        "force": bool(args.force),
        "device": str(args.device or "auto"),
        "encoding": str(getattr(args, "encoding", "jpeg") or "jpeg"),
        "profile": str(getattr(args, "profile", "kindle") or "kindle"),
        "expect_pages": args.expect_pages if args.expect_pages else None,
    }
    # 取消通道：pipeline 用哪个键都行，多个别名一起给，避免签名不一致。
    spec["cancel_event"] = _CANCEL
    spec["cancel_check"] = _CANCEL.is_set
    spec["should_cancel"] = _CANCEL.is_set
    spec["log_file"] = str(_LOG_PATH) if _LOG_PATH else None
    spec["started_at"] = _START
    return spec


# ---------------------------------------------------------------- 预检


def run_classification(files):
    from app.bookio import classify_input
    from app.control import JobCancelled

    def check():
        if _CANCEL.is_set():
            raise JobCancelled("筛选已取消")

    try:
        for file in files:
            kind, pages, reason = classify_input(file, check)
            emit({"t": "stage", "name": "书籍筛选", "file": file,
                  "kind": kind, "pages": pages, "message": reason})
    except JobCancelled:
        return EXIT_CANCELLED
    return EXIT_OK


def run_precheck(target: str) -> int:
    from app.control import JobCancelled
    def check_cancel():
        if _CANCEL.is_set():
            raise JobCancelled("预检已取消")
    source = Path(target).expanduser()
    try:
        source = source.resolve()
    except OSError:
        source = source.absolute()

    emit({"t": "stage", "name": "预检", "detail": "读取漫画结构…", "file": str(source)})
    if not source.is_file():
        emit({"t": "error", "message": f"输入文件不存在：{source}"})
        return EXIT_INVALID

    try:
        from app import bookio  # type: ignore[attr-defined]

        book = bookio.open_source_book(source)
        try:
            book.open(regenerate_identity=False, enhancement=True, cancel_check=check_cancel)
            count = len(book.pages())
        finally:
            # 预检失败也要放开句柄：界面每选一次书就预检一次，泄漏会耗尽文件句柄。
            book.close()
        if count <= 0:
            emit({"t": "stage", "name": "预检", "detail": "没有找到正文页", "pages": 0, "ok": False})
            return EXIT_OK
        emit(
            {
                "t": "stage",
                "name": "预检",
                "detail": f"共 {count} 页",
                "pages": count,
                "file": str(source),
                "ok": True,
            }
        )
        return EXIT_OK
    except JobCancelled:
        emit({"t": "cancelled", "message": "预检已取消", "pages_done": 0})
        return EXIT_CANCELLED
    except ImportError as exc:
        emit({"t": "log", "level": "warn", "text": f"预检跳过（KFX 适配模块不可用）：{exc}"})
        emit({"t": "stage", "name": "预检", "detail": "页数未知", "pages": 0, "ok": False})
        return EXIT_OK
    except Exception as exc:  # noqa: BLE001 - 预检失败不该拦住用户
        emit({"t": "log", "level": "warn", "text": f"预检失败：{exc}"})
        emit({"t": "stage", "name": "预检", "detail": "页数未知", "pages": 0, "ok": False, "message": str(exc)})
        return EXIT_OK


# ---------------------------------------------------------------- 主任务


def _is_validation_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "validation" in name or "verify" in name:
        return True
    return bool(getattr(exc, "is_validation", False))


def _is_cancel_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    return "cancel" in name or "abort" in name


def run_job(args: argparse.Namespace) -> int:
    if not args.input:
        emit({"t": "error", "message": "缺少 --input 参数，无法开始。"})
        return EXIT_ERROR

    _lower_process_priority()
    try:
        spec = build_spec(args)
    except PageSpecError as exc:
        emit({"t": "error", "message": f"任务失败：{exc}", "detail": str(exc)})
        log_line(f"页码范围写错：{exc}")
        return EXIT_ERROR
    log_line(f"输入：{spec['input']}")
    log_line(f"输出：{spec['output']}")
    log_line(f"设备：{spec['device']}；强制覆盖：{'是' if spec['force'] else '否'}")
    log_line(f"图片编码：{spec['encoding']}")

    emit(
        {
            "t": "stage",
            "name": "启动",
            "detail": "加载流水线模块",
            "log_file": str(_LOG_PATH) if _LOG_PATH else "",
            "output": spec["output"],
        }
    )

    try:
        pipeline = _load_pipeline(args.pipeline)
    except Exception as exc:  # noqa: BLE001
        detail = traceback.format_exc()
        try:
            print(detail, flush=True)
        except (OSError, ValueError):
            pass
        emit(
            {
                "t": "error",
                "message": f"流水线模块不可用：{exc}",
                "detail": detail,
                "log_file": str(_LOG_PATH) if _LOG_PATH else "",
            }
        )
        return EXIT_ERROR

    run_job_fn: Callable[..., Any] | None = getattr(pipeline, "run_job", None)
    if not callable(run_job_fn):
        emit(
            {
                "t": "error",
                "message": "流水线模块缺少 run_job(spec, emit) 函数。",
                "detail": f"模块：{getattr(pipeline, '__file__', pipeline)!r}",
            }
        )
        return EXIT_ERROR

    # 有的 pipeline 版本会暴露取消注入口，有就顺手接上（没有也不影响 spec 里的键）。
    for setter_name in ("set_cancel_event", "set_cancel_check"):
        setter = getattr(pipeline, setter_name, None)
        if callable(setter):
            try:
                setter(_CANCEL if setter_name == "set_cancel_event" else _CANCEL.is_set)
            except Exception as exc:  # noqa: BLE001
                log_line(f"取消注入口 {setter_name} 调用失败（忽略）：{exc}")

    result: Any = None
    try:
        result = run_job_fn(spec, emit)
    except KeyboardInterrupt:
        _CANCEL.set()
        if "cancelled" not in _SEEN_TYPES:
            emit({"t": "cancelled", "pages_done": 0})
        log_line("被中断（Ctrl+C），按取消处理。")
        return EXIT_CANCELLED
    except Exception as exc:  # noqa: BLE001
        detail = traceback.format_exc()
        try:
            print(detail, flush=True)
        except (OSError, ValueError):
            pass
        validation = _is_validation_error(exc)
        cancelled = _is_cancel_error(exc) or (_CANCEL.is_set() and not validation)
        if cancelled:
            if "cancelled" not in _SEEN_TYPES:
                emit({"t": "cancelled", "pages_done": 0})
            log_line(f"已取消：{exc}")
            return EXIT_CANCELLED
        if "error" not in _SEEN_TYPES:
            emit(
                {
                    "t": "error",
                    "message": f"{'校验失败' if validation else '任务失败'}：{exc}",
                    "detail": detail,
                    "log_file": str(_LOG_PATH) if _LOG_PATH else "",
                }
            )
        log_line(f"任务异常结束：{exc}")
        return EXIT_INVALID if validation else EXIT_ERROR

    return _finish(result, spec)


def _finish(result: Any, spec: Mapping[str, Any]) -> int:
    if isinstance(result, Mapping):
        if ipc.as_bool(result.get("cancelled")):
            if "cancelled" not in _SEEN_TYPES:
                emit({"t": "cancelled", "pages_done": ipc.as_int(result.get("pages_done"))})
            log_line("任务已取消。")
            return EXIT_CANCELLED
        if result.get("ok") is False:
            if "error" not in _SEEN_TYPES:
                emit(
                    {
                        "t": "error",
                        "message": str(result.get("message") or "流水线报告失败但没给出原因。"),
                        "detail": str(result.get("detail") or ""),
                    }
                )
            log_line("任务失败（流水线返回值 ok=False）。")
            return EXIT_ERROR
        if result.get("ok") is not False and "result" not in _SEEN_TYPES:
            output = str(result.get("output") or spec.get("output") or "")
            payload: dict[str, Any] = {"t": "result", "ok": True, "output": output}
            for key in ("bytes", "checks", "pages", "enhanced_pages", "seconds", "log_file"):
                value = result.get(key)
                if value is not None:
                    payload[key] = value
            if "bytes" not in payload and output:
                try:
                    payload["bytes"] = os.path.getsize(output)
                except OSError:
                    pass
            emit(payload)
        if _CANCEL.is_set() and "result" not in _SEEN_TYPES and "cancelled" not in _SEEN_TYPES:
            done = ipc.as_int(result.get("pages_done"))
            if done <= 0:  # 流水线取消时可能只报“已增强页数”，别把 0 甩给界面
                done = ipc.as_int(result.get("enhanced_pages"))
            emit({"t": "cancelled", "pages_done": done})
            return EXIT_CANCELLED
        log_line("任务完成。")
        return EXIT_OK

    # pipeline 返回 None（只靠 emit 通信）也算成功
    if _CANCEL.is_set():
        if "cancelled" not in _SEEN_TYPES:
            emit({"t": "cancelled", "pages_done": 0})
        log_line("任务已取消。")
        return EXIT_CANCELLED
    if "result" not in _SEEN_TYPES:
        emit(
            {
                "t": "result",
                "ok": True,
                "output": str(spec.get("output") or ""),
            }
        )
    log_line("任务完成。")
    return EXIT_OK


def run_batch(args: argparse.Namespace) -> int:
    """单工作进程顺序处理批量清单，全程复用已加载的增强模型。"""
    import json

    _lower_process_priority()
    manifest_path = Path(str(args.batch)).expanduser()
    try:
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            raise ValueError("批量清单为空或格式无效")
    except Exception as exc:  # noqa: BLE001
        emit({"t": "error", "message": f"读取批量清单失败：{exc}", "log_file": str(_LOG_PATH or "")})
        return EXIT_ERROR

    log_line(f"批量模式：共 {len(entries)} 本，将跨书复用增强模型")
    emit({"t": "stage", "name": "启动", "detail": f"批量任务共 {len(entries)} 本", "log_file": str(_LOG_PATH or "")})

    try:
        pipeline = _load_pipeline(args.pipeline)
    except Exception as exc:  # noqa: BLE001
        detail = traceback.format_exc()
        emit({"t": "error", "message": f"流水线模块不可用：{exc}", "detail": detail, "log_file": str(_LOG_PATH or "")})
        return EXIT_ERROR

    run_job_fn: Callable[..., Any] | None = getattr(pipeline, "run_job", None)
    if not callable(run_job_fn):
        emit({"t": "error", "message": "流水线模块缺少 run_job(spec, emit) 函数。"})
        return EXIT_ERROR

    for setter_name in ("set_cancel_event", "set_cancel_check"):
        setter = getattr(pipeline, setter_name, None)
        if callable(setter):
            try:
                setter(_CANCEL if setter_name == "set_cancel_event" else _CANCEL.is_set)
            except Exception:
                pass

    shared_engine: dict[str, Any] = {"enhancer": None, "device": "", "signature": None}
    done_count = skipped_count = failed_count = cancelled_count = 0

    try:
        for pos, entry in enumerate(entries):
            idx = int(entry.get("index", pos))
            src_str = str(entry.get("input") or "")
            out_str = str(entry.get("output") or "")
            force = bool(entry.get("force", False))

            if _CANCEL.is_set():
                cancelled_count += 1
                emit({"t": "batch_item", "index": idx, "state": "cancelled", "message": "队列已取消"})
                continue

            emit({"t": "batch_item", "index": idx, "state": "running", "input": src_str, "output": out_str})
            if out_str and Path(out_str).exists() and not force:
                skipped_count += 1
                log_line(f"[批量 {pos + 1}/{len(entries)}] 跳过（输出已存在）：{Path(src_str).name}")
                emit({"t": "batch_item", "index": idx, "state": "skipped", "message": "输出已存在，没有覆盖"})
                continue

            item_ns = argparse.Namespace(
                input=src_str,
                output=out_str or None,
                output_dir=entry.get("output_dir"),
                pages=entry.get("pages"),
                force=force,
                device=str(entry.get("device") or args.device or "auto"),
                encoding=str(entry.get("encoding") or args.encoding or "jpeg"),
                profile=str(entry.get("profile") or args.profile or "tablet-balanced"),
                expect_pages=entry.get("expect_pages"),
            )
            try:
                spec = build_spec(item_ns)
            except Exception as exc:  # noqa: BLE001
                failed_count += 1
                emit({"t": "batch_item", "index": idx, "state": "failed", "message": str(exc)})
                continue
            spec["shared_engine"] = shared_engine
            log_line(f"[批量 {pos + 1}/{len(entries)}] 开始：{Path(spec['input']).name}")

            item_terminal: dict[str, Any] = {}

            def item_emit(event: Mapping[str, Any], _idx: int = idx, _box: dict[str, Any] = item_terminal) -> None:
                kind = str(event.get("t") or "")
                if kind in ("result", "error", "cancelled"):
                    _box["kind"] = kind
                    _box["event"] = dict(event)
                    return
                tagged = dict(event)
                tagged["batch_index"] = _idx
                emit(tagged)

            try:
                res = run_job_fn(spec, item_emit)
            except KeyboardInterrupt:
                _CANCEL.set()
                cancelled_count += 1
                emit({"t": "batch_item", "index": idx, "state": "cancelled", "message": "已取消"})
                continue
            except Exception as exc:  # noqa: BLE001
                detail = traceback.format_exc()
                try:
                    print(detail, flush=True)
                except (OSError, ValueError):
                    pass
                if type(exc).__name__ == "OutputExists":
                    skipped_count += 1
                    emit({"t": "batch_item", "index": idx, "state": "skipped", "message": "输出已存在，没有覆盖"})
                elif _is_cancel_error(exc) or (_CANCEL.is_set() and not _is_validation_error(exc)):
                    cancelled_count += 1
                    emit({"t": "batch_item", "index": idx, "state": "cancelled", "message": "已取消"})
                else:
                    failed_count += 1
                    log_line(f"[批量 {pos + 1}/{len(entries)}] 失败：{exc}")
                    emit({"t": "batch_item", "index": idx, "state": "failed", "message": str(exc)})
                continue

            if item_terminal.get("kind") == "cancelled" or (isinstance(res, Mapping) and ipc.as_bool(res.get("cancelled"))):
                cancelled_count += 1
                emit({"t": "batch_item", "index": idx, "state": "cancelled", "message": "已取消"})
            elif item_terminal.get("kind") == "error" or (isinstance(res, Mapping) and res.get("ok") is False):
                failed_count += 1
                ev = item_terminal.get("event") or {}
                msg = str(ev.get("message") or (res.get("message") if isinstance(res, Mapping) else "") or "任务失败")
                emit({"t": "batch_item", "index": idx, "state": "failed", "message": msg})
            else:
                done_count += 1
                ev = item_terminal.get("event") or {}
                out_path = str(ev.get("output") or (res.get("output") if isinstance(res, Mapping) else "") or spec["output"])
                out_bytes = ipc.as_int(ev.get("bytes"), ipc.as_int(res.get("bytes") if isinstance(res, Mapping) else 0))
                if out_bytes <= 0 and out_path:
                    try:
                        out_bytes = os.path.getsize(out_path)
                    except OSError:
                        out_bytes = 0
                out_sec = ipc.as_float(ev.get("seconds"), ipc.as_float(res.get("seconds") if isinstance(res, Mapping) else 0.0))
                out_pages = ipc.as_int(ev.get("pages"), ipc.as_int(res.get("pages") if isinstance(res, Mapping) else 0))
                failed_pages = ev.get("failed_pages") or (res.get("failed_pages") if isinstance(res, Mapping) else []) or []
                emit(
                    {
                        "t": "batch_item",
                        "index": idx,
                        "state": "done",
                        "output": out_path,
                        "bytes": out_bytes,
                        "seconds": out_sec,
                        "pages": out_pages,
                        "failed_pages": list(failed_pages),
                    }
                )
    finally:
        if shared_engine.get("enhancer") is not None:
            try:
                shared_engine["enhancer"].close()
            except Exception:
                pass
            shared_engine["enhancer"] = None

    emit(
        {
            "t": "batch_done",
            "ok": failed_count == 0 and not _CANCEL.is_set(),
            "cancelled": _CANCEL.is_set(),
            "done": done_count,
            "skipped": skipped_count,
            "failed": failed_count,
            "cancelled_count": cancelled_count,
        }
    )
    return EXIT_CANCELLED if _CANCEL.is_set() else EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    globals()["_GUI_CONTROLLED"] = args.gui_controlled
    title_source = (
        args.title
        or args.input
        or args.precheck
        or ("批量增强" if args.batch else ("书籍筛选" if args.classify else "预检"))
    )
    title = Path(str(title_source)).stem or "任务"
    _setup_streams(title)
    _install_excepthook()
    _install_watchdog()

    log_line("=" * 60)
    log_line(f"工作进程启动 pid={os.getpid()}")
    log_line(f"解释器：{sys.executable}")
    log_line(f"日志文件：{_LOG_PATH if _LOG_PATH else '（写不进 data/logs，仅管道输出）'}")

    watcher = threading.Thread(target=_stdin_watch, name="stdin-cancel", daemon=True)
    watcher.start()

    emit({"t": "stage", "name": "启动", "detail": "工作进程已就绪", "log_file": str(_LOG_PATH or "")})

    if args.classify:
        code = run_classification(args.classify)
    elif args.precheck:
        code = run_precheck(args.precheck)
    elif args.batch:
        code = run_batch(args)
    else:
        code = run_job(args)

    log_line(f"工作进程退出，代码 {code}，耗时 {time.monotonic() - _START:.1f}s")
    try:
        sys.stdout.flush()
    except (OSError, ValueError):
        pass
    return code


if __name__ == "__main__":
    sys.exit(main())

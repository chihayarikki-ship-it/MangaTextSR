# -*- coding: utf-8 -*-
"""主窗口。所有推理都在子进程里跑，界面线程只负责显示与转发事件。

界面线程只做三件事：拼命令行、读 `#EVT#` 事件行、更新控件。
任何耗时操作（解码、推理、封装、校验）都不在这里发生。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent

for _entry in (str(ROOT),):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, QUrl, Signal, QObject
from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent, QFont, QFontDatabase
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

try:  # 作为 app 包导入（正常路径）
    from . import cache, config, ipc, paths, queue
except ImportError:  # 直接 python app\gui.py 时退回到同级模块
    import cache  # type: ignore[no-redef]
    import config  # type: ignore[no-redef]
    import ipc  # type: ignore[no-redef]
    import paths  # type: ignore[no-redef]
    import queue  # type: ignore[no-redef]

WORKER_SCRIPT = APP_DIR / "worker.py"
DEVICE_LABELS: tuple[tuple[str, str], ...] = (("自动选择", "auto"), ("显卡（CUDA）", "cuda"), ("仅 CPU", "cpu"))
LOG_TAIL_LINES = 4000  # 日志面板最多保留的行数，防止长任务吃内存


def worker_python() -> Path:
    """子进程用哪个解释器：优先 pythonw.exe（不弹控制台），没有就退回 python.exe。"""
    windowed = paths.python_exe(windowed=True)
    return windowed if windowed.is_file() else paths.python_exe()

# 事件类型 → 中文短名，用于日志面板
STAGE_FALLBACK = "准备中"


# ---------------------------------------------------------------- 小工具


def human_size(num: float | int) -> str:
    value = float(num or 0)
    if value < 1024:
        return f"{value:.0f} B"
    for unit in ("KB", "MB", "GB", "TB"):
        value /= 1024.0
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
    return f"{value:.1f} TB"


def human_duration(seconds: float) -> str:
    """把秒数说成人话：45 秒 / 3 分 20 秒 / 1 小时 05 分。"""
    total = int(round(float(seconds or 0)))
    if total < 60:
        return f"{max(0, total)} 秒"
    if total < 3600:
        return f"{total // 60} 分 {total % 60:02d} 秒"
    return f"{total // 3600} 小时 {total % 3600 // 60:02d} 分"


def output_dir_problem(text: str) -> str:
    """检查用户填的输出目录：返回中文原因，空串表示可以用（必要时会顺手建出来）。"""
    text = (text or "").strip()
    if not text:
        return "输出目录不能为空。"
    target = Path(text)
    try:
        if target.exists() and not target.is_dir():
            return f"这是个文件，不是文件夹：\n{target}\n\n请选一个文件夹。"
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return f"无法创建输出目录：\n{target}\n\n{exc}"
    return ""


def elide_path(path: str | Path, limit: int = 52) -> str:
    """长路径只留“盘符+开头目录\\…\\文件名”，完整路径放 tooltip 与日志里。"""
    text = str(path)
    if len(text) <= limit:
        return text
    name = Path(text).name
    head = text[: max(0, limit - len(name) - 4)]
    cut = head.rfind("\\")
    if cut > 3:
        head = head[:cut]
    return f"{head}\\…\\{name}" if head else f"…\\{name}"


def _to_bytes(data: Any) -> bytes:
    """QByteArray → bytes（不同 PySide6 小版本都稳）。"""
    if data is None:
        return b""
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    raw = getattr(data, "data", None)
    if callable(raw):
        try:
            return bytes(raw())
        except (TypeError, ValueError):
            pass
    try:
        return bytes(data)
    except (TypeError, ValueError):
        return b""


def _same_path(left: Path, right: Path) -> bool:
    try:
        return os.path.normcase(str(Path(left).resolve())) == os.path.normcase(str(Path(right).resolve()))
    except OSError:
        return os.path.normcase(str(left)) == os.path.normcase(str(right))


def reveal_in_explorer(path: Path) -> bool:
    """在资源管理器里定位文件（explorer /select,）。"""
    path = Path(path)
    if os.name != "nt":
        return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent if path.is_file() else path)))
    if path.exists() and path.is_file():
        command = f'explorer.exe /select,"{path}"'
    else:
        target = path if path.exists() else path.parent
        command = f'explorer.exe "{target}"'
    try:
        subprocess.Popen(command, close_fds=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return True
    except OSError:
        folder = path.parent if path.is_file() or path.suffix else path
        return QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


def apply_default_font(app: QApplication) -> None:
    families = set(QFontDatabase.families())
    for name in ("Microsoft YaHei UI", "微软雅黑", "Microsoft YaHei", "Segoe UI"):
        if name in families:
            font = QFont(name, 9)
            app.setFont(font)
            return


def configure_qt_environment() -> None:
    """高 DPI 相关环境变量，必须在 QApplication 之前设置。"""
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING_ROUNDING", "PassThrough")
    os.environ.setdefault("QT_DEVICE_PIXEL_RATIO", "auto")


def create_application(argv: Sequence[str] | None = None) -> QApplication:
    configure_qt_environment()
    existing = QApplication.instance()
    if not isinstance(existing, QApplication):
        # 这个策略必须在 QApplication 构造之前设，晚了 Qt 会警告并忽略。
        try:
            QApplication.setHighDpiScaleFactorRoundingPolicy(
                Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
            )
        except (AttributeError, RuntimeError):
            pass
    app = existing if isinstance(existing, QApplication) else QApplication(list(argv or sys.argv))
    app.setApplicationName(config.APP_NAME)
    app.setApplicationDisplayName(f"{config.APP_NAME} v{config.APP_VERSION}")
    app.setApplicationVersion(config.APP_VERSION)
    apply_default_font(app)
    return app


STYLESHEET = """
QWidget { font-size: 13px; }
QMainWindow, QWidget#central { background: #f6f7f9; }
QGroupBox {
    background: #ffffff; border: 1px solid #dfe3e8; border-radius: 8px;
    margin-top: 14px; padding: 12px 12px 10px 12px; font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: #2c3e50; }
QLineEdit {
    background: #fbfcfd; border: 1px solid #d5dae1; border-radius: 6px;
    padding: 6px 8px; selection-background-color: #2f6feb;
}
QLineEdit:read-only { color: #33404d; background: #f2f4f7; }
QLineEdit:disabled { color: #9aa4b1; }
QPushButton {
    border: 1px solid #d5dae1; border-radius: 6px; padding: 7px 16px;
    background: #ffffff; color: #22303d;
}
QPushButton:hover { background: #f0f4ff; border-color: #b9c6dd; }
QPushButton:disabled { color: #aab3bd; background: #f4f5f7; border-color: #e4e7eb; }
QPushButton#primary {
    background: #2f6feb; border-color: #2f6feb; color: #ffffff; font-weight: 600;
}
QPushButton#primary:hover { background: #2760d0; }
QPushButton#primary:disabled { background: #b7c8ea; border-color: #b7c8ea; color: #f4f7ff; }
QPushButton#danger { color: #b42318; border-color: #f2c4bf; background: #fff6f5; }
QPushButton#danger:hover { background: #ffecea; }
QPushButton#danger:disabled { color: #aab3bd; background: #f4f5f7; border-color: #e4e7eb; }
QPushButton#warn { background: #fff4e5; border-color: #f0c98a; color: #8a5a00; font-weight: 600; }
QPushButton#warn:hover { background: #ffe9cc; }
QPushButton#warn:disabled { background: #f4f5f7; border-color: #e4e7eb; color: #aab3bd; }
QProgressBar {
    border: 1px solid #dfe3e8; border-radius: 7px; background: #eef1f5;
    height: 18px; text-align: center; color: #22303d; font-weight: 600;
}
QProgressBar::chunk { border-radius: 6px; background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4a86f7, stop:1 #2f6feb); }
QPlainTextEdit {
    background: #1f2933; color: #d6e2f0; border: 1px solid #2c3a48; border-radius: 6px;
    font-family: "Consolas", "Cascadia Mono", "Microsoft YaHei UI"; font-size: 12px;
    selection-background-color: #3a5a80;
}
QToolButton { border: none; color: #2f6feb; font-weight: 600; }
QLabel#hint { color: #66727f; }
QLabel#stateOk { color: #1f7a3d; }
QLabel#stateWarn { color: #b45309; }
QLabel#stage { color: #22303d; font-weight: 600; }
QLabel#pageInfo { color: #55616d; }
QLabel#title { color: #1b2733; font-size: 16px; font-weight: 700; }
"""


# ---------------------------------------------------------------- 子进程封装


class WorkerClient(QObject):
    """一个 worker 进程 + 一行一事件的解析器。"""

    started = Signal()
    event = Signal(object)  # dict
    raw = Signal(str)  # 非事件行（stderr、库的杂项输出）
    failed = Signal(str)
    finished = Signal(int)  # 退出码；异常结束给 -1

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._proc: QProcess | None = None
        self._buffer = ipc.LineBuffer()
        self._err_buffer = ipc.LineBuffer()
        self._cancel_sent = False
        self._grace = QTimer(self)
        self._grace.setSingleShot(True)
        self._grace.timeout.connect(self._escalate_terminate)
        self._kill = QTimer(self)
        self._kill.setSingleShot(True)
        self._kill.timeout.connect(self._escalate_kill)

    # ------------------------------------------------------------ 生命周期

    def start(self, args: Sequence[str], pipeline: str | None = None) -> bool:
        if self.is_running():
            return False
        # 用 pythonw.exe 起子进程：它是 GUI 进程的子进程，用 python.exe 会凭空
        # 弹出一个黑色控制台窗口（跑一小时就挂一小时）。pythonw 没有控制台，
        # 但 QProcess 给的管道照旧是 fd 0/1/2，事件流与日志重定向都不受影响。
        python = worker_python()
        if not python.is_file():
            self.failed.emit(
                f"找不到解释器：{python}\n工程自带的 runtime\\python 还没就绪，"
                "请先完成运行环境部署（tools\\deploy_runtime.ps1）。"
            )
            return False
        if not WORKER_SCRIPT.is_file():
            self.failed.emit(f"找不到工作进程脚本：{WORKER_SCRIPT}")
            return False

        proc = QProcess(self)
        proc.setProgram(str(python))
        proc.setArguments(["-u", "-X", "utf8", str(WORKER_SCRIPT), "--gui-controlled", *[str(a) for a in args]])
        proc.setWorkingDirectory(str(ROOT))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")
        env.insert("KFXTOOL_UTF8", "1")
        if pipeline:
            env.insert("KFX_MANGA_PIPELINE", str(pipeline))
        proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        proc.readyReadStandardOutput.connect(self._on_stdout)
        proc.readyReadStandardError.connect(self._on_stderr)
        proc.started.connect(self.started.emit)
        proc.errorOccurred.connect(self._on_error)
        proc.finished.connect(self._on_finished)
        self._proc = proc
        self._buffer = ipc.LineBuffer()
        self._err_buffer = ipc.LineBuffer()
        self._cancel_sent = False
        proc.start()
        if not proc.waitForStarted(5000):
            message = proc.errorString() or "未知原因"
            self.failed.emit(f"工作进程启动失败：{message}")
            self._proc = None
            return False
        return True

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.state() != QProcess.ProcessState.NotRunning

    def cancel(self) -> bool:
        """写 CANCEL\\n；20 秒后仍未退出就 terminate，再 5 秒 kill。"""
        if not self.is_running() or self._cancel_sent:
            return False
        self._cancel_sent = True
        try:
            self._proc.write(b"CANCEL\n")
            self._proc.waitForBytesWritten(500)
        except (RuntimeError, AttributeError):
            return False
        grace_ms = int(float(getattr(config, "CANCEL_GRACE_SECONDS", 20.0)) * 1000)
        self._grace.start(max(1000, grace_ms))
        return True

    def kill_now(self) -> None:
        self._grace.stop()
        self._kill.stop()
        if self._proc is not None and self.is_running():
            self._proc.kill()

    def dismiss_watchdog(self) -> None:
        """进程已经结束：停掉取消宽限/强杀计时器。"""
        self._grace.stop()
        self._kill.stop()

    def wait_for_finish(self, timeout_ms: int = 8000) -> bool:
        if self._proc is None:
            return True
        return self._proc.waitForFinished(timeout_ms)

    def stop_and_wait(self, total_ms: int = 30000) -> bool:
        """kill 掉并等到进程真的没了；torch 收尾有时很慢，所以分片等。"""
        self.kill_now()
        if self._proc is None:
            return True
        waited = 0
        while waited < total_ms:
            if not self.is_running():
                return True
            if self._proc.waitForFinished(1000):
                return True
            waited += 1000
        if self.is_running():
            self._proc.kill()
            self._proc.waitForFinished(3000)
        return not self.is_running()

    # ------------------------------------------------------------ 内部槽

    def _escalate_terminate(self) -> None:
        if self.is_running():
            self.raw.emit("[界面] 取消宽限期已到，正在强制结束工作进程…")
            self._proc.terminate()
            self._kill.start(5000)

    def _escalate_kill(self) -> None:
        if self.is_running():
            self.raw.emit("[界面] 进程仍未退出，执行 kill()。")
            self._proc.kill()

    def _on_stdout(self) -> None:
        if self._proc is None:
            return
        chunk = _to_bytes(self._proc.readAllStandardOutput())
        for line in self._buffer.feed(chunk):
            event = ipc.parse_line(line)
            if event is not None:
                self.event.emit(event)
            elif line.strip():
                self.raw.emit(line)

    def _on_stderr(self) -> None:
        if self._proc is None:
            return
        chunk = _to_bytes(self._proc.readAllStandardError())
        for line in self._err_buffer.feed(chunk):
            if line.strip():
                self.raw.emit("[stderr] " + line)

    def _on_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.failed.emit(f"工作进程启动失败：{self._proc.errorString() if self._proc else '未知'}")

    def _on_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._grace.stop()
        self._kill.stop()
        for line in self._buffer.flush():
            event = ipc.parse_line(line)
            if event is not None:
                self.event.emit(event)
            elif line.strip():
                self.raw.emit(line)
        exit_code = code
        if status == QProcess.ExitStatus.CrashExit and code == 0:
            exit_code = -1
        self._proc = None
        self.finished.emit(exit_code)


# ---------------------------------------------------------------- 主窗口


class MainWindow(QMainWindow):
    def __init__(self, pipeline_override: str | None = None) -> None:
        super().__init__()
        self._pipeline_override = pipeline_override or os.environ.get("KFX_MANGA_PIPELINE") or None
        self._worker: WorkerClient | None = None
        self._scanner: WorkerClient | None = None
        self._scan_pending: list[Path] = []
        self._scan_batch: set[Path] = set()
        self._scan_comics: list[Path] = []
        self._scan_total = self._scan_text = self._scan_other = 0
        self._prechecker: WorkerClient | None = None
        self._state = "idle"
        self._total_pages = 0
        self._done_pages = 0
        self._output_path: Path | None = None
        self._input_path: Path | None = None
        self._last_output: Path | None = None
        self._log_path: Path | None = None
        self._precheck_path: Path | None = None
        self._precheck_settled = True
        self._stderr_tail: list[str] = []
        self._error_shown = False
        self._closing = False
        self._last_progress_bucket = -1

        # 待处理清单：单本时行为和以前一样，多本时按顺序一本一本跑。
        self._queue = queue.JobQueue()
        self._queue_index = -1  # 当前正在处理（或即将处理）的是第几条
        self._queue_active = False  # 批次是否在跑（含两本之间的空档）
        self._overwrite_target = None
        self._auto_output_dir = True  # 输出目录还是自动算的（用户没手动选过）
        self._queue_start_deadline = 0.0
        self._last_result_seconds = 0.0
        self._failed_pages: list[int] = []
        # 防连点：第一本还在预检时状态仍是 idle，单靠 _state 挡不住第二次“开始”
        self._batch_starting = False
        self._awaiting_precheck = False
        self._batch_worker_mode = False
        self._batch_manifest_path: Path | None = None

        self.setWindowTitle(f"{config.APP_NAME}  v{config.APP_VERSION}")
        self.setMinimumSize(780, 700)
        self.resize(960, 860)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLESHEET)

        self._build_ui()
        self._log(f"日志目录：{paths.LOGS}")
        self._log("请选择或拖入漫画文件（支持 .kfx / .epub / .mobi / .azw3 / .cbz）。")
        self._refresh_all()

    # ------------------------------------------------------------ 搭界面

    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("central")
        central.setAcceptDrops(True)
        self.setCentralWidget(central)

        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 12, 16, 10)
        outer.setSpacing(10)

        title = QLabel(config.APP_NAME)
        title.setObjectName("title")
        subtitle = QLabel(
            f"版本 {config.APP_VERSION} · 画面 4x 增强后缩到 2 倍 · 文字单独增强不重写"
        )
        subtitle.setObjectName("hint")
        self.subtitle_label = subtitle
        outer.addWidget(title)
        outer.addWidget(subtitle)

        input_box = self._build_input_group()
        queue_box = self._build_queue_group()
        output_box = self._build_output_group()
        progress_box = self._build_progress_group()
        # 这几块高度固定：窗口变矮时先压缩日志，别把输入框压成一条缝
        for box in (input_box, self.queue_box, output_box, progress_box):
            box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        outer.addWidget(input_box)
        outer.addWidget(self.queue_box)
        outer.addWidget(output_box)
        outer.addWidget(progress_box)
        outer.addWidget(self._build_log_group(), 1)

        self._status = self.statusBar()
        self._status.showMessage("就绪")

    def _build_input_group(self) -> QGroupBox:
        box = QGroupBox("① 选择漫画")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        self.input_edit = QLineEdit()
        self.input_edit.setReadOnly(True)
        self.input_edit.setPlaceholderText("把 .kfx / .epub / .mobi / .azw3 / .cbz 拖到这里，或点右侧“浏览…”")
        self.browse_input_btn = QPushButton("浏览…")
        self.browse_input_btn.clicked.connect(self._pick_input)
        self.browse_folder_btn = QPushButton("选择文件夹…")
        self.browse_folder_btn.clicked.connect(self._pick_input_folder)

        self.input_info = QLabel("尚未选择文件")
        self.input_info.setObjectName("hint")

        grid.addWidget(QLabel("输入文件"), 0, 0)
        grid.addWidget(self.input_edit, 0, 1)
        grid.addWidget(self.browse_input_btn, 0, 2)
        grid.addWidget(self.browse_folder_btn, 0, 3)
        grid.addWidget(self.input_info, 1, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        return box

    def _build_queue_group(self) -> QGroupBox:
        """多本排队时才有的一块：一行提示 + 一个清单。单本时整块藏起来。"""
        box = QGroupBox("待处理清单")
        box.setObjectName("queueBox")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(8)
        self.queue_hint = QLabel("还没有排队的书")
        self.queue_hint.setObjectName("hint")
        self.queue_retry_btn = QPushButton("重试失败项")
        self.queue_retry_btn.clicked.connect(self._on_retry_failed_clicked)
        self.queue_remove_btn = QPushButton("移除选中")
        self.queue_remove_btn.clicked.connect(self._on_remove_queue_item_clicked)
        self.queue_clear_btn = QPushButton("清空清单")
        self.queue_clear_btn.clicked.connect(self._on_clear_queue_clicked)
        head.addWidget(self.queue_hint, 1)
        head.addWidget(self.queue_retry_btn)
        head.addWidget(self.queue_remove_btn)
        head.addWidget(self.queue_clear_btn)

        self.queue_list = QListWidget()
        self.queue_list.setObjectName("queueList")
        self.queue_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.queue_list.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.queue_list.setMinimumHeight(120)
        self.queue_list.setMaximumHeight(190)

        layout.addLayout(head)
        layout.addWidget(self.queue_list)
        box.setVisible(False)
        self.queue_box = box
        return box

    def _build_output_group(self) -> QGroupBox:
        box = QGroupBox("② 输出位置")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        self.output_edit = QLineEdit()
        self.output_edit.setReadOnly(True)
        self.browse_output_btn = QPushButton("浏览…")
        self.browse_output_btn.clicked.connect(self._pick_output_dir)

        self.target_edit = QLineEdit()
        self.target_edit.setReadOnly(True)
        self.target_edit.setPlaceholderText("选择输入后按制作模式自动生成 CBZ 或 KFX 文件名")

        self.exist_label = QLabel(" ")
        self.exist_label.setWordWrap(True)
        self.profile_combo = QComboBox()
        self.profile_combo.addItem("平板瘦身 · 4倍超分 + 文字 · CBZ (WebP Q90 体积省约 75%)", "tablet-q90")
        self.profile_combo.addItem("平板极限无损 · 4倍超分 + 文字 · CBZ (最小无损)", "tablet-lossless")
        self.profile_combo.addItem("Kindle · 2倍增强 · KFX", "kindle")
        self.profile_combo.addItem("平板默认保真 · 4倍超分 + 文字 · 无损 PNG (CBZ)", "tablet-balanced")
        self.profile_combo.setCurrentIndex(self.profile_combo.findData("tablet-balanced"))

        grid.addWidget(QLabel("输出目录"), 0, 0)
        grid.addWidget(self.output_edit, 0, 1)
        grid.addWidget(self.browse_output_btn, 0, 2)
        grid.addWidget(QLabel("目标文件"), 1, 0)
        grid.addWidget(self.target_edit, 1, 1, 1, 2)
        grid.addWidget(self.exist_label, 2, 1, 1, 2)
        self.encoding_combo = QComboBox()
        self.encoding_combo.addItem("兼容优先（JPEG）", "jpeg")
        self.encoding_combo.addItem("无损缩小（实验，PNG / JPEG）", "lossless-small")
        self.encoding_combo.setToolTip("无损缩小保持当前 JPEG 成品像素不变；部分漫画版式的 PNG 正文会被 kfxlib 标为 unexpected PNG，尚需 Kindle 实机验证。")
        self.encoding_label = QLabel("KFX 图片编码")
        grid.addWidget(self.encoding_label, 3, 0)
        grid.addWidget(self.encoding_combo, 3, 1, 1, 2)
        grid.addWidget(QLabel("制作模式"), 4, 0)
        grid.addWidget(self.profile_combo, 4, 1, 1, 2)
        self.profile_combo.currentIndexChanged.connect(self._profile_changed)
        self.encoding_combo.setEnabled(False)
        self.subtitle_label.setText(f"版本 {config.APP_VERSION} · 平板 4倍保真超分 + 文字增强 · 无损 PNG (CBZ)")
        grid.setColumnStretch(1, 1)
        return box

    def _build_progress_group(self) -> QGroupBox:
        box = QGroupBox("③ 进度")
        layout = QVBoxLayout(box)
        layout.setSpacing(8)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self.progress.setTextVisible(True)

        row = QHBoxLayout()
        self.stage_label = QLabel("等待开始")
        self.stage_label.setObjectName("stage")
        self.page_label = QLabel("第 0 / 0 页")
        self.page_label.setObjectName("pageInfo")
        row.addWidget(self.stage_label, 1)
        row.addWidget(self.page_label, 0, Qt.AlignmentFlag.AlignRight)

        detail_row = QHBoxLayout()
        self.device_combo = QComboBox()
        for label, _value in DEVICE_LABELS:
            self.device_combo.addItem(label)
        self.device_combo.setToolTip("auto 会用显卡（如果可用），失败再退回 CPU")
        detail_row.addWidget(QLabel("推理设备"))
        detail_row.addWidget(self.device_combo)
        detail_row.addStretch(1)

        self.start_btn = QPushButton("开始")
        self.start_btn.setObjectName("primary")
        self.start_btn.setMinimumWidth(110)
        self.start_btn.clicked.connect(self._on_start_clicked)

        self.overwrite_btn = QPushButton("覆盖重做")
        self.overwrite_btn.setObjectName("warn")
        self.overwrite_btn.setToolTip("目标文件已存在，点这里才会覆盖")
        self.overwrite_btn.clicked.connect(self._on_overwrite_clicked)

        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)

        self.open_btn = QPushButton("打开输出文件夹")
        self.open_btn.clicked.connect(self._on_open_output_clicked)

        detail_row.addWidget(self.start_btn)
        detail_row.addWidget(self.overwrite_btn)
        detail_row.addWidget(self.cancel_btn)
        detail_row.addWidget(self.open_btn)

        layout.addWidget(self.progress)
        layout.addLayout(row)
        layout.addLayout(detail_row)
        return box

    def _build_log_group(self) -> QGroupBox:
        box = QGroupBox("④ 日志")
        layout = QVBoxLayout(box)
        layout.setSpacing(6)

        head = QHBoxLayout()
        self.log_toggle = QToolButton()
        self.log_toggle.setText("收起日志 ▲")
        self.log_toggle.setCheckable(True)
        self.log_toggle.setChecked(True)
        self.log_toggle.clicked.connect(self._toggle_log)
        head.addWidget(self.log_toggle)
        self.log_path_label = QLabel("日志文件：尚未生成")
        self.log_path_label.setObjectName("hint")
        # 路径很长，宁可被裁掉也不许把右边的按钮挤出去；完整路径看 tooltip 与日志首行。
        self.log_path_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.log_path_label.setMinimumWidth(120)
        self.log_path_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(self.log_path_label, 1)
        self.clean_cache_btn = QPushButton("清理旧缓存…")
        self.clean_cache_btn.setToolTip(f"只清理早于当前配方（{config.PIPELINE_VERSION}）的失效缓存，不影响当前版本缓存")
        self.clean_cache_btn.clicked.connect(self._on_clean_cache_clicked)
        head.addWidget(self.clean_cache_btn)
        self.open_log_btn = QPushButton("打开日志文件夹")
        self.open_log_btn.clicked.connect(self._on_open_log_clicked)
        head.addWidget(self.open_log_btn)

        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumBlockCount(LOG_TAIL_LINES)
        self.log_edit.setMinimumHeight(140)

        layout.addLayout(head)
        layout.addWidget(self.log_edit, 1)
        return box

    # ------------------------------------------------------------ 拖拽

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802 - Qt 命名
        if self._scanner or self._queue_active or self._state in {"running", "cancelling"}:
            event.ignore()
            return
        if not event.mimeData().hasUrls():
            event.ignore()
            return
        for url in event.mimeData().urls():
            local = Path(url.toLocalFile())
            if local.is_dir() or paths.is_supported_input(local):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        if self._scanner or self._queue_active or self._state in {"running", "cancelling"}:
            event.ignore()
            return
        dropped: list[Path] = []
        for url in event.mimeData().urls():
            local = url.toLocalFile()
            if not local:
                continue
            path = Path(local)
            if path.is_dir() or paths.is_supported_input(path):
                dropped.append(path)
        if not dropped:
            event.ignore()
            return
        self._add_inputs(dropped)
        event.acceptProposedAction()

    # ------------------------------------------------------------ 选择文件

    def _pick_input(self) -> None:
        start_dir = str(self._input_path.parent) if self._input_path else str(Path.home())
        chosen, _ = QFileDialog.getOpenFileNames(
            self,
            "选择漫画文件（可多选）",
            start_dir,
            "漫画文件 (*.kfx *.epub *.mobi *.azw3 *.cbz);;KFX 漫画 (*.kfx);;EPUB 漫画 (*.epub);;MOBI / AZW3 漫画 (*.mobi *.azw3);;CBZ 漫画 (*.cbz);;所有文件 (*.*)",
        )
        if chosen:
            self._add_inputs([Path(item) for item in chosen])

    def _pick_input_folder(self) -> None:
        start = str(self._input_path.parent) if self._input_path else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "选择漫画文件夹（只读取本层）", start)
        if chosen:
            self._add_inputs([Path(chosen)])

    def _profile_value(self):
        return str(self.profile_combo.currentData())

    def _profile_changed(self):
        profile = self._profile_value()
        current = self.output_edit.text().strip()
        if current:
            folder = Path(current)
            if folder.name.casefold() in ("kfx", "cbz"):
                folder = folder.parent / ("KFX" if profile == "kindle" else "CBZ")
            else:
                folder = paths.format_output_dir(folder, profile)
            self.output_edit.setText(str(folder))
        subtitle_map = {
            "kindle": "Kindle · 2倍增强 · KFX",
            "tablet-balanced": "平板 4倍保真超分 + 文字增强 · 无损 PNG (CBZ)",
            "tablet-lossless": "平板 4倍保真超分 + 文字增强 · 最小无损 (CBZ)",
            "tablet-q90": "平板 4倍保真超分 + 文字增强 · WebP Q90 (CBZ)",
        }
        self.subtitle_label.setText(f"版本 {config.APP_VERSION} · {subtitle_map.get(profile, '平板 4倍超分 · CBZ')}")
        self._last_output = None
        self._update_target()
        self._refresh_all()

    # ------------------------------------------------------------ 待处理清单

    def _add_inputs(self, paths_in: Sequence[Path]) -> None:
        if self._scanner or self._queue_active or self._state in {"running", "cancelling"}:
            return
        candidates = queue.JobQueue()
        result = candidates.add(paths_in)
        for reason in result.reasons:
            self._log(f"[筛选] {reason}", "warn")
        self._scan_pending = []
        for item in candidates:
            index = self._queue.index_of(item.source)
            if index < 0 or self._queue[index].finished:
                self._scan_pending.append(item.source.absolute())
        if not self._scan_pending:
            self._status.showMessage("没有待筛选的新 KFX 文件。")
            return
        self._scan_comics = []
        self._scan_total = len(self._scan_pending)
        self._scan_text = self._scan_other = 0
        self._start_scan_batch()

    def _start_scan_batch(self):
        # 每批限制命令行长度，兼容 Windows 的进程参数上限。
        batch = []
        length = 0
        while self._scan_pending:
            path = self._scan_pending[0]
            cost = len(str(path).encode("utf-16-le")) // 2 + 3
            if batch and (length + cost > 16000 or len(batch) >= 16):
                break
            batch.append(self._scan_pending.pop(0))
            length += cost
        self._scan_batch = set(batch)
        scanner = WorkerClient(self)
        self._scanner = scanner
        self._refresh_all()
        self._status.showMessage(f"正在识别漫画和文字书，共 {self._scan_total} 本…")
        scanner.event.connect(self._on_scan_event)
        scanner.finished.connect(lambda code: self._scan_finished(scanner, code))
        if not scanner.start(["--classify", *map(str, batch)]):
            self._scan_finished(scanner, 1)

    def _on_scan_event(self, event):
        if event.get("name") != "书籍筛选":
            return
        path = Path(event.get("file", ""))
        if path not in self._scan_batch:
            return
        self._scan_batch.remove(path)
        kind = event.get("kind")
        if kind == "comic" and ipc.pages_of(event) > 0:
            self._scan_comics.append(path)
        elif kind == "text":
            self._scan_text += 1
            self._log(f"[筛选] 跳过文字书：{path.name}")
        else:
            self._scan_other += 1
            self._log(f"[筛选] 无法处理 {path.name}：{event.get('message', '')}", "warn")
        done = len(self._scan_comics) + self._scan_text + self._scan_other
        self._status.showMessage(f"正在筛选 {done}/{self._scan_total} · {path.name}")

    def _scan_finished(self, scanner, code):
        if scanner is not self._scanner:
            return
        self._scanner = None
        scanner.deleteLater()
        if self._closing:
            return
        self._scan_other += len(self._scan_batch)
        for path in self._scan_batch:
            self._log(f"[筛选] 未能识别 {path.name}（筛选进程退出码 {code}）", "warn")
        if self._scan_pending:
            self._start_scan_batch()
            return
        result = self._queue.add(self._scan_comics)
        self._scan_other += result.rejected
        if result.added and (self._input_path is None or self._queue_index < 0):
            self._select_queue_item(self._queue.index_of(self._scan_comics[0]))
        self._refresh_queue_ui()
        self._refresh_all()
        summary = (f"筛选完成：加入漫画 {result.added} 本，跳过文字书 {self._scan_text} 本，"
                   f"无法处理 {self._scan_other} 本。")
        self._log(summary)
        self._status.showMessage(summary)

    def _select_queue_item(self, index: int) -> None:
        """把第 index 本放到界面上当前输入的位置（会触发预检）。"""
        if not 0 <= index < len(self._queue):
            return
        item = self._queue[index]
        self._queue_index = index
        if self._input_path == item.source:
            self._refresh_queue_ui()
            return
        self.set_input_file(item.source)

    def _refresh_queue_ui(self) -> None:
        has_queue = hasattr(self, "queue_list")
        if not has_queue:
            return
        total = len(self._queue)
        self.queue_box.setVisible(total > 1)
        if total <= 1:
            return
        self.queue_list.clear()
        for index in range(total):
            self.queue_list.addItem(QListWidgetItem(self._queue.label(index, human_size)))
        if 0 <= self._queue_index < total:
            self.queue_list.scrollToItem(self.queue_list.item(self._queue_index))
        counts = self._queue.summary()
        done = counts.get(queue.DONE, 0)
        bad = counts.get(queue.FAILED, 0)
        skipped = counts.get(queue.SKIPPED, 0)
        self.queue_hint.setText(
            f"共 {total} 本 · 已完成 {done} 本"
            + (f" · 失败 {bad} 本" if bad else "")
            + (f" · 跳过 {skipped} 本" if skipped else "")
            + (f" · 正在处理第 {self._queue_index + 1} 本" if self._queue_active else "")
        )
        self.queue_clear_btn.setEnabled(not self._queue_active)
        if hasattr(self, "queue_remove_btn"):
            self.queue_remove_btn.setEnabled(not self._queue_active and total > 0)
        if hasattr(self, "queue_retry_btn"):
            retryable = counts.get(queue.FAILED, 0) + counts.get(queue.CANCELLED, 0)
            self.queue_retry_btn.setEnabled(not self._queue_active and retryable > 0)

    def _on_remove_queue_item_clicked(self) -> None:
        if self._queue_active:
            return
        row = self.queue_list.currentRow()
        if row < 0 or row >= len(self._queue):
            self._status.showMessage("请先在清单里选中要移除的书。")
            return
        removed = self._queue.remove_at(row)
        if removed is None:
            return
        self._log(f"[清单] 已移除：{removed.name}")
        if len(self._queue) == 0:
            self._queue_index = -1
        elif self._queue_index >= len(self._queue):
            self._queue_index = len(self._queue) - 1
        if len(self._queue) > 0 and self._input_path == removed.source:
            self._select_queue_item(min(row, len(self._queue) - 1))
        self._refresh_queue_ui()
        self._refresh_all()

    def _on_retry_failed_clicked(self) -> None:
        if self._queue_active:
            return
        reset = self._queue.retry_failed()
        if reset <= 0:
            self._status.showMessage("当前没有失败或已取消的条目。")
            return
        self._log(f"[清单] 已重置 {reset} 本失败/已取消的书为等待状态，可点击“开始”重跑。")
        self._status.showMessage(f"已重置 {reset} 本待重跑。")
        self._refresh_queue_ui()
        self._refresh_all()

    def _on_clear_queue_clicked(self) -> None:
        if self._queue_active:
            self._warn("正在处理", "任务跑着的时候不能清空清单，先取消或等它跑完。")
            return
        self._queue.clear()
        self._queue_index = -1
        self._refresh_queue_ui()
        self._log("[清单] 已清空。")
        self._refresh_all()

    def set_input_file(self, path: Path) -> None:
        path = Path(path)
        if self._state in {"running", "cancelling"}:
            return
        if not paths.is_supported_input(path):
            supported = " / ".join(paths.SUPPORTED_INPUT_SUFFIXES)
            self._warn("文件类型不支持", f"当前只支持 {supported}：\n{path}")
            return
        if not path.is_file():
            self._warn("文件不存在", f"找不到文件：\n{path}")
            return

        self._input_path = path
        if path.suffix.lower() != ".kfx" and self._profile_value() == "kindle":
            idx = self.profile_combo.findData("tablet-balanced")
            if idx >= 0:
                self.profile_combo.setCurrentIndex(idx)
                self._log(f"[模式] {path.suffix.lower()} 漫画自动切换为平板默认保真 CBZ 模式。")
        self.input_edit.setText(str(path))
        try:
            size = path.stat().st_size
            size_text = human_size(size)
        except OSError:
            size_text = "大小未知"
        self.input_info.setText(f"{path.stem} · {size_text} · 页数：读取中…")
        self._precheck_settled = False
        self._total_pages = 0
        self._done_pages = 0
        self.progress.setValue(0)
        self.page_label.setText("第 0 / 0 页")
        self.stage_label.setText("等待开始")

        out_dir = paths.default_output_dir(path, self._profile_value())
        if self._auto_output_dir or not self.output_edit.text().strip():
            self.output_edit.setText(str(out_dir))
        self._refresh_queue_ui()
        self._update_target()
        self._refresh_all()
        self._start_precheck(path)

    def _pick_output_dir(self) -> None:
        start_dir = self.output_edit.text().strip() or (
            str(self._input_path.parent) if self._input_path else str(Path.home())
        )
        chosen = QFileDialog.getExistingDirectory(self, "选择输出目录", start_dir)
        if chosen:
            self._auto_output_dir = False
            self.output_edit.setText(str(paths.format_output_dir(Path(chosen), self._profile_value())))
            self._update_target()
            self._refresh_all()

    def _update_target(self) -> None:
        """根据输入与输出目录算出目标文件，并刷新“已存在”状态。"""
        self._output_path = None
        if self._input_path is not None:
            out_dir_text = self.output_edit.text().strip()
            out_dir = Path(out_dir_text) if out_dir_text else paths.default_output_dir(self._input_path, self._profile_value())
            self._output_path = paths.output_path_for(self._input_path, out_dir, self._profile_value())
            self.target_edit.setText(str(self._output_path))
        else:
            self.target_edit.clear()
        self._refresh_exist_state()

    def _refresh_exist_state(self) -> None:
        path = self._output_path
        if path is None:
            self.exist_label.setText(" ")
            self.exist_label.setObjectName("hint")
            self._restyle(self.exist_label)
            return

        if path.exists():
            try:
                stat = path.stat()
                size_text = human_size(stat.st_size)
                when = time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime))
                text = f"输出已存在（{size_text}，{when}）——需要点“覆盖重做”才会覆盖"
            except OSError:
                text = "输出已存在（读不到大小与时间）——需要点“覆盖重做”才会覆盖"
            self.exist_label.setText(text)
            self.exist_label.setObjectName("stateWarn")
        else:
            self.exist_label.setText("输出文件不存在，可以直接开始")
            self.exist_label.setObjectName("stateOk")
        self._restyle(self.exist_label)

    @staticmethod
    def _restyle(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()

    # ------------------------------------------------------------ 预检

    def _start_precheck(self, path: Path) -> None:
        """后台问 worker 要页数（独立进程，界面不等它）。"""
        if self._prechecker is not None:
            self._prechecker.kill_now()
            self._prechecker.deleteLater()
        checker = WorkerClient(self)
        checker.event.connect(lambda event, who=checker: self._on_precheck_event(event) if self._prechecker is who else None)
        checker.raw.connect(lambda _text: None)
        checker.failed.connect(lambda _text: None)

        def _drop(who: WorkerClient) -> None:
            if self._prechecker is not who:
                return
            if self._prechecker is who:
                self._prechecker = None
            # 预检进程结束了却没给页数：别把“读取中…”永远挂在界面上。
            if not self._precheck_settled:
                self._precheck_seen(0, "预检没能读出页数（文件结构可能不被支持）")
            who.deleteLater()

        checker.finished.connect(lambda _code, who=checker: _drop(who))
        self._prechecker = checker
        self._precheck_path = path
        self._precheck_settled = False
        if not checker.start(["--precheck", str(path)], self._pipeline_override):
            self._precheck_settled = True
            self.input_info.setText(f"{path.stem} · 页数：未知（预检进程未能启动）")

    def _precheck_seen(self, pages: int, message: str) -> None:
        """预检有结论了：要么给出页数，要么明确说“页数未知（原因）”。"""
        self._precheck_settled = True
        path = self._input_path
        if path is None:
            return
        try:
            size_text = human_size(path.stat().st_size)
        except OSError:
            size_text = "大小未知"
        if pages > 0:
            self._total_pages = pages
            self.input_info.setText(f"{path.stem} · {size_text} · 共 {pages} 页")
            self.page_label.setText(f"第 0 / {pages} 页")
            return
        note = " ".join(message.split()) if message else "预检没有给出页数"
        if len(note) > 56:
            note = note[:55] + "…"
        self.input_info.setText(f"{path.stem} · {size_text} · 页数：未知（{note}）")

    def _on_precheck_event(self, event: Mapping[str, Any]) -> None:
        if getattr(self, "_precheck_path", None) != self._input_path:
            return  # 老旧进程的结果，丢掉
        pages = ipc.pages_of(event)
        if pages > 0:
            self._precheck_seen(pages, "")
            return
        if str(event.get("t") or "") != "stage":
            return
        # 只有“明确失败”（ok=False 或带了 message）才当成结论；
        # 正常的“启动”“读取 KFX 结构…”这类过程 stage 不落成“页数未知”。
        message = str(event.get("message") or "")
        if message or event.get("ok") is False:
            self._precheck_seen(0, message or str(event.get("detail") or ""))

    # ------------------------------------------------------------ 开始 / 取消

    @property
    def _batch_mode(self) -> bool:
        """真的是“整批”：清单里不止一本，而且批次正在跑。"""
        return self._queue_active and len(self._queue) > 1

    def _device_value(self) -> str:
        index = self.device_combo.currentIndex()
        if 0 <= index < len(DEVICE_LABELS):
            return DEVICE_LABELS[index][1]
        return "auto"

    def _on_start_clicked(self) -> None:
        self._start(force=False)

    def _on_overwrite_clicked(self) -> None:
        answer = QMessageBox.question(
            self,
            "确认覆盖",
            f"目标文件已存在：\n{self._output_path}\n\n确定覆盖它吗？（不可恢复）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._start(force=True)

    def _validate_start(self) -> Path | None:
        if self._input_path is None or not self._input_path.is_file():
            self._warn("请先选择漫画文件", "还没有选择漫画输入文件。")
            return None
        if not paths.is_supported_input(self._input_path):
            supported = " / ".join(paths.SUPPORTED_INPUT_SUFFIXES)
            self._warn("文件类型不支持", f"只支持 {supported} 文件：\n{self._input_path}")
            return None
        if self._profile_value() == "kindle" and self._input_path.suffix.lower() != ".kfx":
            self._warn(
                "Kindle 模式仅支持 KFX",
                f"Kindle KFX 兼容回写仅支持 .kfx 输入；\n{self._input_path.name} 请切换为平板 CBZ 模式。",
            )
            return None
        out_dir_text = self.output_edit.text().strip()
        problem = output_dir_problem(out_dir_text)
        if problem:
            self._warn("输出目录不可用", problem)
            return None
        out_dir = Path(out_dir_text)
        self._output_path = paths.output_path_for(self._input_path, out_dir, self._profile_value())
        if _same_path(self._output_path, self._input_path):
            self._warn(
                "输出会覆盖输入",
                f"输出路径与输入相同：\n{self._output_path}\n\n请换一个输出目录。",
            )
            return None
        return self._output_path

    def _start(self, force: bool) -> None:
        """开始：清单里有几本就跑几本；只有一本时和原来的单本流程一样。"""
        if self._scanner or self._state in {"running", "cancelling"} or self._batch_starting:
            return
        if self._input_path is None:
            self._warn("请先选择漫画文件", "还没有选择 .kfx 输入文件。")
            return
        if len(self._queue) == 0:
            self._queue.add([self._input_path])
        if self._queue.index_of(self._input_path) < 0:
            # 手动换过输入、或清单被清空过：把它补排进去，别让“开始”什么都不做
            self._queue.add([self._input_path])
        if len(self._queue) == 0:
            self._warn("清单是空的", "没有可以处理的 .kfx 文件。")
            return
        if force:
            self._queue.add([self._input_path])
        if self._queue.first_pending() < 0:
            self._status.showMessage("清单里的书都跑完了；想再跑一遍就重新拖进来。")
            self._log("[清单] 都处理过了。想重跑，把文件重新拖进窗口即可（会重新排队）。")
            return

        self._overwrite_target = (self._input_path, self._output_path) if force else None
        pending_indices = [i for i, item in enumerate(self._queue) if item.state == queue.PENDING]
        if len(pending_indices) > 1 and not force:
            self._launch_batch(pending_indices)
            return
        self._queue_active = True
        self._queue_index = -1
        self._queue_start_deadline = time.time() + 20.0
        self._batch_starting = True
        self._refresh_queue_ui()
        self._refresh_all()
        self._queue_advance()

    def _cleanup_batch_manifest(self) -> None:
        path = getattr(self, "_batch_manifest_path", None)
        self._batch_manifest_path = None
        if path is not None:
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass

    def _launch_batch(self, pending_indices: list[int]) -> None:
        """多本清单使用单常驻工作进程顺序执行，全程复用已加载的 GPU 模型。"""
        import json
        import tempfile

        out_dir_text = self.output_edit.text().strip()
        problem = output_dir_problem(out_dir_text)
        if problem:
            self._warn("输出目录不可用", problem)
            return
        out_dir = Path(out_dir_text)
        profile = self._profile_value()
        device = self._device_value()
        encoding = str(self.encoding_combo.currentData())

        entries: list[dict[str, Any]] = []
        for idx in pending_indices:
            item = self._queue[idx]
            src = item.source
            out = paths.output_path_for(src, out_dir, profile)
            if _same_path(out, src):
                self._queue.mark(idx, queue.FAILED, "输出与输入路径相同")
                continue
            force_item = self._overwrite_target == (src, out)
            if force_item:
                self._overwrite_target = None
            entries.append(
                {
                    "index": idx,
                    "input": str(src),
                    "output": str(out),
                    "output_dir": str(out.parent),
                    "device": device,
                    "encoding": encoding,
                    "profile": profile,
                    "force": force_item,
                }
            )
        if not entries:
            self._refresh_queue_ui()
            self._refresh_all()
            self._warn("没有可启动的条目", "请检查输入文件与输出目录设置。")
            return

        self._cleanup_batch_manifest()
        manifest_dir = paths.LOGS if paths.LOGS.exists() else Path(tempfile.gettempdir())
        try:
            manifest_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            manifest_dir = Path(tempfile.gettempdir())
        manifest_path = manifest_dir / f".batch-{int(time.time())}-{os.getpid()}.json"
        manifest_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        self._batch_manifest_path = manifest_path

        self._queue_active = True
        self._batch_worker_mode = True
        self._batch_starting = False
        self._awaiting_precheck = False
        self._queue_index = entries[0]["index"]
        self._failed_pages = []
        self._error_shown = False
        self._stderr_tail.clear()
        self._done_pages = 0
        self._total_pages = 0
        self._last_output = None
        self._log_path = None
        self._job_settled = False

        if self._worker is not None:
            self._worker.deleteLater()
        self._worker = WorkerClient(self)
        self._worker.event.connect(self._on_event)
        self._worker.raw.connect(self._on_raw_line)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.finished.connect(self._on_worker_finished)

        args: list[str] = [
            "--batch",
            str(manifest_path),
            "--device",
            device,
            "--encoding",
            encoding,
            "--profile",
            profile,
        ]
        self.log_path_label.setText("日志文件：启动中…")
        self.progress.setValue(0)
        self.stage_label.setText(f"批量模式：正在启动工作进程（共 {len(entries)} 本，跨书复用 GPU 模型）…")
        self.page_label.setText(f"第 1 / {len(self._queue)} 本")
        self._set_state("running")
        self._refresh_queue_ui()
        self._log("=" * 52)
        self._log(f"[清单] 启动常驻批量进程：共 {len(entries)} 本（全程复用 GPU 模型）")
        if not self._worker.start(args, self._pipeline_override):
            self._batch_worker_mode = False
            self._cleanup_batch_manifest()
            self._set_state("failed")
            self._queue_active = False
            self._refresh_queue_ui()
            self._refresh_all()

    def _queue_advance(self) -> None:
        """找下一本排队中的书，切到它、等预检、然后真正启动。"""
        if not self._queue_active:
            return
        if self._awaiting_precheck:
            # 已经在等某一本的预检，别被重复的“开始”再点一次带出第二条启动链
            return
        start = 0 if self._queue_index < 0 else self._queue_index + 1
        index = self._queue.first_pending(start)
        if index < 0:
            self._finish_batch()
            return

        self._queue_index = index
        self._queue_start_deadline = time.time() + 20.0
        item = self._queue[index]
        if len(self._queue) > 1:
            self._log(f"[清单] 第 {index + 1}/{len(self._queue)} 本：{item.name}")
        if self._input_path != item.source:
            self.set_input_file(item.source)
        self._refresh_queue_ui()
        self._refresh_all()
        self._awaiting_precheck = True
        self._precheck_then_start()

    def _precheck_then_start(self) -> None:
        """等这一本的页数预检落地再启动——这样 --expect-pages 这道保险对每本都有效。"""
        if not self._queue_active:
            return
        if self._precheck_settled or time.time() >= self._queue_start_deadline:
            if not self._precheck_settled:
                self._log("[清单] 预检 20 秒没给结果，先按未知页数开始。", "warn")
            self._launch()
            return
        self._status.showMessage(f"正在确认页数（第 {self._queue_index + 1} 本）…")
        QTimer.singleShot(120, self._precheck_then_start)

    def _batch_skip(self, state: str, message: str) -> None:
        """这一本不跑了（跳过/失败）：记一笔，接着下一本。"""
        if not self._queue_active:
            return
        self._awaiting_precheck = False
        if 0 <= self._queue_index < len(self._queue):
            self._queue.mark(self._queue_index, state, message)
        self._refresh_queue_ui()
        self._log(f"[清单] {self._input_path.name if self._input_path else '?'}：{message}")
        if len(self._queue) <= 1:
            # 只有一本时没有「整批汇总」可看，跳过/失败必须当面说一声
            self._warn("这一本没有开始", message)
        QTimer.singleShot(80, self._queue_advance)

    def _settle_queue_item(self) -> None:
        """工作进程结束后，把结果记到清单上，再决定是否继续下一本。"""
        if not self._queue_active or self._queue_index < 0 or getattr(self, "_job_settled", False):
            return
        self._job_settled = True
        if self._state == "done":
            size = 0
            try:
                if self._last_output is not None and self._last_output.exists():
                    size = self._last_output.stat().st_size
            except OSError:
                size = 0
            note = f"完成（{len(self._failed_pages)} 页保留原图）" if self._failed_pages else ""
            self._queue.mark(
                self._queue_index,
                queue.DONE,
                note,
                output_bytes=size,
                seconds=self._last_result_seconds,
                pages=self._total_pages,
            )
        elif self._state == "cancelled":
            self._queue.mark(self._queue_index, queue.CANCELLED, "已取消")
            left = self._queue.cancel_rest(self._queue_index + 1)
            if left:
                self._log(f"[清单] 剩下的 {left} 本一并取消。")
            self._queue_active = False
            self._refresh_queue_ui()
            self._refresh_all()
            return
        else:
            self._queue.mark(self._queue_index, queue.FAILED, "失败")
        self._refresh_queue_ui()
        QTimer.singleShot(150, self._queue_advance)

    def _finish_batch(self) -> None:
        self._queue_active = False
        self._batch_starting = False
        self._awaiting_precheck = False
        counts = self._queue.summary()
        self._refresh_queue_ui()
        self._refresh_all()
        total = counts["total"]
        if total <= 1:
            return
        text = (
            f"共 {total} 本：成功 {counts[queue.DONE]} 本"
            f"，跳过 {counts[queue.SKIPPED]} 本，失败 {counts[queue.FAILED]} 本"
            f"，用时 {human_duration(counts['seconds'])}"
        )
        self._log(f"[清单] {text}")
        self._status.showMessage(text)
        if counts[queue.FAILED]:
            failed = [
                f"{index + 1}. {item.name}"
                for index, item in enumerate(self._queue)
                if item.state == queue.FAILED
            ]
            extra = "\n\n没成功的：" + "、".join(failed[:5])
            if len(failed) > 5:
                extra += f" 等 {len(failed)} 本"
            extra += "\n修好后可以只把它们重新拖进来。"
            # 收尾时用模态框，别让用户以为"窗口没反应"
            QMessageBox.warning(self, "有几本没成功", text + extra)
        else:
            QMessageBox.information(self, "整批处理完了", text)

    def _launch(self) -> None:
        self._batch_starting = False
        self._awaiting_precheck = False
        output = self._validate_start()
        if output is None:
            if self._queue_active:
                self._batch_skip(queue.FAILED, "输入或输出不合法，没有开始")
            return
        assert self._input_path is not None

        force = self._overwrite_target == (self._input_path, output)
        if force:
            self._overwrite_target = None
        if output.exists() and not force:
            if self._queue_active:
                self._batch_skip(queue.SKIPPED, "输出已存在，没有覆盖")
                return
            self._refresh_exist_state()
            self._status.showMessage("目标文件已存在，请点“覆盖重做”确认。")
            self.overwrite_btn.setFocus()
            return

        if self._queue_active and 0 <= self._queue_index < len(self._queue):
            self._queue.mark(self._queue_index, queue.RUNNING)
        self._failed_pages = []

        if self._worker is not None:
            self._worker.deleteLater()
        self._worker = WorkerClient(self)
        self._worker.event.connect(self._on_event)
        self._worker.raw.connect(self._on_raw_line)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.finished.connect(self._on_worker_finished)

        args: list[str] = [
            "--input",
            str(self._input_path),
            "--output",
            str(output),
            "--output-dir",
            str(output.parent),
            "--device",
            self._device_value(),
            "--encoding",
            str(self.encoding_combo.currentData()),
            "--profile",
            self._profile_value(),
        ]
        if force:
            args.append("--force")
        if self._total_pages > 0:
            args.extend(["--expect-pages", str(self._total_pages)])

        self._error_shown = False
        self._stderr_tail.clear()
        self._done_pages = 0
        self._last_output = None
        self._log_path = None
        self.log_path_label.setText("日志文件：启动中…")
        self.progress.setValue(0)
        self.stage_label.setText("正在启动工作进程…")
        self.page_label.setText(f"第 0 / {self._total_pages or 0} 页")
        self._job_settled = False
        self._set_state("running")
        self._log("=" * 52)
        self._log(f"开始任务（{'覆盖' if force else '正常'}）：{self._input_path.name}")
        self._log(f"命令行：{worker_python().name} -u -X utf8 worker.py {' '.join(args)}")

        if not self._worker.start(args, self._pipeline_override):
            self._set_state("failed")
            self._settle_queue_item()
            return  # 具体原因由 failed 信号弹窗

    def _on_cancel_clicked(self) -> None:
        if self._state != "running" or self._worker is None:
            return
        self._state = "cancelling"
        self.stage_label.setText("正在取消…（当前页结束后停止，缓存保留）")
        self._status.showMessage("已发送取消请求，等待工作进程退出…")
        if self._queue_active:
            left = self._queue.cancel_rest(self._queue_index + 1)
            if left:
                self._log(f"[清单] 已经取消掉后面 {left} 本。")
            self._refresh_queue_ui()
        if not self._worker.cancel():
            self._log("[界面] 取消请求发送失败，进程可能已经退出。")
        self._refresh_buttons()

    # ------------------------------------------------------------ 事件处理

    def _on_event(self, event: Mapping[str, Any]) -> None:
        kind = str(event.get("t") or "")
        if kind == "log":
            level, text = ipc.log_text(event)
            self._log(text, level)
        elif kind == "stage":
            self._handle_stage(event)
        elif kind == "progress":
            self._handle_progress(event)
        elif kind == "page":
            self._handle_page(event)
        elif kind == "result":
            self._handle_result(event)
        elif kind == "error":
            self._handle_error(event)
        elif kind == "cancelled":
            self._handle_cancelled(event)
        elif kind == "batch_item":
            self._handle_batch_item(event)
        elif kind == "batch_done":
            self._handle_batch_done(event)
        else:
            # 未知 t：只记日志，绝不影响状态机
            self._log(f"[未知事件] {ipc.format_event(event)}", "warn")

        log_file = event.get("log_file")
        if log_file and not self._log_path:
            self._set_log_path(Path(str(log_file)))

    def _handle_stage(self, event: Mapping[str, Any]) -> None:
        name = str(event.get("name") or STAGE_FALLBACK)
        detail = str(event.get("detail") or "")
        pages = ipc.pages_of(event)
        if pages > 0:
            self._total_pages = pages
        label = f"{name} · {detail}" if detail else name
        if self._batch_worker_mode and 0 <= self._queue_index < len(self._queue):
            label = f"[第 {self._queue_index + 1}/{len(self._queue)} 本] {label}"
        self.stage_label.setText(label)
        self._log(ipc.format_event(event))
        if self._total_pages > 0:
            self.page_label.setText(f"第 {self._done_pages} / {self._total_pages} 页")

    def _handle_progress(self, event: Mapping[str, Any]) -> None:
        ratio = ipc.progress_ratio(event)
        if ratio is not None:
            value = int(round(ratio * 100))
            # 只前进不后退：预检/缓存命中会让比例抖动，进度条不该倒退
            if value > self.progress.value():
                self.progress.setValue(min(100, value))
        pages = ipc.pages_of(event)
        if pages > 0:
            self._total_pages = pages
        page = ipc.page_of(event)
        if page > 0:
            self._done_pages = max(self._done_pages, min(page, self._total_pages or page))
        if self._total_pages > 0:
            self.page_label.setText(f"第 {self._done_pages} / {self._total_pages} 页")
        # 进度事件很密（每页两条），只按 10% 一档记日志，避免刷屏
        bucket = self.progress.value() // 10
        if bucket != self._last_progress_bucket:
            self._last_progress_bucket = bucket
            self._log(f"[进度] {self.progress.value()}%")

    def _handle_page(self, event: Mapping[str, Any]) -> None:
        index = ipc.as_int(event.get("index"), ipc.page_of(event))
        pages = ipc.pages_of(event)
        if pages > 0:
            self._total_pages = pages
        if index > 0:
            self._done_pages = index
        if self._total_pages > 0:
            self.page_label.setText(f"第 {self._done_pages} / {self._total_pages} 页")
            ratio = self._done_pages / float(self._total_pages)
            value = int(round((0.05 + 0.85 * ratio) * 100))
            self.progress.setValue(max(self.progress.value(), min(99, value)))
            eta = ipc.as_float(event.get("eta"))
            eta_text = f" · 剩余约 {human_duration(eta)}" if eta >= 1 else ""
            prefix = f"[第 {self._queue_index + 1}/{len(self._queue)} 本] " if self._batch_worker_mode else ""
            self.stage_label.setText(
                f"{prefix}增强页面 · 第 {self._done_pages}/{self._total_pages} 页{eta_text}"
            )
        cached = "缓存命中" if ipc.as_bool(event.get("cached")) else "已计算"
        regions = ipc.as_int(event.get("regions"))
        seconds = ipc.as_float(event.get("seconds"))
        self._log(
            f"[页 {index}/{self._total_pages or '?'}] {cached}，文字框 {regions}，{seconds:.1f}s",
            "debug",
        )

    def _handle_result(self, event: Mapping[str, Any]) -> None:
        ok = ipc.as_bool(event.get("ok"), True)
        output = str(event.get("output") or self._output_path or "")
        if not ok:
            self._handle_error({"t": "error", "message": "流水线报告失败。", "detail": str(event)})
            return
        self._last_output = Path(output) if output else self._output_path
        self.progress.setValue(100)
        self.stage_label.setText("完成")
        pages = ipc.pages_of(event)
        if pages > 0:
            self._total_pages = pages
            self._done_pages = pages
            self.page_label.setText(f"第 {pages} / {pages} 页")
        size_text = human_size(ipc.as_int(event.get("bytes"), 0)) if event.get("bytes") else "大小未知"
        seconds = ipc.as_float(event.get("seconds"))
        self._last_result_seconds = seconds
        elapsed = f"，耗时 {seconds:.0f}s" if seconds > 0 else ""
        self._log(f"[完成] {output}（{size_text}{elapsed}）")
        self._failed_pages = [
            int(value) for value in (event.get("failed_pages") or []) if str(value).isdigit()
        ]
        if self._failed_pages:
            preview = "、".join(str(value) for value in self._failed_pages[:12])
            more = "…" if len(self._failed_pages) > 12 else ""
            self._log(
                f"[注意] {len(self._failed_pages)} 页没增强成功，保留了原图：第 {preview}{more} 页",
                "warning",
            )
            self._status.showMessage(f"完成，{len(self._failed_pages)} 页保留原图")
        else:
            self._status.showMessage("完成")
        self._set_state("done")
        if not self._batch_mode:  # 整批跑的时候不一本一本弹“完成”，最后统一报
            self._notify_done(output, size_text)

    def _handle_error(self, event: Mapping[str, Any]) -> None:
        message = str(event.get("message") or "未知错误")
        detail = str(event.get("detail") or "")
        log_file = event.get("log_file")
        if log_file and not self._log_path:
            self._set_log_path(Path(str(log_file)))
        self._log(f"[错误] {message}", "error")
        if detail:
            for line in str(detail).splitlines()[-12:]:
                self._log("    " + line, "error")
        self._set_state("failed")
        self._status.showMessage("失败")
        if not self._batch_mode:  # 整批跑：失败也先记进清单，别用弹窗把队列卡住
            self._show_error("任务失败", message, detail)

    def _handle_cancelled(self, event: Mapping[str, Any]) -> None:
        # 流水线有时只报 0（它那边“没发布”，但界面上页数已经走过来了）：
        # 取两者最大值，别让用户看到“已完成 0 页”而进度条明明走过。
        pages_done = max(ipc.as_int(event.get("pages_done"), 0), self._done_pages)
        self._log(f"[取消] 已完成 {pages_done} 页；缓存保留，可直接重新开始。")
        self.stage_label.setText(f"已取消（完成 {pages_done} 页，缓存保留）")
        self._set_state("cancelled")
        self._status.showMessage("已取消")

    def _handle_batch_item(self, event: Mapping[str, Any]) -> None:
        idx = ipc.as_int(event.get("index"), -1)
        state = str(event.get("state") or "")
        if not 0 <= idx < len(self._queue):
            return
        item = self._queue[idx]
        if state == "running":
            self._queue_index = idx
            self._queue.mark(idx, queue.RUNNING)
            self._input_path = item.source
            self.input_edit.setText(str(item.source))
            out_str = str(event.get("output") or "")
            if out_str:
                self._output_path = Path(out_str)
                self.target_edit.setText(out_str)
            self._total_pages = 0
            self._done_pages = 0
            self._last_progress_bucket = -1
            self.progress.setValue(0)
            self.stage_label.setText(f"[第 {idx + 1}/{len(self._queue)} 本] 开始处理：{item.name}")
            self.page_label.setText(f"第 {idx + 1} / {len(self._queue)} 本")
            self._log(f"[清单] 第 {idx + 1}/{len(self._queue)} 本：{item.name}")
        elif state == "done":
            out_str = str(event.get("output") or "")
            if out_str:
                self._last_output = Path(out_str)
            failed_pages = [int(v) for v in (event.get("failed_pages") or []) if str(v).isdigit()]
            note = f"完成（{len(failed_pages)} 页保留原图）" if failed_pages else ""
            self._queue.mark(
                idx,
                queue.DONE,
                note,
                output_bytes=ipc.as_int(event.get("bytes"), 0),
                seconds=ipc.as_float(event.get("seconds"), 0.0),
                pages=ipc.as_int(event.get("pages"), 0),
            )
            self.progress.setValue(100)
        elif state == "skipped":
            self._queue.mark(idx, queue.SKIPPED, str(event.get("message") or "已跳过"))
        elif state == "cancelled":
            self._queue.mark(idx, queue.CANCELLED, str(event.get("message") or "已取消"))
        else:
            self._queue.mark(idx, queue.FAILED, str(event.get("message") or "失败"))
        self._refresh_queue_ui()

    def _handle_batch_done(self, event: Mapping[str, Any]) -> None:
        cancelled = ipc.as_bool(event.get("cancelled"), False)
        self._cleanup_batch_manifest()
        self._batch_worker_mode = False
        self._job_settled = True
        if cancelled:
            self._set_state("cancelled")
            self.stage_label.setText("批量任务已取消")
            self._queue_active = False
            self._refresh_queue_ui()
            self._refresh_all()
        else:
            self.progress.setValue(100)
            self.stage_label.setText("批量任务完成")
            self._set_state("done")
            self._finish_batch()

    def _on_raw_line(self, text: str) -> None:
        if not text.strip():
            return
        self._stderr_tail.append(text)
        del self._stderr_tail[:-40]
        self._log(text, "debug" if not text.startswith("[stderr]") else "warn")

    def _on_worker_failed(self, message: str) -> None:
        self._log(f"[错误] {message}", "error")
        self._set_state("failed")
        self._show_error("工作进程未能启动", message, "")
        self._settle_queue_item()

    def _on_worker_finished(self, code: int) -> None:
        self._grace_reset()
        if self._closing:
            # 用户已经在关窗：这时候再弹「工作进程异常退出」纯属在自己脸上抹灰，
            # 进程是被我们自己 kill 掉的，静默收尾就好。
            self._log(f"[界面] 关窗时结束工作进程，退出代码 {code}，不再提示。")
            self._state = "cancelled"
            self._refresh_all()
            return
        if self._state in {"done", "failed", "cancelled", "cancelling"}:
            # 事件里已经给出结论，这里只补齐按钮状态
            if self._state == "cancelling":
                self._state = "cancelled"
                self.stage_label.setText("已取消")
            code = 0 if self._state == "done" else code
        else:
            if code == 0:
                self._state = "done"
                self.stage_label.setText("完成")
                self.progress.setValue(100)
            elif code == 2:
                self._state = "cancelled"
                self.stage_label.setText("已取消")
            elif code == 3:
                self._state = "failed"
                self.stage_label.setText("校验失败")
            else:
                self._state = "failed"
                self.stage_label.setText(f"异常退出（代码 {code}）")

        if self._state == "failed" and not self._error_shown and not self._batch_mode:
            tail = "\n".join(self._stderr_tail[-12:])
            self._show_error(
                "工作进程异常退出",
                f"退出代码 {code}。任务没有完成。" + (f"\n\n最后输出：\n{tail}" if tail else ""),
                tail,
            )
        self._log(f"[界面] 工作进程结束，退出代码 {code}。")
        if self._batch_worker_mode:
            self._cleanup_batch_manifest()
            self._batch_worker_mode = False
            if 0 <= self._queue_index < len(self._queue) and self._queue[self._queue_index].state == queue.RUNNING:
                self._queue.mark(self._queue_index, queue.CANCELLED if self._state == "cancelled" else queue.FAILED, f"进程退出（代码 {code}）")
            if self._state == "cancelled":
                self._queue.cancel_rest(self._queue_index + 1)
                self._queue_active = False
                self._refresh_queue_ui()
                self._refresh_all()
            else:
                self._finish_batch()
            return
        self._refresh_all()
        self._settle_queue_item()

    def _grace_reset(self) -> None:
        if self._worker is not None:
            self._worker.dismiss_watchdog()

    # ------------------------------------------------------------ 状态与按钮

    def _set_state(self, state: str) -> None:
        self._state = state
        self._refresh_all()

    def _refresh_all(self) -> None:
        self._refresh_exist_state()
        self._refresh_buttons()

    def _refresh_buttons(self) -> None:
        running = self._scanner is not None or self._state in {"running", "cancelling"}
        self.queue_clear_btn.setEnabled(not running and not self._queue_active)
        if hasattr(self, "queue_remove_btn"):
            self.queue_remove_btn.setEnabled(not running and not self._queue_active and len(self._queue) > 0)
        if hasattr(self, "queue_retry_btn"):
            counts = self._queue.summary()
            retryable = counts.get(queue.FAILED, 0) + counts.get(queue.CANCELLED, 0)
            self.queue_retry_btn.setEnabled(not running and not self._queue_active and retryable > 0)
        has_input = self._input_path is not None and self._input_path.is_file()
        exists = self._output_path is not None and self._output_path.exists()
        batch = len(self._queue) > 1

        self.input_edit.setEnabled(not running)
        self.browse_input_btn.setEnabled(not running)
        self.browse_folder_btn.setEnabled(not running)
        self.output_edit.setEnabled(not running)
        self.browse_output_btn.setEnabled(not running)
        self.device_combo.setEnabled(not running)
        self.encoding_combo.setEnabled(not running and self._profile_value() == "kindle")
        self.encoding_combo.setVisible(self._profile_value() == "kindle")
        self.encoding_label.setVisible(self._profile_value() == "kindle")
        self.profile_combo.setEnabled(not running)
        self.clean_cache_btn.setEnabled(not running)
        # 多本时“开始”整批跑：即使当前这一本输出已存在，也点得动（那一本会被跳过）
        self.start_btn.setEnabled(has_input and not running and (batch or not exists))
        self.overwrite_btn.setVisible(exists and not running)
        self.overwrite_btn.setEnabled(exists and not running and has_input)
        self.cancel_btn.setEnabled(self._state == "running")
        target = self._last_output or (self._output_path if self._output_path and self._output_path.exists() else None)
        # 跑的时候不给开：打开的是上一轮旧文件，看着像新一轮已经出成果了
        self.open_btn.setEnabled(bool(target and Path(target).exists()) and not running)

    def _toggle_log(self) -> None:
        visible = self.log_toggle.isChecked()
        self.log_edit.setVisible(visible)
        self.log_toggle.setText("收起日志 ▲" if visible else "展开日志 ▼")

    # ------------------------------------------------------------ 日志面板

    def _log(self, text: str, level: str = "info") -> None:
        if not text:
            return
        stamp = time.strftime("%H:%M:%S")
        for line in str(text).splitlines() or [""]:
            if level == "error":
                prefix = "!! "
            elif level == "warn":
                prefix = "!  "
            else:
                prefix = "   "
            self.log_edit.appendPlainText(f"{stamp} {prefix}{line}")
        bar = self.log_edit.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _set_log_path(self, path: Path) -> None:
        path = Path(path)
        if path == self._log_path:
            return
        self._log_path = path
        self.log_path_label.setText(f"日志文件：{elide_path(path)}")
        self.log_path_label.setToolTip(str(path))
        self._log(f"日志文件：{path}")  # 面板里留一份完整路径，日志可复制

    def _on_clean_cache_clicked(self) -> None:
        if self._scanner or self._state in {"running", "cancelling"}:
            return
        self._status.showMessage("正在扫描旧版缓存…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            QApplication.processEvents()
            preview = cache.prune_obsolete_cache(paths.CACHE, config.PIPELINE_VERSION, dry_run=True)
        finally:
            QApplication.restoreOverrideCursor()
        if preview["entries_obsolete"] <= 0:
            self._status.showMessage("没有发现旧版失效缓存。")
            QMessageBox.information(
                self,
                "清理旧缓存",
                f"当前没有需要清理的旧版缓存。\n当前版本（{preview['current_version']}）已保留 {preview['entries_kept']} 页缓存。",
            )
            return
        prompt = (
            f"扫描到 {preview['entries_obsolete']} 页旧版失效缓存（共 {human_size(preview['bytes_freed'])}，"
            f"可移除空目录 {preview['books_removed']} 个）。\n"
            f"当前版本（{preview['current_version']}）的 {preview['entries_kept']} 页缓存将完整保留"
            + (f"，另有 {preview['books_locked']} 本正在占用已跳过" if preview["books_locked"] else "")
            + "。\n\n确定清理这些旧版缓存吗？"
        )
        answer = QMessageBox.question(
            self,
            "确认清理旧缓存",
            prompt,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            self._status.showMessage("已取消清理旧缓存。")
            return
        self._status.showMessage("正在清理旧版缓存…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            QApplication.processEvents()
            result = cache.prune_obsolete_cache(paths.CACHE, config.PIPELINE_VERSION, dry_run=False)
        finally:
            QApplication.restoreOverrideCursor()
        msg = (
            f"已清理 {result['entries_obsolete']} 页旧版缓存，释放 {human_size(result['bytes_freed'])}"
            f"（移除空目录 {result['books_removed']} 个，保留当前版本 {result['entries_kept']} 页）。"
        )
        if result["failed_files"]:
            msg += f" 另有 {result['failed_files']} 个文件未能删除。"
        self._log(f"[缓存] {msg}")
        self._status.showMessage(msg)
        QMessageBox.information(self, "旧缓存已清理", msg)

    def _on_open_log_clicked(self) -> None:
        target = self._log_path
        if target is None or not Path(target).exists():
            target = paths.LOGS
        paths.LOGS.mkdir(parents=True, exist_ok=True)
        reveal_in_explorer(Path(target))

    def _on_open_output_clicked(self) -> None:
        target = self._last_output or self._output_path
        if target is None:
            self._warn("还没有输出", "完成一次任务后才能打开输出文件夹。")
            return
        if not Path(target).exists():
            self._warn("输出文件不存在", f"找不到：\n{target}")
            return
        reveal_in_explorer(Path(target))

    # ------------------------------------------------------------ 提示框

    def _warn(self, title: str, message: str, detail: str = "") -> None:
        """提示框一律用模态静态方法：非模态的 show() 会被用户直接看漏。"""
        text = f"{message}\n\n{detail}" if detail else message
        QMessageBox.warning(self, title, text)

    def _show_error(self, title: str, message: str, detail: str = "") -> None:
        if self._closing:
            # 正在关窗，再弹一个错误框只会挡住退出；写进日志就够了。
            self._log(f"!! {title}：{message.splitlines()[0] if message else ''}")
            return
        self._error_shown = True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle(title)
        text = message
        if self._log_path is not None:
            text += f"\n\n日志文件：{self._log_path}"
            open_log = box.addButton("打开日志文件夹", QMessageBox.ButtonRole.ActionRole)
        else:
            open_log = None
        box.setText(text)
        if detail:
            box.setDetailedText(detail)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.setModal(False)
        box.show()
        if open_log is not None:
            open_log.clicked.connect(self._on_open_log_clicked)

    def _notify_done(self, output: str, size_text: str) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("完成")
        box.setText(f"增强完成。\n\n{output}\n{size_text}")
        open_btn = box.addButton("打开输出文件夹", QMessageBox.ButtonRole.ActionRole)
        box.addButton("关闭", QMessageBox.ButtonRole.AcceptRole)
        box.setModal(False)
        box.show()
        open_btn.clicked.connect(self._on_open_output_clicked)

    # ------------------------------------------------------------ 关闭

    def closeEvent(self, event) -> None:  # noqa: N802, ANN001
        worker_running = self._worker is not None and self._worker.is_running()
        # 已拿到 result/error/cancelled 的进程只是在收尾，这时候弹窗问人纯属添乱，
        # 直接等它自己退干净；只有真在跑（running/cancelling）才值得确认。
        genuinely_working = worker_running and self._state in {"running", "cancelling"}
        if genuinely_working:
            answer = QMessageBox.question(
                self,
                "任务正在运行",
                "任务还没结束，退出会中断它（已完成的缓存会保留）。确定退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._closing = True
            self._worker.kill_now()
        if self._worker is not None:
            # 不管状态机说没说“结束”，都等进程真退干净再走，避免 Qt 在收尾时
            # 销毁一个还没退出的 QProcess（那会在控制台留下 "Destroyed while process
            # is still running"）。torch 收尾有时要好几秒，所以分片等到真的没了。
            if self._closing and not self._worker.stop_and_wait(30000):
                self._log("[界面] 工作进程没能在 30 秒内退出，先关界面。")
            elif not self._closing:
                self._worker.wait_for_finish(8000)
        self._closing = True
        if self._scanner is not None:
            self._scanner.stop_and_wait(5000)
        if self._prechecker is not None:
            self._prechecker.stop_and_wait(5000)
        event.accept()


# ---------------------------------------------------------------- 离屏截图


def _preview_font_dir() -> str:
    """离屏插件不自带字体，中文会全画成方框；把系统字体目录告诉它。"""
    if not (os.environ.get("QT_QPA_PLATFORM") or "").strip().lower().startswith(("offscreen", "minimal")):
        return ""
    if os.environ.get("QT_QPA_FONTDIR"):
        return ""
    root = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or ""
    fonts = Path(root) / "Fonts" if root else None
    return str(fonts) if fonts is not None and fonts.is_dir() else ""


def capture_preview(target: str | Path, mode: str = "running") -> Path:
    """离屏渲染一张界面图，用于文档与回归（不弹真窗口、不抢焦点）。

    mode: "running" 演示跑到一半；"exists" 演示输出已存在、开始按钮被禁用。
    默认走原生 windows 平台插件（自带中文字体），靠 WA_DontShowOnScreen
    让窗口只活在内存里；如果调用方强制了 offscreen，就补一个字体目录。
    """
    font_dir = _preview_font_dir()
    if font_dir:
        os.environ["QT_QPA_FONTDIR"] = font_dir
    import tempfile

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    app = create_application(["kfx-preview"])

    sample = Path(tempfile.gettempdir()) / "漫画样例" / "风之谷 第1卷.kfx"
    sample.parent.mkdir(parents=True, exist_ok=True)
    if not sample.exists():
        sample.write_bytes(b"KFX sample placeholder\n" * 4096)

    window = MainWindow()
    window.input_edit.setText(str(sample))
    window._input_path = sample  # noqa: SLF001 - 预览专用
    window._total_pages = 95  # noqa: SLF001
    window.input_info.setText(f"{sample.stem} · {human_size(sample.stat().st_size)} · 共 95 页")
    out_dir = paths.default_output_dir(sample)
    window.output_edit.setText(str(out_dir))
    window._update_target()  # noqa: SLF001
    output_path = window._output_path  # noqa: SLF001

    # 上一次截图可能留下了占位输出；只在临时目录里清理，别动真文件
    if output_path is not None and output_path.exists():
        in_temp = str(output_path).lower().startswith(str(Path(tempfile.gettempdir())).lower())
        if in_temp:
            try:
                output_path.unlink()
                window._refresh_exist_state()  # noqa: SLF001 - 标签不能停留在“已存在”
            except OSError:
                pass

    window.log_edit.clear()
    if mode == "exists":
        out_dir.mkdir(parents=True, exist_ok=True)
        assert output_path is not None  # noqa: SLF001
        output_path.write_bytes(b"existing output\n" * 200000)
        window._state = "idle"  # noqa: SLF001
        window.progress.setValue(0)
        window.stage_label.setText("等待开始")
        window.page_label.setText("第 0 / 95 页")
        window._refresh_all()  # noqa: SLF001
        window._log("输出已存在：需要点“覆盖重做”才会覆盖。", "warn")  # noqa: SLF001
    else:
        window._state = "running"  # noqa: SLF001
        window._set_log_path(paths.LOGS / "20261113-040000-风之谷 第1卷.log")  # noqa: SLF001
        window._log("=" * 52)  # noqa: SLF001
        window._log(f"开始任务（正常）：{sample.name}")  # noqa: SLF001
        window._log(f"命令行：{worker_python().name} -u -X utf8 worker.py … --expect-pages 95")  # noqa: SLF001
        for event in (
            {"t": "log", "text": "推理设备：auto（CUDA 可用，显存 6.8 GB / 8.0 GB）"},
            {"t": "stage", "name": "预检", "detail": "共 95 页", "pages": 95},
            {"t": "progress", "value": 0.05, "pages": 95},
        ):
            window._on_event(event)  # noqa: SLF001
        for index in range(36, 41):
            window._on_event(  # noqa: SLF001
                {
                    "t": "page",
                    "index": index,
                    "pages": 95,
                    "cached": index == 38,
                    "regions": 18 + index % 9,
                    "seconds": 0.0 if index == 38 else 11.6 + (index % 5) * 0.4,
                }
            )
        window._refresh_buttons()  # noqa: SLF001
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(940, 760)
    window.ensurePolished()
    window.show()  # 只为触发布局，WA_DontShowOnScreen 保证屏幕上什么都不出现
    for _ in range(10):
        app.processEvents()
    pixmap = window.grab()
    saved = pixmap.save(str(target))
    window.close()
    app.processEvents()
    if not saved or not target.is_file() or target.stat().st_size == 0:
        raise RuntimeError(f"界面截图保存失败：{target}")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    app = create_application(list(argv or sys.argv))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

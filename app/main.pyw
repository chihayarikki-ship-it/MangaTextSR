# -*- coding: utf-8 -*-
"""图形界面入口（双击文件名以 .pyw 结尾，由 pythonw.exe 打开，不弹控制台）。

只做三件事：把工程根放进 sys.path、把未捕获异常变成中文提示框、打开主窗口。
所有业务逻辑都在 app\\gui.py 与子进程 worker.py 里。
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for entry in (str(ROOT), str(ROOT / "runtime")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("KFXTOOL_UTF8", "1")


def _install_excepthook() -> None:
    """未捕获异常 → 中文提示框（含日志文件位置），否则 pythonw 下静默消失。"""

    def _hook(exc_type, exc, tb):  # noqa: ANN001
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        detail = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            app = QApplication.instance()
            if app is None:
                app = QApplication([])
            log_hint = ""
            try:
                from app import ipc, paths

                paths.ensure_dirs()
                log_file = paths.LOGS / ipc.log_file_name("界面崩溃")
                log_file.write_text(detail, encoding="utf-8")
                log_hint = f"\n\n崩溃日志：{log_file}"
            except Exception:  # noqa: BLE001 - 记日志失败也不能挡住提示框
                pass
            box = QMessageBox()
            box.setIcon(QMessageBox.Icon.Critical)
            box.setWindowTitle("界面异常")
            box.setText(f"程序遇到未处理的错误：\n{exc}{log_hint}")
            box.setDetailedText(detail)
            box.exec()
        except Exception:  # noqa: BLE001
            sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = _hook


def main() -> int:
    from app import config, gui, paths

    _install_excepthook()
    app = gui.create_application(sys.argv)
    window = gui.MainWindow()
    window.show()
    opened = paths.input_args(sys.argv)
    if opened:
        window._add_inputs(opened)  # 文件/多文件/文件夹拖到 exe 上均使用同一队列。
    app.aboutToQuit.connect(lambda: None)
    _ = config  # 版本号已由 create_application 写进标题与窗口属性
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

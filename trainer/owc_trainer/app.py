"""학습 프로그램을 켠다."""

from __future__ import annotations

import faulthandler
import logging
import sqlite3
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from owc_core.paths import DataDirError, sub
from owc_core.ui import theme
from owc_core.ui.appicon import own_taskbar
from PySide6.QtWidgets import QApplication, QMessageBox

from .store import Store
from .ui import look
from .ui.main_window import MODE_KEY, MainWindow

log = logging.getLogger("owc")


def start_log() -> Path:
    path = sub("cache", "logs") / "trainer.log"
    h = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(h)
    log.setLevel(logging.INFO)
    return path


def main() -> int:
    own_taskbar("OWCommentary.Trainer")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("오버워치 해설 학습")
    look.apply(app)
    try:
        path = start_log()
        store = Store()
        theme.set_mode(store.setting(MODE_KEY, "system"))
    except DataDirError as e:
        return _cannot_start(str(e))
    except (OSError, sqlite3.Error):
        log.exception("저장소를 열지 못함")
        return _cannot_start(
            "저장소를 열 수 없습니다. 디스크에 빈 공간이 있는지, 다른 프로그램이 파일을 쓰고 있지 않은지 확인해 주세요.\n"
            "파일이 깨졌다면 자료 폴더의 trainer\\backup에 날짜별 사본이 있습니다."
        )
    crash = path.with_name("trainer-crash.log").open("a", encoding="utf-8")
    faulthandler.enable(crash)
    win = MainWindow(store)

    def report(kind, value, trace) -> None:
        """예상 못 한 오류가 나도 프로그램을 끄지 않는다. 자세한 내용은 기록 파일에만 남긴다."""
        log.error("처리하지 못한 오류", exc_info=(kind, value, trace))
        win.say("문제가 생겨 방금 한 일이 끝나지 않았습니다. 다시 해 보고, 계속되면 기록 파일을 확인해 주세요")

    before, sys.excepthook = sys.excepthook, report
    log.info("시작")
    try:
        win.show()
        return app.exec()
    finally:
        sys.excepthook = before
        faulthandler.disable()
        crash.close()
        store.close()
        log.info("끝")


def _cannot_start(text: str) -> int:
    QMessageBox.critical(None, "시작할 수 없습니다", text)
    return 1

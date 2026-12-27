"""프로그램을 켜고 끈다."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from owc_core.paths import DataDirError, sub
from owc_core.ui import theme
from owc_core.ui.appicon import own_taskbar
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QMessageBox

from .settings import Settings
from .ui import look
from .ui.window import Window


class Oops(QObject):
    happened = Signal()
    """처리하지 못한 오류가 났다. 콘솔이 없어 화면에라도 짧게 알려야 한다."""


def _keep_log() -> Oops:
    """화면에 보여주지 않는 자세한 오류는 파일에 남긴다."""
    h = RotatingFileHandler(sub("cache", "logs") / "client.log", maxBytes=1_000_000, backupCount=1, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(h)
    oops = Oops()

    def hook(*e) -> None:
        logging.getLogger("owc").error("처리하지 못한 오류", exc_info=e)
        oops.happened.emit()

    sys.excepthook = hook
    return oops


def main() -> int:
    own_taskbar("OWCommentary.Client")
    app = QApplication(sys.argv)
    app.setApplicationName("오버워치 해설")
    look.wear(app)
    try:
        oops = _keep_log()
        theme.set_mode(Settings.load().look)
        w = Window()
    except (DataDirError, OSError) as e:
        text = str(e) if isinstance(e, DataDirError) else "자료 폴더에 쓸 수 없습니다. 디스크 여유 공간과 폴더 권한을 확인해 주세요."
        QMessageBox.critical(None, "시작할 수 없습니다", text)
        return 1
    except Exception:  # noqa: BLE001 - 콘솔이 없어 그냥 두면 아무 말 없이 안 켜진다
        logging.getLogger("owc").exception("켜지 못함")
        QMessageBox.critical(None, "시작할 수 없습니다", "예상하지 못한 문제로 켜지 못했습니다. 자료 폴더의 cache/logs/client.log를 확인해 주세요.")
        return 1
    oops.happened.connect(w.unexpected)
    app.aboutToQuit.connect(w.llm.stop)
    w.show()
    return app.exec()

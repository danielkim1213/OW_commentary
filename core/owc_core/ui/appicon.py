"""두 프로그램이 Windows에서 따로 된 앱으로 보이게 한다."""

from __future__ import annotations

import sys

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

from . import icons

SIZES = (16, 24, 32, 48, 64, 128, 256)


def app_icon(name: str, back: str, ink: str) -> QIcon:
    """둥근 네모 위에 선 아이콘을 얹은 앱 그림. 그림 파일을 두지 않고 그린다."""
    out = QIcon()
    for size in SIZES:
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(back))
        p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.24, size * 0.24)
        k = size * 0.62
        icons.draw(p, name, QRectF((size - k) / 2, (size - k) / 2, k, k), ink, 2.6)
        p.end()
        out.addPixmap(pm)
    return out


def own_taskbar(app_id: str) -> None:
    """작업 표시줄에서 파이썬이 아니라 이 프로그램의 그림으로 따로 묶이게 한다. 창을 만들기 전에 부른다."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p(app_id))

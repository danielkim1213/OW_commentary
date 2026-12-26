"""선 아이콘. 그림은 Lucide(ISC 라이선스, data/icons.json)에서 가져오고 색은 지금 모양에 맞춰 입힌다."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from weakref import WeakKeyDictionary

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from . import theme

FILE = Path(__file__).resolve().parents[1] / "data" / "icons.json"
_worn: WeakKeyDictionary = WeakKeyDictionary()
"""아이콘을 단 위젯과 그 아이콘. 모양이 바뀌면 색을 다시 입힌다."""


@lru_cache(maxsize=1)
def _shapes() -> dict[str, str]:
    return json.loads(FILE.read_text(encoding="utf-8"))["icons"]


def svg(name: str, color: str, stroke: float = 2.0) -> str:
    """색을 입힌 SVG 글. 이름은 lucide.dev의 이름이다."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="{stroke:g}" stroke-linecap="round" stroke-linejoin="round">{_shapes()[name]}</svg>'
    )


@lru_cache(maxsize=512)
def _renderer(name: str, color: str, stroke: float) -> QSvgRenderer:
    return QSvgRenderer(QByteArray(svg(name, color, stroke).encode()))


def _hex(color: str) -> str:
    """theme의 색 이름(예: MUTED)이면 지금 값으로 바꾼다."""
    return getattr(theme, color) if color.isupper() else color


def draw(p: QPainter, name: str, r: QRectF, color: str, stroke: float = 2.0) -> None:
    """직접 그리는 화면에서 r에 꽉 차게 그린다. color는 색 값이나 theme의 색 이름."""
    _renderer(name, _hex(color), stroke).render(p, r)


@lru_cache(maxsize=1024)
def _pixmap(name: str, color: str, size: int, ratio: float, stroke: float) -> QPixmap:
    pm = QPixmap(round(size * ratio), round(size * ratio))
    pm.setDevicePixelRatio(ratio)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    _renderer(name, color, stroke).render(p, QRectF(0, 0, size, size))
    p.end()
    return pm


def pixmap(name: str, color: str = "TEXT", size: int = 18, stroke: float = 2.0) -> QPixmap:
    ratio = QGuiApplication.instance().devicePixelRatio() if QGuiApplication.instance() else 1.0
    return _pixmap(name, QColor(_hex(color)).name(), size, ratio, stroke)


def icon(name: str, color: str = "TEXT", on: str | None = None, size: int = 18, stroke: float = 2.0) -> QIcon:
    """on은 켜졌을 때(checked)의 색. 꺼진 단추에는 흐린 색을 쓴다."""
    out = QIcon(pixmap(name, color, size, stroke))
    out.addPixmap(pixmap(name, "FAINT", size, stroke), QIcon.Mode.Disabled)
    if on:
        for m in (QIcon.Mode.Normal, QIcon.Mode.Active, QIcon.Mode.Selected):
            out.addPixmap(pixmap(name, on, size, stroke), m, QIcon.State.On)
    return out


def wear(widget, name: str, color: str = "TEXT", on: str | None = None, size: int = 18, stroke: float = 2.0):
    """단추나 동작(QAction)에 아이콘을 단다. 라이트와 다크를 오가면 색이 저절로 바뀐다. 다시 부르면 아이콘을 바꾼다."""
    _worn[widget] = name, color, on, size, stroke
    widget.setIcon(icon(name, color, on, size, stroke))
    if hasattr(widget, "setIconSize"):
        widget.setIconSize(QSize(size, size))
    return widget


def _again() -> None:
    for w, look in list(_worn.items()):
        try:
            w.setIcon(icon(*look))
        except RuntimeError:  # Qt 쪽에서 먼저 지운 위젯
            _worn.pop(w, None)


theme.watch.changed.connect(_again)

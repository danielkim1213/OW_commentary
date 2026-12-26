"""그림을 바둑판처럼 늘어놓고 하나씩 짚어 가며 고치는 부품. 굴리지 않고 한 화면에 들어가는 만큼만 보여준다.

화면에 보이는 것만 승인하게 하려는 것이다. 보지 않은 그림이 함께 승인되면 안 된다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from owc_core.ui import theme
from PySide6.QtCore import QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

GAP, TEXT_H = 8, 24
EDGE = 5
"""카드 안에서 그림 둘레의 빈 자리."""


@dataclass
class Cell:
    id: str
    image: QPixmap
    text: str = ""
    color: str = "MUTED"
    """글의 색. theme의 색 이름."""
    faded: bool = False


class CropGrid(QWidget):
    moved = Signal()
    """짚은 칸이 바뀌었다."""
    resized = Signal()

    def __init__(self, w: int, h: int, on_key: Callable[[QKeyEvent], bool], text_h: int = TEXT_H):
        """w, h는 그림을 보여줄 크기. on_key는 화살표가 아닌 글쇠를 처리했으면 참을 돌려준다. text_h가 0이면 글을 그림 위에 겹쳐 쓴다."""
        super().__init__()
        self.cell, self.text_h = (w, h), text_h
        self.on_key = on_key
        self.cells: list[Cell] = []
        self.at = 0
        self.empty = ""
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(w + GAP, h + text_h + GAP)

    @property
    def columns(self) -> int:
        return max((self.width() + GAP - 4) // (self.cell[0] + GAP), 1)

    @property
    def capacity(self) -> int:
        return self.columns * max((self.height() + GAP - 4) // (self.cell[1] + self.text_h + GAP), 1)

    def show_cells(self, cells: list[Cell], at: int = 0) -> None:
        self.cells = cells[: self.capacity]
        self.at = min(max(at, 0), max(len(self.cells) - 1, 0))
        self.update()
        self.moved.emit()

    def current(self) -> Cell | None:
        return self.cells[self.at] if self.cells else None

    def go(self, i: int) -> None:
        if self.cells and 0 <= i < len(self.cells):
            self.at = i
            self.update()
            self.moved.emit()

    def _box(self, i: int) -> QRect:
        w, h = self.cell
        return QRect(2 + i % self.columns * (w + GAP), 2 + i // self.columns * (h + self.text_h + GAP), w, h + self.text_h)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self.resized.emit()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        i = next((i for i in range(len(self.cells)) if self._box(i).contains(e.position().toPoint())), None)
        if i is not None:
            self.go(i)

    def keyPressEvent(self, e: QKeyEvent) -> None:  # noqa: N802
        K = Qt.Key
        step = {K.Key_Left: -1, K.Key_Right: 1, K.Key_Up: -self.columns, K.Key_Down: self.columns}.get(e.key())
        if step is not None and not e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.go(self.at + step)
        elif not self.on_key(e):
            super().keyPressEvent(e)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.cells:
            p.setPen(QColor(theme.MUTED))
            room = self.rect().adjusted(24, 0, -24, 0)
            p.drawText(room, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.empty)
            return
        p.setFont(theme.font(13, 700))
        for i, c in enumerate(self.cells):
            on = i == self.at
            card = QRectF(self._box(i)).adjusted(0.5, 0.5, -0.5, -0.5)
            ring = QColor(theme.ACCENT if self.hasFocus() else theme.MUTED) if on else QColor(theme.LINE)
            p.setPen(QPen(ring, 2 if on else 1))
            p.setBrush(QColor(theme.ACCENT_SOFT if on and self.hasFocus() else theme.PANEL))
            p.drawRoundedRect(card, 8, 8)
            pic = QRectF(card.x() + EDGE, card.y() + EDGE, card.width() - 2 * EDGE, self.cell[1] - EDGE * (1 if self.text_h else 2))
            shape = QPainterPath()
            shape.addRoundedRect(pic, 5, 5)
            p.setOpacity(0.3 if c.faded else 1)
            p.setClipPath(shape)
            p.drawPixmap(pic, c.image, QRectF(c.image.rect()))
            p.setClipping(False)
            p.setOpacity(1)
            p.setPen(QColor(getattr(theme, c.color)))
            under = QRectF(card.x(), pic.bottom(), card.width(), card.bottom() - pic.bottom())
            p.drawText(under if self.text_h else pic, Qt.AlignmentFlag.AlignCenter, c.text)

    def focusInEvent(self, e) -> None:  # noqa: N802
        super().focusInEvent(e)
        self.update()

    def focusOutEvent(self, e) -> None:  # noqa: N802
        super().focusOutEvent(e)
        self.update()

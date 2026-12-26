"""영상 카드. 작은 그림, 제목, 어디까지 했는지를 바둑판으로 보여준다."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from owc_core.ui import icons, theme
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QListView, QStyle, QStyledItemDelegate

from .common import Row, Rows, badge
from .ink import lines, pill, put, style

GAP = 14
WIDE = 260
"""카드 하나의 가장 좁은 너비. 자리가 남으면 넓어진다."""
WIDEST = 380
UNDER = 98
"""그림 아래 글이 들어가는 높이."""
TITLE = style(13.5, 700)


@dataclass(frozen=True)
class CardRow(Row):
    """카드 하나에 쓸 글. meta는 말풍선과 화면 읽기 프로그램에 나온다."""

    length: str = ""
    day: str = ""
    badges: tuple[tuple[str, str], ...] = ()
    """(글, 색 이름)"""


class Cards(Rows):
    def __init__(self, picture: Callable[[str], QPixmap | None]) -> None:
        super().__init__("film")
        self.picture = picture
        self.setItemDelegate(_CardDelegate(self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setSpacing(0)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.at = QPoint(-1, -1)
        """마우스의 자리. ⋯ 단추 위에 있는지 볼 때 쓴다."""
        self._pressed_more = False

    def fill(self, rows, current: str | None = None) -> None:
        super().fill(rows, current)
        self._fit()

    def _fit(self) -> None:
        """한 줄에 들어가는 수를 정하고 남는 자리를 나눠 갖는다. 카드마다 오른쪽에 GAP이 붙어 있다."""
        P = Qt.ScrollBarPolicy
        # 막대가 필요할 때만 나오게 두면 Qt가 막대 자리를 늘 비워 두어 한 줄에 하나씩 덜 들어간다
        for policy, room in ((P.ScrollBarAlwaysOff, self.width()), (P.ScrollBarAlwaysOn, self.width() - self.verticalScrollBar().sizeHint().width())):
            n = max((room - 1) // (WIDE + GAP), 1)
            w = min((room - 1) // n - GAP, WIDEST)
            size = QSize(w + GAP, round(w * 9 / 16) + UNDER + GAP)
            if -(-self.count() // n) * size.height() <= self.height() + GAP:
                break
        self.setVerticalScrollBarPolicy(policy)
        if size != self.gridSize():
            self.setGridSize(size)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        QTimer.singleShot(0, self, self._fit)

    @staticmethod
    def more(cell: QRectF) -> QRectF:
        """⋯ 단추의 자리."""
        return QRectF(cell.right() - 36, cell.bottom() - UNDER + 8, 28, 28)

    def _on_more(self, at: QPoint) -> bool:
        i = self.indexAt(at)
        return i.isValid() and self.more(card_box(QRectF(self.visualRect(i)))).contains(QPointF(at))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self._pressed_more = e.button() == Qt.MouseButton.LeftButton and self._on_more(e.position().toPoint())
        if not self._pressed_more:
            super().mousePressEvent(e)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self._pressed_more:
            self._pressed_more = False
            self.customContextMenuRequested.emit(e.position().toPoint())
        else:
            super().mouseReleaseEvent(e)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        self.at = e.position().toPoint()
        self.viewport().update()
        super().mouseMoveEvent(e)

    def viewportEvent(self, e) -> bool:  # noqa: N802
        if e.type() == QEvent.Type.Leave:
            self.at = QPoint(-1, -1)
        return super().viewportEvent(e)


def card_box(cell: QRectF) -> QRectF:
    return cell.adjusted(1, 1, -GAP + 1, -GAP + 1)


class _CardDelegate(QStyledItemDelegate):
    def sizeHint(self, _option, _index) -> QSize:  # noqa: N802
        return self.parent().gridSize()

    def paint(self, p, option, index) -> None:
        row: CardRow = index.data(Rows.ROW)
        w: Cards = self.parent()
        S = QStyle.StateFlag
        hover = bool(option.state & S.State_MouseOver)
        focus = w.hasFocus() and w.currentIndex() == index
        r = card_box(QRectF(option.rect))
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setPen(QPen(QColor(theme.ACCENT if focus else theme.FAINT if hover else theme.LINE), 1.6 if focus else 1))
        p.setBrush(QColor(theme.PANEL))
        p.drawRoundedRect(r, 14, 14)

        pic = QRectF(r.left() + 6, r.top() + 6, r.width() - 12, r.height() - UNDER - 6)
        shape = QPainterPath()
        shape.addRoundedRect(pic, 9, 9)
        p.save()
        p.setClipPath(shape)
        p.fillRect(pic, QColor(theme.RAISED))
        if pm := w.picture(index.data(Rows.KEY)):
            p.drawPixmap(pic, pm, QRectF(pm.rect()))
        else:
            icons.draw(p, "film", QRectF(pic.center().x() - 15, pic.center().y() - 15, 30, 30), "FAINT", 1.6)
        if hover:
            p.fillRect(pic, QColor(0, 0, 0, 70))
        p.restore()
        if hover:
            c = pic.center()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 235))
            p.drawEllipse(c, 22, 22)
            icons.draw(p, "play", QRectF(c.x() - 8.5, c.y() - 10, 20, 20), "#15171c", 2.4)
        if row.length:
            pill(p, pic.right() - 7, pic.bottom() - 27, 20, row.length, style(11, 700), "#cc0c0d10", "#ffffff")

        x, y, room = r.left() + 14, pic.bottom() + 10, r.width() - 28
        for i, text in enumerate(lines(row.title, TITLE, int(room - 26))):
            put(p, QRectF(x, y + i * 19, room, 19), "l", text, theme.TEXT, TITLE)
        y = r.bottom() - 34
        for text, tone in row.badges:
            x = badge(p, x, y, text, tone, right=False) + 6
        put(p, QRectF(x, y, r.right() - 14 - x, 21), "r", row.day, theme.MUTED, style(12))
        if hover or focus:
            more = w.more(r)
            if more.contains(QPointF(w.at)):
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(theme.HOVER))
                p.drawRoundedRect(more, 8, 8)
            icons.draw(p, "ellipsis-vertical", more.adjusted(6, 6, -6, -6), "MUTED")
        p.restore()

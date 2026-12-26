"""받아쓴 줄의 목록."""

from __future__ import annotations

from owc_core.ui import theme
from owc_core.ui.player import format_time
from PySide6.QtCore import QAbstractListModel, QModelIndex, QPersistentModelIndex, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QStyledItemDelegate, QStyleOptionViewItem

from ..speech.draft import reasons
from ..speech.model import Line
from .speech_widgets import draw_words, marked, pieces, row_back

ROW = 46


class LineModel(QAbstractListModel):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[Line] = []
        self.names: dict[str, str] = {}
        """자료 id별 이름."""

    def rowCount(self, _parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        return len(self.lines)

    def data(self, i, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            return self.lines[i.row()].text
        if role == Qt.ItemDataRole.ToolTipRole:
            x = self.lines[i.row()]
            return "\n".join([x.text, *(f"사전: {f.before} → {f.after}" for f in x.fixes)])
        return None

    def reset(self, lines: list[Line]) -> None:
        self.beginResetModel()
        self.lines = lines
        self.endResetModel()

    def put(self, row: int, x: Line) -> None:
        self.lines[row] = x
        self.dataChanged.emit(self.index(row), self.index(row))


class LineDelegate(QStyledItemDelegate):
    """윗줄은 글, 아랫줄은 봐야 하는 이유와 다른 자료의 글. 다른 낱말은 노랗게 보인다."""

    def sizeHint(self, _o, _i) -> QSize:  # noqa: N802
        return QSize(200, ROW)

    def paint(self, p: QPainter, o: QStyleOptionViewItem, i) -> None:
        m: LineModel = i.model()
        x, r = m.lines[i.row()], o.rect
        why = reasons(x)
        p.save()
        row_back(p, o)
        dot = QRectF(r.left() + 11, r.top() + (10 if why or x.note or x.fixes else r.height() / 2 - 3.5), 7, 7)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.WARN if why else theme.GOOD if x.checked else theme.LINE))
        p.drawEllipse(dot)
        other = next(((k, h) for k, h in x.heard.items() if h and any(q.matters for q in pieces(x.text, h))), None) if why else None
        words = [("편집자가 덧붙인 말", theme.MUTED)] if x.note else [(" · ".join(why), theme.WARN)] if why else []
        if other:
            words += [("· " + m.names.get(other[0], ""), theme.MUTED), *marked(pieces(x.text, other[1]), "b", theme.MUTED)]
        elif x.fixes:
            words += [("사전", theme.BLUE), *((f"{f.before}→{f.after}", theme.MUTED) for f in x.fixes)]
        y, h = (r.top() + 3, 21) if words else (r.top(), r.height())
        p.setFont(theme.font(12))
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRect(r.left() + 26, y, 44, h), Qt.AlignmentFlag.AlignVCenter, format_time(x.start))
        p.setFont(theme.font(13))
        top = QRect(r.left() + 70, y, r.width() - 80, h)
        plain = theme.MUTED if x.note or (x.extra and not x.checked) else theme.TEXT
        if other:
            draw_words(p, top, marked(pieces(x.text, other[1]), "a", plain))
        else:
            fixed = {f.after for f in x.fixes}
            draw_words(p, top, [(w, theme.BLUE if w in fixed else theme.WARN if why and w in x.weak else plain) for w in x.text.split()])
        p.setFont(theme.font(11))
        draw_words(p, QRect(top.left(), r.top() + 24, top.width(), 17), words)
        p.restore()

"""검수할 문장의 목록."""

from __future__ import annotations

from owc_core.heroes import HeroTable
from owc_core.schema import KIND_KO, STATUS_KO, CommentaryKind, ReviewStatus, SourceKind, TrainingExample
from owc_core.ui import theme
from owc_core.ui.player import format_time
from PySide6.QtCore import QAbstractListModel, QModelIndex, QPersistentModelIndex, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QStyledItemDelegate, QStyleOptionViewItem

from ..speech.progress import advice
from .common import COLOR_OF
from .speech_widgets import row_back

ROW = 50


class QueueModel(QAbstractListModel):
    def __init__(self, table: HeroTable) -> None:
        super().__init__()
        self.table = table
        self.items: dict[str, TrainingExample] = {}
        self.good: set[str] = set()
        """승인했고 그 뒤로 바뀌지 않은 문장."""
        self.ids: list[str] = []

    def rowCount(self, _parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        return len(self.ids)

    def data(self, i, role=Qt.ItemDataRole.DisplayRole):
        return self.items[self.ids[i.row()]].text if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole) else None

    def reset(self, ids: list[str]) -> None:
        self.beginResetModel()
        self.ids = ids
        self.endResetModel()

    def touch(self, row: int) -> None:
        self.dataChanged.emit(self.index(row), self.index(row))

    def loose(self, e: TrainingExample) -> bool:
        """승인한 뒤에 바뀌어 승인이 풀렸는가."""
        return e.approval.status is ReviewStatus.APPROVED and e.id not in self.good

    def waiting(self, e: TrainingExample) -> bool:
        """사람의 결정을 기다리는가."""
        return e.approval.status is ReviewStatus.PENDING or self.loose(e)

    def state(self, e: TrainingExample) -> tuple[str, str]:
        """상태를 나타내는 말과 상태의 색(good, warn, bad, 빈 글자)."""
        if self.loose(e):
            return "승인 풀림", "warn"
        s = e.approval.status
        return STATUS_KO[s], {ReviewStatus.APPROVED: "good", ReviewStatus.PENDING: ""}.get(s, "bad")


class QueueDelegate(QStyledItemDelegate):
    def sizeHint(self, _o, _i) -> QSize:  # noqa: N802
        return QSize(180, ROW)

    def paint(self, p: QPainter, o: QStyleOptionViewItem, i) -> None:
        m: QueueModel = i.model()
        e, r = m.items[m.ids[i.row()]], o.rect
        state, tone = m.state(e)
        color = getattr(theme, COLOR_OF[tone]) if tone else theme.MUTED
        waiting = m.waiting(e)
        p.save()
        row_back(p, o)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color if tone else theme.LINE))
        p.drawEllipse(QRectF(r.left() + 10, r.top() + 12, 7, 7))
        p.setFont(theme.font(13))
        p.setPen(QColor(theme.TEXT if waiting else theme.MUTED))
        text = QRect(r.left() + 26, r.top() + 5, r.width() - 34, 20)
        p.drawText(text, Qt.AlignmentFlag.AlignVCenter,
            p.fontMetrics().elidedText(e.text or "(새 문장)", Qt.TextElideMode.ElideRight, text.width()))
        p.setFont(theme.font(11))
        skip = advice(e, m.table) if waiting else None
        parts = [
            (format_time(e.start), theme.MUTED), (KIND_KO[e.kind], theme.ACCENT if e.kind is CommentaryKind.COACH else theme.MUTED),
            *([("내 글", theme.BLUE)] if e.source_kind is SourceKind.OWN else []),
            *([(state, color)] if e.approval.status is not ReviewStatus.PENDING else [(f"버림 추천: {skip}", theme.BAD)] if skip else []),
        ]
        x = text.left()
        for s, c in parts:
            p.setPen(QColor(c))
            p.drawText(QRect(x, r.top() + 26, max(r.right() - 8 - x, 0), 17), Qt.AlignmentFlag.AlignVCenter, s)
            x += p.fontMetrics().horizontalAdvance(s) + 8
        p.restore()

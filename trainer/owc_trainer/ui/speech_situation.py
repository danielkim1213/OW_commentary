"""그 순간의 상황: 10명의 상태와 최근 사건."""

from __future__ import annotations

from owc_core.commentary.prompt import render_situation, team_name
from owc_core.heroes import HeroTable
from owc_core.schema import SLOTS, TEAM_SIZE, Side, Situation, slots_of
from owc_core.ui import theme
from owc_core.ui.healthbar import draw_health
from PySide6.QtCore import QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QFrame, QVBoxLayout, QWidget

from .common import label

ROW, HEAD = 37, 24


def slot_key(slot: int) -> str:
    """선수를 고르는 숫자 키. 왼쪽 팀 1~5, 오른쪽 팀 6~0."""
    return str((slot + 1) % 10)


class PlayersView(QWidget):
    """선수를 누르면 코칭 대상이 된다."""

    picked = Signal(int)

    def __init__(self, table: HeroTable):
        super().__init__()
        self.table, self.s = table, None
        self.setMinimumWidth(280)
        self.setFixedHeight(HEAD + ROW * TEAM_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("누르거나 숫자 키로 코칭할 선수를 고릅니다")

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(350, HEAD + ROW * TEAM_SIZE)

    def show_situation(self, s: Situation) -> None:
        self.s = s
        self.update()

    def _cell(self, slot: int) -> QRect:
        w = (self.width() - 6) // 2
        return QRect((slot // TEAM_SIZE) * (w + 6), HEAD + slot % TEAM_SIZE * ROW, w, ROW - 3)

    def mousePressEvent(self, e) -> None:  # noqa: N802
        hit = next((i for i in range(SLOTS) if self._cell(i).contains(e.position().toPoint())), None)
        if hit is not None and self.s and self.s.players:
            self.picked.emit(hit)

    def paintEvent(self, _e) -> None:  # noqa: N802
        if self.s is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        A = Qt.AlignmentFlag
        big, small = theme.font(12, 500), theme.font(11)
        for side, color, alive in ((Side.LEFT, theme.BLUE, self.s.alive_left), (Side.RIGHT, theme.RED, self.s.alive_right)):
            r = QRectF(self._cell(slots_of(side)[0]))
            p.setFont(theme.font(12, 700))
            p.setPen(QColor(color))
            head = QRectF(r.left() + 2, 0, r.width() - 4, HEAD)
            p.drawText(head, int(A.AlignVCenter), team_name(self.s, side))
            if alive is not None:
                p.setPen(QColor(theme.MUTED))
                p.setFont(small)
                p.drawText(head, int(A.AlignVCenter | A.AlignRight), f"{alive}명")
        players = {x.slot: x for x in self.s.players}
        for i in range(SLOTS):
            r, x = QRectF(self._cell(i)), players.get(i)
            target, pov = i == self.s.target_slot, i == self.s.pov
            dead = x is not None and x.alive is False
            p.setPen(QPen(QColor(theme.ACCENT), 2) if target else Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.ACCENT_SOFT if target else theme.RAISED))
            p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 6, 6)
            p.setFont(small)
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(r.left() + 7, r.top(), 10, r.height()), int(A.AlignVCenter), slot_key(i))
            if x is None:
                continue
            ready = x.ult_active or (x.ult is not None and x.ult >= 100)
            ult = "사용" if x.ult_active else "" if x.ult is None else "준비" if x.ult >= 100 else f"{x.ult}%"
            p.setFont(theme.font(11, 700 if ready else 400))
            p.setPen(QColor(theme.GOOD if ready else theme.MUTED))
            p.drawText(QRectF(r.right() - 41, r.top(), 34, r.height()), int(A.AlignVCenter | A.AlignRight), ult)
            text = QRectF(r.left() + 21, r.top() + 3, r.width() - 64, 17)
            if dead:  # 체력 막대 대신 "사망"을 오른쪽에 적고, 이름은 칸 가운데로 내린다
                text = QRectF(text.left(), r.top(), text.width(), r.height())
                p.setPen(QColor(theme.BAD))
                p.drawText(text, int(A.AlignVCenter | A.AlignRight), "사망")
                text.setRight(text.right() - 28)
            hero = self.table.name(x.hero) or "모름"
            p.setFont(big)
            p.setPen(QColor(theme.MUTED if dead else theme.TEXT))
            p.drawText(text, int(A.AlignVCenter), hero)
            left = text.adjusted(QFontMetricsF(big).horizontalAdvance(hero) + 5, 1, 0, 0)
            p.setFont(small)
            if left.width() > 20 and x.name:
                p.setPen(QColor(theme.POV if pov else theme.MUTED))
                p.drawText(left, int(A.AlignVCenter), QFontMetricsF(small).elidedText(x.name, Qt.TextElideMode.ElideRight, left.width()))
            bar = QRectF(text.left(), r.bottom() - 9, text.width(), 4)
            if not dead and x.hp is not None:
                pools = tuple(v / x.hp_max for v in (x.armor, x.shield, x.over)) if x.hp_max else (0.0, 0.0, 0.0)
                draw_health(p, bar, x.hp / 100, pools, theme.BAD if x.hp <= 35 else theme.MUTED, theme.LINE if theme.DARK else theme.PRESSED)


class EventRows(QWidget):
    """최근 사건을 가까운 것부터 자리가 되는 만큼만 보여준다."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[str] = []
        self.setMinimumHeight(19)

    def show_rows(self, rows: list[str]) -> None:
        self.rows = rows
        self.setToolTip("\n".join(rows))
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setFont(theme.font(12))
        fm = p.fontMetrics()
        for n, s in enumerate(self.rows[: self.height() // 19]):
            p.setPen(QColor(theme.TEXT if n == 0 else theme.MUTED))
            p.drawText(QRect(0, n * 19, self.width(), 19), Qt.AlignmentFlag.AlignVCenter,
                fm.elidedText(s, Qt.TextElideMode.ElideRight, self.width()))


class SituationView(QFrame):
    def __init__(self, table: HeroTable):
        super().__init__()
        self.setProperty("role", "panel")
        self.table = table
        self.head = label(role="small", wrap=True)
        self.players = PlayersView(table)
        self.events = EventRows()
        self.empty = label("경기 화면이 아닌 순간이라 상황이 없습니다.\n[ 와 ] 키로 상황 시각을 경기 중으로 옮길 수 있습니다.", "warn", True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        for w in (self.head, self.empty, self.players):
            lay.addWidget(w)
        lay.addWidget(self.events, 1)

    def show_situation(self, s: Situation) -> None:
        """해설 모델이 받을 글에서 그대로 가져와 보여준다. 사용자가 보는 것과 모델이 배우는 것이 달라지지 않게 한다."""
        known = bool(s.players)
        self.empty.setVisible(not known)
        for w in (self.head, self.players, self.events):
            w.setVisible(known)
        self.players.show_situation(s)
        if not known:
            return
        rows = render_situation(s, self.table).splitlines()
        at = next(i for i, x in enumerate(rows) if x.startswith("[최근"))
        self.head.setText(" · ".join(x.split("] ", 1)[1] for x in rows[:at] if x.startswith(("[구간]", "[화면]", "[목표]", "[참고]"))))
        recent = [x.removeprefix("- ") for x in rows[at + 1 :]]
        self.events.show_rows(recent[::-1])

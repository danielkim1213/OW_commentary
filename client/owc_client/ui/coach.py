"""코칭 카드 목록. 누구의 코칭을 볼지 고르고, 카드를 누르면 그 시각으로 간다."""

from __future__ import annotations

import time
from bisect import bisect_right

from owc_core.heroes import HeroTable, default_table
from owc_core.schema import AnalysisResult, CommentaryItem, CommentaryKind, Side, side_of, slots_of
from owc_core.ui import icons, theme
from owc_core.ui.player import format_time
from PySide6.QtCore import QEvent, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QProgressBar, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from ..describe import coaching, issue_text, player, source_text, team, why_no_coaching
from .common import Elided, Glyph, button, label, tip
from .ink import WRAP, font, pill, put, style, tall
from .look import ink_on, signal, team_color

HANDS_OFF = 6.0
"""사용자가 목록을 직접 넘긴 뒤 이 시간(초) 동안은 자동으로 넘기지 않는다."""


class Card(QWidget):
    """코칭 하나. 긴 경기에는 백 장 가까이 쌓이므로 하위 위젯 없이 직접 그린다."""

    clicked = Signal(float)

    def __init__(self, c: CommentaryItem, who: str, side: Side | None, scale: float):
        super().__init__()
        self.item, self.who, self._now, self._hover = c, who, False, False
        self.set_scale(scale)
        self._note = issue_text(c) or ""
        self.side = side
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(f"{format_time(c.start)} {who} {c.text}")
        if c.issues:
            self.setToolTip(tip("\n".join([self._note, *c.issues])))

    def set_scale(self, k: float) -> None:
        self._head = round(20 * k)
        self._small, self._bold, self._body, self._tiny = style(11.5 * k), style(13 * k, True), style(13.5 * k), style(11.5 * k)
        self._clock = style(11.5 * k, True)
        self.updateGeometry()
        self.update()

    def heightForWidth(self, w: int) -> int:  # noqa: N802
        room = max(w - 28, 40)
        note = tall(self._note, self._tiny, room - 20)
        return round(12 + self._head + 7 + tall(self.item.text, self._body, room) + (note + 8 if note else 0) + 13)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(260, self.heightForWidth(260))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(120, 50)

    def set_now(self, on: bool) -> None:
        if on != self._now:
            self._now = on
            self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        touched = self._hover or self.hasFocus()
        p.setPen(QPen(QColor(signal() if self._now else theme.FAINT if touched else theme.RAISED), 2 if self._now else 1))
        p.setBrush(QColor(theme.PANEL if self._now else theme.HOVER if self._hover else theme.RAISED))
        p.drawRoundedRect(box, 11, 11)
        x, y, room, head = 14.0, 12.0, max(self.width() - 28, 40), self._head
        # 시각은 누르면 그리로 가는 단추처럼 보이게 한다
        chip = theme.POV if self._now else theme.PANEL
        a = pill(p, x, y, head, format_time(self.item.start), self._clock, chip, ink_on() if self._now else theme.TEXT, right=False)
        c = put(p, QRectF(x, y, room, head), "r", source_text(self.item), theme.MUTED, self._small)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(team_color(self.side)))
        p.drawEllipse(QRectF(a + 9, y + head / 2 - 4, 8, 8))
        put(p, QRectF(a + 22, y, x + room - a - c - 32, head), "l", self.who, theme.TEXT, self._bold)
        y += head + 7
        h = tall(self.item.text, self._body, room)
        p.setFont(font(self._body))
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(x, y, room, h + 2), int(WRAP), self.item.text)
        if self._note:
            y += h + 8
            h = tall(self._note, self._tiny, room - 20)
            icons.draw(p, "triangle-alert", QRectF(x, y + 1, 14, 14), "WARN")
            p.setFont(font(self._tiny))
            p.setPen(QColor(theme.WARN))
            p.drawText(QRectF(x + 20, y, room - 20, h + 2), int(WRAP), self._note)

    def event(self, e) -> bool:
        if e.type() in (QEvent.Type.Enter, QEvent.Type.Leave):
            self._hover = e.type() == QEvent.Type.Enter
            self.update()
        return super().event(e)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit(self.item.start)

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clicked.emit(self.item.start)
        else:
            super().keyPressEvent(e)


class CoachPanel(QWidget):
    go = Signal(float)
    """이 시각으로 가고 싶다."""
    make = Signal()
    """해설을 만들고 싶다."""
    stop = Signal()
    """만들던 해설을 멈추고 싶다."""

    def __init__(self) -> None:
        super().__init__()
        self._r: AnalysisResult | None = None
        self._table = default_table()
        self._items: list[CommentaryItem] = []
        self.shown: list[Card] = []
        """고른 선수의 카드. 시간 순서다."""
        self._now: Card | None = None
        self._t = 0.0
        self._scale = 1.0
        self._busy = False
        self._moved = 0.0

        self.who = QComboBox()
        self.who.setAccessibleName("코칭 대상 선수")
        self.who.setToolTip("누구의 코칭을 볼지 고릅니다")
        self.who.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.who.setMinimumContentsLength(6)
        self.who.setMaxVisibleItems(12)
        self.who.addItem("시점을 따라가기", None)
        self.who.currentIndexChanged.connect(lambda _i: self._filter())
        self.make_button = button("해설 만들기", "primary", icon="sparkles")
        self.make_button.clicked.connect(self.make)
        self.total = label("", "pill")
        self.total.hide()
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(label("코칭", "title"))
        head.addWidget(self.total)
        head.addStretch(1)
        head.addWidget(self.make_button)

        self.working = QWidget()
        lay = QVBoxLayout(self.working)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.step = Elided()
        self.bar = QProgressBar(textVisible=False, maximum=1000)
        self.stop_button = button("멈춤", icon="square")
        self.stop_button.clicked.connect(self.stop)
        row = QHBoxLayout()
        row.addWidget(self.step, 1)
        row.addWidget(self.stop_button)
        lay.addLayout(row)
        lay.addWidget(self.bar)
        self.working.hide()

        self.empty = QWidget()
        self.empty_text = label(role="muted", wrap=True)
        self.empty_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay = QVBoxLayout(self.empty)
        lay.setContentsMargins(14, 22, 14, 10)
        lay.setSpacing(12)
        self.empty_glyph = Glyph("message-square-text", 46)
        lay.addWidget(self.empty_glyph, 0, Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.empty_text)
        self.list = QWidget()
        self._cards = QVBoxLayout(self.list)
        self._cards.setContentsMargins(0, 0, 4, 4)
        self._cards.setSpacing(8)
        self._cards.addWidget(self.empty)
        self._cards.addStretch(1)
        self.scroll = QScrollArea(widgetResizable=True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll.setWidget(self.list)
        self.scroll.viewport().installEventFilter(self)
        self.scroll.verticalScrollBar().sliderPressed.connect(self._touched)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(9)
        lay.addLayout(head)
        lay.addWidget(self.who)
        lay.addWidget(self.working)
        lay.addWidget(self.scroll, 1)
        theme.watch.changed.connect(self._repaint)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self.empty_glyph.setVisible(self.height() > 260)  # 창이 낮으면 글만 남긴다

    # ------------------------------------------------------------ 내용

    def set_result(self, r: AnalysisResult, table: HeroTable, items: list[CommentaryItem]) -> None:
        """새 영상이나 새 해설을 보여준다. 고른 선수는 그대로 둔다."""
        same = self._r is r
        keep = self.who.currentData() if same else None
        self._r, self._table = r, table
        self.who.blockSignals(True)
        self.who.clear()
        self.who.addItem("시점을 따라가기", None)
        known = set()
        for k, ro in enumerate(r.rosters):
            for side in Side:
                for s in slots_of(side):
                    if self._key(k, s) in known:
                        continue
                    known.add(self._key(k, s))
                    self.who.addItem(f"{player(r, ro.start, s)} ({team(r, ro.start, side)})", (k, s))
        at = next((i for i in range(self.who.count()) if self.who.itemData(i) == keep), 0)
        self.who.setCurrentIndex(at)
        self.who.blockSignals(False)
        for card in self._all():
            self._cards.removeWidget(card)
            card.hide()
            card.deleteLater()
        self._items, self.shown, self._now = [], [], None
        for c in items:
            self._add(c)
        self._filter()

    def add(self, c: CommentaryItem) -> None:
        """만드는 중에 나온 문장 하나를 더한다."""
        self._add(c)
        self._filter()

    def _add(self, c: CommentaryItem) -> None:
        self._items.append(c)
        if c.kind is not CommentaryKind.COACH:
            return
        slot = c.target_slot
        who = player(self._r, c.start, slot, self._table) if slot is not None else "모두에게"
        card = Card(c, who, side_of(slot) if slot is not None else None, self._scale)
        card.clicked.connect(self.go)
        cards = self._all()
        at = bisect_right([x.item.start for x in cards], c.start)
        self._cards.insertWidget(1 + at, card)

    def set_scale(self, k: float) -> None:
        if k != self._scale:
            self._scale = k
            for card in self._all():
                card.set_scale(k)

    def _repaint(self) -> None:
        for card in self._all():
            card.update()

    def _all(self) -> list[Card]:
        found = (self._cards.itemAt(i).widget() for i in range(self._cards.count()))
        return [w for w in found if isinstance(w, Card)]

    # ------------------------------------------------------------ 누구의 코칭인지

    def _key(self, roster: int, slot: int) -> object:
        """경기가 바뀌어 자리가 달라져도 이름이 같으면 같은 선수다. 이름을 모르면 자리로 구분한다."""
        return self._r.rosters[roster].names[slot] or (roster, slot)

    def _is(self, c: CommentaryItem, who: tuple[int, int]) -> bool:
        ro = self._r.roster_at(c.start)
        if ro is None or c.target_slot is None:
            return False
        return self._key(self._r.rosters.index(ro), c.target_slot) == self._key(*who)

    def follow(self, t: float, slot: int) -> None:
        """상황판에서 고른 선수의 코칭만 보여준다."""
        ro = self._r.roster_at(t) if self._r else None
        if ro is None:
            return
        key = self._key(self._r.rosters.index(ro), slot)
        for i in range(1, self.who.count()):
            if self._key(*self.who.itemData(i)) == key:
                self.who.setCurrentIndex(i)
                return

    def _filter(self) -> None:
        who = self.who.currentData()
        self.shown = []
        for card in self._all():
            on = who is None or self._is(card.item, who)
            card.setVisible(on)
            if on:
                self.shown.append(card)
        self.empty_text.setText(self._why_empty(who))
        self.total.setText(str(len(self.shown)))
        self.total.setVisible(bool(self.shown))
        self.empty.setVisible(not self.shown)
        self.make_button.setText("다시 만들기" if self._items else "해설 만들기")
        self.make_button.show_icon("refresh-cw" if self._items else "sparkles", "TEXT" if self._items else "ON_ACCENT")
        theme.set_role(self.make_button, "" if self._items else "primary")
        if self._now not in self.shown:
            self._mark(None)
        self._moved = 0.0
        self.set_time(self._t)

    def _why_empty(self, who: tuple[int, int] | None) -> str:
        r = self._r
        if self.shown or r is None:
            return ""
        if self._busy:
            return "만드는 대로 여기에 나옵니다."
        if not self._items:
            return "아직 해설이 없습니다.\n만들면 영상 위에는 해설이, 여기에는 코칭이 나옵니다."
        if who is None:
            return "이 영상에서는 코칭할 만한 순간을 찾지 못했습니다. 코칭은 화면이 한 선수를 4초 넘게 따라갈 때만 만듭니다."
        key = self._key(*who)
        places = [(ro.start, ro.end, s) for k, ro in enumerate(r.rosters) for s in range(len(ro.names)) if self._key(k, s) == key]
        return why_no_coaching(r, self._items, places)

    # ------------------------------------------------------------ 지금 시각

    def set_time(self, t: float) -> None:
        """지금 시각의 카드를 눈에 띄게 하고, 화면 밖이면 보이게 옮긴다."""
        self._t = t
        i = bisect_right(self.shown, t + 1e-6, key=lambda card: card.item.start) - 1
        card = self.shown[i] if i >= 0 and t < self.shown[i].item.end else None
        if card is self._now:
            return
        self._mark(card)
        if card and time.monotonic() - self._moved > HANDS_OFF:
            self.list.layout().activate()
            self.scroll.verticalScrollBar().setValue(card.y() - 6)

    def _mark(self, card: Card | None) -> None:
        for x, on in ((self._now, False), (card, True)):
            if x is not None:
                x.set_now(on)
        self._now = card

    def eventFilter(self, obj, e) -> bool:  # noqa: N802
        if e.type() == QEvent.Type.Wheel:
            self._touched()
        return super().eventFilter(obj, e)

    def _touched(self) -> None:
        self._moved = time.monotonic()

    # ------------------------------------------------------------ 만드는 중

    def set_busy(self, on: bool) -> None:
        self._busy = on
        self.working.setVisible(on)
        self.make_button.setVisible(not on)
        self._filter()

    def set_progress(self, x: float, text: str) -> None:
        self.bar.setValue(round(x * 1000))
        self.step.setText(text)

    @property
    def count(self) -> int:
        return len(coaching(self._items))

"""상황판. 두 팀 10명과 목표의 지금 상태를 보여준다.

재생하는 동안 계속 바뀌므로 글자판(QLabel)을 쓰지 않고 직접 그린다. 달라진 칸만 다시 그린다.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace

from owc_core.commentary.prompt import clock
from owc_core.firstperson import Enemy, FirstPerson, Sight
from owc_core.heroes import HeroTable, default_table
from owc_core.schema import SLOTS, TEAM_SIZE, AnalysisResult, FrameState, SegmentKind, Side, SlotState, StatusKind, side_of
from owc_core.ui import icons, theme
from owc_core.ui.healthbar import draw_health, health_kinds
from owc_core.ui.icons import wear
from owc_core.ultguess import UltGuess, UltModel
from PySide6.QtCore import QEvent, QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QGridLayout, QMenu, QToolTip, QVBoxLayout, QWidget

from ..describe import name_of, team, view_text
from .common import tip
from .ink import metrics, pill, put, style, width
from .look import banned, ink_on, signal, status_color, team_color

DIM = 0.42
"""지금 화면에서 읽은 값이 아닐 때의 진하기."""
LOW = 0.35
LIKELY = 0.5
"""적의 궁극기가 준비됐을 확률이 이보다 크면 준비된 것으로 센다."""
BADGE = {StatusKind.STUN: "기절", StatusKind.SLEEP: "수면", StatusKind.ANTIHEAL: "힐밴", StatusKind.BOOST: "강화"}
STATUS_ABOUT = {StatusKind.STUN: "기절해 움직이지 못합니다", StatusKind.SLEEP: "잠들어 움직이지 못합니다", StatusKind.ANTIHEAL: "치유를 받지 못합니다(힐밴)", StatusKind.BOOST: "강화된 상태입니다"}


@dataclass(frozen=True)
class SlotView:
    """한 칸에 보여줄 값. 같으면 다시 그리지 않는다."""

    name: str | None = None
    hero: str | None = None
    ult: int | None = None
    ult_active: bool = False
    hp: float | None = None
    hp_max: int | None = None
    pools: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """hp 가운데 방어구, 보호막, 추가 체력."""
    alive: bool | None = None
    status: tuple[StatusKind, ...] = ()
    """지금 걸려 있는 기절, 수면, 치유 차단, 강화."""
    nano: bool = False
    """강화가 나노 강화제인가."""
    pov: bool = False
    dim: bool = False
    guess: UltGuess | None = None
    """1인칭에서 본 적. ult는 읽은 값이 아니라 어림한 값이다."""

    def badge(self, kind: StatusKind) -> str:
        return "나노" if kind is StatusKind.BOOST and self.nano else BADGE[kind]

    @property
    def health(self) -> str:
        if self.alive is False:
            return "사망"
        if self.hp is None:
            return "체력 모름"
        return f"{round(self.hp * self.hp_max)}/{self.hp_max}" if self.hp_max else f"{round(self.hp * 100)}%"

    @property
    def left(self) -> str:
        """칸에 적는 남은 체력. 최대 체력은 말풍선에만 나온다."""
        return "" if self.hp is None else f"{round(self.hp * self.hp_max)}" if self.hp_max else f"{round(self.hp * 100)}%"

    @property
    def low(self) -> bool:
        return self.alive is not False and self.hp is not None and self.hp <= LOW

    @property
    def charge(self) -> str:
        if self.guess:
            return f"약 {self.ult}% ({round(self.guess.low)}~{round(self.guess.high)}%)"
        return "사용 중" if self.ult_active else "모름" if self.ult is None else "준비" if self.ult >= 100 else f"{self.ult}%"


@dataclass(frozen=True)
class HeadView:
    """목표와 인원. 모르는 값은 None이고 화면에는 비워 둔다."""

    teams: tuple[str, str] = ("블루", "레드")
    alive: tuple[int | None, int | None] = (None, None)
    ults: tuple[str, str] = ("", "")
    """궁극기가 준비된 사람 수. 못 읽은 사람이 있으면 "2+"처럼 적고, 아무도 못 읽었으면 비운다."""
    score: tuple[int, int] | None = None
    points: tuple[str, str] = ("", "")
    goal: str = ""
    """목표 문구. 점령전에서는 거점의 주인이나 열릴 때까지 남은 시간."""
    owner: Side | None = None
    overtime: bool = False
    status: str = ""
    warn: bool = False
    dim: bool = False


class SlotCell(QWidget):
    """선수 한 명. 왼쪽 동그라미는 궁극기, 아래 막대는 체력이다."""

    chosen = Signal(int)

    def __init__(self, slot: int):
        super().__init__()
        self.slot, self.view, self.scale = slot, SlotView(), 1.0
        self.about = lambda: ""
        self._hover = False
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(120, round(48 * self.scale))

    minimumSizeHint = sizeHint

    def show_view(self, v: SlotView) -> None:
        if v == self.view:
            return
        self.view = v
        self.setAccessibleName(f"{v.name or '이름 모름'}, {v.hero or '영웅 모름'}, 궁극기 {v.charge}, {v.health}" + "".join(f", {v.badge(k)}" for k in v.status))
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        v, k = self.view, self.scale
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        dead = v.alive is False
        if v.pov:
            edge = QPen(QColor(signal()), 2)
        elif self.hasFocus() or self._hover:
            edge = QPen(QColor(theme.FAINT), 1)
        else:
            edge = QPen(QColor(theme.LINE), 1) if dead else Qt.PenStyle.NoPen
        p.setPen(edge)
        p.setBrush(QColor(theme.PANEL if dead else theme.BAD_SOFT if v.low and not v.dim else theme.RAISED))
        p.drawRoundedRect(box, 9, 9)

        p.setOpacity(DIM if v.dim else 0.55 if dead else 1.0)
        d = 31 * k
        ring = QRectF(box.left() + 7, box.center().y() - d / 2, d, d)
        self._charge(p, ring, dead)

        x, right = ring.right() + 8, box.right() - 9
        small, row = style(11.5 * k), 17 * k
        y = box.top() + (box.height() - 2 * row - 5 * k) / 2 - (0 if dead else 1)
        if dead:
            y += 2.5 * k
        edge = right
        if v.pov:
            s = 13 * k
            icons.draw(p, "eye", QRectF(right - s, y + (row - s) / 2, s, s), "POV")
            edge -= s + 5
        if v.status and not dead:
            edge -= self._badge(p, edge, y, row) + 5
        put(p, QRectF(x, y, edge - x, row), "l", v.name or "이름 모름", theme.TEXT if v.name else theme.MUTED, style(12.5 * k, True))

        y += row
        used = 0.0
        if dead:
            p.setOpacity(DIM if v.dim else 1.0)
            used = put(p, QRectF(x, y, right - x, row), "r", "사망", theme.BAD, style(11.5 * k, True))
            p.setOpacity(DIM if v.dim else 0.55)
        elif v.left:
            low = v.hp <= LOW
            used = put(p, QRectF(x, y, right - x, row), "r", v.left, theme.BAD if low else theme.TEXT, style(11.5 * k, True if low else 500))
        put(p, QRectF(x, y, right - x - used - 5, row), "l", v.hero or "모름", theme.MUTED, small)

        if not dead and v.hp is not None:
            bar = QRectF(x, y + row + 2 * k, right - x, 4 * k)
            # 기본 체력은 조용한 색으로 두고, 얼마 안 남았을 때만 눈에 띄게 한다
            draw_health(p, bar, v.hp, v.pools, theme.BAD if v.hp <= LOW else theme.MUTED, theme.LINE)
            if StatusKind.ANTIHEAL in v.status:
                # 게임처럼 체력바 둘레에 테두리를 두른다
                p.setPen(QPen(QColor(banned()), 1.3))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(bar.adjusted(-2, -2, 2, 2), 3.5, 3.5)

    def _badge(self, p: QPainter, right: float, y: float, row: float) -> float:
        """이름 옆의 상태 표시. 여러 개면 움직이지 못하는 것을 먼저 보여준다. 차지한 너비를 돌려준다."""
        kind = min(self.view.status, key=list(StatusKind).index)
        text, look = self.view.badge(kind), style(10 * self.scale, True)
        w, h = metrics(look).horizontalAdvance(text) + 9 * self.scale, 14 * self.scale
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(status_color(kind)))
        p.drawRoundedRect(QRectF(right - w, y + (row - h) / 2, w, h), 4, 4)
        put(p, QRectF(right - w, y + (row - h) / 2, w, h), "c", text, ink_on(), look)
        return w

    def _charge(self, p: QPainter, r: QRectF, dead: bool) -> None:
        """궁극기. 차오르는 동안은 고리와 숫자, 준비되면 초록, 쓰는 중이면 주황으로 가득 찬다."""
        v, k = self.view, self.scale
        if v.guess:
            self._guessed(p, r)
            return
        ready = v.ult is not None and v.ult >= 100
        if v.ult_active or ready:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(signal() if v.ult_active else theme.GOOD))
            p.drawEllipse(r)
            m = r.width() * 0.24
            icons.draw(p, "zap" if v.ult_active else "check", r.adjusted(m, m, -m, -m), ink_on(), 2.8)
            return
        w = 3 * k
        in_ = r.adjusted(w / 2, w / 2, -w / 2, -w / 2)
        pen = QPen(QColor(theme.LINE), w)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if v.ult is None:
            pen.setWidthF(1.5)
            pen.setDashPattern([2.5, 2.5])
            p.setPen(pen)
            p.drawEllipse(in_)
            put(p, r, "c", "–", theme.FAINT, style(11 * k))
            return
        p.setPen(pen)
        p.drawEllipse(in_)
        pen = QPen(QColor(team_color(side_of(self.slot))), w)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        if v.ult:
            p.drawArc(in_, 90 * 16, -round(v.ult * 3.6 * 16))
        put(p, r, "c", str(v.ult), theme.TEXT, style(11 * k, True))

    def _guessed(self, p: QPainter, r: QRectF) -> None:
        """어림한 궁극기. 확실한 만큼은 진하게, 그럴 수도 있는 만큼은 옅게 그린다. 준비됐을 것 같으면 초록이다."""
        g, k = self.view.guess, self.scale
        w = 3 * k
        in_ = r.adjusted(w / 2, w / 2, -w / 2, -w / 2)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(theme.LINE), w))
        p.drawEllipse(in_)
        ink = QColor(theme.GOOD if g.ready >= LIKELY else team_color(side_of(self.slot)))
        soft = QColor(ink)
        soft.setAlphaF(0.4)
        for part, color in ((g.high, soft), (g.low, ink)):
            pen = QPen(color, w)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            p.setPen(pen)
            p.drawArc(in_, 90 * 16, -round(part * 3.6 * 16))
        put(p, r, "c", f"~{self.view.ult}", theme.GOOD if g.ready >= LIKELY else theme.MUTED, style(9.5 * k, True))

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ToolTip:
            QToolTip.showText(e.globalPos(), tip(self.about()), self)
            return True
        if e.type() in (QEvent.Type.Enter, QEvent.Type.Leave):
            self._hover = e.type() == QEvent.Type.Enter
            self.update()
        return super().event(e)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self.rect().contains(e.position().toPoint()):
            self.chosen.emit(self.slot)

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.chosen.emit(self.slot)
        else:
            super().keyPressEvent(e)


class Scoreboard(QWidget):
    """인원, 점수, 목표."""

    def __init__(self) -> None:
        super().__init__()
        self.view, self.scale = HeadView(), 1.0

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(260, round(84 * self.scale))

    minimumSizeHint = sizeHint

    def show_view(self, v: HeadView) -> None:
        if v != self.view:
            self.view = v
            self.setAccessibleName(" ".join(x for x in (v.goal, v.status) if x))
            self.setToolTip(tip("\n".join(
                f"{name}: 생존 {'모름' if n is None else f'{n}명'} · 궁극기 준비 {f'{u}명' if u else '모름'}" for name, n, u in zip(v.teams, v.alive, v.ults)
            )))
            self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        v, k, w = self.view, self.scale, float(self.width())
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setOpacity(DIM if v.dim else 1.0)
        small, strong, big = style(12 * k), style(14 * k, True), style(21 * k, True)

        row = 24 * k
        middle = 0.0
        if v.score:
            middle = put(p, QRectF(0, 0, w, row + 14 * k), "c", f"{v.score[0]} : {v.score[1]}", theme.TEXT, big)
        elif v.overtime:
            middle = width("추가 시간", style(11 * k, True)) + 24
        room = (w - middle) / 2 - 10
        for i, side in enumerate(Side):
            left = side is Side.LEFT
            at = "l" if left else "r"
            put(p, QRectF(2 if left else w - room - 2, 0, room, row), at, v.teams[i], team_color(side), strong)
            self._heads(p, i, side, row + 3 * k)
            text, at_x, tiny = f"궁 {v.ults[i]}", 2 + TEAM_SIZE * 16 * k + 3 * k, style(11 * k, True)
            wide = width(text, tiny) + 2
            if v.ults[i] and at_x + wide <= (w - middle) / 2 - 2:  # 좁으면 말풍선에만 남긴다
                box = QRectF(at_x if left else w - at_x - wide, row - 2 * k, wide, 15 * k)
                put(p, box, at, text, theme.MUTED if v.ults[i] == "0" else theme.TEXT, tiny)

        y, row = row + 14 * k, 18 * k
        for i, at in enumerate("lr"):
            put(p, QRectF(2, y, w - 4, row), at, v.points[i], theme.MUTED, small)
        if v.overtime:
            s = style(11 * k, True)
            wide = width("추가 시간", s) + (row + 1) * 0.8
            pill(p, (w + wide) / 2, y if v.score else 8 * k, row + 1, "추가 시간", s, theme.WARN, ink_on())

        side = max(width(x, small) for x in v.points) + 8
        if v.goal and not v.overtime or v.goal and not v.score:
            self._goal(p, QRectF(side, y, w - 2 * side, row), small)
        y += row + 2 * k
        p.setOpacity(1.0)
        status = v.status if not (v.goal and v.overtime and v.score) else f"{v.goal} · {v.status}"
        put(p, QRectF(2, y, w - 4, row), "c", status, theme.WARN if v.warn else theme.MUTED, small)

    def _goal(self, p: QPainter, r: QRectF, s) -> None:
        v = self.view
        dot = 13.0 if v.owner else 0.0
        used = min(width(v.goal, s), r.width() - dot)
        x = r.center().x() - (used + dot) / 2
        if v.owner:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(team_color(v.owner)))
            p.drawEllipse(QRectF(x, r.center().y() - 4, 8, 8))
        put(p, QRectF(x + dot, r.top(), used + 1, r.height()), "l", v.goal, theme.TEXT, s)

    def _heads(self, p: QPainter, i: int, side: Side, y: float) -> None:
        """살아 있는 사람 수. 다섯 칸 가운데 산 만큼 채운다."""
        n, k = self.view.alive[i], self.scale
        w, gap = 13 * k, 3 * k
        p.setPen(Qt.PenStyle.NoPen)
        for m in range(TEAM_SIZE):
            x = 2 + m * (w + gap) if side is Side.LEFT else self.width() - 2 - w - m * (w + gap)
            p.setBrush(QColor(team_color(side) if n is not None and m < n else theme.LINE))
            p.drawRoundedRect(QRectF(x, y, w, 5 * k), 2, 2)


class Board(QWidget):
    rename = Signal(int)
    """이 칸의 선수 이름을 고치고 싶다."""
    follow = Signal(int)
    """이 칸의 선수 코칭만 보고 싶다."""

    def __init__(self) -> None:
        super().__init__()
        self._r: AnalysisResult | None = None
        self._table = default_table()
        self._times: list[float] = []
        self._live: list[int] = []
        self._shown: tuple | None = None
        self._base: list[SlotView] = []
        """체력을 뺀 나머지는 화면을 새로 읽은 때에만 바뀌므로 만들어 둔다."""
        self._t = 0.0
        self.first = False
        """1인칭으로 볼 것인가. 켜면 보고 있는 선수가 게임 안에서 알 수 있었던 것만 보여준다."""
        self._model: UltModel | None = None
        self._eyes: dict[int, FirstPerson] = {}
        self._me: int | None = None
        self.head = Scoreboard()
        self.cells = [SlotCell(i) for i in range(SLOTS)]
        grid = QGridLayout()
        grid.setSpacing(5)
        for c in self.cells:
            grid.addWidget(c, c.slot % TEAM_SIZE, c.slot // TEAM_SIZE)
            c.chosen.connect(self._menu)
            c.about = lambda s=c.slot: self._about(s)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(self.head)
        lay.addLayout(grid)
        theme.watch.changed.connect(self._repaint)

    def _repaint(self) -> None:
        for w in (self.head, *self.cells):
            w.update()

    def set_scale(self, k: float) -> None:
        if k == self.head.scale:
            return
        for w in (self.head, *self.cells):
            w.scale = k
            w.updateGeometry()
            w.update()

    def set_first(self, on: bool) -> None:
        self.first = on
        self.refresh()

    def _sight(self, t: float) -> Sight | None:
        """보고 있는 선수가 아는 것. 전지적으로 볼 때와 누구 시점인지 모를 때는 None."""
        view = self._r.view_at(t)
        if view is not None and view.pov is not None:
            self._me = view.pov
        if not self.first or self._me is None:
            return None
        if self._me not in self._eyes:
            self._eyes[self._me] = FirstPerson(self._r, self._me, self._model)
        return self._eyes[self._me].at(t)

    def _enemy(self, slot: int, name: str | None, e: Enemy, dim: bool) -> SlotView:
        g = e.ult
        return SlotView(name=name, hero=self._table.name(e.hero), ult=round(g.value) if g else None, alive=False if e.away else None, guess=g, dim=dim)

    def set_result(self, r: AnalysisResult, table: HeroTable, model: UltModel | None = None) -> None:
        self._r, self._table, self._model = r, table, model
        self._eyes, self._me = {}, next((v.pov for v in r.views if v.pov is not None), None)
        self._times = [f.t for f in r.frames]
        self._live, last = [], -1
        for i, f in enumerate(r.frames):
            last = i if f.hud and f.slots else last
            self._live.append(last)
        self.refresh()

    def refresh(self) -> None:
        """이름처럼 분석 결과 자체가 바뀐 뒤에 부른다."""
        self._shown = None
        self.show_at(self._t)

    def _find(self, t: float) -> tuple[FrameState | None, FrameState | None]:
        """(지금 화면, 값을 가져올 화면). 지금 화면에서 못 읽었으면 마지막으로 읽은 화면을 쓴다."""
        i = bisect_right(self._times, t + 1e-6) - 1
        if i < 0:
            return None, None
        k = self._live[i]
        return self._r.frames[i], self._r.frames[k] if k >= 0 else None

    def show_at(self, t: float) -> None:
        self._t = t
        r = self._r
        if r is None:
            return
        now, f = self._find(t)
        view, seg = r.view_at(t), r.segment_at(t)
        key = (now.t if now else None, view, seg.id if seg else None)
        if key == self._shown:
            self._show_health(t)
            return
        self._shown = key
        fresh = now is not None and now.hud
        at = f.t if f else t
        self._base = []
        sight = self._sight(at)
        for c in self.cells:
            if sight and c.slot in sight.enemies:
                self._base.append(self._enemy(c.slot, name_of(r, at, c.slot), sight.enemies[c.slot], not fresh))
                continue
            s = f.slot(c.slot) if f else SlotState()
            self._base.append(
                SlotView(
                    name=name_of(r, at, c.slot), hero=self._table.name(s.hero), ult=s.ult, ult_active=s.ult_active,
                    hp=s.hp, hp_max=s.hp_max, pools=(s.armor, s.shield, s.over), alive=s.alive,
                    pov=fresh and view is not None and view.pov == c.slot, dim=f is not None and not (fresh and s.seen),
                )
            )
        self._show_health(t)
        head = self._head(now, f, view_text(r, view) if view else "", seg.kind if seg else None)
        self.head.show_view(self._from_eyes(head, sight) if sight else head)

    @staticmethod
    def _from_eyes(v: HeadView, sight: Sight) -> HeadView:
        """적의 인원과 궁극기 수도 아는 만큼만 적는다."""
        i = 0 if min(sight.enemies) == 0 else 1
        guess = [e.ult for e in sight.enemies.values() if e.ult]
        alive, ults = list(v.alive), list(v.ults)
        alive[i] = sum(not e.away for e in sight.enemies.values())
        ults[i] = f"~{sum(g.ready >= LIKELY for g in guess)}" if guess else ""
        return replace(v, alive=tuple(alive), ults=tuple(ults))

    def _show_health(self, t: float) -> None:
        """체력은 다른 값보다 촘촘하게 읽어 두었다. 그 사이의 값이 없으면 마지막으로 읽은 화면의 값을 그대로 쓴다."""
        track = self._r.health
        hidden = set(self._eyes[self._me].known.enemies) if self.first and self._me in self._eyes else set()
        for c, v in zip(self.cells, self._base):
            if c.slot in hidden:
                c.show_view(v)
                continue
            hp = track.at(t, c.slot) if track and not v.dim else None
            now = [] if v.dim else self._r.statuses_at(t, c.slot)
            if now:
                v = replace(v, status=tuple(x.kind for x in now), nano=any(x.by is not None for x in now))
            c.show_view(v if hp is None else replace(
                v, hp=hp, hp_max=track.full(t, c.slot) or v.hp_max, pools=track.pools(t, c.slot) or v.pools, alive=hp > 0,
            ))

    def _head(self, now: FrameState | None, f: FrameState | None, view: str, phase: SegmentKind | None) -> HeadView:
        r, c = self._r, f.center if f else None
        out = HeadView(teams=tuple(team(r, f.t if f else self._t, side) for side in Side))
        if f:
            out = replace(out, alive=(f.alive_left, f.alive_right), ults=tuple(self._ready(f, side) for side in Side))
        if c:
            points = [
                " · ".join(x for x in (progress or "", clock(time) if time is not None else "") if x)
                for progress, time in ((c.progress_left, c.clock_left), (c.progress_right, c.clock_right))
            ]
            goal = c.objective or ""
            if c.opens_in is not None:
                goal = f"거점이 열릴 때까지 {c.opens_in:.0f}초"
            elif c.owner:
                goal = f"거점은 {out.teams[0 if c.owner is Side.LEFT else 1]}가 차지"
            out = replace(
                out, points=tuple(points), goal=goal, owner=c.owner, overtime=c.overtime,
                score=None if c.score_left is None or c.score_right is None else (c.score_left, c.score_right),
            )
        if now is None or not now.hud:
            old = f"{r.played(now.t) - r.played(f.t):.0f}초 전 값" if now and f else ""
            why = "경기 화면이 아님" if phase is SegmentKind.NO_GAME else "상태 표시가 안 보임"
            return replace(out, dim=True, warn=f is not None, status=" · ".join(x for x in (why, old) if x))
        bits = [view, "교전 중" if phase is SegmentKind.FIGHT else "정비" if phase is SegmentKind.NEUTRAL else ""]
        if now.paused:
            bits.append("화면 멈춤")
        if now.zoom != 1.0:
            bits.append("확대 화면")
        return replace(out, status=" · ".join(x for x in bits if x))

    @staticmethod
    def _ready(f: FrameState, side: Side) -> str:
        """궁극기가 준비된 사람 수를 적은 글."""
        known = [s.ult for s in (f.slot(i) for i in range(SLOTS) if side_of(i) is side) if s.ult is not None]
        return f"{sum(u >= 100 for u in known)}{'' if len(known) == TEAM_SIZE else '+'}" if known else ""

    def _about_enemy(self, v: SlotView, slot: int) -> str:
        sight = self._sight(self._t)
        e = sight.enemies.get(slot) if sight else None
        lines = [v.name or "이름 모름", f"영웅 {v.hero or '모름'}", f"궁극기 {v.charge}"]
        if e and e.ult:
            lines.append(f"지금 쓸 수 있을 가능성 {round(e.ult.ready * 100)}%")
            lines.append(f"{sight.t - e.ult.since:.0f}초 전에 궁극기를 썼습니다" if e.ult.since is not None else "이번 라운드에 아직 궁극기를 안 썼습니다")
        if e and e.died is not None and e.died < 60:
            lines.append(f"{e.died:.0f}초 전에 죽었습니다")
        lines.append("적의 체력과 상태는 게임 안에서 볼 수 없어 숨겼습니다")
        return "\n".join(lines)

    def _about(self, slot: int) -> str:
        """칸 위에 마우스를 올렸을 때의 설명."""
        v = self.cells[slot].view
        now, f = self._find(self._t) if self._r else (None, None)
        if self.first and self._me in self._eyes and slot in self._eyes[self._me].known.enemies:
            return self._about_enemy(v, slot)
        s = f.slot(slot) if f else SlotState()
        hero = self._table.get(s.hero)
        lines = [v.name or "이름 모름", f"영웅 {v.hero or '모름'}", f"궁극기 {v.charge}" + (f" ({hero.ult})" if hero else "")]
        lines.append(v.health if v.alive is False or v.hp is None else f"체력 {v.health} ({round(v.hp * 100)}%)")
        if v.alive is not False and any(v.pools):
            lines.append(health_kinds(v.pools, v.hp_max) + " 포함")
        if self._r and (charge := self._r.charge_at(self._t, slot)) is not None:
            lines.append(f"레일건 충전 {charge}")
        if v.status and v.alive is not False:
            lines.append("지금 " + ", ".join("나노 강화제를 받았습니다" if v.badge(k) == "나노" else STATUS_ABOUT[k] for k in v.status))
        if v.dim and now:
            back = reversed(self._r.frames[: self._live[bisect_right(self._times, self._t + 1e-6) - 1] + 1])
            seen = next((x.t for x in back if x.slots and x.slots[slot].seen), None)
            if seen is not None:
                lines.append(f"화면에 안 보여 {self._r.played(self._t) - self._r.played(seen):.0f}초 전 값입니다")
        lines.append("누르면 이름을 고치거나 이 선수의 코칭만 볼 수 있습니다")
        return "\n".join(lines)

    def _menu(self, slot: int) -> None:
        if self._r is None:
            return
        cell = self.cells[slot]
        m = QMenu(self)
        m.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        wear(m.addAction("이 선수의 코칭만 보기", lambda: self.follow.emit(slot)), "message-square-text", size=16)
        wear(m.addAction("이름 고치기…", lambda: self.rename.emit(slot)), "pencil", size=16)
        m.popup(cell.mapToGlobal(QPoint(8, cell.height() - 4)))

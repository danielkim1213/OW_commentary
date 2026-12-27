"""스킬 화면. 열 명의 스킬이 지금 돌아왔는지, 몇 초 남았는지, 어떤 특전을 골랐는지 보여준다."""

from __future__ import annotations

from dataclasses import dataclass

from owc_core.firstperson import Enemy, FirstPerson
from owc_core.heroes import HeroTable, default_table
from owc_core.schema import SLOTS, TEAM_SIZE, AnalysisResult, SkillUse, side_of
from owc_core.skillbook import DOWN, ON, READY, UNKNOWN, SkillBook, SkillNow
from owc_core.skillguess import SkillGuess, SkillModel
from owc_core.ui import theme
from owc_core.ui.player import format_time
from PySide6.QtCore import QEvent, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QScrollArea, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from ..describe import name_of, player
from .common import tip
from .ink import put, style, width
from .look import ink_on, signal, team_color

RECENT = 5
"""방금 쓴 스킬을 몇 줄까지 보여줄지."""
WITHIN = 8.0
LIKELY, UNLIKELY = 0.7, 0.3
"""어림한 스킬이 준비됐다고, 또는 대기 중이라고 말할 만한 확률."""


def wait_text(s: SkillNow) -> str:
    """칩 오른쪽에 적는 말."""
    if s.phase == ON:
        return "사용 중"
    if s.phase == DOWN:
        return f"{max(s.wait, 0.1):.1f}" if s.wait else "대기"
    if s.charges is not None:
        return f"{s.charges}회"
    if s.phase == UNKNOWN:
        return f"{s.ago:.0f}초 전"
    return ""


def about(s: SkillNow) -> str:
    """칩 위에 마우스를 올렸을 때의 설명."""
    state = {READY: "쓸 수 있습니다", ON: "지금 쓰는 중입니다", DOWN: f"{s.wait:.1f}초 뒤에 돌아옵니다" if s.wait else "대기 중입니다", UNKNOWN: "언제 다시 쓸 수 있는지는 알 수 없습니다"}[s.phase]
    lines = [s.name, state]
    if s.charges is not None:
        lines.append(f"남은 횟수 {s.charges}")
    if s.total:
        lines.append(f"재사용 대기시간 {s.total:g}초")
    if s.ago is not None:
        lines.append(f"{s.ago:.1f}초 전에 썼습니다")
    return "\n".join(lines)


def guess_text(g: SkillGuess) -> str:
    return f"{round(g.ready * 100)}%"


def about_guess(g: SkillGuess, t: float) -> str:
    """어림한 스킬 칩 위에 마우스를 올렸을 때의 설명."""
    lines = [g.name, f"지금 쓸 수 있을 가능성 {guess_text(g)}"]
    if g.heard is not None:
        lines.append(f"{t - g.heard:.0f}초 전에 이 스킬 소리가 난 것 같습니다")
    elif UNLIKELY < g.ready < LIKELY:
        lines.append("뚜렷한 소리를 듣지 못해 확실하지 않습니다")
    return "\n".join([*lines, f"쓰면 보통 {g.cooldown:.0f}초 뒤에 돌아옵니다"])


@dataclass(frozen=True)
class Charge:
    """무기에 모인 충전량(소전의 레일건)."""

    name: str
    value: int | None
    """모르면 None."""

    @property
    def text(self) -> str:
        return "모름" if self.value is None else str(self.value)

    def about(self) -> str:
        if self.value is None:
            return f"{self.name}\n지금은 충전량이 화면에 안 보입니다"
        more = "\n궁극기를 쓰는 동안에는 150까지 찹니다" if self.value > FULL_CHARGE else ""
        return f"{self.name}\n충전량 {self.value}{more}"


FULL_CHARGE = 100


@dataclass(frozen=True)
class RowView:
    name: str = ""
    hero: str = ""
    perks: tuple[tuple[str, bool], ...] = ()
    """(특전 이름, 주요 특전인가)."""
    skills: tuple[SkillNow | SkillGuess, ...] = ()
    charge: Charge | None = None
    dead: bool = False
    pov: bool = False
    t: float = 0.0
    """어림한 스킬의 설명에 몇 초 전인지 적을 때 쓴다."""

    @property
    def chips(self) -> tuple[SkillNow | SkillGuess | Charge, ...]:
        return (*((self.charge,) if self.charge else ()), *self.skills)


class PlayerRow(QWidget):
    """선수 한 명의 스킬들. 두 줄로 나눠 놓는다."""

    def __init__(self, slot: int):
        super().__init__()
        self.slot, self.view, self.scale = slot, RowView(), 1.0
        self._chips: list[tuple[QRectF, SkillNow | SkillGuess | Charge]] = []
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def _height(self) -> int:
        k, n = self.scale, len(self.view.chips)
        return round((26 + (25 * -(-n // 2) if n else 0) + 8) * k)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(240, self._height())

    minimumSizeHint = sizeHint

    def show_view(self, v: RowView) -> None:
        if v == self.view:
            return
        grown = len(v.chips) != len(self.view.chips)
        self.view = v
        if grown:
            self.updateGeometry()
        self.setAccessibleName(f"{v.name}, {v.hero}, " + ", ".join(f"{s.name} {_said(s)}" for s in v.chips))
        self.update()

    def set_scale(self, k: float) -> None:
        self.scale = k
        self.updateGeometry()
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        v, k = self.view, self.scale
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, row = float(self.width()), 20 * k
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(signal() if v.pov else team_color(side_of(self.slot))))
        p.drawRoundedRect(QRectF(0, 3 * k, 3, row - 4 * k), 1.5, 1.5)
        p.setOpacity(0.5 if v.dead else 1.0)
        x = 9 + put(p, QRectF(9, 0, w * 0.42, row), "l", v.name, theme.TEXT, style(12.5 * k, True)) + 6
        x += put(p, QRectF(x, 0, w * 0.3, row), "l", v.hero, theme.MUTED, style(11.5 * k)) + 8
        # 특전은 남은 자리에 오른쪽부터 놓는다. 주요 특전을 먼저 보여준다
        right, small = w - 1, style(10.5 * k, 500)
        for name, major in reversed(v.perks):
            wide = min(width(name, small) + 12 * k, right - x)
            if wide < 34 * k:
                break
            box = QRectF(right - wide, 2.5 * k, wide, 15 * k)
            p.setPen(QPen(QColor(theme.MUTED if major else theme.LINE), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(box, box.height() / 2, box.height() / 2)
            put(p, box.adjusted(5 * k, 0, -5 * k, 0), "c", name, theme.TEXT if major else theme.MUTED, small)
            right -= wide + 4 * k
        self._chips = []
        gap = 5.0
        half = (w - 9 - gap) / 2
        for i, s in enumerate(v.chips):
            box = QRectF(9 + (i % 2) * (half + gap), row + 3 * k + (i // 2) * 25 * k, half, 21 * k)
            self._chips.append((box, s))
            (self._gauge if isinstance(s, Charge) else self._maybe if isinstance(s, SkillGuess) else self._chip)(p, box, s)

    def _gauge(self, p: QPainter, box: QRectF, c: Charge) -> None:
        """충전량만큼 왼쪽부터 찬다. 100이 넘으면(궁극기) 강조색이 된다."""
        k, v = self.scale, c.value or 0
        over = v > FULL_CHARGE
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.RAISED))
        p.drawRoundedRect(box, 6, 6)
        if v:
            p.save()
            p.setClipRect(QRectF(box.left(), box.top(), box.width() * min(v / FULL_CHARGE, 1.0), box.height()))
            p.setBrush(QColor(signal() if over else theme.LINE))
            p.drawRoundedRect(box, 6, 6)
            p.restore()
        ink = ink_on() if over else theme.TEXT if c.value is not None else theme.MUTED
        used = put(p, box.adjusted(0, 0, -8 * k, 0), "r", c.text, ink, style(11.5 * k, True))
        put(p, QRectF(box.left() + 8 * k, box.top(), box.width() - 16 * k - used - 4, box.height()), "l", c.name, ink, style(11.5 * k))

    def _maybe(self, p: QPainter, box: QRectF, g: SkillGuess) -> None:
        """어림한 스킬. 준비됐을 확률만큼 왼쪽부터 찬다. 확실히 읽은 스킬과 헷갈리지 않게 테두리만 그린다."""
        k = self.scale
        p.save()
        p.setClipRect(QRectF(box.left(), box.top(), box.width() * g.ready, box.height()))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.RAISED))
        p.drawRoundedRect(box, 6, 6)
        p.restore()
        p.setPen(QPen(QColor(theme.LINE), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
        likely = g.ready >= LIKELY
        if likely:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.GOOD))
            p.drawEllipse(QRectF(box.left() + 7 * k, box.center().y() - 3 * k, 6 * k, 6 * k))
        left = box.left() + (18 * k if likely else 8 * k)
        used = put(p, box.adjusted(0, 0, -8 * k, 0), "r", guess_text(g), theme.TEXT if likely or g.ready <= UNLIKELY else theme.MUTED, style(11.5 * k, likely or g.ready <= UNLIKELY))
        put(p, QRectF(left, box.top(), box.right() - 8 * k - used - 4 - left, box.height()), "l", g.name, theme.TEXT if likely else theme.MUTED, style(11.5 * k))

    def _chip(self, p: QPainter, box: QRectF, s: SkillNow) -> None:
        k = self.scale
        on, down = s.phase == ON, s.phase == DOWN
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(signal() if on else theme.RAISED))
        p.drawRoundedRect(box, 6, 6)
        if down and s.wait and s.total:
            # 게임의 스킬 칸처럼 돌아올수록 차오른다
            done = min(max(1 - s.wait / s.total, 0.0), 1.0)
            p.save()
            p.setClipRect(QRectF(box.left(), box.top(), box.width() * done, box.height()))
            p.setBrush(QColor(theme.LINE))
            p.drawRoundedRect(box, 6, 6)
            p.restore()
        ready = s.phase == READY
        if ready:
            p.setBrush(QColor(theme.GOOD))
            p.drawEllipse(QRectF(box.left() + 7 * k, box.center().y() - 3 * k, 6 * k, 6 * k))
        left = box.left() + (18 * k if ready else 8 * k)
        ink = ink_on() if on else theme.TEXT if ready else theme.MUTED
        text = wait_text(s)
        used = put(p, box.adjusted(0, 0, -8 * k, 0), "r", text, ink_on() if on else theme.TEXT if down else theme.MUTED, style(11.5 * k, down or on)) if text else 0.0
        put(p, QRectF(left, box.top(), box.right() - 8 * k - used - 4 - left, box.height()), "l", s.name, ink, style(11.5 * k))

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ToolTip:
            at = e.position() if hasattr(e, "position") else e.pos()
            s = next((s for box, s in self._chips if box.contains(at.x(), at.y())), None)
            text = (s.about() if isinstance(s, Charge) else about_guess(s, self.view.t) if isinstance(s, SkillGuess) else about(s)) if s else "\n".join([f"{self.view.name} ({self.view.hero or '영웅 모름'})", *(f"{'주요' if m else '보조'} 특전 {n}" for n, m in self.view.perks)])
            QToolTip.showText(e.globalPos(), tip(text), self)
            return True
        return super().event(e)


def _said(s: SkillNow | SkillGuess | Charge) -> str:
    """화면을 읽어 주는 프로그램에 넘기는 말."""
    if isinstance(s, Charge):
        return s.text
    return f"준비됐을 가능성 {guess_text(s)}" if isinstance(s, SkillGuess) else wait_text(s) or "준비"


class RecentUses(QWidget):
    """방금 쓴 스킬. 누르면 그 순간으로 간다."""

    go = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[SkillUse, str, str]] = []
        """(사용, 몇 초 전, 누가 무엇을)."""
        self.scale = 1.0
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(240, round((RECENT * 19 + 4) * self.scale))

    minimumSizeHint = sizeHint

    def show_rows(self, rows: list[tuple[SkillUse, str, str]]) -> None:
        if [x[1:] for x in rows] != [x[1:] for x in self.rows]:
            self.rows = rows
            self.update()

    def set_scale(self, k: float) -> None:
        self.scale = k
        self.updateGeometry()
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p, k = QPainter(self), self.scale
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.rows:
            put(p, QRectF(0, 0, self.width(), 19 * k), "l", f"최근 {WITHIN:.0f}초 동안 쓴 스킬이 없습니다", theme.FAINT, style(11.5 * k))
        for i, (u, ago, text) in enumerate(self.rows):
            y = i * 19 * k
            put(p, QRectF(0, y, 46 * k, 19 * k), "r", ago, theme.MUTED, style(11 * k))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(team_color(side_of(u.slot))))
            p.drawEllipse(QRectF(53 * k, y + 6.5 * k, 6 * k, 6 * k))
            put(p, QRectF(65 * k, y, self.width() - 66 * k, 19 * k), "l", text, theme.TEXT if i == 0 else theme.MUTED, style(12 * k, i == 0))

    def _row(self, y: float) -> SkillUse | None:
        i = int(y // (19 * self.scale))
        return self.rows[i][0] if 0 <= i < len(self.rows) else None

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        u = self._row(e.position().y())
        self.setCursor(Qt.CursorShape.PointingHandCursor if u else Qt.CursorShape.ArrowCursor)
        self.setToolTip(tip(f"{format_time(u.t)}로 가기") if u else "")

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and (u := self._row(e.position().y())):
            self.go.emit(u.t)


class SkillPanel(QWidget):
    go = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self._r: AnalysisResult | None = None
        self._table = default_table()
        self._book: SkillBook | None = None
        self._t = 0.0
        self.first = False
        """1인칭이면 보고 있는 선수의 스킬과, 소리로 어림한 적의 스킬만 보여준다. 남의 대기시간은 게임 안에서 안 보인다."""
        self._model: SkillModel | None = None
        self._eyes: dict[int, FirstPerson] = {}
        self._me: int | None = None
        self.recent = RecentUses()
        self.recent.go.connect(lambda t: self.go.emit(max(t - 1.0, 0.0)))  # 쓰는 순간이 보이게 조금 앞으로 간다
        self.rows = [PlayerRow(i) for i in range(SLOTS)]
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 2, 8, 6)
        lay.setSpacing(0)
        for i, w in enumerate(self.rows):
            if i == TEAM_SIZE:
                lay.addSpacing(8)
            lay.addWidget(w)
        lay.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setWidget(body)
        out = QVBoxLayout(self)
        out.setContentsMargins(0, 0, 0, 0)
        out.setSpacing(8)
        out.addWidget(self.recent)
        out.addWidget(self.scroll, 1)
        theme.watch.changed.connect(self._repaint)

    @property
    def usable(self) -> bool:
        """누가 어떤 스킬을 썼는지 이름까지 있거나, 적의 스킬을 어림할 수 있는 결과인가."""
        return bool(self._book) or self._guessable

    @property
    def _guessable(self) -> bool:
        return self._r is not None and self._r.heard is not None and self._model is not None and self._me is not None

    def _enemies(self, t: float) -> dict[int, Enemy]:
        """어림할 스킬이 있는 적들. 1인칭으로 볼 때와, 남의 스킬을 읽은 적이 없는 결과에서만 쓴다."""
        if not self._guessable or not (self.first or not self._book):
            return {}
        if self._me not in self._eyes:
            self._eyes[self._me] = FirstPerson(self._r, self._me, None, self._model)
        sight = self._eyes[self._me].at(t)
        return {i: e for i, e in sight.enemies.items() if e.skills} if sight else {}

    def _repaint(self) -> None:
        for w in (self.recent, *self.rows):
            w.update()

    def set_scale(self, k: float) -> None:
        for w in (self.recent, *self.rows):
            w.set_scale(k)

    def set_result(self, r: AnalysisResult, table: HeroTable, model: SkillModel | None = None) -> None:
        self._r, self._table, self._book, self._model, self._eyes = r, table, SkillBook(r), model, {}
        self._me = next((v.pov for v in r.views if v.pov is not None), None)
        self.show_at(0.0)

    def set_first(self, on: bool) -> None:
        self.first = on
        self.show_at(self._t)

    def show_at(self, t: float) -> None:
        """재생하는 동안 계속 불린다. 가려져 있으면 시각만 적어 둔다."""
        self._t = t
        if not self.usable or not self.isVisible():
            return
        r, book = self._r, self._book
        f, view = r.frame_at(t), r.view_at(t)
        if view is not None and view.pov is not None:
            self._me = view.pov
        only = self._me if self.first else None
        enemies = self._enemies(t)
        for w in self.rows:
            w.setVisible(w.slot in enemies or (only is None and bool(book)) or w.slot == only)
            if w.isHidden():
                continue
            s = f.slot(w.slot) if f else None
            hero = s.hero if s else None
            if e := enemies.get(w.slot):
                w.show_view(RowView(name=name_of(r, t, w.slot) or "이름 모름", hero=self._table.name(e.hero) or "", skills=e.skills, dead=e.away, t=t))
                continue
            w.show_view(RowView(
                name=name_of(r, t, w.slot) or "이름 모름", hero=self._table.name(hero) or "",
                perks=tuple((p.name or p.perk, p.major) for p in book.perks(t, w.slot, hero)),
                skills=tuple(book.at(t, w.slot, hero)), charge=self._charge(t, w.slot, hero), dead=bool(s) and s.alive is False, pov=view is not None and view.pov == w.slot,
            ))
        rows = [
            (u, f"{t - u.t:.1f}초 전", f"{player(r, u.t, u.slot)} ({self._table.name(u.hero)}) {u.name or u.skill}") for u in book.recent(t, WITHIN, RECENT if only is None else 60) if only is None or u.slot == only
        ]
        for i, e in enemies.items():
            for g in e.skills:
                if g.heard is not None and 0 <= t - g.heard <= WITHIN:
                    u = SkillUse(t=g.heard, slot=i, hero=e.hero, skill=g.skill, name=g.name)
                    rows.append((u, f"{t - u.t:.1f}초 전", f"{player(r, u.t, i)} ({self._table.name(e.hero)}) {g.name} 소리"))
        self.recent.show_rows(sorted(rows, key=lambda x: -x[0].t)[:RECENT])

    def _charge(self, t: float, slot: int, hero: str | None) -> Charge | None:
        x = next((c for c in self._r.charges if c.slot == slot and c.hero == hero), None)
        return Charge(f"{x.name} 충전", self._r.charge_at(t, slot)) if x else None

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        self.show_at(self._t)

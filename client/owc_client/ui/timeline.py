"""경기 전체를 한 줄로 보여주는 타임라인. 누르거나 끌면 그 시각으로 간다.

긴 영상에서도 가볍도록 배경은 한 번만 그려 두고, 재생 중에는 바늘이 지나간 자리만 다시 그린다.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from functools import lru_cache

from owc_core.heroes import HeroTable, default_table
from owc_core.schema import AnalysisResult, Event, EventType, SegmentKind, Side, SkillUse, StatusKind, ViewKind, side_of
from owc_core.ui import theme
from owc_core.ui.player import format_time
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

from ..describe import event_text, player, segment_text, status_text, team, view_text
from .common import tip
from .ink import font, metrics, style
from .look import ink_on, signal, status_color, team_color

IN_TEAM = {EventType.DEATH, EventType.ULT_USED, EventType.ULT_READY}
IN_MIDDLE = {EventType.CAPTURE, EventType.SCORE}
GUTTER, EDGE = 52, 14
AXIS = (2, 15)
VIEW = (21, 15)
SEGMENT = (40, 20)
LEFT, RIGHT = (64, 15), (81, 15)
HEIGHT = 100
SMALL, BOLD = style(11), style(11, True)
NEAR = 9
"""마우스에서 이만큼(px) 안에 있는 사건을 설명한다."""
STAMP = 22
STEPS = (5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600)


def mark(p: QPainter, type_: EventType, x: float, y: float, color: str) -> None:
    """사건 표시. 색을 구분하기 어려워도 알 수 있게 모양을 다르게 한다."""
    c = QColor(color)
    p.setBrush(Qt.BrushStyle.NoBrush)
    if type_ is EventType.DEATH:
        p.setPen(QPen(c, 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(x - 3, y - 3), QPointF(x + 3, y + 3))
        p.drawLine(QPointF(x - 3, y + 3), QPointF(x + 3, y - 3))
    elif type_ in (EventType.ULT_USED, EventType.ULT_READY):
        used = type_ is EventType.ULT_USED
        k = 4.6 if used else 3.4
        shape = QPolygonF([QPointF(x, y - k), QPointF(x + k, y), QPointF(x, y + k), QPointF(x - k, y)])
        if not used:
            c.setAlphaF(0.75)
        p.setPen(QPen(QColor(theme.PANEL), 1.2) if used else QPen(c, 1.2))
        p.setBrush(c if used else Qt.BrushStyle.NoBrush)
        p.drawPolygon(shape)
    elif type_ is EventType.CAPTURE:
        for pen in (QPen(QColor(theme.PANEL), 4.5), QPen(c, 1.8)):
            p.setPen(pen)
            p.drawLine(QPointF(x, y - 7), QPointF(x, y + 7))
        p.setPen(QPen(QColor(theme.PANEL), 1))
        p.setBrush(c)
        p.drawPolygon(QPolygonF([QPointF(x, y - 8), QPointF(x + 8, y - 4.5), QPointF(x, y - 1)]))
    elif type_ is EventType.SCORE:
        p.setPen(QPen(QColor(theme.PANEL), 1.5))
        p.setBrush(QColor(theme.TEXT))
        p.drawEllipse(QPointF(x, y), 4.2, 4.2)


def cut_mark(p: QPainter, x: float, top: float, bottom: float) -> None:
    """영상이 잘린 곳. 수십 군데일 수 있어 시점 줄에만 짧게 긋는다."""
    p.setPen(QPen(QColor(theme.WARN), 1.4))
    p.drawLine(QPointF(x, top), QPointF(x, bottom))


def status_mark(p: QPainter, kind: StatusKind, a: float, b: float, y: float) -> None:
    """상태 이상이나 강화가 이어진 동안. 사건 표시 아래에 가는 줄로 깐다."""
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(status_color(kind)))
    p.drawRoundedRect(QRectF(a, y - 1.25, max(b - a, 2.5), 2.5), 1.2, 1.2)


@lru_cache(maxsize=64)
def stamp(type_: EventType, color: str, ratio: float, _dark: bool) -> QPixmap:
    """표시 하나를 미리 그려 둔 그림. 긴 경기에는 수백 번 찍는다. 라이트와 다크의 그림은 따로 기억한다."""
    pm = QPixmap(round(STAMP * ratio), round(STAMP * ratio))
    pm.setDevicePixelRatio(ratio)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    mark(p, type_, STAMP / 2, STAMP / 2, color)
    p.end()
    return pm


class Legend(QWidget):
    """타임라인 표시의 뜻."""

    ROWS = [(EventType.DEATH, "사망"), (EventType.ULT_USED, "궁극기"), (EventType.CAPTURE, "점령"), (EventType.SCORE, "점수"), (None, "컷")]
    BARS = [(StatusKind.STUN, "기절·수면"), (StatusKind.ANTIHEAL, "힐밴"), (StatusKind.BOOST, "강화")]

    def __init__(self) -> None:
        super().__init__()
        self.setAccessibleName("타임라인 표시: " + ", ".join(x for _, x in self.ROWS + self.BARS))

    def sizeHint(self) -> QSize:  # noqa: N802
        m = metrics(style(12))
        return QSize(round(sum(m.horizontalAdvance(s) + 32 for _, s in self.ROWS + self.BARS)), 24)

    minimumSizeHint = sizeHint

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        m, x, y = metrics(style(12)), 6.0, self.height() / 2
        for type_, text in self.ROWS + self.BARS:
            if isinstance(type_, StatusKind):
                status_mark(p, type_, x - 5, x + 7, y)
            elif type_:
                mark(p, type_, x + 1, y, theme.TEXT)
            else:
                cut_mark(p, x + 1, y - 7, y + 7)
            p.setFont(font(style(12)))
            p.setPen(QColor(theme.TEXT))
            w = m.horizontalAdvance(text)
            p.drawText(QRectF(x + 13, 0, w + 2, self.height()), int(Qt.AlignmentFlag.AlignVCenter), text)
            x += w + 32


class Timeline(QWidget):
    seek = Signal(float)
    """사용자가 고른 시각."""

    def __init__(self) -> None:
        super().__init__()
        self._r: AnalysisResult | None = None
        self._table = default_table()
        self._events: list[Event] = []
        self._times: list[float] = []
        self._jumps: list[float] = []
        self._pauses: list[tuple[float, float]] = []
        self._end = 1.0
        self._t = 0.0
        self._hover: float | None = None
        self._drag: float | None = None
        self._still: QPixmap | None = None
        # 끄는 동안 영상을 너무 자주 옮기면 화면이 밀린다
        self._send = QTimer(self, interval=60, singleShot=True)
        self._send.timeout.connect(lambda: self._drag is not None and self.seek.emit(self._drag))
        self.setFixedHeight(HEIGHT)
        self.setMinimumWidth(200)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("타임라인")
        theme.watch.changed.connect(self.refresh)

    def set_result(self, r: AnalysisResult, table: HeroTable) -> None:
        self._r, self._table = r, table
        self._events = [e for e in r.events if e.type in IN_TEAM | IN_MIDDLE]
        self._times = [e.t for e in self._events]
        self._jumps = [f.t for f in r.frames if f.jump]
        self._pauses = r.pauses()
        self._end = max(r.video.duration, 0.1)
        self.refresh()

    def refresh(self) -> None:
        self._still = None
        self.update()

    def set_time(self, t: float) -> None:
        if self._drag is None and t != self._t:
            self._move(t)

    def _move(self, t: float) -> None:
        a, b = self.x_of(self._t), self.x_of(t)
        self._t = t
        if round(a) != round(b):
            for x in (a, b):
                self._touch(x)

    def _touch(self, x: float) -> None:
        self.update(QRect(int(x) - 9, 0, 19, HEIGHT))

    # ------------------------------------------------------------ 자리

    def x_of(self, t: float) -> float:
        return GUTTER + min(max(t / self._end, 0.0), 1.0) * max(self.width() - GUTTER - EDGE, 1)

    def time_of(self, x: float) -> float:
        return min(max((x - GUTTER) / max(self.width() - GUTTER - EDGE, 1), 0.0), 1.0) * self._end

    # ------------------------------------------------------------ 그리기

    def resizeEvent(self, e) -> None:  # noqa: N802
        self._still = None
        super().resizeEvent(e)

    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        ratio = self.devicePixelRatioF()
        if self._still is None or self._still.devicePixelRatio() != ratio:
            self._still = QPixmap((self.size() * ratio).expandedTo(QSize(1, 1)))
            self._still.setDevicePixelRatio(ratio)
            self._still.fill(QColor(theme.PANEL))
            self._draw_still(self._still)
        r = e.rect()
        p.drawPixmap(QRectF(r), self._still, QRectF(r.x() * ratio, r.y() * ratio, r.width() * ratio, r.height() * ratio))
        if self._r is None:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._hover is not None and self._drag is None:
            p.setPen(QPen(QColor(theme.MUTED), 1))
            p.drawLine(QPointF(self._hover, VIEW[0]), QPointF(self._hover, HEIGHT - 4))
        x = self.x_of(self._t)
        p.setPen(QPen(QColor(signal()), 2))
        p.drawLine(QPointF(x, AXIS[0] + 12), QPointF(x, HEIGHT - 3))
        p.setPen(QPen(QColor(theme.PANEL), 2))
        p.setBrush(QColor(signal()))
        p.drawEllipse(QPointF(x, AXIS[0] + 11), 6, 6)

    def _draw_still(self, target: QPixmap) -> None:
        p = QPainter(target)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._r
        if r is None:
            p.end()
            return
        m = metrics(SMALL)
        p.setFont(font(SMALL))
        A = Qt.AlignmentFlag

        for (y, h), text, side in (
            (VIEW, "시점", None), (SEGMENT, "교전", None), (LEFT, team(r, 0, Side.LEFT), Side.LEFT), (RIGHT, team(r, 0, Side.RIGHT), Side.RIGHT),
        ):
            p.setPen(QColor(team_color(side)))
            short = m.elidedText(text, Qt.TextElideMode.ElideRight, GUTTER - 16)
            p.drawText(QRectF(12, y, GUTTER - 14, h), int(A.AlignVCenter | A.AlignLeft), short)

        wide = max(self.width() - GUTTER - EDGE, 1)
        step = next((s for s in STEPS if s / self._end * wide >= 64), STEPS[-1])
        t = 0.0
        while t <= self._end:
            x = self.x_of(t)
            p.setPen(QPen(QColor(theme.LINE), 1))
            p.drawLine(QPointF(round(x) + 0.5, AXIS[0] + 4), QPointF(round(x) + 0.5, HEIGHT - 4))
            text = format_time(t)
            w = m.horizontalAdvance(text)
            if x + 4 + w <= self.width():
                p.setPen(QColor(theme.MUTED))
                p.drawText(QRectF(x + 4, AXIS[0], w + 2, AXIS[1]), int(A.AlignVCenter), text)
            t += step

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.RAISED))
        for y, h in (VIEW, SEGMENT, LEFT, RIGHT):
            p.drawRoundedRect(QRectF(GUTTER, y, wide, h), 4, 4)

        for v in r.views:
            if v.kind is ViewKind.NO_GAME:
                continue
            # 시점은 바탕처럼 옅게 두고, 그 아래의 교전이 먼저 보이게 한다
            c = QColor(team_color(None if v.pov is None else Side.LEFT if v.pov < 5 else Side.RIGHT))
            c.setAlphaF(0.34 if v.kind is ViewKind.FIRST_PERSON else 0.2 if v.kind is ViewKind.THIRD_PERSON else 0.16)
            box = self._box(v.start, v.end, VIEW)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c)
            p.drawRoundedRect(box, 3, 3)

        n, marks = 0, [e.t for e in self._events if e.type in IN_MIDDLE]
        p.setFont(font(BOLD))
        for s in r.segments:
            if s.kind is SegmentKind.NO_GAME:
                continue
            box = self._box(s.start, s.end, SEGMENT)
            p.setPen(Qt.PenStyle.NoPen)
            if s.kind is SegmentKind.NEUTRAL:
                p.setBrush(QColor(theme.LINE))
                p.drawRoundedRect(QRectF(box.left(), box.center().y() - 2, box.width(), 4), 2, 2)
                continue
            n += 1
            p.setBrush(QColor(team_color(s.winner) if s.winner else theme.LINE))
            p.drawRoundedRect(box, 4, 4)
            # 점령이나 점수 표시와 겹치면 번호를 왼쪽 끝으로 옮긴다
            w, x = m.horizontalAdvance(str(n)) + 4, box.center().x()
            near = [self.x_of(t) for t in marks if box.left() - 14 < self.x_of(t) < box.right() + 14]
            spots = [c for c in (x, box.left() + w / 2 + 4) if all(abs(c - z) > w / 2 + 8 for z in near)]
            if w <= box.width() and spots:
                p.setPen(QColor(ink_on() if s.winner else theme.TEXT))
                p.drawText(QRectF(spots[0] - w, box.top(), 2 * w, box.height()), int(A.AlignCenter), str(n))

        p.setPen(Qt.PenStyle.NoPen)
        for a, b in self._pauses:
            box = self._box(a, b, VIEW)
            p.setBrush(QColor(theme.RAISED))
            p.drawRect(box)
            p.setBrush(QBrush(QColor(theme.FAINT), Qt.BrushStyle.BDiagPattern))
            p.drawRect(box)
        for t in self._jumps:
            cut_mark(p, self.x_of(t), VIEW[0], VIEW[0] + VIEW[1])
        self._names(p)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.TEXT))
        # 열 명의 기록이 모두 있으면 점이 빽빽해 뜻이 없다. 이 영상의 시점 선수 것만 찍는다
        for u in self._seen_uses():
            p.drawEllipse(QPointF(self.x_of(u.t), VIEW[0] + VIEW[1] + 2), 1.6, 1.6)

        for x in r.statuses or []:
            top, h = LEFT if side_of(x.slot) is Side.LEFT else RIGHT
            y = top + 1.5 if x.kind is StatusKind.ANTIHEAL else top + 4.5 if x.kind is StatusKind.BOOST else top + h - 1.5
            status_mark(p, x.kind, self.x_of(x.start), self.x_of(x.end), y)

        rows = {Side.LEFT: LEFT[0] + LEFT[1] / 2, Side.RIGHT: RIGHT[0] + RIGHT[1] / 2}
        ratio = target.devicePixelRatio()
        # 준비 표시는 옅으므로 먼저 그려 사망과 사용에 가리지 않게 한다
        for e in sorted(self._events, key=lambda e: e.type is not EventType.ULT_READY):
            y = SEGMENT[0] + SEGMENT[1] / 2 if e.type in IN_MIDDLE else rows.get(e.side)
            if y is not None:
                p.drawPixmap(QPointF(self.x_of(e.t) - STAMP / 2, y - STAMP / 2), stamp(e.type, team_color(e.side), ratio, theme.DARK))
        p.end()

    def _seen_uses(self) -> list[SkillUse]:
        r = self._r
        return [u for u in r.skills if u.skill is None or (v := r.view_at(u.t)) and v.pov == u.slot]

    def _names(self, p: QPainter) -> None:
        """시점 줄의 선수 이름. 컷으로 잘게 나뉜 같은 선수의 시점은 이어서 한 번만 쓴다."""
        r, m, runs = self._r, metrics(SMALL), []
        for v in r.views:
            if v.kind is ViewKind.NO_GAME:
                continue
            name = player(r, v.start, v.pov) if v.pov is not None else "자유" if v.kind is ViewKind.FREE else ""
            if runs and runs[-1][2] == name and v.start - runs[-1][1] < 0.5:
                runs[-1][1] = v.end
            else:
                runs.append([v.start, v.end, name])
        p.setFont(font(SMALL))
        for a, b, name in runs:
            box, w = self._box(a, b, VIEW), m.horizontalAdvance(name) + 8
            if not name or w > box.width():
                continue
            # 컷 표시에 글자가 걸리지 않는 자리를 가운데부터 찾는다
            cuts = [self.x_of(t) for t in self._jumps if a <= t <= b]
            free = [c for c in sorted((box.left() + w / 2 + k * 6 for k in range(int((box.width() - w) / 6) + 1)), key=lambda c: abs(c - box.center().x()))
                    if all(abs(c - z) > w / 2 for z in cuts)]
            if free:
                p.setPen(QColor(theme.TEXT))
                p.drawText(QRectF(free[0] - w / 2, box.top(), w, box.height()), int(Qt.AlignmentFlag.AlignCenter), name)

    def _box(self, a: float, b: float, lane: tuple[int, int]) -> QRectF:
        """맞닿은 구간 사이가 보이게 오른쪽을 1px 비운다."""
        x = self.x_of(a)
        return QRectF(x, lane[0], max(self.x_of(b) - x - 1, 1), lane[1])

    # ------------------------------------------------------------ 설명과 조작

    def about(self, x: float, y: float) -> str:
        """마우스를 올린 곳의 설명. 시각, 시점, 구간과 가까운 사건을 함께 보여준다."""
        r = self._r
        if r is None or x < GUTTER - 4:
            return ""
        t = self.time_of(x)
        v, s = r.view_at(t), r.segment_at(t)
        lines = [" · ".join(z for z in (format_time(t), view_text(r, v) if v else "") if z)]
        if s:
            lines.append(segment_text(r, s))
        if any(a <= t <= b for a, b in self._pauses):
            lines.append("화면을 멈추고 설명하는 구간")
        reach = self.time_of(x + NEAR) - self.time_of(x - NEAR)
        if any(abs(j - t) <= reach / 2 for j in self._jumps):
            lines.append("컷 편집이나 되감기로 경기 시간이 끊긴 곳")
        near = self._events[bisect_left(self._times, t - reach / 2) : bisect_right(self._times, t + reach / 2)]
        for side, (top, h) in ((Side.LEFT, LEFT), (Side.RIGHT, RIGHT)):
            if top <= y < top + h:
                near = [e for e in near if e.side is side and e.type in IN_TEAM]
        near = sorted(sorted(near, key=lambda e: abs(e.t - t))[:6], key=lambda e: e.t)
        lines += [f"{format_time(e.t)} {event_text(r, e, self._table)}" for e in near]
        for side, (top, h) in ((Side.LEFT, LEFT), (Side.RIGHT, RIGHT)):
            if top <= y < top + h:
                held = [u for u in r.statuses or [] if side_of(u.slot) is side and u.start <= t + reach / 2 and t - reach / 2 <= u.end]
                held = sorted(sorted(held, key=lambda u: abs((u.start + u.end) / 2 - t))[:4], key=lambda u: u.start)
                lines += [f"{format_time(u.start)} {status_text(r, u, self._table)}" for u in held]
        if y < SEGMENT[0]:
            used = sorted(sorted((u for u in self._seen_uses() if abs(u.t - t) <= reach / 2), key=lambda u: abs(u.t - t))[:4], key=lambda u: u.t)
            lines += [f"{format_time(u.t)} {player(r, u.t, u.slot, self._table)} {u.name or ('왼쪽 스킬' if u.tile == 0 else '오른쪽 스킬')} 사용" for u in used]
        return "\n".join(lines)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        x, y = e.position().x(), e.position().y()
        if self._drag is not None:
            self._drag = self.time_of(x)
            self._move(self._drag)
            if not self._send.isActive():
                self._send.start()
            return
        old, self._hover = self._hover, x if x >= GUTTER - 4 else None
        for z in (old, self._hover):
            if z is not None:
                self._touch(z)
        text = self.about(x, y)
        QToolTip.showText(e.globalPosition().toPoint(), tip(text) if text else "", self)

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self._r is not None:
            self._drag = self.time_of(e.position().x())
            self._move(self._drag)
            self.seek.emit(self._drag)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self._drag is not None:
            t, self._drag = self.time_of(e.position().x()), None
            self._send.stop()
            self.seek.emit(t)

    def leaveEvent(self, e) -> None:  # noqa: N802
        if self._hover is not None:
            self._touch(self._hover)
            self._hover = None
        super().leaveEvent(e)

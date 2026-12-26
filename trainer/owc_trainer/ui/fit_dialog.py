"""HUD 틀을 직접 맞추는 창. 다섯 칸씩 둘러싼 상자 두 개를 대강 놓으면 정확한 자리는 프로그램이 찾는다."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from owc_core.analyze import FitSpan, grab_many
from owc_core.hud import layout
from owc_core.hud.healthbar import CAPPED, is_down, read_bar
from owc_core.hud.layout import MIN_SLOTS_OK, SLOT_OK, HudFit, load_profile, presence
from owc_core.schema import SLOTS, Side, side_of
from owc_core.ui.player import format_time
from owc_core.video import FrameGrabber
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QCheckBox, QSizePolicy, QSlider, QWidget

from .. import library
from ..store import Store, VideoItem
from .common import Combo, Dialog, Elided, Hint, Line, button, label, row
from .keys import Keycap
from .look import NIGHT
from .video_detail import pixmap

GRIP = 8
"""상자 테두리를 잡을 수 있는 거리(화면 화소)."""
MIN_BOX = (60.0, 10.0)
FRAMES, GAP = 8, 1.5
"""틀을 맞출 때 쓰는 화면 수와 간격(초). 사용자가 HUD가 보인다고 고른 시각의 앞뒤만 봐야 광고나 다른 화면이 섞이지 않는다."""


@dataclass
class SlotCheck:
    """지금 화면에서 한 칸을 읽어 본 결과."""

    box: tuple[float, float, float, float]
    ok: bool
    text: str


def check(fit: HudFit, frame: np.ndarray) -> list[SlotCheck]:
    p, out = load_profile(fit.profile), []
    for i, s in enumerate(presence(fit, frame)):
        canvas = fit.canvas(frame, i)
        down, bar = is_down(canvas, p), read_bar(canvas, p)
        # 21칸이면 최대 체력이 그보다 많을 수 있다. 여기서는 영웅을 모르므로 비율로 보여 준다
        exact = bar.hp_max and bar.hp_max != CAPPED
        text = "죽음" if down else "?" if bar.hp is None else f"{round(bar.hp * bar.hp_max)}/{bar.hp_max}" if exact else f"{bar.hp:.0%}"
        out.append(SlotCheck(fit.slot_box(i), s >= SLOT_OK or down, text))
    return out


def default_fit(w: int, h: int) -> HudFit:
    """기준 화면을 그대로 늘리거나 줄였을 때의 자리."""
    p = load_profile()
    g = layout.Group(ox=0, oy=0, sx=w / p.ref_w, sy=h / p.ref_h)
    return HudFit(frame_w=w, frame_h=h, rect=(0, 0, w, h), left=g, right=g.model_copy())


def settle(frames: list[np.ndarray], left, right) -> HudFit:
    """놓은 상자 근처에서 정확한 자리를 찾는다. 작은 영상에서는 몇 화소만 어긋나도 근처를 벗어나므로, 안 맞으면 화면 전체에서 다시 찾는다."""
    near = layout.fit_from_outlines(frames, left, right)
    if near.slots_ok >= MIN_SLOTS_OK:
        return near
    far = layout.fit(frames)
    return far if far is not None and far.slots_ok >= MIN_SLOTS_OK else near


class Boxes(QObject):
    """왼쪽과 오른쪽 상자. 게임이 두 묶음을 같은 높이와 크기로 그리므로, 하나를 바꾸면 다른 쪽의 높이와 크기도 따라간다."""

    changed = Signal()
    settled = Signal()
    """손을 뗐다. 이때 다시 맞춘다."""

    def __init__(self, limit: tuple[int, int]):
        super().__init__()
        self.limit = limit
        self.rect = {s: QRectF() for s in Side}
        self.active = Side.LEFT
        self.keep_shape = True

    def put(self, left, right) -> None:
        self.rect = {Side.LEFT: QRectF(*left), Side.RIGHT: QRectF(*right)}
        self.changed.emit()

    def outline(self, s: Side) -> tuple[float, float, float, float]:
        return self.rect[s].getRect()

    def select(self, s: Side) -> None:
        if s is not self.active:
            self.active = s
            self.changed.emit()

    def move(self, dx: float, dy: float) -> None:
        r, (w, h) = self.rect[self.active], self.limit
        dx = min(max(dx, -r.x()), w - r.right())
        dy = min(max(dy, -r.y()), h - r.bottom())
        r.translate(dx, 0)
        for q in self.rect.values():
            q.translate(0, dy)
        self.changed.emit()

    def resize(self, dw: float, dh: float, left_edge: bool = False, top_edge: bool = False) -> None:
        """dw, dh만큼 키운다. left_edge와 top_edge는 움직이는 쪽이다. 반대쪽 상자는 화면 가운데를 두고 마주 보게 움직인다."""
        r = self.rect[self.active]
        w, h = max(r.width() + dw, MIN_BOX[0]), max(r.height() + dh, MIN_BOX[1])
        if self.keep_shape:
            k = w / r.width() if abs(dw) / r.width() >= abs(dh) / r.height() else h / r.height()
            w, h = r.width() * k, r.height() * k
        for s, q in self.rect.items():
            from_left = left_edge if s is self.active else not left_edge
            x = q.right() - w if from_left else q.x()
            y = q.bottom() - h if top_edge else q.y()
            self.rect[s] = QRectF(x, y, w, h)
        self.changed.emit()


class FitView(QWidget):
    """영상 화면 위에 상자와 칸을 그린다. side를 주면 그쪽 다섯 칸만 크게 보여준다. 어느 쪽에서든 상자를 고칠 수 있다."""

    def __init__(self, boxes: Boxes, side: Side | None = None):
        super().__init__()
        self.boxes, self.side = boxes, side
        self.image: QPixmap | None = None
        self.slots: list[SlotCheck] = []
        self._drag: tuple[str, QPointF, dict[Side, QRectF]] | None = None
        self._zoom: QRectF | None = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("영상 화면" if side is None else f"{'왼쪽' if side is Side.LEFT else '오른쪽'} 다섯 칸 크게 보기")
        boxes.changed.connect(self.update)

    def show_frame(self, image: QPixmap, slots: list[SlotCheck]) -> None:
        self.image, self.slots = image, slots
        self.update()

    # ------------------------------------------------------------ 좌표

    def _region(self) -> QRectF:
        """보여줄 영상 부분."""
        if self.side is None:
            return QRectF(0, 0, *self.boxes.limit)
        if self._drag is None or self._zoom is None:  # 끄는 동안 바탕이 따라 움직이면 맞추기 어렵다
            r = self.boxes.rect[self.side]
            self._zoom = r.adjusted(-0.03 * r.width(), -0.35 * r.height(), 0.03 * r.width(), 0.55 * r.height())
        return self._zoom

    def _scale(self) -> tuple[float, QPointF]:
        """영상 좌표 x가 화면에서는 k * x + 옮김이 된다."""
        r = self._region()
        k = min(self.width() / max(r.width(), 1), self.height() / max(r.height(), 1))
        return k, QPointF(self.width() / 2, self.height() / 2) - r.center() * k

    def _on_screen(self, r: QRectF) -> QRectF:
        k, d = self._scale()
        return QRectF(r.topLeft() * k + d, r.size() * k)

    def _hit(self, p: QPointF) -> tuple[Side, str] | None:
        """p에서 잡히는 상자와 부분. 부분은 l, r, t, b를 모은 글자이고 안쪽은 빈 글자."""
        order = sorted(Side, key=lambda s: s is not self.boxes.active)
        for s in order:
            q = self._on_screen(self.boxes.rect[s])
            if not q.adjusted(-GRIP, -GRIP, GRIP, GRIP).contains(p):
                continue
            near = {"l": p.x() - q.left(), "r": p.x() - q.right(), "t": p.y() - q.top(), "b": p.y() - q.bottom()}
            return s, "".join(k for k, d in near.items() if abs(d) <= GRIP)
        return None

    # ------------------------------------------------------------ 마우스와 키보드

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._drag is None:
            hit = self._hit(e.position())
            C = Qt.CursorShape
            shapes = {"": C.SizeAllCursor, "l": C.SizeHorCursor, "r": C.SizeHorCursor, "t": C.SizeVerCursor, "b": C.SizeVerCursor}
            shapes |= {"lt": C.SizeFDiagCursor, "rb": C.SizeFDiagCursor, "rt": C.SizeBDiagCursor, "lb": C.SizeBDiagCursor}
            self.setCursor(shapes.get(hit[1], C.SizeAllCursor) if hit else C.ArrowCursor)
            return
        part, start, rects = self._drag
        d = (e.position() - start) / self._scale()[0]
        b = self.boxes
        b.rect = {s: QRectF(r) for s, r in rects.items()}
        if not part:
            b.move(d.x(), d.y())
        else:
            b.resize(
                -d.x() if "l" in part else d.x() if "r" in part else 0.0, -d.y() if "t" in part else d.y() if "b" in part else 0.0,
                left_edge="l" in part, top_edge="t" in part,
            )

    def mousePressEvent(self, e) -> None:  # noqa: N802
        hit = self._hit(e.position()) if e.button() == Qt.MouseButton.LeftButton else None
        if hit:
            self.boxes.select(hit[0])
            self._region()
            self._drag = hit[1], e.position(), {s: QRectF(r) for s, r in self.boxes.rect.items()}

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self._drag and e.button() == Qt.MouseButton.LeftButton:
            moved = self._drag[2] != self.boxes.rect
            self._drag = None
            if moved:
                self.boxes.settled.emit()
            self.update()

    def keyPressEvent(self, e) -> None:  # noqa: N802
        K, M = Qt.Key, e.modifiers()
        step = {K.Key_Left: (-1, 0), K.Key_Right: (1, 0), K.Key_Up: (0, -1), K.Key_Down: (0, 1)}.get(e.key())
        if step is None:
            super().keyPressEvent(e)
            return
        n = 10 if M & Qt.KeyboardModifier.ShiftModifier else 1
        if M & Qt.KeyboardModifier.ControlModifier:
            self.boxes.resize(step[0] * n, step[1] * n)
        else:
            self.boxes.move(step[0] * n, step[1] * n)
        self.boxes.settled.emit()

    # ------------------------------------------------------------ 그리기

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("black"))  # 영상 위에 그리는 색은 밝은 모양에서도 어두운 쪽 것을 쓴다
        if self.image is None:
            p.setPen(QColor(NIGHT.muted))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "화면을 불러오는 중")
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        full = QRectF(self.image.rect())
        part = self._region().intersected(full)
        p.drawPixmap(self._on_screen(part), self.image, part)
        font = p.font()
        font.setPixelSize(15)
        p.setFont(font)
        for i, s in enumerate(self.slots):
            if self.side not in (None, side_of(i)):
                continue
            q, color = self._on_screen(QRectF(*s.box)), QColor(NIGHT.good if s.ok else NIGHT.bad)
            p.setPen(QPen(color, 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(q)
            if self.side is None:  # 작아서 글자가 겹친다. 체력은 크게 보는 쪽에만 적는다
                continue
            tag = QRectF(q.left(), q.bottom() + 6, q.width(), 21)
            p.fillRect(tag, QColor(10, 12, 16, 210))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, s.text)
        for side, r in self.boxes.rect.items():
            on = side is self.boxes.active
            p.setPen(QPen(QColor(NIGHT.accent if on else NIGHT.text), 2 if on else 1, Qt.PenStyle.SolidLine if on else Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(self._on_screen(r))


class FitDialog(Dialog):
    def __init__(self, store: Store, video: VideoItem, parent: QWidget | None = None):
        super().__init__(parent, f"화면 틀 맞추기 - {video.title}")
        self.store, self.video = store, video
        self.setMinimumSize(900, 600)
        room = self.screen().availableSize()
        self.resize(min(1500, room.width() - 40), min(960, room.height() - 60))
        r = self._analysis()
        self.spans = library.setup_of(store, video.id).spans or (library.spans_of(r) if r else [])
        self.time = self._good_time(r)
        self.result: HudFit | None = library.fit_at(self.spans, self.time)
        w, h = video.info.width, video.info.height
        if self.result is not None and (self.result.frame_w, self.result.frame_h) != (w, h):
            self.result = None
        self._near: tuple[float, list[np.ndarray]] | None = None
        self._turn = 0
        self._look, self._fit = Line(self, latest=True), Line(self, latest=True)
        self._look.failed.connect(lambda _: self._tell("이 시각의 화면을 읽을 수 없습니다. 다른 시각으로 옮겨 보세요", "bad"))
        self._fit.failed.connect(self._fit_failed)

        self.boxes = Boxes((w, h))
        start = self.result or default_fit(w, h)
        self.boxes.put(start.outline(Side.LEFT), start.outline(Side.RIGHT))
        self._first = start
        self.boxes.settled.connect(lambda: self._later.start())
        # 화살표 키를 이어서 누르는 동안에는 기다렸다가 한 번만 맞춘다
        self._later = QTimer(self, interval=350, singleShot=True)
        self._later.timeout.connect(self.refit)
        self._scroll = QTimer(self, interval=120, singleShot=True)
        self._scroll.timeout.connect(self.look)

        self.big = FitView(self.boxes)
        self.close_ups = [FitView(self.boxes, s) for s in Side]
        for v in self.close_ups:
            v.setFixedHeight(130)
        self.views = [self.big, *self.close_ups]
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(int(video.info.duration * 10) - 2, 0))
        self.slider.setValue(int(self.time * 10))
        self.slider.setAccessibleName("영상 시각")
        self.slider.valueChanged.connect(self._slide)
        self.clock = label("", "muted")
        self.verdict = Hint("info")
        shape = QCheckBox("가로세로 비율 유지")
        shape.setChecked(True)
        shape.setToolTip("화면이 눌리거나 늘어난 영상에서만 끄세요")
        shape.toggled.connect(lambda on: setattr(self.boxes, "keep_shape", on))
        self.range = Combo(accessibleName="틀을 쓸 구간")
        for text in ("영상 전체에 쓰기", "지금 화면부터 끝까지", "처음부터 지금 화면까지"):
            self.range.addItem(text)
        self.range.setToolTip("영상 중간에 화면 배치가 바뀔 때만 나눠서 맞추세요")
        self.save = button("저장하고 다시 분석", self._save, "primary")
        self.range.setMinimumWidth(170)
        self.auto = button("자동으로 찾기", self.find, icon="wand-sparkles", tip="지금 화면 앞뒤에서 HUD를 찾습니다")
        keys = row(*(w for k, s in (("←↑↓→", "이동"), ("Ctrl + 화살표", "크기"), ("Shift", "10배")) for w in (Keycap(k), label(s, "small"))), spacing=6)
        self.fill(
            row(label("화면 틀 맞추기", "lead"), Elided(video.title, "muted"), keys, spacing=12),
            label(
                "HUD가 잘 보이는 화면에서 왼쪽 다섯 칸과 오른쪽 다섯 칸을 상자로 둘러싸세요. "
                "위로는 칸의 윗변, 아래로는 체력바 끝까지입니다. 조금 어긋나도 알아서 맞춥니다.", "muted", wrap=True,
            ),
            self.big, row(*self.close_ups),
            row(
                button("10초", lambda: self._jump(-10), icon="rewind", tip="10초 앞 화면", keep_focus=True), self.slider,
                button("10초", lambda: self._jump(10), icon="fast-forward", tip="10초 뒤 화면", keep_focus=True), self.clock,
            ),
            self.verdict,
            row(self.auto, button("처음 자리로", self._reset, "ghost", icon="undo-2"), shape, 1, self.range, button("취소", self.reject), self.save),
            spacing=10,
        )
        self.layout().itemAt(0).layout().setStretch(1, 1)
        self.layout().setStretch(2, 1)
        self.big.setFocus()
        self._show_time()
        if self.result is None:
            self.find()
        self.look()

    def _analysis(self):
        try:
            return self.store.analysis(self.video.id)
        except ValueError:
            return None

    def _good_time(self, r) -> float:
        """HUD가 가장 잘 보이는 시각. 모르면 영상의 4분의 1 지점."""
        good = [f for f in r.frames if f.hud and f.zoom == 1.0] if r else []
        if not good:
            return self.video.info.duration * 0.25
        return max(good, key=lambda f: (f.alive_left or 0) + (f.alive_right or 0)).t

    # ------------------------------------------------------------ 화면 넘기기

    def _slide(self, v: int) -> None:
        self.time = v / 10
        self._show_time()
        self._scroll.start()

    def _jump(self, sec: float) -> None:
        self.slider.setValue(int((self.time + sec) * 10))

    def _tell(self, text: str, tone: str) -> None:
        self.verdict.set_tone("info" if tone == "muted" else tone)
        self.verdict.setText(text)

    def _show_time(self) -> None:
        self.clock.setText(f"{format_time(self.time)} / {format_time(self.video.info.duration)}")

    def look(self) -> None:
        """지금 시각의 화면을 꺼내 칸을 읽어 본다."""
        t, fit, path = self.time, self.result, self.video.path

        def work():
            with FrameGrabber(path) as g:
                frame = g.at(t)
            return frame, check(fit, frame) if fit else []

        def show(got) -> None:
            frame, slots = got
            image = pixmap(frame)
            for v in self.views:
                v.show_frame(image, slots)
            self._judge(slots)

        self._look.add(work, show)

    def _judge(self, slots: list[SlotCheck]) -> None:
        if self._fit.busy:
            return
        if not slots:
            self._tell("아직 맞는 자리를 찾지 못했습니다. HUD가 보이는 시각으로 옮긴 뒤 상자를 칸에 맞춰 놓아 주세요.", "warn")
            return
        n = sum(s.ok for s in slots)
        if n == SLOTS:
            self._tell("10칸이 모두 맞습니다. 그림의 체력과 아래 숫자가 같은지 다른 시각에서도 확인해 보세요.", "good")
        else:
            self._tell(f"이 화면에서는 {n}칸만 읽었습니다. 다른 시각도 비슷하면 상자를 다시 놓아 주세요.", "warn")

    # ------------------------------------------------------------ 맞추기

    def _frames(self, t: float) -> list[np.ndarray]:
        if self._near is None or self._near[0] != t:
            end = max(self.video.info.duration - 0.2, 0)
            times = [min(max(t + (k - (FRAMES - 1) / 2) * GAP, 0), end) for k in range(FRAMES)]
            self._near = t, grab_many(self.video.path, times, 2)
        return self._near[1]

    def refit(self) -> None:
        """놓은 상자 근처에서 정확한 자리를 찾는다."""
        t, left, right = self.time, self.boxes.outline(Side.LEFT), self.boxes.outline(Side.RIGHT)
        self._start("맞추는 중입니다…", lambda: settle(self._frames(t), left, right))

    def find(self) -> None:
        t = self.time
        self._start("자동으로 찾는 중입니다…", lambda: layout.fit(self._frames(t)))

    def _start(self, text: str, work) -> None:
        self._tell(text, "muted")
        self.save.setEnabled(False)
        self._turn += 1
        turn = self._turn

        def show(got: HudFit | None) -> None:
            if turn == self._turn:
                QTimer.singleShot(0, lambda: self._fitted(got))

        self._fit.add(work, show)

    def _fitted(self, got: HudFit | None) -> None:
        good = got is not None and got.slots_ok >= MIN_SLOTS_OK
        self.result = got if good else None
        self.save.setEnabled(good)
        if good:
            self.boxes.put(got.outline(Side.LEFT), got.outline(Side.RIGHT))
        self.look()

    def _fit_failed(self, why: str) -> None:
        self.result = None
        QTimer.singleShot(0, lambda: self._tell(why if "상자" in why else "이 시각의 화면을 읽을 수 없습니다. 다른 시각으로 옮겨 보세요", "bad"))
        self.look()

    def _reset(self) -> None:
        self.boxes.put(self._first.outline(Side.LEFT), self._first.outline(Side.RIGHT))
        self.refit()

    def _save(self) -> None:
        fit = self.result.model_copy(update={"manual": True})
        end = self.video.info.duration
        a, b = ((0.0, end), (self.time, end), (0.0, self.time))[self.range.currentIndex()]
        library.save_spans(self.store, self.video.id, library.put_span(self.spans, FitSpan(start=a, end=b, fit=fit)))
        self.accept()

    def done(self, code: int) -> None:
        self._later.stop()
        self._scroll.stop()
        self._look.stop()
        self._fit.stop()
        super().done(code)

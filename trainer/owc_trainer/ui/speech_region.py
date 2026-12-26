"""영상 속 자막을 찾을 범위를 상자로 맞추는 창."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from owc_core.ui.player import format_time
from owc_core.video import FrameGrabber, VideoError
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QSlider, QWidget

from ..speech.burned import Region, default_region
from .common import Dialog, button, label, row

GRIP = 9
GUIDE = "#ffb02e"
"""상자의 색. 라이트에서도 바탕은 늘 영상이라 바꾸지 않는다."""
SMALLEST = 0.05


class RegionBox(QWidget):
    """화면 위의 상자. 모서리와 변을 끌면 크기가, 안쪽을 끌면 자리가 바뀐다."""

    def __init__(self, region: Region):
        super().__init__()
        self.image = QImage()
        x, y, w, h = region
        self.edges = [x, y, x + w, y + h]
        """왼쪽, 위, 오른쪽, 아래 (비율)."""
        self._grab: tuple[set[int], QPointF, list[float]] | None = None
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)

    def region(self) -> Region:
        a, b, c, d = self.edges
        return round(a, 4), round(b, 4), round(c - a, 4), round(d - b, 4)

    def set_region(self, r: Region) -> None:
        self.edges = [r[0], r[1], r[0] + r[2], r[1] + r[3]]
        self.update()

    def set_frame(self, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        self.image = QImage(img.tobytes(), w, h, w * 3, QImage.Format.Format_BGR888).copy()
        self.update()

    def _screen(self) -> QRectF:
        w, h = self.image.width() or 16, self.image.height() or 9
        k = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * k) / 2, (self.height() - h * k) / 2, w * k, h * k)

    def _box(self) -> QRectF:
        s, (a, b, c, d) = self._screen(), self.edges
        return QRectF(QPointF(s.left() + a * s.width(), s.top() + b * s.height()),
            QPointF(s.left() + c * s.width(), s.top() + d * s.height()))

    def _hit(self, p: QPointF) -> set[int]:
        b = self._box()
        if not b.adjusted(-GRIP, -GRIP, GRIP, GRIP).contains(p):
            return set()
        near = {i for i, v in enumerate((b.left(), b.top(), b.right(), b.bottom())) if abs((p.x() if i % 2 == 0 else p.y()) - v) <= GRIP}
        return near or {0, 1, 2, 3}

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if hit := self._hit(e.position()):
            self._grab = hit, e.position(), list(self.edges)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._grab is None:
            hit, C = self._hit(e.position()), Qt.CursorShape
            corner = {frozenset({0, 1}): C.SizeFDiagCursor, frozenset({2, 3}): C.SizeFDiagCursor, frozenset({1, 2}): C.SizeBDiagCursor,
                frozenset({0, 3}): C.SizeBDiagCursor}
            self.setCursor(C.ArrowCursor if not hit else C.SizeAllCursor if len(hit) == 4
                else corner.get(frozenset(hit), C.SizeHorCursor if hit & {0, 2} else C.SizeVerCursor))
            return
        hit, at, was = self._grab
        s = self._screen()
        move = ((e.position().x() - at.x()) / s.width(), (e.position().y() - at.y()) / s.height())
        new = list(was)
        if len(hit) == 4:
            for k in (0, 1):
                d = min(max(move[k], -was[k]), 1 - was[k + 2])
                new[k], new[k + 2] = was[k] + d, was[k + 2] + d
        else:
            for i in hit:
                lo, hi = (0.0, was[i + 2] - SMALLEST) if i < 2 else (was[i - 2] + SMALLEST, 1.0)
                new[i] = min(max(was[i] + move[i % 2], lo), hi)
        self.edges = new
        self.update()

    def mouseReleaseEvent(self, _e) -> None:  # noqa: N802
        self._grab = None

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("black"))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        s, b = self._screen(), self._box()
        p.drawImage(s, self.image)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 130))
        for r in (
            QRectF(s.left(), s.top(), s.width(), b.top() - s.top()),
            QRectF(s.left(), b.bottom(), s.width(), s.bottom() - b.bottom()),
            QRectF(s.left(), b.top(), b.left() - s.left(), b.height()),
            QRectF(b.right(), b.top(), s.right() - b.right(), b.height()),
        ):
            p.drawRect(r)
        p.setPen(QPen(QColor(GUIDE), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(b)
        p.setBrush(QColor(GUIDE))
        for q in (b.topLeft(), b.topRight(), b.bottomLeft(), b.bottomRight()):
            p.drawRect(QRectF(q.x() - 4, q.y() - 4, 8, 8))


class RegionDialog(Dialog):
    def __init__(self, path: Path, duration: float, region: Region | None, at: float, parent: QWidget | None = None):
        super().__init__(parent, "자막을 찾을 범위", 700)
        self._grabber = FrameGrabber(path)
        self.box = RegionBox(region or default_region())
        self.time = QSlider(Qt.Orientation.Horizontal, accessibleName="영상 시각")
        self.time.setRange(0, max(int(duration) - 1, 0))
        self.time.setValue(int(at))
        self.time.valueChanged.connect(lambda _v: self._show())
        self.clock = label("", "small")
        ok = button("이 범위로", self.accept, "primary")
        ok.setDefault(True)
        self.fill(
            label("자막을 찾을 범위", "lead"),
            label("자막이 나오는 장면으로 옮긴 뒤, 상자를 끌어 자막이 모두 들어오게 맞춰 주세요. 게임 글자는 되도록 빼는 것이 좋습니다.", "muted", wrap=True),
            self.box, row(self.time, self.clock, spacing=12),
            row(button("처음 범위로", lambda: self.box.set_region(default_region()), "ghost", icon="undo-2"), 1, button("취소", self.reject), ok),
        )
        self.layout().setStretchFactor(self.box, 1)
        self.resize(900, 680)
        self._show()

    def _show(self) -> None:
        self.clock.setText(format_time(self.time.value()))
        try:
            self.box.set_frame(self._grabber.at(float(self.time.value())))
        except VideoError:
            return  # 끝부분이 깨진 영상은 앞 화면을 그대로 둔다

    def done(self, code: int) -> None:
        self._grabber.close()
        super().done(code)

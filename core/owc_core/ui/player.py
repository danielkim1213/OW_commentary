"""영상 재생기. 구간 반복, 한 장씩 넘기기, 화면 위 자막을 지원한다. 시간은 모두 초."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, QRectF, QSizeF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QPainter
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QGraphicsVideoItem
from PySide6.QtWidgets import (
    QComboBox, QFrame, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QSizePolicy, QSlider, QToolButton, QVBoxLayout, QWidget,
)

from .icons import wear


def format_time(t: float) -> str:
    t = max(int(t), 0)
    h, m, s = t // 3600, t // 60 % 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class _View(QGraphicsView):
    """영상 화면. 크기가 바뀌면 비율을 지키며 맞춘다."""

    clicked = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.item = QGraphicsVideoItem()
        self.item.setAspectRatioMode(Qt.AspectRatioMode.KeepAspectRatio)
        sc = QGraphicsScene(self)
        sc.addItem(self.item)
        self.setScene(sc)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet("background: black;")
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.caption = QLabel(self)
        self.caption.setWordWrap(True)
        self.caption.setTextFormat(Qt.TextFormat.PlainText)  # 자막 속의 <b> 같은 글자를 서식으로 읽지 않게 한다
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.caption.setStyleSheet("background: rgba(10, 12, 16, 205); color: white; border-radius: 6px; padding: 7px 14px; font-size: 17px;")
        self.caption.hide()

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self.fit()

    def fit(self) -> None:
        w, h = self.viewport().width(), self.viewport().height()
        self.setSceneRect(QRectF(0, 0, w, h))
        self.item.setPos(QPointF(0, 0))
        self.item.setSize(QSizeF(w, h))
        self.place_caption()

    def place_caption(self) -> None:
        if self.caption.isHidden():
            return
        w, h = self.viewport().width(), self.viewport().height()
        width = min(int(w * 0.86), 920)
        self.caption.setFixedWidth(width)
        self.caption.setMinimumHeight(0)  # 앞 자막의 높이가 남아 있으면 그보다 작아지지 않는다
        tall = self.caption.heightForWidth(width)
        self.caption.setFixedHeight(tall)
        self.caption.move((w - width) // 2, max(h - tall - int(h * 0.05), 0))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


class VideoPlayer(QWidget):
    position_changed = Signal(float)
    duration_changed = Signal(float)
    playing_changed = Signal(bool)
    failed = Signal(str)

    def __init__(self, parent: QWidget | None = None, controls: bool = True):
        super().__init__(parent)
        self._range: tuple[float, float] | None = None
        self._loop = False
        self._pending: float | None = None
        self._fps = 30.0
        self._dragging = False
        self.audio = QAudioOutput(self)
        self.audio.setVolume(0.7)
        self.media = QMediaPlayer(self)
        self.media.setAudioOutput(self.audio)
        self.view = _View()
        self.media.setVideoOutput(self.view.item)
        self.media.positionChanged.connect(self._moved)
        self.media.durationChanged.connect(self._loaded)
        self.media.playbackStateChanged.connect(self._state)
        self.media.mediaStatusChanged.connect(self._status)
        self.media.errorOccurred.connect(lambda _e, text: self.failed.emit(text or "영상을 재생할 수 없습니다"))
        self.view.clicked.connect(self.toggle)
        # 재생기의 위치 신호는 뜸해서 자막과 구간 끝이 늦는다. 재생하는 동안 직접 확인한다
        self._tick = QTimer(self, interval=40)
        self._tick.timeout.connect(self._poll)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.view.setMinimumSize(320, 180)
        lay.addWidget(self.view, 1)
        self.bar = self._controls()
        lay.addWidget(self.bar)
        self.bar.setVisible(controls)

    def _controls(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.play_button = self._icon("play", "재생 (스페이스)", self.toggle)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("재생 위치")
        self.slider.sliderPressed.connect(lambda: setattr(self, "_dragging", True))
        self.slider.sliderReleased.connect(self._drop)
        self.slider.sliderMoved.connect(lambda v: self.time_label.setText(self._clock(v / 1000)))
        self.slider.installEventFilter(self)
        self.time_label = QLabel("0:00 / 0:00")
        self.time_label.setProperty("role", "muted")
        self.rate = QComboBox(toolTip="재생 속도", accessibleName="재생 속도")
        for x in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            self.rate.addItem(f"{x:g}배", x)
        self.rate.setCurrentIndex(2)
        self.rate.currentIndexChanged.connect(lambda: self.media.setPlaybackRate(self.rate.currentData()))
        self.volume = QSlider(Qt.Orientation.Horizontal, toolTip="음량")
        self.volume.setAccessibleName("음량")
        self.volume.setRange(0, 100)
        self.volume.setValue(70)
        self.volume.setFixedWidth(80)
        self.volume.valueChanged.connect(self._loud)
        self.mute_button = self._icon("volume-2", "소리 끄기", lambda: self.audio.setMuted(not self.audio.isMuted()))
        self.audio.mutedChanged.connect(lambda _on: self._show_sound())
        for x in (self.play_button, self.slider, self.time_label, self.rate, self.mute_button, self.volume):
            lay.addWidget(x, 1 if x is self.slider else 0)
        return w

    @staticmethod
    def _icon(name: str, tip: str, fn) -> QToolButton:
        b = QToolButton(toolTip=tip, accessibleName=tip)
        b.setProperty("role", "icon")
        b.clicked.connect(lambda _=False: fn())
        return wear(b, name, size=20)

    def _loud(self, v: int) -> None:
        self.audio.setVolume(v / 100)
        self.audio.setMuted(v == 0)
        self._show_sound()

    def _show_sound(self) -> None:
        quiet = self.audio.isMuted() or self.volume.value() == 0
        wear(self.mute_button, "volume-x" if quiet else "volume-1" if self.volume.value() < 50 else "volume-2", size=20)
        self.mute_button.setToolTip("소리 켜기" if quiet else "소리 끄기")

    # ------------------------------------------------------------ 조작

    def load(self, path: Path | str, fps: float = 30.0) -> None:
        """영상을 연다. 첫 화면을 보여주고 멈춘 상태로 둔다."""
        self._fps = fps or 30.0
        self._range, self._pending = None, 0.0
        self.set_caption(None)
        self.media.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))
        self.media.pause()

    def unload(self) -> None:
        """파일을 놓는다. 영상을 옮기거나 지우기 전에 부른다."""
        self.media.stop()
        self.media.setSource(QUrl())

    @property
    def position(self) -> float:
        return self.media.position() / 1000

    @property
    def duration(self) -> float:
        return self.media.duration() / 1000

    @property
    def playing(self) -> bool:
        return self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def play(self) -> None:
        if self._range and not self._range[0] - 0.05 <= self.position < self._range[1] - 0.05:
            self.seek(self._range[0])
        elif not self._range and self.duration > 0 and self.position >= self.duration - max(0.1, 1.5 / self._fps):
            self.seek(0.0)  # 끝까지 본 뒤에 누르면 처음부터 다시 본다
        self.media.play()

    def pause(self) -> None:
        self.media.pause()

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def seek(self, t: float) -> None:
        if self.media.duration() <= 0:
            self._pending = t  # 영상이 열리는 중이면 열린 뒤에 옮긴다
            return
        t = min(max(t, 0.0), self.duration)
        self.media.setPosition(int(round(t * 1000)))
        self._moved(int(round(t * 1000)))

    def step(self, frames: int) -> None:
        """멈춘 채로 몇 장 앞이나 뒤로 넘긴다."""
        self.pause()
        self.seek(self.position + frames / self._fps)

    def set_range(self, start: float, end: float, loop: bool = True) -> None:
        """이 구간만 재생한다. 끝에 닿으면 처음으로 돌아가거나 멈춘다."""
        if end <= start:
            raise ValueError("구간의 끝이 시작보다 뒤여야 합니다")
        self._range, self._loop = (start, end), loop
        self.seek(start)

    def clear_range(self) -> None:
        self._range = None

    def set_caption(self, text: str | None, color: str | None = None) -> None:
        """영상 아래쪽에 겹쳐 보여줄 글. 없애려면 None."""
        c = self.view.caption
        if not text:
            c.hide()
            return
        if c.text() == text and not c.isHidden():
            return
        c.setText(text)
        c.setStyleSheet(
            f"background: rgba(10, 12, 16, 205); color: {color or 'white'}; border-radius: 6px; padding: 7px 14px; font-size: 17px;"
        )
        c.show()
        c.raise_()
        self.view.place_caption()

    def handle_key(self, key: int) -> bool:
        """공통 단축키를 처리했으면 True. 스페이스 재생, 좌우 5초, 쉼표와 마침표는 한 장씩."""
        K = Qt.Key
        match key:
            case K.Key_Space:
                self.toggle()
            case K.Key_Left:
                self.seek(self.position - 5)
            case K.Key_Right:
                self.seek(self.position + 5)
            case K.Key_Comma:
                self.step(-1)
            case K.Key_Period:
                self.step(1)
            case _:
                return False
        return True

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if not self.handle_key(e.key()):
            super().keyPressEvent(e)

    # ------------------------------------------------------------ 안쪽

    def eventFilter(self, obj, e) -> bool:  # noqa: N802
        # 막대를 누른 자리로 바로 옮긴다
        if obj is self.slider and e.type() == QEvent.Type.MouseButtonPress and e.button() == Qt.MouseButton.LeftButton and self.slider.maximum():
            v = int(self.slider.maximum() * min(max(e.position().x() / max(self.slider.width(), 1), 0), 1))
            self.slider.setValue(v)
            self.seek(v / 1000)
        return super().eventFilter(obj, e)

    def _drop(self) -> None:
        self._dragging = False
        self.seek(self.slider.value() / 1000)

    def _clock(self, t: float) -> str:
        return f"{format_time(t)} / {format_time(self.duration)}"

    def _moved(self, ms: int) -> None:
        if not self._dragging:
            self.slider.setValue(ms)
            self.time_label.setText(self._clock(ms / 1000))
        self.position_changed.emit(ms / 1000)

    def _poll(self) -> None:
        t = self.position
        if self._range and t >= self._range[1] - 0.02:
            if self._loop:
                self.seek(self._range[0])
            else:
                self.pause()
                self.seek(self._range[1])
            return
        self._moved(self.media.position())

    def _loaded(self, ms: int) -> None:
        self.slider.setRange(0, max(ms, 0))
        self.duration_changed.emit(ms / 1000)

    def _status(self, s: QMediaPlayer.MediaStatus) -> None:
        M = QMediaPlayer.MediaStatus
        if s in (M.LoadedMedia, M.BufferedMedia) and self._pending is not None:
            t, self._pending = self._pending, None
            self.seek(t)
        elif s is M.EndOfMedia:
            if self._range and self._loop:
                self.seek(self._range[0])  # 구간이 영상 끝과 맞닿으면 구간 끝보다 영상이 먼저 끝난다
                self.media.play()
                return
            # 멈춤(Stopped)으로 두면 화면이 비고 그 뒤에 옮긴 자리가 보이지 않는다. 마지막 장면에서 멈춰 둔다
            end = self.duration
            self.media.pause()
            self.seek(end - 1 / self._fps)
        elif s is M.InvalidMedia:
            self.failed.emit(self.media.errorString() or "영상을 재생할 수 없습니다")

    def _state(self, _s) -> None:
        tip = "멈춤 (스페이스)" if self.playing else "재생 (스페이스)"
        wear(self.play_button, "pause" if self.playing else "play", size=20)
        self.play_button.setToolTip(tip)
        self.play_button.setAccessibleName(tip)
        self._tick.start() if self.playing else self._tick.stop()
        self.playing_changed.emit(self.playing)

    def closeEvent(self, e) -> None:  # noqa: N802
        self.unload()
        super().closeEvent(e)

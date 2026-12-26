"""학습 프로그램의 화면들이 함께 쓰는 작은 부품."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any
from weakref import WeakSet

from owc_core.ui import icons, theme
from owc_core.ui.icons import wear
from owc_core.ui.tasks import Task
from PySide6.QtCore import QObject, QPoint, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QIcon, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QFrame, QHBoxLayout, QLabel, QLayout, QListView, QProgressBar, QPushButton, QSizePolicy, QStyle,
    QStyledItemDelegate, QStyleOptionComboBox, QStylePainter, QToolButton, QVBoxLayout, QWidget,
)

log = logging.getLogger("owc")
ICON_OF = {"warn": "triangle-alert", "bad": "circle-alert", "good": "circle-check", "info": "info", "": "info", "muted": "info"}
COLOR_OF = {"warn": "WARN", "bad": "BAD", "good": "GOOD", "info": "ACCENT", "accent": "ACCENT", "muted": "MUTED", "": "TEXT"}
"""상태의 이름과 theme의 색 이름."""


class Line(QObject):
    """화면 뒤에서 할 일을 한 줄로 세워 차례로 한다. latest면 기다리던 일은 버리고 마지막에 부탁한 것만 한다."""

    failed = Signal(str)

    def __init__(self, parent: QObject | None = None, latest: bool = False):
        super().__init__(parent)
        self.latest = latest
        self._todo: list[tuple[Callable[[], Any], Callable[[Any], None] | None]] = []
        self._task: Task | None = None

    def add(self, fn: Callable[[], Any], then: Callable[[Any], None] | None = None) -> None:
        """fn은 다른 스레드에서, 그 결과를 받는 then은 화면 스레드에서 돈다."""
        if self.latest:
            self._todo.clear()
        self._todo.append((fn, then))
        self._next()

    @property
    def busy(self) -> bool:
        return self._task is not None or bool(self._todo)

    def _next(self) -> None:
        if self._task is not None or not self._todo:
            return
        fn, then = self._todo.pop(0)
        self._task = t = Task(lambda _say, _cancel: fn(), self)

        def done(x: Any) -> None:
            # 마지막 것만 필요한 줄에서는 새 부탁이 들어온 순간 지금 결과가 낡은 것이 된다
            if then is not None and not (self.latest and self._todo):
                then(x)

        t.done.connect(done)
        t.failed.connect(self.failed)
        t.finished.connect(self._finished)
        t.start()

    def _finished(self) -> None:
        t, self._task = self._task, None
        if t is not None:
            t.deleteLater()
        self._next()

    def flush(self) -> None:
        """줄에 있는 일을 지금 모두 끝낸다. 저장처럼 짧은 일에만 쓴다."""
        if self._task is not None:
            self._task.wait(60000)
        todo, self._todo = self._todo, []
        for fn, _ in todo:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - 하나가 실패해도 나머지는 저장한다
                log.exception("작업 실패")
                self.failed.emit(str(e))

    def stop(self) -> None:
        """기다리던 일은 버리고, 하던 일만 끝나기를 기다린다."""
        self._todo.clear()
        if self._task is not None:
            self._task.wait(60000)


# ---------------------------------------------------------------- 글


def label(text: str = "", role: str = "", wrap: bool = False, rich: bool = False) -> QLabel:
    """rich가 아니면 서식을 해석하지 않는다. 영상 제목이나 모델이 쓴 문장에 <가 있어도 그대로 보인다."""
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
    if role:
        w.setProperty("role", role)
    w.setWordWrap(wrap)
    if role == "step":
        w.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return w


def say(w: QLabel, text: str, role: str = "") -> None:
    """글과 색을 함께 바꾼다. 글이 비면 자리도 비운다."""
    w.setText(text)
    w.setVisible(bool(text))
    if w.property("role") != role:
        theme.set_role(w, role)


class Elided(QLabel):
    """자리가 모자라면 끝을 …로 줄이는 한 줄 글. 줄였을 때는 말풍선에 전체를 보여준다."""

    def __init__(self, text: str = "", role: str = "", mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight):
        super().__init__(text)
        self._mode = mode
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if role:
            self.setProperty("role", role)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(24, super().minimumSizeHint().height())

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        r = self.contentsRect()
        short = self.fontMetrics().elidedText(self.text(), self._mode, r.width())
        p.drawText(r, int(self.alignment() | Qt.AlignmentFlag.AlignVCenter), short)
        self.setToolTip(self.text() if short != self.text() else "")


class Hint(QFrame):
    """묶음 안의 작은 안내. 아이콘과 글 한 덩어리이고, 글이 비면 자리도 비운다."""

    def __init__(self, tone: str = "warn"):
        super().__init__()
        self.setProperty("role", "banner")
        self.icon, self._text = Icon("info", "WARN", 16), label(wrap=True)
        lay = row(self.icon, self._text, spacing=9)
        lay.setAlignment(self.icon, Qt.AlignmentFlag.AlignTop)
        lay.setStretch(1, 1)
        lay.setContentsMargins(11, 8, 11, 8)
        self.setLayout(lay)
        self.set_tone(tone)
        self.hide()

    def set_tone(self, tone: str) -> None:
        self.icon.show_icon(ICON_OF[tone], COLOR_OF[tone])
        set_tone(self, tone)

    def text(self) -> str:
        return self._text.text()

    def setText(self, text: str) -> None:  # noqa: N802 - 글자판(QLabel)과 바꿔 쓸 수 있게 이름을 맞췄다
        self._text.setText(text)
        self.setVisible(bool(text))


class Combo(QComboBox):
    """자리가 모자라면 고른 글의 끝을 …로 줄이는 고르기 칸."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.setView(QListView())  # 그래야 펼친 목록에도 모양이 먹는다
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(4)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p, o = QStylePainter(self), QStyleOptionComboBox()
        self.initStyleOption(o)
        S = QStyle.ComplexControl.CC_ComboBox
        p.drawComplexControl(S, o)
        room = self.style().subControlRect(S, o, QStyle.SubControl.SC_ComboBoxEditField, self).width()
        full = self.currentText() if self.currentIndex() >= 0 else self.placeholderText()
        o.currentText = self.fontMetrics().elidedText(full, Qt.TextElideMode.ElideRight, room - 2)
        if self.isEditable():
            return
        p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, o)


def set_tone(w: QWidget, tone: str) -> None:
    """상태 표시와 안내 띠의 색. good, warn, bad, accent, info 또는 빈 글자."""
    if w.property("tone") != tone:
        w.setProperty("tone", tone)
        w.style().unpolish(w)
        w.style().polish(w)


class Chip(QLabel):
    """둥근 상태 표시."""

    def __init__(self, text: str = "", tone: str = ""):
        super().__init__(text)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setProperty("role", "chip")
        self.setProperty("tone", tone)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def show_state(self, text: str, tone: str = "") -> None:
        self.setText(text)
        self.setVisible(bool(text))
        set_tone(self, tone)


class Icon(QWidget):
    """아이콘 하나. color는 theme의 색 이름이라 라이트와 다크를 오가도 맞는 색으로 그려진다."""

    def __init__(self, name: str, color: str = "MUTED", size: int = 18):
        super().__init__()
        self.name, self.color, self.size_ = name, color, size
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def show_icon(self, name: str, color: str) -> None:
        self.name, self.color = name, color
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        icons.draw(p, self.name, QRectF(0, 0, self.size_, self.size_), self.color)


# ---------------------------------------------------------------- 단추


def button(
    text: str, slot: Callable[[], Any] | None = None, role: str = "", tip: str = "", *, icon: str = "", key: str = "", keep_focus: bool = False,
    check: bool = False,
) -> QPushButton:
    """keep_focus면 눌러도 키보드가 화면이나 글 칸에 그대로 남는다. key는 단추 안에 함께 보여줄 글쇠."""
    from .keys import KeyButton

    w = KeyButton(text, key) if key else QPushButton(text)
    w.setCheckable(check)
    if keep_focus:
        w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    emphasize(w, role)
    w.setToolTip(tip)
    w.setAutoDefault(False)
    if icon:
        w.setProperty("glyph", icon)
        _wear(w)
    if slot is not None:
        w.clicked.connect(lambda _=False: slot())
    return w


GLYPH, ROOM = 16, 5
"""단추 속 아이콘의 크기와, 글과의 사이."""
_glyphs: WeakSet = WeakSet()


def _wear(w: QPushButton) -> None:
    """아이콘을 단다. Qt는 아이콘과 글을 바짝 붙이므로 오른쪽에 빈 자리를 둔 그림을 만든다."""
    color = {"primary": "ON_ACCENT", "danger": "BAD", "late": "WARN"}.get(w.property("role"), "MUTED")
    ratio = w.devicePixelRatioF()

    def draw(name: str) -> QPixmap:
        pm = QPixmap(round((GLYPH + ROOM) * ratio), round(GLYPH * ratio))
        pm.setDevicePixelRatio(ratio)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        icons.draw(p, w.property("glyph"), QRectF(0, 0, GLYPH, GLYPH), name)
        p.end()
        return pm

    out = QIcon(draw(color))
    out.addPixmap(draw("FAINT"), QIcon.Mode.Disabled)
    if w.isCheckable():
        for m in (QIcon.Mode.Normal, QIcon.Mode.Active):
            out.addPixmap(draw("ACCENT"), m, QIcon.State.On)
    w.setIcon(out)
    w.setIconSize(QSize(GLYPH + ROOM, GLYPH))
    _glyphs.add(w)


def _wear_again() -> None:
    for w in list(_glyphs):
        try:
            _wear(w)
        except RuntimeError:  # Qt 쪽에서 먼저 지운 단추
            _glyphs.discard(w)


theme.watch.changed.connect(_wear_again)


def emphasize(w: QPushButton, role: str) -> None:
    """버튼의 역할(primary, danger, ghost, 없음)을 바꾼다."""
    if w.property("role") == role:
        return
    theme.set_role(w, role)
    if w.property("glyph"):
        _wear(w)


def tool(name: str, slot: Callable[[], Any] | None, tip: str, color: str = "MUTED", size: int = 18, keep_focus: bool = True) -> QToolButton:
    """그림만 있는 단추."""
    w = QToolButton(toolTip=tip, accessibleName=tip)
    w.setProperty("role", "icon")
    if keep_focus:
        w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    if slot is not None:
        w.clicked.connect(lambda _=False: slot())
    return wear(w, name, color, size=size)


class Segment(QFrame):
    """몇 가지 가운데 하나를 고르는 이어 붙인 단추."""

    picked = Signal(int)

    def __init__(self, *names: str, stretch: bool = False):
        super().__init__()
        self.setProperty("role", "segment")
        self.buttons: list[QPushButton] = []
        self.group = QButtonGroup(self)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        for i, name in enumerate(names):
            b = QPushButton(name, checkable=True, checked=i == 0)
            b.setAutoDefault(False)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.group.addButton(b, i)
            self.buttons.append(b)
            lay.addWidget(b, 1 if stretch else 0)
        self.group.idClicked.connect(self.picked)


# ---------------------------------------------------------------- 늘어놓기


def row(*items: QWidget | QLayout | int, spacing: int = theme.GAP) -> QHBoxLayout:
    """가로로 늘어놓는다. 숫자는 그만큼 늘어나는 빈칸이다."""
    return _fill(QHBoxLayout(), items, spacing)


def column(*items: QWidget | QLayout | int, spacing: int = theme.GAP) -> QVBoxLayout:
    return _fill(QVBoxLayout(), items, spacing)


def _fill(lay, items, spacing: int):
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for x in items:
        if isinstance(x, int):
            lay.addStretch(x)
        elif isinstance(x, QLayout):
            lay.addLayout(x)
        else:
            lay.addWidget(x)
    return lay


def panel(*items: QWidget | QLayout | int, pad: int = 14, spacing: int = theme.GAP) -> QFrame:
    """묶음 하나를 담는 상자."""
    w = QFrame()
    w.setProperty("role", "panel")
    lay = column(*items, spacing=spacing)
    lay.setContentsMargins(pad, pad, pad, pad)
    w.setLayout(lay)
    return w


def section(title: str, icon: str = "", *more: QWidget) -> QHBoxLayout:
    """묶음의 머리. 왼쪽에 아이콘과 제목, 오른쪽 끝에 단추나 상태."""
    head = [Icon(icon, "MUTED", 16)] if icon else []
    return row(*head, label(title, "title"), 1, *more)


def rule() -> QFrame:
    w = QFrame()
    w.setProperty("role", "rule")
    return w


def thin_bar(maximum: int = 1000) -> QProgressBar:
    """글자 없는 가는 진행 막대."""
    w = QProgressBar(maximum=maximum, textVisible=False)
    w.setProperty("role", "thin")
    return w


def soft_list(w: QListView, role: str = "rows") -> QListView:
    """넘칠 때 한 줄씩 튀지 않고 부드럽게 넘어가는 목록."""
    w.setProperty("role", role)
    w.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
    w.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return w


class CountRow(QStyledItemDelegate):
    """왼쪽에 이름, 오른쪽에 수를 쓰는 목록 한 줄. 그림이 있으면 앞에 놓는다. 수는 UserRole에 둔다."""

    def __init__(self, view: QListView, tall: int = 32):
        super().__init__(view)
        self.tall = tall

    def sizeHint(self, _o, _i) -> QSize:  # noqa: N802
        return QSize(60, self.tall)

    def paint(self, p: QPainter, o, i) -> None:
        S, A = QStyle.StateFlag, Qt.AlignmentFlag
        r = QRectF(o.rect).adjusted(0, 1, 0, -1)
        on = bool(o.state & S.State_Selected)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if on or o.state & S.State_MouseOver:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SELECTED if on else theme.HOVER))
            p.drawRoundedRect(r, 6, 6)
        left, right = r.left() + 10, r.right() - 10
        pic = i.data(Qt.ItemDataRole.DecorationRole)
        if isinstance(pic, QPixmap):
            h = r.height() - 10
            at = QRectF(r.left() + 6, r.top() + 5, h * pic.width() / max(pic.height(), 1), h)
            shape = QPainterPath()
            shape.addRoundedRect(at, 4, 4)
            p.setClipPath(shape)
            p.drawPixmap(at, pic, QRectF(pic.rect()))
            p.setClipping(False)
            left = at.right() + 10
        n = i.data(Qt.ItemDataRole.UserRole)
        if n is not None:
            f = theme.font(12)
            w = QFontMetricsF(f).horizontalAdvance(str(n))
            p.setFont(f)
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(right - w - 1, r.top(), w + 2, r.height()), int(A.AlignVCenter), str(n))
            right -= w + 8
        f = theme.font(13, 500 if on else 400)
        p.setFont(f)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(left, r.top(), right - left, r.height()), int(A.AlignVCenter),
            QFontMetricsF(f).elidedText(i.data() or "", Qt.TextElideMode.ElideRight, right - left))
        p.restore()


def empty_state(icon: str, title: str, text: str, *buttons: QWidget) -> QWidget:
    """아직 아무것도 없을 때의 화면. 무엇을 하면 되는지 알려 준다."""
    w = QWidget()
    head, body = label(title, "lead"), label(text, "muted", wrap=True)
    for x in (head, body):
        x.setAlignment(Qt.AlignmentFlag.AlignCenter)
    body.setMaximumWidth(460)
    body.setMinimumWidth(320)
    items: list = [2, row(1, Icon(icon, "FAINT", 40), 1), head, row(1, body, 1)]
    if buttons:
        items.append(row(1, *buttons, 1))
    w.setLayout(column(*items, 3, spacing=12))
    return w


# ---------------------------------------------------------------- 알림과 물음


class Banner(QFrame):
    """화면 위쪽에 띄우는 안내 띠. 무엇이 문제인지와 할 일을 함께 보여준다."""

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "banner")
        self.icon = Icon("triangle-alert", "WARN")
        self.text = label(wrap=True)
        self.button = button("", lambda: self._act(), keep_focus=True)
        self.shut = tool("x", self.hide, "닫기", size=16)
        lay = row(self.icon, self.text, self.button, self.shut, spacing=10)
        lay.setContentsMargins(14, 7, 7, 7)
        lay.setStretchFactor(self.text, 1)
        self.setLayout(lay)
        self._act: Callable[[], None] = self.hide
        self.hide()

    def show_text(self, text: str, action: str = "", fn: Callable[[], None] | None = None, tone: str = "warn") -> None:
        self.text.setText(text)
        self.icon.show_icon(ICON_OF[tone], COLOR_OF[tone])
        self.button.setText(action)
        self.button.setVisible(bool(action))
        self._act = fn or self.hide
        set_tone(self, tone)
        self.show()


class Toast(QFrame):
    """창 위쪽 가운데에 잠깐 떴다 사라지는 알림. 아래쪽에는 자주 누르는 단추가 있어 위에 띄운다."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setProperty("role", "toast")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.label = label()
        lay = row(self.label)
        lay.setContentsMargins(16, 9, 16, 9)
        self.setLayout(lay)
        self._timer = QTimer(self, singleShot=True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def text(self) -> str:
        return self.label.text() if not self.isHidden() else ""

    def show_text(self, text: str, ms: int) -> None:
        """ms가 0이면 다음 알림이 올 때까지 남는다."""
        self._timer.stop()
        self.label.setText(text)
        self.setVisible(bool(text))
        self.place()
        self.raise_()
        if text and ms:
            self._timer.start(ms)

    def place(self) -> None:
        room = self.parentWidget().width() - 80
        self.label.setWordWrap(False)
        self.adjustSize()
        if self.width() > room:
            self.label.setWordWrap(True)
            self.setFixedWidth(room)
            self.adjustSize()
            self.setMinimumWidth(0)
            self.setMaximumWidth(16777215)
        self.move(QPoint((self.parentWidget().width() - self.width()) // 2, 14))


class Dialog(QDialog):
    """제목, 내용, 아래쪽 단추로 된 창의 바탕."""

    def __init__(self, parent: QWidget | None, title: str, width: int = 440):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(width)

    def fill(self, *items: QWidget | QLayout | int, spacing: int = 12) -> None:
        lay = column(*items, spacing=spacing)
        lay.setContentsMargins(22, 20, 22, 18)
        self.setLayout(lay)


class AskDialog(Dialog):
    """예, 아니오를 묻는 창. Enter는 바꾸지 않는 쪽을 고른다."""

    def __init__(self, parent: QWidget | None, title: str, text: str, yes: str, no: str = "취소", danger: bool = False):
        super().__init__(parent, title, 420)
        body = label(text, wrap=True)
        body.setMinimumWidth(376)
        self.yes = button(yes, self.accept, "danger" if danger else "primary")
        self.no = button(no, self.reject)
        self.no.setDefault(True)
        self.fill(label(title, "lead"), body, row(1, self.no, self.yes), spacing=14)
        self.no.setFocus()


def ask(parent: QWidget | None, title: str, text: str, yes: str, no: str = "취소", danger: bool = False) -> bool:
    """예, 아니오를 묻는다. 버튼에는 무슨 일이 일어나는지 적는다."""
    return AskDialog(parent, title, text, yes, no, danger).exec() == QDialog.DialogCode.Accepted


def left_text(seconds: float) -> str:
    """남은 시간. 어림값이라 잘게 나누지 않는다."""
    if seconds < 60:
        return "1분 안에 끝남"
    m = round(seconds / 60)
    return f"약 {m // 60}시간 {m % 60}분 남음" if m >= 60 else f"약 {m}분 남음"

"""여러 화면이 함께 쓰는 작은 부품."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from html import escape

from owc_core.ui import icons, theme
from owc_core.ui.icons import wear
from owc_core.ui.tasks import Task
from PySide6.QtCore import QEvent, QObject, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QSizePolicy, QStyle, QStyledItemDelegate, QToolButton,
    QVBoxLayout, QWidget,
)

from ..jobs import Job, guard
from .ink import pill, put, style


def run(
    owner: QObject, job: Job, *, done: Callable[[object], None], failed: Callable[[str], None],
    cancelled: Callable[[], None] | None = None, progress: Callable[[float, str], None] | None = None,
) -> Task:
    """일을 다른 스레드에서 시작한다. 끝나면 스스로 정리되므로 owner는 돌고 있는 동안만 들고 있으면 된다."""
    t = Task(guard(job), owner)
    t.done.connect(done)
    t.failed.connect(failed)
    if cancelled:
        t.cancelled.connect(cancelled)
    if progress:
        t.progress.connect(progress)
    t.finished.connect(t.deleteLater)
    return t.start()


def tip(text: str) -> str:
    """말풍선에 넣을 글. 이름에 <가 있어도 서식으로 읽히지 않게 한다."""
    return "<qt>" + escape(text).replace("\n", "<br>") + "</qt>"


def label(text: str = "", role: str | None = None, wrap: bool = False) -> QLabel:
    """서식을 해석하지 않는 글. 화면에서 읽은 이름과 모델이 쓴 문장도 그대로 보인다."""
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setWordWrap(wrap)
    if role:
        w.setProperty("role", role)
    if role == "pill":
        w.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return w


def panel() -> QFrame:
    w = QFrame()
    w.setProperty("role", "panel")
    return w


class Push(QPushButton):
    """아이콘과 글 사이를 조금 띄운 단추. Qt는 이 간격을 바꿀 수 없어 아이콘 그림에 빈자리를 붙인다."""

    SIZE, AIR = 16, 4

    def __init__(self, text: str = "", last: bool = False):
        """last면 아이콘이 글 뒤에 온다."""
        super().__init__(text)
        self._look: tuple[str, str] | None = None
        self._last = last
        if last:
            self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.setIconSize(QSize(self.SIZE + self.AIR, self.SIZE))
        theme.watch.changed.connect(self._dress)

    def show_icon(self, name: str, color: str = "TEXT") -> None:
        if (name, color) != self._look:
            self._look = name, color
            self._dress()

    def _dress(self) -> None:
        if not self._look:
            return
        name, color = self._look
        out = QIcon()
        for mode, c in ((QIcon.Mode.Normal, color), (QIcon.Mode.Disabled, "FAINT")):
            src = icons.pixmap(name, c, self.SIZE)
            ratio = src.devicePixelRatio()
            pm = QPixmap(round((self.SIZE + self.AIR) * ratio), src.height())
            pm.setDevicePixelRatio(ratio)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.drawPixmap(self.AIR if self._last else 0, 0, src)
            p.end()
            out.addPixmap(pm, mode)
        self.setIcon(out)


def button(text: str, role: str | None = None, tool_tip: str = "", icon: str = "", last: bool = False) -> Push:
    """마우스로 눌러도 초점을 가져가지 않는다. 그래야 누른 뒤에도 스페이스로 재생할 수 있다."""
    w = Push(text, last)
    w.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    w.setAutoDefault(False)
    if tool_tip:
        w.setToolTip(tip(tool_tip))
    if role:
        w.setProperty("role", role)
    if icon:
        w.show_icon(icon, {"primary": "ON_ACCENT", "quiet": "MUTED", "danger": "BAD"}.get(role or "", "TEXT"))
    return w


def icon_button(name: str, tool_tip: str, slot: Callable[[], object] | None = None, check: bool = False, size: int = 20) -> QToolButton:
    """그림만 있는 단추. 이름은 말풍선과 화면 읽기 프로그램에 나온다."""
    w = QToolButton(toolTip=tool_tip, accessibleName=tool_tip, checkable=check)
    w.setProperty("role", "icon")
    w.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    if slot:
        w.clicked.connect(lambda _=False: slot())
    return wear(w, name, size=size)


class Glyph(QWidget):
    """둥근 바탕 위의 아이콘. 묶음의 제목 옆이나 빈 화면에 쓴다. 색은 theme의 이름으로 준다."""

    def __init__(self, name: str, size: int = 40, color: str = "TEXT", back: str | None = "RAISED"):
        super().__init__()
        self.name, self.color, self.back = name, color, back
        self.setFixedSize(size, size)

    def show_icon(self, name: str, color: str, back: str | None = None) -> None:
        self.name, self.color, self.back = name, color, back or self.back
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p, n = QPainter(self), self.width()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        k = n * (0.5 if self.back else 1.0)
        if self.back:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(getattr(theme, self.back)))
            p.drawRoundedRect(QRectF(0, 0, n, n), n * 0.3, n * 0.3)
        icons.draw(p, self.name, QRectF((n - k) / 2, (n - k) / 2, k, k), self.color)


class Elided(QLabel):
    """자리가 모자라면 끝을 …로 줄이는 한 줄 글."""

    def __init__(self, text: str = "", role: str | None = None, mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight):
        super().__init__(text)
        self._mode = mode
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if role:
            self.setProperty("role", role)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(20, super().minimumSizeHint().height())

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        r = self.contentsRect()
        short = self.fontMetrics().elidedText(self.text(), self._mode, r.width())
        p.drawText(r, int(self.alignment() | Qt.AlignmentFlag.AlignVCenter), short)
        self.setToolTip(tip(self.text()) if short != self.text() else "")


TONES = {"info": ("info", "TEXT"), "good": ("circle-check", "GOOD"), "warn": ("triangle-alert", "WARN"), "bad": ("circle-alert", "BAD")}
"""알림의 종류마다 (아이콘, 색)."""


class Banner(QFrame):
    """옅은 색 바탕에 아이콘과 글이 있는 알림. 단추와 닫기를 붙일 수 있다."""

    def __init__(self, closable: bool = True) -> None:
        super().__init__()
        self.setProperty("role", "banner")
        self._do: Callable[[], None] | None = None
        self.glyph = Glyph("info", 18, back=None)
        self.text = label(wrap=True)
        self.act: QPushButton = button("")
        self.act.clicked.connect(lambda: self._do and self._do())
        self.shut = icon_button("x", "닫기", self.hide, size=16)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 7, 8, 7)
        lay.setSpacing(10)
        lay.addWidget(self.glyph)
        lay.addWidget(self.text, 1)
        lay.addWidget(self.act)
        lay.addWidget(self.shut)
        self.shut.setVisible(closable)
        self.setMinimumHeight(44)
        self.hide()

    def tell(self, text: str, act: str = "", do: Callable[[], None] | None = None, tone: str = "info") -> None:
        """글이 비면 숨긴다."""
        self._do = do
        self.text.setText(" ".join(text.split()))
        self.act.setText(act)
        self.act.setVisible(bool(act))
        self.glyph.show_icon(*TONES[tone])
        self.setProperty("tone", tone)
        theme.set_role(self, "banner")
        self.setVisible(bool(text))


class Toast(QFrame):
    """화면 아래 가운데에 잠깐 떴다 사라지는 말. 누르면 바로 사라진다."""

    STAY = 5000

    def __init__(self, over: QWidget):
        super().__init__(over)
        self.setProperty("role", "toast")
        self._over = over
        self._label = label(wrap=True)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(18, 10, 18, 10)
        lay.addWidget(self._label)
        self._timer = QTimer(self, interval=self.STAY, singleShot=True)
        self._timer.timeout.connect(lambda: self.setText(""))
        over.installEventFilter(self)
        self.hide()

    def text(self) -> str:
        return self._label.text()

    def setText(self, text: str) -> None:  # noqa: N802
        self._label.setText(text)
        self.setVisible(bool(text))
        if text:
            self._timer.start()
            self._place()
            self.raise_()

    def _place(self) -> None:
        room = max(min(self._over.width() - 48, 620), 160)
        want = self._label.fontMetrics().horizontalAdvance(self._label.text()) + 44
        w = min(want, room)
        self.setFixedWidth(w)
        h = max(self.layout().heightForWidth(w), 42)
        self.setFixedHeight(h)
        self.move((self._over.width() - w) // 2, self._over.height() - h - 22)

    def eventFilter(self, obj, e) -> bool:  # noqa: N802
        if e.type() == QEvent.Type.Resize and self.isVisible():
            self._place()
        return super().eventFilter(obj, e)

    def mousePressEvent(self, _e) -> None:  # noqa: N802
        self.setText("")


class Sheet(QDialog):
    """제목, 내용, 아래쪽 단추로 된 창. 이 프로그램의 모든 작은 창이 같은 모양을 쓴다."""

    def __init__(self, parent: QWidget | None, title: str, icon: str = ""):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(460)
        head = QHBoxLayout()
        head.setSpacing(12)
        if icon:
            head.addWidget(Glyph(icon))
        head.addWidget(label(title, "big"), 1)
        self.body = QVBoxLayout()
        self.body.setSpacing(10)
        self.foot = QHBoxLayout()
        self.foot.setSpacing(theme.GAP)
        self.foot.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(16)
        lay.addLayout(head)
        lay.addLayout(self.body)
        lay.addSpacing(4)
        lay.addLayout(self.foot)

    def showEvent(self, e) -> None:  # noqa: N802
        # 여러 줄 글이 있으면 Qt가 높이를 넉넉히 잡아 빈자리가 생긴다
        self.resize(self.width(), max(self.layout().heightForWidth(self.width()), self.minimumSizeHint().height()))
        super().showEvent(e)


class AskBox(Sheet):
    """단추에 할 일을 그대로 적은 확인 창."""

    def __init__(self, parent: QWidget | None, title: str, text: str, yes: str, no: str, danger: bool):
        super().__init__(parent, title, "triangle-alert" if danger else "circle-help")
        self.body.addWidget(label(text, wrap=True))
        back, ok = button(no), button(yes, "danger" if danger else "primary")
        back.clicked.connect(self.reject)
        ok.clicked.connect(self.accept)
        self.foot.addWidget(back)
        self.foot.addWidget(ok)
        # 되돌릴 수 없는 일이면 Enter가 취소로 가게 한다
        first = back if danger else ok
        first.setDefault(True)
        first.setFocus()


def ask(parent: QWidget, title: str, text: str, yes: str, no: str = "취소", danger: bool = False) -> bool:
    box = AskBox(parent, title, text, yes, no, danger)
    got = box.exec() == QDialog.DialogCode.Accepted
    box.deleteLater()
    return got


@dataclass(frozen=True)
class Row:
    """목록 한 줄에 쓸 글."""

    title: str
    meta: str
    tag: str = ""
    tone: str = "MUTED"
    """표시의 색. theme의 색 이름."""


SOFT = {"GOOD": "GOOD_SOFT", "WARN": "WARN_SOFT", "BAD": "BAD_SOFT"}


def badge(p: QPainter, x: float, y: float, text: str, tone: str, right: bool = True) -> float:
    """옅은 바탕의 작은 표시. tone은 theme의 색 이름이다. 반대쪽 끝을 돌려준다."""
    return pill(p, x, y, 21, text, style(11, 500), getattr(theme, SOFT.get(tone, "RAISED")), getattr(theme, tone), right)


class Rows(QListWidget):
    """제목과 설명이 두 줄로 나오는 목록. 항목마다 key를 붙여 둔다."""

    KEY, ROW = Qt.ItemDataRole.UserRole, Qt.ItemDataRole.UserRole + 1

    def __init__(self, icon: str = "package") -> None:
        super().__init__()
        self.icon = icon
        self.setObjectName("plain")
        self.setItemDelegate(_RowDelegate(self))
        self.setMouseTracking(True)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def fill(self, rows: list[tuple[str, Row]], current: str | None = None) -> None:
        """내용을 바꾼다. 고른 항목과 스크롤 위치는 그대로 둔다."""
        keep, at = current or self.key(), self.verticalScrollBar().value()
        self.clear()
        for key, row in rows:
            it = QListWidgetItem()
            it.setData(self.KEY, key)
            it.setData(self.ROW, row)
            it.setData(Qt.ItemDataRole.AccessibleTextRole, f"{row.title}, {row.meta}, {row.tag}")
            self.addItem(it)
            if key == keep:
                self.setCurrentItem(it)
        self.verticalScrollBar().setValue(at)

    def key(self, item: QListWidgetItem | None = None) -> str | None:
        item = item or self.currentItem()
        return item.data(self.KEY) if item else None


class _RowDelegate(QStyledItemDelegate):
    def sizeHint(self, _option, _index) -> QSize:  # noqa: N802
        return QSize(200, 72)

    def paint(self, p, option, index) -> None:
        row: Row = index.data(Rows.ROW)
        S = QStyle.StateFlag
        on, hover = bool(option.state & S.State_Selected), bool(option.state & S.State_MouseOver)
        r = QRectF(option.rect).adjusted(1, 1, -1, -7)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(theme.ACCENT if on else theme.FAINT if hover else theme.LINE), 1.6 if on else 1))
        p.setBrush(QColor(theme.PANEL))
        p.drawRoundedRect(r, 12, 12)
        box = QRectF(r.left() + 13, r.center().y() - 19, 38, 38)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.RAISED))
        p.drawRoundedRect(box, 11, 11)
        icons.draw(p, self.parent().icon, box.adjusted(9.5, 9.5, -9.5, -9.5), "TEXT" if on else "MUTED")
        body = QRectF(box.right() + 12, r.top() + 11, r.right() - box.right() - 26, r.height() - 22)
        half, edge = body.height() / 2, body.right()
        if row.tag:
            edge = badge(p, body.right(), body.center().y() - 10.5, row.tag, row.tone) - 10
        room = edge - body.left()
        put(p, QRectF(body.left(), body.top(), room, half), "l", row.title, theme.TEXT, style(14, True))
        put(p, QRectF(body.left(), body.top() + half, room, half), "l", row.meta, theme.MUTED, style(12))
        p.restore()

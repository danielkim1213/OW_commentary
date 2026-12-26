"""왼쪽 옆 목록. 화면을 고르고, 남은 일과 돌고 있는 작업을 보고, 라이트와 다크를 바꾼다."""

from __future__ import annotations

from owc_core.ui import icons, theme
from PySide6.QtCore import QEvent, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter
from PySide6.QtWidgets import (
    QFrame, QLabel, QListWidget, QListWidgetItem, QMenu, QSizePolicy, QStyle, QStyledItemDelegate, QVBoxLayout, QWidget,
)

from .common import Segment, button, column, label, row, soft_list, thin_bar, tool
from .flow import Flow

WIDE, NARROW = 208, 60
ROW, HEAD, LINE = 36, 30, 13
LOOK = {
    "영상": ("film", "자료"), "화면 인식": ("scan-eye", "인식"), "받아쓰기": ("audio-lines", "해설"), "해설 검수": ("list-checks", "해설"),
    "학습": ("graduation-cap", "모델"), "비교와 발행": ("package-check", "모델"),
}
"""화면마다 아이콘과 묶음 이름."""
MODES = (("system", "monitor", "Windows 설정 따라가기"), ("light", "sun", "라이트"), ("dark", "moon", "다크"))


class Nav(QListWidget):
    """화면 목록. 묶음 이름은 묶음의 첫 줄 위에 함께 그린다."""

    def __init__(self, names: list[str]):
        super().__init__()
        self.setAccessibleName("화면 목록")
        soft_list(self, "nav")
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.small = False
        self.flow: Flow | None = None
        self.setItemDelegate(_NavDelegate(self))
        before = None
        for i, name in enumerate(names, 1):
            group = LOOK.get(name, ("square", ""))[1]
            it = QListWidgetItem(name)
            it.setData(Qt.ItemDataRole.UserRole, group if group != before else "")
            it.setToolTip(f"Ctrl+{i}")
            self.addItem(it)
            before = group

    def head(self, i: int) -> int:
        """i번째 줄 위에 묶음 이름이 차지하는 높이."""
        if not self.item(i).data(Qt.ItemDataRole.UserRole):
            return 0
        return (LINE if i else 0) if self.small else HEAD

    def set_small(self, on: bool) -> None:
        self.small = on
        for i in range(self.count()):
            name = self.item(i).text()
            self.item(i).setToolTip(f"{name}  Ctrl+{i + 1}" if on else f"Ctrl+{i + 1}")
        self.scheduleDelayedItemsLayout()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        at = self.indexAt(e.position().toPoint())
        if at.isValid() and e.position().y() < self.visualRect(at).top() + self.head(at.row()):
            return  # 묶음 이름을 누른 것은 고른 것이 아니다
        super().mousePressEvent(e)


class _NavDelegate(QStyledItemDelegate):
    def sizeHint(self, _o, i) -> QSize:  # noqa: N802
        return QSize(40, ROW + self.parent().head(i.row()))

    def paint(self, p: QPainter, o, i) -> None:
        nav: Nav = self.parent()
        name, group, head = i.data(), i.data(Qt.ItemDataRole.UserRole), nav.head(i.row())
        S, A = QStyle.StateFlag, Qt.AlignmentFlag
        r = QRectF(o.rect)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if head and nav.small:
            p.fillRect(QRectF(r.left() + 8, r.top() + LINE / 2, r.width() - 16, 1), QColor(theme.LINE))
        elif head:
            p.setFont(theme.font(11, 500))
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(r.left() + 10, r.top() + 6, r.width() - 12, HEAD - 8), int(A.AlignBottom | A.AlignLeft), group)
        box = r.adjusted(0, head + 1, 0, -1)
        on = bool(o.state & S.State_Selected)
        if on or o.state & S.State_MouseOver:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SELECTED if on else theme.HOVER))
            p.drawRoundedRect(box, 7, 7)
        at = QRectF(0, 0, 18, 18)
        at.moveCenter(box.center() if nav.small else box.topLeft() + (box.bottomLeft() - box.topLeft()) / 2 + _x(19))
        icons.draw(p, LOOK.get(name, ("square", ""))[0], at, "ACCENT" if on else "MUTED", 1.9)
        step = nav.flow.of(name) if nav.flow else None
        if step and nav.small and step is nav.flow.next:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.ACCENT))
            p.drawEllipse(QRectF(at.right() + 1, at.top() - 3, 6, 6))
        if not nav.small:
            right = box.right() - 10
            if step and step.done:
                icons.draw(p, "check", QRectF(right - 14, box.center().y() - 7, 14, 14), "GOOD", 2.6)
                right -= 20
            elif step and step.todo:
                f, text = theme.font(11, 500), f"{step.todo:,}" if step.todo < 10000 else "9,999+"
                w = QFontMetricsF(f).horizontalAdvance(text)
                now = step is nav.flow.next
                if now:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(theme.ACCENT))
                    p.drawRoundedRect(QRectF(right - w - 10, box.center().y() - 9, w + 12, 18), 9, 9)
                p.setFont(f)
                p.setPen(QColor(theme.ON_ACCENT if now else theme.MUTED))
                p.drawText(QRectF(right - w - 4, box.top(), w + 2, box.height()), int(A.AlignVCenter), text)
                right -= w + 16
            p.setFont(theme.font(13, 500))
            p.setPen(QColor(theme.ACCENT if on and not theme.DARK else theme.TEXT))
            p.drawText(QRectF(at.right() + 11, box.top(), right - at.right() - 11, box.height()), int(A.AlignVCenter), name)
        p.restore()


def _x(x: float):
    from PySide6.QtCore import QPointF

    return QPointF(x, 0)


class Mark(QWidget):
    """프로그램의 작은 표시."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(26, 26)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT))
        p.drawRoundedRect(QRectF(0, 0, 26, 26), 7, 7)
        icons.draw(p, "messages-square", QRectF(5, 5, 16, 16), "ON_ACCENT", 2.2)


class Sidebar(QFrame):
    folded = Signal(bool)
    """사용자가 접거나 폈다."""
    mode_picked = Signal(str)
    wanted = Signal(str)
    """다음 할 일이 있는 화면으로 가자고 했다."""

    def __init__(self, names: list[str]):
        super().__init__()
        self.setProperty("role", "side")
        self.nav = Nav(names)
        self.title = label("해설 학습", "title")
        self.fold = tool("panel-left-close", lambda: self.folded.emit(not self.nav.small), "옆 목록 접기 (Ctrl+\\)", size=17)
        self.mark = Mark()
        self.head = QWidget()
        self.head.setLayout(row(self.mark, self.title, 1, self.fold, spacing=9))

        self.running = QLabel()
        self.running.setProperty("role", "small")
        self.running.setWordWrap(True)
        self.running.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.bar = thin_bar()
        self.job = QFrame()
        self.job.setProperty("role", "card")
        lay = column(self.running, self.bar, spacing=7)
        lay.setContentsMargins(10, 8, 10, 10)
        self.job.setLayout(lay)
        self.job.hide()

        # 한 단계를 마쳤을 때 다음에 무엇을 할지 늘 보이게 한다
        self.next_title, self.next_why = label("", wrap=True), label("", "small", wrap=True)
        self.next_button = button("", lambda: self.wanted.emit(self._target))
        self._target = ""
        self.next = QFrame()
        self.next.setProperty("role", "card")
        lay = column(self.next_title, self.next_why, self.next_button, spacing=5)
        lay.setContentsMargins(10, 8, 10, 10)
        self.next.setLayout(lay)
        self.next.hide()

        self.modes = Segment("", "", "", stretch=True)
        for b, (key, icon, name) in zip(self.modes.buttons, MODES):
            icons.wear(b, icon, "MUTED", "TEXT", 16)
            b.setToolTip(name)
            b.setAccessibleName(name)
        self.modes.picked.connect(lambda i: self.mode_picked.emit(MODES[i][0]))
        self.mode_button = tool("sun-moon", self._mode_menu, "화면 밝기", size=18)
        self.mode_button.hide()

        self.lay = QVBoxLayout(self)
        self.lay.setSpacing(6)
        for w in (self.head, self.nav, self.next, self.job, self.modes):
            self.lay.addWidget(w, 1 if w is self.nav else 0)
        self.lay.addWidget(self.mode_button, 0, Qt.AlignmentFlag.AlignHCenter)
        self.set_small(False)
        self.show_mode(theme.mode())

    def set_small(self, on: bool) -> None:
        self.nav.set_small(on)
        self.setFixedWidth(NARROW if on else WIDE)
        self.lay.setContentsMargins(*((8, 14, 9, 12) if on else (12, 14, 13, 14)))
        self.title.setVisible(not on)
        self.mark.setVisible(not on)
        self.modes.setVisible(not on)
        self.mode_button.setVisible(on)
        self.running.setVisible(not on)
        self.next.setVisible(not on and bool(self._target))
        icons.wear(self.fold, "panel-left-open" if on else "panel-left-close", "MUTED", size=17)
        self.fold.setToolTip("옆 목록 펴기 (Ctrl+\\)" if on else "옆 목록 접기 (Ctrl+\\)")
        lay = self.head.layout()
        lay.setStretch(2, 0 if on else 1)
        lay.setStretch(3, 1 if on else 0)
        lay.setSpacing(0 if on else 9)
        lay.setAlignment(self.fold, Qt.AlignmentFlag.AlignHCenter if on else Qt.AlignmentFlag.AlignRight)

    def show_mode(self, mode: str) -> None:
        self.modes.buttons[[m[0] for m in MODES].index(mode)].setChecked(True)

    def _mode_menu(self) -> None:
        m = QMenu(self)
        m.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        for key, icon, name in MODES:
            a = m.addAction(icons.icon(icon, "MUTED"), name, lambda k=key: self.mode_picked.emit(k))
            a.setCheckable(True)
            a.setChecked(key == theme.mode())
        m.popup(self.mode_button.mapToGlobal(self.mode_button.rect().topRight()))

    def show_jobs(self, jobs: list[str], done: float | None) -> None:
        text = "진행 중: " + ", ".join(jobs) if jobs else ""
        self.running.setText(text)
        self.job.setToolTip(text)
        self.job.setVisible(bool(jobs))
        self.bar.setRange(0, 1000 if done is not None else 0)
        if done is not None:
            self.bar.setValue(round(done * 1000))

    def show_flow(self, flow: Flow) -> None:
        self.nav.flow = flow
        now, at = flow.next, self.nav.currentItem()
        self._target = now.target if now else ""
        if now:
            self.next_title.setText(f"다음 할 일: {now.page}")
            self.next_why.setText(now.hint)
            self.next_button.setText(f"{now.target} 열기")
            self.next_button.setVisible(at is None or at.text() != now.target)
        self.next.setVisible(bool(now) and not self.nav.small)
        self.nav.viewport().update()

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.StyleChange:
            self.nav.viewport().update()
        return super().event(e)

"""글쇠 표시와 단축키 안내."""

from __future__ import annotations

from collections.abc import Iterable

from owc_core.ui import theme
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QGridLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QStyle, QStyleOptionButton, QStylePainter, QWidget

from .common import Dialog, button, column, label, row

Keys = list[tuple[str, list[tuple[str, str]]]]
"""(묶음 이름, [(글쇠, 하는 일)]). 글쇠가 여럿이면 빈칸으로 나눈다."""


class Keycap(QLabel):
    """글쇠 하나."""

    def __init__(self, text: str):
        super().__init__(text)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setProperty("role", "key")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)


def caps(keys: str) -> list[QLabel]:
    """빈칸으로 나눈 글쇠들. ~는 "부터 까지"라는 뜻이라 글쇠로 그리지 않는다."""
    return [label("~", "small") if k == "~" else Keycap(k) for k in keys.split()]


class KeyButton(QPushButton):
    """오른쪽에 글쇠가 그려진 단추."""

    def __init__(self, text: str, key: str):
        super().__init__(text)
        self.key = key
        self.setAccessibleDescription(f"단축키 {key}")

    def _wide(self) -> float:
        return QFontMetricsF(theme.font(11, 500)).horizontalAdvance(self.key) + 11

    def sizeHint(self) -> QSize:  # noqa: N802
        s = super().sizeHint()
        return QSize(s.width() + round(self._wide()) + 5, s.height())

    minimumSizeHint = sizeHint

    def paintEvent(self, _e) -> None:  # noqa: N802
        p, o = QStylePainter(self), QStyleOptionButton()
        self.initStyleOption(o)
        C = QStyle.ControlElement
        p.drawControl(C.CE_PushButtonBevel, o)
        wide = self._wide()
        o.rect = self.rect().adjusted(0, 0, -round(wide) - 5, 0)
        p.drawControl(C.CE_PushButtonLabel, o)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cap = QRectF(self.width() - wide - 10, (self.height() - 18) / 2, wide, 18)
        ink = QColor(theme.ON_ACCENT if self.property("role") == "primary" and self.isEnabled() else theme.MUTED if self.isEnabled() else theme.FAINT)
        line, fill = QColor(ink), QColor(ink)
        line.setAlphaF(0.38)
        fill.setAlphaF(0.10)
        p.setPen(QPen(line, 1))
        p.setBrush(fill)
        p.drawRoundedRect(cap.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
        p.setFont(theme.font(11, 500))
        p.setPen(ink)
        p.drawText(cap, int(Qt.AlignmentFlag.AlignCenter), self.key)


class KeyBar(QWidget):
    """화면 아래의 짧은 단축키 안내. 자주 쓰는 것만 보여주고 나머지는 안내 창에 둔다. 자리가 모자라면 뒤에서부터 숨긴다."""

    def __init__(self, items: Iterable[tuple[str, str]], more):
        super().__init__()
        self.hints: list[QWidget] = []
        for keys, text in items:
            w = QWidget()
            w.setLayout(row(*caps(keys), label(text, "small"), spacing=4))
            self.hints.append(w)
        self.more = button("모든 단축키", more, "ghost", keep_focus=True, key="F1")
        lay = row(*self.hints, 1, self.more, spacing=16)
        self.setLayout(lay)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.more.sizeHint().width(), self.more.sizeHint().height())

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        room = self.width() - self.more.sizeHint().width() - 16
        for w in self.hints:
            room -= w.sizeHint().width() + 16
            w.setVisible(room >= 0)


class KeySheet(Dialog):
    """이 화면에서 쓸 수 있는 단축키를 모두 보여준다."""

    def __init__(self, parent: QWidget | None, name: str, groups: Keys):
        super().__init__(parent, f"{name} 단축키", 720 if len(groups) > 1 else 440)
        sides = [QWidget(), QWidget()]
        # 두 단의 길이가 비슷해지게 나눈다
        parts: list[list] = [[], []]
        for g in groups:
            parts[0 if sum(len(x[1]) + 2 for x in parts[0]) <= sum(len(x[1]) + 2 for x in parts[1]) else 1].append(g)
        for side, part in zip(sides, parts):
            grid = QGridLayout(side)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(14)
            grid.setVerticalSpacing(7)
            grid.setColumnStretch(1, 1)
            n = 0
            for title, rows in part:
                head = label(title, "title")
                head.setContentsMargins(0, 10 if n else 0, 0, 2)
                grid.addWidget(head, n, 0, 1, 2)
                for k, (keys, text) in enumerate(rows, n + 1):
                    grid.addLayout(row(*caps(keys), 1, spacing=4), k, 0)
                    grid.addWidget(label(text), k, 1)
                n += len(rows) + 1
            grid.setRowStretch(n, 1)
            side.setVisible(bool(part))
        body = QWidget()
        body.setLayout(row(*sides, spacing=32))
        body.layout().setStretch(0, 1)
        body.layout().setStretch(1, 1)
        area = QScrollArea(widgetResizable=True)
        area.setWidget(body)
        area.setMinimumHeight(min(body.sizeHint().height() + 6, 520))
        shut = button("닫기", self.accept)
        shut.setDefault(True)
        self.fill(label(f"{name} 단축키", "lead"), area, row(1, shut), spacing=14)


def show_keys(parent: QWidget, name: str, groups: Keys) -> None:
    KeySheet(parent, name, groups).exec()


__all__ = ["KeyBar", "KeyButton", "KeySheet", "Keycap", "Keys", "caps", "column", "show_keys"]

"""받아쓰기와 해설 검수 화면이 함께 쓰는 작은 부품."""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Iterable
from functools import lru_cache

from owc_core.ui import theme
from PySide6.QtCore import QEvent, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QShortcut, QSyntaxHighlighter, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QComboBox, QPlainTextEdit, QPushButton, QStyle, QWidget

from ..speech.align import Piece, compare
from ..store import VideoItem
from . import common

HANGUL = dict(zip("QWERTYUIOPASDFGHJKLZXCVBNM", "ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔㅁㄴㅇㄹㅎㅗㅓㅏㅣㅋㅌㅊㅍㅠㅜㅡ"))
pieces = lru_cache(maxsize=4096)(lambda a, b: tuple(compare(a, b)))


def bind(w: QWidget, keys: str, fn: Callable[[], None]) -> QShortcut:
    """화면 안에서만 듣는 단축키. 여러 개면 빈칸으로 나눈다. 한글 상태에서도 글자 키가 듣게 한다."""
    names = keys.split()
    s = QShortcut(w)
    s.setKeys([QKeySequence(k) for k in names] + [QKeySequence(HANGUL[k]) for k in names if k in HANGUL])
    s.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
    s.activated.connect(fn)
    return s


def button(text: str, fn: Callable[[], None], tip: str = "", role: str = "", check: bool = False, icon: str = "", key: str = "") -> QPushButton:
    """누른 뒤에도 키보드가 화면이나 글 칸에 그대로 남는 단추."""
    return common.button(text, fn, role, tip, icon=icon, key=key, keep_focus=True, check=check)


class Marker(QSyntaxHighlighter):
    """눈여겨볼 낱말에 색을 입힌다."""

    def __init__(self, edit: QPlainTextEdit):
        super().__init__(edit.document())
        self.words: dict[str, str] = {}

    def show(self, words: dict[str, str]) -> None:
        if words != self.words:
            self.words = words
            self.rehighlight()

    def highlightBlock(self, text: str) -> None:  # noqa: N802
        for w, color in self.words.items():
            f = QTextCharFormat()
            f.setForeground(QColor(color))
            f.setUnderlineStyle(QTextCharFormat.UnderlineStyle.DotLine)
            for m in re.finditer(rf"(?<!\S){re.escape(w)}(?!\S)", text) if w else ():
                self.setFormat(m.start(), m.end() - m.start(), f)


class LineEditor(QPlainTextEdit):
    """한 문단만 쓰는 글 칸. 줄바꿈 대신 Enter로 다음 일을 한다."""

    entered = Signal()
    escaped = Signal()
    moved = Signal(int)
    """맨 윗줄에서 위로(-1), 맨 아랫줄에서 아래로(+1) 갔을 때."""

    def __init__(self, hint: str = ""):
        super().__init__()
        self.setPlaceholderText(hint)
        self.setTabChangesFocus(True)
        self.setAccessibleName("문장")
        self.setProperty("role", "sentence")
        self.marker = Marker(self)
        self.give = {QKeySequence("Ctrl+Delete")}
        """글 칸이 쓰지 않고 화면에 넘기는 단축키."""

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ShortcutOverride:
            nothing = e.matches(QKeySequence.StandardKey.Undo) and not self.document().isUndoAvailable()
            if nothing or QKeySequence(e.keyCombination()) in self.give:
                e.ignore()  # 되돌릴 글자가 없으면 화면의 되돌리기로 이어진다
                return False
            if e.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down) and e.modifiers() in (Qt.KeyboardModifier.NoModifier,
                    Qt.KeyboardModifier.KeypadModifier):
                e.accept()  # 글 칸에서는 커서가 먼저 움직인다
                return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:  # noqa: N802
        plain = e.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier)
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if plain:
                self.entered.emit()
            return
        if e.key() == Qt.Key.Key_Escape:
            self.escaped.emit()
            return
        if plain and e.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            up = e.key() == Qt.Key.Key_Up
            before = self.textCursor().position()
            c = self.textCursor()
            if not c.movePosition(QTextCursor.MoveOperation.Up if up else QTextCursor.MoveOperation.Down) or c.position() == before:
                self.moved.emit(-1 if up else 1)
                return
        super().keyPressEvent(e)

    def insertFromMimeData(self, source) -> None:  # noqa: N802
        self.insertPlainText(re.sub(r"\s+", " ", source.text()))

    def load(self, text: str) -> None:
        """글을 바꾸고 커서를 끝에 둔다. 바뀌었다는 신호는 보내지 않는다."""
        self.blockSignals(True)
        self.setPlainText(text)
        self.blockSignals(False)
        self.moveCursor(QTextCursor.MoveOperation.End)

    def text(self) -> str:
        return self.toPlainText()


def fill_videos(box: QComboBox, videos: Iterable[VideoItem], now: str | None, every: str = "") -> None:
    """영상 목록을 다시 채우고 now를 고른다. every가 있으면 맨 위에 '모든 영상'을 넣는다."""
    box.blockSignals(True)
    box.clear()
    if every:
        box.addItem(every, None)
    for v in videos:
        box.addItem(v.title, v.id)
    box.setCurrentIndex(max(box.findData(now), 0) if box.count() else -1)
    box.blockSignals(False)


def combo(name: str, width: int = 0) -> QComboBox:
    c = common.Combo(accessibleName=name, toolTip=name)
    c.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
    if width:
        c.setMinimumWidth(width)
    return c


def diff_html(mine: str, other: str) -> str:
    """other의 글. mine과 다른 낱말은 밝게, mine에만 있는 말은 (없음)으로 보여준다."""
    out = []
    for p in pieces(mine, other):
        text = html.escape(p.b) if p.b else "(없음)"
        if p.matters:
            out.append(f'<span style="color:{theme.WARN}">{text}</span>')
        elif p.b:
            out.append(text)
    return " ".join(out)


def row_back(p: QPainter, o) -> None:
    """목록 한 줄의 바탕. 고른 줄과 마우스를 올린 줄만 칠한다."""
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    S = QStyle.StateFlag
    if o.state & (S.State_Selected | S.State_MouseOver):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.SELECTED if o.state & S.State_Selected else theme.HOVER))
        p.drawRoundedRect(QRectF(o.rect).adjusted(0, 1, 0, -1), 6, 6)


def draw_words(p: QPainter, r: QRect, words: Iterable[tuple[str, str]]) -> None:
    """색이 다른 낱말들을 한 줄에 그리고, 넘치면 …로 자른다."""
    fm, x = p.fontMetrics(), r.left()
    for text, color in words:
        if x >= r.right():
            return
        p.setPen(QColor(color))
        p.drawText(QRect(x, r.top(), r.right() - x, r.height()), Qt.AlignmentFlag.AlignVCenter,
            fm.elidedText(text, Qt.TextElideMode.ElideRight, r.right() - x))
        x += fm.horizontalAdvance(text + " ")


def marked(ps: Iterable[Piece], side: str, plain: str) -> list[tuple[str, str]]:
    return [(s, theme.WARN if p.matters else plain) for p in ps if (s := getattr(p, side))]

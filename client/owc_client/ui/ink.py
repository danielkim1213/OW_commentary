"""직접 그리는 화면(상황판, 코칭 카드, 영상 카드)의 글자 도우미.

재생 중에 계속 그리므로 글꼴과 글자 너비를 매번 다시 구하지 않고 기억해 둔다. 색은 기억하지 않는다. 라이트와 다크가 바뀌기 때문이다.
"""

from __future__ import annotations

from functools import lru_cache

from owc_core.ui import theme
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter

Style = tuple[int, int]
"""(화소 크기, 굵기)"""


def style(px: float, bold: bool | int = False) -> Style:
    """bold는 참이면 굵게(700), 숫자면 그 굵기."""
    return max(round(px), 9), (700 if bold else 400) if isinstance(bold, bool) else bold


def font(s: Style) -> QFont:
    return theme.font(*s)


@lru_cache(maxsize=64)
def _metrics(s: Style, _family: str) -> QFontMetricsF:
    return QFontMetricsF(font(s))


def metrics(s: Style) -> QFontMetricsF:
    return _metrics(s, theme.FAMILY)


@lru_cache(maxsize=4096)
def fit(text: str, s: Style, room: int) -> tuple[str, float]:
    """자리에 맞게 끝을 줄인 글과 그 너비."""
    m = metrics(s)
    short = m.elidedText(text, Qt.TextElideMode.ElideRight, room)
    return short, m.horizontalAdvance(short)


def width(text: str, s: Style) -> float:
    return fit(text, s, 10000)[1]


def put(p: QPainter, r: QRectF, side: str, text: str, color: str, s: Style) -> float:
    """한 줄을 r의 왼쪽(l), 가운데(c), 오른쪽(r)에 쓰고 실제로 쓴 너비를 돌려준다. 세로는 늘 가운데다."""
    # 너비를 딱 맞게 잡았을 때 소수점 때문에 …로 줄지 않게 조금 여유를 둔다
    short, w = fit(text, s, max(int(r.width() + 0.99), 0))
    if not short:
        return 0.0
    m = metrics(s)
    x = r.left() if side == "l" else r.right() - w if side == "r" else r.center().x() - w / 2
    p.setFont(font(s))
    p.setPen(QColor(color))
    p.drawText(QPointF(x, r.center().y() + (m.ascent() - m.descent()) / 2), short)
    return w


def pill(p: QPainter, x: float, y: float, h: float, text: str, s: Style, fill: str, ink: str, right: bool = True) -> float:
    """둥근 표시. right면 x가 오른쪽 끝, 아니면 왼쪽 끝이다. 반대쪽 끝을 돌려준다."""
    w = width(text, s) + h * 0.8
    r = QRectF(x - w if right else x, y, w, h)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(fill))
    p.drawRoundedRect(r, h / 2, h / 2)
    put(p, r, "c", text, ink, s)
    return r.left() if right else r.right()


WRAP = Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap


@lru_cache(maxsize=1024)
def tall(text: str, s: Style, room: int) -> float:
    """여러 줄로 쓸 때의 높이."""
    return metrics(s).boundingRect(QRectF(0, 0, room, 100000), int(WRAP), text).height() if text else 0.0


@lru_cache(maxsize=512)
def lines(text: str, s: Style, room: int, most: int = 2) -> tuple[str, ...]:
    """most줄까지만 나누고 마지막 줄은 …로 줄인다. 파일 이름처럼 띄어쓰기가 없는 글도 글자에서 나눈다."""
    m, out = metrics(s), []
    while text and len(out) < most - 1 and m.horizontalAdvance(text) > room:
        n = next((i for i in range(1, len(text) + 1) if m.horizontalAdvance(text[:i]) > room), len(text) + 1) - 1
        cut = max(text.rfind(" ", 0, n + 1), text.rfind("_", 0, n) + 1, text.rfind("-", 0, n) + 1)
        n = cut if cut > n * 0.6 else max(n, 1)
        out.append(text[:n].rstrip())
        text = text[n:].lstrip()
    return (*out, m.elidedText(text, Qt.TextElideMode.ElideRight, room)) if text else tuple(out)

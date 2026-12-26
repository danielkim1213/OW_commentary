"""체력바 그리기. 두 프로그램의 상황판이 함께 쓴다."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath

from . import theme

KINDS = (("방어구", "ARMOR"), ("보호막", "SHIELD"), ("추가 체력", "OVER"))
"""왼쪽부터의 순서. 기본 체력은 이 앞에 온다."""


def draw_health(p: QPainter, r: QRectF, hp: float, pools: tuple[float, float, float], color: str, track: str) -> None:
    """r에 체력바를 그린다. hp와 (방어구, 보호막, 추가 체력)은 바 전체를 1로 센 값이고, color는 기본 체력의 색이다."""
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(track))
    round_ = r.height() / 2
    p.drawRoundedRect(r, round_, round_)
    if hp <= 0:
        return
    shape = QPainterPath()
    shape.addRoundedRect(QRectF(r.left(), r.top(), max(r.width() * min(hp, 1.0), r.height()), r.height()), round_, round_)
    p.save()
    p.setClipPath(shape, Qt.ClipOperation.IntersectClip)
    p.fillRect(r, QColor(color))
    right = r.left() + r.width() * min(hp, 1.0)
    for part, (_, name) in zip(reversed(pools), reversed(KINDS)):
        if part > 0:
            wide = r.width() * part
            p.fillRect(QRectF(right - wide, r.top(), wide, r.height()), QColor(getattr(theme, name)))
            right -= wide
    p.restore()


def health_kinds(pools: tuple[float, float, float], hp_max: int | None) -> str:
    """'방어구 50, 추가 체력 40'처럼 있는 것만 적는다. 최대 체력을 모르면 %로 적는다."""
    amount = (lambda x: f"{round(x * hp_max / 5) * 5}") if hp_max else (lambda x: f"{x:.0%}")
    return ", ".join(f"{ko} {amount(x)}" for x, (ko, _) in zip(pools, KINDS) if x > 0)

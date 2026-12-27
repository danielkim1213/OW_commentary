"""거점을 차지하는 경기(쟁탈, 플래시포인트)의 가운데 점수판 읽기.

[점수][점령률] ◇ [점령률][점수] 모양의 줄이 있고, 거점을 차지한 팀의 칸은 팀 색으로 채워진다.
남은 시간이나 추가 시간이 함께 나오면 줄이 아래로 내려가므로 칸 테두리로 높이를 먼저 찾는다.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from ..schema import Side
from .digits import read_digit
from .layout import HudFit

SCORE_L, PCT_L, PCT_R, SCORE_R = (747, 50), (803, 98), (1018, 98), (1122, 50)
"""기준 화면에서 칸의 왼쪽 끝과 너비."""
TIMER = (1072, 33, 72, 36)
"""줄이 한 칸 내려갔을 때 그 위에 나오는 남은 시간."""
ROW_H = 50
TOP, BOTTOM = 38, 172
EDGE_MIN = 6.0
TIMER_Y, OVERTIME_Y = 80, 98
"""줄의 높이. 위에 남은 시간이 나오면 한 칸, 추가 시간 글자가 나오면 더 많이 내려간다."""


@dataclass(frozen=True)
class ControlRead:
    pct: tuple[int | None, int | None]
    score: tuple[int | None, int | None]
    owner: Side | None
    """지금 거점을 차지한 팀."""
    y: int
    """줄의 위쪽 끝 (기준 화면)."""
    opens_in: float | None = None
    """다음 거점이 열릴 때까지 남은 시간(초)."""

    @property
    def overtime(self) -> bool:
        return self.y >= OVERTIME_Y


def read_control(frame: np.ndarray, fit: HudFit, ocr, blue: Side = Side.LEFT) -> ControlRead | None:
    """점수판이 없거나 읽지 못하면 None. blue는 파란 팀이 있는 쪽이다."""
    g = fit.center
    x0, x1 = SCORE_L[0] - 4, SCORE_R[0] + SCORE_R[1] + 4
    if not fit.holds(g, (x0, TOP, x1 - x0, 60)):
        return None
    strip = fit.crop(frame, g, (x0, TOP, x1 - x0, BOTTOM - TOP))
    y = _row(strip, x0)
    if y is None:
        return None

    def cell(b: tuple[int, int]) -> np.ndarray:
        return fit.crop(frame, g, (b[0] + 5, TOP + y + 8, b[1] - 10, ROW_H - 16), 2)

    cells = [cell(b) for b in (SCORE_L, PCT_L, PCT_R, SCORE_R)]
    pct = tuple(parse_percent(_text(ocr, c)) for c in cells[1:3])
    if pct == (None, None):
        return None
    left, right = ("blue", "red") if blue is Side.LEFT else ("red", "blue")
    score = (read_digit(cells[0], left == "blue"), read_digit(cells[3], right == "blue"))
    a, b = _fill(cells[1]) == left, _fill(cells[2]) == right
    owner = Side.LEFT if a and not b else Side.RIGHT if b and not a else None
    y += TOP
    opens = None
    if TIMER_Y <= y < OVERTIME_Y and fit.holds(g, TIMER):
        opens = parse_timer(_text(ocr, fit.crop(frame, g, TIMER, 2)))
    return ControlRead(pct, score, owner, y, opens)


def _row(strip: np.ndarray, x0: int) -> int | None:
    """네 칸의 위아래 테두리가 함께 나타나는 높이."""
    f = strip.astype(np.float32)
    dy = np.abs(np.stack([(f[1:, a - x0 + 8 : a - x0 + w - 8] - f[:-1, a - x0 + 8 : a - x0 + w - 8]).mean(axis=1) for a, w in (SCORE_L, PCT_L, PCT_R, SCORE_R)]))
    edge = np.minimum(dy.max(axis=2), 40.0).mean(axis=0)
    wide = np.maximum(np.maximum(edge[:-2], edge[1:-1]), edge[2:])
    n = wide.size - ROW_H
    total = np.minimum(wide[:n], wide[ROW_H : ROW_H + n])
    k = int(np.argmax(total))
    return k + 2 if total[k] >= EDGE_MIN else None


def _fill(cell: np.ndarray) -> str | None:
    """칸 바탕이 팀 색으로 채워졌는지."""
    b, g, r = np.median(cell.reshape(-1, 3), axis=0)
    if b >= 130 and b - r >= 50:
        return "blue"
    if r >= 130 and r - b >= 50 and r - g >= 60:
        return "red"
    return None


def _text(ocr, cell: np.ndarray) -> str:
    """숫자 하나만 있으면 OCR이 자주 놓친다. 같은 그림을 세 번 이어 붙이면 잘 읽는다."""
    # 채워진 칸은 흰 글자라 가장 어두운 채널에서, 어두운 칸은 팀 색 글자라 가장 밝은 채널에서 뚜렷하다
    c = cell.min(axis=2) if _fill(cell) else cell.max(axis=2)
    c = cv2.resize(c.astype(np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(c, 40), np.percentile(c, 99.3)
    if hi - lo < 30:
        return ""
    out = 255 - (np.clip((c - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    ink = np.flatnonzero((out < 110).sum(axis=0) >= 2)
    if ink.size == 0:
        return ""
    out = out[:, max(ink[0] - 10, 0) : ink[-1] + 10]
    gap = np.full((out.shape[0], 26), 255, np.uint8)
    return ocr.text(cv2.copyMakeBorder(np.hstack([out, gap] * 3), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255))


def parse_percent(raw: str) -> int | None:
    """'19% 19% 19%' → 19. OCR은 %를 '0/0'이나 '0/心'처럼 읽을 때가 많다."""
    s = raw.translate(str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": " "}))
    found = Counter()
    for m in re.finditer(r"(?<!\d)(\d{1,3}?)(?:%|0/\S|9/0)", re.sub(r"\s+(?=%|0/)", "", s)):
        if int(m.group(1)) <= 100 and m.group(1) == str(int(m.group(1))):
            found[int(m.group(1))] += 1
    if not found:
        return None
    best, n = found.most_common(1)[0]
    return best if n >= 2 or sum(found.values()) == 1 else None


def parse_timer(raw: str) -> float | None:
    """'0:16 0:16 0:16' → 16, '6.6 6.6 6.6' → 6.6. 10초 아래로 내려가면 소수점까지 나온다."""
    s = raw.replace("O", "0").replace("o", "0")
    found = Counter(float(int(a) * 60 + int(b)) for a, b in re.findall(r"(?<!\d)(\d)\s?[:•;]\s?([0-5]\d)(?!\d)", s))
    found += Counter(float(f"{a}.{b}") for a, b in re.findall(r"(?<![\d:])(\d)\s?[.,]\s?(\d)(?!\d)", s))
    if not found:
        return None
    v, n = found.most_common(1)[0]
    return v if n >= 2 or sum(found.values()) == 1 else None

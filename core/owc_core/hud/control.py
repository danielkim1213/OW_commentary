"""거점을 차지하는 경기(쟁탈, 플래시포인트)의 가운데 점수판 읽기.

[점수][점령률] ◇ [점령률][점수] 모양의 줄이 있고, 거점을 차지한 팀의 칸은 팀 색으로 채워진다.
남은 시간이나 추가 시간이 함께 나오면 줄이 아래로 내려가므로 칸 테두리로 높이를 먼저 찾는다.
쟁탈의 점수판은 플래시포인트보다 폭이 좁고 조금 낮다. 점수 숫자가 어느 쪽 자리에 있는지로 가린다.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from ..schema import Side
from .digits import digit_scores, pick_digit
from .layout import HudFit
from .tint import whiten

SCORE_L, PCT_L, PCT_R, SCORE_R = (747, 50), (803, 98), (1018, 98), (1122, 50)
"""플래시포인트: 기준 화면에서 칸의 왼쪽 끝과 너비."""
NARROW = ((768, 48), (821, 90), (1009, 90), (1104, 48))
"""쟁탈의 칸."""
TIMERS = ((1040, 33, 66, 36), (1072, 33, 72, 36), (1054, 33, 68, 36), (1018, 33, 66, 36))
"""줄이 한 칸 내려갔을 때 그 위에 나오는 남은 시간. 문구의 길이에 따라 자리가 다르다. 흔한 자리부터 보고, 앞자리가 잘린 것은 버린다."""
ROW_H = 50
TOP, BOTTOM = 38, 172
EDGE_MIN = 6.0
TIMER_Y = 80
OVERTIME_Y, NARROW_OVERTIME_Y = 98, 107
"""줄의 높이. 위에 남은 시간이 나오면 한 칸, 추가 시간 글자가 나오면 더 많이 내려간다. 쟁탈은 처음부터 더 낮다."""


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
    narrow: bool = False
    """쟁탈의 점수판인지."""

    @property
    def overtime(self) -> bool:
        return self.opens_in is None and self.y >= (NARROW_OVERTIME_Y if self.narrow else OVERTIME_Y)


def read_control(frame: np.ndarray, fit: HudFit, ocr, blue: Side = Side.LEFT) -> ControlRead | None:
    """점수판이 없거나 읽지 못하면 None. blue는 파란 팀이 있는 쪽이다."""
    g = fit.center
    x0, x1 = SCORE_L[0] - 4, SCORE_R[0] + SCORE_R[1] + 4
    if not fit.holds(g, (x0, TOP, x1 - x0, 60)):
        return None
    strip = fit.crop(frame, g, (x0, TOP, x1 - x0, BOTTOM - TOP))
    colors = ("blue", "red") if blue is Side.LEFT else ("red", "blue")
    best = None
    for narrow, boxes in ((False, (SCORE_L, PCT_L, PCT_R, SCORE_R)), (True, NARROW)):
        y = _row(strip, x0, boxes)
        if y is None:
            continue
        cells = [fit.crop(frame, g, (x + 5, TOP + y + 8, w - 10, ROW_H - 16), 2) for x, w in boxes]
        marks = [digit_scores(cells[k], color == "blue") for k, color in zip((0, 3), colors)]
        fits = sum(max(m) for m in marks)
        if best is None or fits > best[0]:
            best = fits, narrow, y + TOP, cells, marks
    if best is None:
        return None
    _, narrow, y, cells, marks = best
    score = tuple(pick_digit(m) for m in marks)
    # 점수가 하나도 안 보이면 점수판이 아니거나 가려진 것이다. 글자 읽기는 느리므로 여기서 그만둔다
    if score == (None, None):
        return None
    pct = tuple(parse_percent(_text(ocr, c)) for c in cells[1:3])
    # 작은 0%는 못 읽을 때가 많다. 두 점수가 제자리에 있으면 점수판이 맞다
    if pct == (None, None) and None in score:
        return None
    # 대회에 따라 파랑과 빨강이 아닌 색을 쓴다. 그때는 점수 칸까지 같은 색으로 채워져 있어야 믿는다
    f = [_fill(c) for c in cells]
    a, b = f[1] == colors[0] or f[1] and f[1] == f[0], f[2] == colors[1] or f[2] and f[2] == f[3]
    owner = Side.LEFT if a and not b else Side.RIGHT if b and not a else None
    opens = None
    if owner is None and TIMER_Y <= y < NARROW_OVERTIME_Y:
        for box in TIMERS:
            if fit.holds(g, box) and (opens := parse_timer(_text(ocr, fit.crop(frame, g, box, 2)))) is not None:
                break
    return ControlRead(pct, score, owner, y, opens, narrow)


def _row(strip: np.ndarray, x0: int, boxes: tuple[tuple[int, int], ...]) -> int | None:
    """네 칸의 위아래 테두리가 함께 나타나는 높이."""
    f = strip.astype(np.float32)
    dy = np.abs(np.stack([(f[1:, a - x0 + 8 : a - x0 + w - 8] - f[:-1, a - x0 + 8 : a - x0 + w - 8]).mean(axis=1) for a, w in boxes]))
    edge = np.minimum(dy.max(axis=2), 40.0).mean(axis=0)
    wide = np.maximum(np.maximum(edge[:-2], edge[1:-1]), edge[2:])
    n = wide.size - ROW_H
    total = np.minimum(wide[:n], wide[ROW_H : ROW_H + n])
    k = int(np.argmax(total))
    return k + 2 if total[k] >= EDGE_MIN else None


FUSE = (882, 70, 14, 20)
"""추가 시간의 도화선이 끝까지 남아 있는 왼쪽 끝. 화물을 미는 경기에서도 같은 자리에 나온다. 높이는 영상마다 몇 화소씩 다르다."""


def burning(frame: np.ndarray, fit: HudFit) -> bool:
    """추가 시간의 도화선이 타고 있는지."""
    if not fit.holds(fit.center, FUSE):
        return False
    b, g, r = np.median(fit.crop(frame, fit.center, FUSE, 2), axis=1).T
    on = (r >= 190) & (g >= 110) & (g <= 215) & (b <= 110)
    # 도화선은 가는 줄이다. 배경이 통째로 주황색이면 아니다
    return 4 <= int(on.sum()) <= on.size // 2


def _fill(cell: np.ndarray) -> str | None:
    """칸 바탕이 팀 색으로 채워졌는지."""
    b, g, r = np.median(cell.reshape(-1, 3), axis=0)
    if b >= 130 and b - r >= 50:
        return "blue"
    if r >= 130 and r - b >= 50 and r - g >= 60:
        return "red"
    return "white" if min(b, g, r) >= 165 else None


def _text(ocr, cell: np.ndarray) -> str:
    """숫자 하나만 있으면 OCR이 자주 놓친다. 같은 그림을 세 번 이어 붙이면 잘 읽는다."""
    # 채워진 칸은 흰 글자라 가장 어두운 채널에서, 어두운 칸은 팀 색 글자라 가장 밝은 채널에서 뚜렷하다
    fill = _fill(cell)
    turned = whiten(cell) if fill else None
    c = turned.min(axis=2) if turned is not None else cell.min(axis=2) if fill else cell.max(axis=2)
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
    found += Counter(float(f"{a}.{b}") for a, b in re.findall(r"(?<![\d:.,•])(\d)[.,•](\d)(?!\d)", s))
    # '.2 .2 .2'는 앞자리가 칸 밖으로 잘린 것이다. 이어 붙인 옆 칸의 숫자와 합치면 '2.2'로 잘못 읽는다
    if not found or re.search(r"(?:^|\s)[.,•]\d", s):
        return None
    v, n = found.most_common(1)[0]
    return v if n >= 2 or sum(found.values()) == 1 else None

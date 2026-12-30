"""점수판의 한 자리 숫자 읽기.

숫자 하나만 있으면 Windows OCR은 대부분 놓치거나 1을 0으로 읽는다. 크기와 자리가 정해져 있으므로
글꼴과 비슷하게 직접 그린 본과 견주는 편이 훨씬 정확하다. 플래시포인트와 쟁탈의 점수는 0부터 3까지다.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .tint import whiten

SCORE_MIN, LEAD_MIN = 0.60, 0.04
"""실제 화면에서 맞게 읽은 숫자는 99%가 0.73을 넘었고, 숫자가 없는 칸은 0.56을 넘지 못했다."""
_W, _H = 44, 48


@lru_cache(maxsize=1)
def _shapes() -> list[np.ndarray]:
    """0, 1, 2, 3의 본. 숫자 높이가 36화소인 크기로 그린다."""
    k = 8
    out = []
    for d in range(4):
        m = np.zeros((_H * k, _W * k), np.uint8)
        cx, top, thick = _W * k // 2, 6 * k, int(7.5 * k)

        def at(x: float, y: float) -> tuple[int, int]:
            return int(cx + x * k), int(top + y * k)

        if d == 0:
            cv2.ellipse(m, at(0, 18), (int(11.2 * k), int(14.6 * k)), 0, 0, 360, 255, thick)
        elif d == 1:
            cv2.rectangle(m, at(-1, 0), at(6, 36), 255, -1)
            cv2.rectangle(m, at(-7, 0), at(2, 7), 255, -1)
        elif d == 2:
            cv2.ellipse(m, at(0, 11), (int(8.6 * k), int(7.6 * k)), 0, 170, 395, 255, thick)
            cv2.line(m, at(7.2, 15.5), at(-7, 32), 255, thick)
            cv2.rectangle(m, at(-13, 29.5), at(13, 36), 255, -1)
        else:
            cv2.ellipse(m, at(-1, 9.6), (int(8 * k), int(6.4 * k)), 0, 190, 430, 255, thick)
            cv2.ellipse(m, at(-1, 25), (int(9 * k), int(7.6 * k)), 0, -70, 165, 255, thick)
        out.append(cv2.resize(cv2.GaussianBlur(m, (0, 0), k * 1.2), (_W, _H), interpolation=cv2.INTER_AREA).astype(np.float32))
    return out


def read_digit(cell: np.ndarray, blue: bool) -> int | None:
    """점수 칸(기준 크기의 2배, 숫자가 가운데)에 적힌 0~3. 뚜렷하지 않으면 None."""
    return pick_digit(digit_scores(cell, blue))


def pick_digit(scores: list[float]) -> int | None:
    order = np.argsort(scores)[::-1]
    return int(order[0]) if scores[order[0]] >= SCORE_MIN and scores[order[0]] - scores[order[1]] >= LEAD_MIN else None


def digit_scores(cell: np.ndarray, blue: bool) -> list[float]:
    """점수 칸이 0, 1, 2, 3과 각각 얼마나 닮았는지."""
    f = cv2.copyMakeBorder(cell, 4, 4, 4, 4, cv2.BORDER_REPLICATE).astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    # 거점을 차지한 팀의 칸은 흰 글자, 아닌 팀은 팀 색 글자다. 배경에 따라 잘 보이는 쪽이 다르다
    looks = [f.min(axis=2), f.max(axis=2), b - r if blue else r - (b + g) / 2]
    if (w := whiten(f)) is not None:
        looks.append(w.astype(np.float32).min(axis=2))
    dy, dx = (f.shape[0] - _H) // 2, (f.shape[1] - _W) // 2
    if min(dy, dx) < 0:
        return [0.0] * 4
    y0, x0 = max(dy - 6, 0), max(dx - 7, 0)
    return [
        max(float(cv2.matchTemplate(v[y0 : dy + _H + 6, x0 : dx + _W + 7], t, cv2.TM_CCOEFF_NORMED).max()) for v in looks)
        for t in _shapes()
    ]


@lru_cache(maxsize=1)
def _thin_shapes() -> list[np.ndarray]:
    """한국어 화면의 화물 점수판은 글꼴이 더 좁고 가늘다. 같은 크기로 그린다."""
    k = 8
    out = []
    for d in range(4):
        m = np.zeros((_H * k, _W * k), np.uint8)
        cx, top, thick = _W * k // 2, 5 * k, 6 * k

        def at(x: float, y: float) -> tuple[int, int]:
            return int(cx + x * k), int(top + y * k)

        if d == 0:
            cv2.ellipse(m, at(0, 6), (int(10.5 * k), int(6 * k)), 0, 180, 360, 255, thick)
            cv2.ellipse(m, at(0, 32), (int(10.5 * k), int(6 * k)), 0, 0, 180, 255, thick)
            for x in (-10.5, 10.5):
                cv2.line(m, at(x, 6), at(x, 32), 255, thick)
        elif d == 1:
            cv2.rectangle(m, at(0.5, 0), at(5.5, 38), 255, -1)
            cv2.line(m, at(2.5, 2.5), at(-5, 5.5), 255, thick)
        elif d == 2:
            cv2.ellipse(m, at(0, 11), (int(9 * k), int(8.5 * k)), 0, 180, 390, 255, thick)
            cv2.line(m, at(7.8, 15.5), at(-8.5, 35), 255, thick)
            cv2.rectangle(m, at(-11, 33), at(11.5, 38), 255, -1)
        else:
            cv2.ellipse(m, at(-1, 10.5), (int(9 * k), int(8 * k)), 0, 190, 430, 255, thick)
            cv2.ellipse(m, at(-1, 27), (int(10 * k), int(8.5 * k)), 0, -70, 170, 255, thick)
        out.append(cv2.resize(cv2.GaussianBlur(m, (0, 0), k * 1.2), (_W, _H), interpolation=cv2.INTER_AREA).astype(np.float32))
    return out


def unframe(img: np.ndarray) -> np.ndarray:
    """칸의 테두리를 바탕색으로 지운다. 위아래나 양옆 끝까지 이어진 밝은 줄이다. 그대로 두면 1로 읽힌다."""
    a = img.min(axis=2).astype(np.float32)
    base = float(np.median(a))
    fill = np.median(img.reshape(-1, 3), axis=0)
    out = img.copy()
    out[:, np.percentile(a, 10, axis=0) > base + 25] = fill
    out[np.percentile(a, 25, axis=1) > base + 25] = fill
    return out


WIDE_MIN, WIDE_LEAD = 0.75, 0.06
TURNED_MIN, TURNED_LEAD = 0.80, 0.10
"""색을 바꿔 읽은 것은 칸의 테두리가 1처럼 남을 수 있어 더 뚜렷해야 믿는다."""
WIDE = 10
"""화물 점수판은 가운데 문구의 길이에 따라 양옆으로 몇 화소씩 밀린다. 칸의 양옆으로 이만큼 더 넓게 찾는다 (기준 화소)."""


def find_digit(strip: np.ndarray) -> int | None:
    """점수 칸을 양옆으로 WIDE만큼 더 넓게 자른 것(기준 크기의 2배)에서 0~3을 찾는다. 글자는 팀에 상관없이 희다. 희지 않으면 바꿔서 본다."""
    got = _find(strip)
    if got is None:
        h, w = strip.shape[:2]
        cell = strip[:, 2 * WIDE : w - 2 * WIDE]
        turned = whiten(strip, np.median(cell.reshape(-1, 3), axis=0))
        got = _find(turned, TURNED_MIN, TURNED_LEAD) if turned is not None else None
    return got


def _find(strip: np.ndarray, least: float = WIDE_MIN, lead: float = WIDE_LEAD) -> int | None:
    a = unframe(strip).astype(np.float32).min(axis=2)
    best = [max(float(cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED).max()) for t in pair) for pair in zip(_shapes(), _thin_shapes())]
    order = np.argsort(best)[::-1]
    return int(order[0]) if best[order[0]] >= least and best[order[0]] - best[order[1]] >= lead else None

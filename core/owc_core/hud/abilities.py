"""지금 보고 있는 선수의 스킬 칸과 특전 읽기. 1인칭 화면 오른쪽 아래를 본다.

칸의 개수와 자리는 영웅의 무기 그림 너비에 따라 다르다. 영웅마다 손으로 재지 않고, 그 영웅을 보는 동안
흰 칸이 거듭 나타난 자리를 찾아 쓴다(find_columns).

칸의 모습
- 준비: 흰 바탕에 어두운 그림. 아래에 흰 밑줄이 있다.
- 대기: 9화소 내려앉은 회색 칸에 팀 색이 아래에서 차오르고, 가운데에 남은 초가 있다.
- 사용 중: 내려앉은 칸 전체가 팀 색이고 숫자가 없다.
- 막힘: 붉은 테두리와 빗금. 침묵이나 이동 불가처럼 지금 쓸 수 없다. 대기 중이면 숫자도 있다.
충전식 스킬은 칸 위 동그라미에 남은 횟수가 있다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .digits import _shapes

REF = (1920, 1080)
X0, X1 = 1232, 1892
SLOPE = 0.065
"""칸은 오른쪽으로 갈수록 조금씩 내려간다. 1화소마다 내려가는 정도."""
LINE = 905 - SLOPE * 1505
"""x=0에서 준비된 칸의 윗변 높이. 기준 화면에서 쟀다."""
ABOVE, BELOW = 46, 78
"""칸 윗변에서 위로는 충전 횟수, 아래로는 밑줄까지 자른다."""
W, H, DROP = 64, 64, 9
"""칸의 너비와 높이, 대기할 때 내려앉는 깊이."""
PERKS = ((1830, 891), (1762, 886))
"""특전 그림의 가운데. 보조 특전이 먼저다. 영웅마다 몇 화소씩 달라서 PERK_MOVE 안에서 흰 원을 찾아 맞춘다."""
PERK_R, PERK_MOVE = 34, (5, 7)
PERK_DISC = 22
"""특전 그림이 놓인 흰 원의 반지름."""
DYS = tuple(range(-4, 10))
"""칸마다 높이가 조금씩 다르다. 자리를 배울 때 살펴볼 범위."""


class TileState(str, Enum):
    READY = "ready"
    COOLING = "cooling"
    ACTIVE = "active"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class Cell:
    state: TileState | None = None
    """알아보지 못했으면 None."""
    fill: float | None = None
    """대기 중일 때 팀 색이 차오른 비율."""
    digits: np.ndarray | None = None
    """남은 초가 적힌 자리의 흰 정도 (DIGIT_H, DIGIT_W). 대기 중이거나 막혔을 때만 있다."""


DIGIT_W, DIGIT_H = 48, 44


def flatten(frame: np.ndarray, rect: tuple[int, int, int, int] | None = None) -> np.ndarray | None:
    """스킬 칸이 있는 띠를 잘라 기울기를 편다. 결과의 ABOVE 줄이 준비된 칸의 윗변이다.

    rect는 여백을 뺀 경기 화면의 자리 (x, y, 너비, 높이). 16:9가 아니면 칸의 자리를 확인하지 못해 None.
    """
    h, w = frame.shape[:2]
    rx, ry, rw, rh = rect or (0, 0, w, h)
    if abs(rw * REF[1] / max(rh * REF[0], 1) - 1) > 0.03:
        return None
    kx, ky = rw / REF[0], rh / REF[1]
    # 결과의 (u, v)는 기준 화면의 (X0+u, LINE-ABOVE + SLOPE*(X0+u) + v)
    m = np.float32([[kx, 0, rx + X0 * kx], [SLOPE * ky, ky, ry + (LINE - ABOVE + SLOPE * X0) * ky]])
    return cv2.warpAffine(frame, m, (X1 - X0, ABOVE + BELOW + 10), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _hsv(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(x.astype(np.int16) for x in cv2.split(cv2.cvtColor(a, cv2.COLOR_BGR2HSV)))


def _is_white(s: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (s < 60) & (v > 175)


def ready_scores(bar: np.ndarray) -> np.ndarray:
    """(높이 DYS, 왼쪽 변)마다 준비된 칸이 있을 만한 정도 0~1. 그림이 없는 테두리와 밑줄, 양옆 틈을 함께 본다."""
    _, s, v = _hsv(bar)
    white = _is_white(s, v).astype(np.float32)
    down = np.vstack([np.zeros((1, white.shape[1]), np.float32), np.cumsum(white, axis=0)])
    x = np.arange(0, bar.shape[1] - W - 6)
    out = np.zeros((len(DYS), len(x)), np.float32)
    for k, dy in enumerate(DYS):
        top = ABOVE + dy

        def col(a: int, b: int) -> np.ndarray:
            """a~b 줄의 세로 평균."""
            return (down[top + b] - down[top + a]) / (b - a)  # noqa: B023

        def run(c: np.ndarray, a: int, b: int) -> np.ndarray:
            """칸의 왼쪽 변에서 a~b 열의 평균."""
            t = np.r_[0, np.cumsum(c)]
            return (t[x + b] - t[x + a]) / (b - a)

        full = col(4, H - 5)
        # 밑줄은 두께가 2화소뿐이고 1화소쯤 어긋날 수 있다
        line = np.max([col(H + j, H + j + 2) for j in (4, 5, 6)], axis=0)
        inside = np.minimum(np.minimum(run(full, 2, 7), run(full, W - 6, W - 1)), np.minimum(run(col(1, 6), 3, W - 3), run(line, 4, W - 4)))
        left = np.where(x >= 6, run(np.r_[np.zeros(6), full], 0, 3), 0)
        outside = np.maximum(left, run(full, W + 3, W + 6))
        clear = (outside < 0.5) & (run(col(H, H + 3), 6, W - 6) < 0.7) & (run(col(-4, -1), 6, W - 6) < 0.7)
        out[k] = inside * clear
    return out


def find_columns(scores: np.ndarray, least: float = 0.02) -> list[tuple[int, int]]:
    """여러 화면의 ready_scores (화면 수, 높이, 자리)에서 칸들의 (왼쪽 변, 높이)를 찾는다. 왼쪽부터.

    배경이 우연히 하얀 화면이 섞여도 여러 장에 거듭 나온 자리만 남는다.
    """
    if not len(scores):
        return []
    hits = (scores > 0.8).mean(axis=0)
    left = cv2.blur(hits.astype(np.float32), (5, 3), borderType=cv2.BORDER_CONSTANT) * 15
    out: list[tuple[int, int]] = []
    while left.max() > least:
        k, i = np.unravel_index(int(left.argmax()), left.shape)
        a, b, c = max(i - 3, 0), i + 4, max(k - 2, 0)
        near = hits[c : k + 3, a:b] + 1e-9
        ys, xs = np.mgrid[c : c + near.shape[0], a : a + near.shape[1]]
        out.append((int(round(np.average(xs, weights=near))), DYS[int(round(np.average(ys, weights=near)))]))
        left[:, max(i - W, 0) : i + W + 1] = 0
    return sorted(out)


def _team(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """차오르는 색. 방송과 색각 설정에 따라 주황이나 파랑이다."""
    return (v > 140) & ((s > 85) & (h >= 3) & (h <= 24) | (s > 60) & (h >= 88) & (h <= 122))


def read_cell(bar: np.ndarray, x: int, dy: int = 0) -> Cell:
    """(x, dy)는 find_columns가 찾은 칸의 자리."""
    if x < 0 or x + W > bar.shape[1]:
        return Cell()
    a = bar[ABOVE + dy : ABOVE + dy + BELOW, x : x + W]
    h, s, v = _hsv(a)
    white = _is_white(s, v)
    sides = np.r_[3:10, W - 10 : W - 3]
    # 준비
    if (
        white[4 : H - 5][:, sides].mean() > 0.8
        and white[2:7, 4 : W - 4].mean() > 0.8
        and (v[8 : H - 8, 10 : W - 10] < 120).mean() > 0.04
        and white[H + 4 : H + 8, 5 : W - 5].mean(axis=1).max() > 0.6
    ):
        return Cell(TileState.READY)
    # 막힘: 대기 중이면 내려앉은 자리, 아니면 준비된 자리에 붉은 테두리가 있다
    red = ((h >= 165) | (h <= 2)) & (s > 110) & (v > 110)
    for y in (0, DROP):
        ring = np.concatenate([red[y + 6 : y + H - 6, 0:5].ravel(), red[y + 6 : y + H - 6, W - 5 : W].ravel(), red[y : y + 4, 6 : W - 6].ravel(), red[y + H - 6 : y + H - 1, 6 : W - 6].ravel()])
        if ring.mean() > 0.6 and red[y + 6 : y + H - 6, 6 : W - 6].mean() > 0.3:
            return Cell(TileState.BLOCKED, None, _digits(a) if y else None)
    # 대기와 사용 중
    box = slice(DROP, DROP + H - 1)
    team = _team(h, s, v)[box][:, sides]
    rows = team.mean(axis=1)
    n = len(rows)
    if rows[-7:-2].mean() < 0.55:
        return Cell()
    on = rows > 0.5
    y = n - 1
    miss = 0
    while y >= 0:
        miss = 0 if on[y] else miss + 1
        if miss >= 3:
            break
        y -= 1
    start = max(y + miss, 0)  # 다 켜진 칸은 맨 윗줄부터다
    fill = float(np.clip(1 - start / n, 0, 1))
    if fill > 0.6 and team[start:].mean() < 0.75:
        return Cell()
    line = white[box][max(start - 4, 0) : start + 2][:, sides].mean(axis=1)
    edge = line.max(initial=0) > 0.5
    if start <= 3 and not edge:
        return Cell(TileState.ACTIVE, 1.0, _digits(a))
    if not edge and start > 3:
        return Cell()
    return Cell(TileState.COOLING, fill, _digits(a))


def _digits(a: np.ndarray) -> np.ndarray:
    """내려앉은 칸의 가운데 숫자 자리."""
    y, x = DROP + (H - DIGIT_H) // 2, (W - DIGIT_W) // 2
    return a[y : y + DIGIT_H, x : x + DIGIT_W].min(axis=2)


# ---------------------------------------------------------------- 충전 횟수와 특전

BADGE_UP, BADGE_R = 28, 20
"""칸 윗변에서 동그라미 가운데까지의 높이와 반지름."""
BADGE_SAME, BADGE_LEAD = 0.70, 0.08
PERK_SAME, PERK_LEAD = 0.60, 0.08
PERK_WHITE = 0.9
"""그림을 둘러싼 고리에서 흰 화소의 비율. 이보다 낮으면 아직 고르지 않은 것이다."""


@lru_cache(maxsize=1)
def _perk_shapes() -> tuple[np.ndarray, np.ndarray]:
    """(그림과 원의 가장자리 사이 고리, 원의 안쪽)."""
    yy, xx = np.mgrid[-PERK_R : PERK_R + 1, -PERK_R : PERK_R + 1]
    d = np.hypot(yy, xx)
    ring = ((d >= PERK_DISC - 6) & (d <= PERK_DISC - 1.5)).astype(np.float32)
    return ring / ring.sum(), d < PERK_DISC


@lru_cache(maxsize=1)
def _small_digits() -> list[np.ndarray]:
    """점수판 숫자와 같은 글꼴의 0~3. 동그라미 안에서는 높이가 13화소쯤이다."""
    return [cv2.resize(m, (16, 18), interpolation=cv2.INTER_AREA) for m in _shapes()]


def read_charges(bar: np.ndarray, x: int, dy: int = 0) -> int | None:
    """충전식 스킬의 남은 횟수 0~3. 동그라미가 없으면 None. 다 찼을 때는 흰 바탕에 어두운 글자다."""
    cx, cy = x + W // 2, ABOVE + dy - BADGE_UP
    r = 13
    if cy - r < 0 or cx - r < 0 or cx + r > bar.shape[1]:
        return None
    a = bar[cy - r : cy + r, cx - r : cx + r].astype(np.float32).min(axis=2)
    if np.ptp(a) < 60:
        return None
    best = []
    for m in _small_digits():
        v = cv2.matchTemplate(a, m, cv2.TM_CCOEFF_NORMED)
        best.append(max(float(v.max()), -float(v.min())))
    order = np.argsort(best)[::-1]
    return int(order[0]) if best[order[0]] >= BADGE_SAME and best[order[0]] - best[order[1]] >= BADGE_LEAD else None


def read_perks(frame: np.ndarray, icons: list[tuple[str, np.ndarray]], rect: tuple[int, int, int, int] | None = None) -> tuple[str | None, str | None]:
    """고른 특전의 (보조, 주요). icons는 그 영웅의 특전 (이름표, 그림) 목록이다. 아직 고르지 않았거나 알아보지 못하면 None."""
    h, w = frame.shape[:2]
    rx, ry, rw, rh = rect or (0, 0, w, h)
    kx, ky = rw / REF[0], rh / REF[1]
    mx, my = PERK_MOVE
    n = 2 * PERK_R + 1
    ring, inside = _perk_shapes()
    out: list[str | None] = []
    for cx, cy in PERKS:
        m = np.float32([[kx, 0, rx + (cx - PERK_R - mx) * kx], [0, ky, ry + (cy - PERK_R - my) * ky]])
        a = cv2.warpAffine(frame, m, (n + 2 * mx, n + 2 * my), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        white = cv2.filter2D((g > 0.7).astype(np.float32), -1, ring)[PERK_R : -PERK_R, PERK_R : -PERK_R]
        y, x = np.unravel_index(int(white.argmax()), white.shape)
        if white[y, x] < PERK_WHITE:
            out.append(None)
            continue
        ink = np.where(inside, 1 - g[y : y + n, x : x + n], 0).astype(np.float32)
        got = sorted(((max(float(cv2.matchTemplate(ink, cv2.resize(i, (s, s), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED).max()) for s in (32, 36)), k) for k, i in icons), reverse=True)
        sure = got and got[0][0] >= PERK_SAME and (len(got) < 2 or got[0][0] - got[1][0] >= PERK_LEAD)
        out.append(got[0][1] if sure else None)
    return out[0], out[1]


# ---------------------------------------------------------------- 남은 초와 스킬 그림

NUMBER_SIZE = 48
NO_NUMBER = 10
NUMBER_SURE = 0.80


def number_crop(bar: np.ndarray, x: int, dy: int = 0) -> np.ndarray:
    """남은 초가 적히는 자리 (NUMBER_SIZE, NUMBER_SIZE). 가장 어두운 채널만 써서 칸의 색과 상관없이 흰 숫자만 남긴다.

    배울 때와 읽을 때 같은 입력을 만들기 위해 반드시 이 함수를 쓴다.
    """
    y, m = ABOVE + dy + DROP + (64 - NUMBER_SIZE) // 2, (W - NUMBER_SIZE) // 2
    return bar[y : y + NUMBER_SIZE, x + m : x + m + NUMBER_SIZE].min(axis=2)


class NumberReader:
    """칸에 적힌 남은 초 읽기. 입력 "image" (N, 1, 48, 48), 출력 "tens" (N, 4), "ones" (N, 11). ones의 10은 숫자 없음이다."""

    def __init__(self, path: Path, threads: int = 1):
        import onnxruntime as ort

        self._path = str(path)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self._s = ort.InferenceSession(self._path, opt, providers=["CPUExecutionProvider"])
        if not {"tens", "ones"} <= {o.name for o in self._s.get_outputs()}:
            raise ValueError("남은 초 인식 모델의 출력 이름이 규격과 다릅니다")

    def __reduce__(self):
        return NumberReader, (self._path, 1)

    def read(self, crops: list[np.ndarray]) -> list[int | None]:
        """남은 초. 숫자가 없으면 0, 확실하지 않으면 None."""
        out: list[int | None] = []
        for i in range(0, len(crops), 256):
            x = np.stack(crops[i : i + 256]).astype(np.float32)[:, None] / 255
            a, b = (_softmax(v) for v in self._s.run(["tens", "ones"], {"image": x}))
            for p, q in zip(a, b):
                t, o = int(p.argmax()), int(q.argmax())
                sure = q[o] >= NUMBER_SURE if o == NO_NUMBER else p[t] * q[o] >= NUMBER_SURE
                out.append(None if not sure else 0 if o == NO_NUMBER else t * 10 + o)
        return out


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


ICON, ICON_SMALL = 48, 24
"""칸 안에서 스킬 그림이 차지하는 크기와, 견줄 때 줄이는 크기."""
ICON_SAME, ICON_LEAD = 0.80, 0.06


class IconFinder:
    """준비된 칸의 그림이 어느 영웅의 어느 스킬인지 알아본다. 그림은 자료 폴더의 skill_icons.npz에서 온다."""

    def __init__(self, keys: list[str], masks: np.ndarray):
        """keys는 '영웅__번호', 특전은 '영웅__p번호'. 근접 공격은 빼고 쓴다."""
        use = [i for i, k in enumerate(keys) if "__" in k]
        self.keys = [str(keys[i]) for i in use]
        big = [cv2.resize(masks[i].astype(np.float32) / 255, (ICON, ICON), interpolation=cv2.INTER_AREA) for i in use]
        self._t = _unit(np.stack([cv2.resize(m, (ICON_SMALL, ICON_SMALL), interpolation=cv2.INTER_AREA) for m in big]))

    def find(self, bar: np.ndarray, x: int, dy: int = 0) -> str | None:
        a = cv2.cvtColor(bar[ABOVE + dy : ABOVE + dy + H + 1, x : x + W], cv2.COLOR_BGR2GRAY).astype(np.float32)
        ink = np.clip((200 - a) / 160, 0, 1)
        w = [cv2.resize(ink[i : i + ICON, j : j + ICON], (ICON_SMALL, ICON_SMALL), interpolation=cv2.INTER_AREA) for i in range(6, 11) for j in range(5, 12)]
        v = (_unit(np.stack(w)) @ self._t.T).max(axis=0)
        top = float(v.max())
        close = [self.keys[i] for i in np.flatnonzero(v > top - ICON_LEAD)]
        # 특전 그림은 원래 스킬 그림에 표시만 더한 것이 많다. 둘이 비슷하면 원래 스킬로 본다
        base = [k for k in close if not k.rpartition("__")[2].startswith("p")] if len(close) > 1 else close
        return base[0] if top >= ICON_SAME and len(base) == 1 else None


def _unit(a: np.ndarray) -> np.ndarray:
    a = a.reshape(len(a), -1)
    a = a - a.mean(axis=1, keepdims=True)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)

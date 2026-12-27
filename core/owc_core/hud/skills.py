"""지금 보고 있는 선수의 스킬 사용 읽기. 1인칭 화면 오른쪽 아래, 무기 그림 왼쪽의 스킬 두 칸을 본다.

쓸 수 있는 칸은 흰 바탕에 어두운 그림이고, 쓰고 나면 회색이 되었다가 아래부터 팀 색(주황이나 파랑)이 일정한 빠르기로 차오른다.
한 장만으로는 정하지 않는다. 흰 칸이 보인 직후 팀 색이 0에서부터 고르게 차오를 때만 사용으로 본다.
그래서 컷 편집으로 재사용 대기 중간에 들어온 것은 걸러진다. 확실하지 않으면 아무것도 알리지 않는다.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from ..schema import SkillUse, ViewKind, ViewSpan

REF = (1920, 1080)
TILES = ((1516, 911, 59, 73), (1594, 915, 59, 73))
"""기준 화면에서 잰 칸 자리 (x, y, 너비, 높이). 왼쪽부터."""
SIZE = 48
MAX_GAP = 1.5
"""흰 칸이 마지막으로 보이고 이 시간 안에 차오르기 시작해야 한다."""
LOOK, MIN_SPAN, MIN_READS = 4.0, 1.5, 6
MAX_ERROR = 0.05
RATE = (0.03, 0.6)
"""1초에 차오르는 비율. 재사용 대기시간이 약 1.7초에서 33초 사이라는 뜻이다."""


@dataclass(frozen=True)
class Tile:
    ready: bool = False
    fill: float | None = None
    """팀 색이 차오른 비율. 재사용 대기 중인 칸이 아니면 None."""


@dataclass(frozen=True)
class TileUse:
    t: float
    """쓸 수 있는 칸이 마지막으로 보인 때. 실제로 누른 것은 이 직후다."""
    tile: int
    """왼쪽부터 0, 1."""
    cooldown: float
    """차오르는 빠르기로 어림한 재사용 대기시간(초)."""


def _tile(crop: np.ndarray) -> Tile:
    a = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    hue, sat, val = (x.astype(int) for x in cv2.split(cv2.cvtColor(a, cv2.COLOR_BGR2HSV)))
    white, dark = (sat < 70) & (val > 185), val < 110
    # 쓸 수 있는 칸은 흰 바탕이 위에서 5분의 4까지만 있고 그 아래에 밑줄이 있다
    if white[:38].mean() > 0.55 and dark[4:36].mean() > 0.08 and white[2:7].mean() > 0.6:
        return Tile(ready=True)
    if white[:38].mean() > 0.45 or not 0.05 < white[10:38, 10:38].mean() < 0.6:
        return Tile()  # 대기 중이면 가운데에 흰 숫자가 있다
    # 팀 색으로 차오른다. 방송이나 팀에 따라 주황이나 파랑이다
    team = (hue >= 3) & (hue <= 20) & (sat > 140) & (val > 150) | (hue >= 95) & (hue <= 122) & (sat > 110) & (val > 150)
    # 가운데는 숫자가 가리므로 양옆만 본다. 칸이 조금 기울어 있어 줄마다 재서 중앙값을 낸다
    cols = np.r_[4:13, 35:44]
    part = team[:, cols]
    top = np.where(part.any(axis=0), part.argmax(axis=0), SIZE)
    y = int(np.median(top))
    if y > SIZE - 3 or np.ptp(np.percentile(top, (15, 85))) > 8 or part[y + 2 : -3].size and part[y + 2 : -3].mean() < 0.6:
        return Tile()
    return Tile(fill=(SIZE - y) / SIZE)


def read_tiles(frame: np.ndarray, rect: tuple[int, int, int, int] | None = None) -> tuple[Tile, ...]:
    """rect는 여백을 뺀 경기 화면의 자리 (x, y, 너비, 높이). 화면 밖으로 나간 칸은 모름이다."""
    h, w = frame.shape[:2]
    rx, ry, rw, rh = rect or (0, 0, w, h)
    if abs(rw * REF[1] / max(rh * REF[0], 1) - 1) > 0.03:
        return (Tile(),) * len(TILES)  # 16:9가 아니면 칸이 어디로 옮겨지는지 확인하지 못했다
    kx, ky = rw / REF[0], rh / REF[1]
    out = []
    for x, y, tw, th in TILES:
        x0, y0, x1, y1 = (int(round(v)) for v in (rx + x * kx, ry + y * ky, rx + (x + tw) * kx, ry + (y + th) * ky))
        inside = 0 <= x0 and 0 <= y0 and x1 <= w and y1 <= h and x1 - x0 >= 12 and y1 - y0 >= 12
        out.append(_tile(frame[y0:y1, x0:x1]) if inside else Tile())
    return tuple(out)


def find_uses(reads: Iterable[tuple[float, tuple[Tile, ...]]]) -> list[TileUse]:
    """시간 순서로 읽은 칸들에서 스킬을 쓴 때를 찾는다. 1초에 4번 이상 읽어야 한다."""
    order = sorted(reads, key=lambda r: r[0])
    out: list[TileUse] = []
    for k in range(len(TILES)):
        seq = [(t, tiles[k]) for t, tiles in order if k < len(tiles)]
        for i, (t, now) in enumerate(seq[:-1]):
            if not now.ready or seq[i + 1][1].ready:
                continue
            pts = []
            for u, x in seq[i + 1 :]:
                if x.ready or u > t + MAX_GAP + LOOK:
                    break
                if x.fill is not None:
                    pts.append((u, x.fill))
            use = _fit(t, k, pts)
            if use:
                out.append(use)
    return sorted(out, key=lambda u: (u.t, u.tile))


def _fit(t: float, k: int, pts: list[tuple[float, float]]) -> TileUse | None:
    if len(pts) < MIN_READS or pts[-1][0] - pts[0][0] < MIN_SPAN:
        return None
    x, y = np.array(pts).T
    # 번쩍이는 효과로 잘못 읽은 몇 장에 흔들리지 않게 두 점씩 이은 기울기의 중앙값을 쓴다
    i, j = np.triu_indices(len(x), 1)
    far = x[j] - x[i] > MIN_SPAN / 3
    rate = float(np.median((y[j] - y[i])[far] / (x[j] - x[i])[far]))
    if not RATE[0] <= rate <= RATE[1]:
        return None
    base = float(np.median(y - rate * x))
    good = np.abs(y - rate * x - base) <= MAX_ERROR
    start = -base / rate
    if good.mean() < 0.8 or not -0.6 <= start - t <= MAX_GAP:
        return None
    return TileUse(round(t, 2), k, round(1 / rate, 1))


def skill_uses(reads: Iterable[tuple[float, tuple[Tile, ...]]], views: list[ViewSpan], cuts: list[float]) -> list[SkillUse]:
    """누가 썼는지까지 확실한 것만 남긴다. 1인칭 시점의 선수를 모르거나 바로 뒤에 화면이 바뀌면 버린다."""
    cuts, out = sorted(cuts), []
    for u in find_uses(reads):
        end = u.t + MAX_GAP + MIN_SPAN
        v = next((v for v in views if v.start <= u.t and end <= v.end), None)
        if v is None or v.pov is None or v.kind is not ViewKind.FIRST_PERSON or bisect_right(cuts, u.t) != bisect_right(cuts, end):
            continue
        out.append(SkillUse(t=u.t, slot=v.pov, tile=u.tile, cooldown=u.cooldown))
    return out

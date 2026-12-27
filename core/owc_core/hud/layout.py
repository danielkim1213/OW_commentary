"""HUD 틀 맞추기.

영상마다 해상도, 비율, 여백이 다르므로 고정 좌표를 쓰지 않는다. 배경은 계속 바뀌지만
HUD 테두리는 그 자리에 있다는 점을 이용한다. 여러 장에서 변하지 않는 선만 남긴 뒤,
같은 간격으로 늘어선 다섯 칸짜리 틀을 왼쪽과 오른쪽에 각각 맞춘다.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..schema import SLOTS, TEAM_SIZE, Side, side_of
from ..video import content_rect

CANVAS_SCALE = 2
CANVAS_TOP = 72
CANVAS_H = 96
MIN_SLOTS_OK = 6
SLOT_OK = 0.45


@dataclass(frozen=True)
class HudProfile:
    """기준 화면에서 잰 HUD 좌표."""

    id: str
    ref_w: int
    ref_h: int
    slot_x: tuple[int, ...]
    slot_w: int
    tile_y: tuple[int, int]
    name_y: tuple[int, int]
    bar_y: tuple[int, int]
    bar_x: tuple[int, int]
    underline_y: tuple[int, int]
    ult_x: tuple[int, int]
    portrait_x: tuple[int, int]
    center: dict[str, tuple[int, int, int, int]]
    right: dict[str, tuple[int, int, int, int]]
    team: dict[str, tuple[int, int, int, int]]
    bottom_left: dict[str, tuple[int, int, int, int]]


@lru_cache(maxsize=None)
def load_profile(name: str = "spectator") -> HudProfile:
    raw = json.loads(resources.files("owc_core").joinpath(f"data/hud_{name}.json").read_text(encoding="utf-8"))
    raw.pop("note", None)
    boxes = {k: {n: tuple(b) for n, b in raw.pop(k).items()} for k in ("center", "right", "team", "bottom_left")}
    return HudProfile(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}, **boxes)


Box = tuple[float, float, float, float]
FEED_TOP = 163
"""킬로그 첫 줄의 윗변 (기준 화소)."""
STRETCH = 0.06
"""가로와 세로 배율이 이보다 크게 다르면 영상 전체가 늘어난 것이다."""


class Group(BaseModel):
    """기준 좌표를 영상 좌표로 옮기는 값. 영상 x = ox + sx * 기준 x."""

    ox: float
    oy: float
    sx: float = Field(gt=0)
    sy: float = Field(gt=0)

    def box(self, b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x, y, w, h = b
        return self.ox + self.sx * x, self.oy + self.sy * y, self.sx * w, self.sy * h


class HudFit(BaseModel):
    """영상 하나에 맞춘 결과. 저장해 두고 다시 쓴다."""

    profile: str = "spectator"
    frame_w: int
    frame_h: int
    rect: tuple[int, int, int, int]
    left: Group
    right: Group
    score: float = 0.0
    slot_scores: list[float] = Field(default_factory=lambda: [0.0] * SLOTS)
    manual: bool = False
    """사용자가 직접 맞춘 틀이면 True."""

    @property
    def slots_ok(self) -> int:
        return sum(s >= SLOT_OK for s in self.slot_scores)

    @property
    def ok(self) -> bool:
        return self.manual or self.slots_ok >= MIN_SLOTS_OK

    def group(self, side: Side) -> Group:
        return self.left if side is Side.LEFT else self.right

    @property
    def center(self) -> Group:
        """가운데 묶음. 좌우 칸의 바깥 끝에서 같은 거리에 있다."""
        p = load_profile(self.profile)
        a, b = p.slot_x[0], p.slot_x[-1] + p.slot_w
        mid = (self.left.ox + self.left.sx * a + self.right.ox + self.right.sx * b) / 2
        sx = (self.left.sx + self.right.sx) / 2
        return Group(ox=mid - sx * (a + b) / 2, oy=self.left.oy, sx=sx, sy=self.left.sy)

    @property
    def feed(self) -> Group:
        """킬로그. 위쪽 칸만 길쭉한 대회 화면에서도 킬로그의 글자와 그림은 늘어나지 않는다. 첫 줄이 시작하는 높이만 따라간다."""
        g = self.right
        if abs(g.sy / g.sx - 1) > STRETCH:
            return g
        return Group(ox=g.ox, oy=g.oy + (g.sy - g.sx) * FEED_TOP, sx=g.sx, sy=g.sx)

    @property
    def bottom_left(self) -> Group:
        """아래쪽 묶음. 위가 잘린 만큼 아래도 잘렸다고 본다.

        대회 관전 화면은 위쪽 칸만 21화소 낮고 4% 길다. 아래쪽은 그대로이므로, 조금 다른 것은 위쪽만의 차이로 보고 너비의 배율을 쓴다.
        """
        p = load_profile(self.profile)
        x, y, w, h = self.rect
        g = self.left
        sy = g.sx if abs(g.sy / g.sx - 1) <= STRETCH else g.sy
        return Group(ox=g.ox, oy=y + h + max(y - g.oy, 0.0) - sy * p.ref_h, sx=g.sx, sy=sy)

    def slot_box(self, slot: int) -> tuple[float, float, float, float]:
        """한 칸의 자리 (영상 화소: x, y, 너비, 높이). 칸 위쪽 끝부터 체력바 아래쪽 끝까지다."""
        p = load_profile(self.profile)
        return self.group(side_of(slot)).box((p.slot_x[slot], p.tile_y[0], p.slot_w, p.bar_y[1] - p.tile_y[0]))

    def holds(self, group: Group, box: Box, slack: float = 0.03) -> bool:
        """기준 좌표의 상자가 화면 안에 다 들어오는지. 확대된 화면에서는 일부가 밖으로 나간다."""
        x, y, w, h = group.box(box)
        return x >= -slack * w and y >= -slack * h and x + w <= self.frame_w + slack * w and y + h <= self.frame_h + slack * h

    def sees(self, slot: int) -> bool:
        """이 칸이 화면 안에 다 보이는지."""
        p = load_profile(self.profile)
        return self.holds(self.group(side_of(slot)), (p.slot_x[slot], p.tile_y[0], p.slot_w, p.bar_y[1] - p.tile_y[0]))

    def outline(self, side: Side) -> tuple[float, float, float, float]:
        """한 팀 다섯 칸을 둘러싼 상자. 사용자가 틀을 직접 맞출 때 그리는 상자와 같다."""
        first = 0 if side is Side.LEFT else TEAM_SIZE
        (x, y, _, h), (x2, _, w2, _) = self.slot_box(first), self.slot_box(first + TEAM_SIZE - 1)
        return x, y, x2 + w2 - x, h

    def canvas(self, frame: np.ndarray, slot: int) -> np.ndarray:
        """한 칸을 항상 같은 크기(200x192)로 펴서 돌려준다.

        학습 자료를 만들 때도, 실제로 읽을 때도 이 그림에서 잘라 쓴다.
        """
        self._check(frame)
        p = load_profile(self.profile)
        g = self.group(side_of(slot))
        k = CANVAS_SCALE
        m = np.array(
            [[g.sx / k, 0, g.ox + g.sx * p.slot_x[slot]], [0, g.sy / k, g.oy + g.sy * CANVAS_TOP]], dtype=np.float64
        )
        return cv2.warpAffine(
            frame,
            m,
            (p.slot_w * k, CANVAS_H * k),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def crop(self, frame: np.ndarray, group: Group, box: tuple, scale: float = 1.0) -> np.ndarray:
        """기준 좌표의 상자를 잘라 기준 크기의 scale배로 펴서 돌려준다."""
        self._check(frame)
        x, y, w, h = box
        m = np.array(
            [[group.sx / scale, 0, group.ox + group.sx * x], [0, group.sy / scale, group.oy + group.sy * y]],
            dtype=np.float64,
        )
        return cv2.warpAffine(
            frame,
            m,
            (max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _check(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.frame_w or frame.shape[0] != self.frame_h:
            raise ValueError(
                f"틀을 맞춘 영상({self.frame_w}x{self.frame_h})과 화면 크기({frame.shape[1]}x{frame.shape[0]})가 다릅니다"
            )


def canvas_part(canvas: np.ndarray, x: tuple[int, int], y: tuple[int, int]) -> np.ndarray:
    """칸 그림에서 기준 좌표 범위만 잘라 낸다. x는 칸 왼쪽 끝부터, y는 화면 위부터의 거리."""
    k = CANVAS_SCALE
    return canvas[(y[0] - CANVAS_TOP) * k : (y[1] - CANVAS_TOP) * k, x[0] * k : x[1] * k]


def ult_crop(canvas: np.ndarray, profile: HudProfile) -> np.ndarray:
    """궁극기 숫자가 있는 부분 (96x76)."""
    return canvas_part(canvas, profile.ult_x, profile.tile_y)


TINT = 40
"""칸 바탕이 파랑이나 주황(빨강)이라고 볼 색의 차이."""


def blue_side(canvases: dict[int, np.ndarray], profile: HudProfile) -> Side | None:
    """파란 팀이 어느 쪽인지. 보통은 왼쪽이지만, 대회에서는 팀마다 색이 정해져 있어 진영이 바뀌면 색도 자리를 바꾼다.

    궁극기 숫자 뒤의 바탕색을 본다. 알 수 없으면 None.
    """
    tint: dict[Side, list[float]] = {Side.LEFT: [], Side.RIGHT: []}
    for slot, c in canvases.items():
        part = ult_crop(c, profile).reshape(-1, 3).astype(np.float32)
        tint[side_of(slot)].append(float(np.median(part[:, 0] - part[:, 2])))
    left, right = (float(np.median(v)) if v else None for v in tint.values())
    if left is not None and right is not None:
        return Side.LEFT if left - right > 2 * TINT else Side.RIGHT if right - left > 2 * TINT else None
    one = left if left is not None else -right if right is not None else 0.0
    return Side.LEFT if one > TINT else Side.RIGHT if one < -TINT else None


def portrait_crop(canvas: np.ndarray, profile: HudProfile) -> np.ndarray:
    """영웅 초상화 부분 (116x76)."""
    return canvas_part(canvas, profile.portrait_x, profile.tile_y)


# ---------------------------------------------------------------- 자동으로 맞추기
#
# 체력바는 흰 띠라서 위아래에 뚜렷한 가로선이 생기고, 칸과 칸 사이에서는 끊긴다.
# "칸 구간에는 선이 있고 빈틈에는 없다"는 차이가 가장 커지는 위치와 배율을 찾는다.

WORK_H = 1090
TOP_PART = 0.30
EDGE_CAP = 60.0
EDGE_SEEN = 40.0
"""체력바 왼쪽 끝으로 인정하는 밝기 차이."""
MIN_STRETCH, MAX_STRETCH = 0.72, 1.40
"""가로로 눌리거나 늘어난 정도의 한계. 21:9를 16:9로 누르면 0.76, 4:3을 16:9로 늘리면 1.33이다."""
MARGIN = 8
"""칸 묶음 양옆에 함께 보는 여유 (기준 화소)."""


@dataclass
class _Maps:
    """움직이지 않는 선 지도. 값은 0~1."""

    up: np.ndarray
    """아래로 갈수록 밝아지는 가로선."""
    down: np.ndarray
    """아래로 갈수록 어두워지는 가로선."""
    vert: np.ndarray
    """세로선."""


def _maps(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = img.astype(np.int16)
    dx, dy = np.zeros_like(f), np.zeros_like(f)
    dx[:, 1:] = f[:, 1:] - f[:, :-1]
    dy[1:] = f[1:] - f[:-1]
    return dx, dy


def _pack(dx: np.ndarray, dy: np.ndarray, soft: bool = True) -> _Maps:
    # 세로선은 팀 색에 따라 밝기 방향이 달라지므로 가장 뚜렷한 색 채널의 세기만 본다
    v = np.clip(np.abs(dx).max(axis=2), 0, EDGE_CAP) / EDGE_CAP
    h = np.clip(dy if dy.ndim == 2 else dy.mean(axis=2), -EDGE_CAP, EDGE_CAP) / EDGE_CAP
    up, down = np.clip(h, 0, 1).astype(np.float32), np.clip(-h, 0, 1).astype(np.float32)
    if soft:
        # 위치가 1px쯤 어긋나도 이어지도록 세로 방향으로 조금 번지게 한다
        up, down = cv2.dilate(up, np.ones((3, 1), np.uint8)), cv2.dilate(down, np.ones((3, 1), np.uint8))
    return _Maps(up, down, v.astype(np.float32))


def _static(frames: list[np.ndarray], rect: tuple[int, int, int, int]) -> tuple[_Maps, _Maps]:
    """움직이지 않는 선 지도 두 개. 앞의 것은 넓게 찾을 때, 뒤의 것은 정확히 맞출 때 쓴다."""
    x, y, w, h = rect
    ww = int(round(w * WORK_H / h))
    keep = int(WORK_H * TOP_PART)
    dxs, dys = [], []
    for f in frames:
        # 필요한 위쪽만 잘라서 늘린다
        c = f[y : y + min(int(np.ceil(keep * h / WORK_H)) + 1, h), x : x + w]
        c = cv2.resize(c, (ww, int(round(c.shape[0] * WORK_H / h))), interpolation=cv2.INTER_AREA if h > WORK_H else cv2.INTER_LINEAR)
        dx, dy = _maps(c[:keep])
        dxs.append(dx)
        dys.append(dy.sum(axis=2, dtype=np.int16))
    dx, dy = _median(dxs), _median(dys) / 3
    return _pack(dx, dy), _pack(dx, dy, soft=False)


def _median(stack: list[np.ndarray]) -> np.ndarray:
    a = np.stack(stack)
    k = a.shape[0] // 2
    a.partition(k, axis=0)
    return a[k].astype(np.float32)


def _row(a: np.ndarray, y: float) -> np.ndarray:
    i = int(np.floor(y))
    if i < 0 or i + 1 >= a.shape[0]:
        return np.zeros(a.shape[1], np.float32)
    f = y - i
    return a[i] * (1 - f) + a[i + 1] * f


def _line_profile(m: _Maps, p: HudProfile, y: float, sy: float) -> np.ndarray:
    """칸이 있는 자리에서 1에 가깝고 빈틈에서 0에 가까운 가로 방향 신호. y는 칸 위쪽 끝."""
    t = p.tile_y[0]
    bar = np.minimum(_row(m.up, y + (p.bar_y[0] - t) * sy), _row(m.down, y + (p.bar_y[1] - t) * sy))
    tile = _row(m.down, y + (p.tile_y[1] - t) * sy)
    return 0.75 * bar + 0.25 * tile


def _comb(sig: np.ndarray, vsum: np.ndarray, p: HudProfile, sx: float) -> np.ndarray:
    """모든 가로 위치에 대해 다섯 칸 틀이 맞는 정도를 한꺼번에 계산한다. 값의 자리는 첫 칸 왼쪽 끝."""
    n = sig.size
    c = np.concatenate([[0.0], np.cumsum(sig, dtype=np.float64)])
    xs = np.arange(n, dtype=np.float64)

    def mean(a: float, b: float) -> np.ndarray:
        """첫 칸 왼쪽 끝에서 a~b 떨어진 구간의 평균. 화면 밖은 0으로 본다."""
        lo = np.clip(np.round(xs + a * sx), 0, n).astype(int)
        hi = np.clip(np.round(xs + b * sx), 0, n).astype(int)
        return (c[hi] - c[lo]) / max(round((b - a) * sx), 1)

    def at(a: float) -> np.ndarray:
        i = np.round(xs + a * sx).astype(int)
        ok = (i >= 1) & (i < n - 1)
        i = np.clip(i, 1, n - 2)
        near = np.maximum(np.maximum(vsum[i - 1], vsum[i]), vsum[i + 1])
        return np.where(ok, near, 0.0)

    x0 = p.slot_x[0]
    run = np.zeros(n)
    gap = np.zeros(n)
    edge = np.zeros(n)
    for i in range(TEAM_SIZE):
        a = p.slot_x[i] - x0
        run += mean(a + p.bar_x[0] + 1, a + p.bar_x[1] - 1)
        edge += at(a) + 0.5 * at(a + p.slot_w)
        if i < TEAM_SIZE - 1:
            gap += mean(a + p.bar_x[1] + 1, a + p.slot_x[1] - x0 + p.bar_x[0] - 1)
    out = run / TEAM_SIZE - gap / (TEAM_SIZE - 1) + 0.35 * edge / (1.5 * TEAM_SIZE)
    out[xs + (p.slot_x[TEAM_SIZE - 1] + p.slot_w - x0) * sx > n + 4] = -1
    return out


@dataclass
class _Hit:
    score: float
    sx: float
    sy: float
    y: float
    xl: float
    xr: float


def _solve(
    m: _Maps, p: HudProfile, combos: list[tuple[float, float]], sxs: np.ndarray, near: _Hit | None = None, reach: int = 6,
    tick: Callable[[float], None] | None = None,
) -> _Hit | None:
    """가장 잘 맞는 위치와 배율. near를 주면 그 자리에서 가로로 reach 화소 안쪽만 본다."""
    W = m.vert.shape[1]
    half = W // 2
    best: _Hit | None = None
    base = np.median(m.vert, axis=1)
    for n, (sy, y) in enumerate(combos):
        if tick:
            tick(n / len(combos))
        sig = _line_profile(m, p, y, sy)
        a, b = int(max(y, 0)), int(y + (p.name_y[1] - p.tile_y[0]) * sy)
        vs = (m.vert[a:b] - base[a:b, None]).mean(axis=0) if b > a else np.zeros(W, np.float32)
        for sx in sxs:
            if not MIN_STRETCH <= sx / sy <= MAX_STRETCH:
                continue
            L = _comb(sig[:half], vs[:half], p, sx)
            R = _comb(sig[half:], vs[half:], p, sx)
            if near is not None:
                for arr, c in ((L, near.xl), (R, near.xr - half)):
                    arr[: max(int(c) - reach, 0)] = -1
                    arr[max(int(c) + reach + 1, 0) :] = -1
            i, j = int(np.argmax(L)), int(np.argmax(R))
            s = float(L[i] + R[j]) / 2
            if best is None or s > best.score:
                best = _Hit(s, float(sx), float(sy), float(y), float(i), float(half + j))
    return best


def fit(frames: list[np.ndarray], profile: str = "spectator", tick: Callable[[float], None] | None = None) -> HudFit | None:
    """여러 장의 화면에서 HUD 위치를 찾는다. 확신이 없으면 ok가 False인 결과를 돌려준다.

    몇 초 걸리므로 tick(0~1)으로 진행을 알린다. tick이 예외를 일으키면 거기서 멈춘다.
    """
    if len(frames) < 3:
        raise ValueError("HUD 위치를 찾으려면 화면이 3장 이상 필요합니다")
    p = load_profile(profile)
    rect = content_rect(frames)
    m, sharp = _static(frames, rect)

    # 1) 체력바처럼 보이는 줄이 있는 높이와 세로 배율을 추린다
    t = p.tile_y[0]
    cand: list[tuple[float, float, float]] = []
    ys = np.arange(0, m.up.shape[0] - (p.bar_y[1] - t) * 0.8, 1.0)
    for sy in np.arange(0.70, 1.42, 0.02):
        bar = np.minimum(_shift(m.up, (p.bar_y[0] - t) * sy), _shift(m.down, (p.bar_y[1] - t) * sy))
        tile = _shift(m.down, (p.tile_y[1] - t) * sy)
        total = (0.75 * bar + 0.25 * tile).mean(axis=1)
        for y in np.argsort(total[: ys.size])[::-1][:3]:
            cand.append((float(total[y]), float(sy), float(y)))
    cand.sort(reverse=True)
    combos = [(sy, y) for _, sy, y in cand[:24]]

    # 2) 가로 배율과 위치를 찾고 3) 조금씩 다듬는다
    hit = _solve(m, p, combos, np.arange(0.62, 1.56, 0.01), tick=tick)
    if hit is None:
        return None
    return _finish(_polish(hit, m, sharp, p), frames, rect, m.vert.shape[1], p)


def fit_from_outlines(frames: list[np.ndarray], left: Box, right: Box, profile: str = "spectator") -> HudFit:
    """사용자가 그린 두 상자(왼쪽 다섯 칸, 오른쪽 다섯 칸)로 틀을 만든다.

    상자는 HudFit.outline과 같은 범위다. 손으로 그리면 몇 화소씩 어긋나므로 그 근처에서 다시 맞춰 보고,
    그편이 더 잘 맞을 때만 옮긴다.
    """
    if len(frames) < 3:
        raise ValueError("HUD 위치를 맞추려면 화면이 3장 이상 필요합니다")
    if min(left[2], left[3], right[2], right[3]) < 10 or left[0] + left[2] > right[0]:
        raise ValueError("왼쪽 다섯 칸과 오른쪽 다섯 칸을 각각 상자로 둘러싸 주세요")
    p = load_profile(profile)
    H, W = frames[0].shape[:2]
    rect = content_rect(frames)
    height = p.bar_y[1] - p.tile_y[0]

    def group(b: Box, first: int) -> Group:
        x0, x1 = p.slot_x[first], p.slot_x[first + TEAM_SIZE - 1] + p.slot_w
        sx, sy = b[2] / (x1 - x0), b[3] / height
        return Group(ox=b[0] - sx * x0, oy=b[1] - sy * p.tile_y[0], sx=sx, sy=sy)

    drawn = HudFit(profile=profile, frame_w=W, frame_h=H, rect=rect, left=group(left, 0), right=group(right, TEAM_SIZE), manual=True)
    drawn.slot_scores = _slot_scores(drawn, frames)

    m, sharp = _static(frames, rect)
    rx, ry, rw, rh = rect
    k, kx = rh / WORK_H, rw / m.vert.shape[1]
    sx, sy = (drawn.left.sx + drawn.right.sx) / 2 / kx, (drawn.left.sy + drawn.right.sy) / 2 / k
    start = _Hit(0.0, sx, sy, ((left[1] + right[1]) / 2 - ry) / k, (left[0] - rx) / kx, (right[0] - rx) / kx)
    # 상자의 높이가 10%쯤 틀려도 찾을 수 있게 넓게 본다
    hit = _solve(m, p, _around(start, p, 0.02 * sy, 6, 1.0, 14), sx * np.arange(0.96, 1.041, 0.01), near=start, reach=15)
    if hit is None:
        return drawn
    out = _finish(_polish(hit, m, sharp, p), frames, rect, m.vert.shape[1], p)
    out.manual = True
    return out if sum(out.slot_scores) >= sum(drawn.slot_scores) else drawn


def _around(hit: _Hit, p: HudProfile, ds: float, ns: int, dy: float, ny: int) -> list[tuple[float, float]]:
    """hit 근처의 (세로 배율, 칸 위쪽 끝) 후보. 가까운 것부터 늘어놓아 점수가 같으면 덜 움직인다.

    배율을 바꿔도 가장 뚜렷한 체력바 줄은 제자리에 있도록 칸 위쪽 끝을 함께 옮긴다.
    """
    bar = (p.bar_y[0] + p.bar_y[1]) / 2 - p.tile_y[0]
    steps = sorted(((a, b) for a in range(-ns, ns + 1) for b in range(-ny, ny + 1)), key=lambda v: abs(v[0]) / ns + abs(v[1]) / ny)
    return [(hit.sy + a * ds, hit.y + b * dy - a * ds * bar) for a, b in steps]


def _polish(hit: _Hit, m: _Maps, sharp: _Maps, p: HudProfile) -> _Hit:
    for maps, ds, dy in ((m, 0.008, 1.0), (sharp, 0.008, 0.5), (sharp, 0.003, 0.25)):
        hit = _solve(maps, p, _around(hit, p, ds, 4, dy, 3), hit.sx + np.arange(-3, 4) * ds / 2, near=hit) or hit
    return hit


def _finish(hit: _Hit, frames: list[np.ndarray], rect: tuple[int, int, int, int], work_w: int, p: HudProfile) -> HudFit:
    """찾은 위치를 영상 좌표로 옮기고 소수점 단위까지 맞춘다."""
    H, W = frames[0].shape[:2]
    rx, ry, rw, rh = rect
    k, kx = rh / WORK_H, rw / work_w

    def group(x: float, first: int) -> Group:
        return Group(
            ox=rx + kx * (x - hit.sx * p.slot_x[first]),
            oy=ry + k * (hit.y - hit.sy * p.tile_y[0]),
            sx=kx * hit.sx,
            sy=k * hit.sy,
        )

    out = HudFit(
        profile=p.id, frame_w=W, frame_h=H, rect=rect,
        left=group(hit.xl, 0), right=group(hit.xr, TEAM_SIZE), score=round(hit.score, 4),
    )
    _settle(out, frames, p)
    out.slot_scores = _slot_scores(out, frames)
    return out


def _slot_scores(f: HudFit, frames: list[np.ndarray]) -> list[float]:
    """칸마다 얼마나 잘 맞는지. 한두 명이 죽어 있던 장면에 흔들리지 않게 장면별 값의 중앙값을 쓴다."""
    per = np.array([presence(f, x) for x in frames])
    return [round(float(s), 3) for s in np.median(per, axis=0)]


def _settle(f: HudFit, frames: list[np.ndarray], p: HudProfile) -> None:
    """체력바 띠의 밝기로 위아래와 좌우 위치를 소수점 단위까지 맞춘다.

    위에서 찾은 위치는 1px쯤 어긋날 수 있다. 띠의 높이가 8px뿐이라 그만큼으로도 체력을 잘못 읽는다.
    """
    k, pad = 4, 8
    h = p.bar_y[1] - p.bar_y[0]
    total = np.zeros((h + 2 * pad) * k)
    for i in range(SLOTS):
        box = (p.slot_x[i] + p.bar_x[0] + 1, p.bar_y[0] - pad, 22, h + 2 * pad)
        total += np.median([f.crop(x, f.group(side_of(i)), box, k).mean(axis=(1, 2)) for x in frames], axis=0)

    def up_down(s: int) -> float:
        a = pad * k + s
        b = a + h * k
        return float(total[a:b].mean() - (total[a - 3 * k : a].mean() + total[b : b + 3 * k].mean()) / 2)

    dy = max(range(-4 * k, 4 * k + 1), key=up_down) / k
    for g in (f.left, f.right):
        g.oy += dy * g.sy

    # 체력바는 왼쪽부터 차므로 살아 있는 동안 왼쪽 끝은 항상 밝다.
    # 다섯 칸의 왼쪽 끝이 각각 얼마나 어긋났는지 재서 위치와 배율을 함께 고친다
    for side, first in ((Side.LEFT, 0), (Side.RIGHT, TEAM_SIZE)):
        g = f.group(side)
        off: list[tuple[float, float]] = []
        for i in range(first, first + TEAM_SIZE):
            box = (p.slot_x[i] + p.bar_x[0] - pad, p.bar_y[0] + 2, 2 * pad, h - 4)
            line = np.median([f.crop(x, g, box, k).mean(axis=(0, 2)) for x in frames], axis=0)

            def edge(s: int) -> float:
                a = pad * k + s
                return float(line[a : a + 2 * k].mean() - line[a - 2 * k : a].mean())  # noqa: B023

            s = max(range(-4 * k, 4 * k + 1), key=edge)
            if edge(s) >= EDGE_SEEN and abs(s) < 4 * k:
                off.append((float(p.slot_x[i]), s / k))
        if len(off) < 3:
            continue
        slope = float(np.median([(b[1] - a[1]) / (b[0] - a[0]) for n, a in enumerate(off) for b in off[n + 1 :]]))
        shift = float(np.median([d - slope * x for x, d in off]))
        g.ox += g.sx * shift
        g.sx *= 1 + slope


def _shift(a: np.ndarray, dy: float) -> np.ndarray:
    """dy만큼 아래의 줄을 끌어올린다."""
    i = int(np.floor(dy))
    f = dy - i
    out = np.zeros_like(a)
    n = a.shape[0] - i - 1
    if n > 0:
        out[:n] = a[i : i + n] * (1 - f) + a[i + 1 : i + 1 + n] * f
    return out


def presence(f: HudFit, frame: np.ndarray) -> list[float]:
    """이 화면에 각 칸이 실제로 보이는 정도 (0~1).

    칸 안에는 체력바와 이름표의 선이 있고 칸 사이에는 없어야 점수가 오른다.
    """
    p = load_profile(f.profile)
    y0, y1 = p.tile_y[0] - 4, p.bar_y[1] + 6
    scores: list[float] = []
    for side, first in ((Side.LEFT, 0), (Side.RIGHT, TEAM_SIZE)):
        x0 = p.slot_x[first] - MARGIN
        w = p.slot_x[first + TEAM_SIZE - 1] + p.slot_w + MARGIN - x0
        m = _pack(*_maps(f.crop(frame, f.group(side), (x0, y0, w, y1 - y0))))
        bar = np.minimum(_row(m.up, p.bar_y[0] - y0), _row(m.down, p.bar_y[1] - y0))
        tile = np.maximum(_row(m.down, p.tile_y[1] - y0), _row(m.up, p.tile_y[1] - y0))
        for i in range(first, first + TEAM_SIZE):
            a = p.slot_x[i] - x0
            # 체력이 깎이면 오른쪽부터 비므로 왼쪽 1/4만 본다
            on = float(bar[a + p.bar_x[0] + 1 : a + p.bar_x[0] + 25].mean())
            off = float(min(bar[a - 6 : a].mean(), bar[a + p.slot_w + 1 : a + p.slot_w + 6].mean()))
            label = float(tile[a + 2 : a + p.ult_x[1] - 6].mean())
            scores.append(float(np.clip(0.8 * (on - off) + 0.2 * label, 0, 1)))
    return scores

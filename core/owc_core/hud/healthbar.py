"""체력바와 시점 밑줄 읽기. 학습 없이 색과 무늬만으로 계산한다.

체력바는 25 단위 칸으로 나뉘고, 칸 사이에 검은 선이 있다.
왼쪽부터 흰색은 기본 체력, 주황색은 방어구, 파란색은 보호막, 초록색은 추가 체력이고 늘 이 순서로 놓인다.
추가 체력이 생기면 최대 체력도 그만큼 늘고, 바 전체가 늘어난 최대 체력을 나타낸다(525에 87이 생기면 612).
칸도 함께 늘지만(트레이서 7칸에서 9칸) 21칸이 한계다(CAPPED). 체력이 525를 넘는 영웅과 추가 체력이 생긴 둠피스트는 늘 21칸이라
칸 수로는 최대 체력을 알 수 없다. 그때는 영웅 자료표의 값과 초록색의 비율로 구한다(widen).
마우가의 추가 체력은 방어구 앞에 놓인다. 어디에 끼어 있든 끝으로 옮겨 놓고 읽으므로 다른 곳에서는 순서를 신경 쓰지 않아도 된다.
영상 압축은 색보다 밝기를 정확히 남기므로 칸은 밝기로 센다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..schema import SLOTS, side_of
from .layout import CANVAS_SCALE, CANVAS_TOP, HudFit, HudProfile, load_profile

HP_PER_BLOCK = 25
MIN_BLOCKS, MAX_BLOCKS = 5, 32
CAPPED = 21 * HP_PER_BLOCK
"""관전 화면 위쪽의 바는 21칸보다 잘게 나뉘지 않는다. 21칸이면 최대 체력은 이 값이거나 그보다 크다."""
MIN_MATCH, MIN_LINES, CLEAR_LEAD = 0.20, 3, 0.85
"""칸 수로 인정하는 기준: 검은 선이 들어맞는 정도, 비교한 선의 수, 다른 칸 수와의 차이."""
SEPARATOR = 3.5
"""칸 사이 검은 선의 폭 (칸 그림의 화소)."""


@dataclass(frozen=True)
class Level:
    """칸을 세지 않고 빠르게 읽은 바."""

    fill: float
    """채워진 비율. snap으로 칸에 맞춰 쓴다."""
    cuts: tuple[float, float, float]
    """방어구, 보호막, 추가 체력이 시작하는 자리. 없으면 다음 것의 시작이나 fill과 같다."""
    rich: "Level | None" = None
    """방어구나 보호막이 있는 영웅이라면 이쪽이 맞다. 어둡게 보이는 칸까지 센 값이며, 같으면 None."""


@dataclass(frozen=True)
class BarReading:
    hp: float | None
    """남은 비율. 바를 찾지 못하면 None."""
    hp_max: int | None
    """칸 수로 계산한 최대 체력. 칸을 셀 수 없으면 None."""
    armor: float = 0.0
    """hp 가운데 방어구가 차지하는 만큼. 바 전체가 1이다."""
    shield: float = 0.0
    over: float = 0.0
    """잠깐 생기는 추가 체력."""
    level: Level | None = None
    """칸에 맞추기 전의 값. read_level의 값과 같다."""
    rich_max: int | None = None
    """level.rich로 센 최대 체력."""
    base: int | None = None
    """추가 체력을 뺀 최대 체력. widen이 채운다."""
    loose: bool = False
    """한 칸이 체력 25를 뜻하지 않는다. 칸이 21칸에서 더 늘지 못한 때다."""

    @property
    def fill(self) -> float | None:
        return self.level.fill if self.level else None

    def trusted(self, armor: bool, shield: bool) -> "BarReading":
        """영웅에게 없는 방어구와 보호막을 걷어 낸다."""
        if self.level is None:
            return self
        level = without_background(self.level, armor, shield)
        hp_max = self.rich_max if self.level.rich and (armor or shield) else self.hp_max
        return self if level == self.level else _reading(level, hp_max // HP_PER_BLOCK if hp_max else None)


def bar_pixels() -> int:
    """칸 그림에서 바의 화소 수."""
    a, b = load_profile().bar_x
    return (b - a) * CANVAS_SCALE


_WIDTH = bar_pixels()


def _profile(canvas: np.ndarray, p: HudProfile, y: tuple[float, float]) -> np.ndarray:
    k = CANVAS_SCALE
    r0, r1 = int(round((y[0] - CANVAS_TOP) * k)), int(round((y[1] - CANVAS_TOP) * k))
    return canvas[r0:r1, p.bar_x[0] * k : p.bar_x[1] * k].astype(np.float32).mean(axis=0)


def _bar_profile(canvas: np.ndarray, p: HudProfile) -> np.ndarray:
    return _profile(canvas, p, (p.bar_y[0] + 1.5, p.bar_y[1] - 1.5))


def _luma(c: np.ndarray) -> np.ndarray:
    return c @ np.array([0.114, 0.587, 0.299], np.float32)


def _kinds(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """화소마다 흰색(체력), 주황색(방어력), 하늘색(보호막), 초록색(추가 생명력)인지 나눈다.

    방금 잃은 체력은 잠깐 진한 붉은색으로 남는다. 주황색과 달리 초록보다 파랑이 강하므로 채워진 것으로 세지 않는다.
    빈 칸은 반투명이라 주황색 벽 앞에서는 탁한 주황으로 보인다. 진짜 방어력은 그보다 훨씬 밝다.
    """
    b, g, r = c[..., 0], c[..., 1], c[..., 2]
    light, spread = _luma(c), c.max(axis=-1) - c.min(axis=-1)
    white = ((light >= 196) & (spread <= 95)) | ((light >= 170) & (spread <= 45))
    armor = (r >= 180) & (r - b >= 55) & (r - g >= 25) & (g - b >= 8) & ~white
    shield = (b >= 180) & (g >= 120) & (b - r >= 55) & ~white
    over = (g >= 130) & (g - r >= 30) & (g - b >= 30) & ~white
    return white, armor, shield, over


DIM, REACH = 135, 6 * CANVAS_SCALE
"""검은 선과 섞인 방어구나 보호막 칸으로 볼 가장 어두운 밝기와, 짙은 칸에서 떨어져도 되는 화소 수."""


def _close(mask: np.ndarray, gap: int) -> np.ndarray:
    """칸 사이의 검은 선처럼 짧게 끊긴 곳을 이어 준다."""
    out = mask.copy()
    idx = np.flatnonzero(mask)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= gap + 1:
            out[a:b] = True
    return out


def _mend(prof: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """체력이 많은 영웅은 칸이 2화소도 안 돼서 검은 선과 섞인 칸이 어둡게 보인다. 짙은 칸 옆에 이어진 같은 색이면 채워진 칸으로 본다.

    방금 잃은 체력의 붉은색은 초록이 적어 가려진다. 빈 칸에 비치는 배경도 탁한 주황이나 파랑일 수 있어, 짙은 칸에서 한 칸 너비(REACH)까지만 이어 간다.
    그래도 흰 칸 뒤의 배경에 끌려가는 일이 있으므로, 방어구나 보호막이 있는 영웅에게만 쓴다(Level.rich).
    """
    b, g, r = prof[:, 0], prof[:, 1], prof[:, 2]
    out = raw.copy()
    for pure, dim in (
        ((r >= 180) & (r - b >= 55) & (r - g >= 25) & (g >= 0.4 * r), (r >= DIM) & (r - b >= 0.45 * r) & (r - g >= 0.2 * r) & (g > b) & (g >= 0.4 * r)),
        ((b >= 180) & (b - r >= 55), (b >= DIM) & (b - r >= 0.45 * b) & (b - g >= 0.15 * b) & (g > r)),
    ):
        seed = np.flatnonzero(raw & pure)
        if seed.size:
            at = np.flatnonzero(dim & ~raw)
            k = np.searchsorted(seed, at) - 1
            near = (k >= 0) & (at - seed[k] <= REACH)
            out[at[near]] = True
    return out


def _filled(prof: np.ndarray, rich: bool) -> tuple[int, int, tuple[np.ndarray, ...]] | None:
    """(채워진 부분의 시작, 끝, 색 종류마다의 화소). 바가 없으면 None."""
    kinds = _kinds(prof)
    raw = kinds[0] | kinds[1] | kinds[2] | kinds[3]
    if not raw[: 5 * CANVAS_SCALE].any():
        return None
    # 칸 사이의 검은 선, 그리고 흰색과 주황색이 만나는 흐린 칸을 이어 준다
    joined = _close(_mend(prof, raw) if rich else raw, gap=5 * CANVAS_SCALE)
    start = int(np.argmax(joined))
    stop = np.flatnonzero(~joined[start:])
    end = start + int(stop[0]) if stop.size else prof.shape[0]
    return (start, end, kinds) if end - start >= 2 else None


FULL = 0.975
"""가득 찬 바는 테두리에 가려 이만큼까지 짧게 읽힌다."""


def snap(fill: float, blocks: int | None, n: int) -> float:
    """채워진 비율을 칸에 맞춘다. 칸이 끝나는 자리의 검은 선만큼 모자란 것은 가득 찬 칸으로 본다. n은 바의 화소 수.

    바의 끝은 테두리까지 겹쳐 검은 선보다 1화소 더 짧게 보인다. 그대로 두면 체력이 가득한 아나가 245로 읽힌다.
    """
    if fill >= FULL:
        return 1.0
    end, step = fill * n, n / blocks if blocks else n
    up = int(np.ceil(end / step - 1e-6)) * step
    return float(min((up if up - end <= SEPARATOR else end) / n, 1.0))


GREEN = 0.26
"""추가 체력의 가장 짙은 곳에서 빨강이 초록보다 적은 정도. 물든 흰 칸은 이보다 옅다."""
PURE, SOME, LEAST = 0.45, 0.25, 0.55
"""색이 있는 부분으로 인정하는 기준: 밝은 화소와 전체 화소 가운데 그 색의 비율, 너비(가장 촘촘한 바의 칸으로 센 수)."""


def _pools(prof: np.ndarray, end: int) -> tuple[int, int, int]:
    """(방어구, 보호막, 추가 체력)이 시작하는 화소. 순서가 정해져 있으므로 가장 잘 들어맞는 경계 세 곳을 찾는다.

    화소 하나씩 보면 흰 칸이 노을이나 하늘색 벽에 물들어 방어구나 보호막처럼 보인다. 그래서 짙은 색만 세고, 이어진 덩어리로 본다.
    """
    b, g, r = prof[:end, 0], prof[:end, 1], prof[:end, 2]
    armor = (r >= 160) & (r - b >= 70) & (g <= 0.78 * r) & (g - b >= 8)
    shield = (b >= 140) & (r <= 0.62 * b) & (g >= 0.4 * b) & (b >= g)
    over = (g >= 90) & (g - r >= 28) & (g - b >= 18)
    if over.any():
        tint = _tint(prof[:end])
        over &= (g - r >= 28 + tint) & (g - b >= 18 + tint)
    if not (armor.any() or shield.any() or over.any()):
        return end, end, end
    white = _luma(prof[:end]) >= 150
    white &= ~(armor | shield | over)
    if moved := _misplaced(over, armor | shield, prof.shape[0]):
        a, b = moved
        return _pools(prof[np.r_[:a, b:end, a:b, end : prof.shape[0]]], end)
    count = [np.concatenate([[0], np.cumsum(m)]) for m in (white, armor, shield, over)]
    ways, best = [], count[0]
    for right in count[1:]:
        gain = best - right
        top = np.maximum.accumulate(gain)
        # 점수가 같으면 가장 오른쪽을 고른다. 칸 사이의 검은 선은 왼쪽 칸에 딸린 것으로 본다
        ways.append(np.maximum.accumulate(np.where(gain == top, np.arange(end + 1), 0)))
        best = top + right
    cuts = [end, end, end]
    for k in (2, 1, 0):
        cuts[k] = int(ways[k][cuts[k + 1] if k < 2 else end])
    edges = [*cuts, end]
    bright = np.concatenate([[0], np.cumsum(prof[:end].max(axis=1) >= DIM)])
    for k in (2, 1, 0):  # 너무 좁거나 색이 드문드문한 것은 왼쪽 것의 일부다
        wide = edges[k + 1] - edges[k]
        hits = count[k + 1][edges[k + 1]] - count[k + 1][edges[k]]
        lit = bright[edges[k + 1]] - bright[edges[k]]
        if wide and (hits < max(PURE * lit, SOME * wide) or wide < LEAST * prof.shape[0] / MAX_BLOCKS):
            edges[k] = edges[k + 1]
    part = prof[edges[2] : end]
    lit = part[part[:, 1] >= 90]
    if len(part) and (not len(lit) or np.percentile(1 - lit[:, 2] / lit[:, 1], 90) < GREEN):  # 진짜 추가 체력에는 짙은 초록이 있다
        edges = [min(x, edges[2]) if x < edges[2] else end for x in edges]
    return edges[0], edges[1], edges[2]


def _misplaced(over: np.ndarray, others: np.ndarray, n: int) -> tuple[int, int] | None:
    """방어구나 보호막의 앞이나 사이에 끼어 있는 추가 체력의 (시작, 끝). 이미 맨 끝에 있으면 None."""
    at = np.flatnonzero(over)
    if not at.size or not others.any():
        return None
    # 칸 사이의 검은 선에서 끊긴 것은 한 덩어리로 보고, 가장 큰 덩어리만 옮긴다
    parts = np.split(at, np.flatnonzero(np.diff(at) > 5 * CANVAS_SCALE) + 1)
    part = max(parts, key=len)
    a, b, least = int(part[0]), int(part[-1]) + 1, LEAST * n / MAX_BLOCKS
    return (a, b) if len(part) >= least and part.size >= PURE * (b - a) and others[b:].sum() >= least else None


def _tint(prof: np.ndarray) -> float:
    """흰 칸에 비친 초록빛의 세기. 초록이 빨강과 파랑 둘 다보다 센 만큼만 센다(노란빛과 하늘빛은 0). 초록빛 배경에서는 흰 칸이 모두 추가 체력처럼 보인다.

    추가 체력은 늘 오른쪽 끝에 있으므로 왼쪽의 밝은 칸을 기준으로 삼는다. 왼쪽까지 짙은 초록이면 0이다.
    """
    left = prof[: max(prof.shape[0] // 3, 2 * CANVAS_SCALE)]
    white = left[left.min(axis=1) >= 150]
    if len(white) < 2 * CANVAS_SCALE:
        return 0.0
    b, g, r = np.median(white, axis=0)
    return max(float(min(g - r, g - b)), 0.0)


def _level(prof: np.ndarray) -> Level | None:
    got = _filled(prof, rich=False)
    if got is None:
        return None
    end = got[1]
    more = _filled(prof, rich=True)[1]
    out = _cut(prof, end)
    return replace(out, rich=_cut(prof, more)) if more != end else out


def _cut(prof: np.ndarray, end: int) -> Level:
    n = prof.shape[0]
    a, s, o = (x / n for x in _pools(prof, end))
    return Level(end / n, (a, s, o))


def read_level(canvas: np.ndarray, p: HudProfile) -> Level | None:
    """채워진 비율과 색의 경계만 읽는다. 칸을 세지 않아 read_bar보다 훨씬 빠르다."""
    return _level(_bar_profile(canvas, p))


def without_background(x: Level, armor: bool, shield: bool) -> Level:
    """이 영웅에게 없는 방어구와 보호막은 비치는 배경이다. 끝에 있으면 거기서 바가 끝난 것이고, 사이에 있으면 물든 흰 칸이다."""
    x = x.rich if x.rich and (armor or shield) else replace(x, rich=None)
    a, s, o = x.cuts
    if not shield and o > s:
        x = replace(x, fill=s, cuts=(min(a, s), s, s)) if o >= x.fill else replace(x, cuts=(a if s > a else o, o, o))
        a, s, o = x.cuts
    if not armor and s > a:
        x = replace(x, fill=a, cuts=(a, a, a)) if s >= x.fill else replace(x, cuts=(s, s, o))
    return x


def split(level: Level, hp: float, blocks: int | None, n: int) -> tuple[float, float, float]:
    """(방어구, 보호막, 추가 체력)의 비율. 경계가 칸이 끝나는 자리와 거의 같으면 거기에 맞춘다. hp는 칸에 맞춘 비율이다."""
    step = 1 / blocks if blocks else 0.0

    def edge(x: float) -> float:
        if x >= level.fill:
            return hp
        near = round(x / step) * step if step else x
        return min(near if abs(near - x) * n <= SEPARATOR + 1 else x, hp)

    a, s, o = (edge(x) for x in level.cuts)
    return max(s - a, 0.0), max(o - s, 0.0), max(hp - o, 0.0)


def _reading(level: Level, blocks: int | None) -> BarReading:
    n = _WIDTH
    hp = snap(level.fill, blocks, n)
    armor, shield, over = split(level, hp, blocks, n)
    return BarReading(
        hp=float(hp), hp_max=blocks * HP_PER_BLOCK if blocks else None, armor=float(armor), shield=float(shield), over=float(over), level=level,
    )


LEAST_LEFT = 0.45
"""줄어든 최대 체력으로 볼 가장 작은 비율."""


def with_over(base: int, over: float) -> int:
    """추가 체력까지 더한 최대 체력. over는 바 전체에서 추가 체력이 차지하는 비율이다. 재는 값이라 5 단위로 맞춘다."""
    return round(base / (1 - min(over, 0.9)) / 5) * 5


def widen(bar: BarReading, base: int, ticks: int | None) -> tuple[BarReading, int]:
    """추가 체력이 있거나 칸 수가 한계에 닿은 바의 (읽은 값, 최대 체력). base는 추가 체력을 뺀 최대 체력, ticks는 앞뒤 화면까지 보고 칸 수로 구한 최대 체력.

    칸이 정말 늘어난 것을 봤으면 그 수가 정확하다. 아니면 칸이 체력 25를 뜻하지 않으므로, 경계를 칸에 맞추지 않고 잰 비율로 구한다.
    """
    hp, level = bar.hp or 0.0, bar.level
    hp = 1.0 if hp >= FULL else hp
    armor, shield, over = split(level, hp, None, _WIDTH) if level else (bar.armor, bar.shield, bar.over)
    full = with_over(base, over)
    # 추가 체력을 뺀 나머지는 base를 넘을 수 없고, 가득 찬 바는 비율로 구한 값과 같아야 한다. 어긋나면 앞뒤 화면의 칸 수가 이 화면과 다른 것이다
    fits = (hp - over) * (ticks or 0) <= base + HP_PER_BLOCK / 2 and (hp < 1 or abs((ticks or 0) - full) < HP_PER_BLOCK / 2)
    # 최대 체력이 줄어든 동안(독트린의 구제)에는 base보다 적은 칸을 본다. 칸 수의 약수는 잘못 세기 쉬워 믿지 않는다
    less = ticks and min(base, CAPPED) > ticks >= LEAST_LEFT * base and base % ticks and ticks == bar.hp_max
    # 21칸이 꽉 찼으면 그보다 많을 수 있다. 트레이서에게 추가 체력 400쯤이 생긴 것도 21칸으로 보였다
    more = ticks == CAPPED and hp == 1 and over and full > CAPPED
    if less or ticks and ticks > base and not more and (ticks == bar.hp_max or fits):
        return replace(bar, hp_max=ticks, base=base), ticks
    return replace(bar, hp=hp, armor=armor, shield=shield, over=over, hp_max=ticks, base=base, loose=True), full


def read_bar(canvas: np.ndarray, p: HudProfile) -> BarReading:
    """체력바 한 줄을 읽는다. 남은 비율은 채워진 부분이 끝나는 위치로, 최대 체력은 칸 수로 구한다."""
    prof = _bar_profile(canvas, p)
    level = _level(prof)
    if level is None:
        return BarReading(None, None)
    light, n = _luma(prof), prof.shape[0]
    rich = _count_blocks(light, round(level.rich.fill * n)) if level.rich else None
    blocks = _count_blocks(light, round(level.fill * n))
    if rich and not blocks and (level.rich.fill - level.fill) * rich >= 2:
        return _reading(level.rich, rich)  # 더 이은 여러 칸에서도 칸 사이의 선이 들어맞으면 배경이 아니라 진짜 칸이다
    return replace(_reading(level, blocks), rich_max=rich * HP_PER_BLOCK if rich else None)


def _block_scores(light: np.ndarray, end: int) -> dict[int, tuple[float, int]]:
    """칸 수마다 (검은 선이 들어맞는 정도, 비교한 선의 수)."""
    n = light.size
    low = np.minimum(np.minimum(np.roll(light, 1), light), np.roll(light, -1))
    high = np.maximum(np.maximum(np.roll(light, 1), light), np.roll(light, -1))
    scores: dict[int, tuple[float, int]] = {}
    for blocks in range(MIN_BLOCKS, MAX_BLOCKS + 1):
        step = n / blocks
        seps = np.arange(1, blocks) * step
        seps = seps[seps < end - step * 0.4]
        if seps.size < 2:
            continue
        # 틀이 1화소쯤 밀려 있을 수 있어 조금씩 옮겨 가며 본다
        for shift in (-1.5, -0.5, 0.5):
            dark = low[np.clip(np.round(seps + shift).astype(int), 1, n - 2)]
            mid = high[np.clip(np.round(seps + shift - step / 2).astype(int), 1, n - 2)]
            # 흰 칸과 주황 칸의 밝기가 다르므로 바로 옆 칸 밝기로 나눠서 비교한다
            dip = np.clip((mid - dark) / np.maximum(mid, 40), -1, 1)
            v = float(0.5 * dip.mean() + 0.5 * np.percentile(dip, 25))
            scores[blocks] = max(scores.get(blocks, (-1.0, 0)), (v, int(seps.size)))
    return scores


def _count_blocks(light: np.ndarray, end: int) -> int | None:
    """검은 선이 가장 잘 들어맞는 칸 수. 뚜렷하지 않으면 None.

    선 5개가 우연히 맞기는 쉽지만 27개가 우연히 맞기는 어렵다. 그래서 맞는 정도에 선 개수의 제곱근을 곱해 비교한다.
    """
    scores = _block_scores(light, end)
    if not scores:
        return None
    weight = {k: v * n**0.5 for k, (v, n) in scores.items()}
    best = max(weight, key=weight.__getitem__)
    match, lines = scores[best]
    if match < MIN_MATCH or lines < MIN_LINES:
        return None
    # 배수와 약수는 선이 겹쳐서 점수가 함께 오르므로 빼고 비교한다
    rivals = [w for k, w in weight.items() if k % best and best % k]
    return best if not rivals or max(rivals) <= CLEAR_LEAD * weight[best] else None


DOWN_MAX, DOWN_RATIO = 46.0, 0.35


def is_down(canvas: np.ndarray, p: HudProfile) -> bool:
    """죽은 선수의 칸인지. 죽으면 이름칸이 새까맣게 변하고 체력바 자리에는 배경 위에 빨간 X만 남는다.

    체력바만 보면 비치는 배경을 바로 착각해 죽은 선수가 잠깐씩 살아난 것처럼 읽힌다.
    살아 있는 이름칸은 팀 색이 섞인 반투명이라 어두운 곳에서도 60보다 밝았고, 죽은 이름칸은 36을 넘지 않았다.
    화면 전체가 어두워지는 순간에 속지 않도록 바로 위 궁극기 칸의 밝기와도 견준다.
    """

    def level(x: tuple[int, int], y: tuple[int, int], q: float) -> float:
        part = canvas[(y[0] - CANVAS_TOP) * CANVAS_SCALE : (y[1] - CANVAS_TOP) * CANVAS_SCALE, x[0] * CANVAS_SCALE : x[1] * CANVAS_SCALE]
        return float(np.percentile(part.max(axis=2), q))

    a, b = p.name_y
    plate = level((2, p.slot_w - 2), (a + 3, b - 3), 25)  # 이름 글자는 흰색이므로 어두운 쪽 4분의 1만 본다
    return plate < DOWN_MAX and plate < DOWN_RATIO * level((2, p.ult_x[1] - 12), (p.tile_y[0] + 3, p.tile_y[1] - 3), 50)


UNDER_EDGE = 6


def underline(frame: np.ndarray, fit: HudFit, slot: int) -> tuple[float, float]:
    """시점 선수 칸 아래에 그려지는 주황색 띠가 (얼마나 뚜렷한지, 칸 너비에서 딱 끝나는지). 둘 다 0~1.

    띠가 반투명이라 밝은 배경에서는 색이 옅다. 바로 위아래 줄보다 얼마나 더 주황색인지로 잰다.
    지붕 끝이나 난간이 우연히 그 자리에 걸치기도 하는데, 그런 선은 칸 밖으로도 이어진다.
    """
    p = load_profile(fit.profile)
    a, b = p.underline_y
    top = a - 6
    box = (p.slot_x[slot] - UNDER_EDGE, top, p.slot_w + 2 * UNDER_EDGE, b - top + 7)
    c = fit.crop(frame, fit.group(side_of(slot)), box, 2).astype(np.float32)
    warm = c[:, :, 2] - c[:, :, 0]

    def row(y0: float, y1: float) -> np.ndarray:
        return warm[round((y0 - top) * 2) : round((y1 - top) * 2)].mean(axis=0)

    line = row(a + 0.5, b - 0.5)
    on = np.clip((line - np.maximum(row(a - 4, a - 2), row(b + 3, b + 6))) / 28.0, 0, 1)
    e = UNDER_EDGE * 2
    inside = float(on[e + 4 : -e - 4].mean())
    outside = max(float(on[: e - 3].mean()), float(on[3 - e :].mean()))
    return inside, max(inside - outside, 0.0)


def find_pov(frame: np.ndarray, fit: HudFit) -> int | None:
    """누구 시점인지 밑줄로 찾는다. 뚜렷하지 않으면 None."""
    s = np.array([underline(frame, fit, i)[0] for i in range(SLOTS)])
    i = int(np.argmax(s))
    return i if s[i] >= 0.45 and s[i] - np.delete(s, i).max() >= 0.2 else None

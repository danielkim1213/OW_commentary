"""체력만 촘촘하게 이어 붙인다. 화면에 체력바를 부드럽게 보여줄 때 쓴다.

다른 값은 초당 2번이면 넉넉하지만 체력은 그 사이에도 계속 변한다. 그래서 사이사이의 화면에서는 채워진 길이와
사망 여부만 빠르게 읽어 두고, 여기서 앞뒤의 확실한 상태(FrameState)를 기준으로 다듬는다.
사건과 해설은 전과 같이 FrameState만 쓴다. 학습할 때와 실행할 때의 입력이 달라지지 않게 하기 위해서다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .barlag import BarLag
from .heroes import default_table
from .hud.healthbar import FULL, HP_PER_BLOCK, Level, bar_pixels, is_down, read_level, snap, split, with_over, without_background
from .hud.layout import HudFit, load_profile
from .hud.skills import Tile
from .hud.reader import FrameRead
from .hud.status import Mark, read_mark
from .schema import SLOTS, FrameState, HealthSlot, HealthTrack

HEALTH_HZ = 20.0
FLICKER = 0.25
"""이 시간(초) 안에 원래 값으로 돌아온 변화는 번쩍이는 효과를 잘못 읽은 것으로 본다."""
FLICKER_BACK = 0.4
"""튄 크기의 이만큼 안쪽으로 돌아오면 제자리로 본다. 튀는 동안에도 체력은 조금씩 변하기 때문이다."""
JITTER = 0.008
"""바 끝이 1화소쯤 떨리는 것. 이보다 작은 변화는 쌓일 때까지 그대로 둔다."""
DIGITS_NEAR = 0.08
"""체력 숫자로 고친 값이 체력바와 이만큼까지 다른 것은 받아들인다."""
STEADY = 5
"""체력 종류는 앞뒤 이만큼의 화면에서 가운데 값을 쓴다. 번쩍이는 효과로 한두 장만 다른 색이 되는 일이 있다."""
FULL_JITTER = 10
"""추가 체력의 비율로 구한 최대 체력이 1화소의 떨림으로 달라지는 정도."""
EDGE_NEAR = 0.04
"""색의 경계가 늘 있던 자리에서 이만큼까지 벗어난 것은 잘못 읽은 것으로 본다. 21칸짜리 바의 한 칸보다 조금 좁다."""
EDGE_LEAST = 5
"""경계의 자리를 믿으려면 바가 가득 찬 화면이 이만큼은 있어야 한다."""
Edge = tuple[float, float]
"""바가 가득 찼을 때 (기본 체력이 끝나는 자리, 방어구가 끝나는 자리)."""
Pools = tuple[float, float, float, int]
"""(방어구, 보호막, 추가 체력, 최대 체력). 최대 체력을 모르면 0."""
NONE: Pools = (0.0, 0.0, 0.0, 0)


@dataclass
class QuickRead:
    """확실한 화면 사이에서 빠르게 읽은 체력. 칸이 실제로 보이는지는 앞뒤 화면으로 판단한다."""

    t: float
    level: list[Level | None]
    down: list[bool]
    tiles: tuple[Tile, ...] = ()
    """보고 있는 선수의 스킬 칸."""
    marks: list[Mark | None] = field(default_factory=lambda: [None] * SLOTS)
    """기절, 수면, 치유 차단 표시. 안 보이는 칸은 None."""
    pov_hp: tuple[int, int] | None = None
    """보고 있는 선수의 화면에 적힌 체력."""
    charge: int | None = None
    """화면 가운데에 적힌 레일건 충전량."""


def read_quick(t: float, frame: np.ndarray, fit: HudFit) -> QuickRead:
    p = load_profile(fit.profile)
    out = QuickRead(t, [None] * SLOTS, [False] * SLOTS)
    for i in range(SLOTS):
        if fit.sees(i):
            c = fit.canvas(frame, i)
            out.down[i] = is_down(c, p)
            out.level[i] = None if out.down[i] else read_level(c, p)
            out.marks[i] = read_mark(c, p)
    return out


def find_edges(frames: list[FrameState]) -> dict[tuple[str, int], Edge]:
    """(영웅, 최대 체력)마다 색의 경계가 있는 자리. 바는 오른쪽 끝부터 깎이므로 경계는 체력이 줄어도 움직이지 않는다.

    경계가 칸 가운데에 걸치면(마우가) 뒤에 비치는 배경에 따라 그 칸이 흰색으로도 주황색으로도 읽힌다.
    영웅 자료표의 값을 쓰지 않는 것은 옛 영상에서는 방어구의 양이 다를 수 있기 때문이다.
    """
    seen: dict[tuple[str, int], list[Edge]] = {}
    for f in frames:
        for x in f.slots:
            if x.seen and x.alive and x.hero and x.hp_max and (x.hp or 0) >= FULL and not x.over and x.armor + x.shield > 0:
                seen.setdefault((x.hero, x.hp_max), []).append((1 - x.armor - x.shield, 1 - x.shield))
    return {k: tuple(float(m) for m in np.median(v, axis=0)) for k, v in seen.items() if len(v) >= EDGE_LEAST}


def on_edges(hp: float, armor: float, shield: float, edge: Edge) -> bool:
    """색의 경계가 늘 있던 자리에 있는지. 기본 체력까지 깎였다가 보호막만 되찾은 때는 정말로 다른 자리다."""
    a, s = edge
    if armor + shield <= 0:
        return hp <= a + EDGE_NEAR
    return abs(hp - armor - shield - a) <= EDGE_NEAR and abs(hp - shield - min(s, hp)) <= EDGE_NEAR


def by_edges(hp: float, edge: Edge) -> tuple[float, float]:
    """경계의 자리로 구한 (방어구, 보호막)."""
    a, s = edge
    return max(min(hp, s) - a, 0.0), max(hp - s, 0.0)


def steady_kinds(frames: list[FrameState]) -> list[FrameState]:
    """확실한 상태의 방어구와 보호막도 같은 자리에 맞춘다."""
    edges, out = find_edges(frames), []
    for f in frames:
        slots = list(f.slots)
        for i, x in enumerate(slots):
            edge = edges.get((x.hero, x.hp_max))
            if edge and x.hp and not x.over and on_edges(x.hp, x.armor, x.shield, edge):
                armor, shield = by_edges(x.hp, edge)
                slots[i] = x.model_copy(update={"armor": round(armor, 4), "shield": round(shield, 4)})
        out.append(f.model_copy(update={"slots": slots}))
    return out


def health_track(reads: list[FrameRead], quick: list[QuickRead], frames: list[FrameState], hz: float, lag: BarLag | None = None) -> HealthTrack:
    """reads와 frames는 같은 순서의 같은 화면이다. quick은 시간 순서여야 한다."""
    slots = [_Line(hz, lag) for _ in range(SLOTS)]
    edges = find_edges(frames)
    q = 0
    for i, now in enumerate(frames):
        after = frames[i + 1] if i + 1 < len(frames) else None
        while q < len(quick) and quick[q].t <= now.t:
            q += 1
        first = q
        while q < len(quick) and (after is None or quick[q].t < after.t):
            q += 1
        between = quick[first:q]
        for s in range(SLOTS):
            edge = edges.get((now.slots[s].hero, now.slots[s].hp_max)) if now.slots else None
            # 앞뒤 화면에서 모두 같은 크기로 보였을 때만 그 사이도 보였다고 믿는다
            if not now.hud or not now.slots[s].seen or now.slots[s].hp is None:
                slots[s].stop(now.t)
            elif after is None or not after.hud or not after.slots[s].seen or abs(after.zoom - now.zoom) > 0.01:
                slots[s].add([now.t], [now.slots[s].hp], [_pools(now, s)], _by_digits(reads[i], now, s), edge)
                if between:
                    slots[s].stop(between[0].t)
            else:
                values, pools = _between(reads[i], reads[i + 1], now, after, between, s)
                slots[s].add([now.t, *(x.t for x in between)], values, pools, _by_digits(reads[i], now, s), edge)
    return HealthTrack(hz=hz, slots=[x.done() for x in slots])


def _by_digits(r: FrameRead, f: FrameState, s: int) -> bool:
    """화면 아래 체력 숫자로 정한 값인지. 바로 읽은 것보다 정확하다."""
    return f.pov == s and r.pov_hp is not None and r.pov_hp[1] > 0 and f.slots[s].hp == round(r.pov_hp[0] / r.pov_hp[1], 3)


def _pools(f: FrameState, s: int) -> Pools:
    x = f.slots[s]
    return x.armor, x.shield, x.over, x.hp_max or 0


def _between(
    ra: FrameRead, rb: FrameRead, a: FrameState, b: FrameState, quick: list[QuickRead], s: int
) -> tuple[list[float], list[Pools]]:
    """a의 값과, b 직전까지 사이사이의 (체력, 체력 종류)."""
    x, y = a.slots[s], b.slots[s]
    if x.alive is False and y.alive is False:
        return [0.0] * (len(quick) + 1), [NONE] * (len(quick) + 1)
    hero, size = default_table().get(x.hero or y.hero), bar_pixels()
    levels = [None if q.down[s] else q.level[s] for q in quick]
    if hero:
        levels = [v and without_background(v, hero.armor > 0, hero.shield > 0) for v in levels]

    # (상태, 그 화면의 바). 추가 체력이 있는 동안에는 최대 체력도 칸 수도 다를 수 있어, 있는 화면은 있는 화면끼리 견준다
    ends = (x, ra.slots[s].bar), (y, rb.slots[s].bar)

    def near(v: Level):
        return ends if (x.over > 0) == (v.cuts[2] < v.fill) else ends[::-1]

    def blocks(v: Level) -> int | None:
        ticks = next((b.hp_max for f, b in near(v) if f.hp_max), None)
        return ticks // HP_PER_BLOCK if ticks else None

    def kinds(v: Level) -> Pools:
        f, bar = near(v)[0]
        hp, over = exact(v.fill, blocks(v)), v.cuts[2] < v.fill
        full = f.hp_max or 0
        if over and (bar.loose or not f.over):  # 칸이 체력 25를 뜻하지 않는다
            out = split(v, hp, None, size)
            base = bar.base or full
            return *out, with_over(base, out[2]) if base else 0
        if not over and f.over:
            full = bar.base or 0  # 앞뒤에 모두 추가 체력이 있는데 이 순간만 안 보인다
        return *split(v, hp, None if bar.loose else blocks(v), size), full

    def exact(fill: float | None, n: int | None) -> float | None:
        if fill is None or fill >= FULL:
            return fill and 1.0
        return snap(fill, n, size)

    pools = [_pools(a, s)]
    for v in levels:
        pools.append(kinds(v) if v else pools[-1])
    return _values(ra, rb, a, b, s, [v and exact(v.fill, blocks(v)) for v in levels], lambda f, n: exact(f, n and n // HP_PER_BLOCK)), pools


def _values(ra: FrameRead, rb: FrameRead, a: FrameState, b: FrameState, s: int, seen: list[float | None], exact) -> list[float]:
    x, y = a.slots[s], b.slots[s]
    if x.alive is False:
        # 되살아나는 순간을 뒤에서부터 찾는다. 그 앞에서 읽힌 값은 비치는 배경이다
        gone = max((k for k, v in enumerate(seen) if v is None), default=-1)
        return [0.0] + [0.0 if k <= gone else v for k, v in enumerate(seen)]
    if y.alive is False:
        gone = min((k for k, v in enumerate(seen) if v is None), default=len(seen))
        seen = [0.0 if k >= gone else v for k, v in enumerate(seen)]
    # 체력 숫자까지 보고 정한 앞뒤 값이 더 정확하다. 바가 그대로면 그 값을 쓴다
    sure = [
        (exact(r.slots[s].bar.fill, r.slots[s].bar.hp_max), f.hp) for r, f in ((ra, x), (rb, y))
        if f.alive and f.hp is not None and r.slots[s].bar.fill is not None
    ]
    out: list[float] = [1.0 if x.hp >= FULL and not _by_digits(ra, a, s) else x.hp]
    for v in seen:
        if v is None:
            out.append(out[-1])
            continue
        out.append(next((hp for near, hp in sure if v > 0 and abs(near - v) <= 0.005 and abs(hp - v) <= DIGITS_NEAR), v))
    return out


class _Line:
    """선수 한 명의 체력. 이어지는 동안 모아 두었다가 끊길 때 다듬는다."""

    def __init__(self, hz: float, lag: BarLag | None = None):
        self.hz = hz
        self.lag = lag if hz == HEALTH_HZ else None  # 이 간격으로만 가르쳤다
        self.out = HealthSlot()
        self._t: list[float] = []
        self._v: list[float] = []
        self._p: list[Pools] = []
        self._e: list[Edge | None] = []
        self._sure: set[int] = set()

    def add(self, t: list[float], v: list[float], pools: list[Pools] | None = None, sure: bool = False, edge: Edge | None = None) -> None:
        """sure면 첫 값은 다듬지 않고 그대로 쓴다."""
        if sure:
            self._sure.add(len(self._v))
        self._t += t
        self._v += v
        self._p += pools or [NONE] * len(v)
        self._e += [edge] * len(v)

    def stop(self, t: float) -> None:
        self._flush()
        self._put(t, -1)

    def done(self) -> HealthSlot:
        self._flush()
        return self.out

    def _flush(self) -> None:
        fixed = [bool(e and v and not p[2] and on_edges(v, p[0], p[1], e)) for v, p, e in zip(self._v, self._p, self._e)]
        half = STEADY // 2
        values, pools = _calm(self._t, self._v, self._sure), _steady(self._p)
        if self.lag and values:
            ticks = np.array([int(t * self.hz + 1e-6) for t in self._t])
            fixed_v = self.lag.fix(ticks, np.array(self._v), np.array(values), np.array([p[3] for p in pools]))
            values = [v if i in self._sure else float(x) for i, (v, x) in enumerate(zip(values, fixed_v))]
        for i, (t, v, p, e) in enumerate(zip(self._t, values, pools, self._e)):
            around = fixed[max(i - half, 0) : i + half + 1]
            if e and not p[2] and sum(around) * 2 > len(around):
                p = (*by_edges(v, e), 0.0, p[3])
            self._put(t, round(v * 1000), p)
        self._t, self._v, self._p, self._e, self._sure = [], [], [], [], set()

    def _put(self, t: float, v: int, p: Pools = NONE) -> None:
        """값이 달라질 때만 적는다. 체력은 대부분의 시간 동안 그대로라 파일이 작아진다."""
        k, o = int(t * self.hz + 1e-6), self.out
        was = o.pools[-1] if o.pools else (0, 0, 0)
        new = tuple(round(x * 1000) for x in p[:3]) if v > 0 else (0, 0, 0)
        full, had = int(p[3]) if v > 0 else 0, o.full[-1] if o.full else 0
        if had and new[2] and was[2] and abs(full - had) <= FULL_JITTER:
            full = had
        # 1화소의 떨림은 그대로 두되, 없어진 것은 바로 없앤다
        new = tuple(b if abs(a - b) <= JITTER * 1000 and bool(a) == bool(b) else a for a, b in zip(new, was))
        spare = sum(new) - max(v, 0)
        if spare > 0:
            fixed = list(new)
            for i in (2, 1, 0):
                cut = min(spare, fixed[i])
                fixed[i], spare = fixed[i] - cut, spare - cut
            new = tuple(fixed)
        if o.hp and o.hp[-1] == v and new == was and full == had:
            return
        if o.at and o.at[-1] == k:
            o.hp[-1], o.pools[-1], o.full[-1] = v, new, full
        else:
            o.at.append(k)
            o.hp.append(v)
            o.pools.append(new)
            o.full.append(full)


def _steady(p: list[Pools]) -> list[Pools]:
    if len(p) < STEADY:
        return p
    a, half = np.array(p), STEADY // 2
    return [tuple(x) for x in np.median(np.stack([np.pad(a, ((half, half), (0, 0)), "edge")[i : i + len(p)] for i in range(STEADY)]), axis=0)]


def _stays_below(t: list[float], v: list[float], j: int, base: float) -> bool:
    """j부터 한동안 계속 base보다 낮은지. 맞는 도중에 밝은 벽이 비치면 잠깐 가득 찬 것처럼 보였다가 더 낮은 값으로 이어진다.

    한두 화면만 낮은 것은 그 화면을 잘못 읽은 것이고, 가득 찬 쪽이 맞다.
    """
    k = j
    while k < len(v) and t[k] - t[j] <= FLICKER:
        if v[k] >= base:
            return False
        k += 1
    return True


def _calm(t: list[float], v: list[float], sure: set[int] = frozenset()) -> list[float]:
    """잠깐 튀었다가 제자리로 돌아온 값과 1화소의 떨림을 지운다. 죽거나 되살아난 것(0)과 sure는 건드리지 않는다."""
    out = list(v)
    for i in range(1, len(out)):
        base = out[i - 1]
        jump = abs(out[i] - base)
        if not base or not out[i] or i in sure:
            continue
        if jump <= JITTER:
            out[i] = base
            continue
        for j in range(i + 1, len(out)):
            if t[j] - t[i] > FLICKER or not out[j]:
                break
            if abs(out[j] - base) <= jump * FLICKER_BACK or out[i] >= FULL and out[j] < base and _stays_below(t, out, j, base):
                out[i:j] = [base] * (j - i)
                break
    return out

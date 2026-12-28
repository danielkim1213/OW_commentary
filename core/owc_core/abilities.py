"""한 선수의 스킬 칸을 시간 순서로 이어 스킬 사용과 특전을 알아낸다.

한 장씩 읽은 값은 배경이 비치거나 번쩍이는 효과로 가끔 틀린다. 그래서 앞뒤가 이어지는 것만 쓴다.
- 쓸 수 있던 칸이 내려앉으면 쓴 것이다. 충전식은 남은 횟수가 줄어야 쓴 것이다.
- 남은 시간이 갑자기 늘면 그 사이에 다시 쓴 것이다.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from .explain import explain
from .hud.abilities import TileState

HOLD = 2
"""바뀐 상태가 이만큼 거듭 보여야 믿는다."""
GAP = 2.0
"""읽지 못한 시간이 이보다 길면 앞뒤를 잇지 않는다."""
AGAIN = 1.6
"""남은 시간이 예상보다 이만큼 늘면 다시 쓴 것으로 본다."""
LIT = 0.5
"""다시 쓴 스킬이 이보다 짧게 켜져 있었으면 켜 두는 스킬로 보지 않는다(초)."""
GLARE = 3.0
SHORT = 3.5
"""이보다 짧은 대기는 숫자가 두어 번만 바뀌어, 다시 써도 숫자로는 티가 안 난다(초)."""
SPLIT = 0.35
EARLY = 3.0
"""영웅이 바뀐 때는 이만큼 늦게 알 수 있다(초)."""
UNKNOWN = 5.0
"""대기시간을 한 번도 못 잰 칸에 어림으로 쓰는 값."""
UNSEEN = 6.0
"""쓰는 순간을 놓쳤을 때, 대기가 시작된 때에서 이만큼 앞까지 칸이 쓸 수 있던 모습을 찾는다(초)."""
TICK = 0.4
"""숫자가 바뀐 순간으로 보려면 앞뒤를 이 안에 봐야 한다(초)."""
STEP = 0.3
"""숫자가 바뀐 순간이 이만큼 앞당겨지면 대기시간이 줄어든 것이다(초). 1초에 여섯 번 보므로 그 안의 차이는 재는 오차다."""
MOVED = 0.6
"""끝나는 때가 이만큼 앞당겨지면 도중에 줄어든 것으로 본다(초)."""
ROUGH = 0.8
"""숫자로 잰 대기시간은 이만큼 틀릴 수 있다(초). 짧은 스킬은 읽을 숫자가 몇 개뿐이다."""
SCALE = 1.015
"""차오르는 높이로 잰 시간은 칸 테두리 때문에 조금 짧게 나온다."""


@dataclass(frozen=True)
class Look:
    """한 시각에 한 칸을 읽은 것."""

    t: float
    state: TileState | None
    fill: float | None = None
    number: int | None = None
    """칸에 적힌 남은 초. 숫자가 없으면 0, 알아보지 못했으면 None."""
    charges: int | None = None


@dataclass
class Use:
    """스킬을 한 번 쓴 것."""

    t: float
    until: float | None = None
    """켜 두는 스킬이 꺼진 때."""
    back: float | None = None
    """다시 쓸 수 있게 된 때. 충전식은 비워 둔다."""
    cooldown: float | None = None
    """이번에 잰 재사용 대기시간(초). 늘 짧게 해 주는 특전은 그대로 드러나고, 도중에 줄어든 만큼은 moves에 있다."""
    left: int | None = None
    """충전식이면 쓰고 난 뒤 남은 횟수."""
    gains: tuple[float, ...] = ()
    """충전식이면 다음에 쓰기 전까지 횟수가 하나씩 늘어난 때."""
    moves: tuple[tuple[float, float], ...] = ()
    counted: float | None = None
    """남은 초가 처음 또렷이 적힌 때. 대기는 늦어도 이때부터 돈다."""
    shown: int | None = None
    """대기하는 동안 적힌 가장 큰 초. 빨리 도는 것(5부터 빨리 센다)과 정말 짧은 것(2부터 센다)을 가린다."""
    """도중에 대기시간이 줄었으면 (그때부터, 끝나는 때)들. 충전식은 다 쓴 동안의 것이다."""


def _phase(x: Look) -> str | None:
    """up: 쓸 수 있음, on: 켜져 있음, down: 대기 중."""
    if x.state is TileState.READY:
        return "up"
    if x.state is TileState.ACTIVE:
        return "down" if x.number else "on"
    if x.state is TileState.COOLING:
        # 대기 중이면 반드시 숫자가 있다. 숫자가 없는데 색이 차 보이면 배경이거나 켜져 있는 칸이다
        return "down" if x.number != 0 else "on" if (x.fill or 0) > 0.9 else None
    if x.state is TileState.BLOCKED:
        return None if x.number is None else "down" if x.number else "up"
    return "down" if x.number else None  # 모양은 몰라도 숫자가 보이면 대기 중이다


def _steady(seq: list[tuple[float, str | int]]) -> list[tuple[float, str | int]]:
    """HOLD번 이어지지 않은 값은 버린다."""
    out, i = [], 0
    while i < len(seq):
        j = i
        while j < len(seq) and seq[j][1] == seq[i][1]:
            j += 1
        if j - i >= HOLD:
            out += seq[i:j]
        i = j
    return out


def is_charged(looks: list[Look]) -> bool:
    n = sum(x.charges is not None for x in looks)
    return n > 0.5 * sum(x.state is not None for x in looks)


def find_uses(looks: list[Look]) -> list[Use]:
    """시간 순서로 읽은 한 칸에서 스킬을 쓴 때를 찾는다. 같은 영웅을 하는 동안의 것만 넘겨야 한다."""
    return _by_charges(looks) if is_charged(looks) else _settled(_by_state(looks), looks)


def _lengths(uses: list[Use]) -> Callable[[float], list[float]]:
    """그 무렵 이 칸에서 잰 대기시간들. 특전이나 옆으로 밀린 칸 때문에 도중에 달라질 수 있다."""
    told = [(u.t, u.cooldown) for u in uses if u.cooldown]
    sure = {u.cooldown for u in uses if u.cooldown and u.shown and abs(u.cooldown - u.shown) <= 0.5}
    memo: dict[int, list[float]] = {}

    def near(t: float) -> list[float]:
        k = int(t // 5)
        if k not in memo:
            v = [c for _, c in sorted(told, key=lambda q: abs(q[0] - t))[:7]]
            out: list[float] = []
            for c in v:
                same = [d for d in v if abs(c - d) < 0.5]
                if (len(same) >= 2 or c in sure) and not any(abs(c - o) < 0.5 for o in out):
                    out.append(float(np.median(same)))
            memo[k] = out or [float(np.median(v))]
        return memo[k]

    return near


def _settled(first: list[Use], looks: list[Look]) -> list[Use]:
    """규칙으로 찾은 것에서 대기시간의 길이만 배우고, 언제 쓰고 돌아왔는지는 본 것 전체를 가장 잘 설명하는 순서로 다시 정한다."""
    if not first:
        return first
    if any(u.cooldown for u in first):
        near = _lengths(first)
    elif any(x.number for x in looks):
        # 끝까지 제대로 센 적이 없으면(여우길에서 한 번만 썼다) 적힌 가장 큰 초를 길이로 본다
        told = Counter(x.number for x in looks if x.number and x.state is TileState.COOLING or x.number and x.state is TileState.BLOCKED)
        most = max((n for n, k in told.items() if k >= 3), default=0)
        if sum(told.values()) < 8 or most < 2 or told[most - 1] < 2:
            return first
        near = lambda _t: [float(most)]
    else:
        near = lambda _t: [UNKNOWN]
    # 켜진 동안이 긴데도 누른 때부터 대기시간만큼 지나 돌아왔으면, 쓰는 중에도 대기시간이 도는 스킬이다
    long = [(u.until - u.t, abs(u.back - u.t - u.cooldown) < 0.7 < abs(u.back - u.until - u.cooldown)) for u in first if u.cooldown and u.until and u.back and u.until - u.t > 0.9]
    glow = max(x for x, _ in long) if len(long) >= 3 and np.mean([same for _, same in long]) > 0.6 else 0.0
    path = explain(looks, near, hold=float(np.mean([u.cooldown is None for u in first])) > 0.5, glow=glow)
    times, ticks = [x.t for x in looks], _ticks(looks)
    marks = [t for t, _ in ticks]
    out: list[Use] = []
    now: Use | None = None
    steps: list[tuple[float, float]] = []  # 대기 중 (그때부터, 끝나는 때). 맞히거나 여우길이면 앞당겨지고, 라운드가 끝나 느려지면 늦춰진다
    prev, end = "R", None

    def close(t: float, wiped: bool = False) -> None:
        """이번에 쓴 것이 끝났다. wiped는 대기가 남았는데 갑자기 쓸 수 있게 된 것."""
        nonlocal now
        if now is None:
            return
        if not steps:
            now.until = now.back = round(t, 2)
            now = None
            return
        fine = _finest(steps, ticks[bisect_left(marks, steps[0][0] - 0.2) : bisect_right(marks, steps[-1][1] + 0.4)], looks[bisect_left(times, steps[0][0]) : bisect_right(times, max(t, steps[-1][1]))])
        a = now.until or now.t
        if t < fine[-1][1] - 0.2:
            # 쓸 수 있는 모습을 본 때보다 늦게 끝났을 수는 없다. 남은 초가 있다가 갑자기 돌아온 것이면 그 순간에 끝난 것이다
            b, e = (t, t) if wiped else steps[-1]
            fine.append((round(max(b, fine[-1][0] + 0.1), 2), round(min(e, t), 2)))
        now.back = fine[-1][1]
        whole = fine[0][1]
        counted = any(x.number for x in looks[bisect_left(times, a) : bisect_right(times, now.back)])
        if len(fine) == 1 and not counted and whole - a < 2:
            # 남은 초가 적힌 적이 없으면 대기한 것이 아니라 켜 둔 칸이 흐려졌던 것이다. 들고 있던 방벽은 그동안에도 켜져 있었다
            now.until = now.back
        elif len(fine) == 1 and whole - a <= 0.4:
            now.until = now.until or now.back
        else:
            # 끝나고부터 도는 스킬과 누르고부터 도는 스킬이 있어 둘 다 견준다. 알던 길이와 다르면 이번에 잰 것을 쓴다
            off, c = min((abs(whole - x - c), c) for c in near(now.t) for x in {now.t, a})
            now.cooldown = round(c if off <= 0.5 else max(whole - a, 0.1), 1)
            now.counted = next((x.t for x in looks[bisect_left(times, a) : bisect_right(times, now.back)] if x.number and x.state in (TileState.COOLING, TileState.BLOCKED) and -0.4 <= x.number - (whole - x.t) <= 1.3), None)
        now.moves = tuple(fine) if len(fine) > 1 else ()
        if glow:
            # 켜진 채로 대기시간이 돈다. 다른 스킬 때문에 잠깐 막혀 숫자가 보여도 다시 켜지면 아직 쓰는 중이다
            stop = min(now.t + glow + 0.5, now.back - 0.8)
            shine = [x.t for x in looks[bisect_left(times, now.t) : bisect_right(times, stop)] if x.state is TileState.ACTIVE and not x.number]
            now.until = round(shine[-1] + 0.1, 2) if len(shine) >= 2 else None
        now = None

    for t, s, e in path:
        again = s == "D" and prev == "D" and e > end + 0.35
        if s == "R":
            if prev != "R":
                close(t, prev == "D" and end - t > 0.3)
        elif prev == "R" or again or s == "L" and prev == "D":
            if prev == "D":
                close(t, end - t > 0.3)
            now, steps = Use(round(t, 2)), []
            out.append(now)
        if s == "D":
            if prev == "L" and now is not None:
                now.until = round(t, 2)
            if not steps or abs(e - steps[-1][1]) > 0.25:
                steps.append((t, e))
        prev, end = s, e
    if now is not None:
        close(path[-1][0] if end is None else max(path[-1][0], end + 1))
        if prev == "L":
            out[-1].back = None  # 끝나는 것을 못 봤다

    def shown(u: Use) -> bool:
        """쓴 흔적(켜진 칸이나 남은 초)이 있는가. 칸이 잠깐 흐려졌을 뿐인 것을 가린다."""
        part = looks[bisect_left(times, u.t) : bisect_right(times, u.back if u.back is not None else times[-1])]
        return any(x.number or x.state is TileState.ACTIVE for x in part)

    out = [u for u in out if shown(u)]
    for k, u in enumerate(out):
        # 칸이 안 보이던 사이에 썼으면 처음 보인 때가 아니라, 남은 초에서 거꾸로 센 때가 쓴 때다
        i = bisect_left(times, u.t)
        if u.until is not None and u.until - u.t > 0.3 or u.back is None or u.cooldown is None or any(x.state or x.number is not None for x in looks[max(i - 6, 0) : i]):
            continue
        whole = u.moves[0][1] if u.moves else u.back
        full = min(near(u.t), key=lambda c: abs(u.cooldown - c)) if u.cooldown else 0.0
        if full - (whole - u.t) > 0.6:
            before = [x.t for x in looks[:i] if x.state is TileState.READY]
            least = max(before[-1] if before else 0.0, out[k - 1].back or 0.0 if k else 0.0)
            u.t, u.until, u.cooldown = round(max(whole - full, least, 0.0), 2), None, round(full, 1)
    return out


def _finest(steps: list[tuple[float, float]], ticks: list[tuple[float, float]], looks: list[Look]) -> list[tuple[float, float]]:
    """대기 중 (그때부터, 끝나는 때)를 숫자가 바뀐 순간으로 곱게 다듬는다. steps는 어림한 순서.

    숫자가 바뀐 순간이 가장 정확하지만 못 읽은 숫자가 많으면 어림이 낫다. 만들어 본 것 가운데 적힌 초와 가장 잘 맞는 것을 쓴다.
    """

    def at(t: float, way: list[tuple[float, float]]) -> float:
        return next((e for a, e in reversed(way) if a <= t), way[0][1])

    told = [(a, e) for a, e in ticks if abs(e - at(a + 0.2, steps)) <= 1.1]
    told = [x for k, x in enumerate(told) if len(told) == 1 or any(0 <= j < len(told) and abs(told[j][1] - x[1]) <= 0.65 for j in (k - 1, k + 1))]
    told = [x for k, x in enumerate(told) if not (0 < k < len(told) - 1 and x[1] < min(told[k - 1][1], told[k + 1][1]) - STEP)]

    rough = []
    for k, (a, e) in enumerate(steps):
        b = steps[k + 1][0] if k + 1 < len(steps) else np.inf
        near = [x for t, x in told if a - 0.2 <= t <= b and abs(x - e) <= 0.8]
        rough.append((a, float(np.median(near[-3:] if k + 1 == len(steps) else near)) if near else e))

    def follow(marks: list[tuple[float, float]]) -> list[tuple[float, float]]:
        out, same = [rough[0]], [rough[0][1]]
        for a, e in marks:
            if abs(e - float(np.median(same))) > STEP:
                out.append((a, e))
                same = [e]
            else:
                same.append(e)
                out[-1] = (out[-1][0], float(np.median(same)))
        return out

    def every() -> list[tuple[float, float]]:
        """여우길에서는 두 배로 빨리 돈다. 숫자가 바뀔 때마다, 그리고 그 사이에서도 조금씩 앞당긴다."""
        out = [rough[0]]
        if ticks and ticks[0][0] - rough[0][0] < 1.2:
            out[0] = (rough[0][0], max(rough[0][1], ticks[0][1]))
        for (a0, e0), (a, e) in zip([out[0], *ticks], ticks):
            if e0 - e > 0.3 and a - a0 < 1.5:
                out.append(((a0 + a) / 2, (e0 + e) / 2))
            if abs(e - out[-1][1]) > 0.12:
                out.append((a, e))
        return out

    def wrong(way: list[tuple[float, float]]) -> float:
        miss = 0.0
        for x in looks:
            left = at(x.t, way) - x.t
            if x.number:
                miss += left > x.number + 0.15 or left < x.number - 1.15
            elif x.state is TileState.READY:
                miss += left > 0.15
        return miss + 0.4 * len(way)

    ways = [rough, follow(told), follow(sorted([*told, *(s for s in rough[1:] if all(abs(s[0] - a) > 0.7 for a, _ in told))])), every()]
    return [(round(a, 2), round(e, 2)) for a, e in min(ways, key=wrong)]


def _by_charges(looks: list[Look]) -> list[Use]:
    seq = _steady([(x.t, x.charges) for x in looks if x.charges is not None])
    out: list[Use] = []
    for (t0, a), (t1, b) in zip(seq, seq[1:]):
        if t1 - t0 > GAP:
            if b > a and out:  # 못 본 사이에 찼다. 라운드가 바뀌면 모두 차 있다
                out[-1].gains += (round(t1, 2),) * (b - a)
            continue
        for k in range(a - b):
            out.append(Use(round(t1, 2), left=a - 1 - k))
        if b > a and out:
            out[-1].gains += (round(t1, 2),) * (b - a)
    _follow_charges(out, looks)
    return out


def _remaining(x: Look, total: float | None) -> float | None:
    """남은 시간 어림. 숫자는 올림이라 반 초쯤 뺀다."""
    if x.number:
        return x.number - 0.5
    if x.fill is not None and total:
        return (1 - x.fill) * total
    return None


def unmask(looks: list[Look]) -> list[Look]:
    """흰 바닥 앞에서는 대기 중인 칸도 쓸 수 있는 칸처럼 하얗다. 거기 적힌 숫자가 앞이나 뒤의 카운트다운과 이어지면 대기 중인 것이고, 아니면 그림을 숫자로 잘못 본 것이다."""
    out = list(looks)
    n = len(looks)
    white = [x.state is TileState.READY for x in looks]
    i = 0
    while i < n:
        if not white[i]:
            i += 1
            continue
        j = i
        while j < n and white[j]:
            j += 1
        # 바로 앞뒤에서 제대로 읽은 숫자가 가리키는, 대기가 끝나는 때
        ends = [x.t + x.number - 0.5 for part in (looks[max(i - 6, 0) : i], looks[j : j + 6]) for x in part if x.number and (abs(x.t - looks[i].t) <= 1 or abs(x.t - looks[j - 1].t) <= 1)]
        for k in range(i, j):
            x = looks[k]
            hidden = bool(x.number) and sum(abs(x.t + x.number - 0.5 - e) <= 1.1 for e in ends) >= 2
            out[k] = replace(x, state=None) if hidden else replace(x, number=0)
        i = j
    return out


def _drop_glare(looks: list[Look]) -> list[Look]:
    """대기하던 칸이 밝은 배경 때문에 잠깐 쓸 수 있는 것처럼 보인 것을 뺀다. 앞뒤 숫자가 같은 대기를 가리키면 그 사이에는 쓸 수 없었다."""
    told = [i for i, x in enumerate(looks) if x.number and x.state is not TileState.READY]
    ends = [looks[i].t + looks[i].number - 0.5 for i in told]
    drop: set[int] = set()

    def filled(part: list[Look]) -> Look | None:
        return next((x for x in part if x.state is TileState.COOLING and x.fill is not None and x.number), None)

    def goes_on(a: Look | None, b: Look | None) -> bool:
        """같은 대기라면 그동안 칸이 그만큼 더 차올랐어야 한다. 도로 낮아졌거나, 금방 차는 칸이 덜 찼으면 그 사이에 다시 쓴 것이다."""
        if a is None or b is None:
            return True
        total = max(b.number - 0.5, 0.5) / max(1 - b.fill, 0.05)
        return b.fill > a.fill + (0.4 * (b.t - a.t) / total - 0.05 if total <= SHORT else -0.1)

    for k in range(1, len(told) - 2):
        i, j = told[k], told[k + 1]
        # 숫자 하나를 잘못 읽은 것에 속지 않게 앞뒤로 둘씩 본다
        if j - i > 1 and looks[j].t - looks[i].t <= GLARE and np.ptp(ends[k - 1 : k + 3]) <= 1.3:
            if goes_on(filled(looks[max(i - 5, 0) : i + 1][::-1]), filled(looks[j : j + 4])):
                drop.update(range(i + 1, j))
    return [x for i, x in enumerate(looks) if i not in drop]


def _restarts(uses: list[Use], looks: list[Look]) -> list[Use]:
    """거의 다 찬 칸이 바로 다시 낮은 데서 차오른다. 돌아오자마자 또 쓴 것인데, 대기가 2초쯤으로 짧으면 숫자만으로는 티가 안 난다."""
    cool = [i for i, x in enumerate(looks) if x.fill is not None and (x.state is TileState.COOLING or x.state is TileState.ACTIVE and x.number == 0)]
    out: list[Use] = []
    for h, i, j, k in zip(cool, cool[1:], cool[2:], cool[3:]):
        a, b, c, d = looks[h], looks[i], looks[j], looks[k]
        ending = any(x.number == 1 and b.t - x.t < 1 for x in looks[max(i - 6, 0) : i + 1])
        rose = b.state is TileState.ACTIVE or b.t - a.t < 1 and a.fill >= 0.65 and b.fill >= max(0.8, a.fill - 0.03)
        # 높이가 딱 0인 것은 배경 때문에 못 읽은 것이다
        if not (ending and rose and c.t - b.t < 1.5 and d.t - c.t < 1 and 0.03 < c.fill <= 0.5 and c.fill - 0.03 <= d.fill <= 0.65):
            continue
        done = max([m for m in range(i, j) if looks[m].number in (0, 1) or looks[m].state in (TileState.ACTIVE, TileState.READY)], default=i)
        t = looks[done + 1].t
        if any(x.number and x.number >= 2 for x in looks[done + 1 : k + 3]) and not any(abs(u.t - t) < 0.9 for u in uses + out):
            out.append(Use(round(t, 2)))
    return out


def _by_state(looks: list[Look]) -> list[Use]:
    every, looks = looks, _drop_glare(looks)
    seq = [(x, p) for x in looks if (p := _phase(x))]
    keep = {i for i, _ in _steady([(i, p) for i, (_, p) in enumerate(seq)])}
    # 다 돌면 칸이 번쩍이고 쓸 수 있게 된다. 번쩍인 바로 뒤라면 한 번만 보여도 쓸 수 있던 것이다(궁극기를 켠 윈스턴은 2초마다 다시 뛴다)
    flash: set[int] = set()
    for i, (x, p) in enumerate(seq):
        if p == "up" and i not in keep and i and seq[i - 1][1] == "on":
            j = next((j for j in range(i - 1, -1, -1) if seq[j][1] != "on"), None)
            if j is not None and seq[j][1] == "down" and x.t - seq[j][0].t <= 1.2:
                flash.add(i)
    seq = [x for i, x in enumerate(seq) if i in keep or i in flash]
    out: list[Use] = []
    times = [x.t for x in looks]
    now: Use | None = None
    last: Look | None = None
    prev = None
    end: float | None = None
    top = 0.0  # 이번 대기 동안 칸이 가장 많이 차오른 높이
    said = 0  # 이번 대기에서 마지막으로 읽은 믿을 만한 초
    lost = False  # 한동안 못 봤고, 그 뒤로 아직 숫자를 읽지 못했다
    cooled = False  # 이번에 쓴 뒤로 대기 중인 모습을 봤다
    lit: Look | None = None  # 대기하던 칸이 다시 켜졌다. 바로 또 쓴 것인지, 다 차서 번쩍인 것인지는 다음 모습을 봐야 안다
    fell: Look | None = None  # 다시 켜진 뒤 처음 대기로 보인 때
    for x, p in seq:
        near, odd = last is not None and x.t - last.t <= GAP, False
        if not near:
            top, said, lost = 0.0, 0, True  # 못 본 사이에 다시 썼을 수 있다
            lit = fell = None
        if p == "on" and near and cooled and lit is None:
            lit = x
        if p == "up":
            if now is not None and near:
                if prev == "on" and not cooled:
                    now.until = now.until or round(x.t, 2)
                now.back = round((lit or x).t, 2)
            now, end, cooled, lit, fell = None, None, False, None, None
        elif prev == "up" and near:
            # 누른 직후에는 칸이 옅게 비쳐 못 읽는 일이 많다. 쓸 수 있던 마지막 모습 바로 다음을 쓴 때로 본다
            now = Use(round(times[bisect_right(times, last.t)], 2))
            out.append(now)
            end, cooled, lit, fell = None, False, None, None
        elif p == "down" and lit is not None:
            fell = fell or x
            if x.number:
                if end is None or x.t + x.number - 0.5 - end > AGAIN:
                    # 대기가 끝나자마자 또 썼다. 켜진 때가 쓴 때다
                    if now is not None:
                        now.back = round(lit.t if end is None or lit.t - end < 1 else end, 2)
                    now = Use(round(lit.t, 2), until=round(fell.t, 2) if fell.t - lit.t >= LIT else None)
                    out.append(now)
                    end, top, said, lost = None, 0.0, 0, False
                lit = fell = None
        elif p == "down" and prev == "on" and near and now is not None and not cooled:
            now.until = round(x.t, 2)
            end = None
        cooled = cooled or p == "down"
        if p == "down":
            left = _remaining(x, None)
            if left is not None:
                e = x.t + left
                # 칸이 차오른 높이가 그대로 이어지면 숫자를 잘못 읽은 것이다(그림과 겹친 9가 23으로 보인다)
                # 라운드가 끝나 화면이 느려지면 초가 늦게 줄 뿐 커지지는 않는다
                same = top > 0 and x.fill is not None and x.fill > top - 0.05 or bool(x.number) and x.number <= said
                odd = end is not None and e - end > AGAIN
                if odd and same:
                    pass
                elif odd and near and left > 1.5:
                    # 대기가 끝나자마자 다시 써서 쓸 수 있던 순간을 놓쳤다
                    if now is not None:
                        now.back = round(end, 2)
                    now = Use(round(x.t, 2))
                    out.append(now)
                    end, odd, lost = e, False, False
                else:
                    end = e if end is None else min(end, e) if e < end - 0.7 else end
                    lost = lost and odd
        top = 0.0 if p != "down" or now is not None and x.t == now.t else top if odd or lost else max(top, x.fill or 0) if x.state is TileState.COOLING else top
        said = 0 if p != "down" else said if odd else x.number or said
        last, prev = x, p
    out = sorted([*out, *_restarts(out, every)], key=lambda u: u.t)
    for u, z in zip(out, out[1:]):
        if u.back is not None and u.back > z.t:
            u.back = None
    _measure(out, looks)
    if hidden := _hidden(out, looks):
        out = sorted([*out, *hidden], key=lambda u: u.t)
        _measure(out, looks)
    out = [u for u in _one_piece(out) if not _groundless(u, looks, times)]
    for u in out:
        if u.cooldown is None and u.until is None and u.back is not None:
            part = looks[bisect_left(times, u.t) : bisect_left(times, u.back)]
            # 숫자가 한 번도 없었으면 대기한 것이 아니라 켜 두었던 것이다(들고 있던 방패)
            if any(x.state is TileState.ACTIVE for x in part) and not any(x.number for x in part):
                u.until = u.back
    return [u for a, u in zip([None, *out], out) if not (a and _still_cooling(a, u, looks, times))]


def _still_cooling(a: Use, u: Use, looks: list[Look], times: list[float]) -> bool:
    """대기 중에 칸이 번쩍인 것을 쓴 것으로 본 것인가. 뒤에 보이는 남은 초가 앞서 쓴 것의 대기를 그대로 이어서 센다."""
    if u.cooldown is not None or u.left is not None or a.left is not None or a.back is None or a.back - u.t < 1.5:
        return False
    ends = [x.t + x.number for x in looks[bisect_right(times, u.t) : bisect_left(times, a.back)] if x.number]
    return len(ends) >= 3 and bool(np.mean([-0.5 <= e - a.back <= 1.5 for e in ends]) > 0.7)


def _groundless(u: Use, looks: list[Look], times: list[float]) -> bool:
    """칸이 잠깐 안 보였을 뿐인 것. 쓴 뒤의 모습(켜짐, 남은 초)이 하나도 없고 곧 다시 쓸 수 있는 모습이 보이거나, 숫자 없는 칸만 이어진다."""
    if u.cooldown is not None or u.until is not None or u.back is not None and u.back - u.t > 1.5:
        return False
    after = looks[bisect_left(times, u.t) : bisect_right(times, u.t + 4)]
    if any(x.number or x.state is TileState.ACTIVE for x in after):
        return False
    return any(x.state is TileState.READY for x in after) or len(after) >= 12 and np.mean([x.number == 0 for x in after]) > 0.6


def _same(a: Use, u: Use) -> bool:
    """같은 한 번을 두 번 센 것인가."""
    if a.back is None:
        return u.t - a.t <= 1.0
    return u.t - a.back <= SPLIT and a.back - a.t <= UNSEEN


def _one_piece(uses: list[Use]) -> list[Use]:
    """켜 두는 동안 빗금이나 밝은 배경 때문에 잠깐 쓸 수 있는 것처럼 보이면 한 번 쓴 것이 둘로 나뉜다. 앞의 것은 돌아오자마자 다시 쓴 꼴이 된다."""
    out: list[Use] = []
    for u in uses:
        a = out[-1] if out else None
        if a and a.left is None and a.cooldown is None and u.cooldown is not None and _same(a, u):
            out[-1] = replace(u, t=a.t, until=u.until or a.until)
        else:
            out.append(u)
    return out


def _hidden(uses: list[Use], looks: list[Look]) -> list[Use]:
    """쓰는 순간을 놓친 사용. 대기 중인 숫자는 또렷한데 그것을 설명할 사용이 없으면, 남은 초에서 거꾸로 셈해 되살린다.

    쓰는 순간에는 효과나 기절로 칸이 한참 안 보일 때가 있다. 부활하거나 영웅을 바꾸자마자 쓴 것도 쓸 수 있던 모습이 안 남는다.
    """
    groups: list[list[Look]] = []
    k = -1
    for x in looks:
        while k + 1 < len(uses) and uses[k + 1].t <= x.t:
            k += 1
        # 돌아온 때를 모르는 사용은 다음에 쓸 때까지의 대기를 모두 설명한다고 본다
        known = k >= 0 and (uses[k].back is None or x.t < uses[k].back + AGAIN)
        if known or x.state is TileState.READY:
            groups.append([])
        elif x.number and (not groups or groups[-1] and x.t - groups[-1][-1].t > GAP):
            groups.append([x])
        elif x.number:
            groups[-1].append(x)
    times, usual = [x.t for x in looks], _full(looks)
    out: list[Use] = []

    def told(t: float) -> float | None:
        """칸이 자주 가려지면 전체로는 못 잰다. 가까운 때에 이 칸에서 한 번씩 잰 것들이 서로 같으면 그것을 쓴다."""
        near = [u.cooldown for u in sorted((u for u in uses if u.cooldown), key=lambda u: abs(u.t - t))[:5]]
        same = [c for c in near if abs(c - np.median(near)) <= 0.5]
        return float(np.median(same)) if len(same) >= 3 else None
    for g in groups:
        full = _full(g) or usual or (told(g[0].t) if g else None)
        # 숫자가 줄어드는 것을 충분히 봐야 믿는다
        if not full or len(g) < 4 or np.mean([x.number > full + 1 for x in g]) > 0.2 or g[0].number <= g[-1].number < 2:
            continue
        cool = float(np.median([x.t + x.number - 0.5 for x in g])) - full
        if cool < times[0] - EARLY:
            continue
        a = bisect_right(times, cool - UNSEEN)
        b = bisect_left(times, cool)
        before = max([u.back or u.t for u in uses if u.t < cool], default=-1.0)
        up = next((i for i in range(b - 1, a - 1, -1) if looks[i].state is TileState.READY), None)
        lit = [i for i in range(a if up is None else up + 1, b) if looks[i].state is TileState.ACTIVE and not looks[i].number]
        i = up + 1 if up is not None else lit[0] if lit else None
        t = max(cool if i is None or i >= len(times) else min(times[i], cool), before, times[0])
        out.append(Use(round(t, 2), until=round(cool, 2) if len(lit) >= HOLD and cool - t >= LIT else None))
    return out


def _full(looks: list[Look], usual: float | None = None) -> float | None:
    """줄어들기 전의 재사용 대기시간. usual은 이 칸에서 평소에 잰 값. 적힌 초를 아직 차지 않은 높이로 나눈다. 도중에 줄거나 빨라져도 이 비는 그대로다."""
    v = [(x.number - 0.5) / (1 - x.fill) for x in looks if x.number and x.state is TileState.COOLING and x.fill is not None and 0.05 < x.fill < 0.7]
    if len(v) < 5:
        # 짧은 스킬이 빨리 돌면 숫자를 몇 번 못 본다. 평소 값과 맞을 때만 믿는다
        near = usual is not None and len(v) >= 2 and abs(float(np.median(v)) - usual) <= max(0.12 * usual, ROUGH)
        return usual if near else None
    mid = float(np.median(v))
    # 숫자를 자주 잘못 읽은 칸은 믿지 않는다
    return round(mid, 1) if np.mean(np.abs(np.array(v) / mid - 1) < 0.12) > 0.6 else None


def _points(looks: list[Look], total: float) -> list[tuple[float, float]]:
    """본 것마다 (그때, 그대로 세면 끝나는 때). 차오른 높이가 숫자보다 곱지만 전체 시간이 틀린 만큼 틀린다."""
    pts = []
    for x in looks:
        if x.state is TileState.COOLING and x.fill is not None:
            pts.append((x.t, x.t + (1 - x.fill) * total))
        elif x.number and x.number <= total + 1:
            pts.append((x.t, x.t + x.number - 0.5))
    return pts


def _ticks(looks: list[Look]) -> list[tuple[float, float]]:
    """숫자가 하나 줄어든 순간들 (그때, 그대로 세면 끝나는 때). 적힌 초는 올림이라, 줄어든 바로 그때의 남은 시간은 새 숫자와 정확히 같다."""
    seen = [x for x in looks if x.number is not None]
    out = []
    since = seen[0].t if seen else 0.0  # 지금 숫자가 처음 보인 때
    for x, y in zip(seen, seen[1:]):
        if y.number == x.number:
            continue
        # 1이 오래 멈춰 있다가 사라진 것은 죽어서 칸이 굳었던 것이다
        if x.number and y.number == x.number - 1 and y.t - x.t <= TICK and (y.number or x.t - since <= 1.2):
            mid = (x.t + y.t) / 2
            out.append((mid, mid + y.number))
        since = y.t
    return out


def _by_ticks(looks: list[Look], total: float | None, back: float | None) -> tuple[float | None, tuple[tuple[float, float], ...]]:
    """숫자가 바뀐 순간들로 정한 (돌아온 때, 도중에 앞당겨진 순간들). 믿을 만큼 읽지 못했으면 (None, ())."""
    ticks = _ticks(looks)
    # 끝나는 때는 앞당겨지기만 하므로, 뒤의 것들이 더 늦게 끝난다고 하면 앞의 이른 것은 숫자를 잘못 읽은 것이다
    ticks = [k for i, k in enumerate(ticks) if sum(x > k[1] + STEP for _, x in ticks[i + 1 :]) < 2]
    e = [x for _, x in ticks]
    # 잘못 읽은 숫자는 앞뒤 어느 쪽과도 맞지 않는다. 끝나는 때는 앞당겨지기만 한다
    ok = [k for k in range(len(e)) if any(0 <= j < len(e) and (abs(e[j] - e[k]) <= 0.4 or 0 < (e[k] - e[j]) * (j - k) <= 1.2) for j in (k - 1, k + 1))]
    first = float(np.median([p for _, p in pts[:3]])) if total and len(pts := _points(looks, total)) >= 6 else None  # 줄기 전에 끝날 뻔한 때
    ticks = [ticks[k] for k in range(len(e)) if k in ok or first is not None and abs(e[k] - first) <= STEP + 0.2]
    if len(ticks) < 2:
        return None, ()
    now = ticks[0][1]
    moves = [(round(looks[0].t, 2), round(now, 2))]
    if first is not None and first - now > MOVED:
        moves = [(moves[0][0], round(first, 2)), (round(ticks[0][0], 2), round(now, 2))]
    same = [now]
    for t, x in ticks[1:]:
        if now - x > STEP:
            now, same = x, [x]
            moves.append((round(t, 2), round(now, 2)))
        elif abs(x - now) <= STEP:
            same.append(x)
            now = float(np.median(same))
    last = ticks[-1]
    # 마지막으로 바뀐 숫자가 1보다 크면 그 뒤에 더 앞당겨졌을 수 있다
    if back is not None and now - back > 0.8 and last[1] - last[0] > 1.5:
        moves.append((round(last[0], 2), round(back, 2)))
        now = back
    return round(now, 2), tuple(moves) if moves[0][1] - now > MOVED else ()


def _moves(looks: list[Look], total: float, back: float | None) -> tuple[tuple[float, float], ...]:
    """끝나는 때가 앞당겨진 순간들 (그때부터, 끝나는 때). 처음 것은 줄기 전의 값이고, 줄지 않았으면 비운다.

    맞히면 줄어드는 특전이나 여우길처럼 빨리 돌게 하는 효과는 시간만 세어서는 알 수 없어, 칸이 차오른 높이를 따라간다.
    """
    pts = _points(looks, total)
    if len(pts) < 6:
        return ()
    e = np.array([p for _, p in pts])
    now = float(np.median(e[:3]))
    out = [(round(pts[0][0], 2), round(now, 2))]
    for i in range(1, len(e) - 2):
        ahead = float(np.median(e[i : i + 5]))
        if now - ahead > MOVED and now - e[i] > MOVED * 0.7:
            now = float(np.median(e[i : i + 3]))
            out.append((round(pts[i][0], 2), round(now, 2)))
    if back is not None and now - back > 0.8 and pts[-1][0] < back:
        # 남은 초가 있던 칸이 바로 돌아왔다
        out.append((round(pts[-1][0], 2), round(back, 2)))
        now = back
    return tuple(out) if out[0][1] - now > 0.8 else ()


def _later(looks: list[Look], times: list[float], t: float) -> list[Look]:
    """t보다 확실히 뒤에 본 것들."""
    return looks[bisect_right(times, t + 0.5) :]


def _measure(uses: list[Use], looks: list[Look]) -> None:
    """재사용 대기시간과 돌아온 때, 도중에 줄어든 순간을 잰다."""
    times, usual = [x.t for x in looks], _full(looks)
    for i, u in enumerate(uses):
        a = u.until or u.t
        b = min(u.back or np.inf, uses[i + 1].t if i + 1 < len(uses) else np.inf, a + 40)
        part = looks[bisect_left(times, a) : bisect_right(times, b)]
        full = _full(part, usual)
        pts = [(x.t, x.fill) for x in part if x.state is TileState.COOLING and x.fill is not None]
        if len(pts) >= 5:
            x, y = np.array(pts).T
            p, q = np.triu_indices(len(x), 1)
            far = x[q] - x[p] > 0.5
            rate = float(np.median((y[q] - y[p])[far] / (x[q] - x[p])[far])) if far.any() else 0
            if rate > 0.02:
                u.cooldown = round(SCALE / rate, 1)
                # 켜 있는 동안에도 대기시간이 도는 스킬이 있고, 죽으면 칸이 멈춰 돌아온 때를 늦게 본다. 다 차는 때를 셈해 더 이른 쪽을 쓴다
                base = float(np.median(y - rate * x))
                steady = full is None or abs(u.cooldown - full) <= max(0.08 * full, ROUGH)
                if steady and (np.abs(y - rate * x - base) < 0.06).mean() > 0.7:
                    end = round((1 - base) / rate, 2)
                    u.back = end if u.back is None else min(u.back, end)
        if full and (u.cooldown is None or abs(u.cooldown - full) > max(0.08 * full, ROUGH)):
            u.cooldown = full  # 차오르는 빠르기가 도중에 달라졌다
            if u.back is None and pts:
                # 한동안 못 본 뒤의 것은 다른 때 쓴 것일 수 있어, 이어서 본 데까지만 쓴다
                k = next((k for k in range(1, len(pts)) if pts[k][0] - pts[k - 1][0] > GAP), len(pts)) - 1
                u.back = round(min(pts[k][0] + (1 - pts[k][1]) * full, uses[i + 1].t if i + 1 < len(uses) else np.inf), 2)
        # 라운드가 바뀌는 등으로 못 본 사이에 돌아와 있었다. 쓸 수 있는 모습을 본 때보다 늦게 돌아왔을 수는 없다
        z = uses[i + 1].t if i + 1 < len(uses) else np.inf
        rest = _later(looks, times, a)
        up = next((x.t for x, y in zip(rest, rest[1:]) if x.state is y.state is TileState.READY), None)
        if up is not None and up < z and up < (u.back or np.inf) - 0.5:
            u.back = round(up, 2)
        if u.cooldown:
            u.moves = _moves(part, u.cooldown, u.back)
        told = [x.number for x in part if x.number]
        u.shown = next((n for n in sorted(set(told), reverse=True) if told.count(n) >= 2), None)
        end, moves = _by_ticks(part, u.cooldown, u.back)
        if end is not None and u.back is None and end <= z + 0.4 and told[-1] == 1:
            u.back = round(min(end, z), 2)
        if end is not None and u.back is not None and abs(end - u.back) <= AGAIN:
            u.back = min(end, z)
            u.moves = moves if u.cooldown else ()
        if u.shown and u.shown <= SHORT:
            # 적힌 초가 몇 개뿐이라 빠르기로는 못 잰다. 돌아온 때까지가 적힌 초와 같으면 그것이 대기시간이다
            a = u.t
            whole = u.back - a if u.back is not None else z - a if z - a <= u.shown + 1 else None
            if whole is not None and (u.back is None or abs(whole - u.shown) <= 0.4) and (u.cooldown is None or u.cooldown > u.shown + 0.5):
                u.cooldown, u.moves, u.back = float(u.shown), (), round(min(a + u.shown, z), 2) if u.back is None else u.back


def _follow_charges(uses: list[Use], looks: list[Look]) -> None:
    """횟수를 다 쓴 동안에만 칸에 남은 초가 있다. 그 초가 도중에 앞당겨지거나 늦춰진 순간을 찾는다."""
    times = [x.t for x in looks]
    i = -1
    while i + 1 < len(uses):
        i += 1
        u = uses[i]
        if u.left != 0:
            continue
        gain = u.gains[0] if u.gains else None
        b = min(gain or np.inf, uses[i + 1].t if i + 1 < len(uses) else np.inf, u.t + 40)
        part = looks[bisect_left(times, u.t) : bisect_left(times, b)]
        told = [x.number for x in part if x.number]
        most = next((n for n in sorted(set(told), reverse=True) if told.count(n) >= 2), None)
        if most is None or len(told) < 4:
            continue
        steps: list[tuple[float, float]] = []
        for t, s, e in explain(part, lambda _t, c=float(most): [c]):
            if s == "D" and steps and e > steps[-1][1] + AGAIN and t > steps[0][0] + 1:
                # 하나가 차자마자 바로 또 써서 남은 횟수는 계속 0으로 보였다
                uses.insert(i + 1, Use(round(t, 2), left=0, gains=u.gains))
                gain = round(t, 2)
                u.gains = (gain,)
                part = looks[bisect_left(times, u.t) : bisect_left(times, t)]
                break
            if s == "D" and (not steps or abs(e - steps[-1][1]) > 0.25):
                steps.append((t, e))
        if not steps:
            continue
        fine = _finest(steps, _ticks(part), part)
        if gain is not None and abs(fine[-1][1] - gain) > 0.25:
            fine.append((round(max(part[-1].t, fine[-1][0] + 0.1), 2), gain))
        fine[0] = (round(u.t, 2), fine[0][1])
        u.moves = tuple(fine) if len(fine) > 1 else ()


def settle_perks(reads: list[tuple[float, str | None]], least: int = 3, gone: int = 25) -> list[tuple[str, float, float | None]]:
    """한 영웅을 하는 동안 1초마다 읽은 특전에서 고른 것들을 찾는다. (특전, 처음 보인 때, 사라진 때).

    고른 특전은 경기나 공수가 바뀔 때까지 늘 떠 있다. gone번 넘게 이어서 보이지 않으면 초기화된 것이고, 그 뒤에 보이면 새로 고른 것이다.
    사라지는 것을 보지 못했으면 None.
    """
    groups: list[list[tuple[int, str]]] = []
    for i, (_, k) in enumerate(reads):
        if k and groups and i - groups[-1][-1][0] <= gone:
            groups[-1].append((i, k))
        elif k:
            groups.append([(i, k)])
    out = []
    for g in groups:
        k, n = Counter(x for _, x in g).most_common(1)[0]
        if n < least or n < 0.8 * len(g):
            continue
        at = [i for i, x in g if x == k]
        # 고르기 전에 한 번 잘못 읽은 것을 고른 때로 삼지 않게, 이어서 보이기 시작한 때를 쓴다
        first = next((a for a, c in zip(at, at[2:]) if c - a <= 4), at[0])
        last = at[-1]
        out.append((k, reads[first][0], reads[last + 1][0] if len(reads) - 1 - last >= gone else None))
    return out


def drop_early_majors(minor: list[tuple[str, float, float | None]], major: list[tuple[str, float, float | None]]) -> list[tuple[str, float, float | None]]:
    """주요 특전은 보조 특전 다음에만 고를 수 있다. 보조를 나중에 골랐는데 먼저 보인 주요 특전은 잘못 읽은 것이다."""

    def fine(a: float) -> bool:
        return any(s <= a + 3 and (e is None or e > a) for _, s, e in minor) or not any(s > a for _, s, _ in minor)

    return [m for m in major if fine(m[1])]

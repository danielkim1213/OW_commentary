"""1인칭 화면에서 읽은 숫자들을 시간 순서로 이어 붙인다. 잘못 읽은 한 장을 빼고, 잠깐 안 보인 사이는 앞의 값으로 잇는다."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence

from .schema import FrameState, HealthLine, HealthTrack, ValueLine, ViewKind, ViewSpan, WeaponCharge

HOLD = 1.5
"""이 시간(초)까지 못 읽은 것은 앞의 값 그대로라고 본다."""
SAME_HOLD = 4.0
"""앞뒤 값이 같으면 이만큼까지 잇는다."""
LONE_NEAR, LONE_FAR = 3, 12
"""앞뒤가 이만큼 안에서 같은데 혼자 이보다 다르면 잘못 읽은 것이다."""
ONE = 0.2
"""마지막으로 읽은 값이 이어지는 가장 짧은 시간."""
AROUND, AGREE = 3, 2
"""앞뒤 이만큼의 화면 가운데 최대 체력이 같은 것이 이만큼은 있어야 믿는다."""
FADING = 60
"""잠깐 사이에 추가 체력이 줄어들 수 있는 양."""
APART = 0.10
"""화면의 숫자와 위쪽 체력바의 차이가 가운데 값으로 이보다 크면 다른 선수의 숫자다."""

Read = tuple[float, int | None]
HealthRead = tuple[float, tuple[int, int] | None]


def _lone(a: int, v: int, b: int) -> bool:
    return abs(a - b) <= LONE_NEAR and abs(v - a) > LONE_FAR


def _goes_with(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """최대 체력이 같거나, 추가 체력이 빠르게 줄어드는 중(소리 방벽)이라 지금 체력과 함께 움직였는가."""
    return abs(a[1] - b[1]) <= LONE_NEAR or abs(a[1] - b[1]) <= FADING and abs((a[1] - a[0]) - (b[1] - b[0])) <= LONE_NEAR


def _runs(seen: list[tuple[float, tuple[int, ...]]], end: float, middle: bool) -> list[tuple[float, tuple[int, ...] | None]]:
    """값이 바뀐 때만 남긴다. middle이면 바뀐 때를 두 화면의 가운데로 잡는다. 드문드문 읽은 값의 치우침을 없앤다."""
    out: list[tuple[float, tuple[int, ...] | None]] = []
    for i, (t, v) in enumerate(seen):
        if i:
            before, was = seen[i - 1]
            if t - before > (SAME_HOLD if v == was else HOLD):
                out.append((before + HOLD, None))
                out.append((t, v))
                continue
            if v == was:
                continue
            out.append(((before + t) / 2 if middle else t, v))
        else:
            out.append((t, v))
    if seen:
        out.append((min(seen[-1][0] + HOLD, max(end, seen[-1][0] + ONE)), None))
    return out


def charge_line(reads: Sequence[Read]) -> ValueLine:
    """무기 충전량."""
    got = [(t, v) for t, v in reads if v is not None]
    keep = [(t, (v,)) for i, (t, v) in enumerate(got) if not (0 < i < len(got) - 1 and _lone(got[i - 1][1], v, got[i + 1][1]))]
    runs = _runs(keep, reads[-1][0] if reads else 0.0, False)
    return ValueLine(at=[round(t, 2) for t, _ in runs], value=[-1 if v is None else v[0] for _, v in runs])


def health_line(reads: Sequence[HealthRead]) -> HealthLine:
    """체력 숫자. 최대 체력이 앞뒤 화면과 다른 것과, 한 장만 튄 것은 뺀다."""
    got = [(t, v) for t, v in reads if v is not None]
    ok = []
    for i, (t, v) in enumerate(got):
        near = [*got[max(i - AROUND, 0) : i], *got[i + 1 : i + 1 + AROUND]]
        if sum(_goes_with(x, v) and abs(s - t) <= HOLD for s, x in near) >= AGREE:
            ok.append((t, v))
    keep = [x for i, x in enumerate(ok) if not (0 < i < len(ok) - 1 and x[1][0] and _lone(ok[i - 1][1][0], x[1][0], ok[i + 1][1][0]))]
    runs = _runs(keep, reads[-1][0] if reads else 0.0, True)
    return HealthLine(at=[round(t, 3) for t, _ in runs], now=[-1 if v is None else v[0] for _, v in runs], full=[0 if v is None else v[1] for _, v in runs])


def fits(track: HealthTrack, slot: int, line: HealthLine, start: float, end: float) -> bool:
    """이 숫자가 정말 이 칸 선수의 것인지 위쪽 체력바와 견준다."""
    off = []
    for t, now, full in zip(line.at, line.now, line.full):
        bar = track.at(t + 0.3, slot) if start <= t < end and now > 0 else None
        exact = line.get(t + 0.3)
        if bar and exact:
            off.append(abs(exact[0] / exact[1] - bar))
    return bool(off) and sorted(off)[len(off) // 2] <= APART


def with_numbers(track: HealthTrack, slot: int, line: HealthLine, start: float, end: float) -> None:
    """start부터 end까지, 이 칸의 체력을 화면의 숫자로 바꾼다. 숫자를 못 읽은 동안은 체력바의 값이 남는다."""
    x, hz = track.slots[slot], track.hz
    a, b = round(start * hz), round(end * hz)
    # 바뀐 때보다 앞선 칸에 적으면 바뀌기 전의 값이 다음 변화까지 남는다. 그래서 올림한다
    ticks = sorted({k for k in (*x.at, *(math.ceil(t * hz - 1e-6) for t in line.at)) if a <= k < b} | {a, b})
    pools, full = x.pools or [(0, 0, 0)] * len(x.at), x.full or [0] * len(x.at)

    old, i = [], -1
    for k in ticks:
        while i + 1 < len(x.at) and x.at[i + 1] <= k:
            i += 1
        old.append((x.hp[i], pools[i], full[i]) if i >= 0 else (-1, (0, 0, 0), 0))
    rows = [(k, *v) for k, v in zip(x.at, zip(x.hp, pools, full)) if k < a]
    for k, (hp, p, m) in zip(ticks, old):
        exact = line.get(k / hz + 1e-6) if k < b else None
        if exact and hp >= 0:
            now, most = exact
            p = _rescale(p, m or most, now, most)
            hp, m = (max(round(now / most * 1000), 1) if now else 0), (most if now else 0)
        rows.append((k, hp, p, m))
    rows += [(k, *v) for k, v in zip(x.at, zip(x.hp, pools, full)) if k > b]
    kept = [r for i, r in enumerate(rows) if not i or r[1:] != rows[i - 1][1:]]
    x.at, x.hp, x.pools, x.full = ([r[j] for r in kept] for j in range(4))


def _rescale(p: tuple[int, int, int], was: int, now: int, full: int) -> tuple[int, int, int]:
    """체력 종류의 비율을 새 최대 체력에 맞춘다. 오른쪽 끝부터 깎이므로 넘치는 것은 추가 체력, 보호막, 방어구 순서로 던다."""
    out = [round(v * was / full) for v in p]
    spare = sum(out) - round(now / full * 1000)
    for k in (2, 1, 0):
        cut = min(max(spare, 0), out[k])
        out[k], spare = out[k] - cut, spare - cut
    return tuple(out)


CHARGED = {"sojourn": "레일건"}
"""충전량이 화면에 적히는 영웅과 무기 이름."""


def own_numbers(
    track: HealthTrack | None, health: Sequence[HealthRead], charge: Sequence[Read], frames: Sequence[FrameState], views: Sequence[ViewSpan],
) -> list[WeaponCharge]:
    """한 시점만 찍은 영상에서, 보고 있는 선수의 체력을 화면의 숫자로 바꾸고 무기 충전량을 돌려준다. health와 charge는 시간 순서다."""
    at_h, at_c, at_f = [t for t, _ in health], [t for t, _ in charge], [f.t for f in frames]
    found: dict[tuple[int, str], WeaponCharge] = {}
    for v in views:
        if v.kind is not ViewKind.FIRST_PERSON or v.pov is None:
            continue
        line = health_line(health[bisect_left(at_h, v.start) : bisect_left(at_h, v.end)])
        if track and line.at and fits(track, v.pov, line, v.start, v.end):
            with_numbers(track, v.pov, line, v.start, v.end)
        inside = frames[bisect_left(at_f, v.start) : bisect_left(at_f, v.end)]
        for hero, a, b in _hero_spans(inside, v.pov, v.end):
            if hero not in CHARGED:
                continue
            got = charge_line(charge[bisect_left(at_c, a) : bisect_left(at_c, b)])
            if got.at:
                w = found.setdefault((v.pov, hero), WeaponCharge(slot=v.pov, hero=hero, name=CHARGED[hero]))
                kept = [(t, x) for t, x in zip(got.at, got.value) if t < b]
                w.at += [*(t for t, _ in kept), b]
                w.value += [*(x for _, x in kept), -1]
    return list(found.values())


def _hero_spans(frames: Sequence[FrameState], slot: int, end: float) -> list[tuple[str | None, float, float]]:
    out: list[tuple[str | None, float, float]] = []
    for f in frames:
        hero = f.slot(slot).hero if f.slots else None
        if out and out[-1][0] == hero:
            continue
        if out:
            out[-1] = (*out[-1][:2], f.t)
        out.append((hero, f.t, end))
    return out

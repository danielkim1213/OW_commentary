"""한 장씩 읽은 값을 시간 순서로 이어 붙이고 다듬는다.

한두 장에서 잘못 읽은 값은 앞뒤를 보고 고치거나 비운다. 앞뒤로도 알 수 없으면 None으로 둔다.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from .heroes import default_table
from .hud.control import TIMER_Y, ControlRead
from .hud.healthbar import CAPPED, FULL, BarReading, widen
from .hud.portrait import KNOWN, SAME
from .hud.reader import FrameRead
from .hud.text import is_wait, likeness, parse_clock, parse_meters, parse_objective, parse_progress, similarity, vote_name
from .schema import SLOTS, TEAM_SIZE, CenterState, FrameState, Roster, Side, SlotState, ViewKind, ViewSpan, slots_of

POV_ON, POV_GAP = 0.45, 0.20
NAME_SAME = 0.55
ENDS_ON = 0.35
DEAD_SAMPLES = 2
"""이만큼 연달아 죽은 모습이어야 사망으로 본다."""
SWAP_SAMPLES = 3
"""초상화가 이만큼은 이어져야 영웅으로 인정한다. 교체 효과는 이보다 짧다."""
REPLAY_MAX = 45.0
HOLD = 30.0
"""확대 편집으로 안 보이게 된 값은 이 시간까지만 이어 쓴다."""
HIDDEN_MAX = 20.0
"""앞뒤가 경기 화면이고 HUD가 이보다 짧게 사라졌으면 경기가 이어지는 것으로 본다. 위에서 내려다본 맵이 그렇다."""
SHOT_GAP = 4.0
"""이어지는 화면 안에서 밑줄이 이보다 짧게 가려진 것은 같은 시점으로 본다."""
OVER_NEAR = 60
"""추가 체력까지 더한 최대 체력을 바에서 어림한 값과 숫자가 이만큼까지 다른 것은 받아들인다."""
BLURRED = 30.0
"""이보다 짧게만 쓰인 이름은 화면이 넘어가는 동안 뭉개져 읽힌 것일 수 있다."""
NEXT_MATCH = 8
"""이만큼의 칸에서 영웅이 한꺼번에 바뀌면 다음 경기로 넘어간 것이다."""
POINT_NEAR, POINT_GAP = 3.0, 60.0
DIGIT_OFF, DIGIT_MAX, DIGIT_SURE = 3.0, 13.0, 0.6
"""시계가 이만큼 갑자기 줄었다가 이 시간 안에 원래대로 돌아오면 숫자 하나를 잘못 읽었는지 본다(초). 십의 자리는 10초 동안 그대로다."""
DIGIT_BLINK = 4.0
"""시계가 갑자기 늘었다가 이 시간 안에 돌아온 것도 숫자를 잘못 읽은 것이다(초). 다시 보기는 이보다 길다."""
GAME_GAP = 20.0
PCT_RATE = 2.0
"""점령률은 1초에 2%보다 빨리 오르지 않는다."""


@dataclass
class Swap:
    slot: int
    index: int
    before: str | None
    after: str | None


@dataclass
class Tracks:
    frames: list[FrameState]
    rosters: list[Roster]
    views: list[ViewSpan]
    swaps: list[Swap]
    notes: list[str]


def settle(
    reads: list[FrameRead], end: float, cuts: list[float] | None = None, pauses: list[tuple[float, float]] | None = None
) -> Tracks:
    """reads는 시간 순서여야 한다. end는 분석한 구간의 끝 시각, cuts는 화면이 한순간에 바뀐 시각들, pauses는 화면이 멈춘 구간들."""
    if not reads:
        return Tracks([], [], [], [], ["읽을 수 있는 화면이 없습니다"])
    notes: list[str] = []
    live = [r.hud for r in reads]
    boards = _boards(reads)
    centers = _centers(reads, boards)
    for a, b in _replays(reads, centers):
        notes.append(f"{reads[a].t:.0f}~{reads[b - 1].t:.0f}초는 지난 장면을 다시 보여주는 구간으로 보여 뺐습니다")
        live[a:b] = [False] * (b - a)

    pov = _pov(reads, live, cuts or [])
    rosters = _rosters(reads, live, pov, end)
    slots = [[SlotState() for _ in range(SLOTS)] if on else [] for on in live]
    swaps: list[Swap] = []
    for s in range(SLOTS):
        swaps += _slot(reads, live, s, slots)
    kinds = _view_kinds(reads, live, pov, rosters)
    _exact_health(reads, pov, slots)
    still = [any(a <= r.t <= b for a, b in pauses or []) for r in reads]
    jumps = _jumps(reads, live, centers, cuts or [], still)
    if jumps:
        notes.append(f"컷 편집이나 되감기로 경기 시간이 끊긴 곳이 {len(jumps)}군데 있습니다. 그 앞뒤는 이어서 판단하지 않습니다")

    paused = _paused(live, kinds, slots, centers, still)

    frames = []
    for i, r in enumerate(reads):
        if not live[i]:
            frames.append(FrameState(t=r.t, hud=False, paused=paused[i]))
            continue
        left, right = ([slots[i][k].alive for k in slots_of(x)] for x in (Side.LEFT, Side.RIGHT))
        frames.append(
            FrameState(
                t=r.t, hud=True, slots=slots[i], pov=pov[i], center=centers[i], zoom=round(r.zoom, 3), jump=i in jumps, paused=paused[i],
                alive_left=None if None in left else sum(left), alive_right=None if None in right else sum(right),
            )
        )
    return Tracks(frames, rosters, _spans(reads, kinds, pov, end), sorted(swaps, key=lambda x: x.index), notes)


# ---------------------------------------------------------------- 시점


def _shots(reads: list[FrameRead], cuts: list[float]) -> list[tuple[int, int]]:
    """화면이 한순간에 바뀌지 않고 이어지는 구간들. 시점을 바꾸면 화면도 바뀌므로 한 구간 안에서는 시점이 같다."""
    marks = [0] + [i for i in range(1, len(reads)) if any(reads[i - 1].t < c <= reads[i].t + 1e-6 for c in cuts)] + [len(reads)]
    return [(a, b) for a, b in zip(marks, marks[1:]) if b > a]


def _pov(reads: list[FrameRead], live: list[bool], cuts: list[float]) -> list[int | None]:
    """밑줄로 찾은 시점 선수. 확대 편집으로 밑줄이 안 보이면 확대 직전의 선수가 이어진다고 본다."""
    n = len(reads)
    u = np.zeros((n, SLOTS))
    for i, r in enumerate(reads):
        if live[i]:
            u[i] = [s.underline for s in r.slots]

    def pick(v: np.ndarray) -> int | None:
        k = int(np.argmax(v))
        return k if v[k] >= POV_ON and v[k] - np.delete(v, k).max() >= POV_GAP else None

    out = [pick(u[i]) if live[i] else None for i in range(n)]
    for i in range(1, n - 1):
        a, b = out[i - 1], out[i + 1]
        if live[i] and a is not None and a == b and out[i] != a:
            out[i] = a
    for a, b in _shots(reads, cuts):
        votes = Counter(p for p in out[a:b] if p is not None)
        if not votes or votes.most_common(1)[0][1] < 0.6 * votes.total():
            continue
        top = votes.most_common(1)[0][0]
        for x, y in _runs([p != top for p in out[a:b]]):
            # 번쩍이는 효과가 밑줄을 가린 때다. 길게 다르면 화면 바뀜을 놓친 것일 수 있어 그대로 둔다
            if 0 < x and y < b - a and reads[a + y].t - reads[a + x - 1].t <= SHOT_GAP:
                out[a + x : a + y] = [top if live[i] else None for i in range(a + x, a + y)]
    last: int | None = None
    for i in range(n):
        if out[i] is not None:
            last = i
        elif live[i] and last is not None and reads[i].t - reads[last].t <= HOLD:
            if reads[i].zoom != 1.0 or not reads[i].slots[out[last]].seen:
                out[i] = out[last]
    return out


def _view_kinds(reads: list[FrameRead], live: list[bool], pov: list[int | None], rosters: list[Roster]) -> list[ViewKind]:
    """화면이 누구의 어떤 시점인지 정한다. 밑줄이 흐려 비어 있던 pov도 채운다.

    1인칭에서만 화면 아래 왼쪽에 체력 숫자와 이름표가 나온다. 자유 시점에서는 선수 이름이 화면 곳곳에 떠서
    우연히 이름표 자리에 걸치기도 하므로, 이름만 보고 1인칭이라고 하지 않는다.
    밑줄은 뚜렷한데 아래 표시가 없으면 3인칭으로 본다. 3인칭 화면은 아직 실제 영상으로 확인하지 못했다.
    """
    n = len(reads)
    panel = np.full(n, np.nan)
    for i, r in enumerate(reads):
        if not live[i] or r.pov_name is None:
            continue
        ro = next((x for x in rosters if x.start <= r.t < x.end), None)
        scores = [likeness(r.pov_name, x) if x else 0.0 for x in (ro.names if ro else [None] * SLOTS)]
        who = int(np.argmax(scores)) if max(scores) >= NAME_SAME else None
        # 밝은 배경에서 밑줄이 흐려도, 가장 뚜렷한 칸이 이름표의 선수와 같으면 믿는다
        faint = who is not None and who == int(np.argmax([s.underline for s in r.slots]))
        panel[i] = 1.0 if r.pov_hp or (who is not None and pov[i] is not None) or faint else 0.0
        if panel[i] and pov[i] is None:
            pov[i] = who
    _fill_pov(reads, live, pov, panel)

    out = [ViewKind.NO_GAME] * n
    lost: list[int] = []
    for a, b in _same(pov, live):
        for i in range(a, b):
            # 짧게 스친 시점은 통째로, 길게 이어진 시점은 앞뒤 1.5초쯤을 보고 정한다
            lo, hi = (a, b) if b - a <= 6 else (max(i - 3, a), min(i + 4, b))
            near = panel[lo:hi][~np.isnan(panel[lo:hi])]
            if not near.size:
                # 확대된 화면에는 아래쪽 표시가 안 보인다. 같은 시점에서 가장 가까운 평소 화면을 따른다
                known = [k for k in range(a, b) if not np.isnan(panel[k])]
                near = panel[[min(known, key=lambda k: abs(k - i))]] if known else near
            if not near.size:
                out[i] = ViewKind.UNKNOWN
            elif near.mean() >= 0.4:
                out[i] = ViewKind.FIRST_PERSON
            elif pov[i] is not None and np.median([reads[k].slots[pov[i]].underline_ends for k in range(lo, hi)]) >= ENDS_ON:
                out[i] = ViewKind.THIRD_PERSON
            else:
                out[i] = ViewKind.FREE
                lost.append(i)
    for i in lost:
        pov[i] = None
    for a, b in _runs([not r.hud for r in reads]):
        if a > 0 and b < n and live[a - 1] and live[b] and reads[b].t - reads[a - 1].t <= HIDDEN_MAX:
            out[a:b] = [ViewKind.FREE] * (b - a)
    return out


def _fill_pov(reads: list[FrameRead], live: list[bool], pov: list[int | None], panel: np.ndarray) -> None:
    """1인칭이 틀림없는데 밑줄도 이름표도 못 읽은 화면. 번쩍이는 효과가 덮은 때다. 2초 안의 같은 시점을 따른다."""
    known = [i for i, p in enumerate(pov) if p is not None]
    if not known:
        return
    for i in range(len(reads)):
        if live[i] and pov[i] is None and panel[i] == 1.0:
            k = min(known, key=lambda k: abs(reads[k].t - reads[i].t))
            if abs(reads[k].t - reads[i].t) <= 2.0:
                pov[i] = pov[k]


def _same(pov: list[int | None], live: list[bool]) -> list[tuple[int, int]]:
    """경기 화면이면서 시점 주인이 같은 구간들."""
    out, a = [], None
    for i in range(len(pov) + 1):
        if a is not None and (i == len(pov) or not live[i] or pov[i] != pov[a]):
            out.append((a, i))
            a = None
        if a is None and i < len(pov) and live[i]:
            a = i
    return out


def _spans(reads: list[FrameRead], kinds: list[ViewKind], pov: list[int | None], end: float) -> list[ViewSpan]:
    keys = [(k, p if k is not ViewKind.NO_GAME else None) for k, p in zip(kinds, pov)]
    for i in range(1, len(keys) - 1):
        if keys[i - 1] == keys[i + 1] != keys[i]:
            keys[i] = keys[i - 1]
    out: list[ViewSpan] = []
    start, a = 0.0, 0
    for i in range(1, len(keys) + 1):
        if i < len(keys) and keys[i] == keys[a]:
            continue
        stop = end if i == len(keys) else (reads[i - 1].t + reads[i].t) / 2
        out.append(ViewSpan(start=start, end=max(stop, start), kind=keys[a][0], pov=keys[a][1]))
        start, a = max(stop, start), i
    return out


# ---------------------------------------------------------------- 칸별 값


def _runs(on: list[bool]) -> list[tuple[int, int]]:
    out, a = [], None
    for i, v in enumerate([*on, False]):
        if v and a is None:
            a = i
        elif not v and a is not None:
            out.append((a, i))
            a = None
    return out


def _slot(reads: list[FrameRead], live: list[bool], s: int, out: list[list[SlotState]]) -> list[Swap]:
    idx = [i for i in range(len(reads)) if live[i] and reads[i].slots[s].seen]
    if not idx:
        return []
    rs = [reads[i].slots[s] for i in idx]
    down = [r.down for r in rs]
    # 막 죽은 순간에는 이름칸이 아직 다 어두워지지 않았어도 체력바는 이미 사라졌다
    gone = [down[k] or (r.bar.hp is None and any(down[max(k - 1, 0) : k + 2])) for k, r in enumerate(rs)]
    dead = [False] * len(rs)
    for a, b in _runs(gone):
        if b - a >= DEAD_SAMPLES:
            dead[a:b] = [True] * (b - a)

    # 초상화가 같은 구간으로 나눈다. 짧은 구간은 교체 효과나 순간적인 잡음이다
    cuts = [0] + [i for i in range(1, len(rs)) if float(rs[i].desc @ rs[i - 1].desc) < SAME] + [len(rs)]
    parts = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= SWAP_SAMPLES] or [(0, len(rs))]
    joined: list[list[int]] = []
    for a, b in parts:
        mid = rs[(a + b) // 2].desc
        if joined and float(mid @ rs[(joined[-1][0] + joined[-1][1]) // 2].desc) >= SAME:
            joined[-1][1] = b
        else:
            joined.append([a, b])

    def hero_of(a: int, b: int, before: str | None) -> str | None:
        names = Counter(r.hero for r in rs[a:b] if r.hero)
        if not names:
            return None
        h = names.most_common(1)[0][0]
        # 기준 그림이 없는 영웅은 가장 닮은 영웅으로 읽힌다. 그림 한 장이 아니라 구간 전체로 보면 확실히 덜 닮았다
        return h if h == before or np.median([r.hero_score for r in rs[a:b] if r.hero == h]) >= KNOWN else None

    segs = []
    for a, b in joined:
        segs.append((a, b, hero_of(a, b, segs[-1][2] if segs else None), sum(dead[a:b]) > (b - a) / 2))
    swaps: list[Swap] = []
    hero: list[str | None] = [None] * len(rs)
    prev: tuple[int, int, str | None, bool] | None = None
    for a, b, h, is_dead in segs:
        if h is None and is_dead and prev:
            h = prev[2]  # 죽어 있는 동안 초상화가 어두워져도 영웅은 그대로다
        elif prev and not is_dead and (h != prev[2] or (h is None and prev[2] is None)):
            swaps.append(Swap(s, idx[a], prev[2], h))
        lo = prev[1] if prev else 0
        hero[lo:b] = [prev[2] if prev and i < a else h for i in range(lo, b)]
        if not is_dead or prev is None:
            prev = (a, b, h, is_dead)
        else:
            prev = (prev[0], b, prev[2], False)
    hero[segs[-1][1]:] = [hero[segs[-1][1] - 1]] * (len(rs) - segs[-1][1])

    table = default_table()
    for r, h in zip(rs, hero):
        if known := table.get(h):
            r.bar = r.bar.trusted(known.armor > 0, known.shield > 0)
    # 번쩍이는 효과로 이름칸이 잠깐 밝아져도, 체력이 보이지 않으면 아직 죽어 있는 것이다. 되살아나면 체력이 있다.
    # 번쩍임이 방어구나 보호막으로 읽히기도 하므로 그런 것이 없는 영웅의 값을 지운 다음에 본다
    for a, b in _runs([not d for d in dead]):
        if 0 < a and b < len(dead) and b - a <= DEAD_SAMPLES and not any(r.bar.hp for r in rs[a:b]):
            dead[a:b] = [True] * (b - a)
    # 죽은 칸에서 읽힌 체력은 비치는 배경을 잘못 본 것이다
    maxes = [None if d else _whole(r.bar.hp_max, h) for r, d, h in zip(rs, dead, hero)]
    hp = _despike([None if d else r.bar.hp for r, d in zip(rs, dead)])
    ult, active = _ult([r.ult for r in rs], [r.ult_active for r in rs], {a for a, *_ in segs[1:]})
    # 추가 체력이 바를 늘리는 영웅은 그동안 칸 수가 다르다. 추가 체력이 있는 화면끼리만 견준다
    more = [r.bar.over > 0 for r in rs]
    plain = {h: _plain_max(rs, maxes, more, hero, h) for h in set(hero)}
    last: dict[bool, tuple[str | None, int | None]] = {False: (None, None), True: (None, None)}
    for k, i in enumerate(idx):
        # 체력이 많이 차 있을수록 칸을 정확히 셀 수 있으므로 그만큼 더 믿는다
        votes: Counter = Counter()
        for j in range(max(k - 6, 0), min(k + 7, len(rs))):
            if maxes[j] and hero[j] == hero[k] and more[j] == more[k]:
                votes[maxes[j]] += (rs[j].bar.hp or 0.0) ** 2
        top = votes.most_common(1)[0] if votes else None
        if top and top[1] >= 0.5:
            last[more[k]] = (hero[k], top[0])
        value = next((v for h, v in (last[more[k]], (hero[k], top[0] if top else None), last[False]) if h == hero[k] and v), None)
        now = 0.0 if dead[k] else hp[k]
        base = plain[hero[k]]
        capped = bool(base and base > CAPPED and value in (None, CAPPED))
        if now and base and (more[k] or capped):
            rs[k].bar, value = widen(rs[k].bar, base, top[0] if top and top[1] >= 0.5 else CAPPED if capped else None)
            now = 1.0 if rs[k].bar.loose and now >= FULL else now
        elif capped:
            value = base  # 체력을 못 읽은 때
        elif value:
            rs[k].bar = replace(rs[k].bar, hp_max=value)
        armor, shield, over = _within(now, rs[k].bar)
        out[i][s] = SlotState(
            hero=hero[k], ult=ult[k], ult_active=active[k], hp=now, hp_max=value, armor=armor, shield=shield, over=over, alive=not dead[k]
        )
    prev_seen: int | None = None
    shown = set(idx)
    for i in range(len(reads)):
        if i in shown:
            prev_seen = i
        elif live[i]:
            old = out[prev_seen][s] if prev_seen is not None and reads[i].t - reads[prev_seen].t <= HOLD else SlotState()
            out[i][s] = old.model_copy(update={"seen": False})
    return swaps


def _whole(hp_max: int | None, hero: str | None) -> int | None:
    """21칸을 7칸으로 잘못 센 것을 바로잡는다. 밝은 배경 앞에서는 칸 사이의 선이 셋에 하나만 뚜렷하다. 디바는 정말 7칸일 때가 있다."""
    known = default_table().get(hero)
    return CAPPED if hp_max == CAPPED // 3 and known and known.hp >= CAPPED and hero != "dva" else hp_max


def _plain_max(rs: list, maxes: list[int | None], more: list[bool], hero: list[str | None], h: str | None) -> int | None:
    """추가 체력이 없을 때의 최대 체력. 본 적이 없으면 영웅 자료표의 값."""
    votes: Counter = Counter()
    for r, m, o, x in zip(rs, maxes, more, hero):
        if m and not o and x == h:
            votes[m] += (r.bar.hp or 0.0) ** 2
    known = default_table().get(h)
    seen = votes.most_common(1)[0][0] if votes else None
    if known and (seen is None or seen == CAPPED < known.hp):  # 21칸이면 그보다 많을 수 있다
        return known.hp
    return seen


def _within(hp: float | None, bar: BarReading) -> tuple[float, float, float]:
    """체력 종류를 hp 안에 맞춘다. 바의 오른쪽 끝부터 깎이므로 넘치는 만큼 추가 체력, 보호막, 방어구 순서로 던다."""
    out, spare = [bar.armor, bar.shield, bar.over], (bar.hp or 0.0) - (hp or 0.0)
    for k in (2, 1, 0):
        cut = min(max(spare, 0.0), out[k])
        out[k], spare = out[k] - cut, spare - cut
    return tuple(round(x, 4) for x in out)


def _exact_health(reads: list[FrameRead], pov: list[int | None], slots: list[list[SlotState]]) -> None:
    """1인칭 화면에는 시점 선수의 체력이 숫자로 나온다. 체력바와 어긋나지 않으면 숫자를 쓴다."""
    for i, r in enumerate(reads):
        if not r.pov_hp or pov[i] is None or not slots[i]:
            continue
        s, (now, full), bar = slots[i][pov[i]], r.pov_hp, r.slots[pov[i]].bar
        # 추가 체력의 비율로 어림한 최대 체력도 숫자로 바로잡는다
        if s.alive and s.over and bar.loose and s.hp and full > bar.base and abs(full - s.hp_max) <= OVER_NEAR and abs(now / full - s.hp) <= 0.08:
            hp, over = round(now / full, 3), 1 - bar.base / full
            slots[i][pov[i]] = s.model_copy(update={"hp": hp, "hp_max": full, "over": round(min(over, hp), 4)})
            continue
        if s.alive and s.hp is not None and s.hp_max == full and abs(now / full - s.hp) <= 0.08:
            slots[i][pov[i]] = s.model_copy(update={"hp": round(now / full, 3)})


def _despike(v: list[float | None]) -> list[float | None]:
    """한 장에서만 튄 값과 한 장만 비어 있는 값을 앞뒤로 메운다."""
    out = list(v)
    for i in range(1, len(v) - 1):
        a, b = v[i - 1], v[i + 1]
        if a is None or b is None:
            continue
        if v[i] is None or (abs(a - b) <= 0.1 and abs(v[i] - a) > 0.4 and abs(v[i] - b) > 0.4):
            out[i] = (a + b) / 2
    return out


def _ult(v: list[int | None], active: list[bool], resets: set[int]) -> tuple[list[int | None], list[bool]]:
    """궁극기 %는 쓰거나 영웅을 바꿀 때만 줄어든다. 앞뒤와 모두 어긋난 값은 잘못 읽은 것이다."""
    out, using = list(v), list(active)
    known = [i for i, x in enumerate(v) if x is not None]
    for a, i, b in zip(known, known[1:], known[2:]):
        if any(a < r <= b for r in resets):
            continue
        lo, hi = v[a], v[b]
        if lo <= hi and not lo <= v[i] <= hi:
            out[i], using[i] = None, False
    # 쓰는 중이라는 그림이 어두워지면(죽었을 때) 다 찼다는 그림으로 읽힌다. 다 찼다가 아무것도 안 하고 0이 될 수는 없다
    on: int | None = None
    for i in range(len(out)):
        if i in resets:
            on = None
        elif out[i] is None:
            continue
        elif using[i]:
            on = i
        elif on is not None and out[i] >= 100:
            j = next((j for j in range(i, len(out)) if j in resets or out[j] is not None and (out[j] < 100 or using[j])), None)
            if j is not None and j not in resets and out[j] <= 15 and not using[j]:
                out[on + 1 : j], using[on + 1 : j] = [0] * (j - on - 1), [True] * (j - on - 1)
            on = None
        else:
            on = None
    last = None
    for i in range(len(out)):
        if i in resets:
            last = None
        if out[i] is not None:
            last = i
        elif last is not None and i - last <= 4:
            nxt = next((j for j in range(i + 1, min(i + 5, len(out))) if out[j] is not None), None)
            # 뒤의 값이 더 크거나 같을 때만 앞의 값을 이어 쓴다
            if nxt is not None and out[nxt] >= out[last]:
                out[i], using[i] = out[last], using[last] and using[nxt]
    return out, using


# ---------------------------------------------------------------- 가운데 글자


def _centers(reads: list[FrameRead], boards: list[CenterState | None]) -> list[CenterState | None]:
    n = len(reads)
    clocks = {k: _clock([(r.t, parse_clock(r.text[k]) if k in r.text else None) for r in reads]) for k in ("clock_left", "clock_right")}
    prog = {k: _progress([(r.t, r.text.get(k)) for r in reads]) for k in ("progress_left", "progress_right")}
    goal = _objective([None if is_wait(g := parse_objective(r.text.get("objective", ""))) else g for r in reads])
    ts = [r.t for r in reads]
    late = _late(ts, [r.late for r in reads])
    left, right = (_points(ts, [r.score[k] if board is None and _has_cart(r) else None for r, board in zip(reads, boards)]) for k in (0, 1))
    out: list[CenterState | None] = []
    for i in range(n):
        if not reads[i].hud:
            out.append(None)
            continue
        if boards[i] is not None:
            out.append(boards[i])
            continue
        c = CenterState(
            objective=goal[i], clock_left=clocks["clock_left"][i], clock_right=clocks["clock_right"][i],
            progress_left=prog["progress_left"][i], progress_right=prog["progress_right"][i],
            score_left=left[i], score_right=right[i], overtime=late[i],
        )
        out.append(c)
    return out


def _has_cart(r: FrameRead) -> bool:
    """화물 점수판이 있는 화면인지. 없는 화면의 무늬가 점수로 읽힐 수 있어 거리나 시계가 함께 읽힌 때만 믿는다."""
    return any(parse_progress(r.text.get(k, "")) for k in ("progress_left", "progress_right")) or any(
        parse_clock(r.text.get(k, "")) is not None for k in ("clock_left", "clock_right"))


def _late(ts: list[float], v: list[bool | None]) -> list[bool]:
    """화물 경기의 추가 시간. 불꽃 효과가 한 장만 비슷하게 보일 수 있어 앞뒤 1초의 다수결로 정한다."""
    known = [i for i, x in enumerate(v) if x is not None]
    at = np.array([ts[i] for i in known])
    out = []
    for t in ts:
        a, b = np.searchsorted(at, (t - 1.01, t + 1.01)) if len(at) else (0, 0)
        near = [v[known[k]] for k in range(a, b)]
        out.append(2 * sum(near) > len(near) and sum(near) >= 2)
    return out


def _progress(v: list[tuple[float, str | None]]) -> list[str | None]:
    """화물이 간 거리. 혼합 맵의 첫 거점은 거리 대신 점령률이 나온다."""
    pct = _hold([p if raw and (p := parse_progress(raw)) and p.endswith("%") else None for _, raw in v])
    far = _meters([t for t, _ in v], [parse_meters(raw) if raw else [] for _, raw in v])
    return [p if p is not None else None if m is None else f"{m:.2f}미터" for p, m in zip(pct, far)]


CART_RATE, CART_SLACK, CART_BEND = 2.3, 0.6, 0.6
"""화물은 1초에 이보다 멀리 가지 못한다(미터). CART_BEND는 앞뒤를 이은 곧은 선에서 벗어나도 되는 거리다."""
SKIP, LEAP, AHEAD = 2.0, 4.0, 8
"""읽은 값을 버리는 값, 거리가 갑자기 바뀌었다고 보는 값, 앞으로 거슬러 볼 장수. 경유지를 지나면 거리는 0부터 다시 센다."""


def _meters(ts: list[float], seen: list[list[tuple[float, float]]]) -> list[float | None]:
    """장마다 가능한 거리들 중에서 화물이 실제로 움직일 수 있는 흐름을 고른다. 못 읽은 사이는 앞뒤를 이어 어림한다."""
    known = [i for i, x in enumerate(seen) if x]
    if not known:
        return [None] * len(ts)

    def near(a: int, u: float, b: int, w: float) -> bool:
        return abs(u - w) <= CART_RATE * (ts[b] - ts[a]) + CART_SLACK

    cost: list[list[float]] = []
    back: list[list[tuple[int, int] | None]] = []
    for k, i in enumerate(known):
        cost.append([])
        back.append([])
        for v, doubt in seen[i]:
            best, came = SKIP * k, None
            for q in range(max(k - AHEAD, 0), k):
                for z, (u, _) in enumerate(seen[known[q]]):
                    total = cost[q][z] + SKIP * (k - q - 1) + (0.0 if near(known[q], u, i, v) else LEAP)
                    if total < best or came is None and total <= best:
                        best, came = total, (q, z)
            cost[k].append(best + doubt)
            back[k].append(came)
    _, k, z = min((cost[k][z] + SKIP * (len(known) - 1 - k), k, z) for k in range(max(len(known) - AHEAD, 0), len(known)) for z in range(len(cost[k])))
    good: list[tuple[int, float]] = []
    at: tuple[int, int] | None = (k, z)
    while at is not None:
        good.append((known[at[0]], seen[known[at[0]]][at[1]][0]))
        at = back[at[0]][at[1]]
    good.reverse()
    # 앞뒤가 똑같은데 잠깐만 다른 값은 잘못 읽은 것이다. 화물이 정확히 같은 자리로 돌아오는 일은 없다
    for size in (1, 2, 3):
        for q in range(len(good) - size - 1):
            (a, u), (b, w) = good[q], good[q + size + 1]
            if u == w and ts[b] - ts[a] <= 4:
                good[q + 1 : q + size + 1] = [(i, u) for i, _ in good[q + 1 : q + size + 1]]
    # 숫자 하나를 비슷한 숫자로 읽으면 1미터쯤 튄다. 앞뒤 사이를 벗어나거나 곧은 흐름에서 많이 벗어난 값은 앞뒤로 어림한다
    line = list(good)
    for (a, u), q, (b, w) in zip(line, range(1, len(line)), line[2:]):
        i, v = line[q]
        want = u + (w - u) * (ts[i] - ts[a]) / (ts[b] - ts[a])
        if ts[b] - ts[a] <= 2.1 and near(a, u, b, w) and (not min(u, w) - 0.05 <= v <= max(u, w) + 0.05 or abs(v - want) > CART_BEND):
            good[q] = (i, round(want, 2))
    # 혼자 떨어져 있는 값은 화물 점수판이 아닌 데서 읽혔을 수 있다
    linked = [near(i, u, j, w) and ts[j] - ts[i] <= 5 for (i, u), (j, w) in zip(good, good[1:])]
    good = [x for x, before, after in zip(good, [False, *linked], [*linked, False]) if before or after]
    if not good:
        return [None] * len(ts)
    out: list[float | None] = [None] * len(ts)
    for (a, u), (b, w) in zip(good, [*good[1:], (len(ts), good[-1][1])]):
        for i in range(a, b):
            if i == a or ts[i] - ts[a] <= 2:
                out[i] = u
            if b == len(ts) or ts[b] - ts[a] > 6:
                continue
            if near(a, u, b, w):
                out[i] = round(u + (w - u) * (ts[i] - ts[a]) / (ts[b] - ts[a]), 2)
            elif 2 * (ts[i] - ts[a]) > ts[b] - ts[a]:  # 경유지를 지났다. 가까운 쪽의 값을 쓴다
                out[i] = w
    return out


def _points(ts: list[float], v: list[int | None]) -> list[int | None]:
    """화물 경기의 점수. 앞뒤 POINT_NEAR초의 다수결로 정하고, 못 읽은 틈은 앞뒤가 같으면 그 값이고, 아니면 잠깐만 앞의 값을 잇는다."""
    known = [i for i, x in enumerate(v) if x is not None]
    at = np.array([ts[i] for i in known])
    out: list[int | None] = [None] * len(v)
    for i, t in enumerate(ts):
        a, b = np.searchsorted(at, (t - POINT_NEAR, t + POINT_NEAR + 1e-6)) if len(at) else (0, 0)
        near = Counter(v[known[k]] for k in range(a, b))
        if near and (top := near.most_common(1)[0])[1] >= 3 and 2 * top[1] > near.total():
            out[i] = top[0]
    read = [i for i, x in enumerate(out) if x is not None]
    for a, b in zip(read, read[1:]):
        if out[a] == out[b] and ts[b] - ts[a] <= POINT_GAP:
            out[a + 1 : b] = [out[a]] * (b - a - 1)
    return _hold(out)


def _boards(reads: list[FrameRead]) -> list[CenterState | None]:
    """점령전 점수판. 한 장에서 잘못 읽은 숫자는 앞뒤와 맞춰 보고 버린다. 점령전이 아니면 모두 None."""
    out: list[CenterState | None] = [None] * len(reads)
    at = _on_point(reads)
    if len(at) < 3:
        return out
    ts = [reads[i].t for i in at]
    c = [reads[i].control for i in at]
    left, right = (_steady(ts, [x.pct[s] for x in c]) for s in (0, 1))
    opens = _until_open(ts, _clock(list(zip(ts, [x.opens_in for x in c]))))
    opens = _count_on(ts, opens, c)
    # 거점이 잠겨 있는 동안의 점령률은 늘 0이다
    left, right = ([0 if o is not None else x for o, x in zip(opens, v)] for v in (left, right))
    score = _scores(ts, c, left, right)
    n = len(at)

    def middle(v: list, k: int):
        near = v[max(k - 1, 0) : k + 2]
        return Counter(near).most_common(1)[0][0] if len(near) == 3 and v[k] not in (near[0], near[2]) and near[0] == near[2] else v[k]

    owner = [x.owner for x in c]
    late = [x.overtime for x in c]
    k = -1
    for i, r in enumerate(reads):
        while k + 1 < n and at[k + 1] <= i:
            k += 1
        # 점수판이 가려진 사이는 앞의 값을 쓴다
        j = k if k >= 0 and r.t - ts[k] <= 6 else k + 1 if k + 1 < n and ts[k + 1] - r.t <= 2 else None
        if not r.hud or j is None:
            continue
        locked = opens[j] is not None
        out[i] = CenterState(
            progress_left=None if left[j] is None else f"{left[j]}%", progress_right=None if right[j] is None else f"{right[j]}%",
            score_left=score[j][0], score_right=score[j][1], owner=None if locked else middle(owner, j),
            opens_in=round(max(opens[j] - max(r.t - ts[j], 0), 0), 1) if locked else None, overtime=bool(middle(late, j)),
        )
    return out


def _on_point(reads: list[FrameRead]) -> list[int]:
    """점령전 점수판을 읽은 화면들. 화물을 미는 경기의 무늬가 점수판처럼 읽힌 것은 뺀다."""
    at = [i for i, r in enumerate(reads) if r.control]
    cart = [r.t for r in reads if any(parse_meters(r.text.get(k, "")) for k in ("progress_left", "progress_right"))]
    ts = [reads[i].t for i in at]

    def count(v: list[float], t: float) -> int:
        return bisect_right(v, t + 5) - bisect_left(v, t - 5)

    return [i for i, t in zip(at, ts) if count(ts, t) >= count(cart, t)]


def _count_on(ts: list[float], v: list[float | None], c: list[ControlRead]) -> list[float | None]:
    """남은 시간을 못 읽은 화면은 앞에서 읽은 때부터 센다. 거점이 열리면 점수판이 제자리로 올라가므로 거기서 멈춘다."""
    out = list(v)
    for i in range(1, len(v)):
        if out[i] is None and out[i - 1] is not None and c[i].y >= TIMER_Y and c[i].owner is None and ts[i] - ts[i - 1] <= 10:
            left = round(out[i - 1] - (ts[i] - ts[i - 1]), 1)
            out[i] = left if left > 0 else None
    return out


def _until_open(ts: list[float], v: list[float | None]) -> list[float | None]:
    """문이 열리기를 기다리는 시간이 끝나면 거점이 열리는 시간을 다시 센다. 앞의 것도 거점이 열릴 때까지로 바꾼다."""
    out = list(v)
    after: int | None = None
    for i in range(len(v) - 1, -1, -1):
        if v[i] is None:
            continue
        if after is not None and v[after] > v[i] + 3 and -1 <= ts[after] - (ts[i] + v[i]) <= 5 and 15 <= v[after] <= 45:
            j = i
            while j >= 0 and ts[i] - ts[j] <= 60:
                if v[j] is not None:
                    if abs(v[j] - v[i] - (ts[i] - ts[j])) > 2:
                        break
                    out[j] = round(v[after] + ts[after] - ts[j], 1)
                j -= 1
        after = i
    return out


def _steady(ts: list[float], v: list[int | None]) -> list[int | None]:
    """앞뒤 세 값 중 절반 이상과 어울리지 않는 값은 잘못 읽은 것이다. 빈 곳은 직전 값으로 채운다."""
    known = [i for i, x in enumerate(v) if x is not None]
    # 점령률은 줄지 않는다. 앞뒤는 이어지는데 혼자 벗어난 값(37, 33, 40)은 잘못 읽은 것이다
    known = [i for k, i in enumerate(known) if not (0 < k < len(known) - 1 and v[known[k - 1]] <= v[known[k + 1]] and not v[known[k - 1]] <= v[i] <= v[known[k + 1]])]
    out: list[int | None] = [None] * len(v)
    for k, i in enumerate(known):
        near = [known[j] for j in range(max(k - 3, 0), min(k + 4, len(known))) if j != k and abs(ts[known[j]] - ts[i]) <= 8]
        if not near or 2 * sum(abs(v[i] - v[j]) <= PCT_RATE * abs(ts[i] - ts[j]) + 2 for j in near) >= len(near):
            out[i] = v[i]
    last = None
    for i in range(len(v)):
        if out[i] is None and last is None:
            nxt = next((j for j in range(i + 1, len(v)) if out[j] is not None), None)
            if nxt is not None and ts[nxt] - ts[i] <= 3:
                out[i] = out[nxt]
        if out[i] is not None:
            last = i
        elif last is not None and ts[i] - ts[last] <= 10:
            out[i] = out[last]
            nxt = next((j for j in range(i + 1, len(v)) if out[j] is not None or ts[j] - ts[last] > 10), None)
            if nxt is not None and out[nxt] is not None and 0 < out[nxt] - out[last] <= PCT_RATE * (ts[nxt] - ts[last]) + 1:
                out[i] = int(out[last] + (out[nxt] - out[last]) * (ts[i] - ts[last]) / (ts[nxt] - ts[last]))
    return out


def _scores(ts: list[float], c: list, left: list[int | None], right: list[int | None]) -> list[tuple[int | None, int | None]]:
    """점수는 거점 하나가 끝날 때만 한 점씩 오른다. 읽은 값과 가장 덜 어긋나는 흐름을 고른다."""
    states = [(a, b) for a in range(4) for b in range(4)]
    n, m = len(c), len(states)
    miss = np.zeros((n, m))
    for i, x in enumerate(c):
        for s, st in enumerate(states):
            miss[i, s] = sum(q is not None and q != w for q, w in zip(x.score, st))
    step = np.full((m, m), 60.0)
    for a, (p, q) in enumerate(states):
        for b, (u, v) in enumerate(states):
            if a == b:
                step[a, b] = 0
            elif (u - p, v - q) in ((1, 0), (0, 1)):
                step[a, b] = 12
    cost, back = miss[0].copy(), np.zeros((n, m), int)
    for i in range(1, n):
        if ts[i] - ts[i - 1] > GAME_GAP:  # 화면이 오래 끊겼으면 다음 경기일 수 있다
            move = cost[:, None] + (step > 0)
            back[i] = move.argmin(axis=0)
            cost = move.min(axis=0) + miss[i]
            continue
        old = max(left[i - 1] or 0, right[i - 1] or 0)
        fresh = old >= 15 and max(left[i] or 0, right[i] or 0) <= 3
        jump = any(a is not None and b is not None and abs(a - b) > PCT_RATE * (ts[i] - ts[i - 1]) + 4 for a, b in ((left[i - 1], left[i]), (right[i - 1], right[i])))
        move = cost[:, None] + (np.where(step == 60, 8.0, np.where(step == 12, 1.0, step)) if fresh else np.where(step == 60, 14.0, np.where(step == 12, 5.0, step)) if jump else step)
        for k, pct in enumerate((left, right)):
            # 점령률이 100%가 된 순간에 그 팀이 한 점을 얻는다. 경기가 여기서 끝나면 새 점수는 잠깐만 보인다
            if pct[i] == 100 and pct[i - 1] not in (None, 100):
                for a, st in enumerate(states):
                    if st[k] < 3:
                        b = states.index((st[0] + (k == 0), st[1] + (k == 1)))
                        move[a, b] = min(move[a, b], cost[a] + 1)
        back[i] = move.argmin(axis=0)
        cost = move.min(axis=0) + miss[i]
    s = int(cost.argmin())
    path = [s]
    for i in range(n - 1, 0, -1):
        s = int(back[i, s])
        path.append(s)
    path.reverse()
    sure = [any(x.score[k] is not None for x in c) for k in (0, 1)]
    return [tuple(states[s][k] if sure[k] else None for k in (0, 1)) for s in path]


def _jumps(
    reads: list[FrameRead], live: list[bool], centers: list[CenterState | None], cuts: list[float], still: list[bool]
) -> set[int]:
    """컷 편집이나 되감기로 경기 시간이 끊긴 곳. 끊긴 뒤 첫 화면의 번호를 모은다.

    시점만 바꾼 것도 화면은 한순간에 바뀐다. 그래서 점령률, 시계, 체력, 궁극기가 자연스럽게 이어지는지까지 본다.
    점수판은 가려지기도 하고 확대된 화면에서는 안 보이므로, 바로 앞이 아니라 마지막으로 읽은 값과 견준다.
    """
    idx = [i for i in range(len(reads)) if live[i]]
    clock = [0.0]
    for i in range(1, len(reads)):
        clock.append(clock[-1] + (0.0 if still[i - 1] and still[i] else reads[i].t - reads[i - 1].t))

    def values(i: int) -> dict[str, float]:
        """이 화면에서 직접 읽은 점령률과 시계."""
        c, r = centers[i], reads[i]
        out: dict[str, float] = {}
        if c and r.control:
            for k, p in (("left", c.progress_left), ("right", c.progress_right)):
                if p and p.endswith("%"):
                    out[k] = float(p[:-1])
            if c.opens_in is not None:
                out["opens_in"] = c.opens_in
        elif c:
            out |= {k: getattr(c, k) for k in ("clock_left", "clock_right") if k in r.text and getattr(c, k) is not None}
        return out

    marks = sorted(cuts)
    out: set[int] = set()
    known: dict[str, tuple[float, float, float]] = {}
    """이름: (값, 읽은 경기 시간, 읽은 영상 시각)"""
    for a, b in zip([None, *idx], idx):
        now, t, g = values(b), reads[b].t, clock[b]
        proof, since = 0, reads[a].t if a is not None else t
        # 새 거점이 열리면 점령률은 0부터 다시 시작한다
        opened = max(now.get("left", 9), now.get("right", 9)) <= 1 and max((known[k][0] for k in ("left", "right") if k in known), default=0) >= 80
        for k, v in now.items():
            if k not in known:
                continue
            old, og, ot = known[k]
            gone = g - og
            if k in ("left", "right"):
                odd = not opened and (v - old > PCT_RATE * gone + 3 or v < old - 1)
            else:
                # 시계는 1초에 1초씩 준다. 늘어난 것은 거점을 차지해 시간이 더해졌을 수 있어 컷이 있을 때만 되감기로 본다
                odd = old - v > gone + 3 or (v - old > 3 and k != "opens_in" and any(ot < c <= t + 1e-6 for c in marks))
            if odd:
                proof, since = 2, min(since, ot)
        if a is not None:
            both = [(p, q) for p, q in zip(reads[a].slots, reads[b].slots) if p.seen and q.seen]
            # 죽거나 되살아난 것은 끊기지 않아도 한순간에 바뀐다. 둘 다 살아 있던 칸만 센다
            moved = sum(abs(p.bar.hp - q.bar.hp) >= 0.3 for p, q in both if p.bar.hp and q.bar.hp)
            rate = 6 + 3 * (reads[b].t - reads[a].t)
            ults = sum(
                p.ult is not None and q.ult is not None and not -1 <= q.ult - p.ult <= rate and not (p.ult >= 90 and q.ult <= 15)
                for p, q in both
            )
            proof += (moved >= 3) + (moved >= 6) + (ults >= 2) + (ults >= 4)
        inside = [c for c in marks if since < c <= t + 1e-6]
        if proof >= (1 if inside else 2):
            at = next((i for i in idx if reads[i].t + 1e-6 >= inside[-1]), b) if inside else b
            if at not in out:
                out.add(at)
                known = {}
                # 방금 읽은 값은 끊긴 뒤의 값이므로 여기서부터 다시 견준다
        known |= {k: (v, g, t) for k, v in now.items()}
    return out


def _paused(
    live: list[bool], kinds: list[ViewKind], slots: list[list[SlotState]], centers: list[CenterState | None], still: list[bool]
) -> list[bool]:
    """경기가 멈춰 있던 화면. 멈춘 채 자유 시점으로 둘러보는 동안에는 화면이 움직이므로 앞뒤의 HUD 값으로 판단한다."""
    n, out = len(live), list(still)

    def same(i: int, j: int) -> bool:
        a, b, p, q = centers[i], centers[j], slots[i], slots[j]
        if a is None or b is None or any(x.alive != y.alive or x.hp is None or y.hp is None or abs(x.hp - y.hp) > 0.02 for x, y in zip(p, q)):
            return False
        if (a.progress_left, a.progress_right, a.clock_left, a.clock_right) != (b.progress_left, b.progress_right, b.clock_left, b.clock_right):
            return False
        if a.opens_in is not None or b.opens_in is not None:
            return a.opens_in is not None and b.opens_in is not None and abs(a.opens_in - b.opens_in) <= 1.0
        # 모두 체력이 가득한 조용한 순간에는 멈추지 않아도 값이 같다. 흐르고 있었다면 달라졌을 값이 있어야 한다
        return a.owner is not None or a.clock_right is not None or sum(x.alive is True and 0.05 < x.hp < 0.95 for x in p) >= 2

    for a, b in _runs([k is ViewKind.FREE for k in kinds]):
        if a > 0 and b < n and live[a - 1] and live[b] and same(a - 1, b):
            out[a:b] = [True] * (b - a)
            # 둘러보기 바로 앞뒤의 멈춘 화면과 이어지게 한다
            out[a - 1] = out[b] = True
    return out


def _one_digit(a: float, b: float) -> bool:
    """남은 시간 a와 b를 'M:SS'로 적었을 때 한 글자만 다른가."""
    x, y = (f"{int(s) // 60:02d}{int(s) % 60:02d}" for s in (a, b))
    return sum(p != q for p, q in zip(x, y)) == 1


def _fix_digits(v: list[tuple[float, float | None]]) -> list[tuple[float, float | None]]:
    """한동안 같은 숫자를 잘못 읽은 것(4:59를 4:39로)을 바로잡는다.

    남은 시간은 1초에 1초씩 줄므로 (읽은 값 + 시각)은 그대로거나, 시간이 더해질 때만 커진다. 잠깐 작아졌다가 원래대로
    돌아왔고 그동안의 값이 거의 다 한 글자만 다르면 잘못 읽은 것이다.
    """
    known = [i for i, (_, x) in enumerate(v) if x is not None]
    ends = [v[i][0] + v[i][1] for i in known]
    out, k = list(v), 1

    def proven(k: int) -> bool:
        """십의 자리가 다른 때에도 같은 흐름이었나. 아니면 k번째 값이 오히려 잘못 읽은 것일 수 있다."""
        t, x = v[known[k]]
        near = (j for j in range(k - 1, -1, -1) if t - v[known[j]][0] <= DIGIT_MAX)
        return any(abs(ends[j] - ends[k]) <= 1.5 and v[known[j]][1] // 10 != x // 10 for j in near)

    while k < len(known):
        base = ends[k - 1]
        if abs(ends[k] - base) < DIGIT_OFF:
            k += 1
            continue
        # 커진 것은 거점을 차지해 더해졌거나 되감은 것일 수 있다. 분이 바뀌었거나(1:45를 11:45로) 금방 돌아올 때만(1:17을 1:47로) 의심한다
        most = DIGIT_MAX
        if 0 < ends[k] - base < 55:
            most = DIGIT_BLINK
            if not proven(k - 1):
                k += 1
                continue
        stop = next((j for j in range(k + 1, len(known)) if v[known[j]][0] - v[known[k - 1]][0] > most or abs(ends[j] - base) <= 1.5), None)
        run = known[k:stop] if stop is not None and abs(ends[stop] - base) <= 1.5 else []
        # 다른 글자까지 잘못 읽은 화면이 한두 장 섞이기도 한다
        if run and sum(any(_one_digit(v[i][1], base - v[i][0] + d) for d in (0, -1, 1)) for i in run) >= DIGIT_SURE * len(run):
            for i in run:
                out[i] = (v[i][0], round(base - v[i][0], 1))
            k = stop
        k += 1
    return out


def _clock(v: list[tuple[float, float | None]]) -> list[float | None]:
    """시계는 1초에 1초보다 빨리 변하지 않는다. 앞뒤와 모두 어긋나면 버리고, 짧은 빈틈은 이어 준다."""
    v = _fix_digits(v)
    known = [i for i, (_, x) in enumerate(v) if x is not None]

    def fits(a: int, b: int) -> bool:
        return abs(v[a][1] - v[b][1]) <= abs(v[a][0] - v[b][0]) + 1.5

    good = []
    for k, i in enumerate(known):
        near = [known[j] for j in (k - 2, k - 1, k + 1, k + 2) if 0 <= j < len(known)]
        if not near or sum(fits(i, j) for j in near) * 2 >= len(near):
            good.append(i)
    out: list[float | None] = [None] * len(v)
    for i in good:
        out[i] = v[i][1]
    for a, b in zip(good, good[1:]):
        if b - a > 1 and v[b][0] - v[a][0] <= 5 and fits(a, b):
            for i in range(a + 1, b):
                w = (v[i][0] - v[a][0]) / (v[b][0] - v[a][0])
                out[i] = round(v[a][1] * (1 - w) + v[b][1] * w, 1)
    if good and good[-1] < len(v) - 1 and v[-1][0] - v[good[-1]][0] <= 2:
        out[good[-1] + 1 :] = [v[good[-1]][1]] * (len(v) - good[-1] - 1)
    return out


def _hold(v: list, limit: int = 4) -> list:
    out, last = list(v), None
    for i, x in enumerate(v):
        if x is not None:
            last = i
        elif last is not None and i - last <= limit:
            out[i] = v[last]
    return out


def _objective(v: list[str | None]) -> list[str | None]:
    """잘못 읽은 문구를 자주 나온 문구 중 가장 비슷한 것으로 바꾼다."""
    count = Counter(x for x in v if x)
    # "호위하십시오"와 "저지하십시오"처럼 두 글자만 다른 진짜 문구가 있어서, 자주 나온 것은 각각 인정한다
    common: list[str] = []
    for x, n in count.most_common():
        if (n >= max(3, 0.05 * sum(count.values())) or not common) and all(similarity(x, c) < 0.85 for c in common):
            common.append(x)

    def fix(x: str | None) -> str | None:
        if x is None:
            return None
        best = max(common, key=lambda c: similarity(x, c))
        return best if similarity(x, best) >= 0.6 else None

    out = _hold([fix(x) for x in v])
    # 앞이 잘려 읽히면 다른 문구가 된다. 한 장만 다른 것은 앞뒤를 따른다
    return [a if a == b and a is not None else x for a, x, b in zip([None, *out], out, [*out[1:], None])]


def _replays(reads: list[FrameRead], centers: list[CenterState | None]) -> list[tuple[int, int]]:
    """시계가 거꾸로 뛰었다가 원래 흐름으로 돌아오는 구간. 방송의 다시 보기다."""
    out: list[tuple[int, int]] = []
    for side in ("clock_left", "clock_right"):
        pts = [(i, reads[i].t, getattr(c, side)) for i, c in enumerate(centers) if c and getattr(c, side) is not None]
        for k in range(1, len(pts)):
            i0, t0, c0 = pts[k - 1]
            i1, t1, c1 = pts[k]
            if out and i1 < out[-1][1] or c1 - c0 <= 3:
                continue
            for i2, t2, c2 in pts[k + 1 :]:
                if t2 - t1 > REPLAY_MAX:
                    break
                # 되돌아온 시계가 그동안 계속 흘렀다고 보면 맞아떨어지는지 확인한다
                if c2 <= c0 and abs((c0 - c2) - (t2 - t0)) <= 3 and c1 - (t2 - t1) > c2 + 3:
                    out.append((i0 + 1, i2))
                    break
    merged: list[tuple[int, int]] = []
    for a, b in sorted(out):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


# ---------------------------------------------------------------- 이름


def _turn(reads: list[FrameRead], live: list[bool], a: int, b: int) -> float:
    """다음 경기가 시작된 시각. 이름은 여러 장을 모아 읽어 늦게 알게 되므로, 그 사이에 영웅이 한꺼번에 바뀐 때를 찾는다."""
    old: list[str | None] = [None] * SLOTS
    for i in range(max(a, 0), b + 1):
        if live[i]:
            now = [x.hero if x.seen else None for x in reads[i].slots]
            if sum(bool(x and y and x != y) for x, y in zip(old, now)) >= NEXT_MATCH:
                return reads[i].t
            old = [y or x for x, y in zip(old, now)]
    return reads[b].t


def _rosters(reads: list[FrameRead], live: list[bool], pov: list[int | None], end: float) -> list[Roster]:
    """이름은 경기 내내 같다. 네 명 이상이 한꺼번에 달라지면 다음 경기로 본다."""
    books: list[tuple[float, list[list[str]]]] = []
    before = -1
    for i, r in enumerate(reads):
        if not live[i] or not r.names:
            continue
        now = [vote_name(x)[0] for x in r.names]
        if books:
            start, votes = books[-1]
            old = [vote_name(x)[0] for x in votes]
            alike = [similarity(a, b) >= 0.4 if a and b else None for a, b in zip(now, old)]
            if sum(x is not None for x in alike) >= 5 and alike.count(False) >= 4:
                sides = [alike[:TEAM_SIZE], alike[TEAM_SIZE:]]
                if start and r.t - start <= BLURRED and any(x.count(True) >= 3 and False not in x for x in sides):
                    # 경기가 바뀌는 장면에서 한 팀의 이름만 뭉개져 읽힌 것이다. 같은 경기로 보고 뭉개진 이름은 버린다
                    books[-1] = (start, [v if ok else [] for v, ok in zip(votes, alike)])
                else:
                    books.append((_turn(reads, live, before, i), [[] for _ in range(SLOTS)]))
        else:
            books.append((0.0, [[] for _ in range(SLOTS)]))
        for s in range(SLOTS):
            books[-1][1][s].extend(r.names[s])
        before = i
    out = []
    for k, (start, votes) in enumerate(books):
        stop = books[k + 1][0] if k + 1 < len(books) else end
        names = [vote_name(v)[0] for v in votes]
        # 화면 아래 이름표는 글자가 더 크다. 그 선수 시점이 있었다면 함께 센다
        for s in range(SLOTS):
            tags = [r.pov_name for i, r in enumerate(reads) if live[i] and pov[i] == s and start <= r.t < stop and r.pov_name]
            tags = [x for x in tags if not names[s] or similarity(x, names[s]) >= 0.4]
            if len(tags) >= 3:
                names[s] = vote_name(votes[s] + tags * 2)[0]
        out.append(Roster(start=start, end=max(stop, start), names=names))
    return out

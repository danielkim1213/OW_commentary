"""기절, 수면, 치유 차단, 강화 읽기. 관전 화면은 위쪽 선수 칸에 이 넷을 표시한다.

기절하거나 잠들면 이름칸이 하얗게 변하고, 초상화 위에 흰 별 세 개(기절)나 Z 세 개(수면)가 뜬다.
되살아나거나 영웅을 바꿀 때도 이름칸이 잠깐 하얗게 번쩍이지만 별이나 Z는 없다. 
치유가 막히면 체력바 둘레에 자홍색 테두리가 생긴다.
나노 강화제를 받으면 이름칸은 그대로이고 흰 화살표 세 개가 왼쪽, 가운데, 오른쪽에서 차례로 떠오르기를 1초마다 되풀이한다.

실제 영상에서 확인한 것은 이 넷뿐이다. 빙결, 해킹, 속박은 표시를 본 적이 없어 읽지 않는다.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from ..schema import SLOTS, Event, EventType, FrameState, StatusKind, StatusSpan, side_of
from .layout import CANVAS_H, CANVAS_SCALE, CANVAS_TOP, HudProfile

PLATE = 0.35
"""이름칸에서 하얀 화소가 이만큼이면 하얗게 변한 것으로 본다. 검은 이름과 글자 테두리가 나머지를 차지한다."""
MARK = 0.35
"""별이나 Z의 자리가 둘레보다 이만큼 더 하얘야 그 표시로 본다."""
APART = 0.15
"""별은 Z보다 이만큼 더 뚜렷해야 한다. 떠오르는 중인 Z가 마우가처럼 밝은 초상화에서는 별과 0.46까지 비슷해지지만, 그때도 Z의 점수가 함께 높다."""
BAN = 16.0
"""테두리가 바로 안쪽과 바깥쪽보다 이만큼 더 자홍색이어야 한다. 보라색 벽 앞에서는 둘레까지 함께 보라색이라 걸리지 않는다."""

STAR_LEFT = ((56.5, 71.5), (62.0, 71.5), (62.0, 76.0), (56.5, 76.0))
STAR_RIGHT = ((89.5, 74.0), (97.0, 74.0), (97.0, 81.0), (89.5, 81.0))
Z_LEFT = ((53.5, 76.5), (60.5, 71.5), (61.5, 72.0), (60.8, 80.5), (65.5, 78.5), (66.5, 80.0), (60.8, 85.0), (60.0, 84.5), (60.2, 75.5), (55.0, 79.0))
Z_RIGHT = ((82.5, 80.0), (90.0, 82.0), (88.5, 84.5), (85.0, 86.0), (88.0, 87.0), (87.5, 89.5), (81.0, 87.5), (81.5, 86.0), (85.0, 84.0), (82.0, 82.5))
"""표시가 놓이는 자리 (칸의 왼쪽 끝과 기준 화면의 위쪽 끝에서 잰 좌표). 영웅과 팀이 달라도 같다."""


@dataclass(frozen=True)
class Mark:
    """한 칸을 한 번 읽은 결과."""

    plate: bool = False
    kind: StatusKind | None = None
    """기절이나 수면. 이름칸이 하얀데도 별이나 Z가 뚜렷하지 않으면 None."""
    ban: bool = False
    boost: bool = False
    """떠오르는 화살표."""


NOTHING = Mark()


@lru_cache(maxsize=None)
def _shape(*parts) -> tuple[np.ndarray, np.ndarray]:
    """(표시의 자리, 그 둘레). 켜진 화소의 번호다."""
    on = np.zeros((CANVAS_H * CANVAS_SCALE, 100 * CANVAS_SCALE), np.uint8)
    for part in parts:
        cv2.fillPoly(on, [np.round([(x * CANVAS_SCALE, (y - CANVAS_TOP) * CANVAS_SCALE) for x, y in part]).astype(np.int32)], 1)
    near = cv2.dilate(on, np.ones((17, 17), np.uint8)) - cv2.dilate(on, np.ones((7, 7), np.uint8))
    return np.flatnonzero(on), np.flatnonzero(near)


def _score(white: np.ndarray, *parts) -> float:
    """표시마다 (자리의 하얀 비율 - 둘레의 하얀 비율)을 재고 가장 낮은 것을 돌려준다. 하나만 우연히 맞은 배경을 거른다."""
    out = 1.0
    for part in parts:
        on, near = _shape(part)
        out = min(out, float(white[on].mean() - white[near].mean()))
    return out


def scores(canvas: np.ndarray, p: HudProfile) -> tuple[float, float, float, float]:
    """(하얀 이름칸, 별, Z, 자홍색 테두리)의 점수. 이름칸이 하얗지 않으면 별과 Z는 재지 않는다."""
    k, (a, b) = CANVAS_SCALE, p.name_y
    name = canvas[(a + 3 - CANVAS_TOP) * k : (b - 3 - CANVAS_TOP) * k, 4 * k : (p.slot_w - 4) * k]
    plate = float((name[::3, ::3].min(axis=2) >= 185).mean())
    star = z = 0.0
    if plate >= PLATE:
        top = canvas[: (p.tile_y[1] - CANVAS_TOP) * k].min(axis=2).ravel()
        star, z = _score(top >= 200, STAR_LEFT, STAR_RIGHT), _score(top >= 165, Z_LEFT, Z_RIGHT)
    return plate, star, z, _border(canvas, p)


def _border(canvas: np.ndarray, p: HudProfile) -> float:
    """체력바 바로 위와 아래의 줄이 그 안쪽과 바깥쪽보다 얼마나 더 자홍색인지. 위아래 가운데 약한 쪽이다."""
    k, (a, b) = CANVAS_SCALE, p.bar_y

    def purple(y0: float, y1: float) -> float:
        part = canvas[round((y0 - CANVAS_TOP) * k) : round((y1 - CANVAS_TOP) * k), 3 * k : (p.slot_w - 3) * k : 6].reshape(-1, 3).astype(np.int16)
        v = np.minimum(part[:, 0], part[:, 2]) - part[:, 1]
        return float(np.partition(v, v.size // 2)[v.size // 2])

    top = purple(a - 3.5, a - 1)
    if top < BAN:
        return top  # 안쪽이 0보다 낮은 일은 드물어 여기서 거의 다 끝난다
    top -= max(purple(a - 7, a - 5), purple(a + 1.5, a + 4))
    if top < BAN:
        return top
    return min(top, purple(b + 0.5, b + 3) - max(purple(a + 3, a + 6), purple(b + 5, b + 7)))


ARROW = 0.75
"""화살표의 자리가 둘레보다 이만큼 더 하얘야 한다. 윈스턴의 흰 투구는 0.7까지 나온다."""
ARROW_X, ARROW_H = (99, 178), 30
"""왼쪽과 오른쪽 화살표의 가운데와 높이 (칸 그림의 화소). 가운데 화살표는 거의 잘려 보여 쓰지 않는다."""
ARROW_TOPS = range(0, 19, 2)
"""화살표가 뚜렷한 동안 꼭대기가 지나는 자리."""


@lru_cache(maxsize=None)
def _arrow() -> tuple[np.ndarray, np.ndarray]:
    """(화살표, 그 둘레). 폭 36, 높이 ARROW_H + 6인 그림이고 화살표의 꼭대기는 (18, 2)다."""
    on = np.zeros((ARROW_H + 6, 36), np.uint8)
    cv2.fillPoly(on, [np.array([(18, 3), (28, 14), (24, 16), (24, 30), (12, 30), (12, 16), (8, 14)], np.int32)], 1)
    near = cv2.dilate(on, np.ones((9, 9), np.uint8)) - cv2.dilate(on, np.ones((5, 5), np.uint8))
    return on.astype(bool), near.astype(bool)


def arrow_score(canvas: np.ndarray) -> float:
    on, near = _arrow()
    best = 0.0
    for x in ARROW_X:
        part = canvas[: ARROW_TOPS[-1] + ARROW_H + 6, x - 18 : x + 18].min(axis=2) >= 200
        if part.mean() < 0.12:  # 화살표는 이 상자의 4분의 1을 채운다
            continue
        for y in ARROW_TOPS:
            q = part[y : y + ARROW_H + 6]
            best = max(best, float(q[on].mean() - q[near].mean()))
    return best


def read_mark(canvas: np.ndarray, p: HudProfile) -> Mark:
    plate, star, z, ban = scores(canvas, p)
    kind = StatusKind.STUN if star >= MARK and star - z >= APART else StatusKind.SLEEP if z >= MARK and z >= star else None
    # 이름칸이 하얀 동안에는 별과 Z, 되살아나는 빛이 섞이므로 화살표를 찾지 않는다
    out = Mark(plate >= PLATE, kind, ban >= BAN, plate < PLATE and arrow_score(canvas) >= ARROW)
    return NOTHING if out == NOTHING else out


# ---------------------------------------------------------------- 이어 붙이기

BLINK = 0.16
"""이름칸이 이보다 짧게 안 보인 것은 이어진 것으로 본다."""
HIDDEN = 1.0
"""테두리는 하얗거나 보라색인 배경 앞에서 잠깐씩 안 보인다. 그 사이가 이보다 짧으면 이어진 것으로 본다."""
RISING = 0.25
"""떠오르기 시작한 Z가 별처럼 보이는 가장 긴 시간. 영상에서는 0.1초쯤이었다."""
LOST = 0.3
"""화면이나 칸을 이보다 오래 못 읽었으면 앞뒤를 잇지 않는다."""
MIN_MARKS, MIN_BANS = 2, 5
CYCLE = 1.05
"""화살표가 한 바퀴 도는 시간. 밝은 초상화에서는 한쪽 화살표만 보여 이만큼 비기도 한다."""


def find_statuses(reads: list[tuple[float, list[Mark | None]]], cuts: list[float], step: float) -> list[StatusSpan]:
    """시간 순서로 읽은 표시에서 상태가 이어진 구간을 찾는다. 칸이 안 보인 때는 None이다. step은 읽은 간격(초)."""
    out: list[StatusSpan] = []
    for s in range(SLOTS):
        seq = [(t, m[s]) for t, m in reads if m[s] is not None]
        out += _held(seq, s, step) + _banned(seq, s, sorted(cuts), step) + _boosted(seq, s, sorted(cuts), step)
    return sorted(out, key=lambda x: (x.start, x.slot, x.kind.value))


def _held(seq: list[tuple[float, Mark]], slot: int, step: float) -> list[StatusSpan]:
    """이름칸이 하얀 동안을 별과 Z로 나눈다. 둘 다 없으면 되살아나거나 영웅을 바꾼 번쩍임이므로 버린다."""
    out = []
    for run in _runs([(t, m.kind) for t, m in seq if m.plate], BLINK):
        kinds = _risen([t for t, _ in run], [k for _, k in run])
        clear = {k for k in kinds if k and kinds.count(k) >= MIN_MARKS}
        if not clear:
            continue
        # Z는 이름칸이 하얘지고 반 초쯤 뒤에 떠오른다. 아직 안 보이는 앞부분은 바로 뒤에 보인 것으로 채운다
        named = [i for i, k in enumerate(kinds) if k in clear]
        filled = [kinds[named[min(bisect_left(named, i), len(named) - 1)]] for i in range(len(kinds))]
        a = 0
        for i in range(1, len(run) + 1):
            if i == len(run) or filled[i] is not filled[a]:
                out.append(StatusSpan(start=round(run[a][0], 2), end=round(run[i - 1][0] + step, 2), slot=slot, kind=filled[a]))
                a = i
    return out


def _risen(times: list[float], kinds: list[StatusKind | None]) -> list[StatusKind | None]:
    """Z가 떠오르기 시작할 때 잠깐 별로 보인 것을 Z로 바꾼다. 진짜 별은 이름칸이 하얘지자마자 떠서 끝까지 남는다."""
    out, named = list(kinds), [i for i, k in enumerate(kinds) if k]
    for n, i in enumerate(named):
        if kinds[i] is StatusKind.SLEEP and n and kinds[named[n - 1]] is StatusKind.STUN and times[i] - times[named[n - 1]] <= BLINK:
            a = n - 1
            while a and kinds[named[a - 1]] is StatusKind.STUN and times[named[a]] - times[named[a - 1]] <= BLINK:
                a -= 1
            if times[i] - times[named[a]] <= RISING:
                for j in named[a:n]:
                    out[j] = StatusKind.SLEEP
    return out


def _banned(seq: list[tuple[float, Mark]], slot: int, cuts: list[float], step: float) -> list[StatusSpan]:
    out = []
    times = [t for t, _ in seq]
    marks = [(t, None) for t, m in seq if m.ban]
    runs: list[list[tuple[float, None]]] = []
    for part in _runs(marks, HIDDEN):
        # 화면이 바뀌거나 칸을 못 읽은 곳을 건너 잇지 않는다
        a = 0
        for i in range(1, len(part)):
            t, u = part[i - 1][0], part[i][0]
            between = times[bisect_left(times, t) : bisect_right(times, u)]
            if u - t > BLINK and (bisect_right(cuts, t) != bisect_right(cuts, u) or max(np.diff(between)) > LOST):
                runs.append(part[a:i])
                a = i
        runs.append(part[a:])
    for run in runs:
        if len(run) >= MIN_BANS and len(run) * step >= 0.4 * (run[-1][0] - run[0][0]):
            out.append(StatusSpan(start=round(run[0][0], 2), end=round(run[-1][0] + step, 2), slot=slot, kind=StatusKind.ANTIHEAL))
    return out


def _boosted(seq: list[tuple[float, Mark]], slot: int, cuts: list[float], step: float) -> list[StatusSpan]:
    """화살표는 떠오르고 사라지기를 되풀이한다. 한 바퀴보다 오래 이어진 것만 믿는다."""
    times, out = [t for t, _ in seq], []
    for run in _runs([(t, None) for t, m in seq if m.boost], CYCLE):
        a, b = run[0][0], run[-1][0]
        if b - a < CYCLE or len(run) * step < 0.12 * (b - a):
            continue
        if out:
            # 확대나 멈춤 편집으로 칸이 안 보인 동안을 빼면 이어진 것인지 본다
            c = out[-1].end
            seen = (bisect_left(times, a) - bisect_right(times, c)) * step
            if a - c <= NANO_HIDDEN and seen <= CYCLE and bisect_right(cuts, c) == bisect_right(cuts, a):
                out[-1].end = round(b + step, 2)
                continue
        out.append(StatusSpan(start=round(a, 2), end=round(b + step, 2), slot=slot, kind=StatusKind.BOOST))
    return out


EJECT_HP = 0.12


def sort_out(statuses: list[StatusSpan], hero, health, antiheal: set[str]) -> tuple[list[StatusSpan], list[StatusSpan]]:
    """있을 수 없는 표시를 가려낸다. (믿을 것, D.Va의 비상탈출)을 돌려준다.

    hero(t, slot)와 health(t, slot)는 그때의 영웅과 남은 체력 비율이고 모르면 None이다.
    - D.Va는 메카가 부서지는 순간에도 기절과 같은 별이 뜬다.
    - 상대 다섯 명을 모두 아는데 치유를 막는 영웅이 없으면 힐밴일 수 없다.
    """
    kept, ejects = [], []
    for x in statuses:
        if x.kind is StatusKind.STUN and hero(x.start, x.slot) == "dva":
            low = [v for v in (health(x.start + d, x.slot) for d in (0.0, 0.1, 0.2)) if v is not None]
            if low and min(low) <= EJECT_HP:
                ejects.append(x)
                continue
        if x.kind is StatusKind.ANTIHEAL:
            foes = [hero(x.start, i) for i in range(SLOTS) if side_of(i) is not side_of(x.slot)]
            if all(foes) and not antiheal & set(foes):
                continue
        kept.append(x)
    return kept, ejects


NANO_HIDDEN = 15.0
"""칸이 이보다 오래 안 보였으면 앞뒤의 강화를 잇지 않는다."""
NANO_TIME = 8.5
"""나노 강화제가 이어지는 시간. 영상에서 화살표는 7.6초쯤 보였다."""
NANO_SEEN = 1.5
"""화살표가 뜬 뒤 이만큼 동안 궁극기를 쓰는 중인 아나를 찾는다."""
NANO_LAG = 2.5
"""아나가 궁극기를 쓴 것과 화살표가 뜬 것의 시각 차이. 영상에서는 0.5초쯤이었고, 궁극기는 0.5초마다 읽는다."""


def credit_nano(statuses: list[StatusSpan], events: list[Event], frames: list[FrameState]) -> None:
    """강화 가운데 같은 팀 아나가 바로 앞에 궁극기를 쓴 것은 나노 강화제다. 준 사람을 적는다."""
    times, used = [f.t for f in frames], []
    for e in events:
        if e.type is EventType.ULT_USED and e.slot is not None and times:
            f = frames[max(bisect_right(times, e.t) - 1, 0)]
            if f.slots and f.slots[e.slot].hero == "ana":
                used.append(e)
    boosts = [x for x in statuses if x.kind is StatusKind.BOOST]
    for e in used:
        near = [x for x in boosts if x.by is None and x.slot != e.slot and side_of(x.slot) is side_of(e.slot) and abs(x.start - e.t) <= NANO_LAG]
        if near:
            min(near, key=lambda x: abs(x.start - e.t)).by = e.slot
    # 같은 장면을 다시 보여 주는 편집에서는 궁극기를 쓴 순간이 없다. 그동안 궁극기를 쓰는 중인 아나를 찾는다
    for x in boosts:
        if x.by is None:
            near = frames[bisect_left(times, x.start) : bisect_right(times, x.start + NANO_SEEN)]
            using = Counter(i for f in near for i, y in enumerate(f.slots or []) if y.hero == "ana" and y.ult_active and i != x.slot and side_of(i) is side_of(x.slot))
            if using:
                x.by = using.most_common(1)[0][0]
    # 확대나 멈춤 편집 때문에 끊긴 뒷부분은 앞부분을 준 사람이 준 것이다
    last: dict[int, tuple[int, float, float]] = {}  # 칸: (준 사람, 처음 뜬 시각, 지금까지 보인 시간)
    for x in sorted(boosts, key=lambda x: x.start):
        by, start, shown = last.get(x.slot, (None, x.start, 0.0))
        shown += x.end - x.start
        if x.by is not None:
            last[x.slot] = (x.by, x.start, x.end - x.start)
        elif by is not None and shown <= NANO_TIME and x.end - start <= NANO_TIME + NANO_HIDDEN:
            x.by = by
            last[x.slot] = (by, start, shown)


def _runs(marks: list[tuple[float, StatusKind | None]], gap: float) -> list[list[tuple[float, StatusKind | None]]]:
    out: list[list] = []
    for x in marks:
        if out and x[0] - out[-1][-1][0] <= gap:
            out[-1].append(x)
        else:
            out.append([x])
    return out

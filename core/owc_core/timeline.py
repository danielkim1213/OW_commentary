"""이어 붙인 상태에서 사건을 찾고 교전과 정비 구간으로 나눈다."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .schema import SLOTS, Event, EventType, FrameState, Segment, SegmentKind, Side, ViewKind, ViewSpan, side_of
from .track import NEXT_MATCH, Swap

ULT_READY = 100
BIG_DROP, BIG_WINDOW = 0.45, 1.6
GAP = 3.0
"""화면이 이보다 오래 끊기면 그 사이의 변화는 시각을 믿지 않는다."""

STEP, WINDOW = 0.5, 4.0
"""0.5초마다 앞뒤 2초씩, 4초 동안의 세기를 합쳐 본다. 한 사람이 체력을 모두 잃으면 1, 사망하면 1이 더해진다."""
START_AT, STOP_AT = 1.5, 0.6
MERGE_GAP = 4.0
MIN_FIGHT = 3.0
LONG, CALM = 45.0, 0.5
"""교전이 이보다 길면, 평균의 절반 아래로 조용해진 곳에서 나눈다."""


def find_events(frames: list[FrameState], swaps: list[Swap]) -> list[Event]:
    """바로 앞 화면과 견줘 달라진 것을 사건으로 만든다. 컷 편집으로 끊긴 앞뒤는 견주지 않는다."""
    raw: list[dict] = []

    def add(t: float, type_: EventType, slot: int | None = None, conf: float = 1.0, side: Side | None = None, **data) -> None:
        raw.append(dict(t=t, type=type_, slot=slot, side=side_of(slot) if slot is not None else side, confidence=conf, data=data))

    swapped = {(s.slot, i) for s in swaps for i in range(s.index - 2, s.index + 3)}
    live = [(i, f) for i, f in enumerate(frames) if f.hud and f.slots]
    for s in range(SLOTS):
        ready = using = False
        last_ult: int | None = None
        last_big = -10.0
        piece = 0
        last_seen = -1e9
        for k, (i, f) in enumerate(live):
            now = f.slots[s]
            if f.jump:
                ready, using, last_ult, last_big, piece = False, False, None, -10.0, k
            if now.ult is not None:
                changed = (s, i) in swapped
                if now.ult >= ULT_READY:
                    if not ready and last_ult is not None and not changed:
                        add(f.t, EventType.ULT_READY, s)
                    ready = True
                else:
                    # 준비되자마자 쓰면 체크 표시가 안 잡힐 수 있어, 쓰는 중으로 바뀐 것만 보고도 안다
                    begun = now.ult_active and not using and last_ult is not None
                    if (ready and now.ult <= 50 or begun) and not changed:
                        add(f.t, EventType.ULT_USED, s)
                    if now.ult <= 50 or changed:
                        ready = False
                last_ult, using = now.ult, now.ult_active
            before = last_seen
            if now.seen:
                last_seen = f.t
            if k == piece:
                continue
            old = live[k - 1][1].slots[s]
            conf = 1.0 if f.t - before <= GAP else 0.5
            if old.alive and now.alive is False:
                add(f.t, EventType.DEATH, s, conf, hero=old.hero)
            elif old.alive is False and now.alive:
                add(f.t, EventType.RESPAWN, s, conf)
            elif now.alive and now.hp is not None and f.t - last_big > 3:
                recent = [g.slots[s].hp for _, g in live[max(k - 6, piece) : k] if f.t - g.t <= BIG_WINDOW and g.slots[s].alive and (s, i) not in swapped]
                top = max((h for h in recent if h is not None), default=None)
                if top is not None and top - now.hp >= BIG_DROP:
                    add(f.t, EventType.BIG_DAMAGE, s, before=round(top, 2), after=round(now.hp, 2))
                    last_big = f.t
    # 열 칸이 거의 다 한꺼번에 바뀐 것은 영웅 교체가 아니라 다음 경기로 넘어간 것이다
    crowd = Counter(w.index for w in swaps)
    for w in swaps:
        if crowd[w.index] >= NEXT_MATCH:
            continue
        add(frames[w.index].t, EventType.HERO_SWAP, w.slot, 1.0 if w.after else 0.6, before=w.before, after=w.after)

    goal = None
    owner: Side | None = None
    owner_known = False
    score: tuple[int, int] | None = None
    for _, f in live:
        c = f.center
        if f.jump:
            owner_known = False
        if c and c.owner is not None:
            # 영상 처음이나 끊긴 뒤 처음 본 주인은 언제 차지했는지 모른다
            if owner_known and c.owner is not owner:
                add(f.t, EventType.CAPTURE, side=c.owner)
            owner, owner_known = c.owner, True
        elif c and (c.opens_in is not None or c.progress_left == c.progress_right == "0%"):
            # 주인이 정말 없는 때다. 그 밖에 비어 있는 것은 점수판이 가려져 못 읽은 것이므로 앞의 주인을 이어 둔다
            owner, owner_known = None, True
        if c and c.score_left is not None and c.score_right is not None and (c.score_left, c.score_right) != score:
            if score is not None and (c.score_left, c.score_right) != (0, 0):  # 0:0은 다음 맵이 시작된 것이다
                add(f.t, EventType.SCORE, conf=0.6 if f.jump else 1.0, left=c.score_left, right=c.score_right)
            score = (c.score_left, c.score_right)
        g = f.center.objective if f.center else None
        if g and g != goal:
            if goal is not None:
                add(f.t, EventType.OBJECTIVE, before=goal, after=g)
            goal = g
    return _numbered(raw)


def _numbered(raw: list[dict]) -> list[Event]:
    raw.sort(key=lambda e: (e["t"], e["type"].value, e["slot"] if e["slot"] is not None else -1))
    return [Event(id=f"e{i:04d}", **e) for i, e in enumerate(raw, 1)]


def find_segments(frames: list[FrameState], events: list[Event], views: list[ViewSpan], end: float) -> tuple[list[Event], list[Segment]]:
    """교전 구간을 찾아 전체 시간을 빈틈없이 나눈다. 교전 시작과 끝을 더한 사건 목록도 돌려준다."""
    fights = _fights(frames, events, end)
    away = [(v.start, v.end) for v in views if v.kind is ViewKind.NO_GAME and v.duration >= 1.0]
    marks: list[tuple[float, float, SegmentKind]] = [(a, b, SegmentKind.NO_GAME) for a, b in away]
    for a, b in fights:
        # 경기 화면이 아닌 구간과 겹치면 그만큼 잘라 낸다. 가운데가 겹치면 앞뒤가 모두 교전으로 남는다
        for x, y in sorted(away):
            if a < y and x < b:
                if x - a >= 1.0:
                    marks.append((a, x, SegmentKind.FIGHT))
                a = y
        if b - a >= 1.0:
            marks.append((a, b, SegmentKind.FIGHT))
    marks.sort()
    out: list[Segment] = []
    t = 0.0

    def put(a: float, b: float, kind: SegmentKind) -> None:
        if b - a > 0.05:
            out.append(Segment(id=f"s{len(out) + 1:03d}", start=round(a, 3), end=round(b, 3), kind=kind))

    for a, b, kind in marks:
        a = max(a, t)
        if b <= a:
            continue
        put(t, a, SegmentKind.NEUTRAL)
        put(a, b, kind)
        t = b
    put(t, end, SegmentKind.NEUTRAL)

    extra = []
    for s in out:
        if s.kind is SegmentKind.FIGHT:
            s.winner = _winner([e for e in events if s.start - 0.5 <= e.t < s.end + 0.5])
            extra.append(dict(t=s.start, type=EventType.FIGHT_START, slot=None, side=None, confidence=1.0, data={"segment": s.id}))
            extra.append(dict(t=s.end, type=EventType.FIGHT_END, slot=None, side=s.winner, confidence=1.0, data={"segment": s.id}))
    everything = _numbered([e.model_dump(exclude={"id"}) | {"type": e.type, "side": e.side} for e in events] + extra)
    for s in out:
        last = s is out[-1]
        s.events = [e.id for e in everything if s.start <= e.t < s.end or (last and e.t == s.end)]
    return everything, out


def _game_clock(frames: list[FrameState]) -> dict[float, float]:
    """화면 시각마다 그때까지 경기가 흐른 시간. 멈춰 둔 동안은 세지 않는다."""
    out, g = {}, 0.0
    for a, b in zip([None, *frames], frames):
        g += b.t - a.t if a and not (a.paused and b.paused) else 0.0
        out[b.t] = g
    return out


def _fights(frames: list[FrameState], events: list[Event], end: float) -> list[tuple[float, float]]:
    """잃은 체력, 사망, 궁극기 사용이 짧은 시간에 몰리는 구간. 간격은 모두 경기 시간으로 잰다.

    견제만 오가는 동안에도 체력은 조금씩 깎인다. 그래서 세기가 뚜렷이 올라야 시작으로 보고, 재정비 없이 계속 이어지는
    난전은 중간에 가장 조용해진 곳에서 나눈다.
    """
    live = [f for f in frames if f.hud and f.slots]
    if len(live) < 2:
        return []
    clock = _game_clock(frames)
    heat: list[tuple[float, float, float]] = []
    """(경기 시간, 영상 시각, 세기)"""
    for a, b in zip(live, live[1:]):
        if clock[b.t] - clock[a.t] > GAP or b.jump:
            continue
        lost = sum(
            max(x.hp - y.hp, 0.0)
            for x, y in zip(a.slots, b.slots)
            if x.hp is not None and y.hp is not None and x.hero == y.hero and y.alive
        )
        if lost >= 0.04:
            heat.append((clock[b.t], b.t, lost))
    weight = {EventType.DEATH: 1.0, EventType.ULT_USED: 0.7}
    heat += [(clock[e.t], e.t, weight[e.type]) for e in events if e.type in weight and e.t in clock]
    if not heat:
        return []
    heat.sort()
    at, power = np.array([h[0] for h in heat]), np.r_[0.0, np.cumsum([h[2] for h in heat])]
    axis = np.arange(0.0, clock[live[-1].t] + STEP, STEP)
    level = power[np.searchsorted(at, axis + WINDOW / 2, "right")] - power[np.searchsorted(at, axis - WINDOW / 2, "right")]

    spans: list[list[int]] = []
    edge = np.flatnonzero(np.diff(np.r_[False, level >= STOP_AT, False].astype(int)))
    for a, b in zip(edge[::2], edge[1::2]):
        if level[a:b].max() < START_AT:
            continue
        if spans and (a - spans[-1][1]) * STEP < MERGE_GAP:
            spans[-1][1] = int(b)
        else:
            spans.append([int(a), int(b)])

    def split(a: int, b: int) -> list[tuple[int, int]]:
        edge = int(LONG / 4 / STEP)
        if (b - a) * STEP <= LONG:
            return [(a, b)]
        k = a + edge + int(np.argmin(level[a + edge : b - edge]))
        return [*split(a, k), *split(k, b)] if level[k] <= CALM * level[a:b].mean() else [(a, b)]

    out = []
    for a, b in (x for s in spans for x in split(*s)):
        inside = [h for h in heat if axis[a] - WINDOW / 2 < h[0] <= axis[b - 1] + WINDOW / 2 and (not out or h[1] > out[-1][1])]
        if inside and inside[-1][0] - inside[0][0] >= MIN_FIGHT - 1:
            out.append((max(inside[0][1] - 0.5, out[-1][1] if out else 0.0), min(inside[-1][1] + 0.5, end)))
    return out


def _winner(events: list[Event]) -> Side | None:
    dead = {s: sum(e.type is EventType.DEATH and e.side is s for e in events) for s in Side}
    a, b = dead[Side.LEFT], dead[Side.RIGHT]
    if abs(a - b) >= 2 or (a != b and min(a, b) == 0):
        return Side.LEFT if a < b else Side.RIGHT
    return None

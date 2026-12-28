import numpy as np
import pytest

from owc_core.fixtures import scenario as sc
from owc_core.hud.healthbar import BarReading, Level
from owc_core.hud.reader import FrameRead, SlotRead
from owc_core.schema import CenterState, EventType, SegmentKind, Side, ViewKind, ViewSpan
from owc_core.timeline import find_events, find_segments
from owc_core.track import _clock, _despike, _meters, _ult, _until_open, settle


def test_single_bad_readings_are_repaired():
    assert _despike([1.0, 0.1, 1.0]) == [1.0, 1.0, 1.0]
    assert _despike([1.0, None, 0.9])[1] == pytest.approx(0.95)
    assert _despike([1.0, 0.5, 0.1]) == [1.0, 0.5, 0.1]  # 진짜로 줄어드는 값은 그대로


def test_ult_never_drops_without_a_reason():
    def fix(v):
        return _ult(v, [False] * len(v), set())[0]

    assert fix([10, 11, 77, 12, 13]) == [10, 11, 11, 12, 13]
    assert fix([98, 100, 100, 0, 1]) == [98, 100, 100, 0, 1]
    assert fix([40, None, None, 42]) == [40, 40, 40, 42]
    assert fix([40, None, None, 3]) == [40, None, None, 3]


def test_clock_drops_impossible_jumps():
    t = [(float(i), 200.0 - i) for i in range(6)]
    t[3] = (3.0, 17.0)
    assert _clock(t) == [200, 199, 198, 197, 196, 195]


def desc(k: int) -> np.ndarray:
    v = np.zeros(20, np.float32)
    v[k] = 1
    return v


def reads(n: int, clock=None, edit=None) -> list[FrameRead]:
    out = []
    for i in range(n):
        slots = [SlotRead(present=0.9, bar=BarReading(1.0, 250), underline=0.8 if s == 2 else 0.0, desc=desc(s), hero=f"h{s}") for s in range(10)]
        r = FrameRead(t=i / 2, hud=True, slots=slots)
        if clock:
            c = clock(i / 2)
            r.text = {"clock_right": f"{int(c) // 60}:{int(c) % 60:02d}"}
        if edit:
            edit(i, r)
        out.append(r)
    return out


def test_next_match_starts_when_everyone_changes():
    """경기가 바뀌는 순간 한 팀의 이름이 뭉개져 읽혀도 명단이 셋으로 늘지 않고, 영웅 교체로 적지도 않는다."""
    first, second = [[f"OLD{c}{c}{c}"] for c in "ABCDEFGHIJ"], [[f"{c * 6}"] for c in "KLMNOPQRST"]
    def edit(i, r):
        if i >= 24:
            for s, x in enumerate(r.slots):
                x.hero, x.desc = f"n{s}", desc(s + 10)
        if i in (10, 40, 44, 60):
            r.names = first if i == 10 else [[f"??{s}!{s}"] for s in range(5)] + second[5:] if i == 40 else second

    got = settle(reads(80, edit=edit), 40.0)
    assert [(x.start, x.end) for x in got.rosters] == [(0.0, 12.0), (12.0, 40.0)]
    assert got.rosters[1].names == [x[0] for x in second]
    assert len(got.swaps) == 10 and not [e for e in find_events(got.frames, got.swaps) if e.type is EventType.HERO_SWAP]


def test_look_alike_is_not_the_hero():
    """기준 그림이 없는 자리야는 구간 내내 브리기테와 0.59만큼만 닮았다. 상태 표시에 잠깐 덮인 영웅은 그대로다."""
    def edit(i, r):
        if i >= 10:
            r.slots[4].desc, r.slots[4].hero, r.slots[4].hero_score = desc(15), "brigitte", 0.59
        r.slots[5].hero_score = 0.55 if 10 <= i < 16 else 0.97

    frames = settle(reads(30, edit=edit), 15.0).frames
    assert [frames[k].slots[4].hero for k in (2, 20)] == ["h4", None]
    assert {f.slots[5].hero for f in frames} == {"h5"}


def test_dead_portrait_keeps_the_hero():
    """죽어서 초상화가 어두워져도 영웅 교체로 보지 않는다."""
    def edit(i, r):
        if 10 <= i < 20:
            # 비치는 배경이 가끔 체력바처럼 읽혀도 이름칸이 검으면 죽은 것이다
            r.slots[4].bar = BarReading(0.6, 250) if i in (13, 14) else BarReading(None, None)
            r.slots[4].desc, r.slots[4].hero, r.slots[4].down = desc(15), None, True
    tr = settle(reads(40, edit=edit), 20.0)
    assert not tr.swaps
    assert [f.slots[4].alive for f in tr.frames] == [not 10 <= i < 20 for i in range(40)]
    assert {f.slots[4].hero for f in tr.frames} == {"h4"}
    assert tr.frames[15].alive_left == 4


def test_one_empty_reading_is_not_a_death():
    def edit(i, r):
        if i == 7:
            r.slots[1].bar = BarReading(None, None)
    tr = settle(reads(20, edit=edit), 10.0)
    assert all(f.slots[1].alive and f.slots[1].hp == 1.0 for f in tr.frames)


def test_hidden_bar_is_not_a_death():
    """번쩍이는 효과가 체력바를 덮어도 이름칸이 그대로면 살아 있는 것이고, 체력만 모르는 것이다."""
    def edit(i, r):
        if 7 <= i < 11:
            r.slots[1].bar = BarReading(None, None)
    tr = settle(reads(20, edit=edit), 10.0)
    assert all(f.slots[1].alive for f in tr.frames)
    assert tr.frames[9].slots[1].hp is None and not find_events(tr.frames, tr.swaps)


def test_replay_is_left_out():
    """시계가 거꾸로 갔다가 돌아오는 구간은 경기 화면이 아닌 것으로 둔다."""
    tr = settle(reads(80, clock=lambda t: 200 - t if not 20 <= t < 28 else 200 - (t - 15)), 40.0)
    hidden = [f.t for f in tr.frames if not f.hud]
    assert hidden and min(hidden) == pytest.approx(20, abs=1) and max(hidden) == pytest.approx(27.5, abs=1)
    assert any("다시 보여주는" in n for n in tr.notes)
    # 점령으로 시간이 늘어난 것은 다시 보기가 아니다
    tr = settle(reads(80, clock=lambda t: 100 - t if t < 20 else 260 - t), 40.0)
    assert all(f.hud for f in tr.frames)


def test_events_and_fights_follow_the_script():
    frames = [sc.moment(t / 2).state for t in range(120)]
    events, segments = find_segments(frames, find_events(frames, []), sc.views(), 60.0)
    deaths = {(e.slot, e.t) for e in events if e.type is EventType.DEATH}
    assert deaths == {(s, a) for s, spans in sc.DEATHS.items() for a, _ in spans}
    used = {e.slot: e.t for e in events if e.type is EventType.ULT_USED}
    assert used == {0: 20.5, 8: 46.5, 5: 47.5}
    fights = [s for s in segments if s.kind is SegmentKind.FIGHT]
    assert [f.winner for f in fights] == [Side.LEFT, Side.RIGHT]
    # 구간은 처음부터 끝까지 빈틈없이 이어진다
    assert segments[0].start == 0 and segments[-1].end == 60
    assert all(a.end == b.start for a, b in zip(segments, segments[1:]))
    assert all(e.id in {x.id for x in events} for s in segments for e in [x for x in events if x.id in s.events])
    assert [v.kind for v in sc.views()][0] is ViewKind.NO_GAME


def test_ultimate_starts_when_the_mark_changes():
    """궁극기 그림이 뜨면 그때 쓴 것이다. 효과가 끝나 0%가 될 때까지 기다리지 않고, 두 번 세지도 않는다."""
    def edit(i, r):
        a, b = r.slots[1], r.slots[6]
        a.ult = 98 if i < 4 else 100 if i < 10 else 0 if i < 30 else i - 29
        a.ult_active = 10 <= i < 30 and i != 15
        if i == 15:
            a.ult = None
        # 준비되자마자 써서 체크 표시를 못 본 경우와, 한 장만 잘못 읽은 경우
        b.ult = 99 if i < 10 else 0 if i < 16 else 20
        b.ult_active = 10 <= i < 16
        r.slots[8].ult, r.slots[8].ult_active = (0, True) if i == 20 else (50, False)
    tr = settle(reads(40, edit=edit), 20.0)
    got = [(e.type, e.slot, e.t) for e in find_events(tr.frames, tr.swaps)]
    assert got == [(EventType.ULT_READY, 1, 2.0), (EventType.ULT_USED, 1, 5.0), (EventType.ULT_USED, 6, 5.0)]
    assert [f.slots[1].ult_active for f in tr.frames] == [10 <= i < 30 for i in range(40)]
    assert not any(f.slots[8].ult_active for f in tr.frames)


def test_hidden_scoreboard_is_not_a_new_capture():
    """점수판을 잠깐 못 읽었다가 같은 주인을 다시 본 것은 점령이 아니다. 처음 본 주인도 마찬가지다."""
    frames = [sc.moment(20 + i / 2).state for i in range(8)]
    owners = [Side.LEFT, None, Side.LEFT, Side.RIGHT, None, Side.RIGHT, None, Side.LEFT]
    frames = [
        f.model_copy(update={"center": CenterState(owner=o, progress_left="0%" if i == 6 else None, progress_right="0%" if i == 6 else None)})
        for i, (f, o) in enumerate(zip(frames, owners))
    ]
    got = [(e.t, e.side) for e in find_events(frames, []) if e.type is EventType.CAPTURE]
    assert got == [(frames[3].t, Side.RIGHT), (frames[7].t, Side.LEFT)]


def test_fight_goes_on_after_a_short_break(monkeypatch):
    """교전 가운데에 경기 밖 화면이 끼어도 그 뒤의 교전을 버리지 않는다."""
    monkeypatch.setattr("owc_core.timeline._fights", lambda *_: [(10.0, 30.0)])
    _, segments = find_segments([], [], [ViewSpan(start=15, end=18, kind=ViewKind.NO_GAME)], 40.0)
    assert [(s.start, s.end) for s in segments if s.kind is SegmentKind.FIGHT] == [(10, 15), (18, 30)]


def test_flash_on_a_dead_portrait_is_not_a_second_death():
    """이름칸이 한 장만 밝아져도 체력이 안 보이면 계속 죽어 있는 것이다."""
    def edit(i, r):
        if 8 <= i < 24:
            r.slots[1].bar, r.slots[1].down = BarReading(None if i != 14 else 0.0, None), i != 14
    tr = settle(reads(40, edit=edit), 20.0)
    assert [(e.type, e.t) for e in find_events(tr.frames, tr.swaps)] == [(EventType.DEATH, 4.0), (EventType.RESPAWN, 12.0)]


def test_flash_read_as_armor_is_not_a_second_death():
    """번쩍임이 방어구처럼 읽혀도, 방어구가 없는 영웅이면 체력이 보인 것이 아니다."""
    fake = BarReading(0.4, 175, armor=0.4, level=Level(0.4, (0.0, 0.4, 0.4)))
    def edit(i, r):
        r.slots[1].hero = "tracer"
        if 8 <= i < 24:
            r.slots[1].bar, r.slots[1].down = fake if i == 14 else BarReading(None, None), i != 14
    tr = settle(reads(40, edit=edit), 20.0)
    assert [(e.type, e.t) for e in find_events(tr.frames, tr.swaps)] == [(EventType.DEATH, 4.0), (EventType.RESPAWN, 12.0)]


def test_clock_digit_misread_for_ten_seconds():
    """4:59를 4:39로 읽는 일이 십의 자리가 바뀔 때까지 이어진다."""
    true = [(float(i), 310.0 - i) for i in range(40)]
    bad = [(t, v - 20 if 290 <= v < 300 else v) for t, v in true]
    assert _clock(bad) == [v for _, v in true]
    # 되감았다 돌아온 것처럼 다른 글자까지 달라진 것은 그대로 둔다
    assert _clock([(t, v - 33 if 290 <= v < 300 else v) for t, v in true])[15] == 262.0


def test_clock_that_jumps_up_for_a_moment():
    """1:17을 잠깐씩 1:47로 읽은 것은 다시 보기가 아니다."""
    true = [(float(i), 85.0 - i) for i in range(30)]
    assert _clock([(t, v + 30 if t in (8, 9, 12) else v) for t, v in true]) == [v for _, v in true]
    # 처음부터 십의 자리를 잘못 읽었으면 나중 값이 맞는 것이다. 맞는 값을 틀린 쪽으로 옮기지 않는다
    start = [(float(i), 239.0 - i) for i in range(30)]
    fixed = _clock([(t, v - 20 if t in (0, 3) else v) for t, v in start])
    assert all(fixed[i] == start[i][1] for i in range(1, 30) if i != 3)


def test_distance_follows_the_payload():
    """테두리가 1로 읽힌 값과 잘못 읽은 값을 버리고, 경유지를 지나 0부터 다시 세는 것은 받아들인다."""
    ts = [float(i) for i in range(14)]
    seen = [[(60.0 + 2 * i, 0.0)] for i in range(8)] + [[(2.0 * i, 0.0)] for i in range(6)]
    seen[2] = [(164.0, 0.0), (64.0, 0.5)]
    seen[4], seen[5] = [], [(20.0, 0.0)]
    assert _meters(ts, seen) == [60, 62, 64, 66, 68, 70, 72, 74, 0, 2, 4, 6, 8, 10]
    # 숫자 하나를 비슷한 숫자로 읽은 것(32.65를 31.65로)은 앞뒤로 어림한다
    half = [i / 2 for i in range(6)]
    assert _meters(half, [[(v, 0.0)] for v in (31.0, 31.8, 31.65, 33.5, 34.3, 35.1)])[2] == pytest.approx(32.65, abs=0.05)
    # 100미터가 넘는 진짜 거리는 그대로다
    assert _meters(ts, [[(110.0 + i, 0.0), (10.0 + i, 0.5)] for i in range(14)])[7] == 117
    assert _meters([0.0, 1.0], [[], []]) == [None, None]


def test_payload_overtime_needs_more_than_one_frame():
    def edit(i, r):
        r.text, r.late = {"progress_right": f"{10 + i * 0.5:.2f}m"}, i >= 20 or i == 5
    tr = settle(reads(40, edit=edit), 20.0)
    assert [f.center.overtime for f in tr.frames] == [i >= 20 for i in range(40)]


def test_wait_for_the_gates_counts_until_the_point_opens():
    ts = [float(i) for i in range(12)]
    gates = [5.0, 4.0, 3.0, 2.0, 1.0, None, None, 30.0, 29.0, 28.0, 27.0, 26.0]
    assert _until_open(ts, gates)[:5] == [37.0, 36.0, 35.0, 34.0, 33.0]
    alone = [5.0, 4.0, 3.0, 2.0, 1.0] + [None] * 7
    assert _until_open(ts, alone) == alone


def test_payload_score():
    def edit(i, r):
        r.score = (0, 1 if i < 20 else 2) if i % 2 == 0 and i not in (6, 26) else (None, 3) if i == 26 else (None, None)
    tr = settle(reads(40, clock=lambda t: 200 - t, edit=edit), 20.0)
    got = [(f.center.score_left, f.center.score_right) for f in tr.frames]
    assert set(got) == {(0, 1), (0, 2)} and got[26] == (0, 2)
    (e,) = [e for e in find_events(tr.frames, tr.swaps) if e.type is EventType.SCORE]
    assert e.data == {"left": 0, "right": 2} and e.t == pytest.approx(10, abs=1.5)


def test_dimmed_using_mark_is_not_a_full_ultimate():
    """궁극기를 쓰다 죽으면 어두워진 그림이 '준비 완료'로 읽힌다. 다시 찬 것으로 보면 한 번 더 쓴 것이 된다."""
    v = [100, 100, 0, 0, 0, None, 100, None, 100, 0, 0, 1]
    on = [False, False, True, True, True] + [False] * 7
    got, using = _ult(v, on, set())
    assert got == [100, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1] and using == [False] * 2 + [True] * 7 + [False] * 3
    # 진짜로 다시 찬 것은 그대로다
    assert _ult([100, 0, 0, 50, 100, 100, 0], [False, True, False, False, False, False, False], set())[0] == [100, 0, 0, 50, 100, 100, 0]

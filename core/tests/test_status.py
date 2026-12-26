"""위쪽 선수 칸의 기절, 수면, 치유 차단."""

import cv2
import numpy as np
import pytest

from owc_core.commentary import factcheck, rules
from owc_core.commentary.prompt import render_situation, who
from owc_core.commentary.situation import build_situation
from owc_core.fixtures.demo import demo_analysis
from owc_core.fixtures.synth import render
from owc_core.heroes import default_table
from owc_core.hud import layout
from owc_core.hud.status import ARROW_X, NOTHING, STAR_LEFT, STAR_RIGHT, Z_LEFT, Z_RIGHT, Mark, credit_nano, find_statuses, read_mark
from owc_core.schema import SLOTS, AnalysisResult, Event, EventType, StatusKind, StatusSpan, side_of

STUN, SLEEP, BAN = StatusKind.STUN, StatusKind.SLEEP, StatusKind.ANTIHEAL
P = layout.load_profile()
T = default_table()
STEP = 0.05


@pytest.fixture(scope="module")
def cells() -> list[np.ndarray]:
    """가상 경기 화면에서 편 열 칸."""
    frames = [render(t) for t in (3.0, 6.0, 9.0)]
    fit = layout.fit(frames)
    return [fit.canvas(frames[1], i) for i in range(SLOTS)]


def box(c: np.ndarray, x: tuple[float, float], y: tuple[float, float], color) -> None:
    k, top = layout.CANVAS_SCALE, layout.CANVAS_TOP
    c[round((y[0] - top) * k) : round((y[1] - top) * k), round(x[0] * k) : round(x[1] * k)] = color


def paint(cell: np.ndarray, *kinds: StatusKind, flash: bool = False) -> np.ndarray:
    """게임이 그리는 것과 같은 자리에 표시를 그린다. flash는 되살아날 때의 번쩍임이다."""
    c, k = cell.copy(), layout.CANVAS_SCALE
    shapes = {STUN: (STAR_LEFT, STAR_RIGHT), SLEEP: (Z_LEFT, Z_RIGHT)}
    if flash or any(x in shapes for x in kinds):
        box(c, (0, P.slot_w), P.name_y, (245, 245, 245))
        if not flash:
            for x in range(30, 70, 9):
                box(c, (x, x + 3), (P.name_y[0] + 7, P.name_y[1] - 7), (20, 20, 20))
    for x in kinds:
        for part in shapes.get(x, ()):
            cv2.fillPoly(c, [np.round([(a * k, (b - layout.CANVAS_TOP) * k) for a, b in part]).astype(np.int32)], (250, 250, 250))
    if BAN in kinds:
        for y in ((P.bar_y[0] - 3.5, P.bar_y[0] - 1.5), (P.bar_y[1] + 1, P.bar_y[1] + 3)):
            box(c, (0, P.slot_w), y, (220, 60, 210))
    return c


def test_each_mark_is_told_apart(cells):
    for c in cells:
        assert read_mark(c, P) == NOTHING
        assert read_mark(paint(c, STUN), P) == Mark(True, STUN)
        assert read_mark(paint(c, SLEEP), P) == Mark(True, SLEEP)
        assert read_mark(paint(c, BAN), P) == Mark(ban=True)
        assert read_mark(paint(c, SLEEP, BAN), P) == Mark(True, SLEEP, True)
        # 되살아날 때는 이름칸만 하얗게 번쩍인다
        assert read_mark(paint(c, flash=True), P) == Mark(plate=True)


def test_purple_wall_is_not_a_border(cells):
    c = cells[0].copy()
    c[:] = np.maximum(c, np.array([200, 40, 190], np.uint8))
    assert not read_mark(c, P).ban


def reads(marks: list[Mark | None], t0: float = 0.0, slot: int = 3) -> list:
    return [(t0 + i * STEP, [m if s == slot else NOTHING for s in range(SLOTS)]) for i, m in enumerate(marks)]


def spans(marks: list[Mark | None], cuts: list[float] = ()) -> list[tuple]:
    return [(x.kind, round(x.start, 2), round(x.end, 2)) for x in find_statuses(reads(marks), list(cuts), STEP)]


def test_marks_become_spans():
    n, w = NOTHING, Mark(plate=True)
    assert spans([n] * 4 + [w] + [Mark(True, STUN)] * 9 + [n] * 4) == [(STUN, 0.2, 0.7)]
    # Z는 늦게 떠오르지만 이름칸이 하얘진 때부터 잠든 것이다
    assert spans([n] * 2 + [w] * 10 + [Mark(True, SLEEP)] * 20 + [n]) == [(SLEEP, 0.1, 1.6)]
    # 되살아나는 번쩍임과 한 장짜리 잘못 읽음은 버린다
    assert spans([n] * 3 + [w] * 5 + [n] * 3) == [] == spans([n] * 3 + [w, Mark(True, STUN), w] + [n] * 3)
    # 잠든 사이에 맞아 기절로 바뀌면 나눈다
    assert [k for k, *_ in spans([Mark(True, SLEEP)] * 10 + [Mark(True, STUN)] * 6)] == [SLEEP, STUN]


def test_border_hidden_for_a_moment_is_one_ban():
    ban, n = Mark(ban=True), NOTHING
    assert spans([ban] * 20 + [n] * 12 + [ban] * 20) == [(BAN, 0.0, 2.6)]
    # 화면이 바뀐 곳은 건너 잇지 않고, 보라색 배경에 잠깐 걸린 것은 버린다
    assert spans([ban] * 20 + [n] * 12 + [ban] * 20, cuts=[1.2]) == [(BAN, 0.0, 1.0), (BAN, 1.6, 2.6)]
    assert spans([n] * 5 + [ban] * 3 + [n] * 30) == []
    assert len(spans([ban] * 20 + [None] * 12 + [ban] * 20)) == 2


@pytest.fixture()
def r() -> AnalysisResult:
    return demo_analysis()


def held(r: AnalysisResult, *spans_: tuple) -> AnalysisResult:
    return r.model_copy(update={"statuses": [StatusSpan(start=a, end=b, slot=s, kind=k) for a, b, s, k in spans_]})


def test_old_results_still_open(r, tmp_path):
    raw = r.model_dump(mode="json")
    del raw["statuses"]
    old = AnalysisResult.model_validate(raw)
    assert old.statuses is None and old.statuses_at(10.0, 0) == []
    s = build_situation(old, 22.0)
    assert s.statuses is None and "기절" not in render_situation(s, T)
    now = held(r, (21.0, 23.0, 4, SLEEP))
    now.save(tmp_path / "r.json")
    assert AnalysisResult.load(tmp_path / "r.json").statuses == now.statuses


def test_situation_tells_what_is_going_on_without_the_future(r):
    alive = [i for i in range(SLOTS) if r.frame_at(22.0).slot(i).alive]
    a, b = alive[0], alive[-1]
    s = build_situation(held(r, (20.0, 24.0, a, SLEEP), (18.0, 18.6, b, STUN), (22.5, 23.0, b, BAN)), 22.0)
    assert [(x.slot, x.kind, x.now, x.length) for x in s.statuses] == [(a, SLEEP, True, 2.0), (b, STUN, False, 0.6)]
    text = render_situation(s, T)
    assert f"{who(s, a, T)} 수면 (지금도)" in text and f"{who(s, b, T)} 기절 (0.6초)" in text
    assert "수면 상태" in text and "기절 상태" not in text and "치유 차단" not in text


def test_rules_use_statuses(r):
    alive = [i for i in range(SLOTS) if r.frame_at(22.0).slot(i).alive]
    me, foe = next(i for i in alive if i < 5), next(i for i in alive if i >= 5)

    def coach(*x) -> str:
        s = build_situation(held(r, *x), 22.0, target_slot=me)
        s.alive_left = s.alive_right = 5
        for p in s.players:
            p.hp = 100
        return rules.coach(s, T) or ""

    assert "차단" in coach((20.0, 24.0, me, BAN)) and "차단" not in coach((15.0, 17.0, me, BAN))
    # 움직이지 못하는 선수에게 움직이라고 하지 않는다
    assert coach((20.0, 24.0, me, SLEEP)) == ""
    assert "상대" in coach((20.0, 24.0, foe, SLEEP)) and "잠들었습니다" in coach((20.0, 24.0, foe, SLEEP))
    assert "치유가 차단됐습니다" in coach((20.0, 24.0, foe, BAN))


def test_deaths_mention_the_sleep_before(r):
    e = next(x for x in r.events if x.type is EventType.DEATH)
    s = build_situation(held(r, (max(e.t - 2, 0), e.t - 0.1, e.slot, SLEEP)), e.t + 0.6)
    assert "잠든 채로 당했습니다" in rules.call(s, T)
    s = build_situation(held(r, (max(e.t - 4, 0), e.t - 2.5, e.slot, SLEEP)), e.t + 0.6)
    assert "잠든 채로" not in rules.call(s, T)


def test_made_up_statuses_are_caught(r):
    s = build_situation(held(r, (20.0, 24.0, 0, STUN)), 22.0)
    name, other = s.players[0].name, s.players[6].name
    assert factcheck.check(f"{name} 선수가 기절했습니다.", s, T) == []
    assert any("기절한 적이 없습니다" in x for x in factcheck.check(f"{other} 선수가 기절했습니다.", s, T))
    s.statuses = None
    assert factcheck.check(f"{other} 선수가 기절했습니다.", s, T) == []


@pytest.mark.parametrize(("star", "z", "want"), [(0.46, 0.51, SLEEP), (0.42, 0.38, None), (0.53, 0.16, STUN), (0.31, 0.84, SLEEP), (0.64, 0.32, STUN), (0.49, 0.22, STUN)])
def test_rising_z_is_not_a_star(cells, monkeypatch, star, z, want):
    """실제 영상에서 잰 점수. 마우가의 초상화 위로 떠오르는 Z는 잠깐 별과 비슷해진다."""
    monkeypatch.setattr("owc_core.hud.status.scores", lambda *_: (0.8, star, z, 0.0))
    assert read_mark(cells[0], P).kind is want


def test_star_seen_just_before_the_z_is_the_z():
    """마우가가 잠든 동안 실제로 읽힌 순서. 별은 Z가 떠오르기 시작할 때 잠깐만 보인다."""
    white, star, z = Mark(True), Mark(True, STUN), Mark(True, SLEEP)
    cycle = [white] * 12 + [star] * 3 + [z] * 7
    assert spans(cycle * 2) == [(SLEEP, 0.0, 2.2)]
    assert spans([star] * 9 + cycle) == [(STUN, 0.0, 0.45), (SLEEP, 0.45, 1.55)]  # 기절한 뒤에 잠든 것


BOOST = StatusKind.BOOST


@pytest.mark.parametrize("x", ARROW_X)
@pytest.mark.parametrize("top", [1, 8, 16])
def test_rising_arrow_is_a_boost(cells, x, top):
    for c in cells:
        c = c.copy()
        cv2.fillPoly(c, [np.array([(x, top), (x + 10, top + 11), (x + 6, top + 12), (x + 6, top + 27), (x - 6, top + 27), (x - 6, top + 12), (x - 10, top + 11)], np.int32)], (250, 250, 250))
        assert read_mark(c, P) == Mark(boost=True)
        assert not read_mark(paint(c, flash=True), P).boost


def test_arrows_that_keep_rising_are_one_boost():
    up = Mark(boost=True)
    cycle = [up] * 5 + [NOTHING] * 7 + [up] * 5 + [NOTHING] * 3
    assert spans(cycle * 7) == [(BOOST, 0.0, 6.85)]
    assert spans([NOTHING] * 5 + [up] * 6 + [NOTHING] * 20) == []  # 한 번 번쩍인 것
    # 확대 편집으로 칸이 안 보인 동안은 이어진 것이고, 화면이 바뀌었으면 아니다
    gap = cycle * 3 + [None] * 80 + cycle * 3
    assert len(spans(gap)) == 1 and len(spans(gap, [5.0])) == 2


def test_nano_names_the_ana_who_gave_it(r):
    f = next(f for f in r.frames if f.hud and f.slots)
    frames = [f.model_copy(update={"t": 0.0, "slots": [x.model_copy(update={"hero": "ana" if i in (4, 8) else "tracer"}) for i, x in enumerate(f.slots)]})]
    ult = [Event(id=f"u{s}", t=10.0, type=EventType.ULT_USED, slot=s, side=side_of(s)) for s in (4, 1)]
    got = [StatusSpan(start=a, end=a + 7.6, slot=s, kind=BOOST) for a, s in ((10.4, 0), (10.4, 7), (30.0, 2))]
    credit_nano(got, ult, frames)
    assert [x.by for x in got] == [4, None, None]


def test_nano_shown_again_names_the_ana_who_is_using_it(r):
    f = next(f for f in r.frames if f.hud and f.slots)
    slots = [x.model_copy(update={"hero": "ana" if i in (4, 9) else "tracer", "ult_active": i == 9}) for i, x in enumerate(f.slots)]
    got = [StatusSpan(start=633.0, end=636.4, slot=s, kind=BOOST) for s in (8, 1)]
    credit_nano(got, [], [f.model_copy(update={"t": 633.0 + i / 2, "slots": slots}) for i in range(4)])
    assert [x.by for x in got] == [9, None]


def test_nano_split_by_an_edit_keeps_its_giver(r):
    f = next(f for f in r.frames if f.hud and f.slots)
    frames = [f.model_copy(update={"t": 0.0, "slots": [x.model_copy(update={"hero": "ana" if i == 4 else "tracer"}) for i, x in enumerate(f.slots)]})]
    ult = [Event(id="u4", t=10.0, type=EventType.ULT_USED, slot=4, side=side_of(4))]
    got = [StatusSpan(start=a, end=b, slot=0, kind=BOOST) for a, b in ((10.4, 13.0), (20.0, 22.5), (26.0, 28.0), (29.0, 33.0))]
    credit_nano(got, ult, frames)
    assert [x.by for x in got] == [4, 4, 4, None]  # 다 더하면 8.5초를 넘는 것은 다른 강화다


def test_nano_reaches_the_commentary(r):
    f = next(f for f in r.frames if f.t >= 10 and f.hud and all(x.alive for x in f.slots))
    x = r.model_copy(update={"statuses": [StatusSpan(start=f.t - 1, end=f.t + 6, slot=0, kind=BOOST, by=4)]})
    s = build_situation(x, f.t, target_slot=0)
    text = render_situation(s, T)
    assert "나노 강화제 받음" in text and "나노 강화제를 받았습니다" in (rules.coach(s, T) or "")
    foe = build_situation(x, f.t, target_slot=6)
    assert "강화됐습니다" in (rules.coach(foe, T) or "")
    name = s.players[0].name
    assert not factcheck.check(f"{name} 선수가 나노 강화제를 받았습니다.", s, T)
    assert factcheck.check(f"{s.players[1].name} 선수가 나노 강화제를 받았습니다.", s, T)

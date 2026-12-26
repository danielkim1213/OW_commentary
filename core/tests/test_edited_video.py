"""편집된 영상을 처음부터 끝까지 분석한다: 멈춤, 확대, 건너뛰기."""

import numpy as np
import pytest

from owc_core.analyze import Readers, analyze
from owc_core.commentary.situation import build_situation, pick_frames
from owc_core.fixtures import scenario as sc
from owc_core.fixtures.demo import demo_analysis, demo_matcher
from owc_core.fixtures.synth import render, write_video
from owc_core.schema import EventType, SegmentKind, ViewKind
from owc_core.timeline import find_events, find_segments

from test_edits import enlarge

pytestmark = pytest.mark.xdist_group("edited")
HOLD_AT, ZOOM_AT, SKIP_AT, SKIP_TO, END = 7.0, 10.0, 13.0, 18.0, 25.0


def game(t: float) -> float:
    """영상 시각을 경기 시각으로. 7초에 멈췄다가 13초에 경기 시각 18초로 건너뛴다."""
    return 4.0 + t if t < HOLD_AT else 4.0 + HOLD_AT if t < SKIP_AT else SKIP_TO + t - SKIP_AT


def draw(t: float) -> np.ndarray:
    img = render(game(t))
    return enlarge(img, 2.0, 1920, 0) if ZOOM_AT <= t < SKIP_AT else img


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    return write_video(tmp_path_factory.mktemp("edited") / "edited.mp4", 0.0, END, fps=20, draw=draw)


@pytest.fixture(scope="module")
def result(video):
    return analyze(video, Readers(heroes=demo_matcher()), workers=1)


def test_state_follows_the_game_through_edits(result):
    wrong = []
    for f in result.frames:
        want = sc.moment(game(f.t)).state
        assert f.hud
        for i, (a, b) in enumerate(zip(f.slots, want.slots)):
            if a.seen and (a.alive != b.alive or a.hero != b.hero or abs(a.hp - b.hp) > 0.06):
                wrong.append((f.t, i))
            if ZOOM_AT + 0.2 <= f.t < SKIP_AT - 0.2:
                assert a.seen == (i >= 5) and f.zoom == pytest.approx(2.0, abs=0.01)
                # 밖으로 나간 칸은 멈추기 직전의 값이고, 멈춰 있었으므로 지금 값과도 같다
                assert a.alive == b.alive and abs(a.hp - b.hp) <= 0.06
    assert not wrong


def test_pause_and_cut_are_found(result):
    assert len(result.pauses()) == 1 and result.pauses()[0] == pytest.approx((HOLD_AT, SKIP_AT), abs=0.8)
    assert [f.t for f in result.frames if f.jump] == [pytest.approx(SKIP_AT, abs=0.5)]
    assert [(v.kind, v.pov) for v in result.views] == [(ViewKind.FIRST_PERSON, 2), (ViewKind.FIRST_PERSON, 5)]
    # 건너뛴 5초 사이에 일어난 영웅 교체와 체력 변화는 그 순간의 사건이 아니다
    around = [e for e in result.events if abs(e.t - SKIP_AT) <= 0.6 and e.type in (EventType.DEATH, EventType.BIG_DAMAGE)]
    assert not around


def test_many_processes_give_the_same_answer(video, result):
    many = analyze(video, Readers(heroes=demo_matcher()), workers=2)
    skip = {"created_at"}
    assert many.model_dump(exclude=skip) == result.model_dump(exclude=skip)


# ---------------------------------------------------------------- 멈춘 동안의 상황


def paused_demo(at: float = 24.5, hold: float = 40.0):
    """가상 경기를 at초에 멈추고 hold초 동안 설명하는 영상."""
    r = demo_analysis()
    before = [f for f in r.frames if f.t < at]
    still = [before[-1].model_copy(update={"t": round(at + k / 2, 3), "paused": True}) for k in range(int(hold * 2))]
    before[-1] = before[-1].model_copy(update={"paused": True})
    after = [f.model_copy(update={"t": f.t + hold}) for f in r.frames if f.t >= at]
    r.frames = [*before, *still, *after]
    r.views = [v.model_copy(update={"start": v.start + hold * (v.start > at), "end": v.end + hold * (v.end > at)}) for v in r.views]
    r.video.duration = sc.DURATION + hold
    r.events, r.segments = find_segments(r.frames, find_events(r.frames, []), r.views, r.video.duration)
    return r


def test_game_time_skips_the_pause():
    r = paused_demo()
    (a, b), = r.pauses()
    assert b - a == pytest.approx(40, abs=0.6)
    assert r.played(a) == a and r.played(b) == pytest.approx(a) and r.played(b + 3) == pytest.approx(a + 3)
    assert r.back(b + 3, 5) == pytest.approx(a - 2) and r.back(b + 3, 2) == pytest.approx(b + 1) and r.back(a, 1) == a - 1


def test_long_explanation_keeps_the_fight_in_mind():
    """멈춰 두고 30초를 설명해도 직전 교전의 사건이 그대로 남아야 한다."""
    r = paused_demo()
    now, later = build_situation(r, 25.0), build_situation(r, 55.0)
    assert [(e.type, e.slot, e.ago) for e in now.events] == [(e.type, e.slot, e.ago) for e in later.events]
    assert sum(e.type is EventType.DEATH for e in later.events) == 3
    # 같은 멈춘 화면을 세 번 보여주지 않고, 멈추기 전의 장면을 함께 보여준다
    shots = pick_frames(r, 55.0)
    assert len(shots) == 3 and shots[-1] == 55.0 and max(shots[:-1]) <= 24.5
    fights = [s for s in r.segments if s.kind is SegmentKind.FIGHT]
    assert len(fights) == 2 and fights[0].start < 24.5 and fights[0].end > 64.5


def test_events_before_a_cut_are_not_recent():
    r = demo_analysis()
    r.frames = [f.model_copy(update={"jump": f.t == 27.0}) for f in r.frames]
    s = build_situation(r, 29.0)
    assert s.events and all(e.ago <= 2.0 for e in s.events) or not s.events
    assert len(build_situation(r, 26.5).events) >= 4
    assert all(x >= 27.0 for x in pick_frames(r, 29.0))

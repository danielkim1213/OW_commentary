"""여러 시점을 저절로 합치기. 시계 맞추기와 옮기기."""

import numpy as np
import pytest

from owc_core.clocks import RATE, Clock, Piece, align
from owc_core.match import ViewRead, believable, name_of, reference, rosters_of, same_player, seats_of, to_common, to_own
from owc_core.abilities import Use
from owc_core.pov import PovLog, SkillLog
from owc_core.schema import (
    SLOTS, AnalysisResult, FrameState, HealthLine, HealthSlot, HealthTrack, PerkPick, Roster, SkillUse, ValueLine, VideoInfo, ViewKind, ViewSpan,
)
from owc_core.truth import HeroTime, MatchTruth, PlayerTruth, result_for

LONG = 400


def info(duration: float) -> VideoInfo:
    return VideoInfo(name="v.mp4", path="v.mp4", fingerprint="f", duration=duration, width=1920, height=1080, fps=60)


@pytest.fixture(scope="module")
def match_sound() -> np.ndarray:
    return np.random.default_rng(1).normal(0, 3000, LONG * RATE).astype(np.int16)


def heard_by(sound: np.ndarray, seed: int) -> np.ndarray:
    """같은 경기라도 시점마다 다른 소리가 섞인다."""
    return (sound * 0.6 + np.random.default_rng(seed).normal(0, 3000, len(sound))).astype(np.int16)


def test_late_start_and_missing_middle_are_found(match_sound):
    a, b = match_sound[60 * RATE : 200 * RATE], match_sound[int(290.25 * RATE) :]
    x = heard_by(np.concatenate([a, b]), 2)
    c = align(match_sound, x, len(x) / RATE)
    assert [round(p.shift, 2) for p in c.pieces] == [60.0, 150.25]
    assert abs(c.pieces[0].end - 140) <= 1 and c.pieces[1].end == pytest.approx(len(x) / RATE)
    assert c.own(100) == pytest.approx(40, abs=0.01) and c.own(250) is None and c.common(150) == pytest.approx(300.25, abs=0.01)


def test_other_match_is_not_joined(match_sound):
    other = np.random.default_rng(9).normal(0, 3000, 120 * RATE).astype(np.int16)
    assert align(match_sound, other, 120.0) is None


GONE = Clock((Piece(0, 20, 0.0), Piece(20, 50, 50.0)))
"""20초부터 70초까지 빠져 있던 선수의 영상."""


def test_what_a_player_did_goes_to_the_common_clock():
    log = PovLog(heroes=[(0.0, 40.0, "ana")], skills=[SkillLog("ana", "ana__2", 0, Use(25.0, back=33.0, gains=(26.0,), moves=((27.0, 30.0),)))])
    v = to_common(ViewRead(log, HealthLine(at=[0.0, 30.0], now=[250, 100], full=[250, 250]), ValueLine(), [(25.0, 3)]), GONE)
    assert [(round(a), round(b)) for a, b, _ in v.log.heroes] == [(0, 20), (70, 90)]
    u = v.log.skills[0].use
    assert (u.t, u.back, u.gains, u.moves) == (75.0, 83.0, (76.0,), ((77.0, 80.0),))
    assert v.health.get(10) == (250, 250) and v.health.get(50) is None and v.health.get(81) == (100, 250) and v.under == [(75.0, 3)]


def test_result_is_put_on_the_clock_of_the_shorter_video():
    r = AnalysisResult(
        video=info(100), rosters=[Roster(start=0, end=100, names=[f"P{i}" for i in range(SLOTS)])],
        frames=[FrameState(t=float(t)) for t in range(100)], views=[ViewSpan(start=0, end=100, kind=ViewKind.FIRST_PERSON, pov=1)],
        skills=[SkillUse(t=t, slot=2, hero="ana", skill="ana__2", back=t + 12) for t in (10.0, 15.0, 40.0, 75.0)],
        perks=[PerkPick(t=30.0, slot=2, hero="ana", perk="ana__p1")],
        health=HealthTrack(hz=20, slots=[HealthSlot(at=[0, 800, 1600], hp=[1000, 500, 250]) for _ in range(SLOTS)]),
    )
    o = to_own(r, GONE, info(50))
    assert [f.t for f in o.frames] == [float(t) for t in range(50)] and [f.t for f in o.frames if f.jump] == [20.0]
    assert [(s.t, s.back) for s in o.skills] == [(10.0, 20.0), (15.0, 20.0), (25.0, 37.0)]
    assert [(k.t, k.until) for k in o.perks] == [(20.0, None)]
    assert [(v.start, v.end) for v in o.views] == [(0, 20), (20, 50)] and [(x.start, x.end) for x in o.rosters] == [(0, 50)]
    assert [o.health.at(t, 0) for t in (5, 19, 21, 29, 31)] == [1.0, 1.0, 0.5, 0.5, 0.25]


def test_a_clock_that_never_moves_changes_nothing():
    r = AnalysisResult(video=info(30), frames=[FrameState(t=t / 2) for t in range(60)], skills=[SkillUse(t=3.0, slot=0, back=9.0)],
                       health=HealthTrack(hz=20, slots=[HealthSlot(at=[0, 33], hp=[1000, 0]) for _ in range(SLOTS)]))
    o = to_own(r, Clock((Piece(0, 31, 0.0),)), info(30))
    assert o.frames == r.frames and o.skills == r.skills and o.health == r.health


def view(*seats: tuple[float, float, int], tags: tuple[str, ...] = ()) -> ViewRead:
    return ViewRead(PovLog(), HealthLine(), ValueLine(), [(float(t), i) for a, b, i in seats for t in np.arange(a, b, 2.0)], list(tags))


def test_a_single_substitution_is_found_from_the_videos():
    """상단의 작은 이름만 읽으면 한 명이 바뀐 것은 다음 경기로 치지 않아 놓친다."""
    top = [f"T{i}" for i in range(SLOTS)]
    base = AnalysisResult(video=info(300), rosters=[Roster(start=0, end=300, names=top)], views=[ViewSpan(start=95, end=110, kind=ViewKind.NO_GAME)])
    got = rosters_of({"old": view((0, 90, 2), (210, 290, 2)), "new": view((112, 190, 2)), "stays": view((0, 90, 0), (112, 190, 5), (210, 290, 0))}, base)
    assert [(r.start, r.names[2], r.names[0], r.names[5]) for r in got] == [(0.0, "old", "stays", "T5"), (110.0, "new", "T0", "stays"), (210.0, "old", "stays", "T5")]


def test_one_wrong_look_does_not_move_a_player():
    assert seats_of(view((0, 20, 1), (20, 22, 7), (22, 40, 1))) == [(0.0, 38.0, 1)]


def test_two_videos_of_one_player_are_noticed():
    a, b, c = view((0, 60, 1), (70, 120, 6)), view((10, 60, 1), (70, 100, 6)), view((0, 60, 2), (70, 120, 7))
    assert same_player(a, b) and not same_player(a, c)


def test_name_is_taken_from_the_file_when_the_letters_are_misread():
    base = AnalysisResult(video=info(100))
    others = ["001_[ Simple ] The Best Support ｜ South Korea vs Saudi Arabia.mkv"]
    assert name_of(view(tags=("기YAD",) * 3), base, "010_[ Ziyad ] Off-Meta Master ｜ South Korea vs Saudi Arabia.mkv", others) == "Ziyad"
    assert name_of(view(tags=("KIVIS",) * 3), base, "recording 3.mp4", ["recording 2.mp4"]) == "KIVIS"
    assert name_of(view(), base, "recording 3.mp4", ["recording 2.mp4"]) == "recording 3"


def test_clock_is_taken_from_a_usual_full_recording():
    assert reference({"a": 1433.0, "b": 3777.6, "c": 3778.9, "d": 3777.4, "e": 3777.5}) == "b"
    assert reference({"a": 100.0, "b": 60.0}) == "a"


def test_health_after_a_break_is_the_written_number_in_a_short_video():
    """짧은 영상의 길이까지만 숫자를 넣어서, 빠졌다 돌아온 선수의 뒷부분이 체력바의 값으로 남은 적이 있다."""
    names = [f"P{i}" for i in range(SLOTS)]
    bar = HealthTrack(hz=20, slots=[HealthSlot(at=[0], hp=[990], full=[525], pools=[(0, 0, 0)]) for _ in range(SLOTS)])
    base = AnalysisResult(video=info(100), rosters=[Roster(start=0, end=100, names=names)], health=bar, frames=[FrameState(t=float(t)) for t in range(100)])
    m = MatchTruth(title="x", rosters=base.rosters, players=[PlayerTruth(name="P2", video="v.mp4", heroes=[HeroTime(start=0, end=100, hero="dmon")], health=HealthLine(at=[0.0, 75.0], now=[750, 300], full=[750, 750]))])
    o = to_own(result_for(m, base, "P2", base.video), GONE, info(50))
    assert (o.health.full(10, 2), o.health.full(40, 2), round(o.health.at(40, 2) * 750)) == (750, 750, 300)


def test_a_misread_maximum_is_not_believed():
    log = PovLog(heroes=[(0.0, 100.0, "symmetra"), (100.0, 200.0, "dva")])
    v = believable(ViewRead(log, HealthLine(at=[0.0, 50.0, 51.0, 100.0, 101.0, 180.0], now=[80, 80, 90, 175, 600, 170], full=[275, 725, 275, 175, 675, 175]), ValueLine()))
    assert v.health.get(50.5) is None and v.health.get(60) == (90, 275)
    assert v.health.get(100.5) == (175, 175) and v.health.get(120) == (600, 675) and v.health.get(190) == (170, 175)

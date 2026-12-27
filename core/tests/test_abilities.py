"""스킬 칸 판독기. 칸을 직접 그려 보고, 읽은 값을 시간 순서로 이어 사용을 찾는다."""

import cv2
import numpy as np
import pytest

from owc_core.abilities import Look, Use, drop_early_majors, find_uses, settle_perks, unmask
from owc_core.hud import abilities as hud
from owc_core.hud.abilities import TileState
from owc_core.hud.status import sort_out
from owc_core.pov import (
    SkillLog, _icon_for, cut_by_ult, drop_cancelled, drop_doubles, drop_odd, find_layout, fix_shifted, hero_spans, infused_shots, mark_ends, seen_skills, split_shared,
)
from owc_core.schema import (
    SLOTS, AnalysisResult, Event, EventType, FrameState, KitSkill, PerkPick, Roster, SkillUse, SlotState, StatusKind, StatusSpan, VideoInfo, ViewKind, ViewSpan,
)
from owc_core.skillbook import DOWN as WAIT
from owc_core.skillbook import ON as USING
from owc_core.skillbook import READY, UNKNOWN, SkillBook
from owc_core.truth import HeroTime, MatchTruth, PerkRecord, PlayerTruth, SkillRecord, result_for, skill_name

WHITE, DARK, GREY = (245, 245, 245), (25, 25, 25), (90, 85, 85)
BLUE, ORANGE, RED = (250, 180, 50), (40, 125, 250), (70, 20, 225)
UP, ON, DOWN, SHUT = TileState.READY, TileState.ACTIVE, TileState.COOLING, TileState.BLOCKED


def draw(tiles, back=(70, 60, 60)) -> np.ndarray:
    """기울기를 편 띠. tiles는 (왼쪽 변, 높이, 상태, 색, 차오른 비율)."""
    bar = np.full((hud.ABOVE + hud.BELOW + 10, hud.X1 - hud.X0, 3), back, np.uint8)
    for x, dy, state, color, fill in tiles:
        y = hud.ABOVE + dy
        if state is UP:
            bar[y : y + 64, x : x + 64] = WHITE
            bar[y + 70 : y + 72, x : x + 64] = WHITE
            cv2.circle(bar, (x + 32, y + 32), 14, DARK, 8)
        elif state is SHUT:
            bar[y : y + 64, x : x + 64] = (50, 15, 120)
            cv2.rectangle(bar, (x, y), (x + 63, y + 63), RED, 5)
            cv2.circle(bar, (x + 32, y + 32), 20, RED, -1)
        else:
            y += hud.DROP
            top = y + round(63 * (1 - fill))
            bar[y : y + 63, x : x + 64] = GREY
            bar[top : y + 63, x : x + 64] = color
            if state is DOWN:
                bar[max(top - 2, y) : top + 1, x : x + 64] = WHITE
            cv2.circle(bar, (x + 32, y + 32), 12, DARK, 6)
    return bar


@pytest.mark.parametrize("color", [BLUE, ORANGE])
def test_every_tile_state_is_told_apart(color):
    bar = draw([(100, 3, UP, color, 0), (178, 4, DOWN, color, 0.4), (256, 4, ON, color, 1.0), (334, 5, SHUT, color, 0)])
    got = [hud.read_cell(bar, x, dy) for x, dy in ((100, 3), (178, 4), (256, 4), (334, 5))]
    assert [c.state for c in got] == [UP, DOWN, ON, SHUT]
    assert got[1].fill == pytest.approx(0.4, abs=0.04)
    assert hud.read_cell(bar, 480, 0).state is None


def test_columns_are_learned_from_ready_tiles():
    bars = [draw([(100, 3, UP, BLUE, 0), (178, 4, s, BLUE, 0.5)]) for s in (UP, DOWN, DOWN, UP)]
    cols = hud.find_columns(np.stack([hud.ready_scores(b) for b in bars]))
    assert [(pytest.approx(x, abs=1), pytest.approx(dy, abs=1)) for x, dy in cols] == [(100, 3), (178, 4)]


def test_strip_is_the_same_at_other_resolutions():
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.integers(0, 255, (1080, 1920, 3), np.uint8), (0, 0), 6)
    a, b = hud.flatten(big), hud.flatten(cv2.resize(big, (1280, 720), interpolation=cv2.INTER_AREA))
    assert a.shape == b.shape and np.abs(a.astype(int) - b).mean() < 3
    assert hud.flatten(big[:, :1500]) is None


def play(*parts, hz=6.0):
    """(상태, 길이, 처음 남은 초)를 이어 붙인 기록. 남은 초가 있으면 숫자와 차오름도 만든다."""
    out, t = [], 0.0
    for state, length, *left in parts:
        n = round(length * hz)
        for k in range(n):
            r = left[0] - k / hz if left else None
            number = int(np.ceil(r)) if r else 0
            out.append(Look(round(t, 3), state, None if r is None else 1 - r / left[-1], number if state else None))
            t += 1 / hz
    return out


def test_use_has_time_effect_end_return_and_cooldown():
    (u,) = find_uses(play((UP, 3), (ON, 2), (DOWN, 8, 8), (UP, 3)))
    assert (u.t, u.until, u.back) == (pytest.approx(3, abs=0.2), pytest.approx(5, abs=0.2), pytest.approx(13, abs=0.2))
    assert u.cooldown == pytest.approx(8, abs=0.3)


def test_moment_right_after_press_may_be_unreadable():
    (u,) = find_uses(play((UP, 3), (None, 0.7), (DOWN, 5, 5), (UP, 1)))
    assert u.t == pytest.approx(3, abs=0.2)


def test_used_again_without_a_ready_look():
    assert [round(u.t) for u in find_uses(play((UP, 2), (DOWN, 6, 6), (DOWN, 6, 6), (UP, 1)))] == [2, 8]


def test_orange_scenery_without_a_number_is_not_a_use():
    fake = [Look(5 + k / 6, DOWN, 0.16, 0) for k in range(6)]
    assert find_uses(play((UP, 5)) + fake + [Look(6 + k / 6, UP, None, 0) for k in range(12)]) == []


def test_silenced_tile_is_not_a_use_but_its_number_is():
    assert find_uses(play((UP, 3), (SHUT, 2), (UP, 3))) == []
    assert len(find_uses(play((UP, 3), (SHUT, 3, 12, 12)))) == 1


def test_charged_skill_counts_every_charge():
    looks = [Look(k / 6, UP, None, 0, c) for k, c in enumerate([3] * 6 + [2] * 6 + [0] * 6 + [1] * 6 + [0] * 6)]
    uses = find_uses(looks)
    assert [(round(u.t), u.left) for u in uses] == [(1, 2), (2, 1), (2, 0), (4, 0)]
    assert [round(g) for g in uses[2].gains] == [3] and not uses[0].gains


def test_shared_charges_go_to_the_tile_that_lit_up():
    a = [Look(k / 6, UP if k < 6 else SHUT, None, 0, 2 if k < 6 else 1) for k in range(18)]
    b = [Look(k / 6, UP if k < 6 else ON if k < 9 else UP, None, 0, 2 if k < 6 else 1) for k in range(18)]
    uses = [find_uses(a), find_uses(b)]
    split_shared([a, b], uses)
    assert uses[0] == [] and len(uses[1]) == 1


def test_heroes_follow_the_icons_and_gaps_are_filled():
    found = [(float(t), 169, 5, "reaper__2" if t < 30 else "tracer__1") for t in range(60)]
    assert [(h, round(a), round(b)) for a, b, h in hero_spans(found, 59)] == [("reaper", 0, 30), ("tracer", 30, 60)]
    cols = find_layout([(float(t), x, 7, None) for t in range(20) for x in (63, 141, 297)])
    assert [c.x for c in cols] == [63, 141, 219, 297]


def test_perk_needs_agreement():
    assert settle_perks([(1, None), (2, "ana__p0"), (3, "ana__p0"), (4, "ana__p0")]) == [("ana__p0", 2, None)]
    assert settle_perks([(1, "ana__p0"), (2, "ana__p1"), (3, "ana__p0"), (4, "ana__p1")]) == []


def test_perks_are_picked_again_after_a_reset():
    shown = {**{t: "ana__p0" for t in (8, *range(20, 60), *range(70, 90))}, 120: "ana__p1", **{t: "ana__p1" for t in range(150, 160)}}
    reads = [(float(t), shown.get(t)) for t in range(165)]
    # 8초와 120초는 한 번 잘못 읽은 것이고, 60~70초는 죽어 있던 동안이다
    assert settle_perks(reads) == [("ana__p0", 20, 90), ("ana__p1", 150, None)]


def test_major_perk_never_comes_before_the_minor_one():
    minor = [("m__p1", 30.0, 100.0), ("m__p0", 150.0, None)]
    good = [("m__p2", 50.0, 100.0), ("m__p2", 149.0, None)]
    assert drop_early_majors(minor, [("m__p3", 5.0, 20.0), *good]) == good
    assert drop_early_majors([], good) == good


@pytest.mark.parametrize("move", [(0, 0), (-5, -5), (4, 5)])
@pytest.mark.parametrize("size", [1080, 720])
def test_perk_is_found_where_each_hero_shows_it(move, size):
    """특전이 놓이는 자리는 영웅마다 몇 화소씩 다르다."""
    a, b = np.zeros((52, 52), np.float32), np.zeros((52, 52), np.float32)
    cv2.circle(a, (26, 26), 15, 1, 7)
    cv2.line(b, (13, 13), (39, 39), 1, 9)
    frame = np.full((1080, 1920, 3), (90, 60, 50), np.uint8)
    icons = [("a__p0", a), ("a__p2", b)]
    assert hud.read_perks(frame, icons) == (None, None)
    for (x, y), m in zip(hud.PERKS, (a, b)):
        x, y = x + move[0], y + move[1]
        cv2.circle(frame, (x, y), 22, WHITE, -1)
        ink = cv2.resize(m, (34, 34), interpolation=cv2.INTER_AREA)[..., None]
        at = frame[y - 17 : y + 17, x - 17 : x + 17]
        at[:] = (at * (1 - ink) + 25 * ink).astype(np.uint8)
    frame = cv2.resize(frame, (size * 16 // 9, size), interpolation=cv2.INTER_AREA)
    assert hud.read_perks(frame, icons) == ("a__p0", "a__p2")


def test_player_is_found_after_teams_swap_sides(tmp_path):
    names = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "VLOL2T", "JJJ"]
    m = MatchTruth(title="x", rosters=[Roster(start=0, end=10, names=names), Roster(start=10, end=20, names=names[5:] + names[:5])], players=[
        PlayerTruth(name="Viol2t", video="v.mp4", skills=[SkillRecord(t=3, hero="kiriko", skill="kiriko__2")]),
    ])
    m.save(tmp_path / "t.json")
    m = MatchTruth.load(tmp_path / "t.json")
    assert (m.slot("Viol2t", 5), m.slot("Viol2t", 15), m.slot("Viol2t", 25)) == (8, 3, None)
    assert m.player(3, 15).name == "Viol2t" and m.player(8, 15) is None
    assert skill_name("reaper__x", {}) == "긴박한 방아쇠"


def test_use_defaults_are_unknown():
    assert Use(1.0) == Use(1.0, None, None, None, None, ())


def test_icon_is_named_and_a_perk_look_alike_falls_back_to_the_skill():
    masks = np.zeros((4, 52, 52), np.uint8)
    cv2.circle(masks[0], (26, 26), 14, 255, 8)
    masks[1] = masks[0]
    cv2.circle(masks[1], (46, 6), 2, 255, -1)
    cv2.rectangle(masks[2], (6, 20), (46, 32), 255, -1)
    cv2.line(masks[3], (6, 6), (46, 46), 255, 8)
    finder = hud.IconFinder(["a__1", "a__p0", "b__1", "b__p1"], masks)
    bar = draw([(100, 3, UP, BLUE, 0)])
    assert finder.find(bar, 100, 3) == "a__1"
    tile = bar[hud.ABOVE + 3 : hud.ABOVE + 67, 100:164]
    tile[:] = WHITE
    cv2.line(tile, (14, 14), (50, 50), DARK, 7)
    assert finder.find(bar, 100, 3) == "b__p1"


def test_shifted_column_uses_the_icon_seen_just_before():
    names = [(1.0, "dva__2"), (10.0, "dva__4")]
    assert [_icon_for(names, t) for t in (0.0, 9.0, 11.0, 40.0)] == ["dva__2", "dva__2", "dva__4", "dva__4"]
    assert _icon_for([], 3) is None


def test_infusion_goes_to_the_weapon_only_when_nothing_else_was_used():
    log = [SkillLog("doctrine", k, 0, Use(t)) for k, t in (("doctrine__1", 5.0), ("doctrine__3", 5.3), ("doctrine__1", 20.0))]
    assert [(x.skill, x.use.t) for x in infused_shots(log)] == [("doctrine__x", 20.0)]


def test_impossible_status_marks_are_sorted_out():
    heroes = ["dva", "ana", "kiriko", "reaper", "emre", "mauga", "shion", "lucio", "juno", "tracer"]
    span = lambda t, slot, kind: StatusSpan(start=t, end=t + 1, slot=slot, kind=kind)  # noqa: E731
    marks = [span(1, 0, StatusKind.STUN), span(5, 0, StatusKind.STUN), span(1, 5, StatusKind.ANTIHEAL), span(1, 2, StatusKind.ANTIHEAL)]
    kept, ejects = sort_out(marks, lambda _t, i: heroes[i], lambda t, _i: 0.02 if t < 3 else 0.6, {"ana", "junker-queen"})
    assert ejects == [marks[0]] and kept == [marks[1], marks[2]]
    # 상대를 한 명이라도 모르면 지우지 않는다
    assert sort_out(marks[3:], lambda _t, i: None if i == 9 else heroes[i], lambda *_: None, {"ana"})[0] == marks[3:]


def info() -> VideoInfo:
    return VideoInfo(name="v.mp4", path="v.mp4", fingerprint="f", duration=40, width=1920, height=1080, fps=60)


def test_book_answers_what_is_ready_now():
    r = AnalysisResult(video=info(), rosters=[Roster(start=0, end=40), Roster(start=40, end=80)], skills=[
        SkillUse(t=10, slot=1, hero="mauga", skill="mauga__0", name="돌파", until=12, back=18, cooldown=6),
        SkillUse(t=5, slot=2, hero="tracer", skill="tracer__1", name="점멸", left=2),
        SkillUse(t=6, slot=2, hero="tracer", skill="tracer__1", name="점멸", left=0, gains=[8, 11]),
        SkillUse(t=7, slot=3, hero="sojourn", skill="sojourn__x", name="레일건"),
        SkillUse(t=9, slot=0, hero="dva", skill="dva__7", name="비상탈출!"),
        SkillUse(t=3, slot=4, tile=0, cooldown=5),
    ])
    b = SkillBook(r)
    now = lambda t, slot, hero: b.at(t, slot, hero)[0]  # noqa: E731
    assert [now(t, 1, "mauga").phase for t in (9, 11, 15, 19)] == [READY, USING, WAIT, READY]
    assert now(15, 1, "mauga").wait == pytest.approx(3)
    late = SkillBook(r.model_copy(update={"skills": [r.skills[0].model_copy(update={"back": 30})]}))
    assert late.at(15, 1, "mauga")[0].wait == pytest.approx(3)  # 죽어서 칸이 멈춰 있던 동안은 빼고 센다
    assert now(45, 1, "mauga").ago is None  # 다음 경기로 넘어가지 않는다
    assert [now(t, 2, "tracer").charges for t in (1, 5.5, 7, 9, 12)] == [3, 2, 0, 1, 2]
    assert now(7, 2, "tracer").phase == WAIT and now(7, 2, "tracer").wait == pytest.approx(1)
    assert now(8, 3, "sojourn").phase == UNKNOWN
    assert b.kit("dva") == [] and [u.name for u in b.recent(10, 2)] == ["돌파", "비상탈출!"]
    assert not SkillBook(r.model_copy(update={"skills": r.skills[-1:]}))


def test_truth_becomes_a_result_for_each_view():
    names = [f"P{i}" for i in range(SLOTS)]
    kits = ["dva", "ana", "kiriko", "reaper", "emre", "mauga", "shion", "lucio", "juno", "tracer"]
    m = MatchTruth(title="x", rosters=[Roster(start=0, end=20, names=names), Roster(start=20, end=40, names=names[5:] + names[:5])], players=[
        PlayerTruth(name=n, video="v", heroes=[HeroTime(start=0, end=10, hero=h), HeroTime(start=10, end=40, hero="moira" if n == "P3" else h)]) for n, h in zip(names, kits)
    ])
    m.players[5].skills = [SkillRecord(t=30, hero="mauga", skill="mauga__0", name="돌파", cooldown=6)]
    m.players[5].perks = [PerkRecord(t=25, hero="mauga", perk="mauga__p1", name="방화광")]
    base = AnalysisResult(
        video=info(), rosters=m.rosters, frames=[FrameState(t=t, slots=[SlotState(hp=0.02 if t < 10 else 1) for _ in range(SLOTS)]) for t in (0, 5, 25)],
        views=[ViewSpan(start=0, end=35, kind=ViewKind.THIRD_PERSON, pov=2), ViewSpan(start=35, end=40, kind=ViewKind.NO_GAME)],
        events=[Event(id="d", t=30, type=EventType.DEATH, slot=0, data={"hero": None}), Event(id="s", t=1, type=EventType.HERO_SWAP, slot=1)],
        statuses=[StatusSpan(start=30, end=30.4, slot=0, kind=StatusKind.ANTIHEAL), StatusSpan(start=31, end=31.4, slot=8, kind=StatusKind.STUN)],
    )
    r = result_for(m, base, "P5", info())
    assert r.povs == 10 and [(v.start, v.end, v.kind, v.pov) for v in r.views] == [
        (0, 20, ViewKind.FIRST_PERSON, 5), (20, 35, ViewKind.FIRST_PERSON, 0), (35, 40, ViewKind.NO_GAME, None),
    ]
    assert r.frames[1].slots[5].hero == "mauga" and r.frames[2].slots[0].hero == "mauga" and r.frames[2].pov == 0
    assert [(u.slot, u.name) for u in r.skills] == [(0, "돌파")] and r.perks[0].slot == 0
    assert [(e.type, e.slot, e.data) for e in r.events] == [
        (EventType.HERO_SWAP, 3, {"before": "reaper", "after": "moira"}), (EventType.DEATH, 0, {"hero": "mauga"}),
    ]
    assert len(r.statuses) == 2  # 상대에 아나(P1)가 있어 힐밴도 남는다
    assert base.frames[1].slots[5].hero is None  # 원본은 그대로다
    assert AnalysisResult.model_validate_json(r.model_dump_json()) == r


def test_cooldown_that_runs_while_the_skill_is_on():
    looks = play((UP, 3), (ON, 3)) + [Look(6 + k / 6, DOWN, (3 + k / 6) / 15, int(np.ceil(12 - k / 6))) for k in range(30)]
    (u,) = find_uses(looks)
    assert u.until == pytest.approx(6, abs=0.2) and u.back == pytest.approx(18, abs=0.4)


def test_shifted_name_is_fixed_by_the_cooldown():
    log = [SkillLog("dva", k, 1, Use(float(i), cooldown=cd)) for i, (k, cd) in enumerate([("a", 4.0)] * 3 + [("b", 7.0)] * 3 + [("b", 4.1), ("b", 5.4)])]
    fix_shifted(log, {1: {"a", "b"}})
    assert [x.skill for x in log] == ["a"] * 3 + ["b"] * 3 + ["a", "b"]


def test_perk_skill_shows_only_after_the_perk():
    r = AnalysisResult(video=info(), rosters=[Roster(start=0, end=40)], skills=[SkillUse(t=20, slot=0, hero="dva", skill="dva__p3", name="집중 융합", cooldown=7.5)],
                       perks=[PerkPick(t=15, slot=0, hero="dva", perk="dva__p3", major=True)])
    assert [len(SkillBook(r).at(t, 0, "dva")) for t in (10, 16)] == [0, 1]
    r.perks[0].until = 30
    assert [len(SkillBook(r).perks(t, 0, "dva")) for t in (10, 16, 31)] == [0, 1, 0]


def cooling(total, end_at, start=0.0, until=None, number=None) -> list[Look]:
    """대기 중인 칸. end_at(t)는 그 순간 화면이 가리키는 끝나는 때, number는 (시각, 남은 초)로 적힌 숫자를 바꾼다."""
    out, k = [], 0
    while (t := start + k / 6) < (until or 99) and (left := end_at(t) - t) > 0:
        n = int(np.ceil(left))
        out.append(Look(round(t, 3), DOWN, 1 - left / total, number(t, n) if number else n))
        k += 1
    return out + [Look(round(out[-1].t + (i + 1) / 6, 3), UP) for i in range(6)]


READY_FIRST = [Look(-1 + k / 6, UP) for k in range(6)]


def test_hits_that_cut_the_cooldown_are_followed():
    """맞히면 3초 줄어드는 특전. 줄기 전에는 화면처럼 긴 시간을, 줄어든 뒤에는 짧은 시간을 말해야 한다."""
    (u,) = find_uses(READY_FIRST + cooling(8, lambda t: 8.0 if t < 2 else 5.0))
    assert u.cooldown == pytest.approx(8, abs=0.3) and u.back == pytest.approx(5, abs=0.3)
    r = AnalysisResult(video=info(), rosters=[Roster(start=0, end=40)], skills=[SkillUse(t=u.t + 1, slot=0, hero="genji", skill="genji__2", back=u.back + 1, cooldown=u.cooldown, moves=[(a + 1, b + 1) for a, b in u.moves])])
    wait = [SkillBook(r).at(t + 1, 0, "genji")[0].wait for t in (1, 3)]
    assert wait == [pytest.approx(7, abs=0.4), pytest.approx(2, abs=0.4)]


def test_cooldown_that_runs_faster_keeps_its_real_length():
    """여우길 위에서는 대기시간이 두 배쯤 빨리 돈다."""
    (u,) = find_uses(READY_FIRST + cooling(10, lambda t: 10 - min(max(t - 2, 0), 3)))
    assert u.cooldown == pytest.approx(10, abs=0.4) and u.back == pytest.approx(7, abs=0.3)
    assert u.moves[0][1] == pytest.approx(10, abs=0.4) and u.moves[-1][1] == pytest.approx(7, abs=0.7)


def test_plain_cooldown_has_no_moves():
    (u,) = find_uses(READY_FIRST + cooling(8, lambda t: 8.0))
    assert u.moves == () and u.cooldown == pytest.approx(8, abs=0.3)


def test_misread_number_is_not_a_second_use():
    (u,) = find_uses(READY_FIRST + cooling(14, lambda t: 14.0, number=lambda t, n: {9: 23, 8: 20}.get(n, n)))
    assert u.back == pytest.approx(14, abs=0.4)


def test_slow_motion_is_not_a_second_use():
    """라운드가 끝나면 화면이 느려져 남은 초가 천천히 준다."""
    assert len(find_uses(READY_FIRST + cooling(12, lambda t: 12 + max(t - 4, 0) * 0.7, until=14))) == 1


def test_real_second_use_is_still_found():
    looks = READY_FIRST + cooling(6, lambda t: 6.0)[:-6]
    assert len(find_uses(looks + cooling(6, lambda t: 12.0, start=6.0))) == 2


def test_infuse_charge_that_comes_back_early():
    """독트린의 수혈: 준 피해만큼 주입의 충전이 빨라진다."""
    from dataclasses import replace
    on = cooling(9, lambda t: 9.0 if t < 3 else 6.0)
    looks = [replace(x, charges=1) for x in READY_FIRST] + [replace(x, charges=0 if x.state is DOWN else 1) for x in on]
    (u,) = find_uses(looks)
    assert u.left == 0 and u.gains[0] == pytest.approx(6, abs=0.4)
    assert u.moves[0][1] == pytest.approx(9, abs=0.4) and u.moves[-1][1] == pytest.approx(6, abs=0.4)


def test_second_use_is_found_after_a_blind_spell():
    """쓸 수 있던 순간과 쓴 뒤의 첫 숫자들을 못 읽어도, 차오른 높이가 낮아졌으면 다시 쓴 것이다."""
    from dataclasses import replace
    again = [replace(x, number=None) if x.t < 10.3 and x.state is DOWN else x for x in cooling(4, lambda t: 13.0, start=9.0)]
    uses = find_uses(READY_FIRST + cooling(4, lambda t: 4.0)[:-6] + again)
    assert len(uses) == 2 and uses[1].back == pytest.approx(13, abs=0.3) and uses[1].cooldown == pytest.approx(4, abs=0.3)


def test_skill_that_was_never_used_is_still_shown():
    """시메트라의 감시 포탑처럼 한 번도 쓰지 않은 스킬도 칸에 보였으면 충전 횟수와 함께 나온다."""
    looks = [[Look(float(t), UP, charges=3) for t in range(20)], [Look(float(t), UP) for t in range(20)]]
    cols = find_layout([(float(t), x, 7, None) for t in range(20) for x in (63, 141)])
    found = [(float(t), x, 7, k) for t in range(20) for x, k in ((63, "symmetra__1"), (141, "symmetra__2"))] + [(5.0, 141, 7, "symmetra__3")]
    assert seen_skills("symmetra", cols, looks, found) == {"symmetra__1": 3, "symmetra__2": None}
    fake = [(float(t), 63, 7, "reaper__p3") for t in range(20)]
    assert seen_skills("reaper", cols, looks, fake) == {}  # 그림이 없는 긴박한 방아쇠가 특전과 닮아 보인 것이다
    r = AnalysisResult(video=info(), rosters=[Roster(start=0, end=40)], skills=[SkillUse(t=20, slot=0, hero="symmetra", skill="symmetra__2", name="순간이동기", cooldown=12)],
                       kits=[KitSkill(hero="symmetra", skill="symmetra__1", name="감시 포탑", charges=3), KitSkill(hero="symmetra", skill="symmetra__2", name="순간이동기")])
    assert [(x.name, x.phase, x.charges) for x in SkillBook(r).at(25, 0, "symmetra")] == [("감시 포탑", READY, 3), ("순간이동기", WAIT, None)]


def test_used_again_the_moment_it_is_back():
    """방벽처럼 돌아오자마자 다시 쓰면 준비된 모습이 안 보인다. 한 번 쓴 것으로 합치면 켜 둔 시간까지 틀린다."""
    a, b = find_uses(play((UP, 3), (DOWN, 10, 10), (ON, 1), (DOWN, 10, 10), (UP, 2)))
    assert (a.t, a.until, a.back) == (pytest.approx(3, abs=0.2), None, pytest.approx(13, abs=0.3))
    assert (b.t, b.until, b.back) == (pytest.approx(13, abs=0.2), pytest.approx(14, abs=0.2), pytest.approx(24, abs=0.3))


def test_flash_at_the_end_of_a_cooldown_is_not_a_use():
    (u,) = find_uses(play((UP, 3), (DOWN, 10, 10), (ON, 0.5), (UP, 3)))
    assert u.until is None and u.back == pytest.approx(13, abs=0.3) and u.cooldown == pytest.approx(10, abs=0.3)


def test_use_hidden_by_an_effect_is_worked_out_from_the_number():
    (u,) = find_uses(play((UP, 3), (None, 3.5), (DOWN, 7, 7, 10), (UP, 2)))
    assert u.t == pytest.approx(3, abs=0.3) and u.back == pytest.approx(13.5, abs=0.4) and u.cooldown == pytest.approx(10, abs=0.4)


def test_bright_scenery_during_a_cooldown_is_not_ready():
    (u,) = find_uses(play((UP, 3), (DOWN, 5, 14, 14), (UP, 0.7), (DOWN, 8.3, 8.3, 14), (UP, 2)))
    assert u.t == pytest.approx(3, abs=0.2) and u.back == pytest.approx(17, abs=0.4)


def test_use_that_looks_ready_for_a_moment_stays_one():
    (u,) = find_uses(play((UP, 3), (ON, 1), (UP, 0.4), (ON, 1), (DOWN, 10, 10), (UP, 2)))
    assert u.t == pytest.approx(3, abs=0.2) and u.until == pytest.approx(5.4, abs=0.3) and u.back == pytest.approx(15.4, abs=0.4)


def test_charges_filled_out_of_sight_are_counted():
    looks = [Look(k / 6, UP, None, 0, c) for k, c in enumerate([2] * 6 + [1] * 6)] + [Look(30 + k / 6, UP, None, 0, 2) for k in range(6)]
    (u,) = find_uses(looks)
    assert u.left == 1 and u.gains == (30.0,)


def log(t, skill="reaper__1", **use) -> SkillLog:
    return SkillLog("reaper", skill, 0, Use(t, **use))


def test_aiming_without_casting_is_not_a_use():
    real = [log(20.0 * k, until=20.0 * k + 1, back=20.0 * k + 11, cooldown=10.0) for k in range(5)]
    shield = [log(5.0 * k, "brigitte__3", until=5.0 * k + 1, back=5.0 * k + 1) for k in range(6)]
    assert drop_cancelled([*real, log(15.0, until=16.0, back=16.0), *shield]) == [*real, *shield]


def test_one_absurd_cooldown_is_dropped():
    logs = [log(20.0 * k, back=20.0 * k + 10, cooldown=10.0) for k in range(5)] + [log(200.0, back=242.0, cooldown=42.0)]
    drop_odd(logs)
    assert logs[-1].use.cooldown is None and logs[-1].use.back == 210.0 and logs[0].use.cooldown == 10.0


def test_same_hero_after_a_short_gap_is_one_stay():
    found = [(float(t), 63, 0, "winston__1") for t in range(40)] + [(20.4, x, 0, "mauga__1") for x in range(3)]
    found += [(float(t), 63, 0, "mauga__1") for t in range(60, 80)] + [(float(t), 63, 0, "mauga__1") for t in range(120, 140)]
    assert [h for *_, h in hero_spans(sorted(found), 140.0)] == ["winston", "mauga", "mauga"]


def test_tile_that_only_blinked_is_not_a_use():
    blink = [Look(3 + k / 6, None, None, None) for k in range(4)]
    assert find_uses(play((UP, 3)) + blink + [Look(3.7 + k / 6, UP, None, 0) for k in range(3)] + [Look(4.2 + k / 6, None, None, 0) for k in range(30)]) == []


def test_skill_that_ran_fast_from_start_to_end():
    """여우길 위에서 처음부터 끝까지 돌면 절반으로 잰다. 원래 시간과 실제로 돌아온 때를 둘 다 안다."""
    logs = [log(20.0 * k, back=20.0 * k + 10, cooldown=10.0) for k in range(8)] + [log(200.0, back=205.0, cooldown=5.0)]
    drop_odd(logs)
    u = logs[-1].use
    assert (u.cooldown, u.back, u.moves) == (10.0, 205.0, ((200.0, 210.0), (200.5, 205.0)))
    # 특전으로 늘 짧아진 것은 여러 번 나온다
    logs = [log(20.0 * k, back=20.0 * k + 10, cooldown=10.0) for k in range(8)] + [log(200.0 + 20 * k, back=207.0 + 20 * k, cooldown=7.0) for k in range(4)]
    drop_odd(logs)
    assert [x.use.cooldown for x in logs[-4:]] == [7.0] * 4


def test_use_seen_in_two_tiles_is_one():
    a, b, c = log(10.0, cooldown=4.0), log(10.6, cooldown=4.0), log(20.0, cooldown=4.0)
    b.column = 1
    assert drop_doubles([b, c, a]) == [a, c]
    # 옆 칸에서 아직 대기 중일 때 번쩍인 것
    d, e = log(30.0, back=42.0, cooldown=12.0), log(34.0)
    e.column = 1
    assert drop_doubles([d, e]) == [d]


def test_flash_during_a_cooldown_is_not_a_use():
    """대기 중에 번쩍여 쓸 수 있는 것처럼 보였다. 숫자는 그대로 이어서 줄어든다."""
    looks = play((UP, 5), (DOWN, 12, 12), (UP, 5))
    for i, x in enumerate(looks):
        if 9.0 <= x.t < 9.3:
            looks[i] = Look(x.t, UP, None, 0)
    uses = find_uses(looks)
    assert len(uses) == 1 and uses[0].cooldown is not None and abs(uses[0].back - 17.0) < 0.6


def test_return_is_when_the_number_runs_out():
    """다 돌자마자 또 써서 쓸 수 있던 모습이 거의 안 남았다. 다시 쓴 때가 아니라 숫자가 사라진 때에 돌아온 것이다."""
    looks = play((UP, 4), (DOWN, 10, 10), (None, 1), (DOWN, 10, 10), (UP, 3))
    for i, x in enumerate(looks):
        if 14.0 <= x.t < 15.0:
            looks[i] = Look(x.t, ON if x.t > 14.7 else None, 1.0 if x.t > 14.7 else None, 0)
    a, b = find_uses(looks)
    assert a.back == pytest.approx(14.0, abs=0.2) and b.t == pytest.approx(14.8, abs=0.3)


def test_running_fast_on_the_way_follows_every_number():
    """여우길 위에서 두 배로 돈다. 남은 초가 늘 화면의 숫자와 같아야 한다."""
    looks = play((UP, 4), (DOWN, 14, 14), (UP, 3))
    fast = []
    for x in looks:
        if x.t < 4:
            fast.append(x)
            continue
        gone = x.t - 4
        left = 14 - (gone if gone < 2 else 2 + 2 * (gone - 2))
        fast.append(Look(x.t, DOWN if left > 0 else UP, 1 - left / 14 if left > 0 else None, int(np.ceil(left)) if left > 0 else 0))
    (u,) = find_uses(fast)
    assert u.back == pytest.approx(12.0, abs=0.2) and u.moves
    r = AnalysisResult(video=info(), rosters=[Roster(start=0, end=40)], skills=[SkillUse(t=u.t, slot=0, hero="kiriko", skill="kiriko__3", back=u.back, cooldown=u.cooldown, moves=list(u.moves))])
    book = SkillBook(r)
    for x in fast:
        if x.number and x.t > 4.5:
            assert abs(book.at(x.t, 0, "kiriko")[0].wait - (x.number - 0.5)) <= 1.0


def test_short_skill_pressed_again_and_again():
    """윈스턴이 궁극기를 켜면 점프 팩이 바로 차고 2초마다 돌아온다. 쓸 수 있는 모습은 한 번만 보인다."""
    looks = play((UP, 3), (DOWN, 1.5, 5), (ON, 0.17), (UP, 0.17), (None, 0.34), (DOWN, 2, 2), (ON, 0.17), (UP, 0.17), (None, 0.34), (DOWN, 2, 2), (UP, 3))
    assert len(find_uses(looks)) == 3


def test_one_digit_misread_does_not_end_the_cooldown_early():
    looks = play((UP, 3), (DOWN, 10, 10), (UP, 3))
    k = next(i for i, x in enumerate(looks) if x.number == 8)
    looks[k - 2] = Look(looks[k - 2].t, DOWN, looks[k - 2].fill, 8)
    looks[k - 1] = Look(looks[k - 1].t, None, None, None)
    (u,) = find_uses(looks)
    assert u.back == pytest.approx(13.0, abs=0.15) and not u.moves


def test_hidden_press_of_a_short_skill_uses_what_other_presses_told():
    """부스터로 나는 동안 칸이 가려져 누른 순간을 못 봤다. 숫자를 몇 번 못 읽었어도 평소 4초인 것을 안다."""
    looks = play(*[(UP, 3), (DOWN, 4, 4)] * 4, (UP, 3), (None, 2.5), (DOWN, 4, 4), (UP, 3))
    for i, x in enumerate(looks):
        if x.t < 28 and x.fill is not None and i % 2:
            looks[i] = Look(x.t, DOWN, x.fill, (x.number or 0) + 9)
        if x.t > 33.4 and x.state is DOWN and i % 3:
            looks[i] = Look(x.t, None, None, x.number)
    assert len(find_uses(looks)) == 5


def test_white_floor_behind_a_cooling_tile():
    """흰 바닥이 비쳐 쓸 수 있는 칸처럼 보여도 적힌 숫자가 뒤의 카운트다운과 이어지면 대기 중이다. 그림을 숫자로 잘못 본 것은 버린다."""
    looks = play((UP, 3), (DOWN, 5, 5), (UP, 3))
    looks = [Look(x.t, UP, None, x.number) if 3.1 < x.t < 4.2 else Look(x.t, UP, None, 1) if x.t < 1.5 or x.t > 9.5 else x for x in looks]
    seen = unmask(looks)
    assert all(x.number == 0 for x in seen if x.t < 1.5 or x.t > 9.5)
    (u,) = find_uses(seen)
    assert u.t == pytest.approx(3.0, abs=0.35) and u.back == pytest.approx(8.0, abs=0.2)


def test_press_wiped_by_the_ultimate_is_kept():
    """방패를 밀치자마자 궁극기를 켜서 대기시간이 바로 사라졌다. 잠깐 켜진 칸이 쓴 흔적의 전부다."""
    bash = play((UP, 2), (ON, 0.34), (TileState.BLOCKED, 0.5), (UP, 2))
    other = play((UP, 2.34), (TileState.BLOCKED, 0.5), (UP, 2))[: len(bash)]
    bash = [Look(x.t, x.state, x.fill, 0, None) for x in bash]
    other = [Look(x.t, x.state, x.fill, 0, None) for x in other]
    uses = [[], []]
    cut_by_ult([bash, other], uses)
    assert [len(u) for u in uses] == [1, 0] and uses[0][0].t == pytest.approx(2.0, abs=0.2)
    # 대기가 막 끝나 번쩍인 것은 쓴 것이 아니다
    done = [Look(x.t, DOWN if x.t < 2 else x.state, x.fill, 1 if x.t < 2 else 0, None) for x in bash]
    uses = [[], []]
    cut_by_ult([done, other], uses)
    assert uses == [[], []]


def test_booster_waits_only_after_it_ends():
    """부스터는 끝나야 대기시간이 돈다. 끝난 때를 못 봤어도 돌아온 때에서 거꾸로 안다. 가시벽은 켜져 있는 동안에도 돈다."""
    x = SkillLog("dva", "dva__2", 1, Use(10.0, back=16.0, cooldown=4.0))
    mark_ends([x])
    assert x.use.until == 12.0

    def now(at, **use):
        r = AnalysisResult(video=info(), rosters=[Roster(start=0, end=40)], skills=[SkillUse(slot=0, **use)])
        return SkillBook(r).at(at, 0, use["hero"])[0]

    booster = {"t": 10.0, "hero": "dva", "skill": "dva__2", "until": 12.0, "cooldown": 4.0}
    wall = {"t": 10.0, "hero": "hazard", "skill": "hazard__3", "until": 14.0, "cooldown": 12.0}
    assert now(11, **booster).phase == "on" and now(14, **booster).wait == pytest.approx(2.0)
    assert now(12, **wall).phase == "on" and now(15, **wall).wait == pytest.approx(7.2)


def test_fully_lit_tile_is_read():
    """칸 전체가 켜졌을 때 맨 아랫줄만 보고 버리면 안 된다."""
    bar = np.full((134, 200, 3), 30, np.uint8)
    y = hud.ABOVE + hud.DROP
    bar[y : y + hud.H - 2, 60 : 60 + hud.W] = (255, 160, 60)
    assert hud.read_cell(bar, 60).state is TileState.ACTIVE


def test_short_wait_during_the_ultimate_is_not_a_fast_one():
    """여우길에서는 5부터 두 배로 세고, 윈스턴의 궁극기 중에는 2부터 제 속도로 센다."""
    def logs(shown):
        out = [SkillLog("winston", "winston__1", 0, Use(20.0 * k, back=20.0 * k + 5, cooldown=5.0)) for k in range(8)]
        return [*out, SkillLog("winston", "winston__1", 0, Use(300.0, back=302.0, cooldown=2.0, shown=shown))]
    a, b = logs(2), logs(4)
    drop_odd(a), drop_odd(b)
    assert (a[-1].use.cooldown, a[-1].use.moves) == (2.0, ()) and b[-1].use.cooldown == 5.0 and b[-1].use.moves

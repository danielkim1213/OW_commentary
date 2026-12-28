"""적 스킬 어림: 상식에 맞게 움직이는지, 소리를 믿을 만큼만 믿는지."""

import time

import numpy as np
import pytest

from owc_core.known import known_to
from owc_core.schema import Event, EventType, Heard, SkillUse
from owc_core.skillguess import SkillHabit, SkillModel, grid, learn, lessons, spells

from test_known import match

WALL = "sojourn__1"
SHARP = (3.0, 0.7, 3.5)
"""거의 늘 들리는 스킬."""
DEAF = (-6.0, 0.0, 2.0)
"""소리로는 거의 알 수 없는 스킬."""


def model(ear=SHARP, cooldown=10.0, fight=0.1, calm=0.05, usual=0.5, skill=WALL):
    return SkillModel({skill: SkillHabit("벽", cooldown, fight, calm, usual, ear)})


def heard(*at, p=0.95, enemy=None, skill=WALL):
    return [Heard(t=t, skill=skill, other=p, enemy=p if enemy is None else enemy) for t in at]


def ready(r, t, m=None, h=(), me=0, slot=6, hero="sojourn"):
    got = (m or model()).follow(known_to(r, me), h).at(t, slot, hero)
    return got[0].ready if got else None


def test_heard_skill_goes_down_and_comes_back():
    r, h = match(), heard(30)
    assert ready(r, 29, h=h) > 0.6
    assert ready(r, 31, h=h) < 0.1 and ready(r, 39, h=h) < 0.2
    assert ready(r, 41, h=h) > 0.8


def test_says_when_it_was_heard():
    w = model().follow(known_to(match(), 0), heard(30))
    assert w.at(29, 6, "sojourn")[0].heard is None and w.at(41, 6, "sojourn")[0].heard is None
    assert w.at(35, 6, "sojourn")[0].heard == pytest.approx(30, abs=0.3)


def test_silence_means_little_when_the_skill_is_hard_to_hear():
    r = match()
    assert ready(r, 100, model(DEAF)) < ready(r, 100, model(SHARP)) - 0.2


def test_faint_sound_moves_it_only_a_little():
    r = match()
    a, b, c = ready(r, 31), ready(r, 31, h=heard(30, p=0.1)), ready(r, 31, h=heard(30))
    assert c < b < a and b > 0.35


def test_my_own_sound_is_not_theirs():
    named = [SkillUse(t=30, slot=0, hero="sojourn", skill=WALL, name="벽")]
    assert ready(match(skills=named), 31, h=heard(30.2)) == ready(match(skills=named), 31)
    unnamed = match(skills=[SkillUse(t=30, slot=0, tile=1)])
    assert ready(unnamed, 31, h=heard(30.2)) < 0.1  # 내 영웅의 소리가 아니다
    for f in unnamed.frames:
        f.slots[0].hero = "sojourn"
    assert ready(unnamed, 31, h=heard(30.2)) > 0.5


def test_same_hero_on_our_team_needs_the_enemy_voice():
    r = match()
    for f in r.frames:
        f.slots[2].hero = "sojourn"
    assert ready(r, 31, h=heard(30, enemy=0.01)) > 0.5 and ready(r, 31, h=heard(30, enemy=0.95)) < 0.1


def test_death_and_new_round_bring_everything_back():
    dead = match(events=[Event(id="d", t=32, type=EventType.DEATH, slot=6, data={"killer": 1})])
    assert ready(dead, 31, h=heard(30)) < 0.1 and ready(dead, 42.5, h=heard(30)) > 0.95
    assert ready(match(zero_at=70), 70.6, h=heard(68)) > 0.9


def test_swapping_starts_fresh():
    r = match(enemy=lambda t, s: s.model_copy(update={"hero": "ana"}) if 31 < t < 34 and s.hero == "sojourn" else s)
    assert ready(r, 31, h=heard(30)) < 0.1 and ready(r, 33, h=heard(30), hero="ana") is None and ready(r, 34.2, h=heard(30)) > 0.9


def test_paused_talk_does_not_bring_it_back():
    r = match()
    for f in r.frames:
        f.paused = 32 <= f.t < 60
    assert ready(r, 61, h=heard(30)) < 0.2


def test_a_cut_forgets():
    r = match()
    next(f for f in r.frames if f.t == 35).jump = True
    assert ready(r, 35.1, h=heard(30)) == pytest.approx(0.5, abs=0.05)
    assert ready(r, 46, model(DEAF, fight=0.0, calm=0.0)) == pytest.approx(1, abs=0.05)


def test_unknown_skills_and_empty_results():
    r = match()
    assert model().follow(known_to(r, 0), ()).at(10, 7, "reaper") == []
    r.frames = []
    assert model().follow(known_to(r, 0), heard(3)).at(10, 6, "sojourn") == []


def test_nothing_hidden_changes_the_answer():
    secret = match(skills=[SkillUse(t=20, slot=6, hero="sojourn", skill=WALL, name="벽", cooldown=10)], enemy=lambda t, s: s.model_copy(update={"hp": 0.1, "ult": 3}))
    assert all(ready(secret, t) == ready(match(), t) for t in (5, 21, 50))


def test_learns_how_much_to_trust_the_ear(tmp_path):
    rng = np.random.default_rng(0)
    at = np.arange(12, 580, 14.0) + rng.random(41) * 3
    uses = [SkillUse(t=float(t), slot=s, hero=h, skill=f"{h}__1", name=h, cooldown=8.0, back=float(t) + 8) for t in at for s, h in ((6, "sojourn"), (7, "reaper"))]
    r = match(seconds=600, skills=uses)
    k = known_to(r, 0)
    noise = [Heard(t=float(t), skill=f"{h}__1", other=0.3, enemy=0.3) for t in rng.random(60) * 600 for h in ("sojourn", "reaper")]
    sounds = noise + heard(*map(float, at), p=0.7)  # 소전은 늘 들리고 리퍼는 한 번도 안 들린다
    kinds = spells(uses)
    assert kinds["reaper__1"][1] == pytest.approx(8)
    m = learn(lessons(k, grid(k), uses, sounds, kinds), kinds, pull=1.0)
    m.save(tmp_path / "m.json")
    m = SkillModel.load(tmp_path / "m.json")
    good, bad = m.habits["sojourn__1"], m.habits["reaper__1"]
    assert good.evidence(0.85) > 2
    assert good.evidence(-9) < bad.evidence(-9) - 0.5  # 늘 들리던 것이 안 들리면 안 쓴 것이고, 원래 안 들리는 것은 모른다


def test_broken_model_is_refused():
    with pytest.raises(ValueError):
        SkillModel({WALL: SkillHabit("벽", 0.0, 0.1, 0.1, 0.5, SHARP)})


def test_long_match_is_quick():
    r = match(seconds=1700)
    k = known_to(r, 0)
    t = time.perf_counter()
    SkillModel({f"{h}__{i}": SkillHabit("x", 12.0, 0.1, 0.05, 0.5, SHARP) for h in ("dva", "sojourn", "reaper", "moira", "lucio") for i in range(4)}).follow(k, heard(*range(5, 1600, 7)))
    assert time.perf_counter() - t < 4


def test_kill_feed_names_the_skill():
    """못 들었어도 그 스킬로 처치했다고 뜨면 방금 쓴 것이다."""
    def kill(skill):
        return match(events=[Event(id="e1", t=30, type=EventType.DEATH, slot=1, data={"killer": 6, "skill": skill})])
    m = model(DEAF)
    assert ready(kill(WALL), 31, m) < 0.15 < 0.3 < ready(kill("melee"), 31, m)
    assert ready(kill(WALL), 42, m) > 0.5
    seen = m.follow(known_to(kill(WALL), 0), ()).at(33, 6, "sojourn")[0].heard
    assert 27 <= seen <= 30.3

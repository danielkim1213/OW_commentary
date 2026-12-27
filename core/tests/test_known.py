"""1인칭 모델: 게임 안에서 알 수 없는 값이 새지 않는지, 적 궁극기 어림이 상식에 맞는지."""


import pytest

from owc_core.firstperson import FirstPerson
from owc_core.known import known_to
from owc_core.schema import (
    AnalysisResult, Event, EventType, FrameState, PerkPick, SkillUse, SlotState, StatusKind, StatusSpan, VideoInfo,
)
from owc_core.ultguess import SEEN, UltModel, learn, windows

HEROES = ("winston", "tracer", "genji", "ana", "kiriko", "dva", "sojourn", "reaper", "moira", "lucio")


def match(seconds=120, rate=0.8, zero_at=None, enemy=None, **event):
    """모두 초마다 rate%씩 차는 경기. zero_at에 새 라운드가 시작된다. enemy는 적의 칸을 고치는 함수."""
    frames = []
    for i in range(seconds * 2):
        t = i / 2
        ult = min(round((t if zero_at is None or t < zero_at else t - zero_at) * rate), 100)
        slots = [SlotState(hero=h, ult=ult, hp=1.0, hp_max=250, alive=True) for h in HEROES]
        if enemy:
            slots[5:] = [enemy(t, s) for s in slots[5:]]
        frames.append(FrameState(t=t, hud=True, slots=slots))
    info = VideoInfo(path="x.mp4", name="x", fingerprint="f" * 24, duration=seconds, width=1920, height=1080, fps=60)
    return AnalysisResult(video=info, frames=frames, **event)


def model(spread=0.25, pause=None):
    """우리 팀이 찬 만큼 적도 찼다고 보는 모델."""
    w = [0.0] * len(SEEN)
    w[SEEN.index("우리 팀의 충전")] = 10.0
    return UltModel({k: w for k in ("tank", "damage", "support")}, {}, spread, pause or {h: 0.0 for h in HEROES})


def ult_used(t, slot, n=1):
    return Event(id=f"u{n}", t=t, type=EventType.ULT_USED, slot=slot)


def hidden(t, s):
    """게임 안에서는 안 보이는 것만 바꾼 적."""
    return s.model_copy(update={"ult": round(7 * t) % 100, "ult_active": t % 9 < 3, "hp": 0.13, "hp_max": 700, "armor": 0.1, "over": 0.02})


def test_nothing_hidden_leaks():
    """적의 체력, 궁극기, 상태, 스킬, 특전, 부활을 아무리 바꿔도 1인칭의 답은 그대로여야 한다."""
    events = [ult_used(30, 6), Event(id="d", t=50, type=EventType.DEATH, slot=7, data={"killer": 1})]
    secret = dict(
        events=[*events, Event(id="r", t=57, type=EventType.RESPAWN, slot=7), Event(id="q", t=44, type=EventType.ULT_READY, slot=8), Event(id="b", t=45, type=EventType.BIG_DAMAGE, slot=9)],
        skills=[SkillUse(t=20, slot=6, hero="sojourn", skill="sojourn__1", name="x")], perks=[PerkPick(t=20, slot=6, hero="sojourn", perk="sojourn__p0")],
        statuses=[StatusSpan(start=20, end=22, slot=6, kind=StatusKind.STUN)],
    )
    a, b = match(events=events), match(enemy=hidden, **secret)
    assert known_to(a, 0) == known_to(b, 0)
    x, y = FirstPerson(a, 0, model()), FirstPerson(b, 0, model())
    assert all(x.at(t) == y.at(t) for t in range(0, 120, 7))


def test_own_team_is_known_from_either_side():
    r = match(enemy=hidden)
    assert known_to(r, 7).moments[10].allies[5].hp == 0.13 and set(known_to(r, 7).enemies) == set(range(5))
    assert set(known_to(r, 0).moments[10].allies) == set(range(5)) and known_to(r, 0).moments[10].enemies[6] == "sojourn"


def test_guess_follows_the_pace_and_restarts_after_use():
    f = FirstPerson(match(events=[ult_used(60, 6)]), 0, model())
    assert f.at(50).enemies[6].ult.value == pytest.approx(40, abs=2) and f.at(50).enemies[6].ult.since is None
    after = f.at(70).enemies[6].ult
    assert after.value == pytest.approx(8, abs=2) and after.since == 60 and after.ready < 0.01
    assert f.at(70).enemies[7].ult.value == pytest.approx(56, abs=2)


def test_new_round_empties_everyone():
    f = FirstPerson(match(zero_at=70), 0, model())
    assert f.at(69).enemies[6].ult.value > 50 and f.at(72).enemies[6].ult.value < 5


def test_enemy_does_not_charge_while_the_ultimate_runs():
    f = FirstPerson(match(events=[ult_used(60, 6)]), 0, model(pause={"sojourn": 10.0}))
    assert f.at(69).enemies[6].ult.value == 0 and f.at(80).enemies[6].ult.value == pytest.approx(8, abs=2)


def test_swapping_keeps_little():
    f = FirstPerson(match(enemy=lambda t, s: s.model_copy(update={"hero": "ana"}) if t > 60 and s.hero == "moira" else s), 0, model())
    assert f.at(62).enemies[8].ult.value == pytest.approx(16, abs=2)


def test_range_widens_and_readiness_rises():
    f = FirstPerson(match(seconds=200, rate=0.6), 0, model())
    a, b, c = (f.at(t).enemies[6].ult for t in (30, 120, 166))
    assert a.high - a.low < b.high - b.low and a.low <= a.value <= a.high
    assert a.ready < 0.01 < b.ready < c.ready and c.ready == pytest.approx(0.5, abs=0.1)


def test_death_is_known_but_respawn_is_not():
    f = FirstPerson(match(events=[Event(id="d", t=50, type=EventType.DEATH, slot=7, data={"killer": 1})]), 0)
    assert f.at(49).enemies[7].died is None and f.at(53).enemies[7].away and not f.at(65).enemies[7].away
    assert f.at(53).enemies[7].ult is None  # 모델이 없으면 어림하지 않는다


def test_model_learns_the_rate(tmp_path):
    r = match(seconds=110, rate=0.8)
    data = []
    for me in (0, 5):
        k = known_to(r, me)
        for e in k.enemies:
            data += windows(k, e, [f.slots[e].ult for f in r.frames])
    m = learn(data)
    m.save(tmp_path / "m.json")
    got = FirstPerson(r, 0, UltModel.load(tmp_path / "m.json")).at(100).enemies[6].ult.value
    assert got == pytest.approx(80, abs=6)


def test_broken_model_is_refused():
    with pytest.raises(ValueError):
        UltModel({"tank": [1.0]}, {}, 0.2)


def test_empty_result():
    r = match(seconds=1)
    r.frames = []
    assert FirstPerson(r, 0, model()).at(3) is None

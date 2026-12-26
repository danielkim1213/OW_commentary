"""60초짜리 가상 경기. 정답 상태를 그대로 알 수 있어 인식과 화면을 시험하는 기준으로 쓴다."""

from __future__ import annotations

from dataclasses import dataclass

from ..schema import SLOTS, CenterState, FrameState, Roster, SlotState, ViewKind, ViewSpan, slots_of, Side

DURATION = 60.0
NAMES = ["LANTERN", "도토리묵", "COPPER", "노을빛", "MAPLE", "BLUEBERRY", "소나무길", "TRIANGLE", "PEBBLE", "강아지풀"]
HEROES = ["reinhardt", "genji", "ashe", "ana", "lucio", "sigma", "winston", "sojourn", "kiriko", "baptiste"]
SWAPPED = {6: (12.0, "zarya")}
"""칸: (시각, 바꾼 영웅)"""
MAX_HP = {"reinhardt": 700, "genji": 250, "ashe": 250, "ana": 250, "lucio": 225, "sigma": 600, "winston": 625, "zarya": 550, "sojourn": 225, "kiriko": 225, "baptiste": 250}

POOLS = {"reinhardt": (300, 0), "sigma": (0, 250), "winston": (200, 0), "zarya": (0, 225)}
"""영웅의 (방어구, 보호막). 맞으면 보호막, 방어구, 기본 체력 순서로 깎인다."""


def pools_at(hero: str, hp: float) -> tuple[float, float]:
    """hp만큼 남았을 때 (방어구, 보호막)의 비율."""
    full = MAX_HP[hero]
    armor, shield = (x / full for x in POOLS.get(hero, (0, 0)))
    base = 1 - armor - shield
    return round(min(max(hp - base, 0), armor), 4), round(min(max(hp - base - armor, 0), shield), 4)


VIEWS = [
    (0.0, 4.0, ViewKind.NO_GAME, None),
    (4.0, 14.0, ViewKind.FIRST_PERSON, 2),
    (14.0, 16.0, ViewKind.FIRST_PERSON, 7),
    (16.0, 30.0, ViewKind.FIRST_PERSON, 5),
    (30.0, 34.0, ViewKind.THIRD_PERSON, 5),
    (34.0, 37.0, ViewKind.FREE, None),
    (37.0, 60.0, ViewKind.FIRST_PERSON, 0),
]
DEATHS = {8: [(21.0, 30.0)], 9: [(23.0, 32.0)], 1: [(24.0, 33.0)], 5: [(26.0, 35.0)], 3: [(48.0, 60.0)], 4: [(50.0, 60.0)], 0: [(53.0, 60.0)]}
KILLS = {
    8: dict(killer=0, assists=[4], crit=False), 9: dict(killer=2, crit=True), 1: dict(killer=6, crit=False, skill="melee", skill_name="근접 공격"),
    5: dict(killer=2, crit=False), 3: dict(killer=7, assists=[5, 9], crit=False), 4: dict(killer=7, crit=False), 0: dict(alone=True),
}
"""잡힌 칸마다 킬로그에 나온 것."""
HP = {
    0: [(17, 1), (20, 0.55), (25, 0.7), (30, 1), (45, 1), (49, 0.5), (53, 0.1)],
    1: [(18, 1), (22, 0.4), (24, 0.1), (33, 1)],
    2: [(6, 1), (8, 0.6), (11, 1)],
    3: [(45, 1), (48, 0.1)],
    4: [(46, 1), (50, 0.15)],
    5: [(18, 1), (22, 0.6), (26, 0.1), (35, 1), (46, 1), (50, 0.7), (56, 0.9)],
    6: [(19, 1), (24, 0.5), (30, 1)],
    7: [(45, 1), (49, 0.45), (55, 1)],
    8: [(18, 1), (21, 0.1), (30, 1)],
    9: [(19, 1), (23, 0.1), (32, 1)],
}
ULT = {
    0: [(0, 88), (15, 100), (20, 100), (20.01, 0), (60, 45)],
    1: [(0, 30), (60, 70)],
    2: [(0, 5), (60, 62)],
    3: [(0, 70), (44, 100), (60, 100)],
    4: [(0, 12), (60, 55)],
    5: [(0, 60), (44, 100), (47, 100), (47.01, 0), (60, 11)],
    6: [(0, 41), (12, 52), (12.01, 10), (60, 57)],
    7: [(0, 3), (60, 49)],
    8: [(0, 92), (18, 100), (46, 100), (46.01, 0), (60, 14)],
    9: [(0, 22), (60, 71)],
}
CLOCK0 = 300.0


@dataclass(frozen=True)
class Moment:
    """한 시점의 정답. 화면에 그릴 때 쓰는 값까지 담는다."""

    state: FrameState
    view: ViewKind
    names: list[str]


def _lerp(keys: list[tuple[float, float]], t: float) -> float:
    if t <= keys[0][0]:
        return float(keys[0][1])
    for (a, x), (b, y) in zip(keys, keys[1:]):
        if t <= b:
            return float(x + (y - x) * (t - a) / (b - a))
    return float(keys[-1][1])


def hero_at(slot: int, t: float) -> str:
    when, new = SWAPPED.get(slot, (1e9, ""))
    return new if t >= when else HEROES[slot]


def moment(t: float) -> Moment:
    view, pov = next(((k, p) for a, b, k, p in VIEWS if a <= t < b), (VIEWS[-1][2], VIEWS[-1][3]))
    if view is ViewKind.NO_GAME:
        return Moment(FrameState(t=t, hud=False), view, NAMES)
    slots = []
    for s in range(SLOTS):
        hero = hero_at(s, t)
        dead = any(a <= t < b for a, b in DEATHS.get(s, []))
        hp = 0.0 if dead else round(_lerp(HP[s], t), 4)
        armor, shield = pools_at(hero, hp)
        slots.append(
            SlotState(
                hero=hero, ult=int(_lerp(ULT[s], t)), hp=hp, hp_max=MAX_HP[hero], armor=armor, shield=shield, alive=not dead,
            )
        )
    left, right = (sum(slots[i].alive for i in slots_of(x)) for x in (Side.LEFT, Side.RIGHT))
    center = CenterState(
        objective="화물을 호위하십시오" if t < 40 else "화물을 저지하십시오", clock_right=CLOCK0 - t, clock_left=0.0,
        progress_left="0.00미터", progress_right=f"{10 + t * 0.8:.2f}미터",
    )
    return Moment(FrameState(t=t, hud=True, slots=slots, pov=pov, alive_left=left, alive_right=right, center=center), view, NAMES)


def views(end: float = DURATION) -> list[ViewSpan]:
    return [ViewSpan(start=a, end=min(b, end), kind=k, pov=p) for a, b, k, p in VIEWS if a < end]


def roster(end: float = DURATION) -> Roster:
    return Roster(start=0.0, end=end, names=list(NAMES))

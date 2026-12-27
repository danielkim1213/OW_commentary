"""1인칭 모델의 바탕: 한 선수가 게임 안에서 알 수 있었던 것만 남긴다.

관전 화면에는 적의 체력, 궁극기 %, 상태이상까지 다 나오지만 게임 안에서는 안 보인다. 그 값으로 조언하면 "알 수 없었던 일"을 탓하게 된다.
그래서 추정과 코칭은 분석 결과(AnalysisResult)를 직접 보지 않고, 여기서 걸러 낸 Known만 본다. 새는 곳이 없는지는 test_known이 지킨다.

알 수 있다고 본 것
- 우리 팀: 영웅, 체력, 궁극기 %, 생사 (화면의 팀 초상화)
- 적: 영웅 (점수판), 죽은 때와 잡은 사람 (킬로그), 궁극기를 쓴 때 (모두에게 들리는 음성)
- 내 스킬과 특전, 거점 상황
모른다고 본 것
- 적의 체력, 궁극기 %, 상태이상, 스킬 대기시간, 특전, 되살아난 때
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field

from .schema import SLOTS, AnalysisResult, CenterState, EventType, PerkPick, Side, SkillUse, side_of


@dataclass(frozen=True)
class Ally:
    hero: str | None
    hp: float | None
    hp_max: int | None
    ult: int | None
    ult_active: bool
    alive: bool | None


@dataclass(frozen=True)
class Moment:
    t: float
    clock: float
    """멈춰 놓고 설명하는 동안을 뺀, 실제로 흐른 경기 시간(초)."""
    allies: dict[int, Ally]
    enemies: dict[int, str | None]
    """적의 칸마다 영웅. 점수판에서 본다."""
    center: CenterState | None = None
    broken: bool = False
    """영상이 끊겼거나 다음 경기로 넘어갔다. 앞의 일을 이어서 셈하면 안 된다."""


@dataclass(frozen=True)
class Kill:
    t: float
    victim: int
    killer: int | None = None
    assists: tuple[int, ...] = ()
    skill: str | None = None


@dataclass(frozen=True)
class Known:
    me: int
    moments: list[Moment] = field(default_factory=list)
    kills: list[Kill] = field(default_factory=list)
    ults: list[tuple[float, int]] = field(default_factory=list)
    """(때, 칸). 양 팀이 궁극기를 쓴 때."""
    skills: list[SkillUse] = field(default_factory=list)
    """내가 쓴 스킬."""
    perks: list[PerkPick] = field(default_factory=list)

    @property
    def side(self) -> Side:
        return side_of(self.me)

    @property
    def enemies(self) -> list[int]:
        return [i for i in range(SLOTS) if side_of(i) is not self.side]

    def moment_at(self, t: float) -> Moment | None:
        i = bisect_right(self.moments, t, key=lambda m: m.t) - 1
        return self.moments[i] if i >= 0 else None


def known_to(r: AnalysisResult, me: int) -> Known:
    """me 칸의 선수가 알 수 있었던 것."""
    side = side_of(me)
    starts, pauses = sorted(x.start for x in r.rosters)[1:], list(r.pauses())
    moments, before, cut = [], None, False
    for f in r.frames:
        cut = cut or f.jump
        if not f.hud or not f.slots or f.paused:
            continue  # 건너뛴 화면에서 끊겼으면 다음 화면에 그 표시를 남긴다
        broken = cut or before is not None and any(before < s <= f.t for s in starts)
        moments.append(Moment(
            f.t, f.t - sum(min(f.t, b) - a for a, b in pauses if a < f.t),
            {i: Ally(s.hero, s.hp, s.hp_max, s.ult, s.ult_active, s.alive) for i, s in enumerate(f.slots) if side_of(i) is side},
            {i: s.hero for i, s in enumerate(f.slots) if side_of(i) is not side},
            f.center, broken,
        ))
        before, cut = f.t, False
    kills = [
        Kill(e.t, e.slot, e.data.get("killer"), tuple(e.data.get("assists", ())), e.data.get("skill"))
        for e in r.events if e.type is EventType.DEATH and e.slot is not None
    ]
    return Known(
        me, moments, kills, [(e.t, e.slot) for e in r.events if e.type is EventType.ULT_USED and e.slot is not None],
        [u for u in r.skills if u.slot == me], [p for p in r.perks if p.slot == me],
    )

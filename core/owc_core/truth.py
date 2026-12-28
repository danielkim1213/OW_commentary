"""한 경기를 열 명의 시점으로 녹화한 영상들을 하나로 합친 정답지.

각자의 화면에서 읽은 스킬 칸과 특전은 추론이 아니라 화면에 적힌 값이다. 한 시점만 보고 추론한 결과를 채점하고 가르칠 때 쓴다.
완성된 프로그램은 이것 없이 돌아가야 한다.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path

from pydantic import Field

from .pov import PovLog
from .extra import extra
from .hud.status import sort_out
from .hud.text import FACING_GOALS
from .meters import CHARGED, with_numbers
from .schema import (
    SLOTS, AnalysisResult, Base, Event, EventType, HealthLine, KitSkill, PerkPick, Roster, SkillUse, ValueLine, VideoInfo, ViewKind, WeaponCharge, side_of,
    write_text_atomic,
)

ALIKE = 0.6


class HeroTime(Base):
    start: float
    end: float
    hero: str


class PerkRecord(Base):
    t: float
    """화면에서 처음 보인 때. 고른 때보다 조금 늦을 수 있다."""
    hero: str
    perk: str
    name: str | None = None
    major: bool = False
    until: float | None = None
    """경기나 공수가 바뀌어 초기화된 때. 끝까지 남았거나 모르면 None."""


class SkillRecord(Base):
    t: float
    hero: str
    skill: str
    name: str | None = None
    until: float | None = None
    """켜 두는 스킬이 꺼진 때."""
    back: float | None = None
    """다시 쓸 수 있게 된 때."""
    cooldown: float | None = None
    left: int | None = None
    """충전식이면 쓰고 난 뒤 남은 횟수."""
    gains: list[float] = Field(default_factory=list)
    """충전식이면 다음에 쓰기 전까지 횟수가 하나씩 늘어난 때."""
    moves: list[tuple[float, float]] = Field(default_factory=list)
    """맞히면 줄어드는 특전이나 여우길로 대기시간이 도중에 줄었으면 (그때부터, 끝나는 때)들."""


class PlayerTruth(Base):
    name: str
    video: str
    heroes: list[HeroTime] = Field(default_factory=list)
    perks: list[PerkRecord] = Field(default_factory=list)
    skills: list[SkillRecord] = Field(default_factory=list)
    health: HealthLine = Field(default_factory=HealthLine)
    """자기 화면에 적힌 체력."""
    charge: ValueLine = Field(default_factory=ValueLine)
    """자기 화면에 적힌 무기 충전량(소전의 레일건)."""

    def hero_at(self, t: float) -> str | None:
        return next((h.hero for h in self.heroes if h.start <= t < h.end), None)


class MatchTruth(Base):
    title: str
    rosters: list[Roster] = Field(default_factory=list)
    players: list[PlayerTruth] = Field(default_factory=list)
    kits: list[KitSkill] = Field(default_factory=list)
    """영웅마다 칸에 보인 스킬."""

    def slot(self, name: str, t: float) -> int | None:
        """그 시각에 이 선수가 있던 칸. 경기마다 진영이 바뀐다."""
        r = next((r for r in self.rosters if r.start <= t < r.end), None)
        return best_name(name, r.names) if r else None

    def player(self, slot: int, t: float) -> PlayerTruth | None:
        return next((p for p in self.players if self.slot(p.name, t) == slot), None)

    def save(self, path: Path) -> None:
        write_text_atomic(path, self.model_dump_json(indent=1, exclude_none=True))

    @classmethod
    def load(cls, path: Path) -> "MatchTruth":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def best_name(name: str, names: list[str | None]) -> int | None:
    """화면에서 읽은 이름은 한두 글자 틀릴 수 있다(VIOL2T가 VLOL2T). 가장 닮은 칸을 고른다."""
    score = [SequenceMatcher(None, name.lower(), (n or "").lower()).ratio() for n in names]
    i = max(range(len(score)), key=score.__getitem__, default=None)
    return i if i is not None and score[i] >= ALIKE else None


def skill_name(key: str, names: dict[str, str]) -> str | None:
    hero, _, n = key.rpartition("__")
    return extra()["names"].get(hero) if n == "x" else names.get(key)


def merge(title: str, logs: dict[str, tuple[str, PovLog]], analysis: AnalysisResult, names: dict[str, str]) -> MatchTruth:
    """logs는 선수 이름마다의 (영상 이름, 기록). names는 스킬과 특전의 한국어 이름표다. 모든 영상의 시각이 같아야 한다."""
    if len(logs) > SLOTS:
        raise ValueError(f"시점은 {SLOTS}개까지입니다: {len(logs)}개")
    out = MatchTruth(title=title, rosters=analysis.rosters)
    for who, (video, log) in logs.items():
        out.players.append(PlayerTruth(
            name=who, video=video,
            heroes=[HeroTime(start=a, end=b, hero=h) for a, b, h in log.heroes],
            perks=[PerkRecord(t=round(p.t, 2), hero=p.hero, perk=p.perk, name=names.get(p.perk), major=p.major, until=p.until) for p in log.perks],
            skills=[
                SkillRecord(t=s.use.t, hero=s.hero, skill=s.skill, name=skill_name(s.skill, names), until=s.use.until, back=s.use.back, cooldown=s.use.cooldown, left=s.use.left, gains=list(s.use.gains), moves=list(s.use.moves))
                for s in log.skills
            ],
        ))
    out.kits = kits_of([log for _, log in logs.values()], names)
    return out


def kits_of(logs: list[PovLog], names: dict[str, str]) -> list[KitSkill]:
    """여러 시점에서 본 스킬 칸을 합친다."""
    most: dict[tuple[str, str], int] = {}
    for log in logs:
        for hero, kit in log.kits.items():
            for k, n in kit.items():
                most[hero, k] = max(most.get((hero, k), 0), n or 0)
    return [KitSkill(hero=h, skill=k, name=skill_name(k, names), charges=n or None) for (h, k), n in sorted(most.items())]


EJECT = "dva__7"


def _exact(r: AnalysisResult, seats: list[tuple[float, float, dict[int, PlayerTruth]]]) -> None:
    """체력을 각자의 화면에 적힌 숫자로 바꾸고, 무기 충전량을 넣는다."""
    r.charges = []
    for a, b, who in seats:
        for i, p in who.items():
            if r.health and p.health.at:
                with_numbers(r.health, i, p.health, a, min(b, r.video.duration))
            for h in p.heroes:
                x, y = max(a, h.start), min(b, h.end)
                if h.hero in CHARGED and x < y and p.charge.at:
                    rows = [(x, p.charge.get(x)), *((t, v) for t, v in zip(p.charge.at, p.charge.value) if x < t < y), (y, None)]
                    r.charges.append(WeaponCharge(slot=i, hero=h.hero, name=CHARGED[h.hero], at=[t for t, _ in rows], value=[-1 if v is None else v for _, v in rows]))
    for f in r.frames:
        for i, s in enumerate(f.slots):
            hp, full, pools = (r.health.at(f.t, i), r.health.full(f.t, i), r.health.pools(f.t, i)) if r.health else (None, None, None)
            if f.hud and s.seen and s.alive and hp and full and pools:
                f.slots[i] = s.model_copy(update={"hp": hp, "hp_max": full, "armor": pools[0], "shield": pools[1], "over": pools[2]})


def _cut(a: float, b: float, at: list[float]) -> list[tuple[float, float]]:
    """경기가 바뀌면 같은 선수라도 칸이 달라지므로 구간을 나눈다."""
    marks = [a, *sorted(x for x in at if a < x < b), b]
    return list(zip(marks, marks[1:]))


def result_for(m: MatchTruth, base: AnalysisResult, who: str, info: VideoInfo) -> AnalysisResult:
    """정답지를 클라이언트가 여는 분석 결과로 바꾼다. who는 이 영상을 녹화한 시점의 선수다.

    상단 정보(base)는 열 영상이 모두 같으므로 하나만 분석해 함께 쓴다.
    """
    r = base.model_copy(deep=True)
    r.video, r.povs = info, len(m.players)
    for ro in r.rosters:
        ro.names = [(p.name if (p := m.player(i, ro.start)) else n) for i, n in enumerate(ro.names)]

    # 선수가 있던 칸은 경기마다만 바뀐다. 매번 이름을 견주지 않게 미리 찾아 둔다
    seats = [(ro.start, ro.end, {i: p for i in range(SLOTS) if (p := m.player(i, ro.start))}) for ro in m.rosters]

    def seat(t: float) -> dict[int, PlayerTruth]:
        return next((s for a, b, s in seats if a <= t < b), {})

    def slot(name: str, t: float) -> int | None:
        return next((i for i, p in seat(t).items() if p.name == name), None)

    def hero(t: float, i: int) -> str | None:
        p = seat(t).get(i)
        return p.hero_at(t) if p else None

    # 목표 문구는 녹화한 선수의 팀에 따라 '호위'와 '저지'로 갈린다. 상대 팀이면 뒤집는다
    recorder = next((p.name for p in m.players if p.video == base.video.name), who)

    def goal(t: float, text: str | None) -> str | None:
        a, b = slot(recorder, t), slot(who, t)
        return FACING_GOALS.get(text, text) if a is not None and b is not None and side_of(a) is not side_of(b) else text

    for f in r.frames:
        if f.center:
            f.center.objective = goal(f.t, f.center.objective)
        f.pov = slot(who, f.t) if f.hud else None
        for i, s in enumerate(f.slots):
            s.hero = hero(f.t, i) or s.hero
    r.views = [
        v.model_copy(update={"start": a, "end": b} | ({} if v.kind is ViewKind.NO_GAME else {"kind": ViewKind.FIRST_PERSON, "pov": slot(who, a)}))
        for v in r.views for a, b in _cut(v.start, v.end, [ro.start for ro in m.rosters])
    ]

    events = [e for e in r.events if e.type is not EventType.HERO_SWAP]
    for e in events:
        if "hero" in e.data and e.slot is not None:
            e.data["hero"] = hero(e.t, e.slot) or e.data["hero"]
        if e.type is EventType.OBJECTIVE:
            e.data |= {k: goal(e.t, e.data[k]) for k in ("before", "after") if k in e.data}
    for p in m.players:
        for a, b in zip(p.heroes, p.heroes[1:]):
            i = slot(p.name, b.start)
            if i is not None and a.hero != b.hero and slot(p.name, a.end - 0.1) == i:
                events.append(Event(id=f"h{p.name}{b.start:.1f}", t=b.start, type=EventType.HERO_SWAP, slot=i, side=side_of(i), data={"before": a.hero, "after": b.hero}))
    r.events = sorted(events, key=lambda e: e.t)

    _exact(r, seats)
    health = r.health.at if r.health else lambda _t, _i: None
    r.statuses, ejects = sort_out(r.statuses or [], hero, health, set(extra()["antiheal"]))
    skills = [SkillUse(t=x.start, slot=x.slot, hero="dva", skill=EJECT, name="비상탈출!") for x in ejects]
    r.perks = []
    for p in m.players:
        for x in p.skills:
            if (i := slot(p.name, x.t)) is not None:
                skills.append(SkillUse(slot=i, **x.model_dump()))
        for k in p.perks:
            if (i := slot(p.name, k.t)) is not None:
                r.perks.append(PerkPick(slot=i, **k.model_dump()))
    r.skills = sorted(skills, key=lambda u: (u.t, u.slot))
    r.perks.sort(key=lambda k: k.t)
    r.kits = m.kits
    r.notes = [f"{r.povs}명의 시점을 합쳐 만든 결과입니다. 영웅, 스킬, 특전, 체력은 각자의 화면에서 읽은 값입니다", *r.notes]
    return r

"""어느 시각에 누구의 어떤 스킬이 돌고 있는지 답한다. 스킬 화면이 재생 중에 계속 묻기 때문에 미리 나눠 둔다."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from .extra import wait_begins
from .schema import AnalysisResult, PerkPick, SkillUse

READY, ON, DOWN, UNKNOWN = "ready", "on", "down", "unknown"
LATE = 1.0
"""재 둔 대기시간보다 이만큼 넘게 늦게 돌아왔다고 적혔으면 칸이 멈춰 있던 것이다(초)."""
UNLISTED = {"dva__7"}
"""스스로 고를 수 없는 것(비상탈출). 최근에 쓴 스킬에만 나온다."""


@dataclass(frozen=True)
class SkillNow:
    skill: str
    name: str
    phase: str
    """ready: 쓸 수 있음, on: 켜져 있음, down: 대기 중, unknown: 다시 쓸 수 있는 때를 모름."""
    wait: float = 0.0
    """대기 중이면 남은 초."""
    total: float | None = None
    charges: int | None = None
    ago: float | None = None
    """마지막으로 쓴 지 지난 시간."""


def _end(u: SkillUse, t: float, back: float) -> float:
    """이 순간 화면에 적힌 대로라면 끝나는 때. 나중에 맞혀서 줄어들 것은 아직 모르는 일이다."""
    i = bisect_right([a for a, _ in u.moves], t) - 1
    return max(u.moves[max(i, 0)][1], back) if u.moves and i < len(u.moves) - 1 else back


class SkillBook:
    def __init__(self, r: AnalysisResult):
        self.r = r
        self.uses = sorted((u for u in r.skills if u.hero and u.skill), key=lambda u: u.t)
        self._times = [u.t for u in self.uses]
        self._starts = [x.start for x in r.rosters]
        self._by: dict[tuple[int, int, str], list[SkillUse]] = defaultdict(list)
        self._kit: dict[str, dict[str, str]] = defaultdict(dict)
        self._most: dict[str, int] = {}
        cd: dict[str, list[float]] = defaultdict(list)
        for u in self.uses:
            self._by[self._game(u.t), u.slot, u.skill].append(u)
            if u.skill not in UNLISTED:
                self._kit[u.hero][u.skill] = u.name or u.skill
            if u.cooldown:
                cd[u.skill].append(u.cooldown)
            if u.left is not None:
                self._most[u.skill] = max(self._most.get(u.skill, 0), u.left + 1)
        for x in r.kits:
            self._kit[x.hero].setdefault(x.skill, x.name or x.skill)
            if x.charges:
                self._most[x.skill] = max(self._most.get(x.skill, 0), x.charges)
        self._usual = {k: median(v) for k, v in cd.items()}

    def __bool__(self) -> bool:
        return bool(self.uses)

    def _game(self, t: float) -> int:
        return bisect_right(self._starts, t) - 1

    def kit(self, hero: str | None) -> list[str]:
        """이 영상에서 쓴 스킬과, 쓰지 않았어도 칸에 보인 스킬들."""
        return sorted(self._kit.get(hero or "", {}))

    def at(self, t: float, slot: int, hero: str | None) -> list[SkillNow]:
        # 특전이 주는 스킬은 그 특전을 고른 뒤에만 있다
        have = {p.perk for p in self.perks(t, slot, hero)}
        return [self._now(k, t, slot, hero) for k in self.kit(hero) if k in have or not k.rpartition("__")[2].startswith("p")]

    def _now(self, skill: str, t: float, slot: int, hero: str) -> SkillNow:
        name, most = self._kit[hero][skill], self._most.get(skill)
        past = self._by.get((self._game(t), slot, skill), [])
        i = bisect_right([u.t for u in past], t) - 1
        if i < 0:
            return SkillNow(skill, name, READY, charges=most)
        u, ago = past[i], t - past[i].t
        if u.left is not None:
            n = min(u.left + sum(g <= t for g in u.gains), most)
            wait = next((_end(u, t, g) - t for g in u.gains if g > t), 0.0) if n == 0 else 0.0
            return SkillNow(skill, name, READY if n else DOWN, wait, None, n, ago)
        total = u.cooldown or self._usual.get(skill)
        if u.until is not None and t < u.until:
            return SkillNow(skill, name, ON, total=total, ago=ago)
        back, told = u.back, wait_begins(skill, u.t, u.until) + total if total else None
        # 죽으면 칸이 멈춰 보여 돌아온 때가 실제보다 늦게 적힌다. 재 둔 대기시간이 훨씬 이르면 그것을 따른다
        if told is not None and (back is None or told < back - LATE):
            back = told
        if back is None:
            return SkillNow(skill, name, UNKNOWN, ago=ago)
        if t < back:
            return SkillNow(skill, name, DOWN, _end(u, t, back) - t, total, ago=ago)
        return SkillNow(skill, name, READY, total=total, ago=ago)

    def recent(self, t: float, within: float = 10.0, most: int = 6) -> list[SkillUse]:
        """방금 쓴 스킬. 최근 것부터."""
        i = bisect_right(self._times, t)
        return [u for u in reversed(self.uses[max(i - most, 0) : i]) if t - u.t <= within]

    def perks(self, t: float, slot: int, hero: str | None) -> list[PerkPick]:
        """지금 가진 특전. 보조가 먼저다. 영웅을 바꿨다 돌아와도 남고, 경기나 공수가 바뀌면 사라진다."""
        g, out = self._game(t), {}
        for p in self.r.perks:
            if p.slot == slot and p.hero == hero and p.t <= t and (p.until is None or t < p.until) and self._game(p.t) == g:
                out.setdefault(p.major, p)
        return [out[k] for k in sorted(out)]

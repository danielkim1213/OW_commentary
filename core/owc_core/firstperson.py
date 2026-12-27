"""한 선수의 눈으로 본 경기. 아는 것은 그대로, 모르는 것은 어림으로, 어림도 못 하는 것은 모른다고 답한다.

known(아는 것)과 ultguess, skillguess(어림)를 묶어 화면과 코칭이 물어볼 수 있게 한다. 분석 결과의 적 정보는 여기서 다시 꺼내지 않는다.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from .known import Ally, Kill, Known, known_to
from .schema import AnalysisResult
from .skillguess import SkillGuess, SkillModel, SkillWatch
from .ultguess import AWAY, UltGuess, UltModel, _table


@dataclass(frozen=True)
class Enemy:
    hero: str | None
    ult: UltGuess | None
    """어림 모델이 없으면 None."""
    died: float | None
    """마지막으로 죽은 지 지난 시간(초). 이번에 죽은 적이 없으면 None."""
    skills: tuple[SkillGuess, ...] = ()
    """어림한 스킬. 소리를 듣지 않은 분석이거나 배운 적이 없는 스킬이면 비어 있다."""

    @property
    def away(self) -> bool:
        """죽어서 아직 못 돌아왔을 가능성이 큰가."""
        return self.died is not None and self.died < AWAY


@dataclass(frozen=True)
class Sight:
    """어느 순간에 이 선수가 아는 것."""

    t: float
    allies: dict[int, Ally]
    enemies: dict[int, Enemy]


class FirstPerson:
    def __init__(self, r: AnalysisResult, me: int, model: UltModel | None = None, skills: SkillModel | None = None):
        self.known: Known = known_to(r, me)
        self._t = [m.t for m in self.known.moments]
        hears = skills is not None and r.heard is not None
        table = _table(self.known) if (model or hears) and self._t else None
        self._ults: dict[int, list[UltGuess]] = {e: model.follow(self.known, e, table) for e in self.known.enemies} if model and table else {}
        self._skills: SkillWatch | None = skills.follow(self.known, r.heard, table) if hears and table else None
        self._deaths: dict[int, list[Kill]] = {e: sorted((k for k in self.known.kills if k.victim == e), key=lambda k: k.t) for e in self.known.enemies}

    def at(self, t: float) -> Sight | None:
        i = bisect_right(self._t, t + 1e-6) - 1
        if i < 0:
            return None
        m = self.known.moments[i]
        enemies = {}
        for e, hero in m.enemies.items():
            past = self._deaths[e]
            j = bisect_right([k.t for k in past], t) - 1
            enemies[e] = Enemy(hero, self._ults[e][i] if self._ults else None, t - past[j].t if j >= 0 else None, tuple(self._skills.at(t, e, hero)) if self._skills else ())
        return Sight(m.t, m.allies, enemies)

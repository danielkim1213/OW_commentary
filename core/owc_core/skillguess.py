"""적의 스킬이 지금 돌아왔을지 어림한다. 게임 안에서 알 수 있는 것(Known)과 이 시점의 소리에서 들은 것만 쓴다.

스킬마다 '쓸 수 있을 확률'을 시간 순서로 따라간다.
- 쓸 수 있는 동안에는 언제든 쓸 수 있다. 교전 중이면 더 자주 쓴다.
- 쓰면 재사용 대기시간이 지나야 돌아온다.
- 그 스킬 소리가 들리면 썼을 확률이 크게 오른다. 안 들려도 조금만 내린다. 멀거나 묻혀서 못 듣는 일이 많기 때문이다.
- 킬로그에 그 스킬로 처치했다고 뜨면 방금 쓴 것이다.
- 죽었다 돌아오거나 영웅을 바꾸면 모두 돌아와 있다.
소리를 얼마나 믿을지는 스킬마다 다르고, 정답이 있는 영상에서 배운다.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .extra import wait_begins
from .known import Known
from .schema import Heard, SkillUse, write_text_atomic
from .ultguess import AWAY, _Table, _table

STEP = 0.25
"""따라가는 간격(초)."""
MINE = 0.6
"""내가 같은 스킬을 쓴 때와 이만큼 가까운 소리는 내 소리로 본다."""
LOW = -5.0
"""이보다 약하게 들린 것은 모두 같게 본다."""
PROOF, LAG = 400.0, 2.5
"""킬로그에 찍힌 스킬이 '조금 전에 썼다'를 몇 배 그럴듯하게 만드는가, 쓰고 나서 처치까지 걸리는 시간(초)."""
CLEAR = 0.5
"""들은 소리 때문에 방금 썼다고 볼 확률이 이보다 크면 '들었다'고 말한다."""


@dataclass(frozen=True)
class SkillHabit:
    """한 스킬에 대해 배운 것."""

    name: str
    cooldown: float
    """켜 두는 스킬이면 켜 두는 시간까지 더한, 쓰고 나서 돌아올 때까지 보통 걸리는 시간(초)."""
    fight: float
    """쓸 수 있을 때 1초에 쓰는 횟수. 교전 중."""
    calm: float
    """교전이 아닐 때."""
    usual: float
    """교전 중 쓸 수 있던 시간의 비율. 아무것도 모를 때의 답이다."""
    ear: tuple[float, float, float]
    """(들릴 확률의 로짓, 세기의 기울기의 로그, 더하는 값)."""

    def evidence(self, z: np.ndarray | float) -> np.ndarray:
        """소리의 세기(로짓)가 '지금 썼다'를 몇 배 그럴듯하게 만드는가(로그)."""
        q, a, b = self.ear
        return np.logaddexp(-np.logaddexp(0, q), -np.logaddexp(0, -q) + math.exp(a) * np.maximum(z, LOW) + b)


@dataclass(frozen=True)
class SkillGuess:
    skill: str
    name: str
    ready: float
    """지금 쓸 수 있을 확률."""
    cooldown: float
    heard: float | None = None
    """이번에 쓴 것을 알았다고(소리를 들었거나 킬로그에 떴다고) 보는 때. 뚜렷하게 들은 적이 없거나 이미 돌아왔을 때면 None."""


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def heard_of(k: Known, enemy_hero: str, skill: str, both: Sequence[tuple[float, float]], heard: Sequence[Heard]) -> list[tuple[float, float]]:
    """이 스킬 소리들의 (때, 세기). both는 우리 팀에도 같은 영웅이 있던 동안이다. 그때는 적의 소리일 확률만 쓴다."""
    # 한 시점만 분석한 결과에는 내 스킬의 이름이 없다. 그때는 내가 그 영웅일 때 쓴 것이면 모두 내 소리로 본다
    mine = [u.t for u in k.skills if u.skill == skill or (u.skill is None and (m := k.moment_at(u.t)) and m.allies[k.me].hero == enemy_hero)]
    out = []
    for h in heard:
        if h.skill != skill or any(abs(h.t - t) < MINE for t in mine):
            continue
        p = h.enemy if any(a <= h.t < b for a, b in both) else h.other
        out.append((h.t, logit(p)))
    return out


def _spans(k: Known, slots: Sequence[int], hero: str, enemy: bool) -> list[tuple[float, float]]:
    """이 칸들 중 하나라도 hero였던 동안."""
    out: list[list[float]] = []
    m = k.moments
    for i, q in enumerate(m):
        now = any((q.enemies.get(s) if enemy else (a := q.allies.get(s)) and a.hero) == hero for s in slots)
        end = m[i + 1].t if i + 1 < len(m) else q.t + 1
        if now:
            if out and out[-1][1] >= q.t - 1e-6:
                out[-1][1] = end
            else:
                out.append([q.t, end])
    return [(a, b) for a, b in out]


@dataclass
class Course:
    """따라갈 스킬 하나. 시간은 모두 STEP으로 나눈 칸이다."""

    enemy: int
    skill: str
    habit: SkillHabit
    here: np.ndarray
    """이 적이 이 영웅이고 살아 있는 칸."""
    z: np.ndarray
    """칸마다 들린 세기. 안 들렸으면 LOW보다 작다."""
    proof: np.ndarray | None = None
    """이 스킬로 처치했다고 킬로그에 뜬 칸."""


@dataclass(frozen=True)
class Grid:
    t: np.ndarray
    fight: np.ndarray
    fresh: np.ndarray
    """모두 돌아온 것으로 보는 칸 (새 라운드)."""
    lost: np.ndarray
    """영상이 끊겨 앞일을 이을 수 없는 칸."""
    owner: np.ndarray
    """칸마다 그때의 moment 번호."""


def grid(k: Known, tb: _Table | None = None) -> Grid:
    tb = tb or _table(k)
    m = k.moments
    t: list[float] = []
    owner: list[int] = []
    for i, q in enumerate(m):
        # 멈춰 놓고 설명하는 동안은 경기 시간이 흐르지 않으므로 칸을 만들지 않는다
        n = max(round((m[i + 1].clock - q.clock) / STEP), 1) if i + 1 < len(m) and not m[i + 1].broken else 1
        n = min(n, 40)
        t += [q.t + j * STEP for j in range(n)]
        owner += [i] * n
    own = np.array(owner, int)
    first = np.r_[True, own[1:] != own[:-1]]
    broken = np.array([q.broken for q in m])
    near = tb.x[:, 1] > 0
    return Grid(np.array(t), near[own], tb.fresh[own] & first, broken[own] & first, own)


def course(k: Known, g: Grid, enemy: int, hero: str, skill: str, habit: SkillHabit, heard: Sequence[Heard]) -> Course:
    here = np.array([q.enemies.get(enemy) == hero for q in k.moments])[g.owner]
    for x in k.kills:
        if x.victim == enemy:
            here &= ~((g.t >= x.t) & (g.t < x.t + AWAY))
    allies = [s for s in (k.moments[0].allies if k.moments else {}) if s != k.me]
    z = np.full(len(g.t), -math.inf)
    for t, v in heard_of(k, hero, skill, _spans(k, allies, hero, False), heard):
        i = int(np.searchsorted(g.t, t + 1e-6)) - 1
        if i >= 0 and t - g.t[i] < 2 * STEP:
            z[i] = max(z[i], v)
    proof = np.zeros(len(g.t), bool)
    for x in k.kills:
        i = int(np.searchsorted(g.t, x.t + 1e-6)) - 1
        if x.killer == enemy and x.skill == skill and i >= 0 and x.t - g.t[i] < 2 * STEP:
            proof[i] = True
    return Course(enemy, skill, habit, here, z, proof)


def follow(g: Grid, courses: Sequence[Course]) -> tuple[np.ndarray, np.ndarray]:
    """(칸 x 스킬)마다의 (쓸 수 있을 확률, 쓴 소리를 들었다고 보는 칸의 번호. 없으면 -1)."""
    n, k = len(g.t), len(courses)
    out, best = np.ones((n, k), np.float32), np.full((n, k), -1, np.int32)
    if not n or not k:
        return out, best
    cool = np.array([max(round(c.habit.cooldown / STEP), 1) for c in courses])
    span, usual, cols = int(cool.max()), np.array([c.habit.usual for c in courses]), np.arange(k)
    here = np.stack([c.here for c in courses], 1)
    rate = np.where(g.fight[:, None], [c.habit.fight for c in courses], [c.habit.calm for c in courses]) * STEP
    rate = np.where(here, np.minimum(rate, 0.5), 0.0)
    lift = np.exp(np.stack([c.habit.evidence(c.z) for c in courses], 1))
    proof = np.stack([c.proof if c.proof is not None else np.zeros(n, bool) for c in courses], 1)
    late = np.minimum(round(LAG / STEP), cool - 1)
    used = np.zeros((n + span, k))
    """그 칸에서 썼고 아직 안 돌아왔을 확률. 처음보다 앞선 일도 담을 수 있게 span만큼 밀어 둔다."""
    ready, when, was = np.ones(k), np.full(k, -1), np.zeros(k, bool)
    for i in range(n):
        at = i + span
        recent = used[at - span : at]
        """0은 가장 오래된 칸이고 마지막이 바로 앞 칸이다."""
        reset = here[i] & ~was | g.fresh[i]
        if g.lost[i] and not g.fresh[i]:
            # 끊긴 동안 무엇을 했는지 모른다. 보통의 비율로 돌아가고, 대기 중인 몫은 고르게 나눈다
            recent[:] = np.where(np.arange(span)[:, None] >= span - cool, (1 - usual) / cool, 0.0)
            ready, when = usual.copy(), np.full(k, -1)
        if reset.any():
            recent[:, reset] = 0.0
            ready[reset], when[reset] = 1.0, -1
        was = here[i]
        back = at - cool
        come = used[back, cols]
        used[back, cols] = 0.0
        spend = ready * rate[i]
        used[at] = spend * lift[i]
        ready = ready - spend + come
        for j in np.flatnonzero(proof[i]):
            used[at - late[j] : at + 1, j] *= PROOF
        total = ready + used[at - span : at + 1].sum(0)
        ready = ready / total
        used[at - span : at + 1] /= total
        when = np.where(used[at] >= CLEAR, i, np.where(i - when >= cool, -1, when))
        for j in np.flatnonzero(proof[i]):
            part = used[at - late[j] : at + 1, j]
            if when[j] < 0 and part.sum() >= CLEAR:
                when[j] = max(i - late[j] + int(part.argmax()), 0)
        out[i], best[i] = ready, when
    return out, best


class SkillModel:
    def __init__(self, habits: dict[str, SkillHabit]):
        """열쇠는 '영웅__번호'. 배운 적이 없는 스킬은 어림하지 않는다."""
        for k, h in habits.items():
            if h.cooldown <= 0 or min(h.fight, h.calm) < 0 or not 0 <= h.usual <= 1 or len(h.ear) != 3:
                raise ValueError(f"스킬 어림 모델이 규격과 다릅니다: {k}")
        self.habits = dict(habits)
        self._kit: dict[str, list[str]] = defaultdict(list)
        for k in sorted(habits):
            self._kit[k.rpartition("__")[0]].append(k)

    @classmethod
    def load(cls, path: Path) -> "SkillModel":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({k: SkillHabit(**{**h, "ear": tuple(h["ear"])}) for k, h in d["skills"].items()})

    def save(self, path: Path) -> None:
        write_text_atomic(path, json.dumps({"skills": {k: asdict(h) for k, h in self.habits.items()}}, ensure_ascii=False, indent=1))

    def kit(self, hero: str | None) -> list[str]:
        return self._kit.get(hero or "", [])

    def follow(self, k: Known, heard: Sequence[Heard], tb: _Table | None = None) -> "SkillWatch":
        if not k.moments:
            return SkillWatch(None, [], np.empty((0, 0)), np.empty((0, 0)))
        g = grid(k, tb)
        cs = [
            course(k, g, e, h, s, self.habits[s], heard)
            for e in k.enemies for h in sorted({q.enemies.get(e) for q in k.moments} - {None}) for s in self.kit(h)
        ]
        return SkillWatch(g, cs, *follow(g, cs))


class SkillWatch:
    """따라간 결과. 아무 때나 물어볼 수 있다."""

    def __init__(self, g: Grid | None, courses: list[Course], ready: np.ndarray, when: np.ndarray):
        self.grid, self.ready, self.when = g, ready, when
        self._at: dict[tuple[int, str], list[tuple[int, Course]]] = defaultdict(list)
        for j, c in enumerate(courses):
            self._at[c.enemy, c.skill.rpartition("__")[0]].append((j, c))

    def at(self, t: float, enemy: int, hero: str | None) -> list[SkillGuess]:
        i = bisect_right(self.grid.t, t + 1e-6) - 1 if self.grid else -1
        if i < 0:
            return []
        out = []
        for j, c in self._at.get((enemy, hero or ""), []):
            w = int(self.when[i, j])
            out.append(SkillGuess(c.skill, c.habit.name, float(self.ready[i, j]), c.habit.cooldown, float(self.grid.t[w]) if w >= 0 else None))
        return out


# ------------------------------------------------------------ 배우기


@dataclass(frozen=True)
class Lesson:
    """정답이 있는 영상에서 한 적의 한 스킬을 지켜본 것. 칸은 모두 Grid의 것이다."""

    skill: str
    here: np.ndarray
    fight: np.ndarray
    ready: np.ndarray
    """정답: 쓸 수 있던 칸."""
    used: np.ndarray
    """정답: 쓴 칸. 소리가 난 칸이 가까이 있으면 그 칸이다."""
    z: np.ndarray
    proof: np.ndarray | None = None


def returns(u: SkillUse, usual: float) -> float:
    """쓴 스킬이 돌아온 때."""
    return u.back or wait_begins(u.skill, u.t, u.until) + (u.cooldown or usual)


def spells(uses: Sequence[SkillUse], least: int = 8, short: float = 4.0) -> dict[str, tuple[str, float]]:
    """어림할 만한 스킬마다 (이름, 쓰고 돌아올 때까지의 보통 시간). 충전식과 금방 돌아오는 것은 뺀다."""
    took: dict[str, list[float]] = defaultdict(list)
    names = {}
    for u in uses:
        if u.skill and u.cooldown and u.left is None:
            took[u.skill].append(returns(u, u.cooldown) - u.t)
            names[u.skill] = u.name or u.skill
    return {k: (names[k], float(np.median(v))) for k, v in took.items() if len(v) >= least and np.median(v) >= short}


def lessons(k: Known, g: Grid, truth: Sequence[SkillUse], heard: Sequence[Heard], kinds: dict[str, tuple[str, float]], near: float = 0.6) -> list[Lesson]:
    """truth는 적을 포함한 모두의 스킬 사용이다. 배우고 채점할 때만 쓴다."""
    out, blank = [], SkillHabit("", 1.0, 0.0, 0.0, 0.5, (0.0, 0.0, 0.0))
    for e in k.enemies:
        heroes = {q.enemies.get(e) for q in k.moments} - {None}
        for s, (_, cool) in kinds.items():
            hero = s.rpartition("__")[0]
            if hero not in heroes:
                continue
            c = course(k, g, e, hero, s, blank, heard)
            ready, used = np.ones(len(g.t), bool), np.zeros(len(g.t), bool)
            deaths = sorted(x.t for x in k.kills if x.victim == e)
            for u in truth:
                if u.slot != e or u.skill != s:
                    continue
                end = min([returns(u, cool), *(d for d in deaths if d > u.t)])
                ready &= ~((g.t >= u.t) & (g.t < end))
                w = np.flatnonzero(np.abs(g.t + STEP / 2 - u.t) < near)
                if len(w):
                    used[w[int(np.argmax(c.z[w]))] if np.isfinite(c.z[w]).any() else w[int(np.argmin(np.abs(g.t[w] + STEP / 2 - u.t)))]] = True
            out.append(Lesson(s, c.here, g.fight, ready, used, c.z, c.proof))
    return out


def _fit(z: np.ndarray, y: np.ndarray, prior: float, start: np.ndarray, pull: float, rounds: int = 60) -> np.ndarray:
    """소리 세기 z에서 쓴 칸(y)을 가장 잘 설명하는 ear. start에서 멀어지면 pull만큼 벌점을 준다."""
    quiet = ~np.isfinite(z)
    n0, n1 = float((quiet & ~y).sum()), float((quiet & y).sum())
    z, y = z[~quiet], y[~quiet]

    def cost(w: np.ndarray) -> float:
        h = SkillHabit("", 1.0, 0.0, 0.0, 0.5, tuple(w))
        a, b = prior + h.evidence(z), prior + float(h.evidence(LOW))
        return float(np.where(y, np.logaddexp(0, -a), np.logaddexp(0, a)).sum() + n1 * np.logaddexp(0, -b) + n0 * np.logaddexp(0, b) + pull * ((w - start) ** 2).sum())

    w, step, best = start.copy(), 1.0, cost(start)
    eye = np.eye(3) * 1e-3
    for _ in range(rounds):
        grad = np.array([(cost(w + d) - cost(w - d)) / 2e-3 for d in eye])
        hess = np.array([[(cost(w + d + f) - cost(w + d - f) - cost(w - d + f) + cost(w - d - f)) / 4e-6 for f in eye] for d in eye])
        val, vec = np.linalg.eigh((hess + hess.T) / 2)
        move = vec @ ((vec.T @ grad) / np.maximum(np.abs(val), 1.0))
        move *= min(1.0, 1.5 / (np.abs(move).max() + 1e-9))
        while step > 1e-4 and (now := cost(w - step * move)) >= best:
            step /= 2
        if step <= 1e-4:
            break
        w, gain, best, step = w - step * move, best - now, now, min(step * 2, 1.0)
        if gain < 1e-4:
            break
    return w


def learn(data: Sequence[Lesson], kinds: dict[str, tuple[str, float]], pull: float = 20.0) -> SkillModel:
    """본 적이 적은 스킬은 모든 스킬의 가운데로 당긴다(pull)."""
    by: dict[str, list[Lesson]] = defaultdict(list)
    for x in data:
        by[x.skill].append(x)
    rows, basic = {}, {}
    for s, xs in by.items():
        here, fight, ready, used, z = (np.concatenate([getattr(x, f) for x in xs]) for f in ("here", "fight", "ready", "used", "z"))
        free = here & (ready | used)
        rate = [((used & free & (fight == f)).sum() + 0.5) / ((free & (fight == f)).sum() * STEP + 20.0) for f in (True, False)]
        usual = ((ready & here & fight).sum() + 20) / ((here & fight).sum() + 40)
        basic[s] = float(rate[0]), float(rate[1]), float(usual)
        rows[s] = z[free], used[free]
    if not rows:
        return SkillModel({})
    prior = {s: logit((y.sum() + 1) / (len(y) + 100)) for s, (_, y) in rows.items()}
    every = _fit(np.concatenate([z for z, _ in rows.values()]), np.concatenate([y for _, y in rows.values()]), float(np.mean(list(prior.values()))), np.array([0.0, 0.0, 2.0]), 0.5)
    return SkillModel({
        s: SkillHabit(kinds[s][0], round(kinds[s][1], 2), *(round(x, 4) for x in basic[s]), tuple(round(float(x), 3) for x in _fit(z, y, prior[s], every, pull)))
        for s, (z, y) in rows.items()
    })

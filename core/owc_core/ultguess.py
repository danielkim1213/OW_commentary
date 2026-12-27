"""적의 궁극기가 얼마나 찼는지 어림한다. 게임 안에서 알 수 있는 것(Known)만 쓴다.

마지막으로 궁극기를 쓴 때(음성으로 안다)나 라운드가 시작된 때부터, 그 뒤에 벌어진 일로 충전량을 더해 간다.
흐른 시간, 교전한 시간, 우리 팀이 잃고 되찾은 체력, 같은 동안 우리 팀 궁극기가 찬 속도, 그 적이 킬로그에 나온 횟수를 본다.
역할마다의 가중치와 영웅마다의 빠르기를 정답이 있는 관전 영상에서 배운다.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .heroes import default_table
from .known import Known
from .schema import side_of, write_text_atomic

SEEN = ("시간", "교전", "우리가 잃은 체력", "우리가 되찾은 체력", "우리 팀의 충전", "마무리", "도움", "우리 팀 사망")
KEEP = 15.0
"""영웅을 바꾸면 이만큼까지만 남는다."""
AWAY = 10.0
"""죽은 뒤 다시 싸우기까지의 시간(초). 부활은 안 보이므로 보통 걸리는 시간을 쓴다."""
FIGHT = 6.0
"""누가 죽은 때의 앞뒤 이만큼은 교전으로 본다."""
PAUSE = 5.0
"""궁극기를 쓰고 다시 차기 시작할 때까지의 시간(초). 쓰는 동안에는 차지 않는다. 영웅마다 배운 값이 없을 때 쓴다."""
UNSURE_CUT = 12.0
"""영상이 잘린 동안에는 적이 궁극기를 써도 모른다. 잘릴 때마다 더하는 오차(%p)."""
UNSURE_START = 25.0
"""라운드 처음을 못 봤을 때 시작값의 오차(%p)."""


@dataclass(frozen=True)
class UltGuess:
    value: float
    """가장 그럴듯한 %. 100에서 멈춘다."""
    low: float
    high: float
    """열에 여덟은 이 사이다."""
    ready: float
    """지금 쓸 수 있을 확률."""
    since: float | None
    """마지막으로 쓴 때. 이번 라운드에 쓴 적이 없으면 None."""


@dataclass(frozen=True)
class _Table:
    t: np.ndarray
    x: np.ndarray
    """순간마다 새로 더해진 것 (모든 적에게 공통)."""
    fresh: np.ndarray
    """새 라운드가 시작돼 모두 0이 된 순간."""


def _table(k: Known) -> _Table:
    m, n = k.moments, len(k.moments)
    t = np.array([x.t for x in m])
    dt = np.clip(np.diff([x.clock for x in m], prepend=m[0].clock), 0, 1.0)
    x, fresh = np.zeros((n, 5)), np.zeros(n, bool)
    kills = np.array(sorted(q.t for q in k.kills))
    ours = sorted((u, s) for u, s in k.ults if side_of(s) is k.side)
    when = [u for u, _ in ours]
    last: dict[int, tuple[int, str | None]] = {}
    """우리 팀이 칸마다 마지막으로 보인 (%, 영웅). 라운드가 바뀌는 동안에는 몇 초씩 안 보인다."""
    for i in range(1, n):
        a, b = m[i - 1].allies, m[i].allies
        last |= {s: (q.ult, q.hero) for s, q in a.items() if q.ult is not None}
        both = [(*last[s], q.ult, q.hero) for s, q in b.items() if q.ult is not None and s in last]
        spent = {s for _, s in ours[bisect_left(when, t[i] - 20) : bisect_right(when, t[i] + 1)]}
        full = sum(v > 3 for s, (v, _) in last.items() if s not in spent)
        empty = sum(v <= 2 for _, _, v, _ in both)
        # 우리 팀 궁극기가 쓰지도 않았는데 한꺼번에 0이 되면 새 라운드다. 적도 0에서 시작한다
        if len(both) >= 4 and empty >= len(both) - (len(both) >= 5) and (m[i].broken or full >= 2):
            fresh[i] = True
            last = {}
            continue
        gains = [v - u for u, was, v, now in both if was == now and v >= u and u < 100]
        pace = float(np.mean(gains)) if gains else 0.0
        if m[i].broken:
            x[i, 4] = pace / 10  # 잘려 나간 동안 우리 팀이 찬 만큼 적도 찼다고 본다
            continue
        lost = back = 0.0
        for s, q in b.items():
            p = a.get(s)
            if p and p.hp is not None and q.hp is not None and p.hero == q.hero:
                d = q.hp * (q.hp_max or 250) - p.hp * (p.hp_max or 250)
                lost += max(-d, 0)
                back += d if 0 < d and p.alive else 0
        near = len(kills) and np.abs(kills - t[i]).min() < FIGHT
        x[i] = dt[i] / 10, dt[i] / 10 if near or lost > 80 else 0, lost / 1000, min(back, 400) / 1000, min(pace, 15) / 10
    return _Table(t, x, fresh)


def features(k: Known, enemy: int, tb: _Table | None = None) -> np.ndarray:
    """순간마다 이 적에게 새로 더해진 것. SEEN의 순서다."""
    tb = tb or _table(k)
    n = len(tb.t)
    alive, own = np.ones(n), np.zeros((n, 3))
    for q in k.kills:
        i = max(bisect_right(tb.t, q.t) - 1, 0)
        if q.victim == enemy:
            alive[(tb.t >= q.t) & (tb.t < q.t + AWAY)] = 0
        own[i] += q.killer == enemy, enemy in q.assists, side_of(q.victim) is k.side
    out = np.concatenate([tb.x, own], axis=1)
    out[:, (0, 1, 2, 3, 7)] *= alive[:, None]
    return out


class UltModel:
    def __init__(self, weights: dict[str, list[float]], speed: dict[str, float], spread: float, pause: dict[str, float] | None = None):
        """weights는 역할마다 SEEN의 가중치(%p), speed는 영웅마다의 빠르기, spread는 한 주기의 오차 비율, pause는 PAUSE의 영웅별 값."""
        if set(weights) != {"tank", "damage", "support"} or any(len(w) != len(SEEN) for w in weights.values()) or spread <= 0:
            raise ValueError("궁극기 어림 모델이 규격과 다릅니다")
        self.weights = {k: np.array(v, float) for k, v in weights.items()}
        self.speed, self.spread, self.pause = dict(speed), spread, dict(pause or {})

    @classmethod
    def load(cls, path: Path) -> "UltModel":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["weights"], d["speed"], d["spread"], d["pause"])

    def save(self, path: Path) -> None:
        write_text_atomic(path, json.dumps({"weights": {k: v.tolist() for k, v in self.weights.items()}, "speed": self.speed, "spread": self.spread, "pause": self.pause}, ensure_ascii=False, indent=1))

    def gain(self, hero: str | None, x: np.ndarray) -> np.ndarray:
        h = default_table().get(hero)
        return x @ self.weights[h.role if h else "damage"] * self.speed.get(hero or "", 1.0)

    def follow(self, k: Known, enemy: int, tb: _Table | None = None) -> list[UltGuess]:
        """k.moments의 순간마다의 어림."""
        if not k.moments:
            return []
        tb = tb or _table(k)
        x, m = features(k, enemy, tb), k.moments
        gains = {h: self.gain(h, x) for h in {q.enemies.get(enemy) for q in m}}
        used = sorted(t for t, s in k.ults if s == enemy)
        first = [a.ult for a in m[0].allies.values() if a.ult is not None]
        # 라운드 처음이면 모두 0이다. 중간부터 시작한 영상이면 우리 팀의 평균으로 시작하고 그만큼 못 믿는다
        base, blur = (0.0, 0.0) if first and max(first) <= 3 else (float(np.mean(first)) if first else 30.0, UNSURE_START)
        grown, since, hero, u, out = 0.0, None, m[0].enemies.get(enemy), 0, []
        while u < len(used) and used[u] < m[0].t:
            u += 1
        for i, q in enumerate(m):
            if tb.fresh[i]:
                base = grown = blur = 0.0
                since = None
            now = q.enemies.get(enemy) or hero
            if u < len(used) and used[u] <= q.t:
                while u < len(used) and used[u] <= q.t:
                    since, u = used[u], u + 1
                base = grown = blur = 0.0
            elif i and not tb.fresh[i] and not (since is not None and q.t < since + self.pause.get(now or "", PAUSE)):
                blur += min(UNSURE_CUT, 30 * tb.x[i, 4]) if q.broken else 0.0  # 우리 팀이 그대로면 거의 안 잘린 것이다
                grown += float(gains[q.enemies.get(enemy)][i])
            if now != hero and hero is not None:
                base, grown, blur = min(base + grown, KEEP), 0.0, min(blur, KEEP / 2)
            hero = now
            out.append(self._guess(base, grown, blur, since))
        return out

    def _guess(self, base: float, grown: float, blur: float, since: float | None) -> UltGuess:
        mid = base + grown
        wide = math.hypot(grown * self.spread, blur, 1.0)
        value = min(mid, 100.0)
        return UltGuess(value, max(min(mid - 1.28 * wide, 100.0), 0.0), max(min(mid + 1.28 * wide, 100.0), 0.0), 0.5 * math.erfc((100 - mid) / wide / math.sqrt(2)), since)


# ------------------------------------------------------------ 배우기

Window = tuple[str, np.ndarray, float]
"""(영웅, 그동안 더해진 것, 정답으로 찬 %p)."""


def windows(k: Known, enemy: int, truth: Sequence[float | None], size: int = 20) -> list[Window]:
    """정답이 있는 관전 영상에서 10초쯤씩 잘라 낸 배울 거리. truth는 k.moments와 같은 순서의 궁극기 %다."""
    tb = _table(k)
    total = np.cumsum(features(k, enemy, tb), axis=0)
    y = np.array([math.nan if v is None else v for v in truth], float)
    out = []
    for i in range(0, len(y) - size, size // 2):
        part, heroes = y[i : i + size + 1], {q.enemies.get(enemy) for q in k.moments[i : i + size + 1]}
        if tb.fresh[i + 1 : i + size + 1].any() or np.isnan(part).any() or part.max() >= 100 or (np.diff(part) < -1).any() or len(heroes) > 1 or None in heroes:
            continue
        out.append((heroes.pop(), total[i + size] - total[i], float(part[-1] - part[0])))
    return out


def pauses(k: Known, enemy: int, truth: Sequence[float | None]) -> list[tuple[str, float]]:
    """궁극기를 쓴 뒤 1%라도 차기까지 걸린 시간들."""
    out, t = [], [m.t for m in k.moments]
    for u, s in k.ults:
        i = bisect_right(t, u)
        if s != enemy or not i:
            continue
        for j in range(i, min(i + 60, len(t))):
            if k.moments[j].broken or k.moments[j].enemies.get(enemy) != k.moments[i - 1].enemies.get(enemy):
                break
            if (truth[j] or 0) >= 1 and truth[j] < 50:
                out.append((k.moments[j].enemies[enemy], t[j] - u))
                break
    return out


def learn(data: Sequence[Window], waits: Sequence[tuple[str, float]] = (), spread: float = 0.25, rounds: int = 6, hold: float = 400.0) -> UltModel:
    """가중치는 0 아래로 내려가지 않는다. 본 적이 적은 영웅의 빠르기는 1 쪽으로 당긴다(hold)."""
    table, weights, speed = default_table(), {}, {}
    for role in ("tank", "damage", "support"):
        part = [d for d in data if (h := table.get(d[0])) and h.role == role]
        w = np.full(len(SEEN), 0.5)
        if part:
            x, y, names = np.stack([d[1] for d in part]), np.array([d[2] for d in part]), np.array([d[0] for d in part])
            fast = np.ones(len(part))
            for _ in range(rounds):
                a = x * fast[:, None]
                g, b = a.T @ a + 3 * np.eye(len(SEEN)), np.clip(a.T @ y, 0, None)
                for _ in range(400):
                    w = w * (b + 1e-9) / (g @ w + 1e-9)
                p = x @ w
                for h in set(names):
                    i = names == h
                    speed[str(h)] = float((y[i] @ p[i] + hold) / (p[i] @ p[i] + hold))
                    fast[i] = speed[str(h)]
        weights[role] = w.tolist()
    # 본 횟수가 적으면 전체의 가운데 값 쪽으로 당긴다
    usual = float(np.median([w for _, w in waits])) if waits else PAUSE
    pause = {h: (sum(w for x, w in waits if x == h) + 2 * usual) / (sum(x == h for x, _ in waits) + 2) for h in {x for x, _ in waits}}
    return UltModel(weights, speed, spread, pause)

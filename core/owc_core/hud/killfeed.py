"""킬로그 읽기. 화면 오른쪽 위에 새 줄이 위에서부터 쌓인다.

한 줄은 [잡은 선수 이름, 초상화, 도운 선수들] [스킬 그림] [치명타 표시] > [잡힌 선수 초상화, 이름] 순서다.
초상화는 위쪽 선수 칸과 같은 그림을 줄인 것이라, 글자를 읽지 않고 그 선수의 초상화와 견준다. 언어와 이름에 상관없고
기준 이미지가 없는 새 영웅도 알아본다. 칸의 너비가 일정해서 잡은 선수의 자리만으로 스킬, 치명타, 도운 사람 수를 알 수 있다.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..schema import SLOTS, Event, EventType, Side, side_of
from .layout import HudFit
from .skill_icons import SIZE, SkillIcons

K = 2
BOX = (1290, 163, 600, 214)
"""킬로그가 나오는 자리 (기준 화소). 다섯 줄까지 본다."""
ROWS, PITCH, ROW_H = 5, 42.4, 36
SEEN_ROWS = 3
"""확대된 화면에서도 이만큼은 보여야 읽는다."""

FACE = (slice(11, 64), slice(33, 100))
"""선수 칸 초상화(116x76)에서 킬로그에도 보이는 얼굴 부분."""
BIG, SMALL = 0.72, 0.46
"""잡은 선수와 잡힌 선수, 도운 선수의 초상화 배율."""
SAME, SAME_SMALL, MARGIN = 0.70, 0.62, 0.12
"""초상화가 이만큼 닮고, 같은 자리의 다음 후보보다 이만큼 더 닮아야 그 선수로 본다."""
ARROW_OK = 0.75

# 화살표 그림의 왼쪽 끝에서 잰 자리. 단위는 기준 화소의 1/K
VICTIM, VICTIM_ALONE, BIG_Y = 73, 84, 16
KILLER, ICON_W, CRIT_W, HELP_W = 105, 64, 33, 54.7
HELPER, HELP_Y = 67, 23
ICON, ICON_Y, ICON_PAD = 61, 11, 4
MAX_HELP = 4
KEEP, KEEP_EVERY = 3, 2.0
"""선수마다 최근 얼굴을 몇 장, 몇 초 간격으로 쥐고 있을지."""


@dataclass(frozen=True)
class KillRead:
    """한 줄을 한 번 읽은 것."""

    victim: int
    killer: int | None = None
    """떨어져 죽었거나 알아보지 못했으면 None."""
    alone: bool = False
    """잡은 선수의 칸이 아예 없다. 떨어져 죽은 것 등이다."""
    assists: tuple[int, ...] = ()
    skill: str | None = None
    """스킬 그림의 id. 기본 공격이면 None."""
    odd_skill: bool = False
    """스킬 그림은 있는데 무엇인지 모른다."""
    crit: bool = False
    score: float = 0.0


@dataclass
class Faces:
    """선수마다 지금 영웅의 얼굴 몇 장. 죽으면 어두워지고 기절 같은 표시가 덮이기도 해서, 살아 있을 때의 것을 여러 장 쥐고 있는다."""

    big: dict[int, list[np.ndarray]] = field(default_factory=dict)
    small: dict[int, list[np.ndarray]] = field(default_factory=dict)
    heroes: dict[int, str | None] = field(default_factory=dict)
    _at: dict[int, float] = field(default_factory=dict)

    def see(self, t: float, slot: int, hero: str | None, portrait: np.ndarray | None, refs: list[np.ndarray]) -> None:
        """살아 있는 선수의 초상화를 본다. 죽어 있으면 None이고, 그때는 그 영웅의 기준 이미지(refs)만으로 시작한다.

        영웅을 바꾸면 처음부터 다시 모은다.
        """
        if portrait is None and (not refs or slot in self.big and hero == self.heroes.get(slot)):
            return
        if slot not in self.big or hero and hero != self.heroes.get(slot):
            self.heroes[slot] = hero
            self.big[slot], self.small[slot] = _faces(refs, BIG), _faces(refs, SMALL)
        elif t - self._at.get(slot, -KEEP_EVERY) < KEEP_EVERY:
            return
        if portrait is None:
            return
        self._at[slot] = t
        for book, k in ((self.big, BIG), (self.small, SMALL)):
            fixed = len(refs)
            book[slot] = book[slot][:fixed] + (book[slot][fixed:] + _faces([portrait], k))[-KEEP:]


def _faces(portraits: list[np.ndarray], k: float) -> list[np.ndarray]:
    return [cv2.resize(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)[FACE], None, fx=k, fy=k, interpolation=cv2.INTER_AREA) for p in portraits]


def _arrow() -> np.ndarray:
    a = np.zeros((36, 28), np.uint8)
    cv2.polylines(a, [np.array([[7, 6], [19, 18], [7, 30]], np.int32)], False, 255, 5, cv2.LINE_AA)
    return a


ARROW = _arrow()


class _Strip:
    """한 줄에서 어느 자리가 누구의 얼굴과 닮았는지. 한 사람에 한 번만 재고 여러 자리에서 꺼내 쓴다."""

    def __init__(self, gray: np.ndarray, y: int, faces: dict[int, list[np.ndarray]]):
        self._gray, self._y, self._faces = gray, y, faces
        self._maps: dict[int, np.ndarray] = {}

    def at(self, slot: int, x: float, slack: int = 3) -> float:
        if slot not in self._maps:
            got = []
            for f in self._faces[slot]:
                part = self._gray[max(self._y - 3, 0) : self._y + f.shape[0] + 3]
                got.append(cv2.matchTemplate(part, f, cv2.TM_CCOEFF_NORMED).max(axis=0))
            self._maps[slot] = np.max(got, axis=0) if got else np.zeros(1)
        m, x = self._maps[slot], round(x)
        return float(m[x - slack : x + slack + 1].max()) if x >= slack and x - slack < len(m) else 0.0


def _pick(scores: dict, least: float = SAME) -> tuple[object | None, float]:
    """가장 높은 것이 충분히 높고 둘째와 뚜렷이 다르면 그것."""
    order = sorted(scores.items(), key=lambda kv: -kv[1])
    if not order or order[0][1] < least or len(order) > 1 and order[0][1] - order[1][1] < MARGIN:
        return None, order[0][1] if order else 0.0
    return order[0]


def _side(stripe: np.ndarray) -> Side | None:
    """잡힌 선수 상자의 왼쪽 끝에 있는 밝은 띠의 색으로 팀을 안다. 양 팀에 같은 영웅이 있어도 헷갈리지 않는다."""
    b, _, r = np.median(stripe.reshape(-1, 3), axis=0)
    return Side.LEFT if b - r > 40 else Side.RIGHT if r - b > 40 else None


def read_feed(frame: np.ndarray, fit: HudFit, faces: Faces, icons: SkillIcons | None = None) -> list[KillRead]:
    """위에서부터 읽은 줄들."""
    x, y, w, _ = BOX
    if not faces.big or not fit.holds(fit.right, (x, y, w, SEEN_ROWS * PITCH)):
        return []
    canvas = fit.crop(frame, fit.right, BOX, K)
    return [r for r in (read_row(canvas, k, faces, icons) for k in range(ROWS)) if r]


def read_row(canvas: np.ndarray, k: int, faces: Faces, icons: SkillIcons | None) -> KillRead | None:
    y = round(k * PITCH * K) + 2
    row = canvas[y : y + ROW_H * K]
    if row.shape[0] < ROW_H * K:
        return None
    white = row.min(axis=2)
    m = cv2.matchTemplate(white[10:-10], ARROW, cv2.TM_CCOEFF_NORMED).max(axis=0)
    if m.max() < ARROW_OK:
        return None
    gray = cv2.cvtColor(row, cv2.COLOR_BGR2GRAY)
    big = _Strip(gray, BIG_Y, faces.big)
    for _ in range(3):  # 스킬 그림이 화살표처럼 보일 수도 있어 몇 군데를 본다
        x = int(m.argmax())
        if m[x] < ARROW_OK:
            return None
        for at, alone in ((VICTIM, False), (VICTIM_ALONE, True)):
            side = _side(row[8:-8, x + at - 32 : x + at - 25])
            victim, score = _pick({s: big.at(s, x + at) for s in faces.big if side_of(s) is side})
            if victim is not None:
                got = KillRead(victim=victim, alone=alone, score=score)
                return got if alone else _killer(white, gray, big, x, got, faces, icons)
        m[max(x - 12, 0) : x + 12] = 0
    return None


def _killer(
    white: np.ndarray, gray: np.ndarray, big: _Strip, x: int, got: KillRead, faces: Faces, icons: SkillIcons | None
) -> KillRead:
    mates = [s for s in range(SLOTS) if side_of(s) is not side_of(got.victim) and s in faces.big]
    tries = {}
    for icon in (0, 1):
        for crit in (0, 1):
            for n in range(MAX_HELP + 1):
                at = x - (KILLER + icon * ICON_W + crit * CRIT_W + n * HELP_W)
                for s in mates:
                    tries[icon, crit, n, s] = big.at(s, at)
    if not tries:
        return got
    best = max(tries, key=tries.get)
    icon, crit, n, killer = best
    # 다른 사람이나 뚜렷이 다른 자리와 헷갈리지 않아야 한다. 옆자리는 몇 화소 차이라 점수가 비슷할 수 있다
    rival = max((v for (_, _, _, s), v in tries.items() if s != killer), default=0.0)
    if tries[best] < SAME or tries[best] - rival < MARGIN:
        return got
    shift = icon * ICON_W + crit * CRIT_W
    helped, small = [], _Strip(gray, HELP_Y, faces.small)
    for j in range(n):
        s, _ = _pick({s: small.at(s, x - (HELPER + shift + (n - 1 - j) * HELP_W)) for s in mates if s != killer}, SAME_SMALL)
        if s is not None and s not in helped:
            helped.append(s)
    skill = None
    if icon and icons:
        a = x - ICON - crit * CRIT_W
        part = white[ICON_Y - ICON_PAD : ICON_Y + SIZE + ICON_PAD, max(a - ICON_PAD, 0) : a + SIZE + ICON_PAD]
        skill, _ = icons.match(part, faces.heroes.get(killer))
    return KillRead(got.victim, killer, False, tuple(helped), skill, bool(icon) and skill is None, bool(crit), min(got.score, tries[best]))


# ---------------------------------------------------------------- 사망과 잇기

BEFORE, AFTER = 1.2, 5.0
"""사망으로 본 때의 앞뒤 이 시간 안에 읽은 줄만 그 사망의 것으로 본다."""
SURE = 0.85
"""한 번밖에 못 읽었으면 이만큼 뚜렷해야 믿는다."""


def credit(events: list[Event], reads: list[tuple[float, list[KillRead]]], cuts: list[float], icons: SkillIcons | None = None) -> int:
    """사망 사건에 누가 무엇으로 잡았는지 적는다. 여러 번 읽은 것의 다수결로 정하고, 갈리면 비워 둔다. 적은 수를 돌려준다."""
    done = 0
    for e in events:
        if e.type is not EventType.DEATH or e.slot is None:
            continue
        lo = max((c for c in cuts if c <= e.t), default=0.0)
        rows = [r for t, rs in reads if max(e.t - BEFORE, lo) <= t <= e.t + AFTER for r in rs if r.victim == e.slot]
        # 새 줄은 잡힌 선수부터 나타난다. 잡은 선수를 한 번이라도 읽었으면 그 전의 '잡은 선수 없음'은 믿지 않는다
        named = [r for r in rows if r.killer is not None]
        lone = [r for r in rows if r.alone]
        if not named:
            if len(lone) < 2 or len(lone) * 3 < len(rows) * 2:
                continue
            done += 1
            e.data["alone"] = True
            continue
        who, n = Counter(r.killer for r in named).most_common(1)[0]
        same = [r for r in named if r.killer == who]
        if n * 3 < len(named) * 2 or n == 1 and same[0].score < SURE:
            continue
        done += 1
        e.data["killer"] = who
        if helped := [s for s, k in Counter(s for r in same for s in r.assists).items() if k * 2 > n]:
            e.data["assists"] = sorted(helped)
        e.data["crit"] = sum(r.crit for r in same) * 2 > n
        skill, k = Counter(r.skill or ("?" if r.odd_skill else "") for r in same).most_common(1)[0]
        if skill and k * 2 > n:
            e.data["skill"] = skill
            if name := icons.name(skill) if icons else None:
                e.data["skill_name"] = name
    return done

"""1인칭으로 이어진 영상 하나에서 그 선수가 한 영웅, 고른 특전, 스킬 사용을 모두 기록한다.

칸의 자리는 영웅마다 달라서 영상 전체를 한 번 훑은 다음에야 정해진다. 그래서 스킬 띠만 잘라 모아 두고 두 번 읽는다.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

import cv2
import numpy as np

from .abilities import Look, Use, drop_early_majors, find_uses, settle_perks, unmask
from .extra import extra, wait_begins
from .hud import abilities as hud
from .hud.abilities import IconFinder, NumberReader, TileState

HZ = 6.0
"""1초에 읽는 횟수. 이보다 드물면 짧게 끝나는 스킬을 놓친다."""
SURVEY = 1.0
"""칸의 자리와 그림을 살피는 간격(초)."""
NEAR, FAR = 3.0, 12.0
"""영웅을 정할 때 앞뒤로 보는 시간. 칸이 모두 대기 중이면 FAR까지 넓힌다."""
JOIN = 8.0
"""같은 영웅인데 이보다 짧게 끊겼으면 잇는다(초)."""
BEFORE = 10.0
PITCH = 78
"""이웃한 칸의 간격."""
SPECIAL = {"sojourn", "doctrine"}
"""그림을 모르는 칸이 켜지는 것과 쓰는 것이 다른 영웅. 독트린은 따로 정한 규칙으로 세고, 소전의 레일건은 칸만으로는
쏜 것과 에너지가 빠진 것을 구분할 수 없어 세지 않는다(조준점 아래의 에너지 숫자를 읽어야 한다)."""
INFUSE = "doctrine__1"
RECT = (-hud.X0, -856, 1920, 1080)
"""잘라 둔 띠를 원래 화면의 자리로 되돌리는 값."""
STRIP = (hud.X0, 856, hud.X1, 1016)


@dataclass(frozen=True)
class Column:
    x: int
    dy: int
    seen: int


@dataclass
class SkillLog:
    hero: str
    skill: str
    """'영웅__번호'. 그림을 알아보지 못하면 '영웅__x'이고, 이름은 data/skill_extra.json에 있다."""
    column: int
    use: Use


@dataclass
class PerkLog:
    t: float
    hero: str
    perk: str
    major: bool
    until: float | None = None
    """경기나 공수가 바뀌어 초기화된 때."""


@dataclass
class PovLog:
    heroes: list[tuple[float, float, str]] = field(default_factory=list)
    """(시작, 끝, 영웅)."""
    skills: list[SkillLog] = field(default_factory=list)
    perks: list[PerkLog] = field(default_factory=list)
    kits: dict[str, dict[str, int | None]] = field(default_factory=dict)
    """영웅마다 칸에 보인 스킬과, 충전식이면 가장 많았던 횟수. 한 번도 쓰지 않은 스킬도 있다."""


def strip_of(frame: np.ndarray) -> np.ndarray:
    """기준 크기(1920x1080)의 화면에서 스킬 띠를 자른다."""
    x0, y0, x1, y1 = STRIP
    return frame[y0:y1, x0:x1]


class PovReader:
    """strip을 시간 순서로 넣고 finish를 부른다."""

    def __init__(self, icons: IconFinder, perks: dict[str, list[tuple[str, np.ndarray]]], numbers: NumberReader):
        self.icons, self.perks, self.numbers = icons, perks, numbers
        self._t: list[float] = []
        self._jpg: list[bytes] = []
        self._found: list[tuple[float, int, int, str | None]] = []
        self._next = 0.0

    def feed(self, t: float, strip: np.ndarray, jpg: bytes | None = None) -> None:
        self._t.append(t)
        self._jpg.append(jpg if jpg is not None else cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        if t + 1e-6 >= self._next:
            self._next = t + SURVEY
            bar = hud.flatten(strip, RECT)
            for x, dy in hud.find_columns(hud.ready_scores(bar)[None]):
                self._found.append((t, x, dy, self.icons.find(bar, x, dy)))

    def finish(self) -> PovLog:
        log = PovLog()
        if not self._t:
            return log
        spans = hero_spans(self._found, self._t[-1])
        columns = {h: find_layout([f for f in self._found if _inside(spans, h, f[0])]) for h in {s[2] for s in spans}}
        log.heroes = spans
        t = np.array(self._t)
        # 특전은 영웅을 바꿨다 돌아와도 남으므로 구간이 아니라 영웅마다 모아서 정한다
        marks: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
        for a, b, h in spans:
            i0, i1 = np.searchsorted(t, (a, b))
            self._read(log, h, columns[h], range(int(i0), int(i1)), marks[h])
        log.perks = picks_of(marks)
        log.skills = drop_doubles(drop_cancelled(log.skills))
        mark_ends(log.skills)
        log.skills.sort(key=lambda s: s.use.t)
        return log

    def _look(self, hero: str, columns: list[Column], frames: range, marks: tuple[list, list]) -> list[list[Look]]:
        """한 영웅을 하는 동안 칸마다 본 것. 1초마다 본 특전은 marks에 붙인다."""
        looks: list[list[Look]] = [[] for _ in columns]
        crops: list[np.ndarray] = []
        cells = []
        due = 0.0
        for i in frames:
            strip = cv2.imdecode(np.frombuffer(self._jpg[i], np.uint8), cv2.IMREAD_COLOR)
            bar = hud.flatten(strip, RECT)
            row = []
            for c in columns:
                cell = hud.read_cell(bar, c.x, c.dy)
                row.append((cell, hud.read_charges(bar, c.x, c.dy)))
                crops.append(hud.number_crop(bar, c.x, c.dy))
            cells.append(row)
            if self._t[i] >= due and hero in self.perks:
                due = self._t[i] + SURVEY
                for m, k in zip(marks, hud.read_perks(strip, self.perks[hero], RECT)):
                    m.append((self._t[i], k))
        numbers = iter(self.numbers.read(crops))
        for i, row in zip(frames, cells):
            for j, (cell, charges) in enumerate(row):
                looks[j].append(Look(self._t[i], cell.state, cell.fill, next(numbers), charges))
        return looks

    def _read(self, log: PovLog, hero: str, columns: list[Column], frames: range, marks: tuple[list, list]) -> None:
        looks = [unmask(x) for x in washed(self._look(hero, columns, frames, marks))]
        uses = [find_uses(x) for x in looks]
        cut_by_ult(looks, uses)
        split_shared(looks, uses)
        first = len(log.skills)
        kit = log.kits.setdefault(hero, {})
        for k, most in seen_skills(hero, columns, looks, self._found).items():
            kit[k] = max(kit.get(k) or 0, most or 0) or None
        for j, c in enumerate(columns):
            names = [(t, k) for t, x, _, k in self._found if k and abs(x - c.x) <= 2 and k.startswith(hero + "__")]
            for u in uses[j]:
                near = _icon_for(names, u.t)
                if near and hero in extra()["names"] and near.rpartition("__")[2].startswith("p"):
                    near = None  # 공식 그림이 없는 스킬이 그 스킬을 바꾸는 특전의 그림과 닮아 보인 것이다
                if near or hero not in SPECIAL:
                    log.skills.append(SkillLog(hero, near or f"{hero}__x", j, u))
        fix_shifted(log.skills[first:], {j: {k for _, x, _, k in self._found if k and abs(x - c.x) <= 2 and k.startswith(hero + "__")} for j, c in enumerate(columns)})
        if hero == "doctrine":
            log.skills += infused_shots([x for x in log.skills if x.hero == hero and frames and self._t[frames[0]] <= x.use.t <= self._t[frames[-1]]])


def picks_of(marks: dict[str, tuple[list, list]]) -> list[PerkLog]:
    """영웅마다 1초 간격으로 읽은 (보조, 주요) 특전에서 고른 것들을 시간 순서로 만든다."""
    out = []
    for hero, (a, b) in marks.items():
        minor = settle_perks(a)
        for got, major in ((minor, False), (drop_early_majors(minor, settle_perks(b)), True)):
            out += [PerkLog(t, hero, k, major, end) for k, t, end in got]
    return sorted(out, key=lambda p: p.t)


def seen_skills(hero: str, columns: list[Column], looks: list[list[Look]], found: Iterable[tuple[float, int, int, str | None]], least: int = 3) -> dict[str, int | None]:
    """칸에 거듭 보인 스킬과, 충전식이면 가장 많았던 횟수."""
    out: dict[str, int | None] = {}
    for c, col in zip(columns, looks):
        charges = {round(x.t, 3): x.charges for x in col}
        seen = defaultdict(list)
        for t, x, _, k in found:
            if k and abs(x - c.x) <= 2 and k.startswith(hero + "__") and round(t, 3) in charges:
                seen[k].append(charges[round(t, 3)])
        for k, v in seen.items():
            if len(v) < least or hero in extra()["names"] and k.rpartition("__")[2].startswith("p"):
                continue  # 공식 그림이 없는 스킬이 특전의 그림과 닮아 보인 것이다
            n = Counter(x for x in v if x is not None)
            # 숫자 하나를 잘못 읽은 것이 가장 많은 횟수가 되지 않게 거듭 읽은 것만 쓴다
            many = max((x for x, m in n.items() if m >= least), default=None) if n.total() > 0.5 * len(v) else None
            out[k] = max(out.get(k) or 0, many or 0) or None
    return out


def _icon_for(names: list[tuple[float, str]], t: float) -> str | None:
    """특전으로 칸이 늘면 자리가 밀린다. 그래서 쓰기 직전에 보인 그림을 따르고, 한동안 없었으면 가장 가까운 것을 쓴다."""
    before = [n for n in names if t - BEFORE <= n[0] <= t + 0.1]
    return before[-1][1] if before else min(names, key=lambda n: abs(n[0] - t), default=(0, None))[1]


def fix_shifted(skills: list[SkillLog], seen: dict[int, set[str]]) -> None:
    """특전으로 자리가 밀리는 순간에는 이름을 잘못 붙이기 쉽다. 잰 대기시간이 그 칸에 있던 다른 스킬과 맞으면 바로잡는다."""
    times = defaultdict(list)
    for x in skills:
        if x.use.cooldown:
            times[x.skill].append(x.use.cooldown)
    usual = {k: float(np.median(v)) for k, v in times.items() if len(v) >= 3}
    for x in skills:
        cd = x.use.cooldown
        if len(seen.get(x.column, ())) < 2 or not cd or abs(cd - usual.get(x.skill, cd)) < 1.5:
            continue
        fits = [k for k in seen[x.column] if k in usual and abs(cd - usual[k]) < 0.5]
        if len(fits) == 1:
            x.skill = fits[0]


def mark_ends(skills: list[SkillLog]) -> None:
    """끝나야 대기시간이 도는 스킬은 켜진 칸이 가려져 끝난 때를 못 봐도, 돌아온 때에서 대기시간을 빼면 알 수 있다. 부스터로 나는 동안을 대기 중으로 적지 않게 한다."""
    for x in skills:
        u = x.use
        if extra()["waits"].get(x.skill) == "end" and u.until is None and u.back is not None and u.cooldown and not u.moves and u.back - u.cooldown - u.t > 0.4:
            u.until = round(u.back - u.cooldown, 2)
    known: dict[str, list[float]] = defaultdict(list)
    for x in skills:
        if x.use.cooldown and x.use.left is None:
            known[x.skill].append(x.use.cooldown)
    for x in skills:
        late_start(x.use, x.skill, known[x.skill])


def late_start(u: Use, skill: str, known: list[float]) -> None:
    """남은 시간이 그 스킬의 재사용 대기시간보다 길 수는 없다. 길게 적혔으면 대기가 도는 때를 이르게 본 것이니 끝나는 때에서 되짚는다."""
    end = max((e for a, e in u.moves if u.counted is None or a <= u.counted), default=None) if u.moves else u.back
    if end is None or u.left is not None or isinstance(extra()["waits"].get(skill), (int, float)):
        return
    wait = end - wait_begins(skill, u.t, u.until)
    size = {c: sum(abs(c - k) <= 0.15 for k in known) for c in known}
    usual = [c for c, n in size.items() if n >= max(3, len(known) * 0.15)]
    # 이르게 본 것이 여럿이면 그것도 한 무리가 된다. 바로 아래에 비슷하게 큰 무리가 있으면 그쪽이 진짜다
    usual = [c for c in usual if not any(0.25 < c - k <= 1.3 and size[k] >= size[c] * 0.5 for k in usual)]
    # 남은 초가 적힌 뒤에 돌기 시작했을 수는 없다
    usual = [c for c in usual if u.counted is None or end - c <= u.counted + 0.15]
    if not usual or any(abs(wait - c) <= 0.15 or c > wait and c - wait < 0.5 for c in usual):
        return
    over = min((wait - c for c in usual if c < wait), default=0.0)
    if not 0.15 < over <= (1.6 if u.counted else 0.6):
        return
    if u.until is not None or over <= 0.6 or extra()["waits"].get(skill) == "end":
        u.until = round((u.until or u.t) + over, 2)


def washed(looks: list[list[Look]]) -> list[list[Look]]:
    """죽을 때처럼 화면 전체가 팀 색으로 물들면 모든 칸이 켜진 것처럼 보인다. 그런 화면은 못 읽은 것으로 둔다."""
    if len(looks) < 3:
        return looks
    out = [list(c) for c in looks]
    for i, row in enumerate(zip(*looks)):
        if all(x.state is TileState.ACTIVE for x in row):
            for c, x in zip(out, row):
                c[i] = Look(x.t, None, None, None, None)
    return out


def cut_by_ult(looks: list[list[Look]], uses: list[list[Use]]) -> None:
    """궁극기를 켜면 스킬이 바로 차기도 한다(브리기테의 방패 밀쳐내기). 쓰자마자 궁극기를 켜면 대기 중인 모습이 없고 잠깐 켜진 칸만 보인다.

    궁극기를 켜는 동안에는 모든 칸이 함께 막힌다. 그 바로 앞에서 켜졌던 칸이 스킬을 쓴 것이다.
    """
    if len(looks) < 2 or not looks[0]:
        return

    def closed(i: int) -> bool:
        states = [c[i].state for c in looks]
        return sum(s is TileState.BLOCKED for s in states) >= max(len(looks) - 1, 2) and all(s in (TileState.BLOCKED, None) for s in states) and not any(c[i].number for c in looks)

    shut = [closed(i) for i in range(len(looks[0]))]
    for i in range(1, len(shut) - 1):
        if not (shut[i] and shut[i + 1]) or shut[i - 1]:
            continue
        t = looks[0][i].t
        for c, us in zip(looks, uses):
            lit = [x.t for x in c[max(i - 12, 0) : i] if x.state is TileState.ACTIVE and x.t > t - 2]
            if not lit or lit[-1] < t - 0.5 or t - lit[0] > 0.8 or any(-0.3 <= t - u.t <= 2 for u in us):
                continue
            # 대기가 끝나며 번쩍인 칸이 다른 스킬 때문에 막힌 것과 가린다. 쓴 것이면 켜지기 바로 앞에 쓸 수 있던 칸이다
            before = [x for x in c[max(i - 12, 0) : i] if lit[0] - 1.2 <= x.t < lit[0]]
            if not any(x.state is TileState.READY for x in before[-3:]) or any(x.number for x in before):
                continue
            after = next((x for x in c[i:] if x.state is not TileState.BLOCKED and x.state is not None), None)
            if after is None or after.t - t > 2 or after.number:
                continue
            us.append(Use(round(lit[0], 2), until=round(t, 2), back=round(after.t, 2)))
            us.sort(key=lambda u: u.t)


def drop_cancelled(skills: list[SkillLog]) -> list[SkillLog]:
    """조준만 하고 취소한 것(그림자 밟기, 음파 화살)은 쓴 것이 아니다. 늘 대기시간이 생기는 스킬인데 켜졌다가 그냥 쓸 수 있게 돌아왔다."""
    share: dict[str, list[bool]] = defaultdict(list)
    for x in skills:
        if x.use.left is None:
            share[x.skill].append(x.use.cooldown is not None)

    def cancelled(x: SkillLog) -> bool:
        u, v = x.use, share.get(x.skill, [])
        if x.skill not in extra()["aimed"]:
            return False
        return u.cooldown is None and u.left is None and u.until is not None and u.back is not None and u.back - u.until <= 0.3 and len(v) >= 4 and np.mean(v) >= 0.6

    return [x for x in skills if not cancelled(x)]


def drop_doubles(skills: list[SkillLog]) -> list[SkillLog]:
    """특전을 고르면 칸이 하나 늘며 옆으로 밀린다. 그때 돌던 스킬은 두 칸에서 한 번씩 세어지므로 먼저 센 것만 남긴다."""


    def again(x: Use, y: Use) -> bool:
        # 옆 칸에서는 아직 대기 중인데 이 칸이 번쩍였을 뿐이면 돌아온 때도 남은 초도 없다
        bare = x.cooldown is None and x.back is None and y.back is not None and x.t < y.back - 1.5
        return x.left is None and y.left is None and (x.t - y.t < 1.5 or bare)

    out: list[SkillLog] = []
    for x in sorted(skills, key=lambda s: s.use.t):
        if any(y.skill == x.skill and y.column != x.column and again(x.use, y.use) for y in out[-6:]):
            continue
        out.append(x)
    return out


def infused_shots(skills: list[SkillLog]) -> list[SkillLog]:
    """독트린의 주입은 다음에 쓰는 것을 강화한다. 주입이 빠질 때 다른 스킬을 쓰지 않았으면 무기를 쏜 것이다."""
    others = [x.use.t for x in skills if x.skill != INFUSE]
    return [
        SkillLog("doctrine", "doctrine__x", x.column, Use(x.use.t)) for x in skills
        if x.skill == INFUSE and not any(abs(t - x.use.t) <= 0.7 for t in others)
    ]


def split_shared(looks: list[list[Look]], uses: list[list[Use]]) -> None:
    """두 스킬이 충전을 함께 쓰면(자리야의 두 방벽) 횟수가 같이 줄어든다. 쓴 쪽은 칸이 팀 색으로 켜지고 다른 쪽은 막히므로 쓴 쪽만 남긴다."""

    def score(j: int, t: float) -> int:
        near = [x.state for x in looks[j] if t - 0.2 <= x.t <= t + 0.6]
        return sum(s in (TileState.ACTIVE, TileState.COOLING) for s in near) - sum(s is TileState.BLOCKED for s in near)

    charged = [j for j, u in enumerate(uses) if any(x.left is not None for x in u)]
    for a in charged:
        for b in charged:
            if b <= a:
                continue
            pairs = [(x, y) for x in uses[a] for y in uses[b] if abs(x.t - y.t) <= 0.35 and x.left == y.left]
            if len(pairs) < 0.7 * min(len(uses[a]), len(uses[b])):
                continue
            for x, y in pairs:
                j, u = (b, y) if score(a, x.t) >= score(b, y.t) else (a, x)
                if u in uses[j]:
                    uses[j].remove(u)


def _inside(spans: list[tuple[float, float, str]], hero: str, t: float) -> bool:
    return any(h == hero and a <= t < b for a, b, h in spans)


def hero_spans(found: Iterable[tuple[float, int, int, str | None]], end: float) -> list[tuple[float, float, str]]:
    """칸의 그림으로 언제 어떤 영웅이었는지 정한다. (시작, 끝, 영웅)."""
    known = [(t, k.rpartition("__")[0]) for t, _, _, k in found if k]
    if not known:
        return []
    ts, hs = np.array([t for t, _ in known]), [h for _, h in known]
    grid = np.arange(0, end + 0.5, 0.5)
    who: list[str | None] = []
    for g in grid:
        for reach in (NEAR, FAR):
            m = np.abs(ts - g) <= reach
            if m.any():
                break
        # 앞뒤 영웅이 섞이는 바뀌는 순간에는 가까운 것을 더 쳐준다
        votes: Counter = Counter()
        for k in np.flatnonzero(m):
            t, h = ts[k], hs[k]
            votes[h] += 1 / (0.5 + abs(t - g))
        who.append(votes.most_common(1)[0][0] if votes else None)
    out: list[tuple[float, float, str]] = []
    for g, h in zip(grid.tolist(), who):
        if h is None:
            continue
        if out and out[-1][2] == h and g - out[-1][1] < 1e-6:
            out[-1] = (out[-1][0], g + 0.5, h)
        else:
            out.append((g, g + 0.5, h))
    # 죽거나 다시 보기가 나오는 동안 칸이 안 보여 끊긴 것은 같은 영웅이 이어진 것이다
    joined: list[tuple[float, float, str]] = []
    for s in (s for s in out if s[1] - s[0] >= 1.5):
        if joined and joined[-1][2] == s[2] and s[0] - joined[-1][1] <= JOIN:
            joined[-1] = (joined[-1][0], s[1], s[2])
        else:
            joined.append(s)
    return joined


def find_layout(found: list[tuple[float, int, int, str | None]]) -> list[Column]:
    """한 영웅의 칸들. 거듭 나온 자리만 남기고, 한 번도 준비된 적 없는 가운데 칸은 간격으로 채운다."""
    left = Counter((x, dy) for _, x, dy, _ in found)
    floor = max(2, 0.01 * len({t for t, *_ in found}))
    out: list[Column] = []
    while left:
        x = max(left, key=lambda p: sum(n for q, n in left.items() if abs(q[0] - p[0]) <= 2))[0]
        near = {q: n for q, n in left.items() if abs(q[0] - x) <= 2}
        n = sum(near.values())
        if n < floor:
            break
        cx, cy = (int(round(sum(q[k] * m for q, m in near.items()) / n)) for k in (0, 1))
        out.append(Column(cx, cy, n))
        left = {q: m for q, m in left.items() if abs(q[0] - cx) >= PITCH - 10}
    out.sort(key=lambda c: c.x)
    full = out[:1]
    for c in out[1:]:
        a = full[-1]
        steps = round((c.x - a.x) / PITCH)
        for k in range(1, steps):
            full.append(Column(round(a.x + (c.x - a.x) * k / steps), round(a.dy + (c.dy - a.dy) * k / steps), 0))
        full.append(c)
    return full


def perk_icons(keys: list[str], masks: np.ndarray) -> dict[str, list[tuple[str, np.ndarray]]]:
    """영웅마다의 특전 그림."""
    out: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for k, m in zip(keys, masks):
        hero, _, n = k.rpartition("__")
        if hero and n.startswith("p"):
            out[hero].append((k, m.astype(np.float32) / 255))
    return dict(out)

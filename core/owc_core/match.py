"""한 경기를 여러 선수의 시점으로 녹화한 영상들을 저절로 하나로 합친다.

1. 소리로 시계를 맞추고, 같은 경기가 아닌 영상은 뺀다 (clocks)
2. 경기 전체가 담긴 영상 하나에서 상단 정보를 읽는다 (analyze)
3. 영상마다 누구의 시점인지, 스킬과 특전, 체력 숫자를 읽는다
4. 하나로 합쳐(truth) 영상마다 제 시계로 된 결과를 만든다
"""

from __future__ import annotations

import os
import pickle
import re
import threading
import time
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from .analyze import Cancelled, FitSpan, HudNotFound, Progress, Readers, analyze, find_fits, grab_many, _fit_at, _visible
from .clocks import Clock, Piece, Whole, align, listen
from .hearing import present
from .hud.abilities import NumberReader
from .hud.healthbar import find_pov
from .hud.layout import load_profile
from .hud.numbers import charge_crops, health_crop
from .hud.ocr import OcrUnavailable, prepare, shared_ocr
from .hud.skill_icons import SkillIcons
from .hud.text import likeness, vote_name
from .meters import charge_line, health_line
from .pov import HZ as STRIP_HZ
from .pov import IconFinder, PovLog, PovReader, perk_icons, strip_of
from .schema import (
    SLOTS, AnalysisResult, HealthLine, HealthSlot, HealthTrack, PerkPick, Roster, SkillUse, ValueLine, VideoInfo, ViewKind, WeaponCharge,
)
from .truth import merge, result_for
from .video import VideoError, probe, sample

NUMBER_HZ = 20.0
WHO_EVERY = 2.0
"""누구 시점인지 살피는 간격(초)."""
TAG_EVERY = 20.0
"""왼쪽 아래 이름표를 읽는 간격(초)."""
FEW = 5
"""밑줄을 이보다 적게 봤으면 한 선수를 따라간 영상이 아니다."""
STEADY = 3
"""밑줄이 이만큼 이어서 같은 칸이어야 믿는다. 한두 번은 잘못 본 것이다."""
AWAY = 45.0
"""밑줄이 이보다 오래 안 보였으면 그 사이에 다른 선수가 앉았을 수 있다(초)."""
TWICE = 0.8
"""함께 본 때의 이만큼이 같은 칸이면 같은 선수의 영상이 둘인 것이다."""
HINT = 0.6
"""파일 이름의 낱말이 이름표와 이만큼 닮았으면 그 낱말을 이름으로 쓴다. 글자 인식은 한두 글자를 틀린다."""
BREAK = 3.0
"""시계가 한 번에 이보다 많이 건너뛰면 그 사이에 선수가 빠져 있던 것이다(초)."""
VIDEO_EXT = frozenset((".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv", ".wmv"))
CACHE = 1
"""시점 읽는 방법이 바뀌면 올린다. 중간에 멈춘 일을 이어서 할 때 옛것을 쓰지 않는다."""


class NotOneMatch(RuntimeError):
    """영상들이 한 경기의 여러 시점이 아닐 때."""


@dataclass
class ViewRead:
    """영상 하나에서 읽은 것. 때는 그 영상의 시계다."""

    log: PovLog
    health: HealthLine
    charge: ValueLine
    under: list[tuple[float, int]] = field(default_factory=list)
    """(때, 상단에서 밑줄이 그어진 칸)."""
    tags: list[str] = field(default_factory=list)
    """왼쪽 아래 이름표를 읽은 글자들."""


@dataclass
class Match:
    results: dict[str, AnalysisResult]
    """영상 파일마다의 결과."""
    names: dict[str, str]
    """영상 파일마다의 선수."""
    left_out: dict[str, str]
    """뺀 영상과 까닭."""


def videos_in(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT)


# ---------------------------------------------------------------- 시점 하나 읽기


@dataclass(frozen=True)
class _View:
    path: str
    fits: tuple[FitSpan, ...]
    skill_number: str
    readers: Readers
    keep: str | None
    """다 읽은 것을 적어 둘 파일."""


def read_view(v: _View, tick: Callable[[float], bool]) -> ViewRead:
    """영상을 한 번만 풀면서 스킬 띠, 체력 숫자, 밑줄을 함께 모은다. tick은 지금 때를 받고, 거짓을 돌려주면 멈춘다."""
    icons = SkillIcons.load()
    if icons is None:
        raise HudNotFound("스킬 그림 자료가 없어 스킬을 읽을 수 없습니다")
    pov = PovReader(IconFinder(icons.keys, icons.masks), perk_icons(icons.keys, icons.masks), NumberReader(Path(v.skill_number)))
    crops, pairs, hp, charge, under = [], [], [], [], []
    times: list[float] = []
    tags: list[str] = []
    try:
        ocr = shared_ocr()
    except OcrUnavailable:
        ocr = None

    def flush() -> None:
        if crops:
            got = iter(v.readers.health.read([c for c in crops if c is not None])) if v.readers.health else iter(())
            hp.extend(next(got, None) if c is not None else None for c in crops)
        if pairs and v.readers.charge:
            charge.extend(v.readers.charge.read(pairs))
        crops.clear()
        pairs.clear()

    n6 = look = named = 0
    for t, frame in sample(Path(v.path), NUMBER_HZ, threads=4):
        fit = _fit_at(list(v.fits), t)
        if t + 1e-6 >= n6 / STRIP_HZ:
            n6 = int(t * STRIP_HZ + 1e-6) + 1
            pov.feed(t, strip_of(_plain(frame, fit)))
        times.append(t)
        crops.append(health_crop(frame, fit))
        pairs.append(charge_crops(frame, fit.rect))
        if t + 1e-6 >= look * WHO_EVERY:
            look = int(t / WHO_EVERY + 1e-6) + 1
            if (i := find_pov(frame, fit)) is not None:
                under.append((t, i))
                if ocr and t >= named * TAG_EVERY:
                    named = int(t / TAG_EVERY) + 1
                    box = load_profile(fit.profile).bottom_left["pov_name"]
                    if fit.holds(fit.bottom_left, box):
                        tags.append(ocr.text(prepare(fit.crop(frame, fit.bottom_left, box, 3))))
            if not tick(t):
                raise Cancelled()
        if len(crops) >= 256:
            flush()
    flush()
    log = pov.finish()
    out = ViewRead(log, health_line(list(zip(times, hp))), charge_line(list(zip(times, charge))), under, tags)
    if v.keep:
        tmp = Path(v.keep + ".tmp")
        tmp.write_bytes(pickle.dumps(out))
        tmp.replace(v.keep)
    return out


def _plain(frame: np.ndarray, fit) -> np.ndarray:
    """게임 화면만 1920x1080으로. 스킬 띠의 자리는 이 크기에서 정해져 있다."""
    x, y, w, h = fit.rect
    if (x, y, w, h) == (0, 0, 1920, 1080) and frame.shape[:2] == (1080, 1920):
        return frame
    return cv2.resize(frame[y : y + h, x : x + w], (1920, 1080), interpolation=cv2.INTER_LINEAR)


def _begin(done, stop) -> None:
    global _share
    cv2.setNumThreads(1)
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    _share = (done, stop)


def _one(i: int, v: _View) -> ViewRead:
    done, stop = _share

    def tick(t: float) -> bool:
        done[i] = t
        return not stop.is_set()

    return read_view(v, tick)


def _read_views(views: dict[int, _View], lengths: dict[int, float], workers: int, say: Callable[[float], None], cancel: threading.Event | None) -> dict[int, ViewRead]:
    ctx = get_context("spawn")
    done, stop = ctx.Array("d", max(views, default=0) + 1), ctx.Event()
    ex = ProcessPoolExecutor(min(workers, len(views)) or 1, mp_context=ctx, initializer=_begin, initargs=(done, stop))
    total = sum(lengths[i] for i in views) or 1.0
    try:
        # 긴 것부터 해야 마지막에 하나만 오래 남지 않는다
        jobs = {i: ex.submit(_one, i, views[i]) for i in sorted(views, key=lambda i: -lengths[i])}
        while not all(j.done() for j in jobs.values()):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            if bad := next((j for j in jobs.values() if j.done() and j.exception()), None):
                raise bad.exception()
            say(sum(lengths[i] if jobs[i].done() else 0.97 * min(done[i], lengths[i]) for i in views) / total)
            time.sleep(0.2)
        return {i: j.result() for i, j in jobs.items()}
    finally:
        stop.set()
        ex.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------- 시계 옮기기


def to_common(v: ViewRead, clock: Clock) -> ViewRead:
    """그 영상의 때로 적힌 것을 기준 시계로."""
    c = lambda t: None if t is None else round(clock.common(t), 3)  # noqa: E731
    uses = [
        replace(s, use=replace(
            s.use, t=c(s.use.t), until=c(s.use.until), back=c(s.use.back), counted=c(s.use.counted),
            gains=type(s.use.gains)(c(g) for g in s.use.gains), moves=type(s.use.moves)((c(a), c(b)) for a, b in s.use.moves),
        )) for s in v.log.skills
    ]
    log = PovLog(
        heroes=[x for a, b, h in v.log.heroes for x in _over_breaks(clock, a, b, h)],
        skills=uses, perks=[replace(p, t=c(p.t), until=c(p.until)) for p in v.log.perks], kits=v.log.kits,
    )
    return ViewRead(log, _line(v.health, clock), _line(v.charge, clock), [(c(t), i) for t, i in v.under], v.tags)


def believable(v: ViewRead) -> ViewRead:
    """275를 725로 읽는 것처럼 숫자가 뒤바뀐 최대 체력을 모름으로 돌린다. 그 영웅에게 흔한 값의 두 배가 넘는 값이 드물게 나온 것이다."""
    x = v.health
    spent: dict[str, Counter] = {}
    ends = [*x.at[1:], x.at[-1] if x.at else 0.0]
    who = [next((h for a, b, h in v.log.heroes if a <= t < b), None) for t in x.at]
    for t, e, now, full, h in zip(x.at, ends, x.now, x.full, who):
        if h and now >= 0:
            spent.setdefault(h, Counter())[full] += e - t
    odd = {(h, f) for h, c in spent.items() for f, s in c.items() if f > 2 * c.most_common(1)[0][0] and (s < 0.05 * c.total() or s < 10 and 4 * s < c.total())}
    bad = [(h, f) in odd for h, f in zip(who, x.full)]
    return replace(v, health=HealthLine(at=x.at, now=[-1 if b else n for b, n in zip(bad, x.now)], full=[0 if b else f for b, f in zip(bad, x.full)]))


def _over_breaks(clock: Clock, a: float, b: float, hero: str) -> list[tuple[float, float, str]]:
    """선수가 빠져 있던 동안은 그 영웅을 한 것이 아니므로 나눈다."""
    return [(clock.common(max(a, x) + 1e-3), clock.common(min(b, y) - 1e-3), hero) for x, y, _, _ in _chapters(clock) if max(a, x) + 0.01 < min(b, y)]


def _chapters(clock: Clock) -> list[tuple[float, float, float, float]]:
    """크게 건너뛴 곳에서만 나눈 (시작, 끝, 시작의 어긋남, 끝의 어긋남). 때는 그 영상의 시계."""
    out: list[tuple[float, float, float, float]] = []
    for p in clock.pieces:
        if out and abs(p.shift - out[-1][3]) <= BREAK:
            out[-1] = (out[-1][0], p.end, out[-1][2], p.shift)
        else:
            out.append((p.start, p.end, p.shift, p.shift))
    return out


def _line(x: HealthLine | ValueLine, clock: Clock):
    """값이 바뀐 때의 기록. 빠져 있던 동안은 모름으로 둔다."""
    keys = [k for k in type(x).model_fields if k != "at"]
    rows = [(clock.common(t), *(getattr(x, k)[i] for k in keys)) for i, t in enumerate(x.at)]
    rows += [(b + e, *(-1 if n == 0 else 0 for n in range(len(keys)))) for _, b, _, e in _chapters(clock)[:-1]]
    rows.sort(key=lambda r: r[0])
    kept = [r for i, r in enumerate(rows) if not i or r[0] > rows[i - 1][0]]
    return type(x)(at=[round(r[0], 3) for r in kept], **{k: [r[n + 1] for r in kept] for n, k in enumerate(keys)})


class _Own:
    """기준 시계의 결과를 한 영상의 시계로 옮긴다."""

    def __init__(self, clock: Clock, duration: float):
        self.clock, self.duration = clock, duration
        self.parts = [(a, min(b, duration), a + s, min(b, duration) + e) for a, b, s, e in _chapters(clock)]
        """(이 영상의 시작, 끝, 기준 시계의 시작, 끝)."""

    def at(self, t: float) -> float | None:
        got = self.clock.own(t)
        return None if got is None or not 0 <= got <= self.duration else round(got, 3)

    def near(self, t: float, part: tuple[float, float, float, float]) -> float:
        """part 안으로 끌어온 때."""
        a, b, x, y = part
        if t <= x:
            return a
        if t >= y:
            return b
        got = self.clock.own(t)
        if got is None:
            # 녹화가 잠깐 건너뛴 사이다. 건너뛴 자리로 모은다
            got = min((p.start for p in self.clock.pieces if p.start + p.shift > t), default=b)
        return round(min(max(got, a), b), 3)

    def spans(self, start: float, end: float) -> list[tuple[float, float]]:
        return [(self.near(start, p), self.near(end, p)) for p in self.parts if start < p[3] and end > p[2]]

    def part_of(self, t: float) -> tuple[float, float, float, float] | None:
        return next((p for p in self.parts if p[2] <= t < p[3]), None)


def to_own(r: AnalysisResult, clock: Clock, info: VideoInfo) -> AnalysisResult:
    """기준 시계로 된 결과를 이 영상의 시계로. 이 영상에 없는 동안의 일은 빠진다."""
    o = _Own(clock, info.duration)
    out = r.model_copy(deep=True)
    out.video = info

    out.frames, last = [], None
    for f in r.frames:
        t, part = o.at(f.t), o.part_of(f.t)
        if t is None or out.frames and t <= out.frames[-1].t:
            continue
        out.frames.append(f.model_copy(deep=True, update={"t": t, "jump": f.jump or last is not None and part is not last}))
        last = part

    def cut(items: Sequence, names: tuple[str, str] = ("start", "end")) -> list:
        return [x.model_copy(update=dict(zip(names, s))) for x in items for s in o.spans(x.start, x.end) if s[1] > s[0]]

    out.views = sorted(cut(r.views), key=lambda v: v.start)
    out.statuses = None if r.statuses is None else sorted(cut(r.statuses), key=lambda s: s.start)
    out.rosters = []
    for x in sorted(cut(r.rosters), key=lambda x: x.start):
        if out.rosters and out.rosters[-1].names == x.names and out.rosters[-1].end >= x.start - 0.5:
            out.rosters[-1].end = x.end
        else:
            out.rosters.append(x)
    out.events = [e.model_copy(update={"t": t}) for e in r.events if (t := o.at(e.t)) is not None]
    kept = {e.id for e in out.events}
    out.segments = []
    for s in r.segments:
        for n, (a, b) in enumerate(x for x in o.spans(s.start, s.end) if x[1] > x[0]):
            out.segments.append(s.model_copy(update={"start": a, "end": b, "id": s.id if not n else f"{s.id}-{n}", "events": [e for e in s.events if e in kept]}))
    out.segments.sort(key=lambda s: s.start)
    out.skills = [_skill(u, o, p, t) for u in r.skills if (t := o.at(u.t)) is not None and (p := o.part_of(u.t))]
    out.perks = [
        k for x in r.perks for p in o.parts if x.t < p[3] and (x.until is None or x.until > p[2])
        for k in [_perk(x, o, p)]
    ]
    out.perks.sort(key=lambda k: k.t)
    out.charges = [WeaponCharge(slot=c.slot, hero=c.hero, name=c.name, **_changes(c.at, [(v,) for v in c.value], (-1,), o, ("value",))) for c in r.charges]
    out.health = _health(r.health, o) if r.health else None
    out.heard, out.commentary = None, []
    return out


def _skill(u: SkillUse, o: _Own, p: tuple[float, float, float, float], t: float) -> SkillUse:
    n = lambda x: None if x is None else o.near(x, p)  # noqa: E731
    return u.model_copy(update={
        "t": t, "until": n(u.until), "back": n(u.back), "gains": [n(g) for g in u.gains if g < p[3]], "moves": [(n(a), n(b)) for a, b in u.moves if a < p[3]],
    })


def _perk(x: PerkPick, o: _Own, p: tuple[float, float, float, float]) -> PerkPick:
    gone = p is not o.parts[-1]
    return x.model_copy(update={"t": o.near(x.t, p), "until": o.near(x.until, p) if x.until is not None else p[1] if gone else None})


def _changes(at: list[float], rows: list[tuple], unknown: tuple, o: _Own, names: tuple[str, ...], ticks: float | None = None) -> dict:
    """'그때부터의 값' 기록을 조각마다 옮긴다. 조각이 시작할 때의 값도 적는다."""
    out: list[tuple[float, tuple]] = []
    for p in o.parts:
        i = bisect_right(at, p[2])
        got = [(p[0], rows[i - 1] if i else unknown)] + [(o.near(t, p), v) for t, v in zip(at[i:], rows[i:]) if t < p[3]]
        out += got
    kept: list[tuple[float, tuple]] = []
    for t, v in out:
        if ticks:
            t = int(np.ceil(t * ticks - 1e-6))
        if kept and kept[-1][0] >= t:
            kept[-1] = (kept[-1][0], v)
        elif not kept or kept[-1][1] != v:
            kept.append((t, v))
    return {"at": [t for t, _ in kept], **{k: [v[n] for _, v in kept] for n, k in enumerate(names)}}


def _health(h: HealthTrack, o: _Own) -> HealthTrack:
    slots = []
    for x in h.slots:
        pools, full = x.pools or [(0, 0, 0)] * len(x.at), x.full or [0] * len(x.at)
        got = _changes([k / h.hz for k in x.at], list(zip(x.hp, pools, full)), (-1, (0, 0, 0), 0), o, ("hp", "pools", "full"), h.hz)
        slots.append(HealthSlot(at=got["at"], hp=got["hp"], pools=got["pools"] if x.pools else [], full=got["full"] if x.full else []))
    return HealthTrack(hz=h.hz, slots=slots)


# ---------------------------------------------------------------- 전체 과정


def seats_of(v: ViewRead) -> list[tuple[float, float, int]]:
    """이 영상의 선수가 앉아 있던 (처음 본 때, 마지막으로 본 때, 칸)들. 경기마다 진영이 바뀐다."""
    runs: list[list] = []
    for t, i in v.under:
        if runs and runs[-1][2] == i and t - runs[-1][1] <= AWAY:
            runs[-1][1], runs[-1][3] = t, runs[-1][3] + 1
        else:
            runs.append([t, t, i, 1])
    out: list[tuple[float, float, int]] = []
    for a, b, i, n in runs:
        if n < STEADY:
            continue
        if out and out[-1][2] == i and a - out[-1][1] <= AWAY:
            out[-1] = (out[-1][0], b, i)
        else:
            out.append((a, b, i))
    return out


def _seat(seats: list[tuple[float, float, int]], t: float) -> int | None:
    return next((i for a, b, i in seats if a <= t <= b), None)


def same_player(a: ViewRead, b: ViewRead) -> bool:
    """때는 둘 다 기준 시계여야 한다."""
    seats = seats_of(b)
    both = [(i, j) for t, i in a.under if (j := _seat(seats, t)) is not None]
    return len(both) >= FEW and sum(i == j for i, j in both) >= TWICE * len(both)


def name_of(v: ViewRead, base: AnalysisResult, file: str, others: Sequence[str]) -> str:
    """이름표에서 읽은 이름. 파일 이름에 닮은 낱말이 있으면 그것을 쓴다. 다른 영상에도 있는 낱말은 경기 제목이다."""
    read = vote_name(v.tags)[0]
    if read is None:
        seen = Counter(n for t, i in v.under if (r := base.roster_at(t)) and (n := r.names[i]))
        read = seen.most_common(1)[0][0] if seen else None
    words = lambda x: re.findall(r"[^\W_]{2,}", Path(x).stem)  # noqa: E731
    common = {w.lower() for x in others for w in words(x)}
    mine = [w for w in words(file) if w.lower() not in common]
    if read is None:
        return mine[0] if mine else Path(file).stem
    best = max(mine, key=lambda w: likeness(w, read), default=None)
    return best if best and likeness(best, read) >= HINT else read


def rosters_of(views: dict[str, ViewRead], base: AnalysisResult) -> list[Roster]:
    """누가 어느 칸에 있었는지를 영상마다의 밑줄로 정한다. 상단의 작은 이름만 읽어서는 한두 명만 바뀐 것을 놓친다.

    views의 때는 기준 시계다. 영상이 없는 칸은 상단에서 읽은 이름을 그대로 둔다.
    """
    seats = {n: seats_of(v) for n, v in views.items()}
    # 칸의 주인이 바뀐 것은 앞사람을 마지막으로 본 때와 뒷사람을 처음 본 때 사이다. 가장 적은 때로 모두를 설명한다
    gaps = []
    for s in range(SLOTS):
        row = sorted((a, b, n) for n, v in seats.items() for a, b, i in v if i == s)
        gaps += [(x[1], max(y[0], x[1])) for x, y in zip(row, row[1:]) if x[2] != y[2]]
    starts = [r.start for r in base.rosters] + [v.end for v in base.views if v.kind is ViewKind.NO_GAME]
    marks: list[float] = []
    for a, b in sorted(gaps, key=lambda g: g[1]):
        if marks and marks[-1] >= a:
            continue
        inside = [x for x in starts if a <= x <= b]
        marks.append(inside[0] if inside else b)
    edges = [0.0, *marks, max(base.video.duration, marks[-1] if marks else 0.0)]
    out = []
    for a, b in zip(edges, edges[1:]):
        old = base.roster_at((a + b) / 2)
        names = list(old.names) if old else [None] * SLOTS
        for s in range(SLOTS):
            time_in = {n: sum(min(y, b) - max(x, a) for x, y, i in v if i == s and x < b and y > a) for n, v in seats.items()}
            if time_in and max(time_in.values()) > 0:
                names[s] = max(time_in, key=time_in.get)
        # 영상이 없는 칸에 다른 칸의 선수가 남아 있으면 틀린 이름이다
        placed = {n for n in names if n in views}
        names = [n if n is None or n in views or not any(likeness(n, k) >= HINT for k in placed) else None for n in names]
        out.append(Roster(start=a, end=b, names=names, team_left=old.team_left if old else None, team_right=old.team_right if old else None))
    return out


def _fits_for(path: Path, info: VideoInfo, base: AnalysisResult, first: VideoInfo) -> list[FitSpan]:
    """기준 영상에서 찾은 틀이 맞으면 그대로 쓴다. 안 맞으면 새로 찾는다."""
    fits = [FitSpan.model_validate(s) for s in base.hud_fit["spans"]]
    if (info.width, info.height) == (first.width, first.height) and len({str(f.fit) for f in fits}) == 1:
        frames = grab_many(path, [info.duration * (k + 0.5) / 8 for k in range(8)])
        if sum(_visible(fits[0].fit, f) for f in frames) >= 4:
            return [FitSpan(start=0.0, end=info.duration, fit=fits[0].fit)]
    return find_fits(path, info)


def default_views() -> int:
    """함께 읽을 영상 수. 하나가 1GB쯤 쓴다."""
    return max(min((os.cpu_count() or 4) // 4, 4), 1)


def analyze_match(
    paths: Sequence[Path], readers: Readers, skill_number: Path, names: dict[str, str] | None = None, *,
    progress: Progress | None = None, cancel: threading.Event | None = None, workers: int | None = None, cache: Path | None = None,
) -> Match:
    """영상들을 한 경기로 합친다. cache를 주면 읽은 것을 적어 두었다가, 중간에 멈춰도 이어서 한다."""
    say = progress or (lambda *_: None)
    check = lambda: cancel is not None and cancel.is_set()  # noqa: E731
    if names is None:
        icons = SkillIcons.load()
        names = dict(zip(icons.keys, icons.names)) if icons else {}
    paths = [Path(p).absolute() for p in paths]
    infos = {p: probe(p) for p in paths}
    if len({i.fingerprint for i in infos.values()}) < 2:
        raise NotOneMatch("여러 시점을 합치려면 서로 다른 영상이 둘 이상 있어야 합니다")
    left_out: dict[str, str] = {}
    seen: dict[str, Path] = {}
    for p in list(paths):
        if (f := infos[p].fingerprint) in seen:
            left_out[str(p)] = f"{seen[f].name}과 같은 영상입니다"
            paths.remove(p)
        seen.setdefault(f, p)
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    def kept(name: str) -> Path | None:
        return cache / f"{name}-{CACHE}.pkl" if cache else None

    # 1. 시계
    ref = reference({p: infos[p].duration for p in paths})
    clocks = _clocks(paths, ref, infos, lambda x: say(0.12 * x, "소리로 시점들의 시간을 맞추는 중"), check, kept)
    for p in list(paths):
        if clocks[p] is None:
            left_out[str(p)] = "다른 경기의 영상입니다"
            paths.remove(p)
    if len(paths) < 2:
        raise NotOneMatch("같은 경기를 찍은 영상을 둘 이상 찾지 못했습니다")

    # 2. 상단 정보
    file = kept(f"top-{infos[ref].fingerprint}")
    if file and file.is_file():
        base = AnalysisResult.model_validate_json(file.read_text(encoding="utf-8"))
    else:
        base = analyze(ref, replace(readers, ear=None), progress=lambda x, s: say(0.12 + 0.33 * x, f"경기 전체: {s}"), cancel=cancel)
        if file:
            file.write_text(base.model_dump_json(), encoding="utf-8")

    # 3. 시점마다
    reads: dict[int, ViewRead] = {}
    todo: dict[int, _View] = {}
    for i, p in enumerate(paths):
        if check():
            raise Cancelled()
        file = kept(f"view-{infos[p].fingerprint}")
        if file and file.is_file():
            reads[i] = pickle.loads(file.read_bytes())
        else:
            todo[i] = _View(str(p), tuple(_fits_for(p, infos[p], base, infos[ref])), str(skill_number), replace(readers, ult=None, heroes=None, ear=None, lag=None), str(file) if file else None)
    if todo:
        lengths = {i: infos[p].duration for i, p in enumerate(paths)}
        reads |= _read_views(todo, lengths, workers or default_views(), lambda x: say(0.45 + 0.5 * x, f"시점마다 스킬과 체력을 읽는 중 ({len(todo)}개)"), cancel)

    # 4. 합치기
    say(0.95, "하나로 합치는 중")
    views: dict[str, ViewRead] = {}
    who: dict[Path, str] = {}
    for i, p in sorted(enumerate(paths), key=lambda x: -infos[x[1]].duration):
        v = to_common(believable(reads[i]), clocks[p])
        if len(v.under) < FEW or not v.log.heroes:
            left_out[str(p)] = "한 선수를 계속 따라간 1인칭 영상이 아닙니다"
        elif twin := next((n for n, o in views.items() if same_player(v, o)), None):
            left_out[str(p)] = f"{twin}의 시점이 이미 있습니다"
        else:
            name = name_of(v, base, p.name, [q.name for q in paths if q != p])
            while name in views:
                name += "'"
            views[name], who[p] = v, name
    if len(views) < 2:
        raise NotOneMatch("선수 한 명씩 따라간 1인칭 영상이 둘보다 적습니다")
    base.rosters = rosters_of(views, base)
    m = merge(Path(ref).parent.name, {n: (p.name, views[n].log) for p, n in who.items()}, base, names)
    for q in m.players:
        q.health, q.charge = views[q.name].health, views[q.name].charge

    # 합친 결과는 기준 시계로 되어 있으므로 길이도 기준 영상의 것을 준다. 짧은 영상의 길이를 주면 그 뒤의 체력이 비어 버린다
    results = {str(p): to_own(result_for(m, base, name, base.video), clocks[p], infos[p]) for p, name in who.items()}
    if readers.ear is not None:
        heard = [0.0] * len(results)

        def hear(i: int, p: str) -> None:
            def step(x: float) -> bool:
                heard[i] = x
                return not check()

            try:
                results[p].heard = present(readers.ear.listen(Path(p), step, cancel), results[p].frames)
            except (OSError, ValueError, RuntimeError):
                results[p].heard = None  # 소리는 보탬이 될 뿐이다
            heard[i] = 1.0

        with ThreadPoolExecutor(3) as ex:
            jobs = [ex.submit(hear, i, p) for i, p in enumerate(results)]
            while not all(j.done() for j in jobs):
                say(0.96 + 0.04 * sum(heard) / len(heard), "영상마다 스킬 소리를 듣는 중")
                time.sleep(0.2)
            for j in jobs:
                j.result()
    if check():
        raise Cancelled()
    say(1.0, "분석 끝")
    return Match(results, {str(p): n for p, n in who.items()}, left_out)


def reference(lengths: dict[Path, float]) -> Path:
    """기준으로 삼을 영상. 경기가 다 담긴 긴 것들 가운데 길이가 중간인 것을 고른다. 가장 긴 것은 화면이 멈추거나 되풀이된 만큼 긴 것일 수 있다."""
    top = max(lengths.values())
    full = sorted((d, i, p) for i, (p, d) in enumerate(lengths.items()) if d >= top - max(5.0, 0.01 * top))
    middle = full[len(full) // 2][0]
    return next(p for p, d in lengths.items() if abs(d - middle) <= 0.5 and d >= top - max(5.0, 0.01 * top))


def _clocks(paths: Sequence[Path], ref: Path, infos: dict[Path, VideoInfo], say: Callable[[float], None], check: Callable[[], bool], kept) -> dict[Path, Clock | None]:
    file = kept("clocks-" + infos[ref].fingerprint)
    old = pickle.loads(file.read_bytes()) if file and file.is_file() else {}
    todo = [p for p in paths if infos[p].fingerprint not in old]
    if todo:
        done = [0.0] * len(todo)

        def step(i: int, x: float) -> bool:
            done[i] = x
            say(sum(done) / len(todo))
            return not check()

        sound = listen(ref)
        whole = Whole(sound)

        def one(i: int) -> Clock | None:
            p = todo[i]
            if p == ref:
                step(i, 1.0)
                return Clock((Piece(0.0, infos[p].duration + 1.0, 0.0),))
            try:
                x = listen(p)
            except VideoError:
                return None
            step(i, 0.4)
            got = align(sound, x, infos[p].duration, lambda q: step(i, 0.4 + 0.6 * q), whole)
            step(i, 1.0)
            return got

        with ThreadPoolExecutor(3) as ex:
            for p, c in zip(todo, ex.map(one, range(len(todo)))):
                old[infos[p].fingerprint] = c
        if check():
            raise Cancelled()
        if file:
            file.write_bytes(pickle.dumps(old))
    return {p: old[infos[p].fingerprint] for p in paths}

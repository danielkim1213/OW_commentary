"""영상 하나를 분석해 AnalysisResult를 만든다. 두 프로그램이 같은 코드를 쓴다."""

from __future__ import annotations

import os
import queue
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from .barlag import BarLag
from .hearing import Ear, present
from .health import HEALTH_HZ, QuickRead, health_track, read_quick, steady_kinds
from .hud.layout import SLOT_OK, HudFit, fit, presence
from .hud.numbers import ChargeNumbers, HealthNumbers, charge_crops, health_crop
from .hud.ocr import Ocr, OcrUnavailable, shared_ocr
from .hud.portrait import HeroMatcher
from .hud.reader import FrameRead, HudReader
from .hud.killfeed import credit
from .hud.skill_icons import SkillIcons
from .hud.skills import read_tiles, skill_uses
from .hud.status import credit_nano, find_statuses
from .hud.ult import UltReader
from .hud.zoom import ZoomFinder, hud_strip
from .meters import own_numbers
from .schema import AnalysisResult, Heard, VideoInfo
from .timeline import find_events, find_segments
from .track import settle
from .video import MIN_HEIGHT, FrameGrabber, VideoError, find_cuts, find_pauses, probe, sample

Progress = Callable[[float, str], None]

HZ = 2.0
CENTER_EVERY = 0.5
"""가운데 점수판을 읽는 간격(초). 1초마다 읽으면 점수나 추가 시간이 바뀌는 때를 1초쯤 늦게 안다."""
FIT_WINDOW = 300.0
FIT_FRAMES = 24
PART = 20.0
"""영상을 이 길이(초)로 잘라 여러 프로세스에 나눠 맡긴다."""
ALONE_BELOW = 90.0
"""이보다 짧은 영상은 프로세스를 띄우는 시간이 더 아깝다."""


class Cancelled(Exception):
    """사용자가 분석을 멈췄을 때."""


class HudNotFound(RuntimeError):
    """영상 어디에서도 상단 HUD를 찾지 못했을 때. 사용자가 틀을 직접 맞추면 해결된다."""


class FitSpan(BaseModel):
    start: float
    end: float
    fit: HudFit


@dataclass
class Readers:
    """모델 패키지에서 꺼낸 인식기. 없는 것은 None이고, 그 값은 모름으로 남는다."""

    ult: UltReader | None = None
    heroes: HeroMatcher | None = None
    version: str | None = None
    health: HealthNumbers | None = None
    """1인칭 화면의 체력 숫자. 없으면 글자 인식으로 읽는다."""
    charge: ChargeNumbers | None = None
    lag: BarLag | None = None
    ear: Ear | None = None
    """스킬 소리 듣기. 화면을 나눠 읽는 프로세스에는 넘기지 않는다."""
    icons: SkillIcons | None = None
    """킬로그의 스킬 그림. 패키지가 아니라 자료 폴더에 있고, analyze가 알아서 찾는다."""


# ---------------------------------------------------------------- 틀 맞추기


def grab_many(path: Path, times: list[float], workers: int = 4) -> list[np.ndarray]:
    """여러 시각의 화면을 동시에 꺼낸다."""
    parts = [p for p in np.array_split(np.arange(len(times)), min(workers, len(times))) if len(p)]

    def run(part) -> list[np.ndarray]:
        with FrameGrabber(path) as g:
            return [g.at(times[i]) for i in part]

    with ThreadPoolExecutor(len(parts)) as ex:
        return [f for r in ex.map(run, parts) for f in r]


def find_fits(path: Path, info: VideoInfo, progress: Progress | None = None, cancel: threading.Event | None = None) -> list[FitSpan]:
    """5분마다 HUD 위치를 확인한다. 앞에서 찾은 틀이 계속 맞으면 다시 찾지 않는다."""
    return _fits_and_strips(path, info, None, progress, cancel)[0]


Strip = tuple[float, float, np.ndarray]
"""(시작, 끝, 그 구간의 HUD 기준 그림). 확대된 화면을 알아볼 때 쓴다."""


def _fits_and_strips(
    path: Path, info: VideoInfo, given: list[FitSpan] | None, progress: Progress | None, cancel: threading.Event | None
) -> tuple[list[FitSpan], list[Strip]]:
    count = max(int(np.ceil(info.duration / FIT_WINDOW)), 1)
    size = info.duration / count
    found: list[tuple[int, HudFit]] = []
    strips: list[Strip] = []
    for w in range(count):
        _check(cancel)
        if progress:
            progress(w / count, "화면 틀을 맞추는 중")
        a = w * size
        frames = grab_many(path, [a + (k + 0.5) * size / FIT_FRAMES for k in range(FIT_FRAMES)])
        if given is not None:
            now = _fit_at(given, a + size / 2)
        elif found and sum(_visible(found[-1][1], f) for f in frames) * 2 >= len(frames):
            now = found[-1][1]
        else:
            now = None
            # 광고나 중계석 화면이 섞이면 한꺼번에는 안 맞을 수 있어 나눠서도 해 본다
            third = FIT_FRAMES // 3
            for part in (frames, frames[:third], frames[third : 2 * third], frames[2 * third :]):

                def tick(x: float) -> None:
                    _check(cancel)
                    if progress and part is frames:  # noqa: B023 - 바로 아래에서만 불린다
                        progress((w + x) / count, "화면 틀을 맞추는 중")  # noqa: B023

                got = fit(part, tick=tick)
                if got is not None and got.ok:
                    now = got
                    break
        if now is not None:
            found.append((w, now))
            strip = hud_strip(now, frames)
            if strip is not None:
                strips.append((a, a + size, strip))
    if given is not None:
        return given, strips
    if not found:
        raise HudNotFound("영상에서 상단 HUD(10명 상태)를 찾지 못했습니다")
    out: list[FitSpan] = []
    for w in range(count):
        near = min(found, key=lambda x: (abs(x[0] - w), x[0]))[1]
        start, end = w * size, info.duration if w == count - 1 else (w + 1) * size
        if out and out[-1].fit == near:
            out[-1].end = end
        else:
            out.append(FitSpan(start=start, end=end, fit=near))
    return out, strips


def _fit_at(fits: list[FitSpan], t: float) -> HudFit:
    return next((x.fit for x in fits if x.start <= t < x.end), fits[-1].fit)


def _visible(f: HudFit, frame: np.ndarray) -> bool:
    return sum(s >= SLOT_OK for s in presence(f, frame)) >= 6


def _check(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


# ---------------------------------------------------------------- 화면 읽기


@dataclass
class _Work:
    """읽기에 필요한 것 전부. 다른 프로세스로 그대로 넘어간다."""

    path: str
    hz: float
    fits: list[FitSpan]
    strips: list[Strip]
    readers: Readers
    ocr: bool


Part = tuple[list[FrameRead], list[tuple[float, float]], list[QuickRead]]
"""(다 읽은 화면들, 프레임마다의 변화, 그 사이에서 체력만 읽은 것들)"""


def _health_hz(hz: float) -> float:
    """체력을 읽는 빈도. 다 읽는 화면이 그대로 겹치도록 hz의 배수로 맞춘다."""
    return hz * max(round(HEALTH_HZ / hz), 1)


class _Numbers:
    """사이사이 화면의 체력 숫자와 충전량. 한 장씩 읽으면 느려서 모아서 읽는다."""

    MANY = 128

    def __init__(self, readers: Readers):
        self.health, self.charge = readers.health, readers.charge
        self._hp: list[tuple[QuickRead, np.ndarray]] = []
        self._ch: list[tuple[QuickRead, tuple[np.ndarray, np.ndarray]]] = []

    def see(self, q: QuickRead, frame: np.ndarray, fit: HudFit) -> None:
        if self.health and (crop := health_crop(frame, fit)) is not None:
            self._hp.append((q, crop))
        if self.charge:
            self._ch.append((q, charge_crops(frame, fit.rect)))
        if max(len(self._hp), len(self._ch)) >= self.MANY:
            self.finish()

    def finish(self) -> None:
        if self._hp:
            for (q, _), v in zip(self._hp, self.health.read([c for _, c in self._hp])):
                q.pov_hp = v
        if self._ch:
            for (q, _), v in zip(self._ch, self.charge.read([c for _, c in self._ch])):
                q.charge = v
        self._hp, self._ch = [], []


def _read_part(w: _Work, start: float, end: float, ocr: Ocr | None, threads: int, tick: Callable[[], bool]) -> Part:
    """start부터 end 앞까지 읽는다. tick은 한 장을 다 읽을 때마다 불리고, 거짓을 돌려주면 멈춘다."""
    mid = (start + end) / 2
    strip = min(w.strips, key=lambda s: 0 if s[0] <= mid < s[1] else min(abs(s[0] - mid), abs(s[1] - mid)), default=None)
    reader = HudReader(w.readers.ult, w.readers.heroes, ocr, ZoomFinder(strip[2]) if strip else None, w.readers.icons, w.readers.health)
    reads: list[FrameRead] = []
    changes: list[tuple[float, float]] = []
    quick: list[QuickRead] = []
    next_center, k = start, 0
    numbers = _Numbers(w.readers)
    stop = threading.Event()
    frames = _ahead(sample(w.path, _health_hz(w.hz), start, end - 1e-3, changes=changes, threads=threads), stop)
    try:
        for t, frame in frames:
            if t + 1e-6 < start + k / w.hz:
                if reader.fit is not None:
                    quick.append(read_quick(t, frame, reader.fit))
                    quick[-1].tiles = read_tiles(frame, reader.fit.rect)
                    numbers.see(quick[-1], frame, reader.fit)
                continue
            k = int((t - start) * w.hz + 1e-6) + 1
            if not tick():
                raise Cancelled()
            r = reader.read(t, frame, _fit_at(w.fits, t), center=t >= next_center)
            if r.hud and (r.control or r.text):
                next_center = t + CENTER_EVERY - 0.5 / w.hz
            reads.append(r)
            if reader.fit is not None:
                r.tiles = read_tiles(frame, reader.fit.rect)
        numbers.finish()
    finally:
        stop.set()
        frames.close()
    reader.finish()
    return reads, changes, quick


def _ahead(it: Iterator, cancel: threading.Event, depth: int = 6) -> Iterator:
    """영상 해독을 별도 스레드에서 미리 해 둔다. 읽기와 해독이 동시에 돌아 시간이 줄어든다."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    stop = object()

    def put(x) -> bool:
        while not cancel.is_set():
            try:
                q.put(x, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def run() -> None:
        try:
            for x in it:
                if not put(x):
                    return
            put(stop)
        except BaseException as e:  # noqa: BLE001 - 받는 쪽에서 다시 일으킨다
            put(e)

    th = threading.Thread(target=run, name="owc-decode", daemon=True)
    th.start()
    try:
        while True:
            x = q.get()
            if x is stop:
                return
            if isinstance(x, BaseException):
                raise x
            yield x
    finally:
        cancel.set()
        th.join(timeout=5)


_mine: tuple | None = None
"""작업 프로세스마다 하나씩 갖는 (할 일, OCR, 읽은 장 수, 멈춤 신호)."""


def _start_worker(work: _Work, count, stop) -> None:
    global _mine
    cv2.setNumThreads(1)
    if os.name == "nt":
        import ctypes

        # 분석하는 동안에도 다른 프로그램이 느려지지 않게 우선순위를 낮춘다
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    _mine = (work, shared_ocr() if work.ocr else None, count, stop)


def _run_part(start: float, end: float) -> Part:
    work, ocr, count, stop = _mine

    def tick() -> bool:
        with count.get_lock():
            count.value += 1
        return not stop.is_set()

    return _read_part(work, start, end, ocr, 2, tick)


def _listen(path: Path, ear: Ear | None, say: Progress, cancel: threading.Event | None, notes: list[str]) -> list[Heard] | None:
    """소리는 보탬이 될 뿐이다. 소리가 없거나 읽지 못해도 화면 분석은 그대로 쓴다."""
    if ear is None:
        return None

    def tick(x: float) -> bool:
        say(0.98 + 0.02 * x, "스킬 소리를 듣는 중")
        return cancel is None or not cancel.is_set()

    tick(0.0)
    try:
        out = ear.listen(path, tick, cancel)
    except (OSError, ValueError, RuntimeError) as e:
        notes.append(f"영상의 소리를 읽지 못해 적의 스킬을 어림하지 않았습니다 ({e})")
        return None
    _check(cancel)
    return out


def default_workers(duration: float) -> int:
    if duration < ALONE_BELOW:
        return 1
    return max(min((os.cpu_count() or 4) // 2 - 1, 8), 1)


def _read_all(w: _Work, duration: float, workers: int, ocr: Ocr | None, say: Progress, cancel: threading.Event | None) -> list[Part]:
    total = max(int(duration * w.hz), 1)

    def report(done: int) -> None:
        say(0.08 + 0.90 * min(done / total, 1.0), "화면을 읽는 중")

    cuts = np.arange(0, duration, PART)
    parts = [(float(a), min(float(a) + PART, duration + 1)) for a in cuts]
    if workers > 1 and len(parts) > 1:
        try:
            return _read_parallel(w, parts, workers, report, cancel)
        except BrokenProcessPool:
            # 메모리가 모자라 프로세스가 죽는 일이 있다. 느리더라도 혼자서 끝까지 읽는다
            say(0.08, "작업을 나눠 하지 못해 하나씩 다시 읽습니다")
    done = 0

    def tick() -> bool:
        nonlocal done
        done += 1
        report(done)
        return cancel is None or not cancel.is_set()

    return [_read_part(w, a, b, ocr, 0, tick) for a, b in parts]


def _read_parallel(
    w: _Work, parts: list[tuple[float, float]], workers: int, report: Callable[[int], None], cancel: threading.Event | None
) -> list[Part]:
    ctx = get_context("spawn")
    count, stop = ctx.Value("i", 0), ctx.Event()
    ex = ProcessPoolExecutor(min(workers, len(parts)), mp_context=ctx, initializer=_start_worker, initargs=(w, count, stop))
    try:
        jobs = [ex.submit(_run_part, a, b) for a, b in parts]
        while not all(j.done() for j in jobs):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            bad = next((j for j in jobs if j.done() and j.exception()), None)
            if bad:
                raise bad.exception()
            report(count.value)
            time.sleep(0.1)
        return [j.result() for j in jobs]
    finally:
        stop.set()
        ex.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------- 전체 과정


def analyze(
    path: Path,
    readers: Readers | None = None,
    *,
    hz: float = HZ,
    fits: list[FitSpan] | None = None,
    ocr: Ocr | None | bool = True,
    progress: Progress | None = None,
    cancel: threading.Event | None = None,
    workers: int | None = None,
) -> AnalysisResult:
    """영상을 분석한다.

    progress(0~1, 설명)은 이 함수를 부른 스레드에서 불린다. cancel을 켜면 Cancelled가 일어난다.
    fits를 주면 틀 찾기를 건너뛴다. ocr에 False를 주면 글자를 읽지 않는다.
    긴 영상은 여러 프로세스로 나눠 읽는다. 그래서 프로그램의 시작 파일에는 if __name__ == "__main__"이 꼭 있어야 한다.
    """
    readers = readers or Readers()
    if readers.icons is None:
        readers = replace(readers, icons=SkillIcons.load())
    say = progress or (lambda *_: None)
    info = probe(path)
    if min(info.width, info.height) < MIN_HEIGHT:
        raise VideoError(f"해상도가 너무 낮습니다 ({info.width}x{info.height}). 세로 {MIN_HEIGHT} 이상이어야 초상화를 읽을 수 있습니다")
    notes: list[str] = []
    if ocr is True:
        try:
            ocr = shared_ocr()
        except OcrUnavailable as e:
            ocr = None
            notes.append(f"글자를 읽지 못해 선수 이름과 시계가 비어 있습니다. {e}")
    fits, strips = _fits_and_strips(path, info, fits, lambda x, s: say(0.08 * x, s), cancel)
    if readers.ult is None:
        notes.append("궁극기 % 인식 모델이 없어 궁극기 상태가 비어 있습니다")
    if readers.heroes is None:
        notes.append("영웅 기준 이미지가 없어 영웅 이름이 비어 있습니다")

    work = _Work(str(path), hz, fits, strips, replace(readers, ear=None), bool(ocr))
    done = _read_all(work, info.duration, default_workers(info.duration) if workers is None else workers, ocr or None, say, cancel)
    reads = [r for a, _, _ in done for r in a]
    changes = [c for _, b, _ in done for c in b]
    quick = [q for _, _, c in done for q in c]

    _check(cancel)
    say(0.98, "상황을 정리하는 중")
    cuts = find_cuts(changes)
    tr = settle(reads, info.duration, cuts, find_pauses(changes))
    tr.frames = steady_kinds(tr.frames)
    skills = skill_uses([(x.t, x.tiles) for x in [*reads, *quick] if x.tiles], tr.views, cuts)
    marks = [(r.t, [x.mark if x.seen else None for x in r.slots]) for r in reads if r.hud and r.slots] + [(q.t, q.marks) for q in quick]
    statuses = find_statuses(sorted(marks, key=lambda x: x[0]), cuts, 1 / _health_hz(hz))
    health = health_track(reads, quick, tr.frames, _health_hz(hz), readers.lag) if reads else None
    own = sorted([(r.t, r.pov_hp) for r in reads if r.hud] + [(q.t, q.pov_hp) for q in quick], key=lambda x: x[0]) if readers.health else []
    charges = own_numbers(health, own, [(q.t, q.charge) for q in quick], tr.frames, tr.views)
    events = find_events(tr.frames, tr.swaps)
    credit_nano(statuses, events, tr.frames)
    killers = credit(events, [(r.t, r.kills) for r in reads if r.kills], cuts, readers.icons)
    events, segments = find_segments(tr.frames, events, tr.views, info.duration)
    lost = sum(not f.hud for f in tr.frames)
    if tr.frames and lost / len(tr.frames) > 0.3:
        notes.append(f"전체의 {lost / len(tr.frames):.0%}에서 상단 HUD가 보이지 않았습니다")
    heard = _listen(path, readers.ear, say, cancel, notes)
    say(1.0, "분석 끝")
    return AnalysisResult(
        video=info, model_version=readers.version, sample_hz=hz, hud_fit={"spans": [x.model_dump(mode="json") for x in fits]},
        rosters=tr.rosters, frames=tr.frames, health=health, views=tr.views, events=events, skills=skills, charges=charges, statuses=statuses,
        killers_known=killers, segments=segments, heard=None if heard is None else present(heard, tr.frames), notes=notes + tr.notes,
    )

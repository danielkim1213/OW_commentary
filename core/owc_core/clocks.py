"""같은 경기를 여러 시점으로 녹화한 영상들의 시계를 소리로 맞춘다.

녹화를 시작한 때가 다르고, 선수가 바뀌어 빠진 동안은 그 영상에 없다. 그래서 한 영상을 기준 시계로 삼고, 나머지는 '이 구간은 몇 초 어긋났다'는 조각들로 적는다.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from .video import VideoError

RATE = 8000
STEP, SPAN = 20.0, 24.0
"""견주는 간격과 한 번에 견주는 길이(초)."""
REACH = 4.0
"""앞에서 찾은 어긋남의 앞뒤로 먼저 찾아보는 범위(초)."""
SURE, ALONE = 12.0, 1.6
"""맞는 자리의 높이. 나머지의 흔들림보다 SURE배, 둘째로 높은 곳보다 ALONE배 높아야 믿는다."""
WEAK = 5.0
"""앞에서 찾은 어긋남과 똑같은 자리면 이 높이로도 믿는다. 우연히 그 자리일 일은 백에 하나다."""
SAME = 0.04
"""이만큼 안에서 다르면 같은 조각이다(초)."""
PROBES, AGREE, DRIFT = 32, 3, 0.6
"""처음에 고르게 PROBES곳을 전체에서 찾아, 서로 DRIFT초 안에서 같은 답이 AGREE번은 나온 것만 출발점으로 쓴다. 되풀이되는 소리에 속지 않는다."""
SHORT = 60.0
"""이보다 짧게 멀리 다녀온 조각은 되풀이되는 소리에 속은 것이다(초)."""
SHARE = 0.25
"""견준 곳 가운데 이만큼은 맞아야 같은 경기다."""


@dataclass(frozen=True)
class Piece:
    """이 영상의 start부터 end까지는 기준 시계로 shift초를 더한 때다."""

    start: float
    end: float
    shift: float


@dataclass(frozen=True)
class Clock:
    """한 영상의 시계. 조각은 시간 순서이고 겹치지 않는다."""

    pieces: tuple[Piece, ...]

    def common(self, t: float) -> float:
        """이 영상의 시각 → 기준 시각. 조각 밖이면 가장 가까운 조각을 따른다."""
        return t + min(self.pieces, key=lambda p: max(p.start - t, t - p.end, 0.0)).shift

    def own(self, t: float) -> float | None:
        """기준 시각 → 이 영상의 시각. 이 영상에 없는 때면 None."""
        return next((t - p.shift for p in self.pieces if p.start <= t - p.shift < p.end), None)



def listen(path: Path, cancel: threading.Event | None = None) -> np.ndarray:
    """견주기 위한 소리(8000Hz, 한 귀). 화면의 첫 순간이 0이다."""
    try:
        with av.open(str(path)) as c:
            if not c.streams.audio:
                raise VideoError(f"소리가 없는 영상이라 다른 시점과 시간을 맞출 수 없습니다: {Path(path).name}")
            s, v = c.streams.audio[0], c.streams.video[0]
            begin = float((v.start_time or 0) * v.time_base)
            turn, parts, lead = av.AudioResampler("s16", "mono", RATE), [], None
            for f in c.decode(s):
                if cancel is not None and cancel.is_set():
                    break
                if lead is None and f.time is not None:
                    lead = f.time - begin
                parts += [g.to_ndarray().ravel() for g in turn.resample(f)]
    except av.error.FFmpegError as e:
        raise VideoError(f"영상의 소리를 읽을 수 없습니다: {Path(path).name} ({e})") from e
    x = np.concatenate(parts) if parts else np.zeros(0, np.int16)
    k = round((lead or 0.0) * RATE)
    return np.pad(x, (k, 0)) if k > 0 else x[-k:]


def _peak(q: np.ndarray) -> tuple[int, bool, bool]:
    """가장 잘 맞는 자리, 그것만으로 믿어도 되는가, 앞과 같은 자리면 믿어도 되는가."""
    k, sd = int(q.argmax()), float(q.std()) + 1e-12
    top = float(q[k])
    a, b = max(0, k - 80), k + 80
    keep = q[a:b].copy()
    q[a:b] = 0
    second = float(q.max())
    q[a:b] = keep
    return k, top > SURE * sd and top > ALONE * second, top > WEAK * sd


def _match(a: np.ndarray, b: np.ndarray, places: int) -> tuple[int, bool, bool]:
    """짧은 소리 a가 긴 소리 b의 어디에 있는지. 크기는 버리고 때만 견줘서 큰 총소리 하나에 끌려가지 않는다."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    x = np.conj(np.fft.rfft(a.astype(np.float32), n)) * np.fft.rfft(b.astype(np.float32), n)
    x /= np.abs(x) + 1e-3
    return _peak(np.fft.irfft(x, n)[:places])


class Whole:
    """기준 소리 전체에서 찾기. 토막으로 나눠 미리 바꿔 두면 한 번에 하는 것보다 훨씬 빠르다. 그래도 느려서 가까운 곳에 없을 때만 쓴다."""

    N = 1 << 20

    def __init__(self, ref: np.ndarray):
        self.hop = self.N - int(SPAN * RATE)
        self.x = []
        for a in range(0, max(len(ref), 1), self.hop):
            x = np.fft.rfft(ref[a : a + self.N].astype(np.float32), self.N).astype(np.complex64)
            self.x.append(x / (np.abs(x) + 1e-3))
        self.places = len(ref)

    def find(self, a: np.ndarray) -> tuple[int, bool, bool]:
        y = np.conj(np.fft.rfft(a.astype(np.float32), self.N)).astype(np.complex64)
        y /= np.abs(y) + 1e-3
        return _peak(np.concatenate([np.fft.irfft(y * x, self.N)[: self.hop].astype(np.float32) for x in self.x])[: self.places])


def align(ref: np.ndarray, x: np.ndarray, duration: float, tick: Callable[[float], bool] | None = None, whole: Whole | None = None) -> Clock | None:
    """소리 x의 시계를 ref에 맞춘다. 같은 경기가 아니면 None. tick이 거짓을 돌려주면 멈춘다."""
    w, reach = int(SPAN * RATE), int(REACH * RATE)
    starts = np.arange(0.0, max(duration - SPAN, 0.0) + 1e-6, STEP)
    whole = whole or Whole(ref)
    near = _seeds(whole, x, starts)
    if not near:
        return None
    got: list[tuple[float, float]] = []
    missed = 0
    for i, t in enumerate(starts):
        if tick and not tick(i / len(starts)):
            return None
        a = x[int(t * RATE) : int(t * RATE) + w]
        if len(a) < w or not a.any():
            continue
        found = None
        best = None
        for s in near[::-1]:
            lo = int(round((t + s) * RATE)) - reach
            b = ref[max(lo, 0) : lo + w + 2 * reach]
            if len(b) < w:
                continue
            k, ok, weak = _match(a, b, max(len(b) - w, 1))
            here = (max(lo, 0) + k) / RATE - t
            if ok:
                found = here
                break
            if best is None and weak and abs(here - s) <= SAME:
                best = here
        found = best if found is None else found
        if found is None:
            # 처음이거나 선수가 바뀐 곳일 수 있다. 조용한 구간이 이어질 때 매번 전체를 뒤지지는 않는다
            missed += 1
            if missed not in (2, 4, 8) and missed % 12:
                continue
            k, ok, _ = whole.find(a)
            if not ok:
                continue
            found = k / RATE - t
        missed = 0
        got.append((float(t), found))
        near = [s for s in near if abs(s - found) > REACH / 2][-5:] + [found]
    if len(got) < max(SHARE * len(starts), 1):
        return None
    return Clock(tuple(_pieces(ref, x, got, duration)))


def _seeds(whole: Whole, x: np.ndarray, starts: np.ndarray) -> list[float]:
    """여러 곳에서 거듭 나온 어긋남들. 많이 나온 것이 뒤에 온다."""
    w, seen = int(SPAN * RATE), []
    for t in starts[np.unique(np.linspace(0, len(starts) - 1, PROBES).astype(int))]:
        a = x[int(t * RATE) : int(t * RATE) + w]
        if len(a) == w and a.any():
            seen.append(whole.find(a)[0] / RATE - t)
    out: list[tuple[int, float]] = []
    while seen:
        s = max(seen, key=lambda v: sum(abs(u - v) <= DRIFT for u in seen))
        same = [u for u in seen if abs(u - s) <= DRIFT]
        if len(same) < min(AGREE, max(len(starts) // 2, 1)):
            break
        out.append((len(same), float(np.median(same))))
        seen = [u for u in seen if abs(u - s) > DRIFT]
    return [s for _, s in sorted(out)]


def _pieces(ref: np.ndarray, x: np.ndarray, got: Sequence[tuple[float, float]], duration: float) -> list[Piece]:
    groups: list[list[tuple[float, float]]] = []
    for t, s in got:
        if groups and abs(s - float(np.median([v for _, v in groups[-1]]))) <= SAME:
            groups[-1].append((t, s))
        else:
            groups.append([(t, s)])
    # 혼자 튄 값은 조각이 아니다. 빼고 나면 앞뒤가 같은 조각일 수 있다
    kept: list[list[tuple[float, float]]] = []
    for g in groups:
        if len(g) < 3 and len(groups) > 1:
            continue
        longer = [abs(g[0][1] - o[0][1]) for o in groups if len(o) > len(g)]
        if g[-1][0] + SPAN - g[0][0] < SHORT and longer and min(longer) > REACH:
            continue
        if kept and abs(np.median([v for _, v in g]) - np.median([v for _, v in kept[-1]])) <= SAME:
            kept[-1] += g
        else:
            kept.append(list(g))
    kept = kept or [list(got)]
    shifts = [float(np.median([v for _, v in g])) for g in kept]
    cuts = [_cut(ref, x, a[-1][0], b[0][0] + SPAN, s, r) for a, b, s, r in zip(kept, kept[1:], shifts, shifts[1:])]
    marks = [0.0, *cuts, duration]
    return [Piece(round(a, 2), round(b, 2), round(s, 4)) for a, b, s in zip(marks, marks[1:], shifts)]


def _cut(ref: np.ndarray, x: np.ndarray, a: float, b: float, s: float, r: float) -> float:
    """a와 b 사이에서 어긋남이 s에서 r로 바뀐 때. 0.5초씩 어느 쪽에 더 맞는지 세어, 앞은 s, 뒤는 r이 가장 많은 곳을 고른다."""
    at = np.arange(a, b, 0.5)

    def like(t: float, shift: float) -> float:
        p = np.diff(x[int(t * RATE) : int((t + 1.5) * RATE)].astype(np.float32))
        best = 0.0
        for d in range(-12, 13):
            k = int(round((t + shift) * RATE)) + d
            q = np.diff(ref[max(k, 0) : max(k, 0) + len(p) + 1].astype(np.float32))
            if len(q) == len(p) and len(p):
                best = max(best, float(p @ q / (np.linalg.norm(p) * np.linalg.norm(q) + 1e-3)))
        return best

    gain = np.array([like(t, s) - like(t, r) for t in at])
    before = np.concatenate([[0.0], np.cumsum(gain)])
    return float(a + 0.5 * int(before.argmax()))

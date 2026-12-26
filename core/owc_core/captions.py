"""영상에 새겨 넣은 자막을 읽는다.

자막은 편집할 때 맨 위에 얹은 것이라 배경이 바뀌어도 글자 모양은 그대로다. 그래서
1. 몇 장에 한 번 '밝은 속 + 어두운 테두리'로 된 덩어리를 찾아 줄로 묶고,
2. 그 뒤로는 모든 프레임에서 같은 글자가 그대로 있는지만 확인해 시작과 끝을 프레임 단위로 잡고,
3. 여러 장을 겹쳐 배경을 지운 그림 한 장만 글자 인식에 넣는다.
게임 화면의 글자는 영상 전체에서 자막의 자리, 크기, 색이 일정하다는 점으로 걸러 낸다.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import av
import cv2
import numpy as np
from pydantic import Field

from .analyze import Cancelled, Progress, default_workers
from .hud.ocr import Ocr, shared_ocr
from .schema import Span
from .video import VideoError, probe

Region = tuple[float, float, float, float]
"""자막을 찾을 범위 (x, y, 너비, 높이). 화면에 대한 비율."""
DEFAULT_REGION: Region = (0.0, 0.0, 1.0, 1.0)
"""화면 전체. 편집자가 덧붙인 말은 위쪽에도 나온다. 게임 화면의 글자는 자리와 모양으로 걸러진다."""
HZ = 5.0
PART = 40.0
"""영상을 이 길이(초)로 잘라 여러 프로세스에 나눠 맡긴다."""


class CaptionKind(str, Enum):
    SPEECH = "speech"
    """말을 옮긴 자막."""
    NOTE = "note"
    """편집자가 덧붙인 말. 본 자막과 색이 다르거나 *로 감싼 글."""


class Caption(Span):
    text: str
    """여러 줄이면 빈칸으로 이어 한 줄로."""
    kind: CaptionKind = CaptionKind.SPEECH
    confidence: float = Field(1.0, ge=0, le=1)
    """낮으면 화면에서 확인하라고 표시한다."""
    box: tuple[float, float, float, float]
    """글자가 있던 자리 (x, y, 너비, 높이). 화면에 대한 비율."""


# ---------------------------------------------------------------- 한 장에서 글자 줄 찾기

BRIGHT = 150
"""글자 속으로 볼 밝기. 색 글자도 세 채널 중 하나는 밝다."""
RIM = 0.55
"""테두리는 글자 속 밝기의 이 비율보다 어두워야 한다. 반투명한 검은 띠도 통과한다."""
TALL = (18.0, 130.0)
"""글자 줄의 높이 (세로 1080 화면 기준 화소)."""
HUES = np.array([15, 45, 90, 150, 210, 270, 330], np.float32)


@dataclass(frozen=True)
class _Area:
    """자막을 찾을 범위를 화소로 바꾼 것."""

    width: int
    height: int
    region: Region

    @property
    def step(self) -> int:
        """4K는 한 화소씩 건너뛰어도 글자가 충분히 크다."""
        return max(int(round(self.height / 1300)), 1)

    @property
    def px(self) -> float:
        """세로 1080 화면의 1화소가 여기서는 몇 화소인지."""
        return self.height / 1080 / self.step

    def crop(self, a: np.ndarray) -> np.ndarray:
        x, y, w, h = self.region
        x0, y0 = int(x * self.width), int(y * self.height)
        return a[y0 : y0 + int(h * self.height) : self.step, x0 : x0 + int(w * self.width) : self.step]

    def ratio(self, x: float, y: float, w: float, h: float) -> Region:
        s, (rx, ry, *_) = self.step, self.region
        left, top = int(rx * self.width) + x * s, int(ry * self.height) + y * s
        box = left / self.width, top / self.height, w * s / self.width, h * s / self.height
        return tuple(round(float(v), 4) for v in box)


@dataclass
class _Line:
    """글자 한 줄. 좌표는 찾는 범위 안의 화소."""

    x: int
    y: int
    w: int
    h: int
    mask: np.ndarray = field(repr=False)
    """글자 속."""
    color: np.ndarray
    """글자 속의 색 (BGR)."""


def _square(n: int) -> np.ndarray:
    return np.ones((n, n), np.uint8)


def _lines(img: np.ndarray, px: float) -> list[_Line]:
    b, g, r = cv2.split(img)
    v = cv2.max(cv2.max(b, g), r)
    bright = cv2.threshold(v, BRIGHT - 1, 1, cv2.THRESH_BINARY)[1]
    n, lab, st, _ = cv2.connectedComponentsWithStats(bright, connectivity=4)
    good = (st[:, 4] >= 10 * px * px) & (st[:, 3] <= TALL[1] * px) & (st[:, 2] <= 700 * px)
    good[0] = False
    if good.sum() < 2:
        return []
    # 덩어리 가장자리의 바깥쪽이 어두운지 본다. 글자는 테두리로 둘러싸여 있고 배경의 밝은 부분은 그렇지 않다
    edge = np.flatnonzero(bright & (cv2.erode(bright, _square(3)) ^ 1))
    who = lab.ravel()[edge]
    keep = good[who]
    edge, who = edge[keep], who[keep]
    low = cv2.erode(v, _square(2 * max(int(round(4 * px)), 2) + 1)).ravel()[edge]
    top = cv2.dilate(v, _square(3)).ravel()[edge]
    rim = np.bincount(who, weights=low < RIM * top, minlength=n) / np.maximum(np.bincount(who, minlength=n), 1)
    ids = np.flatnonzero(good & (rim >= 0.75))
    if ids.size < 2:
        return []
    good[:] = False
    good[ids] = True
    at = np.flatnonzero(good[lab])
    who = lab.ravel()[at]
    count = np.bincount(who, minlength=n)[ids]
    color = np.stack([np.bincount(who, weights=img[..., c].ravel()[at], minlength=n)[ids] / count for c in range(3)], axis=1)
    out = []
    for part in _rows(st[ids], _hue(color), 46 * px):
        q = st[ids[part]]
        x, y, x1, y1 = q[:, 0].min(), q[:, 1].min(), (q[:, 0] + q[:, 2]).max(), (q[:, 1] + q[:, 3]).max()
        if y1 - y < TALL[0] * px or x1 - x < 0.8 * (y1 - y):
            continue
        pick = np.zeros(n, bool)
        pick[ids[part]] = True
        line = _tidy(int(x), int(y), pick[lab[y:y1, x:x1]], img, px)
        if line:
            out.append(line)
    return out


def _hue(color: np.ndarray) -> np.ndarray:
    """흰색 계열은 0, 색이 있으면 색상에 따라 1부터."""
    hi, lo = color.max(axis=1), color.min(axis=1)
    hue = cv2.cvtColor((color[None] / 255).astype(np.float32), cv2.COLOR_BGR2HSV)[0, :, 0]
    return np.where(hi - lo < 0.25 * hi, 0, 1 + np.searchsorted(HUES, hue) % len(HUES))


def _rows(st: np.ndarray, hue: np.ndarray, gap: float) -> list[np.ndarray]:
    """색이 비슷하고 옆으로 가까운 덩어리끼리 한 줄로 묶는다. 흰 말 자막과 노란 덧붙인 말이 붙어 있어도 갈라진다."""
    x0, y0, x1, y1 = st[:, 0], st[:, 1], st[:, 0] + st[:, 2], st[:, 1] + st[:, 3]
    near = (
        (hue[:, None] == hue)
        & (np.maximum(x0[:, None], x0) - np.minimum(x1[:, None], x1) <= gap)
        & (np.maximum(y0[:, None], y0) < np.minimum(y1[:, None], y1))
    )
    label = np.arange(len(st))
    while True:
        new = np.where(near, label, len(st)).min(axis=1)
        if (new == label).all():
            return [np.flatnonzero(label == k) for k in np.unique(label)]
        label = new


def _tidy(x: int, y: int, m: np.ndarray, img: np.ndarray, px: float) -> _Line | None:
    """줄 위아래로 삐져나온 잡티를 자르고 글자다운지 확인한다."""
    rows = m.sum(axis=1)
    on = np.flatnonzero(rows >= 0.12 * np.sort(rows)[-max(len(rows) // 4, 1) :].mean())
    y0, y1 = int(on[0]), int(on[-1]) + 1
    m = m[y0:y1]
    cols = np.flatnonzero(m.any(axis=0))
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    m = m[:, x0:x1]
    h, w = m.shape
    if not TALL[0] * px <= h <= TALL[1] * px or w < 0.8 * h or not 0.12 <= m.mean() <= 0.7:
        return None
    # 글자는 가는 획으로 되어 있다. 줄 높이의 1/3보다 두꺼운 덩어리는 글자가 아니다
    if cv2.erode(m.astype(np.uint8), _square(max(int(h * 0.34), 3))).sum() > 0.02 * m.sum():
        return None
    return _Line(x + x0, y + y0, w, h, m, np.median(img[y + y0 : y + y1, x + x0 : x + x1][m], axis=0))


# ---------------------------------------------------------------- 같은 자막이 보이는 동안 따라가기

SHOTS = 9
"""겹쳐서 배경을 지울 장 수."""
BLINK = 0.07
"""이보다 짧게 안 보이는 것은 넘긴다(초)."""
SHORTEST = 0.2
"""이보다 짧게 나온 글자는 읽을 수 없으니 자막이 아니다(초)."""


@dataclass
class _Found:
    """영상에서 찾은 글자 한 줄. 좌표는 찾는 범위 안의 화소."""

    start: float
    end: float
    x: int
    y: int
    ink: np.ndarray = field(repr=False)
    """배경을 지운 글자 그림. 글자가 255."""
    color: np.ndarray
    text: str | None = None
    sure: float = 0.0
    """글이 맞을 확신."""
    clear: float = 0.0
    """글자로 보이는 정도. 자막인지 가릴 때만 쓴다."""

    @property
    def h(self) -> int:
        return self.ink.shape[0]

    @property
    def w(self) -> int:
        return self.ink.shape[1]

    @property
    def lasts(self) -> float:
        return self.end - self.start


class _Track:
    """화면에 떠 있는 글자 한 줄."""

    def __init__(self, line: _Line, y: np.ndarray, px: float):
        self.line, self.px = line, px
        self.start = 0.0
        m = max(int(line.h * 0.2), 4)
        self.at = max(line.y - m, 0), max(line.x - m, 0)
        self._cut = slice(self.at[0], line.y + line.h + m), slice(self.at[1], line.x + line.w + m)
        self.shots: list[np.ndarray] = []
        self._skip = self._stride = 0
        r = max(int(round(3 * px)), 2)
        pad = 2 * r + 1
        ink = cv2.copyMakeBorder(line.mask.astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        core = cv2.erode(ink, _square(3))
        on = self._points(core if core.sum() > 40 else ink, y, pad)
        off = self._points(cv2.dilate(ink, _square(2 * r + 1)) & (cv2.dilate(ink, _square(3)) ^ 1), y, pad)
        dark = y.take(off)
        self._mid = (np.median(y.take(on)) + np.percentile(dark, 25)) / 2 if off.size else BRIGHT
        # 테두리 바깥의 배경까지 잡힌 점은 뺀다
        self._off = off[dark < self._mid]
        # 글자 하나만 바뀌어도 알 수 있게 글자 폭만큼씩 나눠 센다
        part = (on % y.shape[1] - line.x) // line.h
        order = np.argsort(part, kind="stable")
        self._on = on[order]
        self._cuts = np.flatnonzero(np.diff(part[order], prepend=-1))
        self._sizes = np.diff(np.r_[self._cuts, len(part)])

    def _points(self, m: np.ndarray, y: np.ndarray, pad: int) -> np.ndarray:
        """모든 화소를 볼 필요는 없다. 고르게 1500점쯤 뽑는다."""
        ys, xs = np.nonzero(m)
        ys, xs = ys + self.line.y - pad, xs + self.line.x - pad
        at = (ys * y.shape[1] + xs)[(ys >= 0) & (ys < y.shape[0]) & (xs >= 0) & (xs < y.shape[1])]
        return at[:: max(len(at) // 1500, 1)]

    def seen(self, y: np.ndarray) -> bool:
        """이 밝기 그림에 같은 글자가 그대로 있는가."""
        on = y.take(self._on) > self._mid
        if np.count_nonzero(on) < 0.75 * on.size or np.count_nonzero(y.take(self._off) < self._mid) < 0.65 * self._off.size:
            return False
        part = np.add.reduceat(on, self._cuts, dtype=np.int32)
        return not ((part < 0.5 * self._sizes) & (self._sizes >= 12)).any()

    def keep(self, img: np.ndarray) -> None:
        """겹칠 그림을 모은다. 오래 보이는 자막은 띄엄띄엄 남긴다."""
        if self._skip:
            self._skip -= 1
            return
        self.shots.append(img[self._cut].copy())
        if len(self.shots) > SHOTS:
            self.shots = self.shots[::2]
            self._stride = self._stride * 2 + 1
        self._skip = self._stride

    def ink(self) -> tuple[int, int, np.ndarray] | None:
        """여러 장을 겹쳐 글자만 남긴 그림과 그 자리. 배경은 한 번이라도 어두워지면 사라진다."""
        a, o = np.stack(self.shots), self.line
        low = np.partition(a, len(a) // 4, axis=0)[len(a) // 4]
        top, left = o.y - self.at[0], o.x - self.at[1]
        near = np.zeros(low.shape[:2], np.uint8)
        near[top : top + o.h, left : left + o.w] = o.mask
        # 배경이 흐려진 그림이라 처음 찾을 때 놓친 획도 나온다
        for q in _lines(low, self.px):
            if abs(q.y - top) < 0.3 * o.h and abs(q.h - o.h) < 0.3 * o.h:
                near[q.y : q.y + q.h, q.x : q.x + q.w] |= q.mask
        c, p = o.color.astype(np.float32), low.astype(np.float32)
        along = np.clip((p @ c) / (c @ c), 0, 1)
        off = np.linalg.norm(p - along[..., None] * c, axis=2)
        ink = along * np.clip(2 - off / 40, 0, 1) * cv2.dilate(near, _square(3))
        if not (ink > 0.1).any():
            return None
        ink = np.clip(ink / max(float(np.percentile(ink[ink > 0.1], 90)), 0.1), 0, 1)
        # 글자 사이에 갇힌 배경은 글자보다 조금이라도 어둡다. 글자는 어느 획이든 가장 밝은 곳이 같다
        n, lab = cv2.connectedComponents((ink > 0.35).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            part = lab == i
            if np.percentile(ink[part], 90) < 0.9:
                ink[cv2.dilate(part.astype(np.uint8), _square(3)) > 0] = 0
        ys, xs = np.flatnonzero((ink > 0.5).any(axis=1)), np.flatnonzero((ink > 0.5).any(axis=0))
        if not ys.size:
            return None
        ink = ink[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
        return self.at[0] + int(ys[0]), self.at[1] + int(xs[0]), (ink * 255).astype(np.uint8)


class _Scanner:
    """한 구간을 차례로 보며 글자 줄을 찾고 따라간다."""

    def __init__(self, area: _Area, hz: float, start: float, end: float):
        self.area, self.hz, self.start, self.end = area, hz, start, end
        self.live: list[_Track] = []
        self.done: list[_Found] = []
        self._look = start
        self._recent: deque[tuple[float, np.ndarray]] = deque()
        self._hints: list[_Line] | None = None
        """한 번만 보인 줄. 구간의 첫 화면에서는 None이라 바로 따라간다. 앞 구간에서 이어진 자막이 금방 끝날 수 있다."""
        self._last: av.VideoFrame | None = None
        self._first = start
        self._img = np.zeros((1, 1, 3), np.uint8)

    def feed(self, t: float, f: av.VideoFrame) -> None:
        if not self._recent:
            self._first = t
        self._recent.append((t, self.area.crop(_luma(f)).copy()))
        while t - self._recent[0][0] > 2.5 / self.hz:
            self._recent.popleft()
        self._last = f
        if t + 1e-6 >= self._look:
            self._look = self.start + (int((t - self.start) * self.hz + 1e-6) + 1) / self.hz
            self._step(f)

    def finish(self) -> list[_Found]:
        """마지막 프레임에서 한 번 더 찾아, 구간 끝에 막 나타난 자막도 놓치지 않는다."""
        if self._last:
            self._step(self._last)
        for q in self._hints or []:
            self._begin(q)
        for k in list(self.live):
            if not k.shots:
                k.keep(self._img)
            self._drop(k, self.end)
        return self.done

    def _step(self, f: av.VideoFrame) -> None:
        self._last = None
        t, y = self._recent[-1]
        blinking = []
        for k in list(self.live):
            if not k.seen(y):
                last = next((when for when, was in reversed(self._recent) if k.seen(was)), -1.0)
                if t - last >= BLINK:
                    self._drop(k, next(when for when, _ in self._recent if when > last))
                else:
                    blinking.append(k)
        self._img = self.area.crop(f.to_ndarray(format="bgr24"))
        self._find()
        for k in self.live:
            if k not in blinking:
                k.keep(self._img)

    def _find(self) -> None:
        """새로 나타난 줄을 찾는다. 절반으로 줄인 그림에서 찾고, 두 번 이어서 보인 것만 따라간다."""
        px = self.area.px
        half = 2 if px > 0.9 else 1
        h, w = self._img.shape[:2]
        small = cv2.resize(self._img, (w // half, h // half), interpolation=cv2.INTER_AREA) if half > 1 else self._img
        before, self._hints = self._hints, []
        for q in _lines(small, px / half):
            mask = cv2.resize(q.mask.astype(np.uint8), (q.w * half, q.h * half), interpolation=cv2.INTER_NEAREST) > 0
            q = _Line(q.x * half, q.y * half, q.w * half, q.h * half, mask, q.color)
            old = [k for k in self.live if _overlap(k.line, q) > 0.5]
            # 글자가 하나씩 늘어나는 자막이면 긴 쪽을 처음부터 있던 것으로 본다
            if any(q.w <= k.line.w + 0.8 * q.h for k in old):
                continue
            if before is not None and not any(_overlap(o, q) > 0.5 and abs(o.w - q.w) < 0.3 * q.h for o in before):
                self._hints.append(q)
                continue
            new = self._begin(q)
            for k in old:
                new.start = min(new.start, k.start)
                self.live.remove(k)

    def _begin(self, q: _Line) -> _Track:
        """원래 크기에서 글자 모양을 다시 뽑고, 언제부터 있었는지 지나온 프레임을 거꾸로 되짚는다."""
        m = max(int(q.h * 0.3), 4)
        x, y = max(q.x - m, 0), max(q.y - m, 0)
        for o in _lines(self._img[y : q.y + q.h + m, x : q.x + q.w + m], self.area.px):
            o.x, o.y = o.x + x, o.y + y
            if _overlap(o, q) > 0.7 and o.w > 0.8 * q.w and np.linalg.norm(o.color - q.color) < 60:
                q = o
                break
        k = _Track(q, self._recent[-1][1], self.area.px)
        k.start, missed = self._recent[-1][0], None
        for when, was in reversed(self._recent):
            if k.seen(was):
                k.start, missed = when, None
            elif missed is None:
                missed = when
            elif missed - when >= BLINK:
                break
        self.live.append(k)
        return k

    def _drop(self, k: _Track, end: float) -> None:
        self.live.remove(k)
        # 구간의 처음이나 끝에 걸친 것은 짧아도 남긴다. 옆 구간의 자막과 이어진다
        if k.shots and (end - k.start >= SHORTEST or k.start <= self._first or end >= self.end):
            got = k.ink()
            if got:
                y, x, ink = got
                self.done.append(_Found(k.start, end, x, y, ink, k.line.color))


def _overlap(a: _Line | _Found, b: _Line | _Found) -> float:
    """짧은 쪽이 긴 쪽과 얼마나 겹치는지 (0~1)."""
    w = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    h = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    return min(w / min(a.w, b.w), h / min(a.h, b.h)) if w > 0 and h > 0 else 0.0


def _luma(f: av.VideoFrame) -> np.ndarray:
    if f.format.name in ("yuv420p", "yuvj420p", "nv12", "yuv422p", "yuv444p"):
        p = f.planes[0]
        return np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[: f.height, : f.width]
    return f.to_ndarray(format="gray")


# ---------------------------------------------------------------- 영상 전체 훑기


@dataclass(frozen=True)
class _Work:
    path: str
    region: Region
    hz: float


def _scan(w: _Work, start: float, end: float, threads: int, tick: Callable[[float], bool]) -> list[_Found]:
    """start부터 end 앞까지 모든 프레임을 본다. tick은 지나간 시간(초)을 받고, 거짓을 돌려주면 멈춘다."""
    try:
        with av.open(w.path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            s.codec_context.thread_count = threads
            t0 = float((s.start_time or 0) * s.time_base)
            if start > 0:
                c.seek(int((start + t0) / s.time_base), stream=s, backward=True)
            scanner, before = _Scanner(_Area(s.width, s.height, w.region), w.hz, start, end), start
            for f in c.decode(s):
                t = None if f.time is None else f.time - t0
                if t is None or t < start - 1e-6:
                    continue
                if t >= end - 1e-6:
                    break
                scanner.feed(max(t, 0.0), f)
                if t - before >= 0.25:
                    if not tick(t - before):
                        raise Cancelled()
                    before = t
            return scanner.finish()
    except av.error.FFmpegError as e:
        raise VideoError(f"영상을 읽는 중 오류가 났습니다: {Path(w.path).name} ({e})") from e


_mine: tuple | None = None
"""작업 프로세스마다 하나씩 갖는 (할 일, 지나간 시간, 멈춤 신호)."""


def _start_worker(work: _Work, passed, stop) -> None:
    global _mine
    cv2.setNumThreads(1)
    if os.name == "nt":
        import ctypes

        # 읽는 동안에도 다른 프로그램이 느려지지 않게 우선순위를 낮춘다
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    _mine = (work, passed, stop)


def _run_part(start: float, end: float) -> list[_Found]:
    work, passed, stop = _mine

    def tick(dt: float) -> bool:
        with passed.get_lock():
            passed.value += dt
        return not stop.is_set()

    return _scan(work, start, end, 2, tick)


def _scan_all(w: _Work, duration: float, workers: int, say: Callable[[float], None], cancel: threading.Event | None) -> list[list[_Found]]:
    parts = [(float(a), min(float(a) + PART, duration + 1)) for a in np.arange(0, duration, PART)]
    if workers > 1 and len(parts) > 1:
        try:
            return _scan_parallel(w, parts, workers, lambda s: say(s / duration), cancel)
        except BrokenProcessPool:
            pass  # 메모리가 모자라 프로세스가 죽는 일이 있다. 느리더라도 혼자서 끝까지 읽는다
    passed = 0.0

    def tick(dt: float) -> bool:
        nonlocal passed
        passed += dt
        say(passed / duration)
        return cancel is None or not cancel.is_set()

    return [_scan(w, a, b, 0, tick) for a, b in parts]


def _scan_parallel(
    w: _Work, parts: list[tuple[float, float]], workers: int, say: Callable[[float], None], cancel: threading.Event | None
) -> list[list[_Found]]:
    ctx = get_context("spawn")
    passed, stop = ctx.Value("d", 0.0), ctx.Event()
    ex = ProcessPoolExecutor(min(workers, len(parts)), mp_context=ctx, initializer=_start_worker, initargs=(w, passed, stop))
    try:
        jobs = [ex.submit(_run_part, a, b) for a, b in parts]
        while not all(j.done() for j in jobs):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            bad = next((j for j in jobs if j.done() and j.exception()), None)
            if bad:
                raise bad.exception()
            say(passed.value)
            time.sleep(0.1)
        return [j.result() for j in jobs]
    finally:
        stop.set()
        ex.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------- 끊긴 것 잇기


def _join(parts: list[list[_Found]]) -> list[_Found]:
    """구간 경계나 번쩍이는 효과로 끊긴 같은 자막을 하나로 잇는다."""
    out: list[_Found] = []
    for f in sorted((f for p in parts for f in p), key=lambda f: f.start):
        old = next((o for o in reversed(out) if f.start - o.end <= 0.35 and _same(o, f)), None)
        if old is None:
            out.append(f)
            continue
        if f.lasts > old.lasts:
            old.x, old.y, old.ink, old.color = f.x, f.y, f.ink, f.color
        old.end = max(old.end, f.end)
    return [f for f in out if f.lasts >= SHORTEST]


def _same(a: _Found, b: _Found) -> bool:
    """같은 자리에 같은 글자가 있는가."""
    if _overlap(a, b) < 0.8 or abs(a.w - b.w) > 0.3 * a.h:
        return False
    x0, y0, x1, y1 = max(a.x, b.x), max(a.y, b.y), min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    p, q = (f.ink[y0 - f.y : y1 - f.y, x0 - f.x : x1 - f.x] > 127 for f in (a, b))
    return bool((p & q).sum() > 0.7 * (p | q).sum())


# ---------------------------------------------------------------- 글자 모양 맞추기

FONTS = (
    ("malgunbd.ttf", 0, 0), ("malgun.ttf", 0, 0), ("gulim.ttc", 0, 0), ("gulim.ttc", 2, 0), ("batang.ttc", 0, 0), ("batang.ttc", 2, 0),
    ("NotoSansKR-VF.ttf", 0, 400), ("NotoSansKR-VF.ttf", 0, 900), ("NotoSerifKR-VF.ttf", 0, 800), ("H2GTRE.TTF", 0, 0),
    ("H2HDRM.TTF", 0, 0), ("HMKMRHD.TTF", 0, 0), ("H2PORM.TTF", 0, 0), ("HMKMMAG.TTF", 0, 0), ("HANDotumB.ttf", 0, 0),
    ("HanSantteutDotum-Bold.ttf", 0, 0), ("H2GPRM.TTF", 0, 0), ("HANBatangB.ttf", 0, 0), ("H2MJRE.TTF", 0, 0), ("H2GSRB.TTF", 0, 0),
)
"""(파일, 글꼴 번호, 굵기). Windows와 한글·오피스에 들어 있는 것들이고 없는 것은 건너뛴다."""
SYLLABLES = "".join(bytes([a, b]).decode("euc-kr") for a in range(0xB0, 0xC9) for b in range(0xA1, 0xFF))
"""현대 글에 쓰이는 한글 2350자."""
SIDE, GRID, KEEP = 24, 6, 128


class _Glyphs:
    """이 PC에 깔린 글꼴들로 그린 한글과 견주어 글자 하나를 알아본다.

    Windows OCR은 굵거나 꾸민 글꼴에서 비슷한 글자를 늘 똑같이 헷갈려 다수결로도 고쳐지지 않는다. 획의 방향이 어디에 얼마나
    있는지를 뽑은 뒤, 글꼴마다 다른 차이는 누르고 글자마다 다른 차이는 키우는 방향(LDA)으로 옮겨 가까운 글자를 찾는다.
    """

    def __init__(self, fonts: tuple[tuple[str, int, int], ...] = FONTS):
        mid = (np.arange(GRID) + 0.5) * SIDE / GRID - 0.5
        pool = np.exp(-0.5 * ((np.arange(SIDE) - mid[:, None]) / (SIDE / GRID * 0.75)) ** 2)
        self._pool = (pool / pool.sum(axis=1, keepdims=True)).astype(np.float32)
        turn = np.arange(8) * np.pi / 4
        self._turn = np.stack([np.cos(turn), np.sin(turn)], axis=1).astype(np.float32)
        drawn = [self._describe(d) for d in (_draw(*f) for f in fonts) if d is not None]
        self.ready = len(drawn) >= 4
        if not self.ready:
            return
        x = np.stack(drawn)
        mean = x.mean(axis=0)
        self._mu = mean.mean(axis=0)
        within, between = (x - mean).reshape(-1, x.shape[2]), mean - self._mu
        cov = (within.T @ within / len(within)).astype(np.float64)
        cov += 0.02 * np.trace(cov) / len(cov) * np.eye(len(cov))
        inv = np.linalg.inv(np.linalg.cholesky(cov))
        # np.linalg.eigh는 다른 스레드의 행렬 곱과 겹치면 프로그램째 죽는다(numpy 2.4.6의 OpenBLAS). OpenCV는 큰 값부터 행으로 준다
        m = inv @ (between.T @ between) @ inv.T
        _, _, axes = cv2.eigen((m + m.T) / 2)
        self._w = (inv.T @ axes[:KEEP].T).astype(np.float32)
        self._at = (between @ self._w).astype(np.float32)

    def _describe(self, pics: np.ndarray) -> np.ndarray:
        """여덟 방향으로 나눈 획의 세기를 6x6 칸에 모은다."""
        out = []
        for i in range(0, len(pics), 64):
            a = pics[i : i + 64].astype(np.float32)
            g = np.zeros((len(a), 2, SIDE, SIDE), np.float32)
            g[:, 0, :, 1:-1], g[:, 1, 1:-1] = a[:, :, 2:] - a[:, :, :-2], a[:, 2:] - a[:, :-2]
            g = g.reshape(len(a), 2, -1)
            planes = np.maximum(self._turn @ g - 0.7 * np.sqrt((g**2).sum(axis=1, keepdims=True)), 0)
            p = np.sqrt(self._pool @ planes.reshape(-1, SIDE, SIDE) @ self._pool.T).reshape(len(a), -1)
            out.append(p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-6))
        return np.concatenate(out)

    def place(self, cells: list[np.ndarray]) -> np.ndarray:
        """글자 그림을 글자끼리 견줄 수 있는 자리로 옮긴다."""
        return (self._describe(np.stack([_fit(c) for c in cells])) - self._mu) @ self._w

    def away(self, z: np.ndarray) -> np.ndarray:
        """2350자까지의 거리."""
        return (z**2).sum(axis=1)[:, None] + (self._at**2).sum(axis=1) - 2 * z @ self._at.T


def _draw(name: str, index: int, weight: int) -> np.ndarray | None:
    from PIL import Image, ImageDraw, ImageFont

    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name
    if not path.is_file():
        return None
    font = ImageFont.truetype(str(path), 30, index=index)
    if weight:
        font.set_variation_by_axes([weight])
    w, h, row = 48, 44, 50
    sheet = Image.new("L", (w * row, h * (len(SYLLABLES) // row + 1)))
    pen = ImageDraw.Draw(sheet)
    for i, s in enumerate(SYLLABLES):
        pen.text((w * (i % row) + 6, h * (i // row)), s, font=font, fill=255)
    a = np.asarray(sheet)
    return np.stack([_fit(a[h * (i // row) :][:h, w * (i % row) :][:, :w]) for i in range(len(SYLLABLES))])


def _fit(a: np.ndarray) -> np.ndarray:
    """글자가 있는 만큼만 잘라 정해진 크기로 맞춘다. 글꼴마다 다른 너비가 같아진다."""
    out = np.zeros((SIDE, SIDE), np.uint8)
    x, y, w, h = cv2.boundingRect((a > 100).view(np.uint8))
    if w:
        out[1:-1, 1:-1] = cv2.resize(a[y : y + h, x : x + w], (SIDE - 2, SIDE - 2), interpolation=cv2.INTER_AREA)
    return out


_one = threading.Lock()


def _glyphs() -> _Glyphs | None:
    """글꼴 스무 벌을 그리는 데 몇 초 걸린다. 영상을 훑는 동안 미리 만들어 두고 다음 영상에도 쓴다."""
    with _one:  # lru_cache만으로는 첫 계산이 끝나기 전에 또 부르면 두 번 계산한다
        return _made_glyphs()


@lru_cache(maxsize=1)
def _made_glyphs() -> _Glyphs | None:
    try:
        g = _Glyphs()
    except ImportError:
        return None
    return g if g.ready else None


# ---------------------------------------------------------------- 글자 읽기

SIZES = (36, 52, 72)
"""같은 글자를 여러 크기로 읽는다. 크기마다 틀리는 글자가 다르다."""
OTHER = 750.0
"""가장 가까운 한글도 이보다 멀면 한글이 아니라 숫자, 영문, 부호로 본다."""
SPACE = 0.16
"""칸 사이가 그 줄의 평소 간격보다 줄 높이의 이 비율만큼 더 벌어지면 띄어 쓴 것이다."""


@dataclass
class _Cell:
    """글자 한 칸."""

    x0: int
    x1: int
    z: np.ndarray | None = field(default=None, repr=False)
    """한글이면 _Glyphs.place의 값. 숫자나 부호로 보이면 None."""


def _read(ink: np.ndarray, ocr: Ocr) -> list[str]:
    out = []
    for h in SIZES:
        k = h / ink.shape[0]
        g = cv2.resize(ink, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        out.append(" ".join(ocr.text(255 - cv2.copyMakeBorder(g, 24, 24, 24, 24, cv2.BORDER_CONSTANT)).split()))
    return out


def _strokes(ink: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    """더 나눌 필요가 없는 글자 조각들의 가로 범위와, 화소마다 몇 번째 조각인지(1부터). 위아래로 겹친 획은 한 조각이다."""
    h = ink.shape[0]
    n, lab, st, _ = cv2.connectedComponentsWithStats((ink > 100).astype(np.uint8), connectivity=8)
    parts = sorted([int(st[i, 0]), int(st[i, 0] + st[i, 2]), [i]] for i in range(1, n) if st[i, 4] >= max(4, 0.001 * h * h))
    k = 0
    while k < len(parts):
        a = parts[k]
        near = (min(a[1], b[1]) - max(a[0], b[0]) > 0.5 * min(a[1] - a[0], b[1] - b[0]) for b in parts[k + 1 :])
        q = next((k + 1 + i for i, yes in enumerate(near) if yes), None)
        if q is None:
            k += 1
            continue
        b = parts.pop(q)
        parts[k] = [min(a[0], b[0]), max(a[1], b[1]), a[2] + b[2]]
        k = 0
    parts.sort(key=lambda b: b[0] + b[1])
    lut = np.zeros(n, np.int16)
    for k, b in enumerate(parts):
        lut[b[2]] = k + 1
    which, spans = lut[lab], [(b[0], b[1]) for b in parts]
    k = 0
    while k < len(spans):
        a, b = spans[k]
        rim = int(0.2 * h)
        if b - a <= 1.0 * h or b - a <= 2 * rim:
            k += 1
            continue
        # 옆 글자와 붙었다. 얇은 곳을 자르고, 잘못 자른 것은 칸을 고를 때 다시 묶인다
        col = (which == k + 1).sum(axis=0)[a + rim : b - rim]
        cut = a + rim + int(np.argmin(col + 0.1 * np.abs(np.arange(len(col)) - len(col) / 2) / h))
        which[which > k + 1] += 1
        right = which[:, cut:]
        right[right == k + 1] = k + 2
        spans[k : k + 1] = [(a, cut), (cut, b)]
    return spans, cv2.dilate(which, _square(3))


def _cells(ink: np.ndarray, glyphs: _Glyphs) -> list[_Cell]:
    """이어진 조각을 묶어 만들 수 있는 칸을 모두 견주어 보고, 한글로 가장 잘 읽히는 나눔을 고른다."""
    h = ink.shape[0]
    spans, which = _strokes(ink)
    tries: list[tuple[int, int, int, int]] = []
    pics = []
    for i in range(len(spans)):
        x0, x1 = spans[i]
        for j in range(i, len(spans)):
            x0, x1 = min(x0, spans[j][0]), max(x1, spans[j][1])
            if x1 - x0 > 1.22 * h:
                break
            if x1 - x0 >= 0.5 * h:
                a = which[:, x0:x1]
                tries.append((i, j + 1, x0, x1))
                pics.append(ink[:, x0:x1] * ((a > i) & (a <= j + 1)))
    ends: dict[int, list[int]] = {}
    for k, t in enumerate(tries):
        ends.setdefault(t[1], []).append(k)
    z = glyphs.place(pics) if pics else np.zeros((0, KEEP), np.float32)
    far = glyphs.away(z).min(axis=1) if pics else []
    cost, back = [0.0], [(0, -1)]
    for j, (a, b) in enumerate(spans):
        best = (cost[j] + OTHER * max((b - a) / h, 0.12), (j, -1))
        for k in ends.get(j + 1, []):
            i, _, x0, x1 = tries[k]
            best = min(best, (cost[i] + far[k] * (x1 - x0) / h, (i, k)))
        cost.append(best[0] + 30)
        back.append(best[1])
    out, j = [], len(spans)
    while j:
        i, k = back[j]
        out.append(_Cell(*spans[i]) if k < 0 else _Cell(tries[k][2], tries[k][3], z[k]))
        j = i
    return out[::-1]


def _match(cells: str, read: str) -> list[int | None]:
    """OCR이 읽은 글을 칸에 맞춰 늘어놓고, 칸마다 몇 번째 글자가 왔는지 돌려준다.

    한글이 아닌 칸은 cells에 ?로 적혀 있다.
    """
    def differ(a: str, b: str) -> float:
        if a == "?":
            return 0.9 if _hangul(b) else 0.2
        return 0.0 if a == b else 0.8 if _hangul(b) else 1.0

    n, m = len(cells), len(read)
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if i or j:
                cost[i][j] = min(
                    cost[i - 1][j] + (0.4 if cells[i - 1] == "?" else 0.7) if i else 1e9, cost[i][j - 1] + 0.7 if j else 1e9,
                    cost[i - 1][j - 1] + differ(cells[i - 1], read[j - 1]) if i and j else 1e9,
                )
    on: list[int | None] = [None] * n
    i, j = n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + differ(cells[i - 1], read[j - 1]):
            i, j = i - 1, j - 1
            on[i] = j
        elif i and cost[i][j] == cost[i - 1][j] + (0.4 if cells[i - 1] == "?" else 0.7):
            i -= 1
        else:
            j -= 1
    return on


@lru_cache(maxsize=1)
def _more_ocr() -> tuple[Ocr, ...]:
    """OCR 하나는 한 번에 한 장만 읽는다. 여러 개를 두면 그만큼 빨리 읽는다."""
    return tuple(Ocr() for _ in range(3))


def _settle(f: _Found, reads: list[str], glyphs: _Glyphs | None) -> None:
    if glyphs:
        _write(f, reads, _cells(f.ink, glyphs), glyphs)
        return
    # 글꼴이 없는 PC에서는 다른 크기로 읽은 것들과 가장 비슷한 글을 고른다
    like = [np.mean([SequenceMatcher(None, r, o).ratio() for o in reads]) for r in reads]
    f.text, f.sure, f.clear = reads[int(np.argmax(like))], float(max(like)), float(max(like))


MARKS = "%?!*=+~&"
"""칸이 넓어 한글로 보이기 쉬운 부호. OCR은 한글을 이런 부호로 잘못 읽는 일이 드물다."""
SOFT, TRUST, USUAL = 20.0, 1.0, 1.5
"""거리 차이를 확신으로 바꾸는 폭, OCR 표의 무게, 자주 쓰는 글자에 주는 덤. 배운 글꼴을 하나씩 빼고 시험해 정했다."""
COMMON = (
    "이다는을가에고하의지은를기한로어사아서도리해나시있인대자게정그라부으들일수보만주제여장전상과면원구거스관경공었성"
    "안실비요니우습세유동중생것오트적소마했러음까없물당조국방화행용와영무회선연말때재계더할체위발모분개간내단결터미치문신건"
    "심명야던산타학업강민두차지려또각양합된같금운입려않식통른많출품반달드크네저날란점람후남차표진레현호역교추편못번특든"
    "르임포감천준되울불새본배최직난걸줄코집데알설데년프브바파루노피버린군력령약법키먼찾매목외몸복손눈길힘쪽빠잡죠봐봤왔"
    "됩겠갔받쓰써썼열올온잘좀좋큰크킬힐탱딜궁팀맞맵먹멀밀뒤뛰앞옆왼른쉽쉬싸쏘쓸앉않어얼없엔여였예왜워월웨윈율응의읽잃"
    "작잠졌즈즉쯤채처첫청초총충취칠카커컨콜쿨큼킥태텐토통투튼티판팔패퍼펀폭폰풀플필핑함항향허험형혼확활황획효훨흐흔희히"
    "흘깊깨꺼껴꼭꽤끊끌끝끼낮낫낸넓넘놓누느늘능늦님닥닫담답덜덮돌둘둠듯등디딩따땅떨떻뚫띄락랑략량렇렉렸론료류률름릴림릿"
    "막맡머멈며멘몇몰묘묶믿및밑박밖밟방밸뱅벌범벗벽변별병볼봉북붙블빌빛빨뺏뻔뽑뿐삼색석섬속솔송쇼숨숫순술숙승슬슈싶쌓씨씩"
)
"""자주 쓰는 글자. 모양이 거의 같을 때 드문 글자(녜, 뎌, 큅)보다 먼저 고른다."""


def _runs(line: str) -> list[tuple[int, int]]:
    """한글이 아닌 칸이 이어진 곳들의 (처음, 끝 다음)."""
    return [m.span() for m in re.finditer(r"\?+", line)]


def _with_spaces(s: str, k: int) -> int:
    """빈칸을 뺀 k번째 글자가 원래 글에서 몇 번째인지."""
    return [i for i, c in enumerate(s) if c != " "][k]


def _write(f: _Found, reads: list[str], cells: list[_Cell], glyphs: _Glyphs) -> None:
    """글자 모양으로 읽은 것과 OCR이 읽은 것을 칸마다 합친다."""
    han = [i for i, c in enumerate(cells) if c.z is not None]
    far = dict(zip(han, glyphs.away(np.stack([cells[i].z for i in han])))) if han else {}
    line = "".join(SYLLABLES[int(far[i].argmin())] if i in far else "?" for i in range(len(cells)))
    said = [Counter() for _ in cells]
    runs = [Counter() for _ in cells]
    spaced = np.zeros(len(cells))
    for r in reads:
        solid = r.replace(" ", "")
        ends = np.cumsum([len(w) for w in r.split()])
        at = _match(line, solid)
        for i, j in enumerate(at):
            if j is not None:
                said[i][solid[j]] += 1 / len(reads)
                spaced[i] += (j + 1 in ends) / len(reads)
        # 숫자와 부호는 칸 수가 글자 수와 다를 수 있다(%는 세 조각이다). 앞뒤 한글 사이에 읽힌 것을 통째로 견준다
        for i, stop in _runs(line):
            a = at[i - 1] + 1 if i and at[i - 1] is not None else 0 if not i else None
            b = at[stop] if stop < len(at) else len(solid)
            if a is not None and b is not None:
                runs[i][r[_with_spaces(r, a) : _with_spaces(r, b - 1) + 1] if b > a else ""] += 1 / len(reads)
    usual = USUAL * np.isin(list(SYLLABLES), list(COMMON))
    gaps = [b.x0 - a.x1 for a, b in zip(cells, cells[1:])]
    usual_gap = max(float(np.percentile(gaps, 30)), 0.0) if gaps else 0.0
    text, sure, last, done = "", [], None, 0
    for i, c in enumerate(cells):
        if i < done:
            continue
        run, k = runs[i].most_common(1)[0] if runs[i] else ("", 0.0)
        if run and k > 0.5 and not _hangul(run):
            got, p = run, k
            done = next(stop for a, stop in _runs(line) if a == i)
        elif i in far:
            score = (far[i].min() - far[i]) / SOFT + usual
            for s, k in said[i].items():
                if s in SYLLABLES:
                    score[SYLLABLES.index(s)] += TRUST * k
            got, p = SYLLABLES[int(score.argmax())], float(1 / np.exp(score - score.max()).sum())
            mark = next((s for s, k in said[i].items() if s in MARKS and k > 0.6), None)
            if mark and far[i].min() > 350:
                got = mark
        else:
            # 한글이 아닌 칸은 OCR만 믿는다. OCR도 못 읽었으면 배경의 잡티다
            got, p = said[i].most_common(1)[0] if said[i] else ("", 0.0)
            if p <= 0.5:
                continue
        if last is not None and (c.x0 - cells[last].x1 - usual_gap) / f.h - SPACE + 0.12 * (2 * spaced[last] - 1) > 0:
            text += " "
        text, last = text + got, max(i, done - 1)
        sure.append(p)
    # OCR은 가는 글꼴의 %를 0/0으로 읽는다
    text = re.sub(r"(?<=\d)0/0(?![\d/])", "%", text)
    # 한 글자만 이상해도 사람이 봐야 하므로 확신은 가장 약한 세 글자로 정한다
    f.text, f.sure, f.clear = text, float(np.mean(sorted(sure)[:3])) if sure else 0.0, float(np.mean(sure)) if sure else 0.0


# ---------------------------------------------------------------- 자막만 고르기

TEXT_MIN = 26.0
"""자막으로 볼 가장 작은 글자 높이 (세로 1080 화면 기준 화소). 방송 채팅과 선수 이름표는 이보다 작다."""


@dataclass
class _Style:
    """영상에서 가장 많이 쓰인 자막의 모양. 말 자막이다."""

    y: float
    h: float
    x: float
    """줄마다 같은 가로 위치. 가운데 정렬이면 가운데, 아니면 왼쪽 끝."""
    centered: bool
    slack: float
    color: np.ndarray

    def fits(self, f: _Found) -> bool:
        x = f.x + (f.w / 2 if self.centered else 0)
        return (
            0.7 < f.h / self.h < 1.4 and _near(f.color, self.color)
            and abs(f.y + f.h / 2 - self.y) < 1.6 * self.h and abs(x - self.x) < self.slack
        )


def _near(a: np.ndarray, b: np.ndarray) -> bool:
    return float(np.linalg.norm(a - b)) < 70


def _style(lines: list[_Found], area: _Area) -> tuple[_Style, np.ndarray] | None:
    """높이, 자리, 색이 비슷한 줄이 가장 많이 모인 곳을 찾는다."""
    if not lines:
        return None
    y, h, w = (np.array(v, float) for v in zip(*((f.y + f.h / 2, f.h, f.w) for f in lines)))
    mid = np.array([f.x for f in lines]) + w / 2
    color = np.stack([f.color for f in lines])
    weight = w / h * np.minimum([f.lasts for f in lines], 4)
    wide = area.region[2] * area.width / area.step
    # 게임 HUD는 화면 양옆에 모여 있다. 자막은 찾는 범위의 가운데에 온다
    weight[(w < 1.5 * h) | (np.abs(mid / wide - 0.5) > 1 / 6)] = 0
    like = (
        (np.abs(y[:, None] - y) < 0.35 * h[:, None]) & (np.abs(np.log(h[:, None] / h)) < 0.3)
        & (np.linalg.norm(color[:, None] - color, axis=2) < 70)
    )
    score = like @ weight
    best = int(np.argmax(score))
    if score[best] <= 0:
        return None
    on = like[best] & (weight > 0)
    left = mid - w / 2
    spread = [float(np.median(np.abs(v[on] - np.median(v[on])))) for v in (mid, left)]
    centered = spread[0] <= spread[1] + 2
    x = mid if centered else left
    slack = max(0.03 * area.width / area.step, 4 * min(spread))
    y, h, x = (float(np.median(v[on])) for v in (y, h, x))
    return _Style(y, h, x, centered, slack, np.median(color[on], axis=0)), on


def _choose(lines: list[_Found], area: _Area, duration: float, read: Callable[[list[_Found]], None]) -> list[tuple[CaptionKind, _Found]]:
    """찾은 줄에서 자막만 남긴다. read는 줄의 글을 채운다."""
    lines = [f for f in lines if f.h >= TEXT_MIN * area.px and f.lasts < max(0.4 * duration, 15)]
    while True:
        got = _style(lines, area)
        if got is None:
            return []
        style, on = got
        main = [f for f, o in zip(lines, on) if o]
        read(main)
        good = [f for f in main if _hangul(f.text) >= 2 and f.clear >= 0.75]
        # 선수 이름표처럼 늘 같은 글이면 자막이 아니다
        if len(good) * 2 >= len(main) and len({f.text for f in good}) * 2 > len(good):
            break
        lines = [f for f, o in zip(lines, on) if not o]
    rest = [f for f in lines if 0.55 < f.h / style.h < 1.7 and f.w > 0.8 * f.h]
    read([f for f in rest if f.text is None])
    out = []
    said = [f for f in rest if style.fits(f) and _wordy(f)]
    noted = [f for f in rest if f not in said and _wordy(f)]
    # 말 자막 자리에 다른 색으로 나왔거나 *로 감싼 글의 색을 덧붙인 말의 색으로 본다
    other = [f for f in noted if not _near(f.color, style.color)]
    colors = [f.color for f in other if _starred(f.text) or abs(f.y + f.h / 2 - style.y) < 0.5 * style.h]
    for f in said:
        out.append((CaptionKind.NOTE if _starred(f.text) else CaptionKind.SPEECH, f))
    for f in noted:
        if _starred(f.text) or any(_near(f.color, c) for c in colors):
            out.append((CaptionKind.NOTE, f))
    return out


def _hangul(s: str) -> int:
    return sum("가" <= c <= "힣" for c in s)


def _wordy(f: _Found) -> bool:
    """글이라고 볼 만큼 글자가 읽혔는가."""
    return (_hangul(f.text) >= 1 or sum(c.isalnum() for c in f.text) >= 2) and f.clear >= 0.7


def _starred(s: str) -> bool:
    return len(s) > 2 and (s[0] == "*" or s[-1] == "*")


def _blocks(items: list[tuple[CaptionKind, _Found]]) -> list[tuple[CaptionKind, list[_Found]]]:
    """함께 나타났다 함께 사라지는 위아래 줄을 자막 하나로 묶는다."""
    out: list[tuple[CaptionKind, list[_Found]]] = []
    for kind, f in sorted(items, key=lambda x: (x[1].start, x[1].y)):
        for k, block in out:
            g = block[-1]
            if (
                k is kind and _near(f.color, g.color) and abs(f.start - g.start) <= 0.15 and abs(f.end - g.end) <= 0.15
                and abs(f.y - g.y) < 2.2 * max(f.h, g.h) and 0.6 < f.h / g.h < 1.7
            ):
                block.append(f)
                break
        else:
            out.append((kind, [f]))
    return out


# ---------------------------------------------------------------- 전체 과정


def read_captions(
    path: Path,
    *,
    region: Region | None = None,
    hz: float = HZ,
    ocr: Ocr | bool = True,
    progress: Progress | None = None,
    cancel: threading.Event | None = None,
    workers: int | None = None,
) -> list[Caption]:
    """영상에 새겨진 자막을 시간 순서로 돌려준다. 자막이 없으면 빈 목록이다.

    progress(0~1, 설명)은 이 함수를 부른 스레드에서 불린다. cancel을 켜면 Cancelled가 일어난다.
    hz는 새 자막이 나왔는지 찾아보는 횟수다. 시작과 끝은 hz와 관계없이 프레임 단위로 맞춘다.
    ocr에 False를 주면 글자를 읽을 수 없어 빈 목록이다. 이 PC에 한국어 OCR이 없으면 OcrUnavailable이 일어난다.
    긴 영상은 여러 프로세스로 나눠 읽는다. 그래서 프로그램의 시작 파일에는 if __name__ == "__main__"이 꼭 있어야 한다.
    """
    say = progress or (lambda *_: None)
    if ocr is False:
        return []
    ocr = shared_ocr() if ocr is True else ocr
    info = probe(path)
    region = region or DEFAULT_REGION
    stopped = lambda: cancel is not None and cancel.is_set()  # noqa: E731
    learning = ThreadPoolExecutor(1).submit(_glyphs)
    parts = _scan_all(
        _Work(str(path), region, hz), info.duration, default_workers(info.duration) if workers is None else workers,
        lambda x: say(0.85 * min(x, 1.0), "자막을 찾는 중"), cancel,
    )
    area = _Area(info.width, info.height, region)
    engines = [ocr, *_more_ocr()] if ocr is shared_ocr() else [ocr]

    def read(lines: list[_Found]) -> None:
        shapes = learning.result()
        n = len(engines)
        with ThreadPoolExecutor(n) as ex:
            jobs = [ex.submit(lambda k=k: [_read(f.ink, engines[k]) for f in lines[k::n] if not stopped()]) for k in range(n)]
            while not all(j.done() for j in jobs):
                say(0.9, "자막을 읽는 중")
                time.sleep(0.05)
        if stopped():
            raise Cancelled()
        for k, job in enumerate(jobs):
            for f, reads in zip(lines[k::n], job.result()):
                _settle(f, reads, shapes)

    out = []
    for kind, block in _blocks(_choose(_join(parts), area, info.duration, read)):
        if min(f.start for f in block) >= info.duration:
            continue  # 파일에 적힌 길이보다 화면이 조금 더 긴 영상이 있다. 끝이 시작보다 앞서게 되므로 버린다
        block.sort(key=lambda f: (round(f.y / f.h), f.x))
        x0, y0 = min(f.x for f in block), min(f.y for f in block)
        x1, y1 = max(f.x + f.w for f in block), max(f.y + f.h for f in block)
        out.append(
            Caption(
                start=min(f.start for f in block), end=min(max(f.end for f in block), info.duration), text=" ".join(f.text for f in block),
                kind=kind, confidence=round(min(f.sure for f in block), 3), box=area.ratio(x0, y0, x1 - x0, y1 - y0),
            )
        )
    say(1.0, "자막 읽기 끝")
    return sorted(out, key=lambda c: (c.start, c.box[1]))

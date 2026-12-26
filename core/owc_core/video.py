"""영상 읽기. ffmpeg를 따로 설치하지 않아도 되도록 PyAV를 쓴다."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import av
import cv2
import numpy as np

from .schema import VideoInfo

MIN_HEIGHT = 720


class VideoError(RuntimeError):
    """영상을 열거나 읽지 못할 때."""


def fingerprint(path: Path) -> str:
    """파일 이름이 바뀌어도 같은 영상인지 알 수 있는 값. 앞뒤 1MB와 크기로 만든다."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(1 << 20))
        if size > (1 << 20):
            f.seek(max(size - (1 << 20), 0))
            h.update(f.read(1 << 20))
    return h.hexdigest()[:24]


def probe(path: Path) -> VideoInfo:
    path = Path(path)
    if not path.is_file():
        raise VideoError(f"영상 파일을 찾을 수 없습니다: {path}")
    try:
        with av.open(str(path)) as c:
            if not c.streams.video:
                raise VideoError(f"영상이 들어 있지 않은 파일입니다: {path.name}")
            s = c.streams.video[0]
            if s.duration and s.time_base:
                dur = float(s.duration * s.time_base)
            elif c.duration:
                dur = c.duration / av.time_base
            else:
                raise VideoError(f"영상 길이를 알 수 없습니다: {path.name}")
            fps = float(s.average_rate or s.guessed_rate or 30)
            w, h = _display_size(s)
    except av.error.FFmpegError as e:
        raise VideoError(f"영상을 열 수 없습니다: {path.name} ({e})") from e
    return VideoInfo(
        name=path.name, path=str(path), fingerprint=fingerprint(path), duration=dur, width=w, height=h, fps=fps
    )


def _display_size(stream) -> tuple[int, int]:
    """화소가 정사각형이 아닌 영상은 실제로 보이는 크기로 바꾼다."""
    sar = stream.sample_aspect_ratio
    w, h = stream.width, stream.height
    if sar and sar.numerator and sar != 1:
        w = int(round(w * float(sar)))
    return w, h


def _to_bgr(frame: av.VideoFrame, size: tuple[int, int]) -> np.ndarray:
    img = frame.to_ndarray(format="bgr24")
    if (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    return img


def sample(
    path: Path, hz: float = 2.0, start: float = 0.0, end: float | None = None, *,
    changes: list[tuple[float, float]] | None = None, threads: int = 0,
) -> Iterator[tuple[float, np.ndarray]]:
    """일정한 간격으로 (시각, BGR 화면)을 차례로 내준다.

    changes에 리스트를 주면 지나가는 모든 프레임의 (시각, 바로 앞 프레임과의 차이)를 더해 둔다. find_cuts에 넣어 쓴다.
    """
    if hz <= 0:
        raise ValueError("hz는 0보다 커야 합니다")
    step = 1.0 / hz
    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            s.codec_context.thread_count = threads
            size = _display_size(s)
            t0 = float((s.start_time or 0) * s.time_base)
            if start > 0:
                c.seek(int((start + t0) / s.time_base), stream=s, backward=True)
            k = 0
            before = None
            for f in c.decode(s):
                if f.time is None:
                    continue
                t = f.time - t0
                if changes is not None and t >= start - 0.2:
                    small = _thumb(f)
                    if before is not None and t + 1e-6 >= start and (end is None or t <= end + 1e-6):
                        changes.append((t, float(np.abs(small - before).mean())))
                    before = small
                if end is not None and t > end + 1e-6:
                    return
                if t + 1e-6 >= start + k * step:
                    yield max(t, 0.0), _to_bgr(f, size)
                    # 화면이 멈춘 구간에서 밀린 만큼 한꺼번에 내주지 않는다
                    k = int((t - start) / step + 1e-6) + 1
    except av.error.FFmpegError as e:
        raise VideoError(f"영상을 읽는 중 오류가 났습니다: {Path(path).name} ({e})") from e


def _thumb(f: av.VideoFrame) -> np.ndarray:
    """화면 전체를 띄엄띄엄 뽑은 밝기. 모든 프레임에서 부르므로 가벼워야 한다."""
    if f.format.name in ("yuv420p", "yuvj420p", "nv12", "yuv422p", "yuv444p"):
        p = f.planes[0]
        y = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[: f.height, : f.width]
    else:
        y = f.to_ndarray(format="gray")
    a, b = max(f.height // 45, 1), max(f.width // 80, 1)
    return y[a // 2 :: a, b // 2 :: b].astype(np.int16)


CUT_MIN, CUT_RATIO, CUT_NEAR = 28.0, 2.5, 3


def find_cuts(changes: list[tuple[float, float]]) -> list[float]:
    """장면이 한순간에 바뀐 시각. 빠르게 돌아보는 화면이나 번쩍이는 효과는 여러 프레임에 걸쳐 변하므로 걸러진다."""
    order = sorted(changes)
    d = np.array([v for _, v in order])
    out = []
    for i in np.flatnonzero(d >= CUT_MIN):
        near = np.r_[d[max(i - CUT_NEAR, 0) : i], d[i + 1 : i + 1 + CUT_NEAR]]
        if near.size and d[i] >= CUT_RATIO * near.max():
            out.append(order[i][0])
    return out


STILL, STILL_SPAN, STILL_MIN = 0.3, 0.6, 1.0


def find_pauses(changes: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """화면이 멈춰 있던 구간 (시작, 끝). 멈춘 동안에도 자막이나 채팅은 가끔 바뀌므로 잠깐 변한 것은 넘긴다."""
    if len(changes) < 3:
        return []
    order = sorted(changes)
    t, d = np.array([x for x, _ in order]), np.array([v for _, v in order])
    n = max(int(round(STILL_SPAN / max(float(np.median(np.diff(t))), 1e-3))), 3) | 1
    if d.size < n:
        return []
    near = np.lib.stride_tricks.sliding_window_view(np.pad(d, n // 2, mode="edge"), n)
    # 30장짜리 영상을 60장으로 늘리면 같은 화면이 두 번씩 나온다. 중앙값으로 보면 멈춘 것으로 착각한다
    on = np.percentile(near, 80, axis=1) < STILL
    edge = np.flatnonzero(np.diff(np.r_[False, on, False].astype(int)))
    return [(float(t[a]), float(t[b - 1])) for a, b in zip(edge[::2], edge[1::2]) if t[b - 1] - t[a] >= STILL_MIN]


class FrameGrabber:
    """원하는 시각의 화면을 한 장씩 꺼낸다. 검수 화면과 해설 모델 입력에 쓴다."""

    def __init__(self, path: Path):
        try:
            self._c = av.open(str(path))
        except av.error.FFmpegError as e:
            raise VideoError(f"영상을 열 수 없습니다: {Path(path).name} ({e})") from e
        self._s = self._c.streams.video[0]
        self._s.thread_type = "AUTO"
        self._size = _display_size(self._s)
        self._t0 = float((self._s.start_time or 0) * self._s.time_base)

    def at(self, t: float) -> np.ndarray:
        s = self._s
        last = None
        try:
            self._c.seek(int(max(t + self._t0, 0) / s.time_base), stream=s, backward=True)
            for f in self._c.decode(s):
                if f.time is None:
                    continue
                last = f
                if f.time - self._t0 + 1e-6 >= t:
                    break
        except av.error.FFmpegError as e:
            if last is None:
                raise VideoError(f"{t:.2f}초의 화면을 읽을 수 없습니다 ({e})") from e
        if last is None:
            raise VideoError(f"{t:.2f}초의 화면을 읽을 수 없습니다")
        return _to_bgr(last, self._size)

    def close(self) -> None:
        self._c.close()

    def __enter__(self) -> "FrameGrabber":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def content_rect(frames: list[np.ndarray], thresh: int = 18) -> tuple[int, int, int, int]:
    """검은 여백을 뺀 실제 화면 영역 (x, y, 너비, 높이).

    여러 장에서 한 번도 밝아지지 않은 가장자리만 여백으로 본다.
    """
    if not frames:
        raise ValueError("화면이 한 장도 없습니다")
    peak = np.max([f.max(axis=2) for f in frames], axis=0)
    h, w = peak.shape
    # 압축 잡음에 속지 않도록 줄마다 밝은 화소가 2% 넘게 있어야 내용으로 본다
    rows = np.flatnonzero((peak > thresh).mean(axis=1) > 0.02)
    cols = np.flatnonzero((peak > thresh).mean(axis=0) > 0.02)
    if rows.size == 0 or cols.size == 0:
        return 0, 0, w, h
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    if (x1 - x0) < w * 0.4 or (y1 - y0) < h * 0.4:
        return 0, 0, w, h
    return x0, y0, x1 - x0, y1 - y0

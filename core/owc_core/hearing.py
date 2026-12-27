"""영상의 소리에서 누군가 스킬을 쓴 순간을 듣는다.

소리를 0.01초마다의 높낮이 그림(멜 스펙트로그램)으로 바꾸고, 스킬마다 0.04초 간격으로 '지금 썼을 확률'을 낸다.
확률은 셋이다: 나, 나 아닌 누군가, 적. 소리만으로는 편을 가르기 어려워서 따로 낸다.
"""

from __future__ import annotations

import json
import threading
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator
from pathlib import Path

import av
import numpy as np

from .schema import FrameState, Heard
from .video import VideoError

RATE = 32000
HOP = 320
"""0.01초."""
WIN, FFT, MELS = 800, 1024, 128
TOP = 15000.0
PER = 4
"""모델이 내는 한 칸에 들어가는 멜 칸 수."""
TICK = HOP * PER / RATE
CHUNK, PAD = 200, 50
"""한 번에 답을 쓰는 칸 수와 앞뒤로 더 들려주는 칸 수."""
NEAR = 8
"""이 칸 안에서 가장 큰 곳만 소리 하나로 본다."""
FLOOR = 0.1
"""이보다 약한 것은 적어 두지 않는다."""
OTHER, ENEMY = 1, 2
LATE = 0.08
"""정답의 때는 화면에서 읽어 소리보다 이만큼 늦다."""


def _mel(f: np.ndarray | float) -> np.ndarray:
    return 1127 * np.log(1 + np.asarray(f) / 700)


def _bank() -> np.ndarray:
    top = float(_mel(TOP))
    d = top / (MELS + 1)
    f = _mel(np.arange(FFT // 2) * RATE / FFT)
    left = np.arange(MELS)[:, None] * d
    w = np.maximum(0, np.minimum((f - left) / d, (left + 2 * d - f) / d))
    return np.pad(w, ((0, 0), (0, 1))).astype(np.float32)


def spectrogram(x: np.ndarray) -> np.ndarray:
    """(소리 길이, 2) -1~1 → (MELS, 칸). 두 귀의 세기를 더해 하나로 만든다."""
    bank = _bank()
    n = len(x) // HOP
    win = np.zeros(FFT, np.float32)
    win[(FFT - WIN) // 2 : (FFT + WIN) // 2] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / (WIN - 1))
    out = np.empty((MELS, n), np.float32)
    x = x.astype(np.float32)
    y = np.pad(x[1:] - 0.97 * x[:-1], ((FFT // 2, FFT), (0, 0)))
    for a in range(0, n, 2000):
        b = min(a + 2000, n)
        at = np.arange(a, b)[:, None] * HOP + np.arange(FFT)
        power = np.zeros((b - a, FFT // 2 + 1), np.float32)
        for ear in range(2):
            z = np.fft.rfft(y[at, ear] * win, axis=1)
            power += (z.real**2 + z.imag**2).astype(np.float32) / 2
        out[:, a:b] = (np.log(power @ bank.T + 1e-5).T + 4.5) / 5
    return out


def sound(path: Path, cancel: threading.Event | None = None) -> np.ndarray | None:
    """영상의 소리 전체. 소리가 없으면 None."""
    try:
        return _decode(path, cancel)
    except av.error.FFmpegError as e:
        raise VideoError(f"영상의 소리를 읽을 수 없습니다: {Path(path).name} ({e})") from e


def _decode(path: Path, cancel: threading.Event | None) -> np.ndarray | None:
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None
        s = c.streams.audio[0]
        v = c.streams.video[0] if c.streams.video else None
        begin = float((v.start_time or 0) * v.time_base) if v else 0.0
        turn = av.AudioResampler("s16", "stereo", RATE)
        parts: list[np.ndarray] = []
        lead: float | None = None
        for f in _frames(c.decode(s), cancel):
            if lead is None and f.time is not None:
                lead = f.time - begin
            parts += [g.to_ndarray().reshape(-1, 2) for g in turn.resample(f)]
        parts += [g.to_ndarray().reshape(-1, 2) for g in turn.resample(None)] if parts else []
    if not parts:
        return None
    x = np.concatenate(parts)
    # 소리가 화면보다 먼저나 나중에 시작하는 영상이 있다. 화면의 시각에 맞춘다
    k = round((lead or 0.0) * RATE)
    return np.pad(x, ((k, 0), (0, 0))) if k > 0 else x[-k:]


def _frames(it: Iterator, cancel: threading.Event | None) -> Iterator:
    for f in it:
        if cancel is not None and cancel.is_set():
            return
        yield f


class Ear:
    """onnx 하나. 스킬 이름은 모델 안에 적혀 있다."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.log_severity_level = 3
        self._net = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        self.skills: list[str] = json.loads(self._net.get_modelmeta().custom_metadata_map["skills"])

    def chances(self, mel: np.ndarray, tick: Callable[[float], bool] | None = None) -> np.ndarray:
        """(3, 스킬, 칸). tick은 (한 만큼)을 받고, 거짓을 돌려주면 멈춘다."""
        n = mel.shape[1] // PER
        out = np.zeros((3, len(self.skills), n), np.float32)
        full = CHUNK + 2 * PAD
        for a in range(0, n, CHUNK):
            if tick and not tick(a / n):
                break
            part = mel[:, max(a - PAD, 0) * PER : (a + CHUNK + PAD) * PER]
            lead = min(a, PAD)
            x = np.full((1, 1, MELS, full * PER), (np.log(1e-5) + 4.5) / 5, np.float32)
            x[0, 0, :, : part.shape[1]] = part
            b = min(a + CHUNK, n)
            out[:, :, a:b] = self._net.run(None, {"mel": x})[0][0][:, :, lead : lead + b - a]
        return out

    def listen(self, path: Path, tick: Callable[[float], bool] | None = None, cancel: threading.Event | None = None) -> list[Heard] | None:
        x = sound(path, cancel)
        if x is None or len(x) < RATE:
            return None
        return pick(self.chances(spectrogram(x / 32768.0), tick), self.skills)


def present(heard: list[Heard], frames: list[FrameState], around: float = 3.0) -> list[Heard]:
    """그때 경기에 없던 영웅의 스킬은 잘못 들은 것이다. 영웅이 하나도 안 보인 때에는 그대로 둔다."""
    times = [f.t for f in frames]
    out = []
    for h in heard:
        near = frames[bisect_left(times, h.t - around) : bisect_right(times, h.t + around)]
        heroes = {s.hero for f in near for s in f.slots} - {None}
        if not heroes or h.skill.rpartition("__")[0] in heroes:
            out.append(h)
    return out


def pick(p: np.ndarray, skills: list[str]) -> list[Heard]:
    """확률이 솟은 곳마다 하나씩."""
    out = []
    for k, s in enumerate(skills):
        both = np.maximum(p[OTHER, k], p[ENEMY, k])
        wide = np.lib.stride_tricks.sliding_window_view(np.pad(both, NEAR), 2 * NEAR + 1).max(1) if len(both) else both
        last = -NEAR - 1
        for i in np.flatnonzero((both >= wide) & (both >= FLOOR)):
            if i - last <= NEAR:
                continue  # 같은 값이 이어지면 처음 하나만 적는다
            last = i
            a, b = max(i - 2, 0), i + 3
            out.append(Heard(t=round(float(i * TICK + LATE), 2), skill=s, other=round(float(p[OTHER, k, a:b].max()), 4), enemy=round(float(p[ENEMY, k, a:b].max()), 4)))
    return sorted(out, key=lambda h: (h.t, h.skill))

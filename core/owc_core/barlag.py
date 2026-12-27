"""위쪽 체력바의 늦음을 되돌린다.

관전 화면의 체력바는 체력이 바뀐 순간에 따라붙지 않고 0.1~0.3초에 걸쳐 미끄러진다. 97에서 53으로 깎이면 바는 94, 85, 78, 66…으로 간다.
열 명의 화면에 적힌 숫자와 바를 짝지어, 앞뒤 1초의 움직임으로 그 순간의 진짜 체력을 맞히게 가르친 작은 모델을 쓴다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

WINDOW = np.arange(-8, 15)
"""1/20초 단위로 본 앞뒤."""
AHEAD = 2
MOVING = 0.02
"""1초 남짓 동안 바가 이만큼은 움직여야 고친다."""
STEP = 25
UNKNOWN_FULL = 250


def features(raw: np.ndarray, calm: np.ndarray, at: np.ndarray, full: np.ndarray, phase: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(입력, 기준 비율). raw와 calm은 한 선수의 1/20초마다의 비율이고 모르면 -1, 죽었으면 0이다."""
    last = len(raw) - 1
    c = calm[np.clip(at + AHEAD, 0, last)]
    c = np.where(c > 0, c, calm[at])[:, None]
    w = raw[np.clip(at[:, None] + WINDOW, 0, last)]
    off, m = w <= 0, full[:, None].astype(np.float64)
    phase = np.zeros(len(at)) if phase is None else phase
    return np.concatenate([np.where(off, 0, w - c) * 4, off, c, phase[:, None], m / 600, (c * m / STEP) % 1], axis=1).astype(np.float32), c[:, 0]


class BarLag:
    def __init__(self, weights: list[np.ndarray]):
        """weights는 (가중치, 치우침)을 층마다 차례로."""
        if len(weights) % 2 or weights[0].shape[1] != 2 * len(WINDOW) + 4 or weights[-1].shape != (1,):
            raise ValueError("체력바 보정 모델이 규격과 다릅니다")
        self.weights = weights

    @classmethod
    def load(cls, path: Path) -> "BarLag":
        with np.load(path, allow_pickle=False) as z:
            return cls([z[f"w{i}"] for i in range(len(z.files))])

    def save(self, path: Path) -> None:
        with Path(path).open("wb") as f:
            np.savez_compressed(f, **{f"w{i}": w for i, w in enumerate(self.weights)})

    def _run(self, x: np.ndarray) -> np.ndarray:
        for i in range(0, len(self.weights), 2):
            x = x @ self.weights[i].T + self.weights[i + 1]
            if i + 2 < len(self.weights):
                x = np.maximum(x, 0)
        return x[:, 0] / 4

    def fix(self, ticks: np.ndarray, raw: np.ndarray, calm: np.ndarray, full: np.ndarray) -> np.ndarray:
        """ticks(1/20초 번호)마다의 진짜 비율. 죽었거나 모르는 곳은 그대로 둔다."""
        ticks = ticks - ticks[0]
        r, c = (np.full(ticks[-1] + 1, -1.0) for _ in range(2))
        r[ticks], c[ticks] = raw, calm
        for a, b in zip(ticks, ticks[1:]):  # 한두 장 빠진 곳은 앞의 값으로 잇는다
            if 1 < b - a <= 4:
                r[a + 1 : b], c[a + 1 : b] = r[a], c[a]
        m = np.where(full > 0, full, UNKNOWN_FULL)
        x, base = features(r, c, ticks, m)
        hp = np.clip(np.round((base + self._run(x)) * m), 1, m) / m
        # 가만히 있는 바는 그대로 읽는 것이 더 정확하다. 늦는 것은 움직일 때뿐이다
        still = np.ptp(np.where(x[:, len(WINDOW) : 2 * len(WINDOW)] > 0, 0, x[:, : len(WINDOW)] / 4), axis=1) < MOVING
        out = np.where((calm > 0) & ~still, hp, calm)
        for i in range(1, len(out)):  # 1씩 오르내리는 것은 떨림이다
            if out[i] > 0 and out[i - 1] > 0 and abs(out[i] - out[i - 1]) * m[i] <= 1.01 and m[i] == m[i - 1]:
                out[i] = out[i - 1]
        return out

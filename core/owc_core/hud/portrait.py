"""영웅 초상화 알아보기.

사람이 한 번 이름을 붙인 초상화를 기준으로 두고 비교한다. 새 영웅이 나와도 기준 이미지 한 장만 더하면 된다.
칸 배경은 반투명이라 팀 색과 뒤 장면에 따라 바뀌므로 그림이 꽉 차는 오른쪽 부분만 비교한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

SIZE = (116, 76)
"""layout.portrait_crop이 돌려주는 그림의 크기 (너비, 높이)."""
SAME = 0.50
"""이보다 비슷하면 같은 그림으로 본다. 실제 영상에서 다른 영웅끼리는 0.39를 넘지 않았고, 같은 영웅은 죽어서 흐려지거나
기절·강화 표시가 덮여도 0.56 아래로 내려가지 않았다(99%는 0.79 이상)."""
SURE = 0.63
"""같은 영웅이면 한 구간의 가운데 값은 이보다 높다. 실제 영상에서 가장 낮은 것이 0.68이었다.
기준 그림이 없는 자리야는 브리기테와 0.59까지 비슷했다."""
KNOWN = 0.68
"""HeroMatcher의 점수로 이름을 믿는 기준. 조금씩 옮겨 가며 견주므로(SHIFTS) SURE보다 높다. 다른 영상에서 만든 기준 그림으로 잰
한 구간의 가운데 값은 0.73이 가장 낮았고, 기준 그림이 없는 영웅은 0.44, 자리야와 브리기테는 0.65를 넘지 않았다."""
SHIFTS = (-3.0, -1.5, 0.0, 1.5, 3.0)
"""기준 그림을 옮겨 보는 화소 수. HUD 틀이 영상마다 1~2화소씩 다르게 맞아, 그대로 견주면 같은 윈스턴도 0.58까지 떨어진다."""
MARGIN = 0.10
GRID = (4, 3)
WHITE = 225
"""이보다 하얀 곳은 초상화를 덮은 상태 표시로 보고 비교에서 뺀다."""
FLAT = 8.0
"""조각의 밝기 차이가 이보다 작으면 무늬가 없는 곳으로 보고 비중을 줄인다. 잡음을 무늬로 착각하지 않게 한다."""


def describe(crop: np.ndarray) -> np.ndarray:
    """초상화를 숫자 묶음으로 바꾼다. 두 묶음의 내적이 유사도다.

    조각으로 나눠 조각마다 따로 밝기와 대비를 맞춘다. 기절하면 별, 강해지면 화살표가 초상화 한쪽을 덮는데,
    통째로 비교하면 그 하얀 표시가 결과를 좌우하지만 조각으로 나누면 덮인 조각만 어긋난다.
    팀마다 바탕색이 다르고 죽으면 색이 빠지므로 색은 쓰지 않는다.
    """
    if crop.shape[:2] != (SIZE[1], SIZE[0]):
        raise ValueError(f"초상화 크기가 {SIZE[0]}x{SIZE[1]}이어야 합니다: {crop.shape[1]}x{crop.shape[0]}")
    c = cv2.resize(crop[4:74, 36:112], (48, 42), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (0, 0), 0.8).astype(np.float32)
    mark = cv2.dilate((c.min(axis=2) >= WHITE).astype(np.uint8), np.ones((3, 3), np.uint8))
    (nx, ny), (h, w) = GRID, g.shape

    def cut(v: np.ndarray) -> np.ndarray:
        return v.reshape(ny, h // ny, nx, w // nx).transpose(0, 2, 1, 3).reshape(nx * ny, -1)

    tiles, seen = cut(g), 1.0 - cut(mark)
    tiles = (tiles - (tiles * seen).sum(axis=1, keepdims=True) / np.maximum(seen.sum(axis=1, keepdims=True), 1)) * seen
    tiles /= np.maximum(np.linalg.norm(tiles, axis=1, keepdims=True), FLAT * np.sqrt(tiles.shape[1]))
    return (tiles / (np.linalg.norm(tiles) + 1e-6)).ravel()


def _moved(crop: np.ndarray, dx: float, dy: float) -> np.ndarray:
    return cv2.warpAffine(crop, np.float32([[1, 0, dx], [0, 1, dy]]), SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@dataclass
class HeroMatcher:
    keys: list[str] = field(default_factory=list)
    crops: list[np.ndarray] = field(default_factory=list)
    _desc: np.ndarray | None = field(default=None, repr=False)

    def add(self, hero: str, crop: np.ndarray) -> None:
        describe(crop)
        self.keys.append(hero)
        self.crops.append(crop.copy())
        self._desc = None

    def match(self, desc: np.ndarray) -> tuple[str | None, float]:
        """가장 비슷한 영웅과 유사도. 비슷한 기준이 없거나 둘 사이에서 헷갈리면 영웅은 None."""
        if not self.keys:
            return None, 0.0
        if self._desc is None:
            self._desc = np.stack([describe(_moved(c, x, y)) for c in self.crops for x in SHIFTS for y in SHIFTS])
        s = (self._desc @ desc).reshape(len(self.keys), -1).max(axis=1)
        i = int(np.argmax(s))
        best, hero = float(s[i]), self.keys[i]
        rest = [float(v) for v, k in zip(s, self.keys) if k != hero]
        if best < SAME or (rest and best - max(rest) < MARGIN):
            return None, best
        return hero, best

    def save(self, path: Path) -> None:
        if not self.keys:
            raise ValueError("저장할 기준 초상화가 없습니다")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.savez_compressed(f, keys=np.array(self.keys), crops=np.stack(self.crops))

    @classmethod
    def load(cls, path: Path) -> "HeroMatcher":
        with np.load(path, allow_pickle=False) as z:
            return cls(keys=[str(k) for k in z["keys"]], crops=list(z["crops"]))

"""킬로그에 나오는 스킬 그림 알아보기.

게임사의 그림이라 코드와 함께 두지 않는다. 자료 폴더의 heroes/skill_icons.npz에 있고, 없으면 스킬 이름만 비어 있다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..paths import data_root

MELEE = "melee"
SIZE = 52
SAME, MARGIN = 0.60, 0.08


def icons_path() -> Path:
    return data_root() / "heroes" / "skill_icons.npz"


def _perk(key: str) -> bool:
    return key.rpartition("__")[2].startswith("p")


@dataclass
class SkillIcons:
    keys: list[str]
    """'영웅__번호', 특전은 '영웅__p번호', 근접 공격은 melee."""
    names: list[str]
    """한국어 이름."""
    masks: np.ndarray
    """흰 그림의 모양 (개수, SIZE, SIZE)."""

    def match(self, white: np.ndarray, hero: str | None) -> tuple[str | None, float]:
        """white는 그림 자리의 흰 정도. 잡은 영웅이 쓸 수 있는 것 가운데 가장 닮은 것을 고른다."""
        got = []
        for k, m in zip(self.keys, self.masks):
            if k == MELEE or hero and k.rpartition("__")[0] == hero:
                got.append((float(cv2.matchTemplate(white, m, cv2.TM_CCOEFF_NORMED).max()), k))
        got.sort(reverse=True)
        if not got or got[0][0] < SAME:
            return None, got[0][0] if got else 0.0
        close = [k for v, k in got if got[0][0] - v < MARGIN]
        if len(close) > 1:
            # 특전 그림은 원래 스킬 그림에 표시만 더한 것이 많다. 그럴 때는 원래 스킬로 부르고, 서로 다른 스킬이면 모른다고 한다
            base = [k for k in close if not _perk(k)]
            if len(base) != 1:
                return None, got[0][0]
            return base[0], got[0][0]
        return got[0][1], got[0][0]

    def name(self, key: str | None) -> str | None:
        return self.names[self.keys.index(key)] if key in self.keys else None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.savez_compressed(f, keys=np.array(self.keys), names=np.array(self.names), masks=self.masks)

    @classmethod
    def load(cls, path: Path | None = None) -> "SkillIcons | None":
        """파일이 없거나 깨졌으면 None."""
        try:
            with np.load(path or icons_path(), allow_pickle=False) as z:
                return cls([str(k) for k in z["keys"]], [str(n) for n in z["names"]], z["masks"])
        except (OSError, ValueError, KeyError):
            return None

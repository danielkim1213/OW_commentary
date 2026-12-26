"""학습 프로그램의 부분들이 주고받는 자료의 모양. 서로의 저장 방식이나 화면을 몰라도 되게 한다."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

UltState = Literal["number", "ready", "unreadable", "active"]


@dataclass(frozen=True)
class UltSample:
    """궁극기 칸 그림 하나와 사람이 승인한 정답."""

    crop: np.ndarray = field(repr=False)
    """(76, 96, 3) BGR. owc_core.hud.layout.ult_crop의 결과 그대로."""
    state: UltState
    value: int | None = None
    """state가 number일 때만 0~99."""
    video: str = ""
    """영상 id. 학습용과 시험용을 영상 단위로 나눌 때 쓴다."""

    def __post_init__(self) -> None:
        if self.crop.shape != (76, 96, 3):
            raise ValueError(f"궁극기 그림은 (76, 96, 3)이어야 합니다: {self.crop.shape}")
        if (self.state == "number") != (self.value is not None and 0 <= self.value <= 99):
            raise ValueError(f"숫자 상태에는 0~99 값이 있어야 하고, 다른 상태에는 없어야 합니다: {self.state}, {self.value}")

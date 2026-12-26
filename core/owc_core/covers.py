"""모델에 보여주는 장면에서 영상에 새겨진 자막을 가린다.

코칭 영상에는 코치가 하는 말이 자막으로 박혀 있다. 그대로 보여주고 학습하면 모델은 상황을 판단하지 않고 자막을 베끼게 된다.
학습 자료를 만들 때와 해설을 만들 때 모두 이 파일로 가려서 두 입력을 같게 한다.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .analyze import Progress
from .captions import read_captions
from .paths import sub
from .schema import write_text_atomic
from .video import fingerprint

VERSION = 1
"""찾는 방법이 바뀌면 올린다. 저장해 둔 자리를 다시 찾게 된다."""
AROUND_T = 0.3
"""나타나고 사라지는 동안에도 가리도록 앞뒤로 더하는 시간(초)."""
AROUND = 0.35
"""글자 높이의 이만큼 사방으로 넓혀 가린다."""

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Covers:
    """언제 어디를 가릴지. 자리는 화면에 대한 비율 (x, y, 너비, 높이)."""

    items: list[tuple[float, float, Box]] = field(default_factory=list)

    def apply(self, frame: np.ndarray, t: float) -> np.ndarray:
        """t에 보이는 자막을 글자를 알아볼 수 없게 뭉갠 그림. 가릴 것이 없으면 받은 그림을 그대로 돌려준다."""
        out = frame
        H, W = frame.shape[:2]
        for start, end, (x, y, w, h) in self.items:
            if not start - AROUND_T <= t <= end + AROUND_T:
                continue
            pad = AROUND * h * H
            x0, x1 = max(int(x * W - pad), 0), min(int((x + w) * W + pad) + 1, W)
            y0, y1 = max(int(y * H - pad), 0), min(int((y + h) * H + pad) + 1, H)
            if x1 <= x0 or y1 <= y0:
                continue
            if out is frame:
                out = frame.copy()
            # 글자보다 훨씬 큰 칸으로 뭉개 배경의 색만 남긴다
            part = out[y0:y1, x0:x1]
            n = max(round((x1 - x0) / (y1 - y0) / 1.5), 1)
            out[y0:y1, x0:x1] = cv2.resize(cv2.resize(part, (n, 1), interpolation=cv2.INTER_AREA), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        return out


def find_covers(path: Path, progress: Progress | None = None, cancel: threading.Event | None = None) -> Covers:
    """영상에 새겨진 자막의 자리를 찾는다. 13분 영상에 1분쯤 걸리므로 한 번 찾으면 저장해 두고 다시 쓴다."""
    file = sub("cache", "covers") / f"{fingerprint(path)}.json"
    try:
        saved = json.loads(file.read_text(encoding="utf-8"))
        if saved["version"] == VERSION:
            return Covers([(a, b, tuple(box)) for a, b, box in saved["items"]])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    found = Covers([(c.start, c.end, c.box) for c in read_captions(path, progress=progress, cancel=cancel)])
    write_text_atomic(file, json.dumps({"version": VERSION, "items": found.items}))
    return found

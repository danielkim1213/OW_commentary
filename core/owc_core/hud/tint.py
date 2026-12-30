"""칸의 색이 평소와 다른 화면에서 글자를 읽기 좋게 바꾼다.

평소에는 어두운 칸이나 파랑·빨강 칸에 흰 글자다. 대회에 따라 흰 칸에 주황 글자, 주황 칸에 검은 글자가 나온다(월드컵). 글꼴과 자리는 같으므로
색만 '어두운 칸에 흰 글자'로 바꾸면 같은 판독기로 읽을 수 있다.
"""

from __future__ import annotations

import numpy as np

CONTRAST = 40.0
"""글자가 바탕과 이만큼은 달라야 글자로 본다."""
ALREADY = 45.0
"""가장 어두운 채널에서 글자가 바탕보다 이만큼 밝으면 이미 흰 글자다."""
TILE = np.array([150.0, 100.0, 40.0], np.float32)


def whiten(img: np.ndarray, tile: np.ndarray | None = None, force: bool = False) -> np.ndarray | None:
    """흰 글자가 아니면 흰 글자로 바꾼 그림. 이미 흰 글자이거나 글자가 안 보이면 None.

    tile은 바탕색이다. 주지 않으면 가장 흔한 색으로 본다. force면 이미 흰 글자여도 바꾼다.
    """
    x = img.astype(np.float32)
    t = np.median(x.reshape(-1, 3), axis=0) if tile is None else np.asarray(tile, np.float32)
    far = np.linalg.norm(x - t, axis=2)
    top = float(np.percentile(far, 96))
    if top < CONTRAST:
        return None
    ink = x[far >= 0.7 * top]
    if not force and float(np.median(ink.min(axis=1))) - float(t.min()) >= ALREADY:
        return None
    k = np.clip(far / top, 0, 1)[..., None]
    return (TILE * (1 - k) + 250.0 * k).astype(np.uint8)

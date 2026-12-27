"""1인칭 화면에 적힌 숫자 읽기: 왼쪽 아래의 체력(280 | 300)과 소전의 레일건 충전량(0~150).

글자 인식(ocr)보다 빠르고, 밝은 배경 앞에서도 읽는다. 모델은 숫자 자리마다 0~9 또는 '없음'(10)의 확률을 낸다.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .layout import HudFit

BLANK = 10
HEALTH_BOX = (211.7, 894.0, 132, 36)
"""왼쪽 아래 묶음의 기준 좌표에서 "지금 | 최대"가 들어가는 상자. 학습할 때와 같은 자리여야 한다."""
HEALTH_SURE = 0.55
CHARGE_AT, CHARGE_SIZE = (-34, 86), (68, 38)
"""레일건 충전량의 자리. 화면 한가운데(1920x1080 기준)에서 잰 왼쪽 위와 크기."""
CHARGE_LOWER = 4
"""140쯤부터는 숫자가 커졌다 돌아오면서 이만큼 내려앉는다. 두 자리에서 읽어 더 확실한 쪽을 쓴다."""
CHARGE_SURE = 0.6
CHARGE_MOST = 150


class _Digits:
    """입력 "image" (N, 1, 높이, 너비), 출력 "digits" (N, 자리 수, 11)."""

    places: int

    def __init__(self, path: Path, threads: int = 1):
        import onnxruntime as ort

        self._path = str(path)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self._s = ort.InferenceSession(self._path, opt, providers=["CPUExecutionProvider"])
        out = {o.name: o.shape for o in self._s.get_outputs()}
        if "digits" not in out or out["digits"][1:] != [self.places, 11]:
            raise ValueError("숫자 인식 모델의 출력이 규격과 다릅니다")

    def __reduce__(self):
        return type(self), (self._path, 1)

    def _run(self, crops: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """(자리마다의 숫자, 가장 자신 없는 자리의 확률)."""
        x = np.stack(crops).astype(np.float32)[:, None] / 255
        p = self._s.run(["digits"], {"image": x})[0]
        return p.argmax(axis=2), p.max(axis=2).min(axis=1)


def join(digits: Sequence[int]) -> int | None:
    """왼쪽부터 붙여 쓴 숫자. 사이가 비었거나 0으로 시작하면 None."""
    s = "".join(" " if d == BLANK else str(d) for d in digits).strip()
    return int(s) if s and " " not in s and (s == "0" or s[0] != "0") else None


class HealthNumbers(_Digits):
    places = 8

    def read(self, crops: Sequence[np.ndarray]) -> list[tuple[int, int] | None]:
        """(지금 체력, 최대 체력). 숫자가 없거나 확실하지 않으면 None."""
        out: list[tuple[int, int] | None] = []
        for i in range(0, len(crops), 256):
            for d, sure in zip(*self._run(crops[i : i + 256])):
                now, full = join(d[:4]), join(d[4:])
                out.append((now, full) if sure >= HEALTH_SURE and now is not None and full and 100 <= full and now <= full else None)
        return out


class ChargeNumbers(_Digits):
    places = 3

    def read(self, pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> list[int | None]:
        """충전량. pairs는 charge_crops가 잘라 준 그림 둘씩이다."""
        out: list[int | None] = []
        for i in range(0, len(pairs), 128):
            part = pairs[i : i + 128]
            digits, sure = self._run([c for p in part for c in p])
            for k in range(len(part)):
                got = [(sure[j], v) for j in (2 * k, 2 * k + 1) if (v := join(digits[j])) is not None and v <= CHARGE_MOST]
                best = max(got, default=(0.0, None))
                out.append(best[1] if best[0] >= CHARGE_SURE else None)
        return out


def health_crop(frame: np.ndarray, fit: HudFit) -> np.ndarray | None:
    """체력 숫자 그림. 흰 글자는 세 채널이 모두 밝으므로 가장 어두운 채널만 본다. 자리가 화면 밖이면 None."""
    g = fit.bottom_left
    return fit.crop(frame, g, HEALTH_BOX).min(axis=2) if fit.holds(g, HEALTH_BOX) else None


def charge_crops(frame: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """화면 가운데 아래의 충전량 그림 둘."""
    x, y, w, h = rect
    k = h / 1080

    def cut(lower: float) -> np.ndarray:
        m = np.float64([[k, 0, x + w / 2 + CHARGE_AT[0] * k], [0, k, y + h / 2 + (CHARGE_AT[1] + lower) * k]])
        return cv2.warpAffine(frame, m, CHARGE_SIZE, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).min(axis=2)

    return cut(0), cut(CHARGE_LOWER)

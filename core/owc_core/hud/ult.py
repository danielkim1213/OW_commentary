"""궁극기 충전 % 읽기. 학습 프로그램이 만든 작은 인식 모델(ONNX)을 돌린다.

모델 규격
- 입력 "image": float32 (N, 3, 76, 96). layout.ult_crop 그림을 encode로 바꾼 것.
- 출력 "tens": (N, 11) 십의 자리 0~9, 10은 빈칸. "ones": (N, 10) 일의 자리.
- 출력 "state": (N, 4) 순서대로 숫자, 준비 완료(체크 표시), 읽을 수 없음, 쓰는 중(궁극기 그림).
출력은 모두 softmax를 거치기 전의 값이다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SIZE = (96, 76)
BLANK = 10
STATES = ("number", "ready", "unreadable", "active")
ACTIVE = -1
"""궁극기를 쓰는 중이라는 값. 체크 표시가 궁극기 그림으로 바뀌었다가 효과가 끝나면 0%부터 다시 찬다."""
MIN_CONF = 0.70


def encode(crops: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """학습할 때와 읽을 때 같은 입력을 만들기 위해 반드시 이 함수를 쓴다."""
    a = np.stack(list(crops))
    if a.shape[1:] != (SIZE[1], SIZE[0], 3):
        raise ValueError(f"궁극기 그림 크기가 {SIZE[0]}x{SIZE[1]}이어야 합니다: {a.shape}")
    return (a.astype(np.float32) / 255.0 - 0.5).transpose(0, 3, 1, 2)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def guess(tens: np.ndarray, ones: np.ndarray, state: np.ndarray) -> list[tuple[str, int | None, float]]:
    """모델 출력을 (상태, 숫자, 확신)으로 바꾼다. 확신이 낮아도 무엇으로 읽었는지 그대로 알려 준다."""
    t, o, s = _softmax(tens), _softmax(ones), _softmax(state)
    out: list[tuple[str, int | None, float]] = []
    for i, k in enumerate(s.argmax(axis=1)):
        if STATES[k] != "number":
            out.append((STATES[k], None, float(s[i, k])))
            continue
        a, b = int(t[i].argmax()), int(o[i].argmax())
        out.append(("number", b if a == BLANK else a * 10 + b, float(s[i, k] * t[i, a] * o[i, b])))
    return out


def decode(tens: np.ndarray, ones: np.ndarray, state: np.ndarray) -> list[tuple[int | None, float]]:
    """모델 출력을 (%, 확신)으로 바꾼다. 준비 완료는 100, 쓰는 중은 ACTIVE다. 확신이 낮으면 값은 None."""
    return [({"ready": 100, "active": ACTIVE}.get(k, v), c) if c >= MIN_CONF else (None, c) for k, v, c in guess(tens, ones, state)]


class UltReader:
    def __init__(self, path: Path, threads: int = 2):
        import onnxruntime as ort

        self._path = str(path)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self._s = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
        names = {o.name for o in self._s.get_outputs()}
        if not {"tens", "ones", "state"} <= names:
            raise ValueError(f"궁극기 인식 모델의 출력 이름이 규격과 다릅니다: {sorted(names)}")

    def __reduce__(self):
        """다른 프로세스로 보낼 때는 파일 위치만 넘기고 거기서 다시 연다. 여럿이 함께 돌므로 스레드는 하나만 쓴다."""
        return UltReader, (self._path, 1)

    def read(self, crops: list[np.ndarray]) -> list[tuple[int | None, float]]:
        return decode(*self._run(crops))

    def guess(self, crops: list[np.ndarray]) -> list[tuple[str, int | None, float]]:
        """확신이 낮은 것까지 (상태, 숫자, 확신)으로 돌려준다. 검수할 그림의 정답을 짐작할 때 쓴다."""
        return [x for a in range(0, len(crops), 256) for x in guess(*self._run(crops[a : a + 256]))]

    def _run(self, crops: list[np.ndarray]) -> list[np.ndarray]:
        return self._s.run(["tens", "ones", "state"], {"image": encode(crops)})

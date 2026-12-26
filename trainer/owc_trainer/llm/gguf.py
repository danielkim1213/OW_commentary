"""GGUF 파일 앞부분의 정보만 읽는다. 모델을 켜지 않고 이름, 압축 방식, 대화 틀을 확인할 때 쓴다. 표준 라이브러리만 쓴다."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, BinaryIO

_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
QUANT = {0: "F32", 1: "F16", 7: "Q8_0", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 32: "BF16"}
"""general.file_type 값의 이름 (llama.cpp의 llama_ftype)."""


class GgufError(ValueError):
    """GGUF 파일이 아니거나 깨졌을 때."""


def metadata(path: Path, lists: bool = False) -> dict[str, Any]:
    """파일에 적힌 정보. 단어 목록처럼 긴 목록은 lists를 켤 때만 담고, 아니면 길이만 담는다."""
    try:
        with Path(path).open("rb") as f:
            if f.read(4) != b"GGUF":
                raise GgufError(f"GGUF 파일이 아닙니다: {Path(path).name}")
            _version, _tensors, n = struct.unpack("<IQQ", f.read(20))
            out = {}
            for _ in range(n):
                key = _text(f)
                out[key] = _value(f, struct.unpack("<I", f.read(4))[0], lists)
            return out
    except (struct.error, KeyError, UnicodeDecodeError, MemoryError, OverflowError) as e:
        raise GgufError(f"GGUF 파일이 깨져 있습니다: {Path(path).name}") from e


def _text(f: BinaryIO) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    if n > 1 << 26:
        raise OverflowError(n)
    return f.read(n).decode("utf-8")


def _value(f: BinaryIO, kind: int, lists: bool) -> Any:
    if kind == 8:
        return _text(f)
    if kind == 9:
        sub, n = struct.unpack("<IQ", f.read(12))
        if sub == 8:
            items = [_text(f) for _ in range(n)]
        else:
            size = struct.calcsize("<" + _FMT[sub])
            items = list(struct.unpack(f"<{n}{_FMT[sub]}", f.read(size * n)))
        return items if lists or n <= 16 else n
    return struct.unpack("<" + _FMT[kind], f.read(struct.calcsize("<" + _FMT[kind])))[0]


def quant(meta: dict[str, Any]) -> str:
    return QUANT.get(meta.get("general.file_type"), "모름")

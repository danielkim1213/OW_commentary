"""글자 읽기. Windows에 들어 있는 OCR을 쓴다. 한국어와 영어를 함께 읽는다."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass

import cv2
import numpy as np


class OcrUnavailable(RuntimeError):
    """이 PC에서 OCR을 쓸 수 없을 때."""


@dataclass(frozen=True)
class Word:
    text: str
    x: float
    y: float
    w: float
    h: float


class Ocr:
    """WinRT 호출은 전용 스레드 하나에서만 한다. 어느 스레드에서 불러도 된다."""

    def __init__(self, language: str = "ko"):
        try:
            from winrt.windows.globalization import Language
            from winrt.windows.media.ocr import OcrEngine
        except ImportError as e:
            raise OcrUnavailable("Windows OCR 패키지가 설치되어 있지 않습니다") from e
        lang = Language(language)
        if not OcrEngine.is_language_supported(lang):
            raise OcrUnavailable(
                f"Windows에 '{language}' OCR이 없습니다. 설정 > 시간 및 언어 > 언어에서 한국어를 추가해 주세요."
            )
        self._engine = OcrEngine.try_create_from_language(lang)
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, name="owc-ocr", daemon=True).start()

    def words(self, img: np.ndarray) -> list[Word]:
        return asyncio.run_coroutine_threadsafe(self._run(img), self._loop).result(timeout=20)

    def text(self, img: np.ndarray) -> str:
        return " ".join(w.text for w in self.words(img)).strip()

    async def _run(self, img: np.ndarray) -> list[Word]:
        from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.storage.streams import DataWriter

        bgra = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA if img.ndim == 2 else cv2.COLOR_BGR2BGRA)
        h, w = bgra.shape[:2]
        dw = DataWriter()
        dw.write_bytes(bgra.tobytes())
        bmp = SoftwareBitmap.create_copy_from_buffer(dw.detach_buffer(), BitmapPixelFormat.BGRA8, w, h)
        res = await self._engine.recognize_async(bmp)
        out = []
        for line in res.lines:
            for q in line.words:
                r = q.bounding_rect
                out.append(Word(q.text, r.x, r.y, r.width, r.height))
        return out


_shared: dict[str, Ocr] = {}
_lock = threading.Lock()


def shared_ocr(language: str = "ko") -> Ocr:
    with _lock:
        if language not in _shared:
            _shared[language] = Ocr(language)
        return _shared[language]


def prepare(
    img: np.ndarray, scale: float = 1.0, pad: int = 16, *, luma: bool = False, sharpen: float = 0.0, gamma: float = 1.0, trim: bool = False,
    tilt: float = 0.0,
) -> np.ndarray:
    """OCR이 잘 읽도록 밝은 글자를 흰 바탕의 검은 글자로 바꾸고 여백을 준다. tilt는 오른쪽 위로 기운 글자를 바로 세우는 정도다."""
    if tilt:
        h, w = img.shape[:2]
        m = np.float32([[1, 0, 0], [tilt, 1, -tilt * w / 2]])
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # 흰 글자는 세 채널이 모두 밝다. 가장 어두운 채널을 쓰면 파랑·빨강 바탕이 사라진다
    g = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if luma else img.min(axis=2)) if img.ndim == 3 else img
    g = g.astype(np.float32)
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    if sharpen:
        g = g + sharpen * (g - cv2.GaussianBlur(g, (0, 0), max(scale, 1.0) * 0.8))
    lo, hi = np.percentile(g, 30), np.percentile(g, 99.5)
    out = 255 - (np.clip((g - lo) / max(hi - lo, 1), 0, 1) ** gamma * 255).astype(np.uint8)
    if trim:
        ink = np.flatnonzero((out < 128).any(axis=0))
        if ink.size:
            m = int(2 * scale)
            out = out[:, max(int(ink[0]) - m, 0) : int(ink[-1]) + m]
    return cv2.copyMakeBorder(out, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)

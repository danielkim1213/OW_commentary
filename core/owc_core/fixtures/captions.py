"""자막을 새겨 넣은 가짜 영상. 배경은 가상 경기이고 문장도 지어낸 것이다."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .synth import _font, render, stretched, write_video

WHITE, YELLOW = (255, 255, 255), (255, 232, 20)


@dataclass(frozen=True)
class Sub:
    """자막 하나. 줄은 \\n으로 나눈다."""

    start: float
    end: float
    text: str
    color: tuple[int, int, int] = WHITE
    y: float = 0.77
    """글자 가운데의 높이 (화면에 대한 비율)."""


@dataclass(frozen=True)
class Look:
    """자막의 모양. 크기는 세로 1080 화면 기준 화소다."""

    font: str = "malgunbd.ttf"
    size: int = 56
    border: int = 4
    band: int = 0
    """글자 뒤에 까는 검은 띠의 진하기(0~255). 0이면 없다."""


SUBS = (
    Sub(5.0, 6.2, "왼쪽 골목으로 돌아가는 선택이 좋았어요."),
    Sub(6.2, 7.4, "방벽 뒤에 숨어 있는 편이 낫습니다."),
    Sub(6.6, 8.2, "*여기서 뒤를 봤어야 함*", YELLOW, 0.70),
    Sub(8.2, 9.4, "치유사가 먼저 쓰러지면"),
    Sub(10.0, 11.2, "왜 갑자기 뛰어 들어갔을까요?"),
    Sub(11.4, 12.4, "*체력이 30% 남은 장면*", YELLOW),
    Sub(12.4, 13.6, "높은 자리를 잡으면 시야가 넓어져요."),
)


@lru_cache(maxsize=64)
def _layer(sub: Sub, look: Look, w: int, h: int) -> np.ndarray:
    """투명한 바탕에 그린 자막. RGBA, 알파를 미리 곱해 둔다."""
    k = h / 1080
    size, border = max(int(look.size * k), 8), max(int(round(look.border * k)), 1) if look.border else 0
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d, font, lines = ImageDraw.Draw(img), _font(look.font, size), sub.text.split("\n")
    step = int(size * 1.35)
    for i, s in enumerate(lines):
        x, y = w / 2, h * sub.y + (i - (len(lines) - 1) / 2) * step
        if look.band:
            a, b, c, e = d.textbbox((x, y), s, font=font, anchor="mm")
            d.rectangle([a - size * 0.4, b - size * 0.2, c + size * 0.4, e + size * 0.2], fill=(0, 0, 0, look.band))
        d.text((x, y), s, font=font, anchor="mm", fill=(*sub.color, 255), stroke_width=border, stroke_fill=(0, 0, 0, 255))
    out = np.asarray(img, np.float32) / 255
    return np.dstack([out[..., 2::-1] * out[..., 3:], out[..., 3:]])


@lru_cache(maxsize=32)
def _scene(k: int) -> np.ndarray:
    """배경은 0.8초마다만 바뀐다. 경기 화면을 그리는 데 시간이 많이 걸려서 여러 영상이 함께 쓴다."""
    return render(k * 0.8)


def draw(t: float, subs: tuple[Sub, ...] = SUBS, look: Look = Look(), w: int = 1920, h: int = 1080) -> np.ndarray:
    """t초의 화면. BGR."""
    img = cv2.resize(_scene(int(t / 0.8 + 1e-6)), (w, h), interpolation=cv2.INTER_AREA)
    for s in subs:
        if s.start - 1e-6 <= t < s.end - 1e-6:
            layer = _layer(s, look, w, h)
            y0, y1 = (int(v) for v in np.flatnonzero(layer[..., 3].any(axis=1))[[0, -1]])
            cut, part = img[y0 : y1 + 1], layer[y0 : y1 + 1]
            img[y0 : y1 + 1] = (cut * (1 - part[..., 3:]) + part[..., :3] * 255).astype(np.uint8)
    return img


def write_captioned(
    path: Path, start: float = 4.5, end: float = 13.9, fps: int = 10, *, subs: tuple[Sub, ...] = SUBS, look: Look = Look(),
    w: int = 1920, h: int = 1080,
) -> list[Sub]:
    """자막을 얹은 가상 경기 영상을 저장하고, 영상 시각으로 옮긴 정답을 돌려준다."""
    write_video(path, start, end, fps, stretched(w, h), draw=lambda t: draw(round(t, 6), subs, look, w, h))
    return [replace(s, start=s.start - start, end=s.end - start) for s in subs if s.start < end]

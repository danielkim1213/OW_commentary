"""가상 경기를 실제 HUD와 같은 배치로 그린다. 영웅 그림은 id로 만든 무늬라서 게임 그림이 아니다.

사용: python -m owc_core.fixtures.synth 저장할파일.mp4
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..hud.control import PCT_L, PCT_R, ROW_H, SCORE_L, SCORE_R
from ..hud.layout import Group, load_profile
from ..schema import SLOTS, TEAM_SIZE, CenterState, Side, SlotState, ViewKind
from .scenario import DURATION, Moment, moment

FONTS = Path("C:/Windows/Fonts")
BLUE, RED = (30, 170, 215), (215, 25, 80)
P = load_profile()


@lru_cache(maxsize=None)
def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


@lru_cache(maxsize=None)
def portrait(hero: str) -> Image.Image:
    """영웅마다 다른 무늬. 58x38, 왼쪽 일부는 투명하다."""
    rng = np.random.default_rng(_seed(hero))
    k = 4
    img = Image.new("RGBA", (58 * k, 38 * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    base = tuple(int(x) for x in rng.integers(40, 200, 3))
    d.polygon([(10 * k, 38 * k), (16 * k, 2 * k), (58 * k, 0), (58 * k, 38 * k)], fill=(*base, 255))
    for _ in range(14):
        c = tuple(int(x) for x in rng.integers(10, 250, 3))
        x, y = rng.integers(16, 56) * k, rng.integers(0, 36) * k
        w, h = rng.integers(4, 20) * k, rng.integers(4, 16) * k
        if rng.random() < 0.5:
            d.ellipse([x, y, x + w, y + h], fill=(*c, 255))
        else:
            d.polygon([(x, y), (x + w, y + h // 2), (x + w // 3, y + h)], fill=(*c, 255))
    return img.resize((58, 38), Image.LANCZOS)


def _bar(s: SlotState, w: int, h: int) -> Image.Image:
    """25마다 한 칸이고 21칸을 넘지 않는 체력바. 칸 사이 선이 1.3px라서 가로로 8배 크게 그린 뒤 줄인다."""
    k, hp, blocks = 8, s.hp, min(s.hp_max // 25, 21)
    armor, shield, over = hp - s.over - s.shield - s.armor, hp - s.over - s.shield, hp - s.over
    img = Image.new("RGBA", (w * k, h), (14, 14, 18, 255))
    d = ImageDraw.Draw(img)
    step = w * k / blocks
    for b in range(blocks):
        part = min(max(hp * blocks - b, 0.0), 1.0)
        if part <= 0:
            break
        at = b * step
        for start, color in ((0, (250, 250, 250)), (armor, (236, 126, 22)), (shield, (30, 156, 236)), (over, (24, 200, 84))):
            x = max(at, start * w * k)
            if x < at + (step - 1.3 * k) * part - 1:
                d.rectangle([x, 0, at + max((step - 1.3 * k) * part, 1), h], fill=(*color, 255))
    return img.resize((w, h), Image.BOX)


def _slot(d: ImageDraw.ImageDraw, img: Image.Image, i: int, m: Moment) -> None:
    s = m.state.slots[i]
    x = P.slot_x[i]
    color = BLUE if i < TEAM_SIZE else RED
    d.rectangle([x, P.tile_y[0], x + P.slot_w - 1, P.tile_y[1] - 1], fill=(*color, 215))
    if s.ult >= 100:
        d.ellipse([x + 12, 80, x + 38, 106], fill=(120, 235, 255, 255), outline=(255, 255, 255, 255), width=3)
    else:
        num = _font("ARIALNBI.TTF", 32)
        w = d.textlength(str(s.ult), font=num)
        d.text((x + 25 - w / 2, 75), str(s.ult), font=num, fill=(255, 255, 255, 255))
        d.text((x + 27 + w / 2, 89), "%", font=_font("ARIALNBI.TTF", 17), fill=(235, 235, 235, 255))
    art = portrait(s.hero)
    if not s.alive:
        gray = art.convert("LA").convert("RGBA").point(lambda v: int(v * 0.5))
        gray.putalpha(art.getchannel("A"))
        art = gray
    img.alpha_composite(art, (x + 42, P.tile_y[0]))
    # 살아 있는 이름칸은 팀 색이 섞인 반투명이고, 죽으면 새까매진다
    plate = (9, 9, 13, 240) if not s.alive else (40, 72, 104, 215) if i < TEAM_SIZE else (104, 28, 54, 215)
    d.rectangle([x, P.name_y[0], x + P.slot_w - 1, P.name_y[1] - 1], fill=plate)
    f = _font("malgunbd.ttf", 15)
    w = d.textlength(m.names[i], font=f)
    d.text((x + (P.slot_w - w) / 2, P.name_y[0] + 2), m.names[i], font=f, fill=(245, 245, 245, 255))
    if not s.alive:
        a, b = x + P.slot_w // 2, P.bar_y[0] + 5
        for k in (-1, 1):
            d.line([a - 8, b - 6 * k, a + 8, b + 6 * k], fill=(200, 25, 30, 220), width=5)
    else:
        d.rectangle([x, P.bar_y[0] - 2, x + P.slot_w - 1, P.bar_y[1] + 1], fill=(14, 14, 18, 235))
        img.alpha_composite(_bar(s, P.bar_x[1] - P.bar_x[0], P.bar_y[1] - P.bar_y[0]), (x + P.bar_x[0], P.bar_y[0]))
    if m.state.pov == i and m.view is not ViewKind.FREE:
        d.rectangle([x, P.underline_y[0], x + P.slot_w - 1, P.underline_y[1] - 1], fill=(255, 150, 30, 235))


def _center(d: ImageDraw.ImageDraw, m: Moment) -> None:
    c = m.state.center

    def put(box: str, text: str, size: int, bold: bool = True) -> None:
        x, y, w, h = P.center[box]
        f = _font("malgunbd.ttf" if bold else "malgun.ttf", size)
        d.text((x + (w - d.textlength(text, font=f)) / 2, y + (h - size * 1.35) / 2), text, font=f, fill=(250, 250, 250, 255))

    d.rectangle([720, 28, 1198, 82], fill=(24, 28, 40, 205))
    clock = lambda v: f"{int(v) // 60}:{int(v) % 60:02d}"  # noqa: E731
    put("clock_left", clock(c.clock_left), 19)
    put("clock_right", clock(c.clock_right), 19)
    put("progress_left", c.progress_left, 15)
    put("progress_right", c.progress_right, 15)
    put("objective", c.objective, 17)
    put("score_left", "1", 26)
    put("score_right", "1", 26)


def _bottom(img: Image.Image, m: Moment) -> None:
    """1인칭 화면 아래 왼쪽의 체력과 이름표. 실제 화면처럼 오른쪽 위로 살짝 기울인다."""
    i = m.state.pov
    s = m.state.slots[i]
    flat = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(flat)
    d.rectangle([160, 890, 432, 1012], fill=(18, 20, 28, 150))
    d.text((215, 896), str(round(s.hp * s.hp_max)), font=_font("segoeuib.ttf", 33), fill=(255, 255, 255, 255))
    x = 224 + d.textlength(str(round(s.hp * s.hp_max)), font=_font("segoeuib.ttf", 33))
    d.line([x, 908, x, 926], fill=(200, 200, 200, 110), width=1)
    d.text((x + 8, 900), str(s.hp_max), font=_font("segoeuib.ttf", 26), fill=(225, 225, 225, 230))
    n = s.hp_max // 25
    for b in range(n):
        a = 169 + b * 245 / n
        d.rectangle([a, 936, a + 245 / n - 2, 966], fill=(250, 250, 250, 255) if b < s.hp * n else (40, 44, 56, 200))
    d.rectangle([169, 972, 196, 1000], fill=(*(BLUE if i < TEAM_SIZE else RED), 255))
    d.text((203, 973), m.names[i], font=_font("malgunbd.ttf", 20), fill=(240, 240, 240, 255))
    img.alpha_composite(flat.transform(img.size, Image.AFFINE, (1, 0, 0, 0.05, 1, -0.05 * 169), Image.BICUBIC))


def _control(d: ImageDraw.ImageDraw, c: CenterState) -> None:
    """점령전 점수판. 다음 거점까지 남은 시간이 나오면 한 칸, 추가 시간 글자가 나오면 조금 더 아래로 내려간다."""
    y = 103 if c.overtime else 91 if c.opens_in is not None else 50
    f = _font("segoeuib.ttf", 26)

    def cell(b: tuple[int, int], text: str, side: Side) -> None:
        color = BLUE if side is Side.LEFT else RED
        on = c.owner is side
        d.rectangle([b[0], y, b[0] + b[1] - 1, y + ROW_H - 1], fill=(*color, 235) if on else (16, 18, 26, 175))
        d.text((b[0] + (b[1] - d.textlength(text, font=f)) / 2, y + 7), text, font=f, fill=(255, 255, 255, 255) if on else (*color, 255))

    cell(SCORE_L, str(c.score_left), Side.LEFT)
    cell(PCT_L, c.progress_left, Side.LEFT)
    cell(PCT_R, c.progress_right, Side.RIGHT)
    cell(SCORE_R, str(c.score_right), Side.RIGHT)
    d.polygon([(959, y - 5), (989, y + 25), (959, y + 55), (929, y + 25)], fill=(30, 32, 44, 235), outline=(210, 210, 220, 255))
    if c.opens_in is not None:
        d.rectangle([780, 36, 1148, 70], fill=(12, 14, 20, 225))
        d.text((795, 41), "플래시포인트 활성화까지 남은 시간:", font=_font("malgun.ttf", 15), fill=(235, 235, 235, 255))
        left = f"{int(c.opens_in) // 60}:{int(c.opens_in) % 60:02d}" if c.opens_in >= 10 else f"{c.opens_in:.1f}"
        d.text((1086, 38), left, font=_font("segoeuib.ttf", 20), fill=(255, 255, 255, 255))
    if c.overtime:
        d.text((910, 50), "추가 시간", font=_font("malgunbd.ttf", 24), fill=(255, 200, 60, 255))


def hud_layer(m: Moment) -> np.ndarray:
    """기준 크기(1918x1090)의 투명 HUD 그림. BGRA."""
    img = Image.new("RGBA", (P.ref_w, P.ref_h), (0, 0, 0, 0))
    if m.state.hud:
        d = ImageDraw.Draw(img)
        for i in range(SLOTS):
            _slot(d, img, i, m)
        if m.state.center.score_left is not None:
            _control(d, m.state.center)
        else:
            _center(d, m)
        if m.view is ViewKind.FIRST_PERSON:
            _bottom(img, m)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGBA2BGRA)


# ---------------------------------------------------------------- 배경


@lru_cache(maxsize=8)
def _world(seed: int) -> np.ndarray:
    """시점마다 다른 배경 그림. 건물처럼 곧은 선과 얼룩을 섞는다."""
    rng = np.random.default_rng(seed)
    tint = rng.integers(60, 150, 3)
    muted = lambda lo, hi, shape: np.clip(rng.integers(lo, hi, (*shape, 1)) + (tint - 100) + rng.integers(-18, 18, (*shape, 3)), 0, 255)  # noqa: E731
    img = cv2.resize(muted(40, 190, (24, 36)).astype(np.uint8), (2880, 1920), interpolation=cv2.INTER_CUBIC)
    for _ in range(140):
        x, y = int(rng.integers(0, 2700)), int(rng.integers(0, 1800))
        w, h = int(rng.integers(20, 420)), int(rng.integers(20, 300))
        c = tuple(int(v) for v in muted(20, 235, (1,))[0])
        cv2.rectangle(img, (x, y), (x + w, y + h), c, -1 if rng.random() < 0.7 else 3)
    return img


def background(m: Moment, t: float, w: int, h: int) -> np.ndarray:
    if m.view is ViewKind.NO_GAME:
        # 중계석처럼 거의 움직이지 않는 화면
        img = cv2.resize(_world(999)[300:1200, 400:2000], (w, h))
        cv2.circle(img, (w // 3, h // 2), h // 5, (120, 160, 210), -1)
        cv2.circle(img, (2 * w // 3 + int(6 * np.sin(t * 3)), h // 2), h // 5, (110, 150, 200), -1)
        return img
    world = _world((m.state.pov if m.state.pov is not None else 50) + (100 if m.view is ViewKind.THIRD_PERSON else 0))
    # 시점이 계속 흔들리도록 서로 다른 주기로 움직인다
    cw, ch = 1500, 1500 * h // w
    x = (world.shape[1] - cw) / 2 * (1 + 0.95 * np.sin(t * 0.9 + 1))
    y = (world.shape[0] - ch) / 2 * (1 + 0.95 * np.sin(t * 1.3))
    a = np.array([[cw / w, 0, x], [0, ch / h, y]], np.float64)
    return cv2.warpAffine(world, a, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)


# ---------------------------------------------------------------- 화면 비율


@dataclass(frozen=True)
class Placement:
    """HUD 묶음 네 개를 화면 어디에 어떤 크기로 놓을지."""

    w: int
    h: int
    left: Group
    right: Group
    center: Group
    bottom: Group


def stretched(w: int = 1920, h: int = 1080) -> Placement:
    """기준 화면 전체를 w x h로 늘리거나 줄인 모양."""
    g = Group(ox=0, oy=0, sx=w / P.ref_w, sy=h / P.ref_h)
    return Placement(w, h, g, g, g, g)


def native(w: int, h: int) -> Placement:
    """글자 모양은 그대로이고 좌우 묶음이 화면 양 끝에 붙는 모양."""
    k = h / P.ref_h
    left = Group(ox=0, oy=0, sx=k, sy=k)
    return Placement(
        w, h, left, Group(ox=w - k * P.ref_w, oy=0, sx=k, sy=k), Group(ox=(w - k * P.ref_w) / 2, oy=0, sx=k, sy=k), left
    )


def render(t: float, place: Placement | None = None, source: Callable[[float], Moment] = moment) -> np.ndarray:
    """t초의 화면. BGR."""
    place = place or stretched()
    m = source(t)
    img = background(m, t, place.w, place.h).astype(np.float32)
    if not m.state.hud:
        return img.astype(np.uint8)
    layer = hud_layer(m)
    regions = [
        (place.left, (0, 60, 640, 200)), (place.right, (1280, 60, 1918, 200)),
        (place.center, (640, 0, 1280, 200)), (place.bottom, (0, 840, 640, 1090)),
    ]
    for g, (x0, y0, x1, y1) in regions:
        part = layer[y0:y1, x0:x1].astype(np.float32)
        part[..., :3] *= part[..., 3:] / 255  # 가장자리가 검게 번지지 않게 미리 곱해 둔다
        X0, Y0 = int(np.floor(g.ox + g.sx * x0)), int(np.floor(g.oy + g.sy * y0))
        W, H = int(np.ceil(g.sx * (x1 - x0))) + 1, int(np.ceil(g.sy * (y1 - y0))) + 1
        a = np.array([[1 / g.sx, 0, (X0 - g.ox) / g.sx - x0], [0, 1 / g.sy, (Y0 - g.oy) / g.sy - y0]], np.float64)
        warped = cv2.warpAffine(part, a, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0, 0))
        xa, ya, xb, yb = max(X0, 0), max(Y0, 0), min(X0 + W, place.w), min(Y0 + H, place.h)
        if xa >= xb or ya >= yb:
            continue
        cut = warped[ya - Y0 : yb - Y0, xa - X0 : xb - X0]
        img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - cut[..., 3:] / 255) + cut[..., :3]
    return np.clip(img, 0, 255).astype(np.uint8)


def write_video(
    path: Path, start: float = 0.0, end: float = DURATION, fps: int = 10, place: Placement | None = None,
    source: Callable[[float], Moment] = moment, tone: bool = False, draw: Callable[[float], np.ndarray] | None = None,
) -> Path:
    """가상 경기의 start~end 구간을 영상 파일로 저장한다. tone을 켜면 낮은 소리를 넣는다.

    draw를 주면 그 함수가 만든 화면을 대신 쓴다. 컷이나 확대 같은 편집을 흉내 낼 때 쓴다.
    """
    place = place or stretched()
    place = replace(place, w=place.w // 2 * 2, h=place.h // 2 * 2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        v = out.add_stream("libx264", rate=fps, options={"preset": "veryfast", "crf": "20"})
        v.width, v.height, v.pix_fmt = place.w, place.h, "yuv420p"
        sound = out.add_stream("aac", rate=16000, layout="mono") if tone else None
        for k in range(int(round((end - start) * fps))):
            t = start + k / fps
            f = av.VideoFrame.from_ndarray(draw(t) if draw else render(t, place, source), format="bgr24")
            out.mux(v.encode(f))
        out.mux(v.encode(None))
        if sound:
            n = int((end - start) * 16000)
            wave = (np.sin(np.arange(n) * 2 * np.pi * 220 / 16000) * 1500).astype(np.int16)
            for i in range(0, n, 1024):
                a = av.AudioFrame.from_ndarray(wave[None, i : i + 1024], format="s16", layout="mono")
                a.sample_rate, a.pts, a.time_base = 16000, i, Fraction(1, 16000)
                out.mux(sound.encode(a))
            out.mux(sound.encode(None))
    return path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("사용법: python -m owc_core.fixtures.synth 저장할파일.mp4")
    print(write_video(Path(sys.argv[1]), tone=True))

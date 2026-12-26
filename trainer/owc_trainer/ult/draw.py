"""궁극기 칸을 그릴 때 쓰는 조각들: 숫자, 준비 완료 그림, 초상화, 배경, 효과.

게임 그림이나 글꼴 파일을 갖고 다니지 않으려고 실행할 때마다 새로 그린다. 실제 숫자는 좁고 굵은 기울임꼴인데
같은 글꼴이 Windows에 없다. 그래서 획으로 직접 그린 숫자를 주로 쓰고, 한 모양에만 맞춰지지 않게 Windows 글꼴을 섞는다.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from owc_core.hud.ult import SIZE
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
TILE, INK = 64, 48
"""조각 하나는 64x64이고 글자 높이는 그 안에서 48이다."""
EDGE = 8
"""궁극기 칸 둘레에 함께 그리는 여유. 틀이 조금 어긋나면 이 부분이 보인다."""
SCENE = (SIZE[1] + 2 * EDGE, SIZE[0] + 2 * EDGE)
"""배경과 효과 그림의 (높이, 너비)."""
PERCENT = 10

BOLD = (
    "impact.ttf", "ARIALNB.TTF", "arialbd.ttf", "ariblk.ttf", "bahnschrift.ttf", "HATTEN.TTF", "TCCB____.TTF", "TCCEB.TTF",
    "TCB_____.TTF", "FRADMCN.TTF", "framd.ttf", "FRADM.TTF", "FRAHV.TTF", "GILLUBCD.TTF", "GILC____.TTF", "BERNHC.TTF",
    "ROCCB___.TTF", "AGENCYB.TTF", "ERASDEMI.TTF", "ERASBD.TTF", "segoeuib.ttf", "seguisb.ttf", "seguibl.ttf", "tahomabd.ttf",
    "trebucbd.ttf", "verdanab.ttf", "calibrib.ttf", "malgunbd.ttf", "BRITANIC.TTF", "GOTHICB.TTF", "consolab.ttf",
    "DUBAI-BOLD.TTF", "ebrimabd.ttf", "gadugib.ttf", "LeelaUIb.ttf",
)
"""숫자 높이가 고른 굵은 글꼴. 없는 것은 건너뛴다."""
ICONS = [c for c in (*range(0x1F300, 0x1F4F8), *range(0x1F525, 0x1F53E), *range(0x2600, 0x2776), *range(0x2794, 0x27BF)) if c not in
         {0x1F4AF, *range(0x2672, 0x267B), *range(0x2768, 0x2776)}]
"""영웅마다 다른 궁극기 그림을 대신할 그림 글자. 숫자가 든 것은 뺐다."""


@dataclass
class Bank:
    """그려 둔 조각 모음. 모두 0~255이고 색은 BGR이다."""

    glyphs: np.ndarray
    """(모양 수, 11, 64, 64). 0~9와 %."""
    widths: np.ndarray
    """(모양 수, 11). 글자 높이에 견준 너비."""
    check: np.ndarray
    icons: np.ndarray
    portraits: np.ndarray
    """(n, 높이, 64, 4). 왼쪽 끝이 들쭉날쭉한 색 덩어리. 넷째는 불투명도."""
    scenes: np.ndarray
    captions: np.ndarray
    """큰 글자가 걸친 장면. 숫자가 보여도 궁극기 %가 아니다."""
    effects: np.ndarray


def make_bank(rng: np.random.Generator, scale: float = 1.0, tick: Callable[[], None] = lambda: None) -> Bank:
    """조각을 새로 그린다. scale을 줄이면 가짓수가 적은 대신 빨리 끝난다. tick은 그리는 사이사이에 불린다."""

    def many(draw: Callable, count: int) -> list:
        out = []
        for _ in range(max(int(count * scale), 4)):
            tick()
            out.append(draw(rng))
        return out

    drawn = many(_drawn_digits, 260)
    for f in BOLD:
        tick()
        drawn += _font_digits(f, rng, max(round(4 * scale), 1)) if (FONTS / f).is_file() else []
    glyphs, widths = zip(*drawn)
    return Bank(
        glyphs=np.stack(glyphs), widths=np.stack(widths), check=np.stack(many(_check, 24)),
        icons=np.stack(_font_icons(rng, int(900 * scale)) + many(_made_icon, 300)),
        portraits=np.stack(many(_portrait, 160)),
        scenes=np.stack(many(_scene, 260)),
        captions=np.stack(many(_caption, 160)), effects=np.stack(many(_effect, 120)),
    )


# ---------------------------------------------------------------- 숫자


def _stroke(paths: list[list[tuple[float, float]]], width: float, hx: float, hy: float, power: float) -> np.ndarray:
    """꺾은선을 두껍게 칠한다. 좌표는 글자 상자 안의 0~1이고 hx, hy는 획 두께의 절반이다. power가 클수록 모서리가 각진다."""
    a = np.array([p for line in paths for p in line[:-1]], np.float32)
    b = np.array([p for line in paths for p in line[1:]], np.float32)
    box = np.array([width - 2 * hx, 1 - 2 * hy], np.float32)
    half = np.array([hx, hy], np.float32)
    a, b = (a * box + half) / half, (b * box + half) / half
    g = (np.arange(TILE, dtype=np.float32) + 0.5 - TILE / 2) / INK
    x, y = np.meshgrid(g + width / 2, g + 0.5)
    q = np.stack([x, y], -1).reshape(-1, 1, 2) / half
    d = b - a
    t = np.clip(((q - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-6), 0, 1)[..., None]
    r = np.abs(q - (a + t * d))
    dist = ((r**power).sum(-1) ** (1 / power)).min(axis=1)
    return (np.clip(0.5 + (1 - dist) * (hx + hy) / 2 * INK, 0, 1) * 255).astype(np.uint8).reshape(TILE, TILE)


def _loop(x0: float, y0: float, x1: float, y1: float, cx: float, cy: float) -> list[tuple[float, float]]:
    """모서리를 깎은 네모 고리."""
    return [
        (x0 + cx, y0), (x1 - cx, y0), (x1, y0 + cy), (x1, y1 - cy),
        (x1 - cx, y1), (x0 + cx, y1), (x0, y1 - cy), (x0, y0 + cy), (x0 + cx, y0),
    ]


def _digit_paths(cx: float, cy: float, m: float) -> list[list[list[tuple[float, float]]]]:
    """0~9의 획. cx, cy는 모서리를 깎는 정도, m은 허리의 높이."""
    six = [
        (1, 0.27), (1, cy), (1 - cx, 0), (cx, 0), (0, cy), (0, 1 - cy),
        (cx, 1), (1 - cx, 1), (1, 1 - cy), (1, m + cy), (1 - cx, m), (0.05, m),
    ]
    return [
        [_loop(0, 0, 1, 1, cx, cy)],
        [[(0, 0.17), (0.5, 0.07), (1, 0), (1, 1)]],
        [[(0, 0.30), (0, cy), (cx, 0), (1 - cx, 0), (1, cy), (1, 0.35), (0.9, 0.47), (0.1, 0.76), (0, 0.87), (0, 1), (1, 1)]],
        [
            [(0, 0.28), (0, cy), (cx, 0), (1 - cx, 0), (1, cy), (1, m - cy), (1 - cx, m), (0.4, m)],
            [(1 - cx, m), (1, m + cy), (1, 1 - cy), (1 - cx, 1), (cx, 1), (0, 1 - cy), (0, 0.72)],
        ],
        [[(0.74, 1), (0.74, 0), (0, 0.70), (0, 0.75), (1, 0.75)]],
        [[(1, 0), (0, 0), (0, m), (1 - cx, m), (1, m + cy), (1, 1 - cy), (1 - cx, 1), (cx, 1), (0, 1 - cy), (0, 0.72)]],
        [six],
        [[(0, 0), (1, 0), (1, 0.12), (0.32, 1)]],
        [_loop(0.04, 0, 0.96, m, cx, cy), _loop(0, m, 1, 1, cx, cy)],
        [[(1 - x, 1 - y) for x, y in six]],
    ]


def _drawn_digits(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    u = rng.uniform
    w, power = u(0.36, 0.52), u(2.0, 8.0)
    hx = w * u(0.13, 0.21)
    hy, r = hx * u(0.68, 1.0), u(0.02, 0.13)
    paths = _digit_paths(r / (w - 2 * hx), r / (1 - 2 * hy), u(0.43, 0.52))
    out, widths = [], []
    for k, p in enumerate(paths):
        wk = w * (u(0.58, 0.75) if k == 1 else u(1.0, 1.12) if k == 4 else 1.0)
        p = [[(x + rng.normal(0, 0.012), y + rng.normal(0, 0.006)) for x, y in line] for line in p]
        out.append(_stroke(p, wk, hx, hy, power))
        widths.append(wk)
    w, h = u(0.68, 0.92), u(0.045, 0.075)
    c, e = u(0.05, 0.12), u(0.18, 0.30)
    out.append(_stroke([_loop(0, 0, 0.36, 0.46, c, c), _loop(0.64, 0.54, 1, 1, c, c), [(1 - e, 0), (e, 1)]], w, h, h, 2.5))
    return np.stack(out), np.array([*widths, w], np.float32)


@lru_cache(maxsize=None)
def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONTS / name), size)
    if name == "bahnschrift.ttf":
        f.set_variation_by_axes([700, 75])
    return f


def _ink(name: str, char: str, size: int = 120) -> np.ndarray | None:
    """글자 하나를 여백 없이 그린 그림."""
    f = _font(name, size)
    x0, y0, x1, y1 = f.getbbox(char)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    img = Image.new("L", (x1 - x0 + 4, y1 - y0 + 4), 0)
    ImageDraw.Draw(img).text((2 - x0, 2 - y0), char, font=f, fill=255)
    a = np.asarray(img)
    ys, xs = np.flatnonzero(a.max(axis=1) > 60), np.flatnonzero(a.max(axis=0) > 60)
    return a[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1] if len(ys) and len(xs) else None


def _center(a: np.ndarray, w: float, h: float) -> np.ndarray:
    """그림을 w x h로 줄여 조각 가운데에 놓는다."""
    w, h = max(min(int(round(w)), TILE), 2), max(min(int(round(h)), TILE), 2)
    out = np.zeros((TILE, TILE), np.uint8)
    y, x = (TILE - h) // 2, (TILE - w) // 2
    out[y : y + h, x : x + w] = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    return out


def _font_digits(name: str, rng: np.random.Generator, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    try:
        inks = [_ink(name, c) for c in "0123456789%"]
    except OSError:
        return []
    if any(a is None for a in inks):
        return []
    natural = np.median([a.shape[1] / a.shape[0] for i, a in enumerate(inks[:10]) if i != 1])
    out = []
    for _ in range(n):
        # 넓은 글꼴도 실제 숫자처럼 좁게 눌러 쓴다
        squeeze = rng.uniform(0.36, 0.58) / natural
        fat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(rng.integers(1, 10)),) * 2)
        tiles, widths = [], []
        for k, a in enumerate(inks):
            w = a.shape[1] / a.shape[0] * (squeeze if k < PERCENT else squeeze**0.5)
            tiles.append(_center(cv2.dilate(a, fat) if k < PERCENT else a, w * INK, INK))
            widths.append(w)
        out.append((np.stack(tiles), np.array(widths, np.float32)))
    return out


# ---------------------------------------------------------------- 준비 완료 그림


def _check(rng: np.random.Generator) -> np.ndarray:
    u = rng.uniform
    return _stroke([[(0, u(0.45, 0.6)), (u(0.3, 0.42), 1), (1, u(0, 0.1))]], u(1.05, 1.3), 0.1, u(0.08, 0.12), u(2, 5))


def _font_icons(rng: np.random.Generator, n: int) -> list[np.ndarray]:
    name = "seguisym.ttf"
    if not (FONTS / name).is_file():
        return []
    out = []
    for c in rng.permutation(ICONS)[:n]:
        a = _ink(name, chr(c), 90)
        # 선이 너무 가늘거나 길쭉한 것은 실제 그림과 다르다
        if a is None or not 0.45 <= a.shape[1] / a.shape[0] <= 2.2 or not 0.22 <= (a > 128).mean() <= 0.92:
            continue
        k = INK / max(a.shape)
        out.append(_center(a, a.shape[1] * k, a.shape[0] * k))
    return out


def _made_icon(rng: np.random.Generator) -> np.ndarray:
    """좌우가 같은 덩어리에 구멍을 낸 그림. 해골, 방패, 가면처럼 보인다. 글꼴이 없는 PC에서도 쓸 수 있다."""
    img = np.zeros((TILE * 4, TILE * 4), np.uint8)
    c = TILE * 2

    def blob(cx: float, cy: float, size: float, color: int) -> None:
        a = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(3, 10)))
        r = size * rng.uniform(0.45, 1.0, len(a))
        p = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)
        for q in (p, np.stack([2 * c - p[:, 0], p[:, 1]], 1)):
            cv2.fillPoly(img, [np.round(q * 16).astype(np.int32)], color, cv2.LINE_AA, 4)

    for _ in range(rng.integers(1, 4)):
        blob(c + rng.uniform(-10, 40), c + rng.uniform(-50, 50), rng.uniform(50, 95), 255)
    for _ in range(rng.integers(0, 5)):
        blob(c + rng.uniform(-60, 60), c + rng.uniform(-60, 60), rng.uniform(10, 34), 0)
    if rng.random() < 0.3:
        y = int(rng.uniform(60, 196))
        cv2.line(img, (30, y), (226, y + int(rng.uniform(-60, 60))), int(rng.choice([0, 255])), int(rng.integers(6, 22)), cv2.LINE_AA)
    return cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- 배경, 초상화, 효과


def _color(rng: np.random.Generator) -> tuple[int, int, int]:
    """회색에 가까운 색부터 아주 진한 색까지."""
    v = rng.uniform(0, 255)
    return tuple(int(np.clip(v + rng.normal(0, rng.choice([8, 40, 90])), 0, 255)) for _ in range(3))


def _paint(rng: np.random.Generator, img: np.ndarray, shapes: int) -> None:
    h, w = img.shape[:2]
    for _ in range(shapes):
        c = _color(rng)
        x, y, s = rng.uniform(-10, w + 10), rng.uniform(-10, h + 10), rng.uniform(6, 80)
        kind = rng.random()
        if kind < 0.45:
            p = np.array([x, y]) + rng.uniform(-s, s, (rng.integers(3, 6), 2))
            cv2.fillPoly(img, [p.astype(np.int32)], c, cv2.LINE_AA)
        elif kind < 0.7:
            size = int(s * 0.6), int(s * rng.uniform(0.2, 0.6))
            cv2.ellipse(img, (int(x), int(y)), size, rng.uniform(0, 180), 0, 360, c, -1, cv2.LINE_AA)
        else:
            q = np.array([x, y]) + rng.uniform(-2 * s, 2 * s, 2)
            cv2.line(img, (int(x), int(y)), (int(q[0]), int(q[1])), c, int(rng.integers(1, 12)), cv2.LINE_AA)


def _scene(rng: np.random.Generator) -> np.ndarray:
    """칸 뒤로 비치는 경기 장면."""
    h, w = SCENE
    base = np.array(_color(rng), np.float32)
    rough = rng.normal(0, rng.choice([3, 15, 45]), (rng.integers(2, 9), rng.integers(2, 11), 3)) + rng.normal(0, 12, 3)
    img = np.clip(base + cv2.resize(rough.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)
    if rng.random() > 0.15:
        _paint(rng, img, int(rng.integers(1, 14)))
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 5)) if rng.random() < 0.6 else img


def _caption(rng: np.random.Generator) -> np.ndarray:
    """HUD가 없는 화면에 나오는 자막이나 시계. 흰 글자라고 해서 숫자나 준비 완료로 읽으면 안 된다."""
    img = Image.fromarray(_scene(rng))
    name = str(rng.choice([f for f in ("malgunbd.ttf", "arialbd.ttf", "impact.ttf", "segoeuib.ttf") if (FONTS / f).is_file()] or [""]))
    if name:
        kind = rng.random()
        if kind < 0.6 and name == "malgunbd.ttf":
            text = "".join(chr(int(rng.integers(0xAC00, 0xD7A4))) for _ in range(3))
        elif kind < 0.8:
            text = f"{rng.integers(0, 60)}:{rng.integers(0, 60):02d}"
        else:
            text = "".join(rng.choice(list("ABCDEFGHKMNPRSTUVWXYZ!?&")) for _ in range(4))
        fill, edge = [((255, 255, 255), (0, 0, 0)), ((0, 230, 255), (0, 0, 0)), (_color(rng), _color(rng))][int(rng.integers(3))]
        f = _font(name, int(rng.choice([34, 44, 60, 80, 110, 150, 200])))
        at = rng.uniform(-0.6, 0.4) * SCENE[1], rng.uniform(-0.8, 0.3) * SCENE[0]
        ImageDraw.Draw(img).text(at, text, font=f, fill=fill, stroke_width=int(rng.integers(0, 14)), stroke_fill=edge)
    return np.asarray(img).copy()


def _portrait(rng: np.random.Generator) -> np.ndarray:
    h, w = SCENE[0], TILE
    img = np.empty((h, w, 3), np.uint8)
    img[:] = _color(rng)
    _paint(rng, img, int(rng.integers(4, 16)))
    rough = rng.uniform(2, 34, (int(rng.integers(2, 9)), 1)).astype(np.float32)
    edge = cv2.resize(rough, (1, h), interpolation=int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST])))
    a = np.clip(np.arange(w)[None] - edge + 0.5, 0, 1).astype(np.float32)
    a[: int(rng.uniform(0, 60))] *= float(rng.random() < 0.5)
    if rng.random() < 0.4:
        # 총이나 칼처럼 왼쪽으로 길게 나온 것
        y, t = int(rng.uniform(10, h - 10)), int(rng.integers(2, 12))
        a[y : y + t] = np.maximum(a[y : y + t], (np.arange(w) > rng.uniform(0, 12))[None])
    return np.dstack([img, (a * 255).astype(np.uint8)])


def _effect(rng: np.random.Generator) -> np.ndarray:
    """번개, 퍼지는 고리, 번쩍이는 덩어리. 밝기만 있고 색은 쓸 때 정한다."""
    h, w = SCENE
    img = np.zeros((h, w), np.uint8)
    kind = rng.random()
    if kind < 0.55:
        for _ in range(rng.integers(1, 5)):
            p = np.cumsum(np.vstack([rng.uniform([0, 0], [w, h]), rng.normal(0, 9, (rng.integers(3, 12), 2))]), axis=0)
            cv2.polylines(img, [p.astype(np.int32)], False, int(rng.integers(150, 256)), int(rng.integers(1, 4)), cv2.LINE_AA)
    elif kind < 0.75:
        a = rng.uniform(0, 360)
        at = int(rng.normal(EDGE + 51, 4)), int(rng.normal(EDGE + 37, 3))
        r = rng.uniform(28, 66)
        cv2.ellipse(img, at, (int(r), int(r * rng.uniform(0.9, 1.1))), 0, a, a + rng.uniform(90, 360), 255, int(rng.integers(1, 6)), cv2.LINE_AA)
    else:
        for _ in range(rng.integers(1, 4)):
            at, size = (int(rng.uniform(0, w)), int(rng.uniform(0, h))), (int(rng.uniform(6, 50)), int(rng.uniform(4, 40)))
            cv2.ellipse(img, at, size, rng.uniform(0, 180), 0, 360, 255, -1, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(2, 14))
    glow = cv2.GaussianBlur(img, (0, 0), 3)
    return np.maximum(img, glow)

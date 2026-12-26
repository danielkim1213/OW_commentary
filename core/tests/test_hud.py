"""틀 맞춤, 체력바, 시점, 초상화. 합성 화면이라 정답을 정확히 안다."""

import cv2
import numpy as np
import pytest

from owc_core.fixtures import scenario as sc
from owc_core.fixtures.demo import demo_matcher
from owc_core.fixtures.synth import Placement, native, render, stretched
from owc_core.hud import layout
from owc_core.hud.healthbar import _count_blocks, find_pov, is_down, read_bar
from owc_core.hud.layout import Group, HudFit
from owc_core.hud.portrait import HeroMatcher, describe
from owc_core.schema import Side

P = layout.load_profile()
TIMES = np.arange(5, 29, 1.7)


def boxed(w: int, h: int, pad_x: int, pad_y: int):
    """검은 여백이 붙은 화면."""
    def make(t: float) -> np.ndarray:
        return cv2.copyMakeBorder(render(t, stretched(w, h)), pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT)
    return make


def cut(t: float) -> np.ndarray:
    return render(t)[16:-16, 28:-28]


SHAPES = {
    "16:9": lambda t: render(t),
    "720p": lambda t: render(t, stretched(1280, 720)),
    "1440p": lambda t: render(t, stretched(2560, 1440)),
    "4K": lambda t: render(t, stretched(3840, 2160)),
    "16:10": lambda t: render(t, stretched(1920, 1200)),
    "16:10 비율 유지": lambda t: render(t, native(1920, 1200)),
    "21:9를 16:9로 누름": lambda t: render(t, Placement(1920, 1080, *(Group(ox=x, oy=0, sx=0.75, sy=0.99) for x in (0, 1920 - 0.75 * P.ref_w, 960 - 0.375 * P.ref_w, 0)))),
    "21:9 비율 유지": lambda t: render(t, native(2560, 1080)),
    "4:3, HUD가 너비에 맞춰 작아짐": lambda t: render(t, Placement(1440, 1080, *[Group(ox=0, oy=0, sx=0.751, sy=0.751)] * 4)),
    "그것을 16:9로 늘림": lambda t: render(t, Placement(1920, 1080, *[Group(ox=0, oy=0, sx=1.001, sy=0.751)] * 4)),
    "위아래 여백": boxed(1920, 960, 0, 60),
    "좌우 여백": boxed(1600, 1080, 160, 0),
    "가장자리 잘림": cut,
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_every_shape_reads_the_same_values(name):
    """어떤 비율이든 체력, 최대 체력, 생존, 시점, 영웅이 정답과 같아야 한다."""
    frames = [SHAPES[name](t) for t in TIMES]
    fit = layout.fit(frames)
    assert fit is not None and fit.ok and fit.slots_ok == 10
    heroes = demo_matcher()
    wrong_max = checked = 0
    for t, f in zip(TIMES, frames):
        st = sc.moment(float(t)).state
        canvases = [fit.canvas(f, i) for i in range(10)]
        assert find_pov(f, fit) == st.pov
        for i, (c, want) in enumerate(zip(canvases, st.slots)):
            got = read_bar(c, P)
            assert is_down(c, P) == (not want.alive), (t, i)
            if not want.alive:
                continue
            assert abs(got.hp - want.hp) <= 0.06, (t, i, got, want.hp)
            assert heroes.match(describe(layout.portrait_crop(c, P)))[0] == want.hero, (t, i)
            checked += 1
            wrong_max += got.hp_max not in (None, min(want.hp_max, 525))
    # 한 장만 보고 센 최대 체력은 가끔 틀려도 된다. 앞뒤를 보고 고치기 때문이다
    assert wrong_max <= checked * 0.05


def test_random_picture_is_not_a_hud():
    frames = [render(1.0 + i * 0.1) for i in range(8)]  # 중계석 화면
    fit = layout.fit(frames)
    assert fit is None or not fit.ok


def test_fit_refuses_other_frame_size():
    place = stretched()
    fit = HudFit(frame_w=1920, frame_h=1080, rect=(0, 0, 1920, 1080), left=place.left, right=place.right, manual=True)
    with pytest.raises(ValueError, match="다릅니다"):
        fit.canvas(np.zeros((720, 1280, 3), np.uint8), 0)


@pytest.mark.parametrize("name", ["16:9", "720p", "21:9를 16:9로 누름", "좌우 여백"])
def test_hand_drawn_boxes_are_enough(name):
    """상자를 몇 화소씩 어긋나게 그려도 자동으로 맞춘 것과 같은 자리를 찾아야 한다."""
    frames = [SHAPES[name](t) for t in TIMES[:8]]
    want = layout.fit(frames)
    k = want.frame_h / 1080

    def sloppy(side: Side, *d: float) -> tuple[float, ...]:
        return tuple(a + b * k for a, b in zip(want.outline(side), d))

    got = layout.fit_from_outlines(frames, sloppy(Side.LEFT, -6, 4, 9, -5), sloppy(Side.RIGHT, 7, -3, -8, 6))
    assert got.manual and got.ok and got.slots_ok == 10
    for i in range(10):
        assert np.allclose(got.slot_box(i), want.slot_box(i), atol=1.5), i


def test_boxes_must_make_sense():
    frames = [render(5.0 + i) for i in range(3)]
    with pytest.raises(ValueError, match="상자"):
        layout.fit_from_outlines(frames, (900, 80, 500, 70), (100, 80, 500, 70))


def test_block_count_admits_doubt():
    """칸 수를 확신할 수 없으면 틀린 값 대신 모름으로 남긴다."""
    def bar(blocks: int, filled: float, soft: float = 0.0) -> tuple[np.ndarray, int]:
        n = 192
        light = np.full(n, 230.0, np.float32)
        for i in range(1, blocks):
            x = int(round(i * n / blocks))
            light[x - 1 : x + 1] = 230 - 200 * (1 - soft)
        light[int(n * filled) :] = 40
        return light, int(n * filled)

    for blocks in (7, 9, 10, 21, 24, 28):
        assert _count_blocks(*bar(blocks, 1.0)) == blocks
        assert _count_blocks(*bar(blocks, 0.7)) == blocks
    assert _count_blocks(*bar(24, 0.12)) is None  # 보이는 선이 두 개뿐이다
    assert _count_blocks(*bar(10, 1.0, soft=1.0)) is None  # 선이 안 보인다


def test_status_marks_do_not_change_the_hero():
    """죽어서 흐려지거나, 기절 별이나 강화 화살표가 덮여도 같은 영웅으로 알아본다."""
    m = demo_matcher()
    for hero, crop in zip(m.keys, m.crops):
        faded = cv2.addWeighted(crop, 0.35, np.full_like(crop, (90, 60, 40)), 0.65, 0)
        star, arrow = crop.copy(), crop.copy()
        cv2.circle(star, (104, 8), 14, (255, 255, 255), -1)
        cv2.rectangle(arrow, (84, 6), (104, 34), (255, 255, 255), -1)
        for look in (faded, star, arrow):
            assert m.match(describe(look))[0] == hero
    assert describe(np.full((76, 116, 3), 128, np.uint8)) @ describe(m.crops[0]) < 0.3


def test_matcher_knows_what_it_does_not_know(tmp_path):
    full = demo_matcher()
    part = HeroMatcher()
    for k, c in zip(full.keys, full.crops):
        if k != "genji":
            part.add(k, c)
    genji = describe(full.crops[full.keys.index("genji")])
    assert full.match(genji)[0] == "genji"
    assert part.match(genji)[0] is None
    assert HeroMatcher().match(genji) == (None, 0.0)
    part.save(tmp_path / "m.npz")
    again = HeroMatcher.load(tmp_path / "m.npz")
    assert again.keys == part.keys and np.array_equal(again.crops[0], part.crops[0])

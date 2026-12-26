"""스킬 칸 읽기. 흰 칸, 숫자, 아래부터 차오르는 주황색을 직접 그려 본다."""

import cv2
import numpy as np
import pytest

from owc_core.hud.skills import REF, TILES, find_uses, read_tiles, skill_uses
from owc_core.schema import ViewKind, ViewSpan

GREY, ORANGE, WHITE, DARK = (85, 75, 75), (35, 120, 250), (240, 240, 240), (25, 25, 25)


def draw(fills: tuple[float | None, ...], size: tuple[int, int] = REF, back: tuple[int, int, int] = (60, 90, 120)) -> np.ndarray:
    """fills의 None은 쓸 수 있는 칸, 숫자는 주황색이 차오른 비율."""
    f = np.full((REF[1], REF[0], 3), back, np.uint8)
    for (x, y, w, h), v in zip(TILES, fills):
        if v is None:
            f[y : y + 60, x : x + w] = WHITE
            f[y + 63 : y + 66, x : x + w] = WHITE
            cv2.circle(f, (x + w // 2, y + 30), 15, DARK, 9)
            continue
        f[y : y + h, x : x + w] = GREY
        f[y + h - round(v * h) : y + h, x : x + w] = ORANGE
        cv2.putText(f, "5", (x + 17, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, DARK, 9)
        cv2.putText(f, "5", (x + 17, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, WHITE, 5)
    return cv2.resize(f, size, interpolation=cv2.INTER_AREA)


def play(fill, size=REF, end: float = 12.0, hz: float = 10.0):
    return [(t, read_tiles(draw((fill(t), None), size))) for t in np.arange(0, end, 1 / hz).tolist()]


def used_at_3(t: float) -> float | None:
    return None if t < 3 or t >= 9 else (t - 3) / 6


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (2560, 1440)])
def test_use_is_found_with_time_tile_and_cooldown(size):
    (u,) = find_uses(play(used_at_3, size))
    assert u.tile == 0 and u.t == pytest.approx(3, abs=0.2) and u.cooldown == pytest.approx(6, abs=0.6)


def test_cut_into_the_middle_of_a_cooldown_is_not_a_use():
    assert find_uses(play(lambda t: None if t < 3 or t >= 6 else (t - 3) / 6 + 0.5)) == []


def test_paused_or_plain_screens_report_nothing():
    assert find_uses(play(lambda t: None if t < 3 else 0.3)) == []
    for back in ((0, 0, 0), (255, 255, 255), ORANGE):
        blank = np.full((1080, 1920, 3), back, np.uint8)
        assert not any(x.ready or x.fill is not None for x in read_tiles(blank))


def test_other_shapes_and_zoomed_out_of_view_are_unknown():
    f = draw((None, None))
    assert all(x.ready for x in read_tiles(f))
    assert not any(x.ready for x in read_tiles(f, (0, 0, 1920, 800)) + read_tiles(f, (-200, -100, 2880, 1620)))


def test_only_a_known_first_person_player_without_a_cut_is_credited():
    reads = play(used_at_3)

    def slots(kind=ViewKind.FIRST_PERSON, pov=7, cuts=()):
        return [u.slot for u in skill_uses(reads, [ViewSpan(start=0, end=12, kind=kind, pov=pov)], list(cuts))]

    assert slots() == [7]
    assert slots(kind=ViewKind.THIRD_PERSON) == slots(pov=None) == slots(cuts=[3.1]) == []

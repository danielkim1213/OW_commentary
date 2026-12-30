"""평소와 색이 다른 칸(월드컵)의 글자."""

import cv2
import numpy as np
import pytest

from owc_core.hud.digits import WIDE, find_digit
from owc_core.hud.tint import whiten

WHITE, BLACK, ORANGE, BLUE = (250, 250, 250), (15, 15, 15), (30, 95, 225), (200, 120, 30)


def cell(tile, ink, text="0", size=(98, 92)):
    """점수 칸 모양: 기준 크기의 2배에 양옆으로 WIDE만큼 더."""
    w, h = size[0] + 4 * WIDE, size[1]
    img = np.full((h, w, 3), tile, np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (11, 15), 0, 0, 360, ink, 8, cv2.LINE_AA) if text == "0" else cv2.rectangle(img, (w // 2 - 1, h // 2 - 18), (w // 2 + 6, h // 2 + 18), ink, -1)
    return img


@pytest.mark.parametrize("tile, ink", [(ORANGE, BLACK), (WHITE, ORANGE), (WHITE, BLACK)])
def test_other_colours_become_white_on_dark(tile, ink):
    w = whiten(cell(tile, ink))
    assert w[0, 0].max() < 160 and w.min(axis=2).max() > 230
    assert find_digit(cell(tile, ink)) == 0


@pytest.mark.parametrize("tile", [BLUE, (40, 40, 40), (40, 40, 200)])
def test_usual_white_letters_are_left_alone(tile):
    assert whiten(cell(tile, WHITE)) is None and find_digit(cell(tile, WHITE)) == 0


def test_an_empty_cell_stays_empty():
    assert whiten(np.full((60, 90, 3), ORANGE, np.uint8)) is None and find_digit(np.full((92, 138, 3), ORANGE, np.uint8)) is None

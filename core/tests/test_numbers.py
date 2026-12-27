"""1인칭 화면의 숫자: 이어 붙이기, 체력 바꿔 넣기, 충전량, 체력바의 늦음."""

import numpy as np
import pytest

from owc_core.barlag import WINDOW, BarLag
from owc_core.health import _Line
from owc_core.hud.layout import Group, HudFit
from owc_core.hud.numbers import BLANK, HEALTH_BOX, charge_crops, health_crop, join
from owc_core.meters import charge_line, fits, health_line, own_numbers, with_numbers
from owc_core.schema import FrameState, HealthSlot, HealthTrack, SlotState, ViewKind, ViewSpan


def track(at=(0,), hp=(1000,), pools=((0, 0, 0),), full=(250,)):
    return HealthTrack(hz=20, slots=[HealthSlot(at=list(at), hp=list(hp), pools=list(pools), full=list(full)), *(HealthSlot() for _ in range(9))])


@pytest.mark.parametrize(("digits", "want"), [
    ((2, 5, 0, BLANK), 250), ((0, BLANK, BLANK, BLANK), 0), ((BLANK, 7, 5), 75), ((BLANK,) * 4, None), ((2, BLANK, 5, BLANK), None), ((0, 5, BLANK, BLANK), None),
])
def test_digits_become_a_number(digits, want):
    assert join(digits) == want


def test_one_misread_is_dropped_and_changes_sit_between_frames():
    reads = [(i * 0.2, (250, 250)) for i in range(5)] + [(1.0, (20, 250)), (1.2, (250, 250)), (1.4, (180, 250)), (1.6, (180, 250)), (1.8, (180, 250))]
    x = health_line(reads)
    assert x.get(1.0) == (250, 250) and x.get(1.25) == (250, 250) and x.get(1.35) == (180, 250)


def test_strange_maximum_is_dropped():
    x = health_line([(i * 0.2, (250, 250)) for i in range(4)] + [(0.8, (250, 750))] + [(1 + i * 0.2, (250, 250)) for i in range(4)])
    assert set(x.full) <= {250, 0}


def test_short_gap_is_bridged_and_long_gap_is_unknown():
    x = charge_line([(0.0, 40), (0.5, None), (1.0, 45), (6.0, 60)])
    assert x.get(0.7) == 40 and x.get(1.1) == 45 and x.get(4.0) is None and x.get(6.0) == 60
    assert charge_line([]).at == []


def test_shot_empties_the_charge_at_once():
    x = charge_line([(i / 10, v) for i, v in enumerate([90, 100, 100, 0, 0, 5])])
    assert x.get(0.25) == 100 and x.get(0.3) == 0


def test_numbers_replace_the_bar_only_inside_the_span():
    t = track(at=[0, 100], hp=[1000, 480], pools=[(300, 0, 0), (0, 0, 0)], full=[525, 525])
    line = health_line([(i * 0.2, (650, 650) if i < 30 else (333, 650)) for i in range(60)])
    with_numbers(t, 0, line, 2.0, 8.0)
    assert t.full(1.0, 0) == 525 and t.full(3.0, 0) == 650
    assert round(t.at(6.5, 0) * 650) == 333 and t.at(9.0, 0) == 0.48
    assert t.slots[0].at == sorted(set(t.slots[0].at))
    assert all(sum(p) <= max(h, 0) for p, h in zip(t.slots[0].pools, t.slots[0].hp))


def test_zero_means_dead_and_unread_keeps_the_bar():
    t = track(hp=[600])
    with_numbers(t, 0, health_line([(i * 0.2, (0, 250)) for i in range(5)]), 0, 10)
    assert t.at(0.5, 0) == 0 and t.at(5, 0) == 0.6


def test_another_players_number_is_refused():
    line = health_line([(i * 0.2, (60, 250)) for i in range(20)])
    assert not fits(track(), 0, line, 0, 4) and fits(track(hp=[250]), 0, line, 0, 4)


def test_only_sojourn_has_a_charge():
    def frames(hero):
        return [FrameState(t=i / 2, hud=True, slots=[SlotState(hero=hero, hp=1.0, hp_max=225, alive=True)] + [SlotState()] * 9) for i in range(8)]

    views, reads = [ViewSpan(start=0, end=4, kind=ViewKind.FIRST_PERSON, pov=0)], [(i / 10, 30) for i in range(40)]
    assert [(w.slot, w.get(1.0), w.get(5.0)) for w in own_numbers(None, [], reads, frames("sojourn"), views)] == [(0, 30, None)]
    assert own_numbers(None, [], reads, frames("tracer"), views) == []


def layout(sy, oy):
    g = Group(ox=0, oy=oy, sx=1.0, sy=sy)
    return HudFit(frame_w=1920, frame_h=1080, rect=(0, 0, 1920, 1080), left=g, right=g)


def test_tall_top_hud_does_not_move_the_lower_left():
    """대회 관전 화면은 위쪽 칸만 21화소 낮고 4% 길다. 그만큼 옮기면 체력 숫자의 30화소 위를 읽게 된다."""
    a, b = (layout(*x).bottom_left.box(HEALTH_BOX) for x in ((1.0, 0.0), (1.04, 20.7)))
    assert a == pytest.approx(b, abs=0.5)
    assert layout(1.2, 0).bottom_left.sy == 1.2


def test_crop_sizes():
    f = np.zeros((1080, 1920, 3), np.uint8)
    assert health_crop(f, layout(1.0, 0.0)).shape == (36, 132)
    assert [c.shape for c in charge_crops(f, (0, 0, 1920, 1080))] == [(38, 68)] * 2


def nothing():
    n = 2 * len(WINDOW) + 4
    return BarLag([np.zeros((4, n)), np.zeros(4), np.zeros((1, 4)), np.zeros(1)])


def test_bar_correction_looks_ahead_and_leaves_death_alone(tmp_path):
    nothing().save(tmp_path / "x.npz")
    lag = BarLag.load(tmp_path / "x.npz")
    v = np.array([1.0] * 10 + [0.5] * 10 + [0.0] * 5)
    out = lag.fix(np.arange(25), v, v, np.full(25, 250))
    assert out[7] == 1.0 and out[8] == 0.5 and (out[20:] == 0).all() and out[19] == 0.5
    x = _Line(20.0, lag)
    x.add([i / 20 for i in range(25)], list(v), [(0.0, 0.0, 0.0, 250)] * 25)
    assert x.done().hp == [1000, 500, 0]
    with pytest.raises(ValueError):
        BarLag([np.zeros((4, 3)), np.zeros(1)])


@pytest.mark.parametrize("died", [1.01, 1.024, 1.03, 1.049])
def test_last_value_does_not_linger_after_a_change(died):
    """바뀐 때가 1/20초 칸 사이에 있으면, 죽은 뒤에도 마지막 체력이 다음 변화까지 남아 있었다."""
    from owc_core.schema import HealthLine

    t = track()
    with_numbers(t, 0, HealthLine(at=[0.0, died], now=[39, 0], full=[225, 225]), 0, 10)
    assert t.at(1.1, 0) == 0 and t.at(9, 0) == 0 and t.at(0.9, 0) > 0


def test_fading_barrier_is_followed():
    """루시우의 소리 방벽은 832에서 225까지 화면마다 줄어든다."""
    x = health_line([(i / 20, (v, v)) for i, v in enumerate(range(832, 224, -6))])
    assert x.get(2.0)[0] == pytest.approx(832 - 40 * 6, abs=7)

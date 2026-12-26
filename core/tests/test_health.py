"""촘촘하게 읽은 체력: 다듬기, 저장 모양, 가상 경기와의 비교."""

import json
from dataclasses import replace

import numpy as np
import pytest

from owc_core.analyze import Readers, analyze
from owc_core.fixtures import scenario as sc
from owc_core.fixtures.demo import demo_matcher
from owc_core.fixtures.synth import _bar, write_video
from owc_core.health import QuickRead, _calm, _Line, by_edges, health_track, on_edges, steady_kinds
from owc_core.heroes import default_table, load_table
from owc_core.hud.healthbar import Level, read_bar, read_level, snap, split, widen, without_background
from owc_core.hud.layout import CANVAS_H, CANVAS_SCALE, CANVAS_TOP, load_profile
from owc_core.hud.reader import FrameRead, SlotRead
from owc_core.schema import AnalysisResult, FrameState, HealthSlot, HealthTrack, SlotState
from owc_core.track import settle

START = 19.0


def grid(v):
    return [i / 20 for i in range(len(v))]


@pytest.mark.parametrize(("raw", "want"), [
    ([0.8, 1.0, 1.0, 0.8, 0.8], [0.8] * 5),  # 번쩍임
    ([0.53, 1.0, 1.0, 0.59, 0.43], [0.53, 0.53, 0.53, 0.59, 0.43]),  # 깎이는 도중의 번쩍임
    ([0.8, 0.795, 0.805, 0.8], [0.8] * 4),  # 1화소 떨림
    ([0.95, 1.0, 1.0, 0.92, 1.0, 1.0, 1.0], [0.95] + [1.0] * 6),  # 회복한 뒤에 한 장만 잘못 읽었다
    ([0.69, 0.8, 0.88, 0.95, 0.5, 0.5], [0.69, 0.8, 0.88, 0.95, 0.5, 0.5]),  # 회복하다가 크게 맞았다
    ([0.974, 1.0, 1.0, 1.0, 0.95, 0.95], [0.974] * 4 + [0.95] * 2),  # 맞는 도중에 밝은 벽이 비쳐 가득 차 보인다
    ([1.0, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1.0], [1.0, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1.0]),  # 진짜로 맞았다가 회복
    ([0.3, 0.0, 0.0, 0.3], [0.3, 0.0, 0.0, 0.3]),  # 죽음은 지우지 않는다
])
def test_flicker_goes_and_real_changes_stay(raw, want):
    assert _calm(grid(raw), raw) == want


def test_colour_edge_does_not_follow_the_background():
    """칸 가운데에 걸친 경계(마우가)는 배경에 따라 한 칸씩 흔들려 보인다. 체력은 그대로인데 방어구만 달라지면 안 된다."""
    def frame(t, hp, armor, shield=0.0):
        x = SlotState(hero="mauga", hp=hp, hp_max=725, armor=armor, shield=shield, alive=True)
        return FrameState(t=t, slots=[x] + [SlotState()] * 9)

    armors = [0.188, 0.219, 0.188, 0.182, 0.188, 0.213, 0.188]
    out = steady_kinds([*(frame(i / 2, 1.0, a) for i, a in enumerate(armors)), frame(4.0, 0.9, 0.12), frame(4.5, 0.7, 0.0)])
    assert {f.slots[0].armor for f in out[:7]} == {0.188}
    assert out[7].slots[0].armor == pytest.approx(0.088, abs=1e-3) and out[8].slots[0].armor == 0
    # 촘촘한 체력도 같다
    x, edge = _Line(20.0), (0.812, 1.0)
    raw = [0.188, 0.219, 0.219, 0.219, 0.188, 0.188, 0.115, 0.115, 0.115, 0.188]
    seen = [1.0] * 6 + [0.93, 0.78, 0.93, 1.0]  # 밝은 벽이 지나가며 방어구가 옅어진다
    x.add([i / 20 for i in range(10)], seen, [(a if v > 0.8 else 0.0, 0.0, 0.0, 725) for a, v in zip(raw, seen)], edge=edge)
    assert x.done().pools == [(188, 0, 0)]


@pytest.mark.parametrize("blocks", [7, 9, 10, 21, None])
def test_full_bar_with_a_hidden_last_pixel_is_full(blocks):
    """영상에서 아나의 가득 찬 바가 192화소 가운데 188화소로 보여 250이 아니라 245로 나왔다."""
    assert snap(188 / 192, blocks, 192) == 1.0
    assert snap(0.93, blocks, 192) < 1.0  # 정말로 다친 것


def test_edge_that_really_moved_is_kept():
    assert not on_edges(0.8, 0.0, 0.5, (0.6, 0.6))  # 기본 체력이 깎인 채 보호막만 찼다
    assert on_edges(0.95, 0.24, 0.16, (0.55, 0.8))  # 방어구와 보호막이 모두 있는 영웅
    assert by_edges(0.95, (0.55, 0.8)) == pytest.approx((0.25, 0.15))
    assert by_edges(0.7, (0.55, 0.8)) == pytest.approx((0.15, 0.0)) and by_edges(0.5, (0.55, 0.8)) == (0.0, 0.0)


def test_slow_change_is_not_swallowed():
    raw = [0.5 + 0.004 * i for i in range(60)]
    assert max(abs(a - b) for a, b in zip(raw, _calm(grid(raw), raw))) <= 0.012


def test_only_changes_are_kept_and_gaps_are_unknown():
    x = _Line(20.0)
    x.add([0.0, 0.05, 0.1, 0.15], [1.0, 1.0, 0.7, 0.7])
    x.stop(0.2)
    x.add([0.5], [0.0])
    s = x.done()
    assert (s.at, s.hp) == ([0, 2, 4, 10], [1000, 700, -1, 0])
    track = HealthTrack(hz=20.0, slots=[s] + [HealthSlot() for _ in range(9)])
    assert [track.at(t, 0) for t in (0.0, 0.09, 0.12, 0.3, 5.0)] == [1.0, 1.0, 0.7, None, 0.0]
    assert track.at(1.0, 1) is None


@pytest.fixture(scope="module")
def result(tmp_path_factory) -> AnalysisResult:
    # 체력이 줄고, 죽고, 되살아나는 구간
    v = write_video(tmp_path_factory.mktemp("hp") / "hp.mp4", START, START + 12, fps=20)
    return analyze(v, Readers(heroes=demo_matcher()), ocr=False)


@pytest.mark.xdist_group("synth")
def test_follows_the_script_between_full_reads(result, tmp_path):
    h, off, late, kinds = result.health, 0, 0, 0
    assert h.hz == 20.0
    times = [f / 20 + 0.01 for f in range(2, 225)]
    for t in times:
        for s, want in enumerate(sc.moment(t + START).state.slots):
            got = h.at(t, s)
            near = any(abs(t + START - x) <= 0.1 for spans in sc.DEATHS.get(s, []) for x in spans)
            if got is None or (got > 0) != want.alive:
                late += not near
            elif want.alive:
                off += abs(got - want.hp) > 0.06
                armor, shield, over = h.pools(t, s)
                kinds += abs(armor - want.armor) > 0.06 or abs(shield - want.shield) > 0.06 or over > 0
    assert (off, late, kinds) == (0, 0, 0)
    assert h.split and any(any(p[0] for p in x.pools) for x in h.slots) and any(any(p[1] for p in x.pools) for x in h.slots)
    # 0.5초마다 읽을 때보다 훨씬 촘촘하게 바뀐다
    falling = next(s for s in range(10) if sc.HP[s][0][0] <= 20 and len(h.slots[s].at) > 5)
    assert len(h.slots[falling].at) > 25
    result.save(tmp_path / "r.json")
    assert AnalysisResult.load(tmp_path / "r.json").health == h


def test_kinds_never_exceed_what_is_left():
    x = _Line(20.0)
    x.add([0.0, 0.05, 0.1, 0.5, 1.0], [1.0, 1.0, 1.0, 0.2, 0.0], [(0.4, 0.0, 0.0, 250)] * 5)
    s = x.done()
    assert (s.at, s.pools) == ([0, 10, 20], [(400, 0, 0), (200, 0, 0), (0, 0, 0)])


def test_colours_a_hero_cannot_have_are_background():
    # 겐지 뒤의 노을: 끝에 붙은 주황은 체력이 아니다
    assert without_background(Level(0.9, (0.6, 0.9, 0.9)), False, False).fill == 0.6
    # 사이에 낀 것은 물든 흰 칸이다. 추가 체력은 누구에게나 생긴다
    x = without_background(Level(1.0, (0.5, 0.8, 0.8)), False, False)
    assert x.fill == 1.0 and split(x, 1.0, 10, 400) == pytest.approx((0.0, 0.0, 0.2))
    same = Level(1.0, (0.5, 0.8, 1.0))
    assert without_background(same, True, True) == same


def test_older_hero_table_gets_the_kinds(tmp_path):
    old = {"version": "내 표", "heroes": [
        {"key": "reinhardt", "ko": "라인", "role": "tank", "hp": 700, "ult": "대지분쇄"},
        {"key": "kiriko", "ko": "키리코", "role": "support", "hp": 225, "ult": "여우길"},
        {"key": "ana", "ko": "아나", "role": "support", "hp": 275, "ult": "나노 강화제"},
        {"key": "test-hero", "ko": "시험", "role": "tank", "hp": 500, "ult": "시험"},
    ]}
    f = tmp_path / "h.json"
    f.write_text(json.dumps(old), encoding="utf-8")
    t = load_table(f)
    assert [(h.hp, h.armor, h.shield) for h in t.heroes] == [(700, 300, 0), (250, 0, 0), (275, 0, 0), (500, 0, 0)]
    assert t.name("reinhardt") == "라인" and default_table().get("zenyatta").shield == 175


def canvas(ticks: int, left: int, full: int, over: int) -> np.ndarray:
    """칸이 ticks개이고 full 가운데 left가 남은 바. 그 가운데 over가 추가 체력이다."""
    p, k = load_profile(), CANVAS_SCALE
    out = np.full((CANVAS_H * k, p.slot_w * k, 3), 18, np.uint8)
    w, h = (p.bar_x[1] - p.bar_x[0]) * k, (p.bar_y[1] - p.bar_y[0]) * k
    img = np.asarray(_bar(SlotState(hp=left / full, hp_max=ticks * 25, over=over / full), w, h).convert("RGB"))[:, :, ::-1]
    out[(p.bar_y[0] - CANVAS_TOP) * k :][:h, p.bar_x[0] * k : p.bar_x[1] * k] = img
    return out


@pytest.mark.parametrize(("ticks", "left", "full", "over", "base"), [
    # 둠피스트의 화면 아래 숫자가 612/612, 648/648, 393/565일 때도 위쪽 바는 21칸이다
    (21, 612, 612, 87, 525), (21, 648, 648, 123, 525), (21, 393, 565, 40, 525),
    # 칸이 함께 늘어나는 영웅은 칸 수가 정확하다. 추가 체력이 깎여도 늘어난 칸은 남는다
    (9, 225, 225, 50, 175), (9, 200, 225, 25, 175), (11, 275, 275, 100, 175),
])
def test_temporary_health_adds_to_the_maximum(ticks, left, full, over, base):
    raw = read_bar(canvas(ticks, left, full, over), load_profile())
    assert raw.hp_max == ticks * 25
    bar, got = widen(raw, base, raw.hp_max)
    assert got == pytest.approx(full, abs=12) and bar.hp * got == pytest.approx(left, abs=15) and bar.over * got == pytest.approx(over, abs=12)
    assert bar.loose == (ticks * 25 == base)


def test_stale_ticks_do_not_stretch_a_full_bar():
    """추가 체력이 조금만 남은 가득 찬 바. 앞에서 세어 둔 11칸을 그대로 쓰면 275가 된다."""
    raw = read_bar(canvas(11, 275, 275, 22), load_profile())
    assert widen(raw.__class__(**{**raw.__dict__, "hp": 0.979, "hp_max": None}), 175, 275)[1] == pytest.approx(190, abs=10)
    # 덜 찼어도 흰 부분이 175를 넘을 수는 없다
    raw = read_bar(canvas(11, 250, 275, 22), load_profile())
    assert widen(raw.__class__(**{**raw.__dict__, "hp_max": None}), 175, 275)[1] < 210


def test_numbers_and_smooth_track_follow_the_wider_bar():
    """추가 체력이 생겼다가 사라지면 최대 체력도 늘었다가 돌아온다. 시점 선수의 숫자가 보이면 그 값이 된다."""
    p = load_profile()
    plain, wide = canvas(21, 525, 525, 0), canvas(21, 612, 612, 87)
    reads, quick = [], []
    for i in range(24):
        on = 8 <= i < 16
        slots = [
            SlotRead(present=0.9, bar=read_bar(wide if on and s == 0 else plain, p), underline=0.9 if s == 0 else 0.0, desc=np.eye(12, dtype=np.float32)[s], hero="doomfist")
            for s in range(10)
        ]
        reads.append(FrameRead(t=i / 2, hud=True, slots=slots, pov_hp=(612, 612) if i == 12 else None))
        level = read_level(wide if on else plain, p)
        quick += [QuickRead(i / 2 + d, [level] * 10, [False] * 10) for d in (0.1, 0.2, 0.3, 0.4)]
    frames = settle(reads, 12.0).frames
    a = frames[12].slots[0]
    assert (a.hp, a.hp_max) == (1.0, 612) and a.over * a.hp_max == pytest.approx(87, abs=1)
    assert frames[10].slots[0].hp_max == pytest.approx(612, abs=12) and {f.slots[0].hp_max for f in frames[:8] + frames[16:]} == {525}
    h = health_track(reads, quick, frames, 20.0)
    assert h.widened and h.full(1.25, 0) == h.full(10.25, 0) == 525
    assert h.full(5.25, 0) == pytest.approx(612, abs=12) and h.at(5.25, 0) == 1.0
    assert h.pools(5.25, 0)[2] * h.full(5.25, 0) == pytest.approx(87, abs=12)


@pytest.mark.parametrize(("left", "over"), [(0.88, 0), (1.0, 0), (1.0, 87 / 612)])
def test_green_light_on_white_cells_is_not_temporary_health(left, over):
    """초록빛 배경에서는 흰 칸이 모두 옅은 초록으로 보인다. 그것을 추가 체력으로 읽으면 최대 체력이 두 배가 된다."""
    c = canvas(21, round(left * 1000), 1000, round(over * 1000)).astype(np.float32)
    white = c.min(axis=2) >= 120
    c[white] *= (0.84, 0.98, 0.80)  # 파랑, 초록, 빨강
    raw = read_bar(c.astype(np.uint8), load_profile())
    assert raw.over == pytest.approx(over, abs=0.03) and raw.hp == pytest.approx(left, abs=0.03)


def coloured(parts: list[tuple[int, tuple[int, int, int]]], full: int) -> np.ndarray:
    """왼쪽부터 (체력, 색)을 이어 그린 21칸 바."""
    c, p, k = canvas(21, full, full, 0), load_profile(), CANVAS_SCALE
    x0, w = p.bar_x[0] * k, (p.bar_x[1] - p.bar_x[0]) * k
    lit, at = c.min(axis=2) >= 120, 0
    for amount, color in parts:
        a, b = x0 + round(w * at / full), x0 + round(w * (at + amount) / full)
        c[:, a:b][lit[:, a:b]] = color
        at += amount
    return c


WHITE, ORANGE, GREENS = (250, 250, 250), (22, 126, 236), (84, 200, 24)


def test_bar_stops_at_21_cells():
    """윈스턴 625, 마우가 725의 바도 21칸이다. 흰색과 주황색의 경계가 칸 중간에 있다."""
    p, reads = load_profile(), []
    winston, mauga = (read_bar(coloured([(h, WHITE), (a, ORANGE)], h + a), p) for h, a in ((425, 200), (600, 125)))
    assert winston.hp_max == mauga.hp_max == 525
    for i in range(8):
        slots = [SlotRead(present=0.9, bar=b, underline=0.0, desc=np.eye(12, dtype=np.float32)[s], hero=h)
                 for s, (b, h) in enumerate([(winston, "winston"), (mauga, "mauga")] * 5)]
        reads.append(FrameRead(t=i / 2, hud=True, slots=slots))
    frames = settle(reads, 4.0).frames
    for s, (full, armor) in enumerate(((625, 200), (725, 125))):
        x = frames[4].slots[s]
        assert x.hp_max == full and x.hp == 1.0 and x.over == 0 and x.armor * full == pytest.approx(armor, abs=15)


def test_seven_cells_of_a_big_tank_are_21():
    """밝은 배경 앞에서는 21칸이 7칸으로 세어진다. 정말 7칸인 영웅은 그대로 둔다."""
    p, reads = load_profile(), []
    seven = replace(read_bar(coloured([(425, WHITE), (225, ORANGE)], 650), p), hp_max=175, rich_max=175)
    small = read_bar(canvas(7, 1000, 1000, 0), p)
    for i in range(8):
        slots = [SlotRead(present=0.9, bar=b, underline=0.0, desc=np.eye(12, dtype=np.float32)[s], hero=h)
                 for s, (b, h) in enumerate([(seven, "hazard"), (small, "tracer")] * 5)]
        reads.append(FrameRead(t=i / 2, hud=True, slots=slots))
    assert [x.hp_max for x in settle(reads, 4.0).frames[4].slots[:2]] == [650, 175]


def test_huge_temporary_health_goes_past_21_cells():
    raw = read_bar(coloured([(175, WHITE), (425, GREENS)], 600), load_profile())
    bar, full = widen(raw.trusted(False, False), 175, raw.hp_max)
    assert raw.hp_max == 525 and full == pytest.approx(600, abs=25) and bar.over * full == pytest.approx(425, abs=25)


def test_temporary_health_in_front_of_armor():
    """마우가의 추가 체력은 흰색과 주황색 사이에 놓인다."""
    raw = read_bar(coloured([(600, WHITE), (90, GREENS), (125, ORANGE)], 815), load_profile())
    bar, full = widen(raw.trusted(True, False), 725, raw.hp_max)
    assert full == pytest.approx(815, abs=20)
    assert bar.over * full == pytest.approx(90, abs=20) and bar.armor * full == pytest.approx(125, abs=20)


BLUES = (236, 156, 30)


@pytest.mark.parametrize("over", [50, 100, 200])
@pytest.mark.parametrize("hurt", [0, 80])
@pytest.mark.parametrize("order", ["aso", "aos", "oas"])
def test_all_three_kinds_at_once(order, hurt, over):
    """레킹볼처럼 방어구와 보호막이 모두 있는 영웅에게 추가 체력까지 생긴 바. 추가 체력이 어디에 놓여도 양은 같다."""
    want = {"a": 125, "s": 150 - hurt, "o": over}
    colours = {"a": ORANGE, "s": BLUES, "o": GREENS}
    full = 725 + over
    c = coloured([(450, WHITE), *((want[k], colours[k]) for k in order), *([(hurt, (18, 18, 18))] if hurt else [])], full)
    raw = read_bar(c, load_profile())
    bar, got = widen(raw.trusted(True, True), 725, raw.hp_max)
    assert got == pytest.approx(full, abs=25) and bar.hp * got == pytest.approx(full - hurt, abs=30)
    assert [bar.armor * got, bar.shield * got, bar.over * got] == pytest.approx(list(want.values()), abs=25)


def test_lowered_maximum_is_followed():
    """최대 체력이 줄어든 동안에는 줄어든 칸 수가 맞다. 풀리면 원래대로 돌아온다."""
    p = load_profile()
    full, low, low_over = canvas(10, 250, 250, 0), canvas(6, 150, 150, 0), canvas(8, 200, 200, 50)
    reads = []
    for i in range(40):
        c = low if 12 <= i < 20 else low_over if 20 <= i < 28 else full
        slots = [SlotRead(present=0.9, bar=read_bar(c if s == 0 else full, p), underline=0.0, desc=np.eye(12, dtype=np.float32)[s], hero="ana") for s in range(10)]
        reads.append(FrameRead(t=i / 2, hud=True, slots=slots))
    x = [f.slots[0].hp_max for f in settle(reads, 20.0).frames]
    assert (x[5], x[16], x[24], x[35]) == (250, 150, 200, 250)

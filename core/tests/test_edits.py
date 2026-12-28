"""편집된 영상과 점령전: 확대, 컷, 되감기, 점수판, 시점 구분."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from owc_core.fixtures import scenario as sc, synth
from owc_core.fixtures.demo import demo_matcher
from owc_core.fixtures.synth import FONTS, hud_layer, render, stretched
from owc_core.hud import layout
from owc_core.hud.control import NARROW, ControlRead, parse_percent, parse_timer, read_control
from owc_core.hud.digits import read_digit
from owc_core.hud.healthbar import BarReading, underline
from owc_core.hud.ocr import OcrUnavailable, shared_ocr
from owc_core.hud.reader import FrameRead, HudReader, SlotRead
from owc_core.hud.text import likeness, parse_health
from owc_core.hud.zoom import ZoomFinder, hud_strip
from owc_core.schema import CenterState, EventType, Side, ViewKind
from owc_core.timeline import find_events
from owc_core.track import settle
from owc_core.video import find_cuts, find_pauses


@pytest.fixture(scope="module")
def ocr():
    try:
        return shared_ocr()
    except OcrUnavailable as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def fitted():
    frames = [render(float(t)) for t in np.arange(5, 29, 2)]
    fit = layout.fit(frames)
    return fit, hud_strip(fit, frames)


# ---------------------------------------------------------------- 확대


def enlarge(img: np.ndarray, k: float, cx: float, cy: float) -> np.ndarray:
    """(cx, cy) 쪽을 k배로 확대한 화면. 편집 프로그램처럼 화면 밖은 잘려 나간다."""
    h, w = img.shape[:2]
    x, y = np.clip(cx - w / k / 2, 0, w - w / k), np.clip(cy - h / k / 2, 0, h - h / k)
    m = np.float32([[k, 0, -k * x], [0, k, -k * y]])
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR)


@pytest.mark.parametrize("k,cx,want", [(2.0, 0, range(0, 5)), (2.0, 1920, range(5, 10)), (1.5, 0, range(0, 5)), (1.2, 960, ())])
def test_zoomed_hud_is_read_like_the_normal_one(fitted, k, cx, want):
    """확대된 화면에서도 보이는 칸은 평소처럼 읽고, 밖으로 나간 칸은 안 보인다고 표시한다."""
    fit, strip = fitted
    reader = HudReader(heroes=demo_matcher(), zoom=ZoomFinder(strip))
    for t in (8.0, 22.3, 27.0):
        r = reader.read(t, enlarge(render(t), k, cx, 0), fit)
        st = sc.moment(t).state
        assert r.hud and r.zoom == pytest.approx(k, abs=0.01)
        seen = {i for i, s in enumerate(r.slots) if s.seen}
        assert set(want) <= seen and (k < 1.5 or not seen & set(range(10)) - set(want))
        for i in seen:
            s, w = r.slots[i], st.slots[i]
            assert s.down == (not w.alive), (t, i)
            if w.alive:
                assert abs(s.bar.hp - w.hp) <= 0.05 and s.bar.hp_max in (None, min(w.hp_max, 525)) and s.hero == w.hero, (t, i)


@pytest.mark.parametrize(("cx", "way", "want"), [(1920, 1, range(5, 10)), (0, -1, range(0, 5))])
@pytest.mark.parametrize("off", [0, 1])
def test_zoomed_team_is_not_taken_for_the_other(fitted, monkeypatch, cx, way, want, off):
    """라운드가 바뀌어 두 팀의 이름이 자리를 바꾸면, 한 팀만 확대한 화면이 이름이 같은 반대쪽 칸에 맞춰진다."""
    fit, strip = fitted
    finder, frame = ZoomFinder(strip), enlarge(render(8.0), 2.0, cx, 0)
    true = finder.find(frame)
    a, b = fit.slot_box(off)[0], fit.slot_box(5)[0]
    monkeypatch.setattr(finder, "find", lambda _: replace(true, dx=true.dx + way * true.scale * (b - a)))
    r = HudReader(heroes=demo_matcher(), zoom=finder).read(8.0, frame, fit)
    assert {i for i, s in enumerate(r.slots) if s.seen} == set(want)
    assert [r.slots[i].hero for i in want] == [sc.moment(8.0).state.slots[i].hero for i in want]


def test_desk_scene_is_not_a_zoomed_hud(fitted):
    fit, strip = fitted
    assert ZoomFinder(strip).find(render(2.0)) is None
    assert not HudReader(zoom=ZoomFinder(strip)).read(2.0, render(2.0), fit).hud


# ---------------------------------------------------------------- 점수판


BOARDS = [
    CenterState(score_left=0, score_right=1, progress_left="0%", progress_right="37%", owner=Side.RIGHT),
    CenterState(score_left=2, score_right=1, progress_left="99%", progress_right="58%", owner=Side.LEFT),
    CenterState(score_left=1, score_right=0, progress_left="64%", progress_right="80%"),
    CenterState(score_left=1, score_right=2, progress_left="0%", progress_right="0%", opens_in=38.0),
    CenterState(score_left=3, score_right=2, progress_left="99%", progress_right="99%", owner=Side.LEFT, overtime=True),
]


@pytest.mark.parametrize("c", BOARDS)
@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720)])
def test_scoreboard(ocr, c, size):
    place = stretched(*size)
    fit = layout.HudFit(frame_w=size[0], frame_h=size[1], rect=(0, 0, *size), left=place.left, right=place.right, manual=True)
    for t in (9.0, 40.0):
        m = sc.moment(t)
        got = read_control(render(t, place, lambda _: replace(m, state=m.state.model_copy(update={"center": c}))), fit, ocr)
        assert got is not None
        want = (int(c.progress_left[:-1]), int(c.progress_right[:-1]))
        # 숫자 하나쯤은 못 읽어도 되지만 틀린 값을 내면 안 된다. 앞뒤 화면으로 메울 수 있기 때문이다
        assert all(a in (None, b) for a, b in zip(got.pct, want)) and got.pct != (None, None)
        assert got.score == (c.score_left, c.score_right) and got.owner is c.owner and got.overtime == c.overtime
        assert got.opens_in in (None, c.opens_in)


@pytest.mark.parametrize("c", BOARDS[:4])
def test_narrow_scoreboard_of_control(ocr, c, monkeypatch):
    """쟁탈의 점수판은 폭이 좁다. 플래시포인트의 자리만 보면 점수를 못 읽는다."""
    for k, box in zip(("SCORE_L", "PCT_L", "PCT_R", "SCORE_R"), NARROW):
        monkeypatch.setattr(synth, k, box)
    place = stretched(1920, 1080)
    fit = layout.HudFit(frame_w=1920, frame_h=1080, rect=(0, 0, 1920, 1080), left=place.left, right=place.right, manual=True)
    m = sc.moment(9.0)
    got = read_control(render(9.0, place, lambda _: replace(m, state=m.state.model_copy(update={"center": c}))), fit, ocr)
    assert got.narrow and got.score == (c.score_left, c.score_right) and got.owner is c.owner and not got.overtime


def test_overtime_height_depends_on_the_mode():
    def late(y, narrow, opens=None):
        return ControlRead((0, 99), (0, 1), None, y, opens, narrow).overtime

    assert late(103, False) and not late(100, True) and late(115, True) and not late(100, True, 25.0)


def test_no_scoreboard_on_a_payload_map(ocr, fitted):
    assert read_control(render(10.0), fitted[0], ocr) is None


def test_score_digits_survive_any_font_and_background():
    from PIL import Image, ImageDraw, ImageFont

    rng = np.random.default_rng(3)
    for name in ("segoeuib.ttf", "arialbd.ttf", "bahnschrift.ttf"):
        font = ImageFont.truetype(str(FONTS / name), 52)
        for d in range(4):
            for color, back in (((255, 255, 255), (200, 130, 40)), ((40, 180, 235), (30, 30, 40)), ((40, 180, 235), (90, 100, 95))):
                img = Image.new("RGB", (80, 68), back)
                draw = ImageDraw.Draw(img)
                box = draw.textbbox((0, 0), str(d), font=font)
                draw.text((40 - (box[0] + box[2]) / 2, 34 - (box[1] + box[3]) / 2), str(d), font=font, fill=color)
                cell = np.asarray(img)[:, :, ::-1].astype(np.float32) + rng.normal(0, 6, (68, 80, 3))
                got = read_digit(np.clip(cell, 0, 255).astype(np.uint8), True)
                assert got in (None, d), (name, d, color, back)
                assert got == d or name != "segoeuib.ttf"
    assert read_digit(rng.integers(0, 255, (68, 80, 3)).astype(np.uint8), False) is None


def test_text_forms():
    assert parse_percent("19% 19% 19%") == 19 and parse_percent("190/0 19% 19%") == 19 and parse_percent("57") is None
    assert parse_percent("580/心 58% 58%") == 58 and parse_percent("") is None and parse_percent("10% 20% 30%") is None
    assert parse_timer("0:16 0:16 0:16") == 16 and parse_timer("6.6 6.6 6.6") == 6.6 and parse_timer("시간") is None
    # 앞자리가 칸 밖으로 잘린 '4.2'다. 이어 붙인 옆 칸의 숫자와 합쳐 2.2로 읽으면 안 된다
    assert all(parse_timer(x) is None for x in (".2 .2 .2", "7 .7 .7", ".7.7 .7", "8.8 .8", ".2.2.2")) and parse_timer("! 7•5 ! 7•5 1 7•5") == 7.5
    assert parse_health("455 525") == (455, 525) and parse_health("+ 250 | 250") == (250, 250)
    assert parse_health("950 250") is None and parse_health("LANTERN") is None
    # 자음 하나만 잘못 읽은 이름은 비슷하고, 다른 이름은 비슷하지 않다
    assert likeness("노을빚", "노을빛") > 0.85 and likeness("소나무길", "노을빛") < 0.4


# ---------------------------------------------------------------- 컷과 되감기


def test_cut_is_one_sharp_change():
    still = [(i / 60, 3.0) for i in range(120)]
    cut = [*still[:60], (1.0, 70.0), *still[61:]]
    turn = [(i / 60, 45.0 if 50 <= i < 62 else 3.0) for i in range(120)]  # 빠르게 돌아보는 화면
    flash = [(i / 60, 60.0 if i in (50, 51, 52) else 3.0) for i in range(120)]
    assert find_cuts(still) == [] and find_cuts(turn) == [] and find_cuts(flash) == []
    assert find_cuts(cut) == [1.0]
    assert find_cuts(cut[60:] + cut[:60]) == [1.0]  # 나눠 읽은 순서가 뒤섞여도 같다


def desc(k: int) -> np.ndarray:
    v = np.zeros(20, np.float32)
    v[k] = 1
    return v


def board(t: float, left: int, right: int, score=(0, 0), owner=None) -> ControlRead:
    return ControlRead((left, right), score, owner, 50)


def reads(n: int, edit) -> list[FrameRead]:
    out = []
    for i in range(n):
        slots = [
            SlotRead(present=0.9, bar=BarReading(1.0, 250), underline=0.8 if s == 2 else 0.0, underline_ends=0.8 if s == 2 else 0.0, desc=desc(s), hero=f"h{s}")
            for s in range(10)
        ]
        r = FrameRead(t=i / 2, hud=True, slots=slots, pov_name="COPPER", pov_hp=(250, 250), names=[[x] for x in sc.NAMES] if i % 10 == 0 else None)
        edit(i, r)
        out.append(r)
    return out


def test_no_event_is_made_across_a_cut():
    """컷을 사이에 두고 체력과 생존이 달라져도 그 순간에 일어난 일로 보지 않는다."""
    def edit(i, r):
        r.control = board(r.t, 10 + i // 4 if i < 20 else 60 + (i - 20) // 4, 0, owner=Side.LEFT) if i % 2 == 0 else None
        if i >= 20:
            for s in (1, 6, 7):
                r.slots[s].bar, r.slots[s].down = BarReading(None, None), True
            r.slots[4].bar = BarReading(0.3, 250)
    tr = settle(reads(40, edit), 20.0, cuts=[10.0])
    assert [f.t for f in tr.frames if f.jump] == [10.0]
    assert not [e for e in find_events(tr.frames, tr.swaps) if e.type in (EventType.DEATH, EventType.BIG_DAMAGE)]
    assert any("끊긴 곳이 1군데" in n for n in tr.notes)
    # 컷 없이 같은 변화가 일어났으면 진짜 사망이다
    def same(i, r):
        edit(i, r)
        r.control = board(r.t, 10 + i // 4, 0, owner=Side.LEFT) if i % 2 == 0 else None
    real = settle(reads(40, same), 20.0, cuts=[])
    assert not any(f.jump for f in real.frames)
    assert sum(e.type is EventType.DEATH for e in find_events(real.frames, real.swaps)) == 3


def test_rewind_is_a_jump():
    """점령률이 줄면 되감은 것이다. 새 거점이 열리며 0이 되는 것은 되감기가 아니다."""
    def back(i, r):
        r.control = board(r.t, 0, 40 + i // 4 if i < 24 else 30 + (i - 24) // 4, owner=Side.RIGHT) if i % 2 == 0 else None
    assert [f.t for f in settle(reads(48, back), 24.0, cuts=[12.0]).frames if f.jump] == [12.0]

    def fresh(i, r):
        r.control = board(r.t, 0, min(80 + i, 99) if i < 24 else 0, (0, 0) if i < 24 else (0, 1), Side.RIGHT if i < 24 else None) if i % 2 == 0 else None
    tr = settle(reads(48, fresh), 24.0, cuts=[])
    assert not any(f.jump for f in tr.frames)
    scores = [(e.t, e.data) for e in find_events(tr.frames, tr.swaps) if e.type is EventType.SCORE]
    assert scores == [(12.0, {"left": 0, "right": 1})]


def test_score_changes_as_soon_as_the_next_point_locks():
    """한쪽 점령률을 못 읽어도 타이머가 나왔으면 다음 거점이다. 편집으로 두 점이 한꺼번에 오르기도 한다."""
    def run(after):
        def edit(i, r):
            r.control = board(r.t, 20, 60 + i, (2, 1), Side.RIGHT) if i < 20 else ControlRead((0, None), after, None, 91, 12 - (r.t - 10))
        return [(f.center.score_left, f.center.score_right) for f in settle(reads(40, edit), 20.0).frames]
    assert run((2, 2)) == [(2, 1)] * 20 + [(2, 2)] * 20
    assert run((3, 2)) == [(2, 1)] * 20 + [(3, 2)] * 20

    def last(i, r):  # 100%가 되어 경기가 끝나면 마지막 점수는 1초쯤만 보인다
        r.control = board(r.t, 62 + i, 56, (2, 2), Side.LEFT) if i < 37 else board(r.t, 100, 56, (3, 2))
    assert [(f.center.score_left, f.center.score_right) for f in settle(reads(40, last), 20.0).frames] == [(2, 2)] * 37 + [(3, 2)] * 3


def test_score_survives_missing_and_wrong_digits():
    def edit(i, r):
        if i % 2:
            return
        late = i >= 40
        s = (1, 1) if late else (0, 1)
        s = (None, None) if i % 6 == 0 else (0, 0) if i in (14, 50) else s
        r.control = board(r.t, min(60 + i, 99) if not late else min(i - 40, 20), 5 if not late else 0, s, Side.LEFT)
    tr = settle(reads(80, edit), 40.0)
    got = [(f.center.score_left, f.center.score_right) for f in tr.frames]
    assert got == [(0, 1)] * 40 + [(1, 1)] * 40


# ---------------------------------------------------------------- 멈춘 화면


def test_pause_is_told_from_slow_footage():
    fps = 60
    play = lambda i: 6.0 + i % 3  # noqa: E731
    paused = [(i / fps, 0.0 if 120 <= i < 420 else play(i)) for i in range(600)]
    got = find_pauses(paused)
    assert len(got) == 1 and got[0] == pytest.approx((2.0, 7.0), abs=0.3)
    # 멈춘 동안 자막이 바뀌어도 한 번 멈춘 것이다
    captions = [(t, 5.0 if i in (180, 260, 261, 330) else d) for i, (t, d) in enumerate(paused)]
    assert len(find_pauses(captions)) == 1
    # 30장짜리를 60장으로 늘린 영상은 같은 화면이 두 번씩 나올 뿐 멈춘 것이 아니다
    assert find_pauses([(i / fps, 0.0 if i % 2 else play(i)) for i in range(600)]) == []
    assert find_pauses([(i / fps, 0.0 if i % 5 else 9.0) for i in range(600)][:40]) == [] and find_pauses([]) == []


def test_looking_around_while_paused():
    """화면을 멈춘 채 자유 시점으로 둘러보면 화면은 움직이지만 경기는 멈춰 있다."""
    def edit(i, r):
        r.control = board(r.t, 0, 0) if i % 2 == 0 else None
        if r.control:
            left = 30 - (r.t if i < 12 else 6 if i < 30 else r.t - 9)
            r.control = ControlRead((0, 0), (0, 0), None, 91, round(left, 1))
        if 14 <= i < 28:
            for s in r.slots:
                s.underline = s.underline_ends = 0.0
            r.pov_name, r.pov_hp = "", None
    tr = settle(reads(60, edit), 30.0, cuts=[7.0, 14.0], pauses=[(6.0, 7.0), (14.0, 15.0)])
    on = [f.t for f in tr.frames if f.paused]
    assert on[0] == 6.0 and on[-1] == 15.0 and len(on) == 19

    def alive(i, r):  # 둘러보는 사이 시간이 흘렀으면 멈춘 것이 아니다
        edit(i, r)
        if r.control:
            r.control = ControlRead((0, 0), (0, 0), None, 91, round(30 - r.t, 1))
    tr = settle(reads(60, alive), 30.0, cuts=[7.0, 14.0], pauses=[])
    assert not any(f.paused for f in tr.frames)


# ---------------------------------------------------------------- 안 보이는 칸과 시점


def test_hidden_slots_keep_their_last_value():
    def edit(i, r):
        r.slots[1].bar = BarReading(0.4, 250)
        if 10 <= i < 30:
            r.zoom, r.pov_name, r.pov_hp = 2.0, None, None
            for s in range(5):
                r.slots[s].seen = False
            r.slots[7].bar = BarReading(0.6, 250)
    tr = settle(reads(40, edit), 20.0)
    f = tr.frames[20]
    assert f.zoom == 2.0 and f.slots[1].hp == 0.4 and not f.slots[1].seen
    assert f.slots[7].hp == 0.6 and f.slots[7].seen
    # 시점 선수의 칸이 화면 밖에 있어도 시점은 이어진다
    assert f.pov == 2 and [(v.kind, v.pov) for v in tr.views] == [(ViewKind.FIRST_PERSON, 2)]
    assert not find_events(tr.frames, tr.swaps)


def test_free_view_is_not_fooled_by_floating_names():
    """자유 시점에서는 선수 이름이 화면 곳곳에 떠 있다. 우연히 이름표 자리에 걸쳐도 1인칭이 아니다."""
    def edit(i, r):
        if 12 <= i < 28:
            for s in r.slots:
                s.underline = s.underline_ends = 0.02
            r.pov_hp, r.pov_name = None, "TRIANGLE" if 16 <= i < 20 else ""
            r.slots[4].underline = 0.05
    tr = settle(reads(40, edit), 20.0)
    assert [(v.kind, v.pov) for v in tr.views] == [(ViewKind.FIRST_PERSON, 2), (ViewKind.FREE, None), (ViewKind.FIRST_PERSON, 2)]


def test_bright_background_hides_the_underline_only():
    """밑줄이 흐려도 이름표나 체력 숫자가 있으면 같은 선수의 1인칭이다."""
    def edit(i, r):
        if 12 <= i < 20:
            r.slots[2].underline = 0.2
            r.pov_hp = None
        if 20 <= i < 24:
            r.slots[2].underline, r.slots[8].underline, r.pov_name = 0.1, 0.3, ""
    tr = settle(reads(40, edit), 20.0)
    assert [(v.kind, v.pov) for v in tr.views] == [(ViewKind.FIRST_PERSON, 2)]


def test_roof_edge_is_not_an_underline(fitted):
    """칸 밖으로도 이어지는 주황색 선은 배경이다."""
    fit, _ = fitted
    m = sc.moment(35.0)  # 자유 시점이라 밑줄이 없다
    img = render(35.0)
    x, y, w, _ = fit.slot_box(7)
    y = int(fit.right.oy + fit.right.sy * 156)
    cv2.rectangle(img, (int(x) - 60, y), (int(x + w) + 60, y + 3), (60, 150, 250), -1)
    assert m.view is ViewKind.FREE
    strength, ends = underline(img, fit, 7)
    assert strength > 0.8 and ends < 0.2
    own = render(10.0)
    assert min(underline(own, fit, 2)) > 0.8


def test_health_number_is_exact():
    """체력바로는 57%쯤으로 읽혀도, 화면의 숫자가 143/250이면 그 값을 쓴다. 크게 다르면 숫자를 잘못 읽은 것이다."""
    def edit(i, r):
        r.slots[2].bar = BarReading(0.55, 250)
        r.pov_hp = (143, 250) if i % 2 else (14, 250)
    tr = settle(reads(20, edit), 10.0)
    assert {f.slots[2].hp for f in tr.frames} == {0.572, 0.55}


def test_layer_is_drawn_for_every_mode():
    for c in BOARDS:
        m = sc.moment(9.0)
        assert hud_layer(replace(m, state=m.state.model_copy(update={"center": c})))[60:150, 747:1172, 3].any()


def test_fitting_can_be_stopped():
    class Stop(Exception):
        pass

    seen = []

    def tick(x: float) -> None:
        seen.append(x)
        if len(seen) == 3:
            raise Stop

    with pytest.raises(Stop):
        layout.fit([render(float(t)) for t in (5, 8, 11)], tick=tick)
    assert seen == sorted(seen) and seen[-1] < 0.5


def test_one_wrong_percent_is_not_a_cut():
    """37, 33, 40처럼 한 번 잘못 읽은 점령률이나, 한꺼번에 죽고 되살아난 것은 영상이 끊긴 것이 아니다."""
    def edit(i, r):
        r.control = board(r.t, 33 if i == 20 else 30 + i // 3, 90, owner=Side.LEFT) if i % 2 == 0 else None
        for s, back in ((1, False), (2, False), (6, True), (7, True)):
            if (i < 24) == back:
                r.slots[s].bar, r.slots[s].down = BarReading(None, None), True
    tr = settle(reads(48, edit), 24.0, cuts=[10.0, 12.0])
    assert not any(f.jump for f in tr.frames)
    assert sum(e.type is EventType.DEATH for e in find_events(tr.frames, tr.swaps)) == 2


def test_blue_team_can_be_on_the_right(fitted):
    from owc_core.hud.layout import blue_side, load_profile

    p, (fit, _) = load_profile(), (fitted[0], None)
    c = {i: np.zeros((192, 200, 3), np.uint8) for i in range(10)}
    for i in c:
        c[i][:] = (230, 150, 40) if i >= 5 else (40, 110, 235)
    assert blue_side(c, p) is Side.RIGHT
    assert blue_side({i: x for i, x in c.items() if i < 5}, p) is Side.RIGHT
    assert blue_side({i: np.full_like(x, 90) for i, x in c.items()}, p) is None
    assert blue_side({i: fit.canvas(render(10.0), i) for i in range(10)}, p) is Side.LEFT

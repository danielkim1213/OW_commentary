"""합성 영상을 처음부터 끝까지 분석해 대본과 비교한다."""

import threading

import cv2
import pytest

from owc_core.analyze import Cancelled, HudNotFound, Readers, analyze
from owc_core.fixtures import scenario as sc
from owc_core.fixtures.demo import demo_matcher
from owc_core.fixtures.synth import stretched, write_video
from owc_core.hud.text import similarity
from owc_core.schema import EventType, Heard, SegmentKind, ViewKind
from owc_core.video import FrameGrabber, VideoError, probe, sample as frames_of

pytestmark = pytest.mark.xdist_group("synth")


@pytest.fixture(scope="module")
def result(synth_video):
    steps = []
    r = analyze(synth_video, Readers(heroes=demo_matcher(), version="t1"), progress=lambda x, s: steps.append(x))
    assert steps == sorted(steps) and steps[-1] == 1.0
    return r


def test_state_matches_the_script(result):
    wrong = {"hud": 0, "pov": 0, "hero": 0, "alive": 0, "hp": 0, "max": 0, "pools": 0}
    n = 0
    for f in result.frames:
        want = sc.moment(f.t).state
        wrong["hud"] += f.hud != want.hud
        if not (f.hud and want.hud):
            continue
        n += 1
        wrong["pov"] += f.pov != want.pov
        for a, b in zip(f.slots, want.slots):
            wrong["hero"] += a.hero != b.hero
            wrong["alive"] += a.alive != b.alive
            wrong["hp"] += a.hp is None or abs(a.hp - b.hp) > 0.06
            wrong["max"] += a.hp_max != b.hp_max
            wrong["pools"] += abs(a.armor - b.armor) > 0.06 or abs(a.shield - b.shield) > 0.06 or a.over > 0
    assert n > 100
    assert wrong == {"hud": 0, "pov": 0, "hero": 0, "alive": 0, "hp": 0, "max": 0, "pools": 0}


def test_views_match_the_script(result):
    got = [(v.kind, v.pov) for v in result.views]
    assert got == [(k, p) for _, _, k, p in sc.VIEWS]
    for v, (a, b, *_) in zip(result.views, sc.VIEWS):
        assert abs(v.start - a) <= 0.5 and abs(v.end - b) <= 0.5


def test_names_and_text(result):
    names = result.rosters[0].names
    assert len(result.rosters) == 1
    assert sum(a == b for a, b in zip(names, sc.NAMES)) >= 9
    assert min(similarity(a, b) for a, b in zip(names, sc.NAMES)) >= 0.6
    clocks = [(f.t, f.center.clock_right) for f in result.frames if f.hud and f.center.clock_right is not None]
    assert len(clocks) > 80 and all(abs(c - (sc.CLOCK0 - t)) <= 1.2 for t, c in clocks)


def test_events(result):
    deaths = sorted((e.slot, e.t) for e in result.events if e.type is EventType.DEATH)
    want = sorted((s, a) for s, spans in sc.DEATHS.items() for a, _ in spans)
    assert [d[0] for d in deaths] == [w[0] for w in want]
    assert all(abs(a[1] - b[1]) <= 0.5 for a, b in zip(deaths, want))
    swaps = [e for e in result.events if e.type is EventType.HERO_SWAP]
    assert [(e.slot, e.data["after"]) for e in swaps] == [(6, "zarya")]
    assert sum(s.kind is SegmentKind.FIGHT for s in result.segments) == 2
    assert any("궁극기" in n for n in result.notes)  # 인식 모델이 없다는 안내


def test_cancel(synth_video):
    stop = threading.Event()
    with pytest.raises(Cancelled):
        analyze(synth_video, cancel=stop, progress=lambda x, _s: stop.set() if x > 0.2 else None)


def test_video_without_hud(tmp_path):
    v = write_video(tmp_path / "desk.mp4", 0, 3.5, fps=4)
    with pytest.raises(HudNotFound):
        analyze(v)


def test_small_or_broken_video(tmp_path):
    v = write_video(tmp_path / "small.mp4", 5, 6, fps=4, place=stretched(854, 480))
    with pytest.raises(VideoError, match="해상도"):
        analyze(v)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(VideoError):
        probe(bad)
    with pytest.raises(VideoError, match="찾을 수 없습니다"):
        probe(tmp_path / "none.mp4")


def test_sampling_and_grabbing(synth_video):
    got = [t for t, _ in frames_of(synth_video, hz=2, start=10, end=15)]
    assert got == pytest.approx([10 + i / 2 for i in range(11)], abs=0.01)
    with FrameGrabber(synth_video) as g:
        a, b = g.at(30.0), g.at(5.0)
    assert a.shape == (1080, 1920, 3) and cv2.absdiff(a, b).mean() > 5
    assert sc.moment(1).view is ViewKind.NO_GAME


class Ears:
    """소리 모델을 흉내 낸다."""

    def __init__(self, error=None):
        self.error = error

    def listen(self, path, tick, cancel):
        if self.error:
            raise self.error
        assert tick(0.5)
        return [Heard(t=3.0, skill=s, other=0.5, enemy=0.5) for s in ("nobody__1", *(f"{h}__1" for h in HERE))]


HERE: list[str] = []


@pytest.mark.parametrize("error", [None, VideoError("소리가 깨졌습니다")])
def test_listening_only_adds(result, error):
    HERE[:] = {s.hero for f in result.frames if abs(f.t - 3) < 2 for s in f.slots if s.hero}
    path = result.video.path
    r = analyze(path, Readers(heroes=demo_matcher(), ear=Ears(error)), ocr=False, workers=1)
    if error:
        assert r.heard is None and any("소리" in n for n in r.notes) and r.frames
    else:
        assert HERE and {h.skill for h in r.heard} == {f"{h}__1" for h in HERE}

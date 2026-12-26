"""비공개 샘플로 하는 시험. 정답은 비공개 폴더의 json에만 있다."""

import cv2
import numpy as np
import pytest

from owc_core.analyze import Readers, analyze
from owc_core.hud import layout
from owc_core.hud.healthbar import find_pov, read_bar
from owc_core.hud.portrait import HeroMatcher
from owc_core.schema import EventType, ViewKind
from owc_core.video import FrameGrabber, sample as frames_of


@pytest.fixture(scope="module")
def result(sample):
    video, truth = sample
    with FrameGrabber(video) as g:
        early, late = g.at(0.5), g.at(11.0)
    fit = layout.fit([f for _, f in frames_of(video, 2)])
    p, m = layout.load_profile(), HeroMatcher()
    for i, h in enumerate(truth["heroes"]):
        if h not in m.keys:
            m.add(h, layout.portrait_crop(fit.canvas(early, i), p))
    m.add(truth["swap"]["to"], layout.portrait_crop(fit.canvas(late, truth["swap"]["slot"]), p))
    return analyze(video, Readers(heroes=m)), truth


@pytest.mark.xdist_group("sample")
def test_sample_values(result):
    r, truth = result
    assert r.rosters[0].names == truth["names"]
    assert [(v.kind, v.pov) for v in r.views] == [(ViewKind.FIRST_PERSON, truth["pov"])]
    for f in r.frames:
        assert f.pov == truth["pov"] and f.alive_left == f.alive_right == 5
        full, sw = list(truth["hp_max"]), truth["swap"]
        if f.slots[sw["slot"]].hero == sw["to"]:
            full[sw["slot"]] = sw["hp_max"]
        assert [s.hp_max for s in f.slots] == full, f.t
        for i, (s, h) in enumerate(zip(f.slots, truth["heroes"])):
            if i == sw["slot"] and sw["start"] <= f.t <= sw["end"]:
                continue
            assert s.hero == (sw["to"] if i == sw["slot"] and f.t > sw["end"] else h)
    top = truth["hp_max"][truth["pov"]]
    for t, hp in truth["pov_hp"].items():
        got = r.frame_at(float(t)).slots[truth["pov"]].hp * top
        assert abs(got - hp) <= 0.03 * top, t
    for t, c in truth["clock_right"].items():
        assert abs(r.frame_at(float(t)).center.clock_right - c) <= 1
    for t, c in truth["progress_right"].items():
        got = float(r.frame_at(float(t)).center.progress_right.removesuffix("미터"))
        assert abs(got - float(c.removesuffix("미터"))) <= 1.5
    swaps = [e for e in r.events if e.type is EventType.HERO_SWAP]
    assert [(e.slot, e.data["after"]) for e in swaps] == [(truth["swap"]["slot"], truth["swap"]["to"])]


def scaled(w, h):
    return lambda f: cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA if w < f.shape[1] else cv2.INTER_CUBIC)


SHAPES = {
    "16:9": scaled(1920, 1080), "720p": scaled(1280, 720), "4K": scaled(3840, 2160), "16:10": scaled(1920, 1200),
    "21:9 눌림": scaled(1440, 1080), "4:3 늘림": scaled(2400, 1080),
    "위아래 여백": lambda f: cv2.copyMakeBorder(scaled(1920, 1080)(f), 60, 60, 0, 0, cv2.BORDER_CONSTANT),
    "좌우 여백": lambda f: cv2.copyMakeBorder(scaled(1920, 1080)(f), 0, 0, 240, 240, cv2.BORDER_CONSTANT),
    "가장자리 잘림": lambda f: f[20:-20, 30:-30],
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_reshaped_sample_reads_the_same(sample, name):
    video, truth = sample
    p = layout.load_profile()
    base = [f for _, f in frames_of(video, 1)]
    new = [SHAPES[name](f) for f in base]
    a, b = layout.fit(base), layout.fit(new)
    assert b.ok and b.slots_ok == 10
    gaps = []
    for x, y in zip(base, new):
        cx, cy = ([f.canvas(z, i) for i in range(10)] for f, z in ((a, x), (b, y)))
        assert find_pov(y, b) == truth["pov"]
        gaps += [abs(read_bar(m, p).hp - (read_bar(n, p).hp or 0)) for m, n in zip(cx, cy)]
    assert np.mean(gaps) <= 0.02 and np.percentile(gaps, 98) <= 0.06

"""가상 경기의 분석 결과와 영상, 모델 패키지. 화면을 만들고 시험할 때 쓴다.

사용: python -m owc_core.fixtures.demo
비공개 자료 폴더의 samples/demo에 demo.mp4와 demo.analysis.json을 만든다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..commentary.engine import generate
from ..heroes import default_table
from ..hud.layout import HudFit, load_profile, portrait_crop
from ..hud.portrait import HeroMatcher
from ..package import Package, publish
from ..schema import AnalysisResult, EventType, VideoInfo
from ..timeline import find_events, find_segments
from ..track import Swap
from . import scenario as sc
from .synth import render, stretched, write_video


def demo_analysis(video: Path | None = None, hz: float = 2.0) -> AnalysisResult:
    """인식기를 거치지 않고 정답으로 만든 분석 결과. 궁극기와 사망까지 모두 채워져 있다."""
    times = np.arange(0, sc.DURATION, 1 / hz)
    frames = [sc.moment(float(t)).state for t in times]
    swaps = [
        Swap(s, int(np.searchsorted(times, t)), sc.HEROES[s], new) for s, (t, new) in sc.SWAPPED.items()
    ]
    views = sc.views()
    events, segments = find_segments(frames, find_events(frames, swaps), views, sc.DURATION)
    for e in events:
        if e.type is EventType.DEATH:
            e.data |= sc.KILLS[e.slot]
    info = VideoInfo(
        name="demo.mp4", path=str(video or "demo.mp4"), fingerprint="demo", duration=sc.DURATION, width=1920, height=1080, fps=10
    )
    r = AnalysisResult(
        video=info, created_at="2026-12-23T00:00:00+09:00", model_version="demo", sample_hz=hz, rosters=[sc.roster()],
        frames=frames, views=views, events=events, killers_known=len(sc.KILLS), statuses=[], segments=segments,
    )
    r.commentary = generate(r, default_table())
    return r


def demo_matcher() -> HeroMatcher:
    """가상 영웅 그림의 기준 이미지."""
    place = stretched()
    fit = HudFit(frame_w=place.w, frame_h=place.h, rect=(0, 0, place.w, place.h), left=place.left, right=place.right, manual=True)
    p, m = load_profile(), HeroMatcher()
    for t in (6.0, 40.0):
        img, st = render(t), sc.moment(t).state
        for i, s in enumerate(st.slots):
            if s.hero not in m.keys:
                m.add(s.hero, portrait_crop(fit.canvas(img, i), p))
    return m


def demo_package(registry: Path, version: str = "demo-1") -> Package:
    """영웅 인식만 들어 있는 작은 패키지."""
    work = Path(registry) / ".demo-files"
    work.mkdir(parents=True, exist_ok=True)
    demo_matcher().save(work / "refs.npz")
    (work / "heroes.json").write_text(default_table().model_dump_json(indent=1), encoding="utf-8")
    return publish(
        {"hero_refs": work / "refs.npz", "hero_table": work / "heroes.json"}, version=version, registry=registry,
        notes="가상 경기용", metrics={"hero_accuracy": 1.0},
    )


if __name__ == "__main__":
    from ..paths import sub

    out = sub("samples", "demo")
    write_video(out / "demo.mp4", tone=True)
    demo_analysis(out / "demo.mp4").save(out / "demo.analysis.json")
    print(out)

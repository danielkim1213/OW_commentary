"""시험용 영상 만들기. 가상 경기는 그리는 데 오래 걸려서, 화면 내용이 필요 없는 시험에는 작은 영상을 쓴다."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
from owc_core.fixtures.demo import demo_analysis
from owc_core.fixtures.synth import stretched, write_video
from owc_core.hud.layout import HudFit
from owc_core.schema import AnalysisResult

START, END = 5.0, 17.0


def tiny(path: Path, seed: int = 0, w: int = 1280, h: int = 720) -> Path:
    """0.5초짜리 얼룩 영상. seed가 다르면 다른 영상이다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.random.default_rng(seed).integers(0, 255, (h // 40, w // 40, 3), np.uint8).repeat(40, 0).repeat(40, 1)
    with av.open(str(path), "w") as out:
        v = out.add_stream("libx264", rate=10, options={"preset": "ultrafast"})
        v.width, v.height, v.pix_fmt = img.shape[1], img.shape[0], "yuv420p"
        for _ in range(5):
            out.mux(v.encode(av.VideoFrame.from_ndarray(img, format="bgr24")))
        out.mux(v.encode(None))
    return path


def match(path: Path) -> Path:
    """가상 경기의 12초. 교전 직전까지라 모두 살아 있고, 7번 칸이 영웅을 한 번 바꾼다."""
    return write_video(path, START, END, fps=3, place=stretched(1280, 720))


def match_fit() -> HudFit:
    """match 영상의 정확한 틀."""
    p = stretched(1280, 720)
    return HudFit(frame_w=1280, frame_h=720, rect=(0, 0, 1280, 720), left=p.left, right=p.right, slot_scores=[1.0] * 10)


def match_analysis(video: Path) -> AnalysisResult:
    """match 영상을 완벽하게 읽었을 때의 분석 결과."""
    from owc_core.video import probe

    r = demo_analysis()
    info = probe(video)
    move = lambda x, a: x.model_copy(update={a: getattr(x, a) - START})  # noqa: E731
    frames = [move(f, "t") for f in r.frames if START <= f.t < END]
    roster = r.rosters[0].model_copy(update={"start": 0.0, "end": info.duration})
    fit = {"spans": [{"start": 0.0, "end": info.duration, "fit": match_fit().model_dump(mode="json")}]}
    return r.model_copy(update={
        "video": info, "frames": frames, "rosters": [roster], "hud_fit": fit, "events": [], "segments": [], "views": [], "commentary": [],
    })

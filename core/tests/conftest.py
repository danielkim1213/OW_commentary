from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from owc_core.paths import PROJECT_ROOT, data_root  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def sample() -> tuple[Path, dict]:
    """실제 경기 샘플과 정답. 비공개 폴더에 있을 때만 시험한다."""
    d = data_root() / "samples"
    video, truth = d / "proper_rep.mp4", d / "proper_rep.truth.json"
    if not video.is_file() or not truth.is_file():
        pytest.skip("비공개 샘플이 없습니다")
    return video, json.loads(truth.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def synth_video(tmp_path_factory) -> Path:
    from owc_core.fixtures.synth import write_video

    return write_video(tmp_path_factory.mktemp("synth") / "synth.mp4", fps=4)

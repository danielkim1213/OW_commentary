from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from owc_core.fixtures.demo import demo_package  # noqa: E402
from owc_core.fixtures.synth import stretched, write_video  # noqa: E402
from owc_core.paths import registry_dir  # noqa: E402
from owc_client.ui import look  # noqa: E402


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch) -> Path:
    """시험이 실제 자료를 건드리지 않게 자료 폴더를 임시 폴더로 바꾼다."""
    d = tmp_path / "data"
    monkeypatch.setenv("OWC_DATA_DIR", str(d))
    return d


@pytest.fixture()
def pkg(data):
    return demo_package(registry_dir())


@pytest.fixture(scope="session")
def video(tmp_path_factory) -> Path:
    """교전 앞부분이 들어 있는 짧은 영상."""
    return write_video(tmp_path_factory.mktemp("video") / "short.mp4", 16, 28, fps=4, place=stretched(1280, 720))


@pytest.fixture()
def themed(qapp):
    look.wear(qapp, "dark")
    return qapp


@pytest.fixture(autouse=True)
def no_old_servers():
    from fakes import FakeServer

    FakeServer.made.clear()

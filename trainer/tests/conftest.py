from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _private(tmp_path, monkeypatch):
    """시험이 실제 자료를 건드리지 않게, 비공개 자료 폴더를 임시 폴더로 바꾼다."""
    monkeypatch.setenv("OWC_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def store():
    from owc_trainer.store import Store

    s = Store()
    yield s
    s.close()

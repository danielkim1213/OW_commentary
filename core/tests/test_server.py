"""실제 해설 모델을 켜 보는 시험. GPU를 쓰므로 -m gpu를 줄 때만 돈다."""

import subprocess

import pytest

from owc_core.commentary.server import LlamaServer, LlmError
from owc_core.paths import base_models_dir


@pytest.mark.gpu
def test_model_answers_and_stops():
    d = base_models_dir() / "qwen3.5-2b"
    if not (d / "Qwen3.5-2B-Q4_K_M.gguf").is_file():
        pytest.skip("기본 모델이 없습니다")
    with LlamaServer(d / "Qwen3.5-2B-Q4_K_M.gguf", d / "mmproj-F16.gguf") as s:
        pid = s._proc.pid
        assert s.chat([{"role": "user", "content": "한 단어로 인사해 주세요."}], max_tokens=20).strip()
    alive = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    assert str(pid) not in alive


def test_missing_model(tmp_path):
    with pytest.raises(LlmError, match="파일이 없습니다"):
        LlamaServer(tmp_path / "none.gguf").start()


def test_broken_model_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("OWC_DATA_DIR", str(tmp_path / "data"))
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"xx")
    with pytest.raises(LlmError, match="실행 파일 없음"):
        LlamaServer(bad).start()

"""프로젝트 폴더를 그대로 공개해도 되는지 확인한다."""

import json
import re

import pytest

from owc_core.paths import DataDirError, data_root

BANNED = {
    ".mp4", ".mkv", ".mov", ".webm", ".avi", ".ts", ".wav", ".mp3", ".m4a", ".flac", ".srt", ".vtt", ".ass", ".gguf", ".onnx",
    ".safetensors", ".pt", ".pth", ".bin", ".npz", ".npy", ".ckpt", ".jsonl",
}
PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
SECRETS = [
    r"sk-[A-Za-z0-9_-]{20,}", r"hf_[A-Za-z0-9]{20,}", r"gh[pousr]_[A-Za-z0-9]{20,}", r"ak-[A-Za-z0-9]{16,}", r"as-[A-Za-z0-9]{16,}",
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"[A-Za-z0-9._%+-]+@(?:gmail|naver|hanmail|kakao|outlook)\.[a-z.]+",
]
LOCAL = {"settings.local.json"}


@pytest.fixture(scope="module")
def files(project_root):
    skip = {".git", "__pycache__", ".pytest_cache", ".venv"}
    return [p for p in project_root.rglob("*") if p.is_file() and not skip & set(p.parts) and p.name not in LOCAL]


def texts(files):
    for p in files:
        try:
            yield p, p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue


def test_no_private_media_or_models(files, project_root):
    bad = [str(p.relative_to(project_root)) for p in files if p.suffix.lower() in BANNED]
    # 그림은 README용 화면만, 정해진 자리에만 둔다
    bad += [str(p.relative_to(project_root)) for p in files if p.suffix.lower() in PICTURES and p.parent != project_root / "docs"]
    bad += [str(p.relative_to(project_root)) for p in files if p.stat().st_size > 2_000_000]
    assert not bad


def test_no_secrets(files, project_root):
    bad = [(str(p.relative_to(project_root)), s) for p, t in texts(files) for s in SECRETS if re.search(s, t)]
    assert not bad


def test_no_account_name(files, project_root):
    user = data_root().parent.name.lower()
    bad = [str(p.relative_to(project_root)) for p, t in texts(files) if user in t.lower()]
    assert not bad


def test_no_real_player_names(files, project_root, sample):
    # 다른 영상에서 본 이름은 비공개 폴더의 private_names.txt에 한 줄에 하나씩 적어 둔다
    more = data_root() / "samples" / "private_names.txt"
    seen = more.read_text(encoding="utf-8").split() if more.is_file() else []
    names = [n for n in {*sample[1]["names"], *seen} if len(n) >= 3]
    bad = []
    for p, t in texts(files):
        for n in names:
            # 정답 파일 이름처럼 일부가 겹치는 것은 빼고, 이름이 단독으로 쓰인 곳만 찾는다
            if re.search(rf"(?<![A-Za-z0-9_가-힣]){re.escape(n)}(?![A-Za-z0-9_가-힣])", t):
                bad.append((str(p.relative_to(project_root)), len(n)))
    assert not bad


def test_data_folder_must_be_outside(project_root, monkeypatch):
    monkeypatch.setenv("OWC_DATA_DIR", str(project_root / "data"))
    with pytest.raises(DataDirError):
        data_root()


def test_public_files_hold_no_descriptions(project_root):
    """영웅 표에는 이름과 수치만 있고 게임사가 쓴 설명문은 없다."""
    t = json.loads((project_root / "core/owc_core/data/heroes.json").read_text(encoding="utf-8"))
    assert all(set(h) == {"key", "ko", "role", "hp", "armor", "shield", "ult", "aliases"} for h in t["heroes"])

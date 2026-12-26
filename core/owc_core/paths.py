"""비공개 자료의 위치. 영상, 라벨, 모델은 항상 프로젝트 폴더 밖에 둔다."""

from __future__ import annotations

import os
from pathlib import Path

ENV_NAME = "OWC_DATA_DIR"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DataDirError(RuntimeError):
    """비공개 자료 폴더 설정이 잘못됐을 때."""


def data_root() -> Path:
    """비공개 자료 폴더. 프로젝트 폴더 안이면 거부한다."""
    raw = os.environ.get(ENV_NAME)
    root = Path(raw).expanduser() if raw else Path.home() / "OW_commentary_data"
    root = root.resolve()
    if root == PROJECT_ROOT or PROJECT_ROOT in root.parents:
        raise DataDirError(
            f"비공개 자료 폴더가 프로젝트 폴더 안에 있습니다: {root}\n"
            f"{ENV_NAME}를 프로젝트 밖의 폴더로 바꿔 주세요."
        )
    return root


def sub(*parts: str, create: bool = True) -> Path:
    """자료 폴더 아래의 하위 폴더. 없으면 만든다."""
    p = data_root().joinpath(*parts)
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def registry_dir() -> Path:
    """발행한 모델 패키지가 모이는 곳."""
    return sub("models", "registry")


def base_models_dir() -> Path:
    """내려받은 기본 모델이 있는 곳."""
    return sub("models", "base")


def tools_dir() -> Path:
    """llama.cpp 같은 외부 실행 파일이 있는 곳."""
    return sub("tools")

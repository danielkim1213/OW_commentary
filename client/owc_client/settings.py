"""다음에 켤 때도 남아야 하는 설정."""

from __future__ import annotations

import logging
from pathlib import Path

from owc_core.paths import sub
from owc_core.schema import write_text_atomic
from pydantic import BaseModel, Field


class Settings(BaseModel):
    window: str = ""
    """창의 크기와 위치. QWidget.saveGeometry를 글자로 바꾼 값."""
    folders: dict[str, str] = Field(default_factory=dict)
    """용도(video, package, export)마다 마지막에 쓴 폴더."""
    model: str | None = None
    """고른 모델 패키지의 버전."""
    model_history: list[str] = Field(default_factory=list)
    """전에 쓰던 버전들. 맨 뒤가 가장 최근이다."""
    writer: str | None = None
    """해설을 만드는 방법. models.Writer의 id."""
    preset: str | None = None
    """해설 모델 실행 방식. server.PRESETS의 id이고, None이면 GPU부터 차례로 시도한다."""

    look: str = "system"
    """화면 모양. system(Windows 설정대로), light, dark."""

    places: dict[str, float] = Field(default_factory=dict)
    """영상(fingerprint)마다 마지막에 보던 시각(초). 맨 뒤가 가장 최근이다."""

    @staticmethod
    def file() -> Path:
        return sub("client") / "settings.json"

    @classmethod
    def load(cls) -> "Settings":
        try:
            return cls.model_validate_json(cls.file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # 잃어도 다시 고르면 되는 값이라, 깨졌으면 처음 상태로 켠다
            return cls()

    def save(self) -> None:
        try:
            write_text_atomic(self.file(), self.model_dump_json(indent=2))
        except OSError:
            # 설정을 못 적었다고 영상 열기나 끄기까지 막지 않는다
            logging.getLogger("owc").exception("설정을 저장하지 못함")

    def folder(self, use: str) -> str:
        """마지막에 쓴 폴더. 없어졌으면 빈 글자."""
        p = self.folders.get(use, "")
        return p if p and Path(p).is_dir() else ""

    def remember(self, use: str, folder: Path) -> None:
        self.folders[use] = str(folder)
        self.save()

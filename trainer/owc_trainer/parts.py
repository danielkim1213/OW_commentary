"""학습이 끝난 결과물 보관함. 발행 화면은 여기 있는 것 중에서 골라 모델 패키지로 묶는다.

비공개 자료 폴더의 models/parts/<역할>/<번호>/ 하나가 결과물 하나다. 파일과 함께 part.json이 있어야 완성된 것으로 본다.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from owc_core.package import NAMES, LlmInfo, Role
from owc_core.paths import sub
from owc_core.schema import now_iso, write_text_atomic
from pydantic import BaseModel, Field, ValidationError

RECORD = "part.json"


class Part(BaseModel):
    """결과물 하나."""

    id: str
    role: Role
    file: str
    created_at: str = Field(default_factory=now_iso)
    metrics: dict[str, float] = Field(default_factory=dict)
    """예: {"ult_accuracy": 0.99}. 발행할 때 패키지 정보로 옮겨진다."""
    llm: LlmInfo | None = None
    """해설 모델일 때만."""
    note: str = ""
    folder: Path = Field(exclude=True)

    @property
    def path(self) -> Path:
        return self.folder / self.file


def parts_dir(root: Path | None = None) -> Path:
    return Path(root) if root else sub("models", "parts")


def new_folder(role: Role, root: Path | None = None) -> Path:
    """결과물을 만들 빈 폴더. record를 부르기 전에는 목록에 나오지 않는다."""
    base = parts_dir(root) / role
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for n in range(100):
        p = base / (stamp if n == 0 else f"{stamp}-{n}")
        try:
            p.mkdir(parents=True)
            return p
        except FileExistsError:
            continue
    raise RuntimeError(f"새 폴더를 만들지 못했습니다: {base}")


def record(
    role: Role, folder: Path, *, metrics: dict[str, float] | None = None, llm: LlmInfo | None = None, note: str = ""
) -> Part:
    """folder 안에 package.NAMES에 정해진 이름의 파일이 있어야 한다. 기록하고 나면 그 파일은 고치지 않는다."""
    folder = Path(folder)
    if not (folder / NAMES[role]).is_file():
        raise FileNotFoundError(f"결과물 파일이 없습니다: {folder / NAMES[role]}")
    if role == "llm" and llm is None:
        raise ValueError("해설 모델에는 모델 정보(llm)를 함께 적어야 합니다")
    p = Part(id=folder.name, role=role, file=NAMES[role], metrics=metrics or {}, llm=llm, note=note, folder=folder)
    write_text_atomic(folder / RECORD, p.model_dump_json(indent=2))
    return p


def list_parts(role: Role | None = None, root: Path | None = None) -> list[Part]:
    """최근 것부터. 만들다 만 폴더는 빠진다."""
    out = []
    for f in parts_dir(root).glob(f"{role or '*'}/*/{RECORD}"):
        try:
            p = Part(**json.loads(f.read_text(encoding="utf-8")), folder=f.parent)
        except (ValidationError, ValueError):
            continue
        if p.path.is_file():
            out.append(p)
    return sorted(out, key=lambda p: (p.created_at, p.id), reverse=True)


def remove(part: Part) -> None:
    """결과물 하나를 지운다. 이미 발행한 패키지는 따로 보관되므로 영향이 없다."""
    if (part.folder / RECORD).is_file():
        shutil.rmtree(part.folder)

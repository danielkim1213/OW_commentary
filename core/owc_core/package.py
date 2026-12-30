"""모델 패키지. 학습 프로그램이 발행하고 클라이언트가 가져온다.

models/registry/<버전>/ 폴더 하나가 패키지 하나다. manifest.json에 파일 목록과 해시가 들어 있어
내용이 바뀌거나 깨진 패키지는 열리지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from .analyze import Readers
from .barlag import BarLag
from .heroes import HeroTable, default_table, load_table
from .hud.numbers import ChargeNumbers, HealthNumbers
from .hud.portrait import HeroMatcher
from .hearing import Ear
from .hud.ult import UltReader
from .paths import registry_dir
from .schema import SCHEMA_VERSION, now_iso, write_text_atomic
from .skillguess import SkillModel
from .ultguess import UltModel

FORMAT = 1
MANIFEST = "manifest.json"
Role = Literal["ult_reader", "hero_refs", "health_number", "charge_number", "bar_lag", "ult_guess", "ear", "skill_guess", "skill_number", "hero_table", "llm", "mmproj"]
NUMBERS: tuple[Role, ...] = ("health_number", "charge_number", "bar_lag")
ALWAYS: tuple[Role, ...] = (*NUMBERS, "ult_guess", "ear", "skill_guess", "skill_number")
"""화면 숫자 판독기, 스킬 소리 듣기, 적 궁극기와 스킬 어림, 여러 시점을 합칠 때 쓰는 스킬 칸 숫자 판독기. 고를 것이 없으므로 있으면 늘 최근 것을 함께 넣는다."""
NAMES: dict[str, str] = {
    "ult_reader": "ult.onnx",
    "hero_refs": "hero_refs.npz",
    "health_number": "health_number.onnx",
    "charge_number": "charge_number.onnx",
    "bar_lag": "bar_lag.npz",
    "ult_guess": "ult_guess.json",
    "ear": "ear.onnx",
    "skill_guess": "skill_guess.json",
    "skill_number": "skill_numbers.onnx",
    "hero_table": "heroes.json",
    "llm": "commentary.gguf",
    "mmproj": "mmproj.gguf",
}
ROLE_LABEL = {
    "ult_reader": "궁극기 % 인식",
    "hero_refs": "영웅 기준 이미지",
    "health_number": "체력 숫자 읽기",
    "charge_number": "레일건 충전량 읽기",
    "bar_lag": "체력바 보정",
    "ult_guess": "적 궁극기 어림",
    "ear": "스킬 소리 듣기",
    "skill_guess": "적 스킬 어림",
    "skill_number": "스킬 칸 숫자 읽기",
    "hero_table": "영웅 자료표",
    "llm": "해설 모델",
    "mmproj": "해설 모델의 이미지 입력",
}
_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z._-]{0,63}")


class PackageError(RuntimeError):
    """패키지를 만들거나 열 수 없을 때. 메시지는 사용자에게 그대로 보여줘도 된다."""


class PackageFile(BaseModel):
    name: str
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("name")
    @classmethod
    def _plain(cls, v: str) -> str:
        # 다른 곳에서 가져온 패키지가 폴더 밖의 파일을 가리키지 못하게 한다
        if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]*", v):
            raise ValueError(f"파일 이름이 올바르지 않습니다: {v}")
        return v


class LlmInfo(BaseModel):
    base: str
    """예: Qwen3.5-4B"""
    quant: str
    trained: bool = False
    """승인한 자료로 추가 학습했으면 True. 기본 모델 그대로면 False."""
    examples: int = 0
    prompt_version: int
    note: str | None = None


class Manifest(BaseModel):
    format: int = FORMAT
    schema_version: int = SCHEMA_VERSION
    version: str
    created_at: str = Field(default_factory=now_iso)
    language: str = "ko"
    season: str | None = None
    notes: str = ""
    files: dict[Role, PackageFile] = Field(default_factory=dict)
    llm: LlmInfo | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    """예: {"ult_accuracy": 0.99, "hero_accuracy": 1.0}"""

    @field_validator("version")
    @classmethod
    def _safe(cls, v: str) -> str:
        if not _VERSION.fullmatch(v):
            raise ValueError("버전 이름에는 영문, 숫자, 점, 밑줄, 붙임표만 쓸 수 있습니다")
        return v


class Package:
    def __init__(self, folder: Path, manifest: Manifest):
        self.folder = Path(folder)
        self.manifest = manifest

    @property
    def version(self) -> str:
        return self.manifest.version

    @classmethod
    def open(cls, folder: Path) -> "Package":
        """manifest를 읽고 파일이 모두 제 크기로 있는지 확인한다. 해시까지 보려면 verify를 부른다."""
        folder = Path(folder)
        try:
            m = Manifest.model_validate_json((folder / MANIFEST).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise PackageError(f"모델 패키지가 아닙니다 ({MANIFEST} 없음): {folder.name}") from None
        except (ValidationError, UnicodeDecodeError) as e:
            raise PackageError(f"패키지 정보가 깨져 있습니다: {folder.name}") from e
        except OSError as e:
            raise PackageError(f"패키지 정보를 읽을 수 없습니다: {folder.name}") from e
        if m.format != FORMAT or m.schema_version != SCHEMA_VERSION:
            raise PackageError(f"이 프로그램과 규격이 다른 패키지입니다: {m.version}")
        for role, f in m.files.items():
            p = folder / f.name
            if not p.is_file():
                raise PackageError(f"패키지에 파일이 없습니다: {ROLE_LABEL[role]} ({f.name})")
            if p.stat().st_size != f.size:
                raise PackageError(f"파일 크기가 기록과 다릅니다: {ROLE_LABEL[role]} ({f.name})")
        return cls(folder, m)

    def path(self, role: Role) -> Path | None:
        f = self.manifest.files.get(role)
        return self.folder / f.name if f else None

    def verify(self, progress: Callable[[float, str], None] | None = None) -> None:
        """모든 파일의 해시를 확인한다. 하나라도 다르면 PackageError."""
        total = sum(f.size for f in self.manifest.files.values()) or 1
        done = 0
        for role, f in self.manifest.files.items():
            base = done

            def step(n: int) -> None:
                if progress:
                    progress((base + n) / total, f"확인 중: {ROLE_LABEL[role]}")  # noqa: B023

            if sha256_file(self.folder / f.name, step) != f.sha256:
                raise PackageError(f"파일 내용이 발행할 때와 다릅니다: {ROLE_LABEL[role]} ({f.name})")
            done += f.size

    def readers(self) -> Readers:
        """영상 분석에 쓸 인식기를 연다."""
        ult, refs = self.path("ult_reader"), self.path("hero_refs")
        health, charge, lag = (self.path(r) for r in NUMBERS)
        return Readers(
            ult=UltReader(ult) if ult else None, heroes=HeroMatcher.load(refs) if refs else None, version=self.version,
            health=HealthNumbers(health) if health else None, charge=ChargeNumbers(charge) if charge else None, lag=BarLag.load(lag) if lag else None,
            ear=Ear(ear) if (ear := self.path("ear")) else None,
        )

    def ult_guess(self) -> UltModel | None:
        p = self.path("ult_guess")
        return UltModel.load(p) if p else None

    def skill_guess(self) -> SkillModel | None:
        p = self.path("skill_guess")
        return SkillModel.load(p) if p else None

    def table(self) -> HeroTable:
        p = self.path("hero_table")
        return load_table(p) if p else default_table()


def sha256_file(path: Path, step: Callable[[int], None] | None = None) -> str:
    h = hashlib.sha256()
    n = 0
    with Path(path).open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
            n += len(chunk)
            if step:
                step(n)
    return h.hexdigest()


def next_version(registry: Path | None = None) -> str:
    """오늘 날짜에 순번을 붙인 버전 이름."""
    root = Path(registry) if registry else registry_dir()
    day = date.today().strftime("%Y.%m.%d")
    used = [int(m.group(1)) for p in root.glob(f"{day}-*") if (m := re.fullmatch(re.escape(day) + r"-(\d+)", p.name))]
    return f"{day}-{max(used, default=0) + 1}"


def _place(src: Path, dst: Path) -> None:
    """큰 파일은 복사하지 않고 하드 링크로 연결해 디스크를 아낀다. 안 되면 복사한다."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def publish(
    files: dict[Role, Path], *, version: str | None = None, registry: Path | None = None,
    progress: Callable[[float, str], None] | None = None, **info,
) -> Package:
    """파일들을 모아 새 패키지를 발행한다. info는 Manifest의 나머지 항목(notes, llm, metrics, season 등)이다.

    같은 버전은 덮어쓰지 않는다. 원본 파일은 나중에 제자리에서 고치지 말고 새 파일로 바꿔야 한다.
    하드 링크로 이어져 있으면 발행한 패키지까지 바뀌기 때문이다.
    """
    root = Path(registry) if registry else registry_dir()
    root.mkdir(parents=True, exist_ok=True)
    version = version or next_version(root)
    try:
        manifest = Manifest(version=version, **info)
    except ValidationError as e:
        raise PackageError(f"패키지 정보가 올바르지 않습니다: {e.errors()[0]['msg']}") from e
    final = root / version
    if final.exists():
        raise PackageError(f"이미 있는 버전입니다: {version}")
    if not files:
        raise PackageError("패키지에 넣을 파일이 없습니다")
    if "mmproj" in files and "llm" not in files:
        raise PackageError("이미지 입력 파일만 있고 해설 모델이 없습니다")
    if "llm" in files and manifest.llm is None:
        raise PackageError("해설 모델 정보(llm)가 빠졌습니다")
    missing = [str(p) for p in files.values() if not Path(p).is_file()]
    if missing:
        raise PackageError(f"파일을 찾을 수 없습니다: {', '.join(missing)}")

    tmp = root / f".making-{version}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        total = sum(Path(p).stat().st_size for p in files.values()) or 1
        done = 0
        for role, src in files.items():
            dst = tmp / NAMES[role]
            _place(Path(src), dst)
            base = done

            def step(n: int) -> None:
                if progress:
                    progress((base + n) / total, f"담는 중: {ROLE_LABEL[role]}")  # noqa: B023

            size = dst.stat().st_size
            manifest.files[role] = PackageFile(name=dst.name, size=size, sha256=sha256_file(dst, step))
            done += size
        write_text_atomic(tmp / MANIFEST, json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2))
        Package.open(tmp).readers()  # 열리지 않는 인식 모델은 발행하지 않는다
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return Package.open(final)


def import_package(src: Path, *, registry: Path | None = None, progress: Callable[[float, str], None] | None = None) -> Package:
    """다른 곳에 있는 패키지 폴더를 확인한 뒤 등록소로 복사한다."""
    pkg = Package.open(src)
    pkg.verify(lambda x, s: progress(x * 0.5, s) if progress else None)
    root = Path(registry) if registry else registry_dir()
    final = root / pkg.version
    if final.exists():
        raise PackageError(f"이미 있는 버전입니다: {pkg.version}")
    tmp = root / f".making-{pkg.version}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        for f in pkg.manifest.files.values():
            shutil.copy2(pkg.folder / f.name, tmp / f.name)
        shutil.copy2(pkg.folder / MANIFEST, tmp / MANIFEST)
        Package.open(tmp).verify(lambda x, s: progress(0.5 + x * 0.5, s) if progress else None)
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return Package.open(final)


def list_packages(registry: Path | None = None) -> tuple[list[Package], dict[str, str]]:
    """발행된 패키지를 최근 것부터 돌려준다. 열 수 없는 것은 {폴더 이름: 이유}로 따로 준다."""
    root = Path(registry) if registry else registry_dir()
    good, bad = [], {}
    for p in sorted(root.iterdir()) if root.is_dir() else []:
        if not p.is_dir() or p.name.startswith("."):
            continue
        try:
            good.append(Package.open(p))
        except PackageError as e:
            bad[p.name] = str(e)
    good.sort(key=lambda x: (x.manifest.created_at, x.version), reverse=True)
    return good, bad

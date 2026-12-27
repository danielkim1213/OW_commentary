"""결과물을 골라 모델 패키지로 발행한다."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from owc_core.commentary.prompt import PROMPT_VERSION
from owc_core.package import ALWAYS, LlmInfo, Package, publish
from owc_core.paths import base_models_dir
from owc_core.schema import write_text_atomic

from ..parts import Part, list_parts
from .bases import BASES
from .gguf import GgufError, metadata, quant

if TYPE_CHECKING:
    from ..store import Store

METRICS = {
    "ult_accuracy": ("궁극기 % 정확도", "%"), "hero_accuracy": ("영웅 정확도", "%"),
    "ult_synthetic": ("그린 그림 정확도", "%"), "fact_error": ("사실 오류율", "%"), "win_rate": ("비교에서 이긴 비율", "%"), "val_loss": ("검증 손실", ""),
}
"""사용자에게 보여줄 이름. 여기에 없는 값은 적힌 이름 그대로 보여준다."""

DETAILS = {"hero_count", "ult_wrong", "ult_unknown", "ult_synthetic_wrong", "ult_synthetic_unknown"}
"""화면 인식 화면에서 따로 보여주므로 짧은 설명에서는 빼는 값."""


@dataclass(frozen=True)
class Choice:
    """고를 수 있는 결과물 하나."""

    label: str
    path: Path
    metrics: dict[str, float] = field(default_factory=dict)
    llm: LlmInfo | None = None
    mmproj: Path | None = None
    block: str | None = None
    """이 결과물로는 발행할 수 없는 이유."""
    warn: str | None = None


def metric_text(metrics: dict[str, float]) -> str:
    out = []
    for k, v in metrics.items():
        if k in DETAILS:
            continue
        name, unit = METRICS.get(k, (k, ""))
        out.append(f"{name} {v:.1%}" if unit == "%" else f"{name} {v:g}")
    return ", ".join(out)


def reader_choices(role: str) -> list[Choice]:
    return [Choice(_label(p), p.path, p.metrics) for p in list_parts(role)]


def _label(p: Part) -> str:
    day = p.created_at[:16].replace("T", " ")
    return " · ".join(x for x in (day, metric_text(p.metrics), p.note) if x)


def base_mmproj(name: str) -> Path | None:
    """기본 모델과 함께 받은 이미지 입력 파일. 이미지 쪽은 학습하지 않으므로 학습한 모델에도 그대로 쓴다."""
    b = next((b for b in BASES.values() if b.name == name), None)
    return next(iter(sorted((base_models_dir() / b.folder).glob("mmproj*.gguf"))), None) if b else None


def llm_choices() -> list[Choice]:
    """학습한 모델(최근 것부터) 다음에 학습 전 기본 모델."""
    out = []
    for p in list_parts("llm"):
        own = p.folder / "mmproj.gguf"
        mm = own if own.is_file() else base_mmproj(p.llm.base)
        block = None
        if p.llm.prompt_version != PROMPT_VERSION:
            block = "이 모델을 학습한 뒤 모델에 넣는 글의 모양이 바뀌었습니다. 다시 학습해야 쓸 수 있습니다."
        warn = p.llm.note or (None if mm else "이미지 입력 파일(mmproj)을 찾지 못해 장면을 보지 못합니다.")
        out.append(Choice(f"학습한 {p.llm.base} · {_label(p)}", p.path, p.metrics, p.llm, mm, block, warn))
    for f in sorted(base_models_dir().glob("*/*.gguf")):
        if f.name.startswith("mmproj"):
            continue
        try:
            m = metadata(f)
        except (GgufError, OSError):
            continue
        name = str(m.get("general.name") or f.stem)
        out.append(Choice(
            f"학습 전 {name} ({quant(m)})", f, llm=LlmInfo(base=name, quant=quant(m), prompt_version=PROMPT_VERSION),
            mmproj=next(iter(sorted(f.parent.glob("mmproj*.gguf"))), None),
            warn="아직 추가 학습을 하지 않은 기본 모델입니다. 오버워치를 잘 몰라 해설이 틀리거나 어색할 수 있습니다.",
        ))
    return out


def default_llm(choices: list[Choice]) -> int:
    """처음에 골라 둘 해설 모델의 자리. 쓸 수 있는 학습한 모델, 그다음은 주 모델인 4B."""
    main = BASES["4b"].name
    for fits in (
        lambda c: c.llm.trained and not c.block, lambda c: c.llm.trained, lambda c: c.llm.base == main, lambda c: c.path.parent.name == BASES["4b"].folder,
    ):
        if (i := next((i for i, c in enumerate(choices) if fits(c)), None)) is not None:
            return i
    return 0


def contents(ult: Choice | None, heroes: Choice | None, llm: Choice | None, made: dict[str, bool]) -> tuple[list[str], list[str]]:
    """(패키지에 들어갈 것, 빠진 것과 그 까닭). made는 고를 수 있는 결과물이 하나라도 있는지."""
    have, lack = ["영웅 자료표"], []
    for key, c, name, where in (
        ("ult", ult, "궁극기 % 인식", "화면 인식"), ("heroes", heroes, "영웅 기준 이미지", "화면 인식"), ("llm", llm, "해설 모델", "학습"),
    ):
        if c:
            have.append(f"{name} ({c.label})")
        elif made.get(key):
            lack.append(f"{name}: '넣지 않음'으로 골랐습니다. 위 목록에서 고르세요")
        else:
            lack.append(f"{name}: 아직 만들지 않았습니다. '{where}' 화면에서 만드세요")
    if llm:
        (have if llm.mmproj else lack).append("이미지 입력 파일" if llm.mmproj else "이미지 입력 파일: 해설 모델 폴더에 mmproj 파일이 없습니다")
    return have, lack


def notices(ult: Choice | None, heroes: Choice | None, llm: Choice | None) -> tuple[list[str], list[str]]:
    """(발행을 막는 이유, 알아 둘 점)"""
    blocks, warns = [], []
    if ult is None:
        warns.append("궁극기 % 인식이 빠졌습니다. 클라이언트에서 궁극기 상태가 비어 있게 됩니다.")
    if heroes is None:
        warns.append("영웅 기준 이미지가 빠졌습니다. 클라이언트에서 영웅 이름이 비어 있게 됩니다.")
    if llm is None:
        warns.append("해설 모델이 빠졌습니다. 규칙으로 만든 짧은 해설만 나옵니다.")
    else:
        if llm.block:
            blocks.append(llm.block)
        if llm.warn:
            warns.append(llm.warn)
        if llm.mmproj is None and llm.llm.trained is False:
            warns.append("이미지 입력 파일(mmproj)을 찾지 못해 장면을 보지 못합니다.")
    return blocks, warns


def release(
    store: "Store", ult: Choice | None, heroes: Choice | None, llm: Choice | None, *, version: str | None = None, season: str | None = None,
    notes: str = "", progress: Callable[[float, str], None] | None = None, registry: Path | None = None,
) -> Package:
    """고른 것과 지금의 영웅 자료표를 묶어 새 버전으로 발행한다."""
    blocks, _ = notices(ult, heroes, llm)
    if blocks:
        raise ValueError("\n".join(blocks))
    # 패키지는 원본 파일과 하드 링크로 이어질 수 있다. 자료표는 나중에 고칠 수 있으므로 사본을 새로 만들어 넣는다
    table = store.folder / "release" / "heroes.json"
    write_text_atomic(table, store.hero_table().model_dump_json(indent=1))
    files, metrics = {"hero_table": table}, {}
    for role, c in (("ult_reader", ult), ("hero_refs", heroes), ("llm", llm)):
        if c:
            files[role] = c.path
            metrics |= c.metrics
    for role in ALWAYS:
        if part := next(iter(list_parts(role)), None):
            files[role] = part.path
    if llm and llm.mmproj:
        files["mmproj"] = llm.mmproj
    try:
        return publish(
            files, version=version, registry=registry, progress=progress, notes=notes, season=season or None,
            llm=llm.llm if llm else None, metrics=metrics,
        )
    finally:
        table.unlink(missing_ok=True)

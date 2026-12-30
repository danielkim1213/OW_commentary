"""쓸 모델 패키지와 해설 만드는 방법을 고른다."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from owc_core.commentary.prompt import PROMPT_VERSION
from owc_core.heroes import HeroTable, default_table
from owc_core.package import Package, list_packages
from owc_core.paths import base_models_dir
from owc_core.schema import AnalysisResult
from owc_core.skillguess import SkillModel
from owc_core.ultguess import UltModel

from .settings import Settings

RULES = "rules"
METRIC_LABEL = {
    "ult_accuracy": "궁극기 % 정확도", "hero_accuracy": "영웅 정확도", "ult_ready_accuracy": "궁극기 준비 정확도",
    "fact_error_rate": "해설 사실 오류율", "blind_win_rate": "블라인드 비교 승률",
}

COUNT_LABEL = {"ult_samples": "확인한 궁극기 사진 수", "hero_count": "알아보는 영웅 수"}


class Models:
    """등록된 패키지와 지금 쓰는 버전."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.good: list[Package] = []
        self.bad: dict[str, str] = {}
        self._failed: dict[str, str] = {}
        """크기는 맞지만 내용이 달라 이번에 걸러 낸 버전."""
        self.reload()

    def reload(self) -> None:
        good, self.bad = list_packages()
        self.good = [p for p in good if p.version not in self._failed]
        self.bad |= {v: why for v, why in self._failed.items() if any(p.version == v for p in good)}
        if self.settings.model is None and self.good:
            # 처음에는 가장 최근 것을 쓴다. 한 번 고른 뒤에는 말없이 바꾸지 않는다
            self.settings.model = self.good[0].version
            self.settings.save()

    def get(self, version: str | None) -> Package | None:
        return next((p for p in self.good if p.version == version), None)

    @property
    def current(self) -> Package | None:
        return self.get(self.settings.model)

    @property
    def lost(self) -> str | None:
        """골라 두었지만 지금은 쓸 수 없는 버전."""
        return self.settings.model if self.settings.model and self.current is None else None

    @property
    def newer(self) -> Package | None:
        """지금 쓰는 것보다 나중에 발행한 버전."""
        now = self.current
        return self.good[0] if now and self.good[0].manifest.created_at > now.manifest.created_at else None

    def use(self, version: str) -> None:
        if self.get(version) is None:
            raise ValueError(f"쓸 수 없는 버전입니다: {version}")
        s = self.settings
        if s.model and s.model != version:
            s.model_history = [v for v in s.model_history if v not in (version, s.model)] + [s.model]
        s.model = version
        s.save()

    @property
    def previous(self) -> Package | None:
        """되돌릴 수 있는 바로 앞 버전."""
        s = self.settings
        return next((p for v in reversed(s.model_history) if v != s.model and (p := self.get(v))), None)

    def go_back(self) -> Package | None:
        p = self.previous
        if p:
            s = self.settings
            s.model_history = s.model_history[: s.model_history.index(p.version)]
            s.model = p.version
            s.save()
        return p

    def part(self, role: str) -> Path | None:
        """패키지에 든 파일 하나. 지금 고른 모델에 없으면 들어 있는 것 가운데 가장 최근 것을 쓴다."""
        return next((f for p in [self.current, *self.good] if p and (f := p.path(role))), None)

    def reject(self, version: str, why: str) -> None:
        """파일 확인에서 걸린 버전은 다시 고를 수 없게 한다."""
        self._failed[version] = why
        self.reload()

    def _latest(self, role: str, read):
        """어림 모델. 지금 고른 모델에 없으면 들어 있는 것 가운데 가장 최근 것을 쓴다. 이미 한 분석은 바뀌지 않는다."""
        for p in (self.current, *self.good):
            if p and p.path(role):
                try:
                    return read(p)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        return None

    def ult_guess(self) -> UltModel | None:
        return self._latest("ult_guess", Package.ult_guess)

    def skill_guess(self) -> SkillModel | None:
        return self._latest("skill_guess", Package.skill_guess)

    def table(self) -> HeroTable:
        try:
            return self.current.table() if self.current else default_table()
        except (OSError, ValueError):
            return default_table()


PARTS = (("hero_refs", "영웅"), ("ult_reader", "궁극기"), ("llm", "해설 모델"))
"""패키지에 있는지 사용자에게 알려 줄 것들."""


def holds(pkg: Package) -> tuple[list[str], list[str]]:
    """패키지에 (있는 것, 없는 것)."""
    have = [name for role, name in PARTS if pkg.path(role)]
    return have, [name for _role, name in PARTS if name not in have]


def few_heroes(pkg: Package, m: Models) -> str:
    """일부 영웅만 알아보는 패키지면 그 뜻과 할 일. 아니면 빈 글자."""
    n = pkg.manifest.metrics.get("hero_count")
    if n is None or not pkg.path("hero_refs") or n >= len(m.table().heroes):
        return ""
    return f"영웅 {n:.0f}명만 알아봅니다. 다른 영웅은 학습 프로그램에서 초상화를 승인해 새로 발행하기 전까지 이름 없이 나옵니다."


def advice(pkg: Package, m: Models) -> str:
    """빠진 것이 있을 때 무엇을 하면 되는지. 다 있으면 빈 글자."""
    _have, lack = holds(pkg)
    if not lack:
        return ""
    better = next((p for p in m.good if p is not pkg and len(holds(p)[1]) < len(lack) and set(holds(p)[1]) <= set(lack)), None)
    if lack == ["해설 모델"] and not better:
        return "지금은 규칙 해설만 만들 수 있습니다. 학습 프로그램에서 해설 모델로 '학습 전 Qwen3.5-4B'를 골라 새로 발행한 뒤 여기서 골라 주세요."
    first = f"{better.version}에는 더 들어 있습니다. 그 버전을 고르고" if better else f"학습 프로그램에서 {', '.join(lack)}까지 담아 새로 발행한 뒤 여기서 고르고"
    return f"{first} 영상을 다시 분석해 주세요." if lack != ["해설 모델"] else f"{first} 해설을 다시 만들어 주세요."


def match_notice(r: AnalysisResult, m: Models) -> tuple[str, str]:
    """이 경기에 영웅 이름이 없을 때 알릴 말과 권할 일(again, models, 빈 글자)."""
    now = m.current
    if not any(s.hero for f in r.frames for s in f.slots):
        if now and now.path("hero_refs"):
            if r.model_version == now.version:
                return "이 영상에서는 영웅을 알아보지 못했습니다. 영웅 이름이 비어 있습니다.", ""
            return f"영웅을 인식하지 못한 채 분석한 영상입니다. 지금 모델({now.version})로 다시 분석하면 영웅 이름을 읽습니다.", "again"
        if other := next((p for p in m.good if p.path("hero_refs")), None):
            return f"지금 모델로는 영웅을 알 수 없어 이름이 비어 있습니다. 모델 화면에서 {other.version}을 고른 뒤 다시 분석해 주세요.", "models"
        return "영웅을 인식할 자료가 없어 영웅 이름이 비어 있습니다. 학습 프로그램에서 영웅까지 담아 새로 발행하고, 모델 화면에서 고른 뒤 다시 분석해 주세요.", "models"
    return "", ""  # 다른 모델로 분석했다는 안내는 해설 화면이 한다


@dataclass(frozen=True)
class Writer:
    """해설 문장을 만드는 방법 하나."""

    id: str
    label: str
    note: str
    model: Path | None = None
    mmproj: Path | None = None


def writers(pkg: Package | None) -> list[Writer]:
    """고를 수 있는 방법들. 앞에 있는 것일수록 먼저 권한다."""
    out = []
    if pkg and (llm := pkg.path("llm")):
        i = pkg.manifest.llm
        made = f"승인한 자료 {i.examples:,}건으로 학습" if i and i.trained else "학습 전 기본 모델"
        note = f"{i.base} {i.quant} · {made}" if i else made
        if i and i.trained and i.prompt_version != PROMPT_VERSION:
            note += "\n이 프로그램과 입력 방식이 달라 문장이 어색할 수 있습니다. 새로 발행한 패키지를 권합니다."
        out.append(Writer("package", f"패키지의 해설 모델 ({pkg.version})", note, llm, pkg.path("mmproj")))
    rules = Writer(RULES, "규칙 해설만 (모델 없이)", "화면에서 읽은 값으로 바로 만듭니다. 몇 초면 끝나고 문장은 단순합니다.")
    base = [
        Writer(
            f"base:{name}", f"학습 전 기본 모델 ({name})",
            f"{model.stat().st_size / 2**30:.1f}GB · 오버워치를 아직 배우지 않아 엉뚱한 말을 할 수 있습니다.", model, mmproj,
        )
        for name, model, mmproj in _base_models()
    ]
    return [*out, rules, *base]


def _base_models() -> list[tuple[str, Path, Path | None]]:
    """기본 모델 폴더마다 (이름, 모델, 이미지 입력 파일). 모델 파일이 하나로 정해지지 않는 폴더는 뺀다."""
    out = []
    for d in sorted(p for p in base_models_dir().iterdir() if p.is_dir()):
        files = sorted(d.glob("*.gguf"))
        eyes = [f for f in files if f.name.lower().startswith("mmproj")]
        models = [f for f in files if f not in eyes]
        if len(models) == 1:
            out.append((d.name, models[0], eyes[0] if eyes else None))
    return out


def pick_writer(options: list[Writer], wanted: str | None) -> Writer:
    """전에 고른 방법. 이제 없으면 맨 앞의 것."""
    return next((w for w in options if w.id == wanted), options[0])

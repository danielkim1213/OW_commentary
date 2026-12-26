"""비용 문지기. Modal 작업은 모두 여기서 허락을 받아야 시작할 수 있다.

- 시작하기 전에 예상 비용과 최악의 경우(시간 제한 x 가격)를 보여주고 확인을 받는다.
- 지금까지 쓴 돈에 최악의 경우를 더해 상한을 넘으면 거부한다. 무료 크레딧은 빼 주지 않는다.
- 허락은 장부에 남고, 작업을 켤 때마다 한 번씩 쓰고 없어진다. 장부에 없는 허락으로는 아무것도 켤 수 없다.
"""

from __future__ import annotations

import math
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from typing import TYPE_CHECKING, Literal

from owc_core.schema import now_iso, sha256_json
from pydantic import BaseModel, Field, ValidationError, field_validator

from .bases import BASES
from .dataset import DatasetError, find_dataset, outdated, scan

if TYPE_CHECKING:
    from ..store import Store

CAP_CAD = 100.0
"""모두 합쳐 쓸 수 있는 돈. 설정으로는 이보다 낮출 수만 있다."""
MIN_TRIAL, MIN_MAIN = 300, 1000
FX, FX_RANGE = 1.45, (1.25, 2.5)
"""1 USD를 몇 CAD로 셀지. 실제 환율보다 넉넉하게 잡는다."""
TAX, TAX_RANGE = 0.15, (0.0, 0.3)
"""카드 청구액에 붙을 수 있는 세금. 캐나다에서 가장 높은 세율로 잡는다."""
PRICE_DAYS = 45
"""가격표를 확인한 지 이만큼 지나면 다시 확인하기 전에는 시작하지 못한다."""
SETUP_USD = 0.10
"""실행 환경(이미지)을 처음 만들 때의 여유분. Modal 문서에 요금이 적혀 있지 않아 넉넉히 넣는다."""
KIND = "spend"

VRAM = {"T4": 16, "L4": 24, "A10": 24, "L40S": 48, "A100-80GB": 80}


class CostError(RuntimeError):
    """돈이 드는 작업을 시작할 수 없을 때. 메시지는 사용자에게 그대로 보여줘도 된다."""


class Prices(BaseModel):
    """modal.com/pricing에 적힌 1초당 달러 가격."""

    checked_on: str = "2026-12-23"
    """가격을 마지막으로 확인한 날."""
    gpu: dict[str, float] = Field(
        default_factory=lambda: {"T4": 0.000150, "L4": 0.000206, "A10": 0.000275, "L40S": 0.000553, "A100-80GB": 0.000747}
    )
    core: float = 0.0000131
    """물리 코어 하나."""
    gib: float = 0.00000222
    """메모리 1GiB."""

    @property
    def age(self) -> int:
        return (date.today() - date.fromisoformat(self.checked_on)).days

    @field_validator("checked_on")
    @classmethod
    def _day(cls, v: str) -> str:
        date.fromisoformat(v)
        return v

    def usd(self, s: "Stage", seconds: float) -> float:
        if s.gpu and s.gpu not in self.gpu:
            raise CostError(f"가격을 모르는 GPU입니다: {s.gpu}")
        return seconds * ((self.gpu[s.gpu] if s.gpu else 0.0) + s.cores * self.core + s.memory_gib * self.gib)


StageName = Literal["ping", "prepare", "train", "convert"]


class Stage(BaseModel):
    """컨테이너 하나에서 하는 일."""

    name: StageName
    gpu: str | None = None
    cores: float = Field(gt=0, le=16)
    memory_gib: float = Field(gt=0, le=64)
    expected_s: int = Field(gt=0)
    limit_s: int = Field(gt=0, le=24 * 3600)
    """이 단계가 쓸 수 있는 시간을 모두 더한 값. 켜지는 시간과 다시 시도한 시간까지 들어간다."""
    launches: int = Field(1, ge=1, le=3)
    """실패했을 때까지 합쳐 켤 수 있는 횟수."""


class Plan(BaseModel):
    kind: Literal["train", "ping"]
    title: str
    base: str | None = None
    dataset: str | None = None
    stages: list[Stage] = Field(min_length=1)

    def stage(self, name: str) -> Stage:
        return next(s for s in self.stages if s.name == name)


class Quote(BaseModel):
    """시작하기 전에 보여주는 값. 사용자가 본 것과 실제로 시작하는 것이 같은지 digest로 확인한다."""

    plan: Plan
    prices: Prices
    fx: float
    tax: float
    cap_cad: float
    spent_cad: float
    """이미 쓴 돈과, 돌고 있는 작업의 최악의 경우를 더한 값."""
    expected_usd: float
    worst_usd: float
    blocks: list[str] = Field(default_factory=list)
    """시작할 수 없는 이유. 비어 있을 때만 시작할 수 있다."""

    def cad(self, usd: float) -> float:
        return usd * self.fx * (1 + self.tax)

    @property
    def expected_cad(self) -> float:
        return self.cad(self.expected_usd)

    @property
    def worst_cad(self) -> float:
        return self.cad(self.worst_usd)

    @property
    def left_cad(self) -> float:
        """최악의 경우에도 남는 돈."""
        return self.cap_cad - self.spent_cad - self.worst_cad

    @property
    def digest(self) -> str:
        return sha256_json(self.model_dump(mode="json"))


class Launch(BaseModel):
    """컨테이너를 한 번 켠 기록."""

    stage: StageName
    max_s: int
    key: str = Field(default_factory=lambda: secrets.token_hex(8))
    state: Literal["ready", "sent", "running", "closed"] = "ready"
    """ready: 허락만 받음, sent: 켜 달라고 보내는 중, running: 돌고 있음, closed: 꺼진 것을 확인함."""
    at: str = Field(default_factory=now_iso)
    app_id: str | None = None
    call_id: str | None = None
    seconds: float | None = None
    """실제로 쓴 시간. 알 수 없으면 최악의 경우로 센다."""


class Spend(BaseModel):
    """장부 한 줄. 작업 하나에 하나씩 있다."""

    id: str
    title: str
    plan: Plan
    prices: Prices
    fx: float
    tax: float
    expected_usd: float
    worst_usd: float
    state: Literal["open", "closed"] = "open"
    launches: list[Launch] = Field(default_factory=list)
    actual_usd: float | None = None
    by_hand: bool = False
    """사용자가 Modal 화면의 금액으로 고쳤는가."""
    approved_at: str = Field(default_factory=now_iso)
    closed_at: str | None = None

    @property
    def usd(self) -> float:
        """상한을 계산할 때 쓰는 값. 끝나지 않은 작업은 최악의 경우로 센다."""
        return self.worst_usd if self.actual_usd is None else self.actual_usd

    @property
    def cad(self) -> float:
        return self.usd * self.fx * (1 + self.tax)

    def measured(self) -> float:
        sent = [x for x in self.launches if x.state != "ready"]
        if not sent:
            return 0.0
        return SETUP_USD * (self.plan.kind == "train") + sum(
            self.prices.usd(self.plan.stage(x.stage), x.max_s if x.seconds is None else x.seconds) for x in sent
        )


def _check_prices(p: Prices) -> None:
    """0을 하나 더 적는 실수로 문지기가 무력해지지 않게, 처음 값의 절반보다 낮은 가격은 받지 않는다."""
    d = Prices()
    pairs = [*((k, p.gpu.get(k, 0), v) for k, v in d.gpu.items()), ("CPU", p.core, d.core), ("메모리", p.gib, d.gib)]
    for name, new, old in pairs:
        if not math.isfinite(new) or new < old / 2:
            raise CostError(f"{name} 가격이 너무 낮습니다. modal.com/pricing의 값을 다시 확인해 주세요.")


def need_more(have: int, want: int) -> int:
    return max(want - have, 0)


class Gate:
    """장부를 지키는 문지기. 돈이 드는 작업을 허락할 수 있는 유일한 곳이다."""

    def __init__(self, store: "Store"):
        self.store = store

    # ------------------------------------------------------------ 설정

    @property
    def prices(self) -> Prices:
        """설정 파일이 잘못 고쳐져 값이 터무니없으면 처음 값을 쓴다."""
        try:
            p = Prices.model_validate(self.store.setting("cost_prices") or {})
            _check_prices(p)
        except (ValidationError, CostError):
            return Prices()
        return p

    def set_prices(self, p: Prices) -> None:
        _check_prices(p)
        self.store.set_setting("cost_prices", p.model_dump(mode="json"))

    def confirm_prices(self) -> None:
        """사용자가 지금 가격이 맞다고 확인했다."""
        self.set_prices(self.prices.model_copy(update={"checked_on": date.today().isoformat()}))

    def _number(self, key: str, default: float, low: float, high: float) -> float:
        v = self.store.setting(key, default)
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and low <= v <= high
        return float(v) if ok else default

    @property
    def fx(self) -> float:
        return self._number("cost_fx", FX, *FX_RANGE)

    @property
    def tax(self) -> float:
        return self._number("cost_tax", TAX, *TAX_RANGE)

    @property
    def cap(self) -> float:
        return min(self._number("cost_cap_cad", CAP_CAD, 0.0, CAP_CAD), CAP_CAD)

    def set_fx(self, v: float) -> None:
        if not FX_RANGE[0] <= v <= FX_RANGE[1]:
            raise CostError(f"환율은 {FX_RANGE[0]}~{FX_RANGE[1]} 사이로 적어 주세요 (1 USD = ? CAD).")
        self.store.set_setting("cost_fx", float(v))

    def set_cap(self, v: float) -> None:
        if not 0 <= v <= CAP_CAD:
            raise CostError(f"상한은 CAD {CAP_CAD:.0f}보다 크게 정할 수 없습니다.")
        self.store.set_setting("cost_cap_cad", float(v))

    # ------------------------------------------------------------ 장부

    def ledger(self) -> list[Spend]:
        """최근 것부터."""
        return sorted(self.store.docs.all(KIND, Spend), key=lambda s: (s.approved_at, s.id), reverse=True)

    def entry(self, id: str) -> Spend:
        s = self.store.docs.get(KIND, id, Spend)
        if s is None:
            raise CostError(f"장부에 없는 작업입니다: {id}")
        return s

    def spent_cad(self) -> float:
        return sum(s.cad for s in self.ledger())

    def _save(self, s: Spend) -> Spend:
        self.store.docs.put(KIND, s.id, s)
        return s

    @contextmanager
    def _alone(self) -> Iterator[None]:
        """장부를 읽고 고치는 동안 다른 스레드나 두 번째로 켠 프로그램이 끼어들지 못하게 한다. 프로그램이 죽으면 저절로 풀린다."""
        db = sqlite3.connect(self.store.folder / "spend.lock", timeout=30, isolation_level=None)
        try:
            db.execute("BEGIN EXCLUSIVE")
            yield
        finally:
            db.close()

    # ------------------------------------------------------------ 허락

    def quote(self, plan: Plan) -> Quote:
        q = self.price(plan)
        q.blocks = [*self._data_blocks(plan), *self._money_blocks(q)]
        return q

    def price(self, plan: Plan) -> Quote:
        """비용만 계산한다. 시작해도 되는지는 보지 않으므로 이것으로는 허락을 받을 수 없다."""
        p, fx, tax = self.prices, self.fx, self.tax
        extra = SETUP_USD if plan.kind == "train" else 0.0
        return Quote(
            plan=plan, prices=p, fx=fx, tax=tax, cap_cad=self.cap, spent_cad=self.spent_cad(),
            expected_usd=extra + sum(p.usd(s, s.expected_s) for s in plan.stages),
            worst_usd=extra + sum(p.usd(s, s.limit_s) for s in plan.stages),
        )

    def _data_blocks(self, plan: Plan) -> list[str]:
        # 이름만 연결 확인이고 실제로는 큰 작업인 계획이 문장 수 확인을 피해 가지 못하게, 내용으로 가린다
        if plan.stages == ping_plan().stages:
            return []
        out, now = [], scan(self.store)
        if more := need_more(now.counts.approved, MIN_MAIN):
            out.append(f"승인된 문장이 {MIN_MAIN:,}건 있어야 합니다. {more:,}건이 더 필요합니다.")
        try:
            d = find_dataset(plan.dataset or "")
        except DatasetError as e:
            return [*out, str(e)]
        if not out and len(d.samples) < MIN_MAIN:
            out.append(f"이 자료에는 문장이 {len(d.samples):,}건뿐입니다. 자료를 다시 내보내 주세요.")
        if why := outdated(d, self.store, now):
            out.append(why)
        return out

    def _money_blocks(self, q: Quote) -> list[str]:
        out = []
        if q.prices.age > PRICE_DAYS or q.prices.age < -1:
            out.append(f"가격표를 확인한 지 {q.prices.age}일이 지났습니다. 지출 장부에서 지금 가격이 맞는지 먼저 확인해 주세요.")
        if busy := next((s for s in self.ledger() if s.state == "open"), None):
            out.append(f"아직 끝나지 않은 작업이 있습니다: {busy.title}")
        if q.left_cad < 0:
            out.append(
                f"상한을 넘을 수 있어 시작할 수 없습니다. 지금까지 CAD {q.spent_cad:.2f}에 이 작업의 최악의 경우 CAD {q.worst_cad:.2f}를 "
                f"더하면 상한 CAD {q.cap_cad:.2f}를 넘습니다."
            )
        return out

    def approve(self, seen: Quote, id: str) -> Spend:
        """사용자가 확인 창에서 시작을 눌렀을 때만 부른다. 그사이 가격, 지출, 자료가 달라졌으면 거부한다."""
        with self._alone():
            now = self.quote(seen.plan)
            if now.blocks:
                raise CostError("\n".join(now.blocks))
            if now.digest != seen.digest:
                raise CostError("확인하는 동안 비용이나 자료가 바뀌었습니다. 다시 확인해 주세요.")
            if self.store.docs.get(KIND, id, Spend) is not None:
                raise CostError("이미 허락한 작업입니다.")
            return self._save(Spend(
                id=id, title=now.plan.title, plan=now.plan, prices=now.prices, fx=now.fx, tax=now.tax,
                expected_usd=now.expected_usd, worst_usd=now.worst_usd,
            ))

    def launch(self, id: str, stage: str) -> Launch:
        """컨테이너를 한 번 켜도 되는지 확인하고 장부에 적는다. 횟수나 시간을 다 썼으면 거부한다."""
        with self._alone():
            s = self.entry(id)
            if s.state != "open":
                raise CostError("이미 끝난 작업입니다. 새로 시작해 주세요.")
            if (datetime.now().astimezone() - datetime.fromisoformat(s.approved_at)).days >= 7:
                raise CostError("허락한 지 일주일이 지났습니다. 이 작업을 끝내고 새로 시작해 주세요.")
            if any(x.state != "closed" for e in self.ledger() for x in e.launches):
                raise CostError("아직 꺼진 것을 확인하지 못한 컨테이너가 있습니다.")
            if self.spent_cad() > self.cap:
                raise CostError(f"지출이 상한 CAD {self.cap:.2f}를 넘어 더 켤 수 없습니다.")
            plan = s.plan.stage(stage)
            mine = [x for x in s.launches if x.stage == stage]
            if len(mine) >= plan.launches:
                raise CostError(f"정해진 횟수({plan.launches}번)만큼 시도했습니다.")
            left = plan.limit_s - math.ceil(sum(x.max_s if x.seconds is None else x.seconds for x in mine))
            if left < min(120, plan.limit_s):
                raise CostError("이 단계에 정해 둔 시간을 다 썼습니다.")
            x = Launch(stage=plan.name, max_s=left)
            s.launches.append(x)
            self._save(s)
            return x

    def redeem(self, id: str, key: str) -> tuple[Stage, Launch]:
        """작업을 보내기 직전에 허락을 쓴다. 한 번 쓴 허락이나 장부에 없는 허락은 거부한다."""
        with self._alone():
            s = self.entry(id)
            x = next((x for x in s.launches if x.key == key), None)
            if s.state != "open" or x is None or x.state != "ready":
                raise CostError("허락받지 않은 작업은 시작할 수 없습니다.")
            x.state, x.at = "sent", now_iso()
            self._save(s)
            return s.plan.stage(x.stage), x

    def update(self, id: str, key: str, **changes) -> Launch:
        """app_id, call_id처럼 켠 뒤에 알게 된 것을 적는다."""
        with self._alone():
            s = self.entry(id)
            x = next(x for x in s.launches if x.key == key)
            for k, v in changes.items():
                setattr(x, k, v)
            self._save(s)
            return x

    def close_launch(self, id: str, key: str, seconds: float | None) -> None:
        """컨테이너가 꺼진 것을 확인한 뒤에 부른다. seconds를 모르면 None."""
        self.update(id, key, state="closed", seconds=seconds)

    def finish(self, id: str) -> Spend:
        """작업을 장부에서 닫고 실제 비용을 적는다. 꺼지지 않은 컨테이너가 있으면 닫지 않는다."""
        with self._alone():
            s = self.entry(id)
            if s.state == "closed":
                return s
            if any(x.state in ("sent", "running") for x in s.launches):
                raise CostError("컨테이너가 꺼진 것을 확인하기 전에는 장부를 닫을 수 없습니다.")
            s.launches = [x for x in s.launches if x.state != "ready"]  # 허락만 받고 보내지 않은 것은 없던 일로 한다
            s.state, s.closed_at, s.actual_usd = "closed", now_iso(), round(s.measured(), 6)
            return self._save(s)

    def correct(self, id: str, usd: float) -> Spend:
        """끝난 작업의 금액을 Modal 화면에 나온 값(크레딧을 빼기 전)으로 고친다."""
        with self._alone():
            s = self.entry(id)
            if s.state != "closed":
                raise CostError("끝난 작업의 금액만 고칠 수 있습니다.")
            if not (math.isfinite(usd) and usd >= 0):
                raise CostError("금액을 다시 확인해 주세요.")
            s.actual_usd, s.by_hand = float(usd), True
            return self._save(s)


# ---------------------------------------------------------------- 계획 세우기

SECONDS: dict[tuple[str, str], float] = {
    ("4b", "L4"): 5.5, ("4b", "A10"): 3.6, ("4b", "L40S"): 1.7, ("4b", "A100-80GB"): 1.3,
    ("2b", "T4"): 6.0, ("2b", "L4"): 2.8, ("2b", "A10"): 1.9, ("2b", "L40S"): 1.0, ("2b", "A100-80GB"): 0.9,
}
"""문장 하나를 한 번 학습하는 데 걸리는 시간(초). 장면 3장(약 1,900토큰) 기준으로 계산한 추정이고, 한 번 돌린 뒤에는 잰 값을 쓴다."""
START_S = 600
"""컨테이너가 켜지고 모델을 읽을 때까지 기다려 줄 시간."""
EPOCHS = 3


def gpus_for(base: str) -> list[str]:
    return [g for g in VRAM if (base, g) in SECONDS and VRAM[g] >= BASES[base].vram_gb * 1.3]


def train_plan(base: str, dataset: str, train: int, val: int, gpu: str, *, limit_s: int | None = None, speed: float | None = None) -> Plan:
    """본 학습의 단계와 시간. limit_s는 GPU 단계의 시간 제한이고, 주지 않으면 예상의 1.6배로 넉넉히 잡는다."""
    per = speed or SECONDS[(base, gpu)]
    expected = math.ceil(240 + per * (train * EPOCHS + val * 0.35 * (2 * EPOCHS + 1)))
    limit = limit_s or min(math.ceil((expected * 1.6 + START_S) / 600) * 600, 24 * 3600)
    return Plan(
        kind="train", title=f"{BASES[base].name} 본 학습 ({gpu})", base=base, dataset=dataset,
        stages=[
            Stage(name="prepare", cores=4, memory_gib=16, expected_s=300, limit_s=1800, launches=2),
            Stage(name="train", gpu=gpu, cores=2, memory_gib=24, expected_s=min(expected, limit), limit_s=limit, launches=2),
            Stage(name="convert", cores=8, memory_gib=32, expected_s=600, limit_s=2400, launches=2),
        ],
    )


def ping_plan() -> Plan:
    """GPU 없이 가장 작은 컨테이너를 잠깐 켜 보는 연결 확인."""
    return Plan(kind="ping", title="Modal 연결 확인", stages=[Stage(name="ping", cores=0.125, memory_gib=0.125, expected_s=20, limit_s=180)])

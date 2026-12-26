"""두 모델을 이름을 가리고 비교한다.

검증용 상황마다 두 모델이 쓴 문장을 왼쪽과 오른쪽에 무작위로 놓는다. 다 고르기 전에는 어느 쪽이 어느 모델인지,
어느 쪽이 빨랐는지 화면에 내주지 않는다. 비교 문장은 평가에만 쓰고 학습 자료로는 쓰지 않는다.
"""

from __future__ import annotations

import base64
import json
import math
import random
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from owc_core.analyze import Cancelled, Progress
from owc_core.commentary.factcheck import check
from owc_core.commentary.prompt import clean_reply, messages
from owc_core.commentary.server import LlamaServer
from owc_core.heroes import HeroTable
from owc_core.schema import CommentaryKind, Situation, now_iso
from pydantic import BaseModel, Field

from .dataset import Dataset, find_dataset

if TYPE_CHECKING:
    from ..store import Store
    from .release import Choice

KIND = "compare"
Pick = Literal["left", "right", "same", "bad"]
ENOUGH = 30
"""이보다 적게 고르면 우연일 수 있다고 알린다."""


class CompareError(RuntimeError):
    """비교를 만들거나 열 수 없을 때."""


class Case(BaseModel):
    """검증용 상황 하나."""

    id: str
    kind: CommentaryKind
    situation: Situation
    images: list[str] = Field(default_factory=list)
    """자료 폴더 안의 그림 파일 이름."""


class Side(BaseModel):
    label: str
    path: str
    mmproj: str | None = None


class Pair(BaseModel):
    """상황 하나에 두 모델이 쓴 문장. a와 b는 모델이고, 왼쪽에 놓을 모델은 left_is에 있다."""

    case: Case
    a: str
    b: str
    issues_a: list[str] = Field(default_factory=list)
    issues_b: list[str] = Field(default_factory=list)
    seconds_a: float
    seconds_b: float
    left_is: Literal["a", "b"]
    pick: Pick | None = None

    @property
    def left(self) -> str:
        return self.a if self.left_is == "a" else self.b

    @property
    def right(self) -> str:
        return self.b if self.left_is == "a" else self.a

    @property
    def winner(self) -> str | None:
        if self.pick in ("left", "right"):
            return self.left_is if self.pick == "left" else ("b" if self.left_is == "a" else "a")
        return None


class Comparison(BaseModel):
    id: str
    created_at: str = Field(default_factory=now_iso)
    dataset: str
    a: Side
    b: Side
    pairs: list[Pair]

    @property
    def left(self) -> int:
        """아직 고르지 않은 수."""
        return sum(p.pick is None for p in self.pairs)

    @property
    def done(self) -> bool:
        return self.left == 0


class Score(BaseModel):
    """비교 결과. a가 b를 이긴 비율과 95% 신뢰 구간."""

    wins_a: int
    wins_b: int
    same: int
    bad: int
    rate: float | None
    """비슷함과 둘 다 별로를 빼고 a가 이긴 비율."""
    low: float
    high: float
    error_a: float
    """사실 검사에 걸린 문장의 비율."""
    error_b: float
    seconds_a: float
    seconds_b: float

    @property
    def verdict(self) -> str:
        n = self.wins_a + self.wins_b
        if n < ENOUGH:
            return f"승부가 난 것이 {n}건뿐이라 아직 우연일 수 있습니다. {ENOUGH}건은 넘어야 믿을 만합니다."
        if self.low > 0.5:
            return "첫 번째 모델이 더 낫다고 볼 수 있습니다."
        if self.high < 0.5:
            return "두 번째 모델이 더 낫다고 볼 수 있습니다."
        return "차이가 뚜렷하지 않습니다."


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """이긴 비율의 95% 신뢰 구간. 건수가 적거나 한쪽이 다 이겨도 믿을 만한 방식이다."""
    if n == 0:
        return 0.0, 1.0
    p, z2 = wins / n, z * z
    mid, half = p + z2 / (2 * n), z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max((mid - half) / (1 + z2 / n), 0.0), min((mid + half) / (1 + z2 / n), 1.0)


def score(c: Comparison) -> Score:
    """모두 고른 뒤에만 볼 수 있다."""
    if not c.done:
        raise CompareError(f"아직 고르지 않은 것이 {c.left}건 있습니다.")
    n = max(len(c.pairs), 1)
    wa, wb = (sum(p.winner == k for p in c.pairs) for k in "ab")
    low, high = wilson(wa, wa + wb)
    return Score(
        wins_a=wa, wins_b=wb, same=sum(p.pick == "same" for p in c.pairs), bad=sum(p.pick == "bad" for p in c.pairs),
        rate=wa / (wa + wb) if wa + wb else None, low=low, high=high, error_a=sum(bool(p.issues_a) for p in c.pairs) / n,
        error_b=sum(bool(p.issues_b) for p in c.pairs) / n, seconds_a=sum(p.seconds_a for p in c.pairs) / n,
        seconds_b=sum(p.seconds_b for p in c.pairs) / n,
    )


# ---------------------------------------------------------------- 문장 만들기


def situations(d: Dataset) -> list[Case]:
    """검증용 문장의 상황과 장면. 학습에 쓰지 않은 것들이다."""
    raw = json.loads((d.folder / "situations.json").read_text(encoding="utf-8"))
    pics = {}
    for r in d.rows("val"):
        parts = [p for m in r["messages"] if isinstance(m["content"], list) for p in m["content"]]
        pics[r["id"]] = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
    return [
        Case(id=k, kind=v["kind"], images=pics.get(k, []), situation=Situation.model_validate({x: y for x, y in v.items() if x != "kind"}))
        for k, v in raw.items()
    ]


class Writer:
    """모델 하나를 켜 두고 상황마다 문장을 쓴다. 실행할 때와 같은 글과 장면을 넣는다."""

    def __init__(self, d: Dataset, table: HeroTable, server: Callable | None = None):
        self.d, self.table, self._make, self._s = d, table, server or LlamaServer, None

    def load(self, model: Path, mmproj: Path | None, cancel: threading.Event | None = None) -> None:
        self.close()
        self._s, self._eyes = self._make(model, mmproj), mmproj is not None
        self._s.start(cancel=cancel)

    def write(self, c: Case) -> tuple[str, list[str]]:
        """첫 답을 그대로 쓴다. 실제 해설처럼 틀린 답을 다시 쓰게 하면 모델의 실력이 가려진다."""
        uris = [self._uri(n) for n in c.images] if self._eyes else []
        text = clean_reply(self._s.chat(messages(c.situation, c.kind, self.table, uris or None), max_tokens=160, temperature=0.2))
        return text, check(text, c.situation, self.table)

    def _uri(self, name: str) -> str:
        return "data:image/jpeg;base64," + base64.b64encode((self.d.folder / name).read_bytes()).decode()

    def close(self) -> None:
        if self._s is not None:
            self._s.stop()
            self._s = None

    def __enter__(self) -> "Writer":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def build(
    store: "Store", d: Dataset, a: "Choice", b: "Choice", count: int = 40, *, progress: Progress | None = None,
    cancel: threading.Event | None = None, server: Callable | None = None, seed: int | None = None,
) -> Comparison:
    """두 모델로 문장을 만들어 비교 묶음을 저장한다. 모델은 하나씩 켠다."""
    if a.path == b.path:
        raise CompareError("서로 다른 모델을 골라 주세요.")
    for c in (a, b):
        if c.block:
            raise CompareError(f"{c.label}: {c.block}")
    rng = random.Random(secrets.randbits(64) if seed is None else seed)
    cases = situations(d)
    if not cases:
        raise CompareError("검증용 상황이 없습니다. 학습 자료를 다시 내보내 주세요.")
    rng.shuffle(cases)
    cases, say = cases[:count], progress or (lambda *_: None)
    got: list[list[tuple[str, list[str], float]]] = []
    with Writer(d, store.hero_table(), server) as w:
        for k, c in enumerate((a, b)):
            say(k / 2, f"{k + 1}번째 모델을 켜는 중")
            w.load(c.path, c.mmproj, cancel)
            w.write(cases[0])  # 처음 한 번은 준비하느라 느리므로 시간을 재지 않는다
            rows = []
            for n, s in enumerate(cases):
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                say((k + n / len(cases)) / 2, f"{k + 1}번째 모델이 쓰는 중 ({n + 1}/{len(cases)})")
                t0 = time.monotonic()
                text, issues = w.write(s)
                rows.append((text, issues, time.monotonic() - t0))
            got.append(rows)
    pairs = [
        Pair(
            case=s, a=x[0], b=y[0], issues_a=x[1], issues_b=y[1], seconds_a=x[2], seconds_b=y[2], left_is=rng.choice("ab"),
            pick="same" if x[0] == y[0] else None,  # 똑같은 문장은 물어볼 필요가 없다
        )
        for s, x, y in zip(cases, *got)
    ]
    c = Comparison(
        id=now_iso()[:19].replace(":", "").replace("T", "-"), dataset=d.id, pairs=pairs,
        **{k: Side(label=x.label, path=str(x.path), mmproj=str(x.mmproj) if x.mmproj else None) for k, x in (("a", a), ("b", b))},
    )
    save(store, c)
    return c


def save(store: "Store", c: Comparison) -> None:
    store.docs.put(KIND, c.id, c)


def list_all(store: "Store") -> list[Comparison]:
    """최근 것부터."""
    return sorted(store.docs.all(KIND, Comparison), key=lambda c: (c.created_at, c.id), reverse=True)


def picture(c: Comparison, name: str) -> Path | None:
    """장면 그림의 자리. 자료를 지웠으면 None."""
    try:
        p = find_dataset(c.dataset).folder / name
    except RuntimeError:
        return None
    return p if p.is_file() else None

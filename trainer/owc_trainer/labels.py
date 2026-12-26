"""사람이 승인한 화면 인식 라벨. 궁극기 칸 그림과 영웅 초상화를 다룬다.

승인은 "이 그림의 정답은 이것"이라는 기록이다. 그래서 그림과 정답을 묶어 해시로 남긴다. 나중에 둘 중 하나라도
바뀌면 해시가 달라져 승인이 풀린다. 학습에 쓸 자료를 꺼내는 길은 ult_samples와 hero_refs 둘뿐이고, 둘 다 _approved를 거친다.
"""

from __future__ import annotations

import hashlib
import shutil
import threading
from collections import defaultdict
from collections.abc import Iterable, Iterator
from typing import Any, ClassVar, Self, TypeVar

import cv2
import numpy as np
from owc_core.analyze import Progress
from owc_core.hud.portrait import SURE, HeroMatcher, describe
from owc_core.package import NAMES
from owc_core.schema import SLOTS, Approval, ReviewStatus, now_iso, sha256_json
from pydantic import BaseModel, Field

from . import parts
from .contract import UltSample, UltState
from .store import Store

LOOKS = 3
"""영웅마다 기준으로 남기는 그림 수. 죽어서 흐려진 모양은 portrait.describe가 알아보므로 많이 남길 필요가 없다."""
KEEP_REFS = 5
WORSE = 0.1
"""그린 그림 정확도가 쓰던 인식기보다 이만큼 넘게 낮으면 학습이 잘못된 것으로 보고 새 인식기를 버린다."""

Reading = tuple[UltState, int | None]
"""궁극기 칸의 값. 예: ("number", 88), ("ready", None), ("active", None), ("unreadable", None)"""


class Label(BaseModel):
    """그림 한 장. 정답은 사람이 승인할 때만 채워지고, 승인이 풀리면 비워진다."""

    KIND: ClassVar[str]
    SHAPE: ClassVar[tuple[int, int, int]]

    id: str
    video: str
    t: float = Field(ge=0)
    slot: int = Field(ge=0, lt=SLOTS)
    approval: Approval = Field(default_factory=Approval)

    def answer(self) -> Any:
        """정답. 없거나 말이 안 되는 값이면 None."""
        raise NotImplementedError

    def content_hash(self, image: bytes) -> str:
        """영상 id도 넣는다. 학습용과 시험용을 영상으로 나누므로 이것이 바뀌면 시험 점수를 믿을 수 없다."""
        return sha256_json({"kind": self.KIND, "video": self.video, "image": hashlib.sha256(image).hexdigest(), "answer": self.answer()})

    def _decide(self, image: bytes, **answer: Any) -> Self:
        x = type(self).model_validate(self.model_dump() | answer | {"approval": {}})
        if x.answer() is None:
            raise ValueError("정답이 비어 있거나 잘못돼 승인할 수 없습니다")
        if unpack(image).shape != self.SHAPE:
            raise ValueError("그림의 크기가 규격과 달라 승인할 수 없습니다")
        x.approval = Approval(status=ReviewStatus.APPROVED, content_hash=x.content_hash(image), decided_at=now_iso())
        return x

    def reopen(self, status: ReviewStatus = ReviewStatus.PENDING) -> Self:
        """승인을 풀거나 버린다. 정답도 함께 지운다."""
        if status is ReviewStatus.APPROVED:
            raise ValueError("승인은 approve로만 할 수 있습니다")
        return self.model_copy(update=self._blank() | {"approval": Approval(status=status, decided_at=now_iso())})

    def _blank(self) -> dict[str, None]:
        raise NotImplementedError

    @property
    def status(self) -> ReviewStatus:
        return self.approval.status

    def trainable(self, image: bytes | None) -> bool:
        """승인됐고, 승인한 뒤 그림과 정답이 바뀌지 않았을 때만 참."""
        a = self.approval
        if image is None or a.status is not ReviewStatus.APPROVED or self.answer() is None:
            return False
        return a.content_hash == self.content_hash(image)


class UltLabel(Label):
    KIND = "ult_label"
    SHAPE = (76, 96, 3)

    state: UltState | None = None
    value: int | None = None
    guess: Reading | None = None
    """인식기가 읽은 값. 사람에게 보여주기만 하고 학습에는 쓰지 않는다."""
    conf: float = 0.0
    reader: str = ""
    """guess를 읽은 인식기의 번호. 새 인식기가 나오면 다시 읽는다."""

    def answer(self) -> list | None:
        good = 0 <= self.value <= 99 if self.state == "number" and self.value is not None else self.state in ("ready", "active", "unreadable")
        return [self.state, self.value] if good and (self.state == "number") == (self.value is not None) else None

    @property
    def reading(self) -> Reading | None:
        return (self.state, self.value) if self.state else None

    def approve(self, image: bytes, reading: Reading, note: str | None = None) -> Self:
        x = self._decide(image, state=reading[0], value=reading[1])
        x.approval.note = note
        return x

    def _blank(self) -> dict[str, None]:
        return {"state": None, "value": None}


class HeroLabel(Label):
    KIND = "hero_label"
    SHAPE = (76, 116, 3)

    hero: str | None = None
    group: str = ""
    """비슷한 초상화끼리 묶은 번호."""

    def answer(self) -> str | None:
        return self.hero or None

    def approve(self, image: bytes, hero: str) -> Self:
        return self._decide(image, hero=hero)

    def _blank(self) -> dict[str, None]:
        return {"hero": None}


L = TypeVar("L", bound=Label)

saving = threading.RLock()
"""라벨을 읽고 고쳐 쓰는 동안 다른 스레드가 끼어들지 못하게 한다. 뒤에서 다시 읽는 사이에 한 승인을 지키려는 것이다."""


def pack(crop: np.ndarray) -> bytes:
    """화소가 하나도 바뀌지 않는 형식으로 저장한다."""
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        raise ValueError("그림을 저장할 수 없습니다")
    return buf.tobytes()


def unpack(image: bytes) -> np.ndarray:
    out = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    if out is None:
        raise ValueError("그림이 깨져 있습니다")
    return out


def load(store: Store, cls: type[L]) -> list[L]:
    return store.docs.all(cls.KIND, cls)


def save(store: Store, items: Iterable[Label]) -> None:
    """그림은 그대로 두고 라벨만 저장한다. 하나라도 실패하면 모두 되돌린다."""
    rows = [(x.id, x, x.video, None) for x in items]
    if rows:
        with saving:
            store.docs.put_many(type(rows[0][1]).KIND, rows)


def release_changed(store: Store, cls: type[Label]) -> int:
    """승인한 뒤에 그림이나 정답이 바뀐 라벨을 찾아 검수 전으로 되돌린다."""
    with saving:
        bad = [x.reopen() for x in load(store, cls) if x.status is ReviewStatus.APPROVED and not x.trainable(store.docs.blob(cls.KIND, x.id))]
        save(store, bad)
    return len(bad)


# ---------------------------------------------------------------- 학습에 쓸 자료 꺼내기


def _approved(store: Store, cls: type[L]) -> Iterator[tuple[L, np.ndarray]]:
    """승인됐고 해시가 맞는 라벨과 그 그림. 저장된 그림을 그때그때 다시 읽어 확인한다."""
    for x in load(store, cls):
        if x.status is ReviewStatus.APPROVED:
            image = store.docs.blob(cls.KIND, x.id)
            if x.trainable(image):
                yield x, unpack(image)


def ult_samples(store: Store) -> list[UltSample]:
    return [UltSample(crop=c, state=x.state, value=x.value, video=x.video) for x, c in _approved(store, UltLabel)]


def hero_refs(store: Store) -> HeroMatcher:
    """영웅마다 서로 가장 다른 그림 몇 장만 남긴 기준 이미지."""
    crops: dict[str, list[np.ndarray]] = defaultdict(list)
    for x, c in _approved(store, HeroLabel):
        crops[x.hero].append(c)
    m = HeroMatcher()
    for hero in sorted(crops):
        for i in different(np.stack([describe(c) for c in crops[hero]]), LOOKS):
            m.add(hero, crops[hero][i])
    return m


def hero_accuracy(store: Store, m: HeroMatcher) -> float:
    """승인한 초상화를 기준 이미지로 다시 맞혀 본 비율."""
    got = [m.match(describe(c))[0] == x.hero for x, c in _approved(store, HeroLabel)]
    return sum(got) / len(got) if got else 0.0


def look_alikes(m: HeroMatcher) -> list[tuple[str, str]]:
    """서로 다른 영웅인데 같은 그림으로 보이는 짝. 둘 중 하나는 잘못 골랐을 가능성이 크고, 그대로 두면 둘 다 못 알아본다.

    닮은 것만으로는 알리지 않는다. 자리야와 브리기테는 바르게 골라도 0.60까지 비슷하다."""
    if not m.keys:
        return []
    d = np.stack([describe(c) for c in m.crops])
    i, j = np.nonzero(np.triu(d @ d.T, 1) >= SURE)
    return sorted({tuple(sorted((m.keys[a], m.keys[b]))) for a, b in zip(i, j) if m.keys[a] != m.keys[b]})


def different(desc: np.ndarray, k: int, have: np.ndarray | None = None) -> list[int]:
    """서로 가장 다른 것부터 k개의 자리. have가 있으면 그것들과도 다른 것을 고른다."""
    if have is not None and len(have):
        near, out = (desc @ have.T).max(axis=1), []
    else:
        first = int(np.argmax(desc @ desc.mean(axis=0)))
        near, out = desc @ desc[first], [first]
    while len(out) < min(k, len(desc)):
        left = np.setdiff1d(np.arange(len(desc)), out)
        i = int(left[np.argmin(near[left])])
        out.append(i)
        near = np.maximum(near, desc @ desc[i])
    return out[:k]


def save_refs(store: Store) -> parts.Part | None:
    """승인한 초상화로 기준 이미지를 만들어 보관함에 넣는다. 가장 최근 것과 똑같으면 만들지 않는다."""
    m = hero_refs(store)
    if not m.keys:
        return None
    old = parts.list_parts("hero_refs")
    if old and _same(m, old[0]):
        return None
    folder = parts.new_folder("hero_refs")
    m.save(folder / NAMES["hero_refs"])
    n = len(set(m.keys))
    metrics = {"hero_accuracy": round(hero_accuracy(store, m), 4), "hero_count": n}
    p = parts.record("hero_refs", folder, metrics=metrics, note=f"영웅 {n}명, 그림 {len(m.keys)}장")
    # 고를 때마다 새로 생기므로 최근 것만 남긴다. 승인 기록이 있어 언제든 다시 만들 수 있다
    for x in old[KEEP_REFS - 1 :]:
        parts.remove(x)
    return p


def _same(m: HeroMatcher, part: parts.Part) -> bool:
    try:
        old = HeroMatcher.load(part.path)
    except Exception:  # noqa: BLE001 - 깨진 파일이면 새로 만든다
        return False
    return old.keys == m.keys and all(np.array_equal(a, b) for a, b in zip(old.crops, m.crops))


def train(store: Store, say: Progress, cancel: threading.Event) -> tuple[parts.Part, list[str]]:
    """승인한 라벨로 궁극기 인식기를 학습해 보관함에 넣는다."""
    from .ult import train_ult

    folder = parts.new_folder("ult_reader")
    try:
        got = train_ult(ult_samples(store), folder, progress=say, cancel=cancel, base=parts.parts_dir() / "ult_base")
        want = folder / NAMES["ult_reader"]
        if got.onnx != want:
            got.onnx.replace(want)
        notes = [got.notes] if isinstance(got.notes, str) else list(got.notes)
        metrics = {k: float(x) for k, x in got.metrics.items()} | {"ult_samples": float(got.samples)}
        old = next(iter(parts.list_parts("ult_reader")), None)
        was, now = (old.metrics if old else {}).get("ult_synthetic"), metrics.get("ult_synthetic")
        if was is not None and now is not None and not now >= was - WORSE:
            raise RuntimeError(f"새 인식기가 쓰던 것보다 훨씬 못 읽어(그린 그림 {was:.0%} → {now:.0%}) 버렸습니다. 쓰던 인식기는 그대로입니다.")
        return parts.record("ult_reader", folder, metrics=metrics, note="\n".join(notes)), notes
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise

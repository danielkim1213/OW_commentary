"""승인한 문장을 학습 자료로 내보낸다.

datasets/<번호>/ 폴더 하나가 자료 하나다. 글은 실행할 때와 같은 prompt 코드로, 장면은 실행할 때와 같은 engine.Scenes로 만든다.
하나라도 승인되지 않았거나 승인 뒤 바뀌었으면 아무것도 만들지 않는다.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import threading
from collections import Counter
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from owc_core.analyze import Cancelled, Progress
from owc_core.commentary.engine import IMAGE, Scenes
from owc_core.commentary.prompt import PROMPT_VERSION, training_messages
from owc_core.covers import find_covers
from owc_core.package import sha256_file
from owc_core.paths import sub
from owc_core.schema import (
    CommentaryKind, ReviewStatus, Situation, TrainingExample, now_iso, require_trainable, sha256_json, write_text_atomic,
)
from owc_core.video import fingerprint
from pydantic import BaseModel, Field, ValidationError

if TYPE_CHECKING:
    from ..store import Store

RECORD = "dataset.json"
LOCAL_ONLY = "situations.json"
"""비교 화면에서만 쓰는 파일. Modal에는 올리지 않는다."""
VAL_SHARE, VAL_MAX = 0.1, 200
GUARD = 30.0
"""상황은 앞 20초의 사건을 담고, 멈춘 화면이 끼면 조금 더 길어진다. 이보다 가까운 두 문장은 같은 장면을 보고 있을 수 있다."""
# 이런 글자가 문장에 섞이면 토크나이저가 대화의 끝 같은 제어 신호로 읽는다
_CONTROL = re.compile(r"<\|[^|<>]*\|>|</?think>|</?tool_\w+>")


class DatasetError(RuntimeError):
    """학습 자료를 만들거나 열 수 없을 때. 메시지는 사용자에게 그대로 보여줘도 된다."""


class Sample(BaseModel):
    """자료에 들어간 문장 하나. 어떤 내용으로 학습했는지 나중에도 확인할 수 있게 해시를 남긴다."""

    id: str
    hash: str
    video: str
    kind: CommentaryKind
    split: Literal["train", "val", "gap"]
    """gap은 검증용 문장과 너무 가까워 어느 쪽에도 넣지 않은 문장."""


class Dataset(BaseModel):
    id: str
    created_at: str = Field(default_factory=now_iso)
    prompt_version: int = PROMPT_VERSION
    hero_table: str
    """영웅 자료표의 버전 이름."""
    hero_sha256: str
    image_size: tuple[int, int] = IMAGE
    images: int = 0
    samples: list[Sample]
    files: dict[str, str] = Field(default_factory=dict)
    """파일 이름: sha256. 그림은 이름이 곧 내용의 해시다."""
    folder: Path = Field(exclude=True)

    def count(self, split: str) -> int:
        return sum(s.split == split for s in self.samples)

    @property
    def digest(self) -> str:
        """같은 내용으로 만든 자료인지 비교할 때 쓴다."""
        return sha256_json([self.prompt_version, self.hero_sha256, sorted((s.id, s.hash, s.split) for s in self.samples)])

    def check(self) -> None:
        """만든 뒤에 파일이 바뀌지 않았는지 확인한다."""
        for name, sha in self.files.items():
            p = self.folder / name
            if not p.is_file() or sha256_file(p) != sha:
                raise DatasetError(f"학습 자료의 파일이 없거나 만든 뒤에 바뀌었습니다: {self.id}/{name}\n자료를 다시 내보내 주세요.")

    def situations(self) -> dict[str, Situation]:
        """검증용 문장의 상황. 두 모델을 비교할 때 쓴다."""
        raw = json.loads((self.folder / LOCAL_ONLY).read_text(encoding="utf-8"))
        return {k: Situation.model_validate(v) for k, v in raw.items()}

    def rows(self, split: str) -> list[dict]:
        return [json.loads(x) for x in (self.folder / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]


class Counts(BaseModel):
    """승인 현황."""

    approved: int = 0
    """지금 학습에 쓸 수 있는 문장."""
    changed: int = 0
    """승인한 뒤 내용이 바뀌어 다시 승인해야 하는 문장."""
    pending: int = 0
    dropped: int = 0
    by_kind: dict[CommentaryKind, int] = Field(default_factory=dict)


class Scan(BaseModel):
    """모든 문장을 한 번 훑은 결과. 문장이 많으면 몇백 ms가 걸려, 한 번에 여러 가지를 물을 때 함께 쓴다."""

    counts: Counts
    hashes: dict[str, str]
    """지금 학습에 쓸 수 있는 문장: 내용의 해시"""


def counts(store: "Store") -> Counts:
    return scan(store).counts


def scan(store: "Store") -> Scan:
    c, kinds, hashes = Counts(), Counter(), {}
    for e in store.examples():
        if e.trainable():
            c.approved += 1
            hashes[e.id] = e.content_hash()
            kinds[e.kind] += 1
        elif e.approval.status is ReviewStatus.APPROVED:
            c.changed += 1
        elif e.approval.status is ReviewStatus.PENDING:
            c.pending += 1
        else:
            c.dropped += 1
    c.by_kind = dict(kinds)
    return Scan(counts=c, hashes=hashes)


def approved(store: "Store") -> list[TrainingExample]:
    """사용자가 승인으로 표시한 문장. 승인 뒤에 바뀐 것도 섞여 있으므로 export가 다시 확인한다."""
    return [e for e in store.examples() if e.approval.status is ReviewStatus.APPROVED]


def datasets_dir() -> Path:
    return sub("datasets")


def list_datasets() -> list[Dataset]:
    """최근 것부터."""
    out = []
    for f in datasets_dir().glob(f"*/{RECORD}"):
        try:
            out.append(Dataset(**json.loads(f.read_text(encoding="utf-8")), folder=f.parent))
        except (ValidationError, ValueError):
            continue
    return sorted(out, key=lambda d: (d.created_at, d.id), reverse=True)


def find_dataset(id: str) -> Dataset:
    d = next((x for x in list_datasets() if x.id == id), None)
    if d is None:
        raise DatasetError(f"학습 자료를 찾을 수 없습니다: {id}")
    return d


def outdated(d: Dataset, store: "Store", now: Scan | None = None) -> str | None:
    """자료를 만든 뒤에 달라진 점. 그대로 학습해도 되면 None."""
    now = now or scan(store)
    gone = [s.id for s in d.samples if now.hashes.get(s.id) != s.hash]
    if gone:
        return f"자료를 만든 뒤 승인이 취소되거나 내용이 바뀐 문장이 {len(gone)}건 있습니다. 자료를 다시 내보내 주세요."
    if d.prompt_version != PROMPT_VERSION:
        return "자료를 만든 뒤 모델에 넣는 글의 모양이 바뀌었습니다. 자료를 다시 내보내 주세요."
    return None


def _span(e: TrainingExample) -> tuple[float, float]:
    """문장이 보고 있는 구간. 검수하면서 상황 시각을 말한 때와 멀리 옮긴 문장은 옮긴 곳까지 들어간다."""
    return min(e.start, e.situation.t), max(e.end, e.situation.t)


def split(examples: list[TrainingExample], share: float = VAL_SHARE) -> dict[str, str]:
    """{문장 id: train | val | gap}. 같은 영상에서 가까이 붙은 문장은 학습용과 검증용으로 갈라지지 않는다.

    이어진 문장들을 덩어리로 묶어 덩어리째 고른다. 긴 덩어리에서 일부만 떼어 낼 때는 경계에 걸친 문장을 양쪽 모두에서 뺀다.
    """
    want = min(max(round(len(examples) * share), 1), VAL_MAX)
    size = max(want // 3, 1)
    chunks: list[list[TrainingExample]] = []
    for video in dict.fromkeys(e.source_video for e in examples):
        run: list[TrainingExample] = []
        for e in sorted((e for e in examples if e.source_video == video), key=lambda e: (_span(e)[0], e.id)):
            if run and _span(e)[0] - max(_span(x)[1] for x in run) >= GUARD:
                chunks += [run[i : i + size] for i in range(0, len(run), size)]
                run = []
            run.append(e)
        chunks += [run[i : i + size] for i in range(0, len(run), size)]
    # 문장을 더 승인해도 고르는 순서가 크게 바뀌지 않게, 순서를 문장 id의 해시로 정한다
    chunks.sort(key=lambda c: hashlib.sha256(c[0].id.encode()).hexdigest())
    val: list[list[TrainingExample]] = []
    for c in chunks:
        if sum(map(len, val)) >= want:
            break
        val.append(c)
    picked = {e.id for c in val for e in c}

    spans = [(c[0].source_video, *_span(x)) for c in val for x in c]

    def near(e: TrainingExample) -> bool:
        a, b = _span(e)
        return any(v == e.source_video and a < hi + GUARD and b > lo - GUARD for v, lo, hi in spans)

    return {e.id: "val" if e.id in picked else "gap" if near(e) else "train" for e in examples}


def _video_path(store: "Store", id: str) -> Path | None:
    """영상 파일의 자리. 목록에서 뺀 영상이라도 분석 결과가 남아 있으면 거기서 찾는다."""
    v, r = store.video(id), None
    info = v.info if v else None
    if info is None and (r := store.analysis(id)) is not None:
        info = r.video
    if info is None or not Path(info.path).is_file():
        return None
    return Path(info.path) if fingerprint(Path(info.path)) == info.fingerprint else None


def export(
    store: "Store", examples: Iterable[TrainingExample] | None = None, *,
    progress: Progress | None = None, cancel: threading.Event | None = None,
) -> Dataset:
    """학습 자료를 만든다. examples를 주지 않으면 승인한 문장 전부. 실패하거나 취소하면 아무것도 남기지 않는다."""
    items = require_trainable(list(approved(store) if examples is None else examples))
    if not items:
        raise DatasetError("승인한 문장이 없습니다. 해설 검수 화면에서 먼저 승인해 주세요.")
    say = progress or (lambda *_: None)
    table = store.hero_table()
    parts = split(items)
    if "train" not in parts.values():
        raise DatasetError("문장이 너무 적거나 한곳에 몰려 있어 검증용을 따로 뺄 수 없습니다. 문장을 더 승인해 주세요.")
    paths = {v: _video_path(store, v) for v in {e.source_video for e in items if e.situation.frame_times}}
    lost = [v for v, p in paths.items() if p is None]
    if lost:
        names = ", ".join((v.title if (v := store.video(x)) else x) for x in lost[:3])
        raise DatasetError(f"장면을 꺼낼 영상 파일을 찾을 수 없습니다: {names} (모두 {len(lost)}개)\n영상 화면에서 파일을 다시 등록해 주세요.")

    root = datasets_dir()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tmp, final = root / f".making-{stamp}", root / stamp
    if final.exists() or tmp.exists():
        raise DatasetError("방금 만든 자료가 있습니다. 잠시 뒤에 다시 해 주세요.")
    (tmp / "images").mkdir(parents=True)
    try:
        # 코치의 말이 자막으로 보이면 모델이 상황을 판단하지 않고 베끼게 된다
        covers = {
            v: find_covers(p, lambda x, _, i=i: say(0.3 * (i + x) / len(paths), "장면에서 가릴 자막을 찾는 중"), cancel)
            for i, (v, p) in enumerate(paths.items())
        }
        rows: dict[str, list[str]] = {"train": [], "val": []}
        situations: dict[str, dict] = {}
        used = sorted((e for e in items if parts[e.id] != "gap"), key=lambda e: (e.source_video, e.situation.t))
        scenes, opened = None, None
        try:
            for n, e in enumerate(used):
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                say(0.3 + 0.7 * n / len(used), f"장면과 글을 만드는 중 ({n + 1}/{len(used)})")
                names: list[str] = []
                if e.situation.frame_times:
                    if opened != e.source_video:
                        if scenes:
                            scenes.close()
                        scenes, opened = Scenes(paths[e.source_video], covers[e.source_video]), e.source_video
                    names = [_save_image(tmp, uri) for uri in scenes(e.situation.frame_times)]
                messages = training_messages(e, table, names or None)
                _reject_control(e.id, messages)
                rows[parts[e.id]].append(json.dumps({"id": e.id, "messages": messages}, ensure_ascii=False))
                if parts[e.id] == "val":
                    situations[e.id] = {**e.situation.model_dump(mode="json"), "kind": e.kind.value}
        finally:
            if scenes:
                scenes.close()
        # 몇 분 걸리는 동안 검수 화면에서 승인이 풀렸을 수 있다
        fresh = [store.example(e.id) for e in items]
        # 승인을 되돌려 저장소에서 사라진 문장도 넣지 않는다. 목록을 직접 받았을 때는 저장소에 없을 수 있다
        if any(a.content_hash() != b.content_hash() if a else examples is None for a, b in zip(fresh, items)):
            raise DatasetError("자료를 만드는 동안 문장이 바뀌었습니다. 다시 내보내 주세요.")
        require_trainable([a for a in fresh if a is not None])
        for name in rows:
            write_text_atomic(tmp / f"{name}.jsonl", "\n".join(rows[name]) + "\n")
        write_text_atomic(tmp / LOCAL_ONLY, json.dumps(situations, ensure_ascii=False))
        d = Dataset(
            id=stamp, hero_table=table.version, hero_sha256=sha256_json(table.model_dump(mode="json")), folder=tmp,
            images=sum(1 for _ in (tmp / "images").iterdir()),
            samples=[Sample(id=e.id, hash=e.content_hash(), video=e.source_video, kind=e.kind, split=parts[e.id]) for e in items],
            files={f"{name}.jsonl": sha256_file(tmp / f"{name}.jsonl") for name in rows},
        )
        write_text_atomic(tmp / RECORD, d.model_dump_json(indent=1))
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    say(1.0, "자료를 만들었습니다")
    return d.model_copy(update={"folder": final})


def _save_image(folder: Path, uri: str) -> str:
    raw = base64.b64decode(uri.split(",", 1)[1])
    name = f"images/{hashlib.sha256(raw).hexdigest()[:32]}.jpg"
    (folder / name).write_bytes(raw)
    return name


def _reject_control(id: str, messages: list[dict]) -> None:
    for m in messages:
        for part in m["content"] if isinstance(m["content"], list) else [{"text": m["content"]}]:
            if hit := _CONTROL.search(part.get("text", "")):
                raise DatasetError(f"모델의 제어 글자가 섞인 문장이 있습니다: {hit.group(0)} (문장 {id})\n해설 검수 화면에서 지워 주세요.")

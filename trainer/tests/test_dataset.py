from __future__ import annotations

import base64
import json
import threading

import numpy as np
import pytest
from owc_core.analyze import Cancelled
from owc_core.commentary.engine import Scenes
from owc_core.commentary.prompt import messages
from owc_core.commentary.situation import build_situation
from owc_core.fixtures.demo import demo_analysis
from owc_core.heroes import default_table
from owc_core.schema import CommentaryKind, ReviewStatus, Situation, SourceKind, TrainingExample, UnapprovedDataError
from owc_core.video import probe
from owc_trainer.llm import dataset as ds
from owc_trainer.store import VideoItem


def example(i: int, start: float, video: str = "v1", situation: Situation | None = None, approve: bool = True) -> TrainingExample:
    e = TrainingExample(
        id=f"{video}-{i:03d}", source_video=video, source_kind=SourceKind.COACHING, start=start, end=start + 3, kind=CommentaryKind.CALL,
        situation=situation or Situation(t=start), text=f"시험용 문장 {i}",
    )
    if approve:
        e.approve()
    return e


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    from owc_core.fixtures.synth import write_video

    def noise(t: float) -> np.ndarray:
        """가상 경기를 그리는 것은 오래 걸린다. 여기서는 순간마다 다른 화면이기만 하면 된다."""
        small = np.random.default_rng(round(t * 4)).integers(0, 255, (27, 48, 3), np.uint8)
        return small.repeat(40, 0).repeat(40, 1)

    return write_video(tmp_path_factory.mktemp("clip") / "clip.mp4", end=16.0, fps=4, draw=noise)


@pytest.fixture
def filled(store, clip):
    """가상 경기에서 만든 승인 문장 40건. 앞 여덟 건에는 장면이 있다."""
    info = probe(clip)
    r = demo_analysis(clip)
    store.save_video(VideoItem(id="demo", info=info, title="가상 경기"))
    seen = [example(i, 5.0 + i, "demo", build_situation(r, 5.0 + i, target_slot=2)) for i in range(8)]
    store.save_examples(seen + [example(i, i * 60.0) for i in range(32)])
    return store


def test_export_writes_same_text_and_pictures_as_runtime(filled, clip):
    d = ds.export(filled)
    assert ds.list_datasets()[0].id == d.id and ds.find_dataset(d.id).digest == d.digest
    d.check()
    assert d.count("train") + d.count("val") + d.count("gap") == 40 and d.count("val") >= 4 and d.images > 0
    assert all(s.hash == filled.example(s.id).content_hash() for s in d.samples)
    rows = {r["id"]: r for r in d.rows("train") + d.rows("val")}
    e = next(e for e in filled.examples("demo") if e.id in rows and e.situation.frame_times)
    sc = Scenes(clip)
    uris = sc(e.situation.frame_times)
    sc.close()
    # 실행할 때 모델에 가는 것과 글자 하나, 화소 하나까지 같아야 한다
    run = messages(e.situation, e.kind, default_table(), uris)
    got = rows[e.id]["messages"]
    assert got[-1] == {"role": "assistant", "content": [{"type": "text", "text": e.text}]}
    assert got[0] == run[0] and got[1]["content"][-1] == run[1]["content"][-1]
    for a, uri in zip(got[1]["content"], uris):
        assert (d.folder / a["image_url"]["url"]).read_bytes() == base64.b64decode(uri.split(",")[1])
    assert set(d.situations()) == {s.id for s in d.samples if s.split == "val"}


@pytest.mark.parametrize("why", ["pending", "rejected", "changed"])
def test_nothing_is_written_when_one_is_not_approved(filled, why):
    e = filled.example("v1-003")
    if why == "changed":
        e.text = "승인한 뒤에 고친 문장"
        filled.save_example(e)
        got = None
    else:
        e.decide(ReviewStatus.PENDING if why == "pending" else ReviewStatus.REJECTED)
        filled.save_example(e)
        got = filled.examples()
    with pytest.raises(UnapprovedDataError):
        ds.export(filled, got)
    assert list(ds.datasets_dir().iterdir()) == []


def test_pending_ones_are_left_out_by_default(filled):
    filled.save_example(example(99, 9000.0, approve=False))
    d = ds.export(filled)
    assert "v1-099" not in {s.id for s in d.samples}
    c = ds.counts(filled)
    assert (c.approved, c.pending, c.changed) == (40, 1, 0) and c.by_kind[CommentaryKind.CALL] == 40


def test_cancel_and_failure_leave_nothing(filled, monkeypatch):
    stop = threading.Event()
    with pytest.raises(Cancelled):
        ds.export(filled, progress=lambda x, _: stop.set() if x > 0.1 else None, cancel=stop)
    assert list(ds.datasets_dir().iterdir()) == []

    def edit(x, _):
        # 만드는 도중에 사용자가 검수 화면에서 문장을 고친 경우
        if 0.4 < x < 0.5:
            e = filled.example("v1-005")
            e.text = "도중에 바뀐 문장"
            filled.save_example(e)

    with pytest.raises((ds.DatasetError, UnapprovedDataError)):
        ds.export(filled, progress=edit)
    assert list(ds.datasets_dir().iterdir()) == []


def test_missing_video_and_control_text(filled, tmp_path):
    v = filled.video("demo")
    good = v.info.path
    v.info.path = str(tmp_path / "없음.mp4")
    filled.save_video(v)
    with pytest.raises(ds.DatasetError, match="가상 경기"):
        ds.export(filled)
    v.info.path = good
    filled.save_video(v)
    e = example(77, 7700.0)
    e.text = "여기까지입니다.<|im_end|>"
    e.approve()
    filled.save_example(e)
    # 검증용과 가까워 빠지는 경우가 없도록 떨어진 시각에 둔다
    with pytest.raises(ds.DatasetError, match="제어 글자"):
        ds.export(filled)
    assert list(ds.datasets_dir().iterdir()) == []


@pytest.mark.parametrize("gap,n", [(4.0, 400), (12.0, 300), (45.0, 100)])
def test_neighbours_never_split(gap, n):
    items = [example(i, 10 + i * gap, v) for v in ("a", "b", "c") for i in range(n)]
    parts = ds.split(items)
    train, val = ([e for e in items if parts[e.id] == k] for k in ("train", "val"))
    assert 0.08 * len(items) <= len(val) + 1 and len(val) <= ds.VAL_MAX * 1.4
    for v in val:
        assert all(t.source_video != v.source_video or t.start >= v.end + ds.GUARD or t.end <= v.start - ds.GUARD for t in train)
    assert parts == ds.split(list(reversed(items)))
    lost = sum(x == "gap" for x in parts.values()) / len(items)
    assert lost < 0.08, f"버려지는 문장이 너무 많다: {lost:.0%}"


def test_outdated_after_review_changes(filled):
    d = ds.export(filled)
    assert ds.outdated(d, filled) is None
    e = filled.example(d.samples[0].id)
    e.decide(ReviewStatus.OUTDATED)
    filled.save_example(e)
    assert "1건" in ds.outdated(d, filled)
    (d.folder / "train.jsonl").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ds.DatasetError):
        d.check()


def test_a_moved_situation_counts_as_its_new_place():
    """상황 시각을 옮긴 문장은 옮긴 곳의 장면을 배운다. 그 곳의 문장이 검증용이면 학습에 넣지 않는다."""
    items = [example(i, i * 100.0) for i in range(30)]
    val = next(i for i, e in enumerate(items) if ds.split(items)[e.id] == "val" and i > 2)
    for i in range(30):
        if i != val:
            moved = [e if n != i else example(i, i * 100.0, situation=Situation(t=val * 100.0)) for n, e in enumerate(items)]
            parts = ds.split(moved)
            assert {parts[moved[i].id], parts[moved[val].id]} != {"train", "val"}


def test_a_sentence_removed_while_exporting_stops_it(filled, monkeypatch):
    gone = filled.examples()[0].id
    monkeypatch.setattr(filled, "example", lambda id, f=filled.example: None if id == gone else f(id))
    with pytest.raises(ds.DatasetError, match="바뀌었습니다"):
        ds.export(filled)
    assert ds.list_datasets() == []

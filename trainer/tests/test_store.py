from __future__ import annotations

import sqlite3
import threading

import pytest
from owc_core.fixtures.demo import demo_analysis
from owc_core.package import LlmInfo
from owc_core.schema import CommentaryKind, Situation, SourceKind, TrainingExample
from owc_trainer import parts
from owc_trainer.store import Docs, VideoItem
from pydantic import BaseModel


class Note(BaseModel):
    text: str


def example(i: int, video: str = "v1") -> TrainingExample:
    return TrainingExample(
        id=f"{video}-{i:03d}", source_video=video, source_kind=SourceKind.COACHING, start=i, end=i + 2, kind=CommentaryKind.COACH,
        situation=Situation(t=float(i)), text=f"시험용 문장 {i}",
    )


def test_docs_keep_blob_and_filter_by_video(store):
    d = store.docs
    d.put("n", "a", Note(text="하나"), video="v1", blob=b"img")
    d.put("n", "b", Note(text="둘"), video="v2")
    d.put("n", "a", Note(text="고침"), video="v1")
    assert d.get("n", "a", Note).text == "고침" and d.blob("n", "a") == b"img"
    assert [x.text for x in d.all("n", Note, "v2")] == ["둘"] and d.count("n") == 2 and d.count("n", "v1") == 1
    d.remove("n", ["a", "없는 것"])
    assert d.get("n", "a", Note) is None


def test_put_many_is_all_or_nothing(store):
    with pytest.raises(sqlite3.Error):
        store.docs.put_many("n", [("a", Note(text="하나"), None, None), (None, Note(text="둘"), None, None)])
    assert store.docs.count("n") == 0


def test_many_threads_write_together(store):
    def work(k: int) -> None:
        for i in range(20):
            store.docs.put("n", f"{k}-{i}", Note(text="x"))

    ts = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert store.docs.count("n") == 80


def test_examples_survive_reopen_with_their_approval(store):
    from owc_trainer.store import Store

    a, b = example(2), example(1)
    a.approve()
    store.save_examples([a, b])
    again = Store()
    got = again.examples("v1")
    again.close()
    assert [e.id for e in got] == ["v1-001", "v1-002"] and got[1].trainable() and not got[0].trainable()


def test_video_analysis_and_settings(store):
    r = demo_analysis()
    store.save_video(VideoItem(id="demo", info=r.video, title="가상 경기"))
    store.save_analysis("demo", r)
    assert store.videos()[0].kind is SourceKind.COACHING and store.analysis("없음") is None
    assert store.analysis("demo") is store.analysis("demo")
    fixed = store.analysis("demo").model_copy(deep=True)
    fixed.rosters[0].names[0] = "고친이름"
    store.save_analysis("demo", fixed)
    assert store.analysis("demo").rosters[0].names[0] == "고친이름"
    store.set_setting("season", "시험 시즌")
    assert store.setting("season") == "시험 시즌" and store.setting("없음", 3) == 3
    store.remove_video("demo")
    assert store.videos() == [] and store.analysis("demo") is not None


def test_backup_once_a_day_and_readable(store):
    store.save_example(example(1))
    p = store.daily_backup()
    assert p and store.daily_backup() is None
    copy = Docs(p)
    assert copy.count("example") == 1
    copy.close()


def test_parts_need_file_and_record():
    f = parts.new_folder("llm")
    with pytest.raises(FileNotFoundError):
        parts.record("llm", f)
    (f / "commentary.gguf").write_bytes(b"x")
    with pytest.raises(ValueError):
        parts.record("llm", f)
    assert parts.list_parts() == []
    p = parts.record("llm", f, llm=LlmInfo(base="시험", quant="Q4_K_M", prompt_version=1), metrics={"a": 1.0})
    assert parts.list_parts("llm")[0].path == p.path and parts.list_parts("hero_refs") == []
    parts.remove(p)
    assert parts.list_parts() == [] and not f.exists()

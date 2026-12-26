"""설정, 영상 목록, 이름 고치기."""

import json

import pytest
from fakes import rich_result

from owc_client.library import Library
from owc_client.names import rename, reapply, replace_name, same_name, sentences_with
from owc_client.settings import Settings
from owc_core.schema import Roster, SchemaError


def test_settings_survive_a_restart_and_a_broken_file(tmp_path):
    s = Settings.load()
    s.model, s.preset = "demo-1", "cpu"
    s.remember("video", tmp_path)
    again = Settings.load()
    assert again == s and again.folder("video") == str(tmp_path) and again.folder("export") == ""
    Settings.file().write_text("{깨짐", encoding="utf-8")
    assert Settings.load() == Settings()


@pytest.mark.parametrize(
    "text,want",
    [
        ("노을 선수가 쓰러졌습니다.", "새벽 선수가 쓰러졌습니다."),
        ("블루 노을(아나) 사망.", "블루 새벽(아나) 사망."),
        ("노을이 먼저 잡혔고 노을에게는 궁극기가 있습니다.", "새벽이 먼저 잡혔고 새벽에게는 궁극기가 있습니다."),
        ("노을빛 선수가 앞섭니다.", "노을빛 선수가 앞섭니다."),
        ("저녁노을이 집니다.", "저녁노을이 집니다."),
        ("노을색 배경", "노을색 배경"),
    ],
)
def test_only_the_exact_name_is_replaced(text, want):
    assert replace_name(text, "노을", "새벽", ["노을빛", "MAPLE"]) == want


def test_latin_names():
    assert replace_name("MAPLE이 MAPLE2와 MAPLETREE를 봤다. MAPLE", "MAPLE", "OAK") == "OAK이 MAPLE2와 MAPLETREE를 봤다. OAK"
    assert replace_name("a.b axb", "a.b", r"\1") == r"\1 axb"  # 특수 문자도 글자 그대로 다룬다


def test_rename_reaches_every_match_with_the_same_mistake():
    r = rich_result()
    names = list(r.rosters[0].names)
    r.rosters = [Roster(start=0, end=30, names=names), Roster(start=30, end=60, names=list(names))]
    places = same_name(r, r.rosters[0], 0)
    assert len(places) == 2
    want = [c.id for c in r.commentary if "LANTERN" in c.text]
    assert [c.id for c, _ in sentences_with(r, r.commentary, places, "LAMP")] == want and len(want) >= 2
    log, n = rename(r, r.commentary, r.rosters[0], 0, "LAMP", sentences=True)
    assert n == len(want) and [ro.names[0] for ro in r.rosters] == ["LAMP", "LAMP"]
    assert not any("LANTERN" in c.text for c in r.commentary)
    fresh = rich_result()
    reapply(fresh, log)
    assert fresh.rosters[0].names[0] == "LAMP"


def test_rename_can_leave_sentences_alone():
    r = rich_result()
    before = [c.text for c in r.commentary]
    assert rename(r, r.commentary, r.rosters[0], 0, "LAMP", sentences=False)[1] == 0
    assert [c.text for c in r.commentary] == before


def test_library_remembers_what_was_analyzed(tmp_path):
    lib, r = Library(), rich_result()
    lib.touch(r.video)
    assert not lib.analyzed(lib.recent()[0]) and lib.load("demo") is None
    lib.save(r)
    e = Library().recent()[0]
    assert (e.name, e.model_version, e.commentary) == ("demo.mp4", "demo", len(r.commentary)) and e.missing
    other = r.video.model_copy(update={"fingerprint": "b", "name": "b.mp4"})
    lib.touch(other)
    assert [x.name for x in lib.recent()] == ["b.mp4", "demo.mp4"]
    lib.touch(r.video.model_copy(update={"path": str(tmp_path / "moved.mp4")}))  # 옮겨진 영상을 다시 열었다
    assert [x.name for x in Library().recent()] == ["demo.mp4", "b.mp4"] and "moved" in Library().get("demo").path


def test_lost_list_is_rebuilt_from_results(data):
    lib, r = Library(), rich_result()
    lib.save(r)
    (data / "client" / "videos.json").write_text("[", encoding="utf-8")
    (data / "analysis" / "junk.json").write_text("{}", encoding="utf-8")
    lib = Library()
    assert lib.recent() == []
    lib.add(lib.scan())
    assert [e.fingerprint for e in lib.recent()] == ["demo"] and lib.scan() == []


def test_results_from_another_version_are_refused(data):
    lib, r = Library(), rich_result()
    lib.save(r)
    raw = json.loads(lib.file("demo").read_text(encoding="utf-8"))
    lib.file("demo").write_text(json.dumps(raw | {"schema_version": 99}), encoding="utf-8")
    with pytest.raises(SchemaError, match="규격"):
        lib.load("demo")
    for broken in ("{", "[]", '{"schema_version": 1}'):
        lib.file("demo").write_text(broken, encoding="utf-8")
        with pytest.raises(SchemaError):
            lib.load("demo")


def test_names_survive_a_new_analysis():
    lib, r = Library(), rich_result()
    lib.save(r)
    log, _ = rename(r, [], r.rosters[0], 3, "SUNSET", False)
    lib.add_renames("demo", log)
    lib.save_new(rich_result())
    assert Library().load("demo").rosters[0].names[3] == "SUNSET"
    lib.forget("demo")
    assert not lib.file("demo").exists() and Library().recent() == []


def test_one_broken_row_does_not_lose_the_list():
    lib = Library()
    r = rich_result()
    lib.save(r)
    index = lib._index
    rows = json.loads(index.read_text(encoding="utf-8"))
    index.write_text(json.dumps([{"name": 3}, *rows]), encoding="utf-8")
    assert [e.fingerprint for e in Library().recent()] == [r.video.fingerprint]


def test_settings_that_cannot_be_written_do_not_stop_the_program(monkeypatch):
    from owc_client import settings

    def full(*_a):
        raise OSError("디스크 가득")

    monkeypatch.setattr(settings, "write_text_atomic", full)
    Settings().save()

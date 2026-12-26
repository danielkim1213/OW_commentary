"""모델 고르기, 해설 모델 서버, 오래 걸리는 일의 안내문."""

import threading

import pytest
from fakes import FakeServer, rich_result

from owc_client import jobs
from owc_client.llm import LlmManager, LlmState, explain_llm
from owc_client.models import RULES, Models, pick_writer, writers
from owc_client.settings import Settings
from owc_core.analyze import Cancelled, HudNotFound
from owc_core.commentary.prompt import PROMPT_VERSION
from owc_core.commentary.server import LlmError
from owc_core.fixtures.demo import demo_package
from owc_core.package import LlmInfo, PackageError, publish
from owc_core.paths import base_models_dir, registry_dir
from owc_core.schema import CommentarySource
from owc_core.video import VideoError

GO = threading.Event()


def llm_package(tmp_path, version="llm-1", prompt=PROMPT_VERSION):
    g = tmp_path / f"{version}.gguf"
    g.write_bytes(b"GGUF" + version.encode())
    info = LlmInfo(base="B", quant="Q4", trained=True, examples=1200, prompt_version=prompt)
    return publish({"llm": g, "mmproj": g}, version=version, llm=info)


def test_nothing_published_yet():
    m = Models(Settings())
    assert m.current is None and m.lost is None and m.previous is None and m.table().name("ana") == "아나"
    assert [w.id for w in writers(None)] == [RULES]


def test_choose_and_go_back(data):
    for v in ("a-1", "a-2", "a-3"):
        demo_package(registry_dir(), v)
    s = Settings()
    m = Models(s)
    first = m.current.version  # 처음에는 가장 최근 것
    m.use("a-1")
    m.use("a-2")
    assert Settings.load().model == "a-2" and m.previous.version == "a-1"
    assert m.go_back().version == "a-1" and m.previous.version == first != "a-1"
    with pytest.raises(ValueError):
        m.use("없음")


def test_broken_package_cannot_be_used(pkg):
    demo_package(registry_dir(), "demo-2")
    s = Settings(model="demo-1")
    p = pkg.path("hero_table")
    raw = p.read_bytes()
    p.unlink()  # 데모 패키지끼리 하드 링크로 이어져 있어 제자리에서 고치면 다른 버전까지 깨진다
    p.write_bytes(raw[:-5])
    m = Models(s)
    assert m.current is None and m.lost == "demo-1" and "크기" in m.bad["demo-1"]  # 말없이 다른 것으로 바꾸지 않는다
    m.use("demo-2")
    m.reject("demo-2", "내용이 다릅니다")
    assert m.good == [] and m.bad["demo-2"] == "내용이 다릅니다" and m.current is None


def test_writers_prefer_the_package_model(tmp_path):
    base = base_models_dir()
    for name, files in {"small": ["m.gguf", "mmproj-F16.gguf"], "blind": ["m.gguf"], "two": ["a.gguf", "b.gguf"], "empty": []}.items():
        (base / name).mkdir()
        for f in files:
            (base / name / f).write_bytes(b"x")
    got = writers(llm_package(tmp_path))
    assert [w.id for w in got] == ["package", RULES, "base:blind", "base:small"]
    assert "1,200건으로 학습" in got[0].note and got[0].mmproj and got[2].mmproj is None and got[3].mmproj.name == "mmproj-F16.gguf"
    assert pick_writer(got, "base:small") is got[3] and pick_writer(got, "없음") is got[0]
    assert "입력 방식이 달라" in writers(llm_package(tmp_path, "llm-2", PROMPT_VERSION + 1))[0].note


def test_manager_starts_reuses_and_stops(tmp_path):
    m = LlmManager(FakeServer)
    seen = []
    m.changed.connect(lambda: seen.append(m.state))
    w = writers(llm_package(tmp_path))[0]
    a = m.start(w, None, GO)
    assert m.start(w, None, GO) is a and m.state is LlmState.ON and m.detail == "NVIDIA GPU"
    b = m.start(w, "cpu", GO)
    assert b is not a and not a.running and b.preset.id == "cpu"
    m.stop()
    assert not b.running and m.state is LlmState.OFF
    assert seen == [LlmState.STARTING, LlmState.ON, LlmState.OFF, LlmState.STARTING, LlmState.ON, LlmState.OFF]


def test_manager_explains_failures(tmp_path):
    w = writers(llm_package(tmp_path))[0]
    m = LlmManager(lambda *a: FakeServer(*a, fail="해설 모델을 켜지 못했습니다. NVIDIA GPU: 서버가 바로 꺼졌습니다 (코드 1, 기록 x.log)"))
    with pytest.raises(LlmError):
        m.start(w, None, GO)
    assert m.state is LlmState.FAILED and "그래픽 메모리" in m.detail and "x.log" not in m.detail
    stop = threading.Event()
    stop.set()
    with pytest.raises(Cancelled):
        m.start(w, None, stop)
    assert m.state is LlmState.OFF
    assert "llama.cpp" in explain_llm("NVIDIA GPU: 실행 파일 없음 / CPU만 사용 (느림): 실행 파일 없음")


def run(job, cancel=None):
    return jobs.guard(job)(lambda *_: None, cancel or threading.Event())


def test_commentary_with_a_model_then_the_model_is_off(tmp_path, video):
    r, m, got = rich_result(), LlmManager(FakeServer), []
    w = writers(llm_package(tmp_path))[0]
    items = run(jobs.write_commentary(r, video, Models(Settings()).table(), w, None, m, got.append))
    assert items == got and all(i.source is CommentarySource.MODEL for i in items)
    assert m.state is LlmState.OFF and not FakeServer.made[-1].running


def test_rules_need_no_model():
    r = rich_result()
    items = run(jobs.write_commentary(r, None, Models(Settings()).table(), writers(None)[0], None, LlmManager(FakeServer), lambda _i: None))
    assert items and all(i.source is CommentarySource.RULE for i in items)


@pytest.mark.parametrize(
    "error,word",
    [
        (HudNotFound("x"), "10명 상태 표시"), (VideoError("영상을 열 수 없습니다: a ([Errno 1] Invalid data)"), "다른 재생기"),
        (VideoError("해상도가 너무 낮습니다 (640x360). 세로 720 이상이어야 초상화를 읽을 수 있습니다"), "더 높은 해상도"),
        (PackageError("모델 패키지가 아닙니다 (manifest.json 없음): x"), "폴더"), (LlmError("해설 모델의 답을 받지 못했습니다: ReadTimeout('x')"), "규칙 해설"),
        (OSError(28, "No space"), "디스크"), (KeyError("abc"), "client.log"),
    ],
)
def test_errors_are_explained_without_technical_words(error, word):
    def job(_p, _c):
        raise error

    with pytest.raises(jobs.UserError) as got:
        run(job)
    text = str(got.value)
    assert word in text and not any(x in text for x in ("Errno", "ReadTimeout", "Error", "abc"))


def test_package_import_can_be_cancelled(pkg, tmp_path, monkeypatch):
    monkeypatch.setenv("OWC_DATA_DIR", str(tmp_path / "other"))
    stop = threading.Event()
    stop.set()
    with pytest.raises(Cancelled):
        run(jobs.bring_package(pkg.folder), stop)
    assert list(registry_dir().iterdir()) == []
    assert run(jobs.bring_package(pkg.folder)).version == "demo-1"
    with pytest.raises(jobs.UserError, match="이미 있는 버전"):
        run(jobs.bring_package(pkg.folder))
    with pytest.raises(jobs.UserError, match="폴더"):
        run(jobs.bring_package(tmp_path))


def test_remaining_time():
    now = [0.0]
    e = jobs.Eta(lambda: now[0])
    assert e.update(0.1, "읽는 중 (1/9)") is None
    now[0] = 10.0
    assert e.update(0.3, "읽는 중 (2/9)") == pytest.approx(35.0)
    assert e.update(0.3, "정리하는 중") is None  # 단계가 바뀌면 다시 잰다
    assert [jobs.left_text(x) for x in (None, 3, 34, 200, 7300)] == ["남은 시간 계산 중", "곧 끝납니다", "약 40초 남음", "약 3분 남음", "약 2시간 2분 남음"]


def test_what_a_package_can_read_and_what_to_do(tmp_path):
    from owc_client.models import advice, holds, match_notice

    llm_package(tmp_path, "a-1")
    m = Models(Settings())
    r = rich_result()
    assert match_notice(r, m) == ("", "")
    for f in r.frames:
        f.slots = [s.model_copy(update={"hero": None}) for s in f.slots]
    assert holds(m.current) == (["해설 모델"], ["영웅", "궁극기"])
    assert "새로 발행" in advice(m.current, m) and match_notice(r, m)[1] == "models"
    demo_package(registry_dir(), "b-1")
    m.reload()
    text, act = match_notice(r, m)
    assert "b-1" in text and act == "models"
    m.use("b-1")
    r.model_version = "a-1"
    assert match_notice(r, m)[1] == "again"
    r.model_version = "b-1"
    assert match_notice(r, m)[1] == "" and "알아보지 못했습니다" in match_notice(r, m)[0]


def test_newer_package_is_noticed(monkeypatch):
    for v, day in (("a-1", "2026-12-01T00:00:00"), ("a-2", "2026-12-02T00:00:00")):
        p = demo_package(registry_dir(), v)
        p.manifest.created_at = day
        (p.folder / "manifest.json").write_text(p.manifest.model_dump_json(), encoding="utf-8")
    m = Models(Settings(model="a-1"))
    assert m.newer.version == "a-2"
    m.use("a-2")
    assert m.newer is None


def test_unexpected_server_error_does_not_stay_starting(tmp_path):
    class Odd(FakeServer):
        def start(self, timeout=150.0, cancel=None):
            raise PermissionError("막힘")

    llm_package(tmp_path)
    llm = LlmManager(Odd)
    with pytest.raises(LlmError):
        llm.start(writers(Models(Settings()).current)[0], None, threading.Event())
    assert llm.state is LlmState.FAILED and FakeServer.made[-1].stops == 1


def test_model_page_hides_raw_keys_and_explains_limits(themed, qtbot):
    from owc_client.models import few_heroes
    from owc_client.ui.model_page import ModelPage
    from PySide6.QtWidgets import QLabel

    p = demo_package(registry_dir(), "a-1")
    p.manifest.metrics = {"hero_accuracy": 1.0, "hero_count": 10, "ult_samples": 500, "ult_synthetic_wrong": 0.1}
    (p.folder / "manifest.json").write_text(p.manifest.model_dump_json(), encoding="utf-8")
    m = Models(Settings())
    page = ModelPage(m, LlmManager(FakeServer))
    qtbot.addWidget(page)
    text = "\n".join(x.text() for x in page.details.findChildren(QLabel))
    assert "ult_" not in text and "hero_count" not in text
    assert "알아보는 영웅 수" in text and "확인한 궁극기 사진 수" in text and "영웅 10명만" in few_heroes(m.current, m)

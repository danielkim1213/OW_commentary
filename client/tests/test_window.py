"""창 전체: 패키지 가져오기부터 분석, 해설, 다시 열기, 끄기까지."""

import json
import shutil
import threading
import time
from pathlib import Path

import pytest
from fakes import FakeServer, rich_result
from PySide6.QtWidgets import QFileDialog

from owc_client import jobs
from owc_client.library import Library
from owc_client.llm import LlmManager, LlmState
from owc_client.models import Models, Writer
from owc_client.settings import Settings
from owc_client.ui import home, look, model_page, window
from owc_client.ui.window import HOME, MODELS, WATCH, Window
from owc_core.analyze import Cancelled
from owc_core.fixtures.demo import demo_package
from owc_core.fixtures.synth import stretched, write_video
from owc_core.match import Match
from owc_core.paths import registry_dir
from owc_core.schema import CommentaryKind, CommentarySource
from owc_core.video import fingerprint, probe


@pytest.fixture()
def win(qtbot, themed, answers):
    opened = []

    def make() -> Window:
        w = Window(LlmManager(FakeServer))
        qtbot.addWidget(w)
        w.resize(1280, 720)
        w.show()
        opened.append(w)
        return w

    yield make
    for w in opened:
        for p in (w.home, w.watch, w.model_page):
            p.shut()


@pytest.fixture()
def answers(monkeypatch):
    """확인 창 대신 정해 둔 답을 한다. 무엇을 물었는지는 asked에 남는다."""

    class Box:
        reply, asked = True, []

    box = Box()
    box.asked = []
    fake = lambda _parent, title, *_a, **_k: (box.asked.append(title), box.reply)[1]  # noqa: E731
    for m in (home, window):
        monkeypatch.setattr(m, "ask", fake)
    return box


def slow(monkeypatch, result=None):
    """취소하거나 result를 줄 때까지 끝나지 않는 가짜 분석."""
    go = threading.Event()

    def fake(path, readers=None, *, progress, cancel, workers=None):
        progress(0.3, "화면을 읽는 중")
        while not go.is_set():
            if cancel.wait(0.02):
                raise Cancelled()
        r = result or rich_result(path)
        r.video = probe(path)
        return r

    monkeypatch.setattr(jobs, "analyze", fake)
    return go


def test_the_whole_way(qtbot, win, video, tmp_path, monkeypatch, answers):
    """가져오기 → 열기 → 분석 → 해설(규칙, 모델) → 내보내기 → 다시 켜서 열기."""
    made = demo_package(tmp_path / "other", "2026.12.24-1")
    w = win()
    assert "아직 없음" in w.home.model_name.text() and not w.tabs.isTabEnabled(WATCH)
    w.take([made.folder])
    qtbot.waitUntil(lambda: w.model_page.task is None, timeout=8000)
    assert w.models.current.version == "2026.12.24-1" and "가져왔습니다" in w.model_page.outcome.text()

    seen = []
    w.home.changed.connect(lambda: seen.append((round(w.home.progress, 2), w.home.step.text())))
    w.take([video])
    qtbot.waitUntil(lambda: w.tabs.currentIndex() == WATCH, timeout=180000)
    r = w.watch.result
    assert r.model_version == "2026.12.24-1" and any(s == "화면을 읽는 중" for _, s in seen)
    names = r.rosters[0].names
    assert sum(n in ("LANTERN", "도토리묵", "COPPER", "노을빛", "MAPLE", "BLUEBERRY", "소나무길", "TRIANGLE", "PEBBLE", "강아지풀") for n in names) >= 7
    assert w.watch.notice.isVisible() and "궁극기" in w.watch.notice.text.text()  # 인식 모델이 없다는 안내

    from owc_client.models import writers

    w.watch.write(writers(None)[0])
    qtbot.waitUntil(lambda: w.watch.task is None, timeout=8000)
    assert r.commentary and all(c.source is CommentarySource.RULE for c in r.commentary)
    w.watch.write(Writer("base:x", "시험 모델", "", tmp_path / "m.gguf", tmp_path / "eye.gguf"))
    qtbot.waitUntil(lambda: w.watch.task is None, timeout=20000)
    assert all(c.source is CommentarySource.MODEL for c in r.commentary) and w.llm.state is LlmState.OFF
    qtbot.waitUntil(lambda: w.watch.player.duration > 11, timeout=8000)
    call = next(c for c in r.commentary if c.kind is CommentaryKind.CALL)
    w.watch.go(call.start + 0.2)
    assert w.watch.player.view.caption.isVisible()
    assert len(w.watch.export(tmp_path / "out", True, [c.kind for c in r.commentary])) == 2
    assert w.close()

    again = win()
    assert again.width() == 1280 and again.models.current.version == "2026.12.24-1"
    assert "해설 " in again.home._row(again.library.recent()[0]).meta
    monkeypatch.setattr(jobs, "analyze", lambda *a, **k: pytest.fail("다시 분석하면 안 된다"))
    again.home.open_entry(again.library.recent()[0].fingerprint)
    qtbot.waitUntil(lambda: again.tabs.currentIndex() == WATCH, timeout=8000)
    assert again.watch.items == r.commentary and not again.watch.notice.isVisible() and answers.asked == []


def test_cancel_and_close_while_analyzing(qtbot, win, video, monkeypatch, answers):
    slow(monkeypatch)
    w = win()
    w.home.open_path(video)
    qtbot.waitUntil(lambda: w.home.analysis is not None and w.home.progress > 0.2, timeout=8000)
    w.home.cancel()
    qtbot.waitUntil(lambda: w.home.analysis is None, timeout=5000)
    assert w.home.stack.currentIndex() == 0 and "아직 분석하지 않음" in w.home._row(w.library.recent()[0]).meta
    w.home.open_path(video)
    qtbot.waitUntil(lambda: w.home.analysis is not None and w.home.progress > 0.2, timeout=8000)
    task = w.home.analysis
    answers.reply = False
    assert not w.close() and w.isVisible() and task.running
    answers.reply = True
    assert w.close() and not w.isVisible() and answers.asked == ["아직 하는 일이 있습니다"] * 2
    assert Settings.load().window


def test_close_while_writing_turns_the_model_off(qtbot, win, answers):
    w = win()
    w._opened(rich_result(), None, False)
    w.llm._make = lambda *a: FakeServer(*a, wait=threading.Event())
    w.watch.write(Writer("base:x", "시험 모델", ""))
    qtbot.waitUntil(FakeServer.called, timeout=5000)
    assert w.llm_state.isVisible() and "켜짐" in w.llm_state.text()
    w.tabs.setCurrentIndex(MODELS)
    assert not w.model_page.try_button.isEnabled()  # 해설을 만드는 중에는 끄지 못한다
    assert w.close() and not FakeServer.made[-1].running


def test_finished_analysis_does_not_steal_the_screen(qtbot, win, video, monkeypatch, answers):
    go = slow(monkeypatch)
    w = win()
    w._opened(rich_result(), None, False)
    w.tabs.setCurrentIndex(HOME)
    w.home.open_path(video)
    qtbot.waitUntil(lambda: w.home.analysis is not None and w.home.progress > 0.2, timeout=8000)
    w.tabs.setCurrentIndex(WATCH)
    assert w.job.isVisible() and "30%" in w.job.text()
    w.home.open_path(video)  # 분석하고 있는 영상을 또 열면 알려 주기만 한다
    qtbot.waitUntil(lambda: "끝나면 다시" in w.note.text(), timeout=5000)
    go.set()
    qtbot.waitUntil(lambda: "끝났습니다" in w.job.text(), timeout=5000)
    assert w.watch.result.video.fingerprint == "demo"
    w.job.click()
    assert w.watch.result.video.name == video.name and not w.job.isVisible()


def test_result_from_another_format_is_analyzed_again(qtbot, win, video, monkeypatch, answers):
    slow(monkeypatch).set()
    w = win()
    r = rich_result(video)
    r.video = probe(video)
    w.library.save(r)
    p = w.library.file(r.video.fingerprint)
    p.write_text(json.dumps(json.loads(p.read_text(encoding="utf-8")) | {"schema_version": 99}), encoding="utf-8")
    answers.reply = False
    w.home.open_path(video)
    qtbot.waitUntil(lambda: bool(answers.asked), timeout=5000)
    qtbot.wait(50)
    assert w.tabs.currentIndex() == HOME and w.home.analysis is None and '"schema_version": 99' in p.read_text(encoding="utf-8")
    answers.reply = True
    w.home.open_path(video)
    qtbot.waitUntil(lambda: w.tabs.currentIndex() == WATCH, timeout=8000)
    assert Library().load(r.video.fingerprint).schema_version == 1


def test_moved_video_is_found_by_its_content(qtbot, win, video, tmp_path, answers):
    w = win()
    old = shutil.copy(video, tmp_path / "old.mp4")
    r = rich_result(Path(old))
    r.video = probe(Path(old))
    w.library.save(r)
    moved = tmp_path / "새 폴더" / "new.mp4"
    moved.parent.mkdir()
    shutil.move(old, moved)
    fp = r.video.fingerprint
    w.home.refresh()
    assert w.home._row(w.library.get(fp)).tag == "영상 파일 없음"
    w.home.open_entry(fp)
    qtbot.waitUntil(lambda: w.tabs.currentIndex() == WATCH, timeout=8000)
    assert w.watch.video is None and "옮겨졌거나" in w.watch.notice.text.text()

    other = tmp_path / "other.mp4"
    write_video(other, 5, 6, fps=4, place=stretched(1280, 720))
    answers.reply = False
    w.home.relocate(fp, other)
    qtbot.waitUntil(lambda: answers.asked == ["다른 영상입니다"], timeout=5000)
    qtbot.waitUntil(lambda: w.home.opening is None, timeout=5000)
    w.home.relocate(fp, moved)
    qtbot.waitUntil(lambda: w.watch.video == moved, timeout=8000)
    assert fingerprint(moved) == fp and w.watch.result.video.name == "new.mp4" and Library().get(fp).path == str(moved)


@pytest.mark.parametrize("kind", ["broken", "small", "no_hud"])
def test_bad_videos_are_explained(qtbot, win, tmp_path, kind):
    p = tmp_path / f"{kind}.mp4"
    if kind == "broken":
        p.write_bytes(b"not a video")
    elif kind == "small":
        write_video(p, 5, 6, fps=4, place=stretched(640, 360))
    else:
        write_video(p, 0, 3, fps=4, place=stretched(1280, 720))
    w = win()
    w.home.open_path(p)
    qtbot.waitUntil(lambda: w.home.stack.currentIndex() == 2, timeout=180000)
    assert {"broken": "다른 재생기", "small": "720", "no_hud": "10명 상태 표시"}[kind] in w.home.why.text() and w.home.bad_name.text() == p.name


def test_broken_and_changed_packages(qtbot, win, data):
    for v in ("a-1", "a-2"):
        demo_package(registry_dir(), v)
    p = registry_dir() / "a-1" / "heroes.json"
    raw = p.read_bytes()
    p.unlink()
    p.write_bytes(raw.replace("아나".encode(), "안나".encode(), 1))  # 크기는 같고 내용만 다르다
    shutil.copytree(registry_dir() / "a-2", registry_dir() / "a-3")
    (registry_dir() / "a-3" / "hero_refs.npz").unlink()
    w = win()
    w.tabs.setCurrentIndex(MODELS)
    page = w.model_page
    assert page.list.count() == 2 and "a-3" in page.broken.text() and "영웅 기준 이미지" in page.broken.text()
    w.models.use("a-2")
    page.refresh()
    page._select("a-1")
    page.use()
    qtbot.waitUntil(lambda: page.task is None, timeout=5000)
    assert w.models.current.version == "a-2" and "다릅니다" in page.outcome.text() and page.list.count() == 1 and "a-1" in page.broken.text()
    page.check()
    qtbot.waitUntil(lambda: page.task is None, timeout=5000)
    assert "발행할 때와 같습니다" in page.outcome.text()


def test_switching_and_going_back(qtbot, win, monkeypatch):
    for v in ("a-1", "a-2"):
        demo_package(registry_dir(), v)
        time.sleep(1.1)  # 발행 시각은 초 단위라 순서를 분명히 한다
    w = win()
    w._opened(rich_result(), None, False)
    w.tabs.setCurrentIndex(MODELS)
    page = w.model_page
    assert w.models.current.version == "a-2" and not page.back_button.isVisible() and not page.use_button.isEnabled()
    page._select("a-1")
    page.use_button.click()
    qtbot.waitUntil(lambda: page.task is None, timeout=5000)
    assert Settings.load().model == "a-1" and w.home.model_name.text() == "a-1" and "a-2" in page.back_button.text()
    page.back_button.click()
    assert w.models.current.version == "a-2" and "되돌렸습니다" in page.outcome.text()
    empty = registry_dir().parent / "빈 폴더"
    empty.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(empty))
    page.bring_button.click()
    qtbot.waitUntil(lambda: page.task is None, timeout=5000)
    assert "들어 있는 폴더" in page.outcome.text()


def test_lost_model_stops_the_analysis(qtbot, win, video, pkg):
    w = win()
    shutil.rmtree(pkg.folder)
    w.models.reload()
    w.home.refresh()
    assert "쓸 수 없음" in w.home.model_name.text()
    w.home.open_path(video)
    qtbot.waitUntil(lambda: w.home.stack.currentIndex() == 2, timeout=8000)
    assert "다른 버전을 고른 뒤" in w.home.why.text()


def test_trying_the_commentary_model(qtbot, win, data):
    (data / "models" / "base" / "small").mkdir(parents=True)
    (data / "models" / "base" / "small" / "m.gguf").write_bytes(b"x")
    w = win()
    w.tabs.setCurrentIndex(MODELS)
    page = w.model_page
    page.preset.setCurrentIndex(page.preset.findData("cpu"))
    page.try_button.click()
    qtbot.waitUntil(lambda: w.llm.state is LlmState.ON and page.try_button.text() == "끄기", timeout=5000)
    assert FakeServer.made[-1].preset.id == "cpu" and Settings.load().preset == "cpu" and "켜져 있습니다" in page.state.text()
    page.try_button.click()
    qtbot.waitUntil(lambda: page.try_button.text() == "켜 보기", timeout=3000)
    assert not FakeServer.made[-1].running
    w.llm._make = lambda *a: FakeServer(*a, fail="CPU만 사용 (느림): 실행 파일 없음")
    page.try_button.click()
    qtbot.waitUntil(lambda: w.llm.state is LlmState.FAILED, timeout=3000)
    qtbot.waitUntil(lambda: "llama.cpp" in page.state.text(), timeout=3000)


def test_forget_leaves_the_video(qtbot, win, video, tmp_path, answers):
    mine = Path(shutil.copy(video, tmp_path / "mine.mp4"))
    w = win()
    r = rich_result(mine)
    r.video = probe(mine)
    w.library.save(r)
    w.home.refresh()
    w.home.forget(w.library.recent()[0])
    assert w.library.recent() == [] and not w.home.recent.isVisible()
    assert mine.is_file() and not w.library.file(r.video.fingerprint).exists()


def test_folder_without_videos_and_with_one(qtbot, win, tmp_path, video, monkeypatch):
    slow(monkeypatch)
    w = win()
    w.take([tmp_path])
    assert "영상이 없습니다" in w.note.text()
    shutil.copy(video, tmp_path / "one.mp4")
    w.take([tmp_path])
    qtbot.waitUntil(lambda: w.home.analysis is not None, timeout=5000)


@pytest.fixture()
def views(tmp_path, video):
    """내용이 조금씩 다른 영상 셋이 든 폴더."""
    folder = tmp_path / "경기"
    folder.mkdir()
    for n in "abc":
        (folder / f"{n}.mp4").write_bytes(video.read_bytes() + n.encode() * 64)
    (folder / "memo.txt").write_text("x", encoding="utf-8")
    return folder


def joined(monkeypatch, left_out: str | None = None):
    """영상마다 결과를 하나씩 주는 가짜 합치기. 받은 것은 calls에 남는다."""
    calls = []

    def fake(paths, readers, skill_number, *, progress, cancel, workers=None, cache=None):
        calls.append([p.name for p in paths])
        progress(0.3, "소리로 시점들의 시간을 맞추는 중")
        kept = [p for p in paths if p.name != left_out]
        results = {}
        for p in kept:
            r = rich_result(p)
            r.video, r.povs = probe(p), len(kept)
            results[str(p)] = r
        return Match(results, {str(p): p.stem for p in kept}, {str(p): "다른 경기의 영상입니다" for p in paths if p not in kept})

    monkeypatch.setattr(jobs, "analyze_match", fake)
    demo_package(registry_dir(), "2026.12.24-1")
    monkeypatch.setattr(Models, "part", lambda self, role: Path("n.onnx"))
    return calls


def test_a_folder_of_views_becomes_one_match(qtbot, win, views, monkeypatch):
    calls = joined(monkeypatch)
    w = win()
    w.take([views])
    qtbot.waitUntil(lambda: w.tabs.currentIndex() == WATCH, timeout=20000)
    assert calls == [["a.mp4", "b.mp4", "c.mp4"]] and w.watch.result.video.name == "a.mp4" and w.watch.result.povs == 3
    assert [e.name for e in w.library.recent()] == ["a.mp4", "b.mp4", "c.mp4"] and all(w.library.analyzed(e) for e in w.library.recent())
    w.tabs.setCurrentIndex(HOME)
    w.take([views])  # 다시 놓으면 합치지 않고 바로 연다
    qtbot.waitUntil(lambda: w.tabs.currentIndex() == WATCH, timeout=20000)
    assert len(calls) == 1


def test_a_video_of_another_match_is_named(qtbot, win, views, monkeypatch):
    calls = joined(monkeypatch, left_out="b.mp4")
    w = win()
    w.take(sorted(views.glob("*.mp4")))
    qtbot.waitUntil(lambda: w.tabs.currentIndex() == WATCH, timeout=20000)
    assert len(w.library.recent()) == 2 and any("b.mp4" in n and "다른 경기" in n for n in w.watch.result.notes)
    w.tabs.setCurrentIndex(HOME)
    w.take([views])
    qtbot.waitUntil(lambda: w.tabs.currentIndex() == WATCH, timeout=20000)
    assert len(calls) == 1


def test_views_need_the_model(qtbot, win, views):
    w = win()
    w.take([views])
    qtbot.waitUntil(lambda: w.home.stack.currentIndex() == 2, timeout=20000)
    assert "모델 화면" in w.home.why.text() and "영상 3개" in w.home.bad_name.text()


def test_model_page_module_is_quiet_without_models(qtbot, win):
    w = win()
    w.tabs.setCurrentIndex(MODELS)
    assert w.model_page.nothing.isVisible() and not w.model_page.way.isVisible() and model_page.ModelPage.busy(w.model_page) is None


def test_the_look_is_remembered(qtbot, win):
    from owc_core.ui import theme

    w = win()
    assert Settings.load().look == "system"
    menu = w.tabs.look_menu()
    assert ["✓" in a.text() for a in menu.actions()] == [False, False, True]
    next(a for a in menu.actions() if a.text().startswith("라이트")).trigger()
    assert not theme.DARK and theme.BG == look.LIGHT.bg and Settings.load().look == "light"
    assert w.close()
    theme.set_mode("dark")


def test_full_screen_leaves_only_the_video(qtbot, win, video):
    w = win()
    w._opened(rich_result(video), video, False)
    w.watch.toggle_full()
    assert w.isFullScreen() and not w.tabs.isVisible() and not w.head.isVisible()
    w.tabs.setCurrentIndex(HOME)  # 다른 화면으로 가면 저절로 끝난다
    assert not w.isFullScreen() and w.tabs.isVisible() and w.head.isVisible() and not w.watch.is_full


def test_cards_have_pictures(qtbot, win, video):
    w = win()
    r = rich_result(video)
    r.video = probe(video)
    w.library.save(r)
    w.home.refresh()
    fp = r.video.fingerprint
    qtbot.waitUntil(lambda: w.home._picture(fp) is not None, timeout=8000)
    f = w.home.thumbs.file(fp)
    assert f.is_file() and f.parent.name == "thumbs" and w.home.recent.item(0).toolTip().startswith(video.name)
    row = w.home._row(w.library.get(fp))
    assert row.badges[0] == ("분석됨", "GOOD") and "해설 " in row.badges[1][0]
    w.home.thumbs.forget(fp)
    assert not f.exists()


def test_empty_hero_names_are_explained(win, video):
    demo_package(registry_dir(), "a-1")
    w = win()
    r = rich_result(video)
    r.model_version = None
    for f in r.frames:
        f.slots = [s.model_copy(update={"hero": None}) for s in f.slots]
    w._show(r, video, True)
    assert "영웅" in w.watch.notice.text.text() and w.watch.notice.act.text() == "다시 분석"
    assert "궁극기" in w.home.model_about.text()
    w.unexpected()
    assert "문제가 생겨" in w.note.text()


def test_a_broken_date_in_the_list_does_not_stop_the_window(win):
    lib = Library()
    r = rich_result()
    lib.save(r)
    lib.get(r.video.fingerprint).analyzed_at = "깨짐"
    lib._write()
    assert win().home.recent.count() == 1

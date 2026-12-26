"""큰 창: 화면 불러오기, 옮겨 다니기, 끝내기."""

from __future__ import annotations

import sys

import pytest
from owc_trainer.ui import main_window
from owc_trainer.ui.main_window import MainWindow, NotReady
from owc_trainer.ui.pages import Page


class One(Page):
    job, ok = None, True

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self.log = []

    def enter(self, video=None):
        self.log.append(("enter", video))

    def leave(self):
        self.log.append(("leave",))
        return self.ok

    def busy(self):
        return self.job

    def stop(self):
        self.log.append(("stop",))


class Two(One):
    pass


class Broken(Page):
    def __init__(self, store, parent=None):
        raise RuntimeError("시험용 오류")


class BadEnter(One):
    def enter(self, video=None):
        raise RuntimeError("시험용 오류")


@pytest.fixture
def window(qtbot, store, monkeypatch):
    here = __name__
    pages = [("하나", f"{here}:One"), ("둘", f"{here}:Two"), ("없음", "owc_trainer.ui.not_yet_page:X"), ("깨짐", f"{here}:Broken"), ("오류", f"{here}:BadEnter")]
    monkeypatch.setattr(main_window, "PAGES", pages)
    w = MainWindow(store)
    qtbot.addWidget(w)
    w.show()
    yield w
    for p in w.pages.values():
        p.job, p.ok = None, True
    w.close()


def test_pages_load_only_when_picked(window):
    assert [window.nav.item(i).text() for i in range(window.nav.count())] == ["하나", "둘", "없음", "깨짐", "오류"]
    assert list(window.pages) == ["하나"] and window.pages["하나"].log == [("enter", None)]
    window.nav.setCurrentRow(1)
    assert list(window.pages) == ["하나", "둘"] and window.stack.currentWidget() is window.pages["둘"]
    assert window.pages["하나"].log[-1] == ("leave",)


def test_go_and_message(window):
    one = window.pages["하나"]
    one.message.emit("안녕하세요")
    assert window.toast.text() == "안녕하세요"
    one.go.emit("둘", "v1")
    assert window.current == "둘" and window.nav.currentItem().text() == "둘"
    assert window.pages["둘"].log == [("enter", "v1")]
    one.go.emit("그런 화면 없음", "v1")
    assert window.current == "둘"


def test_a_page_can_refuse_to_leave(window):
    window.pages["하나"].ok = False
    window.nav.setCurrentRow(1)
    assert window.current == "하나" and window.nav.currentRow() == 0
    assert not window.close()


def test_missing_and_broken_pages_do_not_stop_the_program(window):
    for name in ("없음", "깨짐"):
        window.open(name)
        page = window.pages[name]
        assert isinstance(page, NotReady) and window.stack.currentWidget() is page
        texts = [w.text() for w in page.findChildren(main_window.label("").__class__)]
        assert any("준비 중" in t for t in texts) and not any("Error" in t or "시험용" in t for t in texts)
    window.open("오류")
    assert "문제가 생겼습니다" in window.toast.text()
    window.open("하나")
    assert window.current == "하나"


def test_retry_loads_the_page_once_it_exists(window, monkeypatch):
    window.open("없음")
    monkeypatch.setattr(main_window, "PAGES", [(n, f"{__name__}:Two" if n == "없음" else t) for n, t in main_window.PAGES])
    window._reload("없음")
    assert isinstance(window.pages["없음"], Two) and window.stack.currentWidget() is window.pages["없음"]


def test_closing_asks_while_a_job_runs(window, monkeypatch):
    asked = []
    answer = [False]
    monkeypatch.setattr(main_window, "ask", lambda *a: (asked.append(a[2]), answer[0])[1])
    window.open("둘")
    window.pages["하나"].job = "영상 분석 (2개)"
    window._show_running()
    assert "영상 분석 (2개)" in window.running.text()
    assert not window.close() and "영상 분석 (2개)" in asked[0]
    assert ("stop",) not in window.pages["하나"].log
    answer[0] = True
    assert window.close()
    assert window.pages["하나"].log[-1] == ("stop",) and window.pages["둘"].log[-1] == ("stop",)


def test_backup_is_made_at_start(window, store, qtbot):
    qtbot.waitUntil(lambda: any((store.folder / "backup").glob("trainer-*.sqlite")), timeout=5000)


def test_program_starts_and_writes_a_log(qapp, monkeypatch, tmp_path):
    """실제 화면 목록으로 켜 본다. 다른 담당의 화면이 없어도 켜져야 한다."""
    from owc_trainer import app

    seen = {}

    def run():
        w = next(x for x in qapp.topLevelWidgets() if isinstance(x, MainWindow) and x.isVisible())
        seen["pages"] = [w.nav.item(i).text() for i in range(w.nav.count())]
        sys.excepthook(ValueError, ValueError("시험용"), None)
        seen["message"] = w.toast.text()
        w.close()
        return 0

    monkeypatch.setattr(app.QApplication, "exec", staticmethod(run))
    hook = sys.excepthook
    assert app.main() == 0 and sys.excepthook is hook
    assert seen["pages"][:2] == ["영상", "화면 인식"] and "시험용" not in seen["message"]
    text = (tmp_path / "data/cache/logs/trainer.log").read_text(encoding="utf-8")
    assert "시작" in text and "시험용" in text
    for h in list(app.log.handlers):
        app.log.removeHandler(h)
        h.close()


def test_data_folder_inside_the_project_is_refused(qapp, monkeypatch):
    from owc_core.paths import PROJECT_ROOT
    from owc_trainer import app

    told = []
    monkeypatch.setattr(app.QMessageBox, "critical", staticmethod(lambda *a: told.append(a[2])))
    monkeypatch.setenv("OWC_DATA_DIR", str(PROJECT_ROOT / "data"))
    assert app.main() == 1 and "프로젝트 폴더 안" in told[0]

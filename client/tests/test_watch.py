"""재생 화면: 상황판, 타임라인, 코칭 카드, 해설 만들기, 이름 고치기, 내보내기."""

import threading
import time

import numpy as np
import pytest
from fakes import FakeServer, long_result, rich_result
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from owc_client.library import Library
from owc_client.llm import LlmManager, LlmState
from owc_client.models import Models, Writer, writers
from owc_client.settings import Settings
from owc_client.ui.board import Board
from owc_client.ui.dialogs import ExportDialog, RenameDialog, WriterDialog
from owc_client.ui.timeline import LEFT, RIGHT, Timeline
from owc_client.ui.watch import WatchPage
from owc_core.commentary.server import LlmError
from owc_core.heroes import default_table
from owc_core.schema import CommentaryKind, CommentarySource, HealthSlot, HealthTrack, StatusKind, StatusSpan
from owc_core.ui import theme

MODEL = Writer("base:x", "시험 모델", "", None, None)


@pytest.fixture()
def page(qtbot, themed):
    w = WatchPage(Library(), Models(Settings()), LlmManager(FakeServer))
    qtbot.addWidget(w)
    w.resize(1280, 676)
    w.show()
    yield w
    w.shut()


def test_health_moves_between_full_reads(qtbot, themed):
    r = rich_result()
    f = next(f for f in r.frames if f.t >= 10 and f.hud and f.slots[2].seen and f.slots[2].alive)
    k, still = int(f.t * 20 + 1e-6), [HealthSlot() for _ in range(9)]
    line = HealthSlot(at=[k, k + 2, k + 4, k + 6], hp=[900, 640, 0, -1])
    r = r.model_copy(update={"health": HealthTrack(hz=20.0, slots=[*still[:2], line, *still[2:]])})
    b = Board()
    qtbot.addWidget(b)
    b.set_result(r, default_table())
    seen = []
    for i in range(4):
        b.show_at(f.t + 0.1 * i + 0.01)
        seen.append((b.cells[2].view.hp, b.cells[2].view.alive))
    assert seen == [(0.9, True), (0.64, True), (0.0, False), (f.slots[2].hp, True)]
    assert b.cells[2].view.hero and b.cells[3].view.hp == f.slots[3].hp


def test_board_shows_only_what_was_read(qtbot, themed):
    b = Board()
    qtbot.addWidget(b)
    b.set_result(rich_result(), default_table())
    b.show_at(5.0)
    assert (b.cells[7].view.hero, b.cells[7].view.charge, b.cells[8].view.health) == (None, "모름", "체력 모름")
    assert b.head.view.score is None and b.head.view.goal == "" and b.cells[2].view.pov
    b.show_at(9.0)  # 확대 화면: 안 보이는 칸만 흐리다
    assert [c.slot for c in b.cells if c.view.dim] == [0, 1, 8, 9] and "확대 화면" in b.head.view.status
    assert "초 전 값" in b._about(0) and "초 전 값" not in b._about(4)
    b.show_at(27.0)
    assert [c.slot for c in b.cells if c.view.health == "사망"] == [1, 5, 8, 9] and b.head.view.alive == (4, 2)
    b.show_at(36.0)  # 상태 표시가 없는 화면: 마지막 값을 흐리게 남긴다
    assert all(c.view.dim and c.view.hero for c in b.cells) and b.head.view.warn and "2초 전 값" in b.head.view.status
    assert not any(c.view.pov for c in b.cells)
    b.show_at(39.0)
    assert "화면 멈춤" in b.head.view.status
    b.show_at(42.0)
    assert b.head.view.goal == "거점이 열릴 때까지 2초" and b.head.view.score == (1, 0) and b.head.view.points[0] == "62%"
    b.show_at(58.0)
    assert b.head.view.goal == "거점은 레드가 차지" and b.head.view.overtime
    b.show_at(1.0)  # 처음부터 경기 화면이 아닌 곳
    assert all(c.view.hero is None and c.view.ult is None for c in b.cells) and "경기 화면이 아님" in b.head.view.status


def mouse(w, kind, x, y, button=Qt.MouseButton.LeftButton):
    p = QPointF(x, y)
    QApplication.sendEvent(w, QMouseEvent(kind, p, w.mapToGlobal(p), button, button, Qt.KeyboardModifier.NoModifier))


def test_timeline_explains_and_seeks(qtbot, themed):
    w, got = Timeline(), []
    qtbot.addWidget(w)
    w.resize(1000, w.height())
    w.set_result(rich_result(), default_table())
    w.seek.connect(got.append)
    w.show()
    for t in (0.0, 13.7, 60.0):
        assert w.time_of(w.x_of(t)) == pytest.approx(t)
    text = w.about(w.x_of(20.7), LEFT[0] + 2)
    assert "BLUEBERRY 1인칭" in text and "교전 1" in text and "블루 승" in text and "LANTERN(라인하르트) 궁극기 사용" in text and "PEBBLE" not in text
    assert "블루 LANTERN(라인하르트) → 레드 PEBBLE(키리코) · 기본 공격" in w.about(w.x_of(21.0), RIGHT[0] + 2)
    assert "경기 시간이 끊긴 곳" in w.about(w.x_of(41.0), 40) and "점수 1 : 0" in w.about(w.x_of(41.0), 40)
    assert "멈추고 설명하는" in w.about(w.x_of(39.0), 40) and "자유 시점" in w.about(w.x_of(35.0), 20)
    mouse(w, QEvent.Type.MouseButtonPress, w.x_of(10), 40)
    mouse(w, QEvent.Type.MouseMove, w.x_of(30), 40)
    w.set_time(3.0)  # 끄는 동안에는 재생 위치가 바늘을 빼앗지 않는다
    qtbot.waitUntil(lambda: len(got) == 2, timeout=1000)
    mouse(w, QEvent.Type.MouseButtonRelease, w.x_of(50), 40)
    assert got == pytest.approx([10, 30, 50], abs=0.1)
    mouse(w, QEvent.Type.MouseMove, 5, 40, Qt.MouseButton.NoButton)
    assert w.about(5, 40) == ""


def test_cards_captions_and_time_move_together(qtbot, page, video):
    r = rich_result(video)
    page.show_result(r, video)
    qtbot.waitUntil(lambda: page.player.duration > 11, timeout=8000)
    assert page.player.isVisible() and not page.player.slider.isVisible() and page.coach.count == 5
    page.go(7.5)
    assert page.coach._now.item.start == 7.0 and page.board._t == pytest.approx(7.5, abs=0.05)
    call = next(c for c in r.commentary if c.kind is CommentaryKind.CALL)
    page._tick(call.start + 0.1)
    assert page.player.view.caption.text() == call.text and page.source.text() == "해설: 규칙"
    page.captions.setChecked(False)
    assert page.player.view.caption.isHidden()
    page.captions.setChecked(True)
    assert not page.player.view.caption.isHidden()
    page.coach.shown[0].clicked.emit(7.0)
    assert page.player.position == pytest.approx(7.0, abs=0.05)
    qtbot.keyClick(page, Qt.Key.Key_Right)
    assert page.player.position > 11
    page.captions.setFocus()
    qtbot.mouseClick(page.coach.make_button, Qt.MouseButton.RightButton)
    assert not page.coach.make_button.hasFocus()  # 누른 단추가 스페이스 키를 가로채지 않는다


def test_choose_whose_coaching(qtbot, page):
    page.show_result(rich_result(), None)
    c = page.coach
    assert c.who.currentText() == "시점을 따라가기" and len(c.shown) == 5
    page._tick(10.0)
    page.board.follow.emit(0)
    assert c.who.currentText() == "LANTERN (블루)" and [x.item.target_slot for x in c.shown] == [0, 0]
    page.board.follow.emit(8)
    assert c.shown == [] and "시점이 나오지 않습니다" in c.empty_text.text() and c.empty.isVisible()
    page.board.follow.emit(7)
    assert "4초도 이어지지" in c.empty_text.text()
    c.who.setCurrentIndex(0)
    assert len(c.shown) == 5 and not c.empty.isVisible()


def test_missing_video_still_shows_the_analysis(qtbot, page, tmp_path):
    r = rich_result(tmp_path / "gone.mp4")
    page.show_result(r, tmp_path / "gone.mp4")
    assert page.no_video.isVisible() and not page.player.isVisible() and "gone.mp4" in page.no_video_text.text()
    with qtbot.waitSignal(page.locate) as got:
        page.notice.act.click()
    assert got.args == ["demo"]
    page.go(27.0)
    assert page.board.head.view.alive == (4, 2)
    qtbot.keyClick(page, Qt.Key.Key_Left)
    assert page._t == 22.0


def test_asks_to_analyze_again_with_another_model(qtbot, page, pkg, video):
    page.models.reload()
    page.show_result(rich_result(video), video)
    assert "demo-1" in page.notice.text.text() and page.notice.isVisible()
    with qtbot.waitSignal(page.again) as got:
        page.notice.act.click()
    assert got.args == [str(video)]
    r = rich_result(video)
    r.model_version = "demo-1"
    page.show_result(r, video, fresh=True)
    assert page.notice.text.text().startswith("알아둘 점 2개 · 궁극기") and page.notes_button.text() == "알아둘 점 2"


def bare(video=None):
    r = rich_result(video)
    r.commentary = []
    return r


def test_making_commentary_with_a_model(qtbot, page, video):
    r = bare(video)
    page.show_result(r, video)
    assert page.coach.make_button.text() == "해설 만들기" and "아직 해설이 없습니다" in page.coach.empty_text.text()
    page.write(MODEL)
    assert page.busy() and page.coach.working.isVisible()
    qtbot.waitUntil(lambda: page.task is None, timeout=8000)
    assert r.commentary and all(c.source is CommentarySource.MODEL for c in r.commentary)
    assert page.llm.state is LlmState.OFF and not FakeServer.made[-1].running
    assert Library().load("demo").commentary == r.commentary and page.coach.make_button.text() == "다시 만들기"


def test_stopping_keeps_the_old_commentary(qtbot, page):
    r = rich_result()
    before = [c.text for c in r.commentary]
    page.show_result(r, None)
    wait = threading.Event()
    page.llm._make = lambda *a: FakeServer(*a, wait=wait)
    page.write(MODEL)
    assert page.items == [] and page.coach.shown == []
    qtbot.waitUntil(FakeServer.called, timeout=5000)
    page.stop_writing()  # 답을 기다리는 중에도 바로 멈춘다
    qtbot.waitUntil(lambda: page.task is None, timeout=3000)
    assert not any("멈춰" in n for n in r.notes)
    assert [c.text for c in page.items] == before and [c.text for c in r.commentary] == before and page.llm.state is LlmState.OFF


def test_opening_another_video_while_writing(qtbot, page):
    first = bare()
    page.show_result(first, None)
    page.llm._make = lambda *a: FakeServer(*a, wait=threading.Event())
    page.write(MODEL)
    qtbot.waitUntil(FakeServer.called, timeout=5000)
    second = rich_result()
    page.show_result(second, None)
    qtbot.wait(100)
    assert page.task is None and page.items == second.commentary and not FakeServer.made[-1].running


def test_broken_model_offers_rules(qtbot, page):
    r = bare()
    page.show_result(r, None)
    page.llm._make = lambda *a: FakeServer(*a, fail="NVIDIA GPU: 서버가 바로 꺼졌습니다")
    page.write(MODEL)
    qtbot.waitUntil(lambda: page.task is None, timeout=5000)
    assert "그래픽 메모리" in page.notice.text.text() and page.llm.state is LlmState.FAILED
    page.notice.act.click()
    qtbot.waitUntil(lambda: page.task is None and bool(r.commentary), timeout=5000)
    assert all(c.source is CommentarySource.RULE for c in r.commentary)
    page.llm._make = lambda *a: FakeServer(*a, answers=("좋은 자리입니다.", LlmError("ReadTimeout")))
    page.write(MODEL)
    qtbot.waitUntil(lambda: page.task is None, timeout=5000)
    assert "도중에 멈춰" in page.notice.text.text() and {c.source for c in r.commentary} == set(CommentarySource) - {CommentarySource.HUMAN}


def test_fixing_a_name_reaches_everything(qtbot, page):
    r = rich_result()
    page.show_result(r, None)
    page._tick(50.5)
    page.fix_name(r.rosters[0], 0, "LAMP", True)
    assert page.board.cells[0].view.name == "LAMP" and page.coach._now.who == "LAMP(라인하르트)"
    assert page.coach.who.findText("LAMP (블루)") > 0 and "LAMP 1인칭" in page.timeline.about(page.timeline.x_of(50), 20)
    saved = Library().load("demo")
    assert saved.rosters[0].names[0] == "LAMP" and not any("LANTERN" in c.text for c in saved.commentary)
    assert Library().get("demo").renames[0].name == "LAMP"


def test_name_fixed_while_writing_reaches_late_sentences(qtbot, page):
    r, wait = bare(), threading.Event()
    page.show_result(r, None)
    page.llm._make = lambda *a: FakeServer(*a, answers=("LANTERN 선수가 앞에 섭니다.",), wait=wait)
    page.write(MODEL)
    qtbot.waitUntil(FakeServer.called, timeout=5000)
    page.fix_name(r.rosters[0], 0, "LAMP", True)
    wait.set()
    qtbot.waitUntil(lambda: page.task is None, timeout=5000)
    assert r.commentary and all(c.text == "LAMP 선수가 앞에 섭니다." for c in r.commentary)


def test_dialogs(qtbot, page, tmp_path):
    r = rich_result()
    page.show_result(r, None)
    options = [*writers(None), MODEL]
    d = WriterDialog(page, options, options[0], "cpu", 12, True)
    assert d.writer is options[0] and d.way.isHidden() and d.preset.currentData() == "cpu"
    d.group.button(1).setChecked(True)
    assert d.writer is MODEL and not d.way.isHidden()
    from owc_client.names import same_name, sentences_with

    places = same_name(r, r.rosters[0], 0)
    d = RenameDialog(page, "블루 1번 선수", "LANTERN", ["MAPLE"], lambda new: [t for _, t in sentences_with(r, page.items, places, new)])
    assert not d.ok.isEnabled() and d.sentences.isChecked() and "문장 " in d.sentences.text()
    d.name.setText(" LAMP ")
    assert d.ok.isEnabled() and d.text == "LAMP" and "LAMP" in d.sample.text()
    d.name.setText("MAPLE")
    assert "이미 있습니다" in d.warn.text()
    d = ExportDialog(page, Settings(), has_commentary=False)
    assert not d.srt.isEnabled() and d.ok.isEnabled() and d.folder.name == "exports"
    d.report.setChecked(False)
    assert not d.ok.isEnabled()


def test_export_files(qtbot, page, tmp_path):
    page.show_result(rich_result(), None)
    out = page.export(tmp_path, True, [CommentaryKind.CALL])
    assert [p.name for p in out] == ["demo.리포트.html", "demo.해설.srt"] and out[1].read_bytes().startswith(b"\xef\xbb\xbf1")
    assert "저장했습니다" in page.notice.text.text()
    (tmp_path / "파일").write_text("x")
    assert page.export(tmp_path / "파일", True, []) == [] and "저장하지 못했습니다" in page.notice.text.text()


def test_updates_stay_fast_on_a_long_match(qtbot, themed, page):
    """15분, 화면 1,800장, 사건 500개."""
    r = long_result()
    assert (len(r.frames), len(r.events)) == (1800, 500)
    page.resize(1920, 1030)
    page.show_result(r, None)
    took = []
    for t in np.random.default_rng(1).uniform(0, 900, 120):
        a = time.perf_counter()
        page.board.show_at(float(t))
        page.timeline.set_time(float(t))
        QApplication.processEvents()
        took.append((time.perf_counter() - a) * 1000)
    # 다른 작업이 컴퓨터를 함께 쓸 때 한두 번 튀는 것은 빼고 본다
    assert np.median(took) < 10, np.percentile(took, [50, 95])


def test_every_moment_can_be_drawn(qtbot, page):
    page.show_result(rich_result(), None)
    for t in range(0, 60, 3):
        page._tick(float(t))
        assert not page.grab().isNull()
    mouse(page.timeline, QEvent.Type.MouseMove, 300, 60, Qt.MouseButton.NoButton)


def test_hiding_the_side_and_full_screen(qtbot, page, video):
    page.show_result(rich_result(video), video)
    asked = []
    page.full.connect(lambda on: (asked.append(on), page.set_full(on)))
    qtbot.keyClick(page, Qt.Key.Key_T)
    assert not page.side.isVisible() and "보이기" in page.side_button.toolTip()
    qtbot.keyClick(page, Qt.Key.Key_T)
    assert page.side.isVisible()
    qtbot.keyClick(page, Qt.Key.Key_F)
    assert page.is_full and not page.side.isVisible() and page.dock.isVisible()
    page._tick(next(c for c in page.items if c.kind is CommentaryKind.CALL).start + 0.1)
    assert page.player.view.caption.geometry().bottom() < page.dock.y()  # 떠 있는 조작 줄이 자막을 가리지 않는다
    page.player.play()
    qtbot.waitUntil(lambda: page.player.playing, timeout=5000)
    page._doze()
    assert not page.dock.isVisible()
    mouse(page.player.view.viewport(), QEvent.Type.MouseMove, 50, 50, Qt.MouseButton.NoButton)
    assert page.dock.isVisible()
    qtbot.keyClick(page, Qt.Key.Key_Escape)
    assert not page.is_full and page.side.isVisible() and page.dock.parent() is page.stage and asked == [True, False]
    page.show_result(rich_result(), None)
    qtbot.keyClick(page, Qt.Key.Key_F)
    assert asked == [True, False]  # 영상이 없으면 넓힐 것이 없다


def test_letter_keys_work_with_the_korean_layout(qtbot, page, video):
    page.show_result(rich_result(video), video)
    qtbot.keyClick(page, Qt.Key.Key_C)
    assert not page.captions.isChecked()
    QApplication.sendEvent(page, QKeyEvent(QEvent.Type.KeyPress, 0x314A, Qt.KeyboardModifier.NoModifier, "ㅊ"))
    assert page.captions.isChecked()
    qtbot.keyClick(page, Qt.Key.Key_M)
    assert page.player.audio.isMuted()


def test_everything_is_drawn_again_in_the_other_look(qtbot, page):
    """라이트와 다크를 오가면 미리 그려 둔 그림까지 새 색으로 바뀐다."""
    page.show_result(rich_result(), None)
    page.go(20.0)
    spots = {"board": page.board.cells[0], "head": page.board.head, "timeline": page.timeline, "card": page.coach.shown[0]}
    shots = {}
    for mode in ("dark", "light", "dark"):
        theme.set_mode(mode)
        new = {k: w.grab().toImage() for k, w in spots.items()}
        if mode == "light":
            assert all(new[k] != shots[k] for k in spots)
        elif shots:
            assert all(new[k] == first[k] for k in spots)
        else:
            first = new
        shots = new


def test_kinds_of_health_look_different(qtbot, themed):
    from owc_core.ui import theme

    r = rich_result()
    f = next(f for f in r.frames if f.t >= 10 and f.hud and f.slots[2].seen and f.slots[2].alive)
    line = HealthSlot(at=[int(f.t * 20 + 1e-6)], hp=[1000], pools=[(300, 200, 100)])
    still = [HealthSlot() for _ in range(9)]
    b = Board()
    qtbot.addWidget(b)
    b.set_result(r.model_copy(update={"health": HealthTrack(hz=20.0, slots=[*still[:2], line, *still[2:]])}), default_table())
    b.show_at(f.t)
    b.resize(420, 420)
    b.show()
    image = b.cells[2].grab().toImage()
    seen = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    assert {theme.ARMOR.lower(), theme.SHIELD.lower(), theme.OVER.lower()} <= seen
    assert all(x in b._about(2) for x in ("방어구", "보호막", "추가 체력"))


def test_keys_move_between_fights_and_repeat(qtbot, page, video):
    r = rich_result(video)
    fights = [s for s in r.segments if s.kind.value == "fight"]
    said = []
    page.message.connect(said.append)
    page.show_result(r, video)
    qtbot.waitUntil(lambda: page.player.duration > 11, timeout=8000)
    page.go(0)
    qtbot.keyClick(page, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    assert page._t == pytest.approx(7.0, abs=0.05)
    qtbot.keyClick(page, Qt.Key.Key_BracketRight)
    assert page.player.media.playbackRate() == 1.25 and said[-1] == "재생 속도 1.25배"
    fights[0].start, fights[0].end = 2.0, 6.0
    page.go(0)
    qtbot.keyClick(page, Qt.Key.Key_Down)
    assert page._t == pytest.approx(2.0, abs=0.05)
    qtbot.keyClick(page, Qt.Key.Key_R)
    assert page._looping and page.player._range == (2.0, 6.0) and page.player.playing
    page.player.pause()
    qtbot.keyClick(page, Qt.Key.Key_Right)  # 교전 밖으로 나가면 반복을 그만둔다
    assert not page._looping and page.player._range is None and page._t > 6


def test_last_place_is_kept(qtbot, page, video):
    r = rich_result()
    page.show_result(r, None)
    page.go(30.0)
    page.show_result(rich_result(), None)
    assert page._t == 30.0 and Settings.load().places == {r.video.fingerprint: 30.0}
    page.show_result(rich_result(), None, fresh=True)
    assert page._t == 0.0


def test_video_end_stays_on_last_picture(qtbot, page, video):
    page.show_result(rich_result(video), video)
    p = page.player
    qtbot.waitUntil(lambda: p.duration > 11, timeout=8000)
    p.seek(p.duration - 0.6)
    p.play()
    qtbot.waitUntil(lambda: not p.playing, timeout=5000)
    qtbot.wait(100)
    assert p.position > p.duration - 0.5 and page._t > p.duration - 0.5
    p.play()
    assert p.playing and p.position < 1


def test_ready_ults_are_counted(qtbot, themed):
    b, r = Board(), rich_result()
    qtbot.addWidget(b)
    b.set_result(r, default_table())
    b.show_at(5.0)
    f = next(f for f in r.frames if f.t == 5.0)
    left, right = ([s.ult for s in f.slots[a:a + 5]] for a in (0, 5))
    assert b.head.view.ults == (str(sum(u >= 100 for u in left)), f"{sum(u is not None and u >= 100 for u in right)}+")


def test_temporary_health_raises_the_maximum_on_the_board(qtbot, themed):
    """추가 체력 87이 생긴 525짜리 영웅은 612/612로 보인다."""
    r = rich_result()
    f = next(f for f in r.frames if f.t >= 10 and f.hud and f.slots[2].seen and f.slots[2].alive)
    k = int(f.t * 20 + 1e-6)
    line = HealthSlot(at=[k, k + 2], hp=[1000, 933], pools=[(0, 0, 142), (0, 0, 0)], full=[612, 525])
    still = [HealthSlot() for _ in range(9)]
    b = Board()
    qtbot.addWidget(b)
    b.set_result(r.model_copy(update={"health": HealthTrack(hz=20.0, slots=[*still[:2], line, *still[2:]])}), default_table())
    b.show_at(f.t)
    assert b.cells[2].view.health == "612/612" and "추가 체력 85 포함" in b._about(2)
    b.show_at(f.t + 0.12)
    assert b.cells[2].view.health == "490/525"


def test_stuns_and_bans_are_shown(qtbot, themed):
    from owc_client.export.report import build_report
    from owc_client.ui.look import banned
    from owc_client.ui.timeline import RIGHT, Timeline

    r = rich_result()
    f = next(f for f in r.frames if f.t >= 10 and f.hud and f.slots[6].seen and f.slots[6].alive)
    kinds = (StatusKind.SLEEP, StatusKind.ANTIHEAL)
    r = r.model_copy(update={"statuses": [StatusSpan(start=f.t, end=f.t + 0.4, slot=6, kind=k) for k in kinds]})
    b = Board()
    qtbot.addWidget(b)
    b.set_result(r, default_table())
    b.resize(420, 420)
    b.show()
    b.show_at(f.t + 0.1)
    assert b.cells[6].view.status == kinds and "수면" in b.cells[6].accessibleName()
    assert all(x in b._about(6) for x in ("잠들어", "힐밴"))
    image = b.cells[6].grab().toImage()
    seen = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    assert {theme.WARN.lower(), banned()} <= seen
    b.show_at(f.t + 0.45)
    assert b.cells[6].view.status == ()

    line = Timeline()
    qtbot.addWidget(line)
    line.resize(900, line.height())
    line.set_result(r, default_table())
    about = line.about(line.x_of(f.t + 0.2), RIGHT[0] + 3)
    assert "수면 0.4초" in about and "치유 차단 0.4초" in about
    assert "수면 1, 치유 차단 1" in build_report(r, default_table())


def test_nano_is_shown_in_green(qtbot, themed):
    from owc_client.export.report import build_report

    r = rich_result()
    f = next(f for f in r.frames if f.t >= 10 and f.hud and f.slots[2].seen and f.slots[2].alive)
    r = r.model_copy(update={"statuses": [StatusSpan(start=f.t, end=f.t + 7, slot=2, kind=StatusKind.BOOST, by=4)]})
    b = Board()
    qtbot.addWidget(b)
    b.set_result(r, default_table())
    b.resize(420, 420)
    b.show()
    b.show_at(f.t + 0.1)
    assert "나노" in b.cells[2].accessibleName() and "나노 강화제를 받았습니다" in b._about(2)
    image = b.cells[2].grab().toImage()
    assert theme.GOOD.lower() in {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    line = Timeline()
    qtbot.addWidget(line)
    line.resize(900, line.height())
    line.set_result(r, default_table())
    assert "나노 강화제 7.0초" in line.about(line.x_of(f.t + 0.5), LEFT[0] + 3)
    assert "나노 강화제 1" in build_report(r, default_table())


def test_first_person_hides_what_the_player_cannot_see(page, qtbot):
    """1인칭으로 바꾸면 적의 체력과 남의 스킬이 사라지고, 적의 궁극기는 어림한 값이 된다. 우리 팀은 그대로다."""
    from owc_core.ultguess import SEEN, UltModel

    r = rich_result()
    page.show_result(r, None)
    model = UltModel({k: [1.0] * len(SEEN) for k in ("tank", "damage", "support")}, {}, 0.25)
    page.board.set_result(r, default_table(), model)
    t = next(f.t for f in r.frames if f.t > 15 and f.hud and r.view_at(f.t) and r.view_at(f.t).pov is not None and all(s.alive for s in f.slots))
    page.board.show_at(t)
    me = r.view_at(t).pov
    foes = [i for i in range(10) if (i < 5) != (me < 5)]
    before = {i: page.board.cells[i].view for i in range(10)}
    assert all(before[i].hp is not None and before[i].guess is None for i in foes)
    page.show_sight(1)
    after = {i: page.board.cells[i].view for i in range(10)}
    assert all(after[i].hp is None and after[i].guess is not None and not after[i].status for i in foes)
    assert all(after[i] == before[i] for i in range(10) if i not in foes)
    assert "약" in after[foes[0]].charge and "숨겼습니다" in page.board._about(foes[0])
    assert all(w.isHidden() == (w.slot != me) for w in page.skills.rows) or not page.skills.isVisible()
    page.board.grab()
    page.show_sight(0)
    assert {i: page.board.cells[i].view for i in range(10)} == before

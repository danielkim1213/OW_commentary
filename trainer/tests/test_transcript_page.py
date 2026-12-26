from __future__ import annotations

import threading

import pytest
from owc_core.fixtures.demo import demo_analysis
from owc_core.ui import theme
from owc_core.video import probe
from owc_trainer.speech import asr
from owc_trainer.speech.draft import reasons
from owc_trainer.speech.glossary import load_terms
from owc_trainer.speech.model import Cue, Source, Track, Word, load_draft
from owc_trainer.store import Store, VideoItem
from owc_trainer.ui import transcript_page as tp
from owc_trainer.ui.speech_glossary import GlossaryDialog
from owc_trainer.ui.speech_region import RegionDialog
from owc_trainer.ui.transcript_page import TranscriptPage
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QTextCursor

K = Qt.Key
C, A = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.AltModifier
SRT = [
    (18.5, 21.5, "키리코가 먼저 잡혔습니다"), (24.5, 28.0, "이럴 때는 켄지가 혼자 들어가지 말고 기다려야 합니다"),
    (30.0, 33.0, "켄지가 다시 살아났습니다"), (48.5, 52.0, "아나가 잡히면서 블루가 밀리고 있습니다"),
]


def stamp(t: float) -> str:
    return f"00:00:{int(t):02d},{round(t % 1 * 1000):03d}"


def write_srt(path, rows, shift=0.0):
    path.write_text("\n\n".join(f"{n}\n{stamp(a + shift)} --> {stamp(b + shift)}\n{s}" for n, (a, b, s) in enumerate(rows, 1)),
        encoding="utf-8")
    return path


def words(a, b, text, p=0.9):
    ws = text.split()
    return [Word(start=a + (b - a) * i / len(ws), end=a + (b - a) * (i + 1) / len(ws), text=w, p=p) for i, w in enumerate(ws)]


def fake_asr(path, hints, progress, cancel, **_kw) -> Track:
    progress(0.5, "받아쓰는 중")
    rows = [(a, b, s.replace("아나가", "아니가")) for a, b, s in SRT] + [(55.0, 58.0, "이 말은 자막에 없습니다")]
    return Track(id="asr", source=Source.ASR, name="음성 인식", human=False,
        cues=[Cue(start=a, end=b, text=s, words=words(a, b, s)) for a, b, s in rows])


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    from owc_core.fixtures.synth import stretched, write_video

    return write_video(tmp_path_factory.mktemp("clip") / "clip.mp4", fps=2, place=stretched(640, 360))


@pytest.fixture
def page(qtbot, qapp, store, clip, tmp_path, monkeypatch):
    theme.apply(qapp)
    info = probe(clip)
    store.save_video(VideoItem(id="v1", info=info, title="가상 경기", subtitles=[str(write_srt(tmp_path / "자막.srt", SRT, 1.5))]))
    store.save_video(VideoItem(id="v2", info=info, title="다른 영상", added_at="2020-01-01T00:00:00+09:00"))
    monkeypatch.setattr(asr, "ready", lambda: True)
    monkeypatch.setattr(asr, "transcribe", fake_asr)
    p = TranscriptPage(store)
    qtbot.addWidget(p)
    p.resize(1100, 660)
    p.show()
    p.enter("v1")
    wait(qtbot, p)
    yield p
    p.stop()


def wait(qtbot, p):
    qtbot.waitUntil(lambda: p.task is None, timeout=20000)


def texts(p):
    return [x.text for x in p.model.lines]


def test_whole_pass_from_sources_to_sentences(qtbot, page, store):
    assert texts(page) == [s for _, _, s in SRT]
    page.start_asr()
    assert page.busy() == "받아쓰기"
    wait(qtbot, page)
    assert page.busy() is None and page.draft.base.startswith("file-") and page.base.count() == 2
    assert page.model.lines[0].start == pytest.approx(18.5, abs=0.2)  # 1.5초 밀린 자막을 말소리에 맞췄다
    assert [reasons(x) for x in page.model.lines] == [[], [], [], ["자료끼리 다름"], ["빠진 말"]]

    # 잘못 적힌 이름을 고치고 사전에 넣고, 같은 영상의 다른 줄도 고친다
    page.select(1)
    ed = page.editor
    at = ed.text().index("켄")
    c = ed.textCursor()
    c.setPosition(at)
    c.setPosition(at + 1, QTextCursor.MoveMode.KeepAnchor)
    ed.setTextCursor(c)
    ed.insertPlainText("겐")
    assert [(t.wrong, t.right) for t in page.offer] == [("켄지", "겐지")] and page.tip_button.isVisible()
    qtbot.keyClick(ed, K.Key_B, C)
    assert [t.wrong for t in load_terms(store)] == ["켄지"] and page.notice.isVisible()
    page.notice.button.click()
    assert texts(page)[2] == "겐지가 다시 살아났습니다" and page.model.lines[2].fixes

    # Enter를 누를 때마다 확인할 줄만 짚어 간다
    assert page.row == 1
    qtbot.keyClick(ed, K.Key_Return)
    assert page.row == 3
    qtbot.keyClick(ed, K.Key_Return)
    assert page.row == 4
    qtbot.keyClick(ed, K.Key_Delete, C)
    assert len(texts(page)) == 4 and not any(reasons(x) for x in page.model.lines)

    # 분석이 없으면 영상 화면으로 안내한다
    asked = []
    page.go.connect(lambda where, v: asked.append((where, v)))
    page.make_sentences()
    page.notice.button.click()
    assert asked == [("영상", "v1")]
    store.save_analysis("v1", demo_analysis())
    page.make_sentences()
    wait(qtbot, page)
    got = store.examples("v1")
    assert asked[-1] == ("해설 검수", "v1") and [e.kind.value for e in got] == ["call", "coach", "call", "call"]
    assert got[1].text.startswith("이럴 때는 겐지가") and got[1].raw_text.startswith("이럴 때는 켄지가") and got[1].situation.target_slot == 5

    again = Store()
    assert [x.text for x in load_draft(again, "v1").lines] == texts(page)
    again.close()


def test_split_merge_move_and_undo(qtbot, page):
    ed = page.editor
    page.select(0)
    before = [x.model_copy() for x in page.model.lines]
    c = ed.textCursor()
    c.setPosition(ed.text().index("먼저"))
    ed.setTextCursor(c)
    qtbot.keyClick(ed, K.Key_Return, C)
    assert texts(page)[:2] == ["키리코가", "먼저 잡혔습니다"]
    qtbot.keyClick(ed, K.Key_J, C)
    assert page.model.lines[0].text == before[0].text and page.model.lines[0].end == before[0].end
    qtbot.keyClick(ed, K.Key_Right, A)
    assert page.model.lines[0].start == pytest.approx(before[0].start + 0.1)
    qtbot.keyClicks(ed, "!")
    qtbot.keyClick(ed, K.Key_Z, C)  # 글 칸 안의 되돌리기
    assert page.model.lines[0].text == before[0].text
    for _ in range(4):
        qtbot.keyClick(ed, K.Key_Z, C)
    assert [(x.start, x.text) for x in page.model.lines] == [(x.start, x.text) for x in before]
    qtbot.keyClick(ed, K.Key_Down)
    assert page.row == 1
    qtbot.keyClick(ed, K.Key_E, C)
    assert page.model.lines[1].note and page.why.text() == "편집자가 덧붙인 말"


def test_edits_are_saved_by_themselves(qtbot, page, store):
    page.select(0)
    qtbot.keyClicks(page.editor, " abc")
    qtbot.waitUntil(lambda: load_draft(store, "v1").lines[0].text.endswith("abc"), timeout=3000)
    page.enter("v2")
    assert texts(page) == [] and not page.make.isEnabled() and "받아쓰기를 시작" in page.count.text()


def test_result_goes_to_the_video_it_was_started_for(qtbot, page, store, monkeypatch):
    go = threading.Event()
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: (go.wait(5), fake_asr(*a, **k))[1])
    page.start_asr()
    page.enter("v2")
    go.set()
    qtbot.waitUntil(lambda: "asr" in load_draft(store, "v1").tracks, timeout=10000)
    wait(qtbot, page)
    assert load_draft(store, "v2").tracks == [] and texts(page) == []


def test_burned_captions_and_region(qtbot, page, monkeypatch):
    asked = []

    def fake(path, region, progress, cancel):
        asked.append(region)
        cues = [Cue(start=a, end=b, text=s, p=0.9) for a, b, s in SRT] + [Cue(start=19, end=21, text="편집자 생각", note=True)]
        return Track(id="burned", source=Source.BURNED, name="영상 속 자막", cues=cues)

    monkeypatch.setattr(tp, "read_burned", fake)
    page.set_region((0.1, 0.7, 0.8, 0.2))
    page.start_burned()
    wait(qtbot, page)
    assert asked == [(0.1, 0.7, 0.8, 0.2)] and [x.text for x in page.model.lines if x.note] == ["편집자 생각"]
    page.base.setCurrentIndex(page.base.findData("burned"))
    wait(qtbot, page)
    assert page.draft.base == "burned" and page.draft.base_fixed


def test_failures_are_explained(qtbot, page, tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise asr.AsrError("영상에서 사람 말소리를 찾지 못했습니다.")

    monkeypatch.setattr(asr, "transcribe", boom)
    page.start_asr()
    wait(qtbot, page)
    assert page.notice.isVisible() and "말소리" in page.notice.text.text()
    (tmp_path / "bad.srt").write_text("nothing", encoding="utf-8")
    page.load_files([str(tmp_path / "bad.srt")])
    assert "자막을 찾지 못했습니다" in page.notice.text.text() and len(texts(page)) == 4


def test_no_videos(qtbot, store):
    p = TranscriptPage(store)
    qtbot.addWidget(p)
    p.show()
    p.enter()
    assert p.notice.isVisible() and not p.make.isEnabled()
    p.stop()


def test_region_box_can_be_dragged(qtbot, clip):
    d = RegionDialog(clip, 60, (0.1, 0.6, 0.8, 0.3), 20.0)
    qtbot.addWidget(d)
    d.show()
    b = d.box
    r = b._box()
    corner, to = r.bottomRight().toPoint(), r.bottomRight().toPoint() - QPoint(100, 20)
    qtbot.mousePress(b, Qt.MouseButton.LeftButton, pos=corner)
    qtbot.mouseMove(b, to)
    qtbot.mouseRelease(b, Qt.MouseButton.LeftButton, pos=to)
    x, y, w, h = b.region()
    assert (x, y) == (0.1, 0.6) and w < 0.75 and h < 0.29
    qtbot.mousePress(b, Qt.MouseButton.LeftButton, pos=b._box().center().toPoint())
    qtbot.mouseMove(b, QPoint(-500, -500))
    qtbot.mouseRelease(b, Qt.MouseButton.LeftButton)
    assert b.region()[:2] == (0.0, 0.0) and b.region()[2:] == pytest.approx((w, h), abs=0.001)
    d.reject()


def test_glossary_window(qtbot, store):
    d = GlossaryDialog(store)
    qtbot.addWidget(d)
    for a, b in (("켄지", "겐지"), ("강화재", "강화제")):
        d.wrong.setText(a)
        d.right.setText(b)
        d.add()
    d.table.item(0, 0).setText("강하재")
    assert [(t.wrong, t.right) for t in load_terms(store)] == [("강하재", "강화제"), ("켄지", "겐지")]
    d.table.item(1, 0).setText("켄")
    assert "한 글자" in d.error.text() and d.table.item(1, 0).text() == "켄지"
    d.table.selectRow(1)
    d.remove()
    assert [t.wrong for t in load_terms(store)] == ["강하재"]


def test_undo_is_saved(qtbot, page, store):
    before = texts(page)
    page.select(0)
    qtbot.keyClick(page.editor, K.Key_Delete, C)
    page.flush()
    page.undo()
    page.flush()
    assert [x.text for x in load_draft(store, "v1").lines] == before and load_draft(store, "v1").dropped == []


def test_every_line_can_be_deleted_and_brought_back(page, store):
    before = texts(page)
    for _ in before:
        page.delete_line()
    assert texts(page) == [] and load_draft(store, "v1").lines == [] and not page.make.isEnabled()
    page.undo()
    assert texts(page) == before[-1:] and page.make.isEnabled() and page.panel.isEnabled()


def test_deleted_merged_and_moved_lines_survive_a_new_source(qtbot, page):
    page.select(0)
    page.merge_line()
    page.select(1)
    page.delete_line()
    page.nudge(0.1, 0)
    want = [(x.start, x.text) for x in page.model.lines]
    page.start_asr()
    wait(qtbot, page)
    assert [(x.start, x.text) for x in page.model.lines if not x.extra] == want


def test_shortcuts_wait_while_sources_are_matched(qtbot, page):
    n, said = len(texts(page)), []
    page.message.connect(said.append)
    page.select(0)
    page.body.setEnabled(False)
    page.setFocus()
    qtbot.keyClick(page, K.Key_Delete, C)
    assert len(texts(page)) == n
    page.body.setEnabled(True)

"""영상 넣기, 자막 짝짓기, 분석, 이름 고치기, 틀 맞추기."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import pytest
from clips import match, match_analysis, match_fit, tiny
from owc_core.analyze import Cancelled, FitSpan, HudNotFound
from owc_core.fixtures import scenario as sc
from owc_core.fixtures.demo import demo_matcher
from owc_core.schema import AnalysisResult, Roster, Side, SourceKind, VideoInfo
from owc_core.video import VideoError
from owc_trainer import library, parts
from owc_trainer.library import _plain, add_files, keep_names, match_subtitle, NameFix
from owc_trainer.store import VideoItem
from owc_trainer.ui import library_page
from owc_trainer.ui.library_page import STATE, LibraryPage, LoosePicker
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    return match(tmp_path_factory.mktemp("clip") / "가상 경기.mp4")


@pytest.fixture
def page(qtbot, store):
    p = LibraryPage(store)
    qtbot.addWidget(p)
    p.resize(1130, 680)
    p.show()
    p.enter()
    yield p
    p.stop()


def item(name: str, id: str = "") -> VideoItem:
    info = VideoInfo(name=name, path=f"C:/v/{name}", fingerprint=id or name, duration=60, width=1920, height=1080, fps=30)
    return VideoItem(id=id or name, info=info, title=Path(name).stem)


def fake_analysis(monkeypatch, result=None, error: Exception | None = None):
    """analyze 대신 정해진 결과를 돌려준다. 부른 기록을 남긴다."""
    calls = []

    def run(path, readers, *, fits=None, progress=None, cancel=None):
        calls.append({"path": Path(path), "readers": readers, "fits": fits})
        if progress:
            progress(0.5, "화면을 읽는 중")
        if error:
            raise error
        return result or AnalysisResult(video=library.probe(path), rosters=[Roster(start=0, end=0.5, names=[f"선수{i}" for i in range(10)])])

    monkeypatch.setattr(library, "analyze", run)
    return calls


# ---------------------------------------------------------------- 넣기


def test_same_video_is_added_once(store, tmp_path):
    a = tiny(tmp_path / "하나.mp4")
    b = shutil.copy(a, tmp_path / "하나 사본.mp4")
    first = add_files(store, [a, b])
    assert len(first.new) == 1 and first.again == [] and len(store.videos()) == 1
    again = add_files(store, [b])
    assert again.new == [] and [v.title for v in again.again] == ["하나"] and len(store.videos()) == 1
    assert a.is_file() and Path(b).is_file()


def test_last_season_becomes_the_default(store, tmp_path):
    store.set_setting("season", "시험 시즌 3")
    v = add_files(store, [tiny(tmp_path / "a.mp4")]).new[0]
    assert v.season == "시험 시즌 3" and v.kind is SourceKind.COACHING


def test_broken_and_unknown_files_are_listed_with_a_plain_reason(store, tmp_path):
    bad, text = tmp_path / "깨짐.mp4", tmp_path / "글.txt"
    bad.write_bytes(b"not a video")
    text.write_text("x", encoding="utf-8")
    a = add_files(store, [bad, text, tmp_path / "없음.mp4"])
    why = dict(a.failed)
    assert set(why) == {"깨짐.mp4", "글.txt", "없음.mp4"} and store.videos() == []
    assert not any("Errno" in w or "Invalid" in w for w in why.values())


def test_folder_and_subtitles_next_to_the_video(store, tmp_path):
    tiny(tmp_path / "강의.mp4")
    (tmp_path / "강의.ko.srt").write_text("", encoding="utf-8")
    (tmp_path / "전혀 다른 것.srt").write_text("", encoding="utf-8")
    (tmp_path / "메모.txt").write_text("", encoding="utf-8")
    a = add_files(store, [tmp_path / "강의.mp4"])
    assert [Path(s).name for s in a.new[0:1] and store.video(a.new[0].id).subtitles] == ["강의.ko.srt"]
    b = add_files(store, [tmp_path])
    assert [p.name for p in b.loose] == ["전혀 다른 것.srt"] and b.failed == [] and b.attached == 0


@pytest.mark.parametrize(("sub", "want"), [
    ("코칭 1편.srt", "코칭 1편.mp4"),
    ("코칭 1편.ko.srt", "코칭 1편.mp4"),
    ("코칭_1편_자막.vtt", "코칭 1편.mp4"),
    ("코칭 2편 [ko-KR].ass", "코칭 2편.mp4"),
    ("코칭 3편.srt", None),
    ("코칭.srt", None),
    ("team scrim 0412.en.srt", "Team_Scrim_0412_1080p.mp4"),
    ("team scrlm 0412.srt", "Team_Scrim_0412_1080p.mp4"),
    ("아무 관계 없는 이름.srt", None),
])
def test_subtitle_finds_its_video(sub, want):
    videos = [item(n) for n in ("코칭 1편.mp4", "코칭 2편.mp4", "Team_Scrim_0412_1080p.mp4")]
    got = match_subtitle(Path(sub), videos)
    assert (got.info.name if got else None) == want


def test_names_from_a_mac_are_the_same():
    import unicodedata

    assert _plain(unicodedata.normalize("NFD", "강의 영상.ko")) == _plain("강의_영상") == "강의 영상"
    assert _plain("ko") == "ko"  # 이름 전체가 언어 표시처럼 생겨도 지우지 않는다


def test_missing_file_is_relinked_only_to_the_same_video(store, tmp_path, monkeypatch):
    a, other = tiny(tmp_path / "a.mp4"), tiny(tmp_path / "b.mp4", seed=2)
    fake_analysis(monkeypatch)
    v = add_files(store, [a]).new[0]
    library.run_analysis(store, v.id)
    moved = tmp_path / "옮긴 곳" / "새 이름.mp4"
    moved.parent.mkdir()
    a.rename(moved)
    with pytest.raises(VideoError, match="다른 영상"):
        library.relink(store, v.id, other)
    assert add_files(store, [moved]).found[0].id == v.id
    assert store.video(v.id).path == moved and store.analysis(v.id).video.path == str(moved)


# ---------------------------------------------------------------- 분석과 이름


def test_real_analysis_of_the_made_up_match(store, clip, monkeypatch):
    """가짜 없이 끝까지: 넣기 → 분석 → 이름 고치기 → 다시 분석 → 다시 켜기."""
    from owc_trainer.store import Store

    f = parts.new_folder("hero_refs")
    demo_matcher().save(f / "hero_refs.npz")
    parts.record("hero_refs", f)
    v = add_files(store, [clip]).new[0]
    r = library.run_analysis(store, v.id)
    assert r.model_version == f"hero:{f.name}" == library.newest_readers()
    assert r.frames[10].slots[0].hero == sc.HEROES[0] and len(r.rosters) == 1
    names = [f"고친이름{i}" if i in (2, 7) else n for i, n in enumerate(r.rosters[0].names)]
    library.rename(store, v.id, 0, names, "왼쪽 팀", None)
    calls = fake_analysis(monkeypatch, r)  # 같은 영상을 다시 읽으면 같은 값이 나온다
    again = library.run_analysis(store, v.id)
    assert calls and again.rosters[0].names[2] == "고친이름2" and again.rosters[0].team_left == "왼쪽 팀"
    assert again.rosters[0].names[0] == r.rosters[0].names[0]
    other = Store()
    assert other.analysis(v.id).rosters[0].names[7] == "고친이름7"
    assert library.read_names(other, v.id, other.analysis(v.id).rosters[0]).names == r.rosters[0].names
    other.close()
    plates = library.name_plates(v, again, again.rosters[0])
    assert all(p.shape[1] > 900 and p.std() > 20 for p in plates.values())


def test_fixed_names_follow_the_match_not_the_order():
    a = Roster(start=0, end=100, names=["가"] * 10)
    b = Roster(start=100, end=300, names=["나"] * 10, team_left="원래")
    fixes = [NameFix(read=b, fixed=b.model_copy(update={"names": ["고침"] + ["나"] * 9}))]
    new = [Roster(start=0, end=98, names=["가"] * 10), Roster(start=98, end=300, names=["새로읽음"] * 10, team_left="새 팀")]
    out, kept = keep_names(new, fixes)
    assert out[0].names == ["가"] * 10
    assert out[1].names == ["고침"] + ["새로읽음"] * 9 and out[1].team_left == "새 팀"
    assert len(kept) == 1 and kept[0].read.names == ["새로읽음"] * 10


def test_broken_reader_is_left_out_with_a_note(store, tmp_path, monkeypatch):
    calls = fake_analysis(monkeypatch)
    f = parts.new_folder("ult_reader")
    (f / "ult.onnx").write_bytes(b"broken")
    parts.record("ult_reader", f)
    v = add_files(store, [tiny(tmp_path / "a.mp4")]).new[0]
    r = library.run_analysis(store, v.id)
    assert calls[0]["readers"].ult is None and r.model_version is None and "깨져" in r.notes[0]


# ---------------------------------------------------------------- 화면


def drop(page, paths):
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    page.dropEvent(QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, data, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))


def added(qtbot, page, paths):
    drop(page, paths)
    qtbot.waitUntil(lambda: page._adding is None, timeout=10000)


def test_drop_analyze_and_edit(qtbot, store, page, tmp_path, monkeypatch):
    calls = fake_analysis(monkeypatch)
    assert page.body.currentIndex() == 0
    added(qtbot, page, [tiny(tmp_path / "가.mp4"), tiny(tmp_path / "나.mp4", 1), tiny(tmp_path / "작음.mp4", 2, 640, 360)])
    assert page.table.rowCount() == 3 and page.body.currentIndex() == 1
    assert page.all.text() == "분석 안 한 영상 2개 분석"
    page.all.click()
    assert page.busy().startswith("영상 분석") and page.strip.isVisible()
    qtbot.waitUntil(lambda: page.busy() is None, timeout=10000)
    assert len(calls) == 2 and not page.strip.isVisible() and not page.all.isVisible()
    states = {page.table.item(i, 0).text(): page.table.item(i, STATE).text() for i in range(3)}
    assert states == {"가": "분석 끝", "나": "분석 끝", "작음": "해상도 낮음"}

    page.table.selectRow(next(i for i in range(3) if page.table.item(i, 0).text() == "가"))
    v = page.selected()[0]
    d = page.detail
    qtbot.waitUntil(lambda: d.result is not None and d.names.names[3].text() == "선수3")
    d.names.names[3].setText("바른이름")
    d.names.names[3].setModified(True)
    d.names.names[3].editingFinished.emit()
    assert page.leave()  # 다른 화면으로 넘어가기 전에 저장이 끝나 있어야 한다
    assert store.analysis(v.id).rosters[0].names[3] == "바른이름"
    d.undo_names.click()
    page.leave()
    assert store.analysis(v.id).rosters[0].names[3] == "선수3" and d.names.names[3].text() == "선수3"
    d.title.setText("새 제목")
    d.title.editingFinished.emit()
    d.season.setEditText("시험 시즌")
    d._season()
    got = store.video(v.id)
    assert got.title == "새 제목" and got.season == "시험 시즌" == store.setting("season")
    assert page.selected()[0].title == "새 제목"


def test_many_videos_change_kind_together(qtbot, store, page, tmp_path):
    added(qtbot, page, [tiny(tmp_path / f"{i}.mp4", i) for i in range(3)])
    page.table.selectAll()
    assert not page.detail.title.isVisible()
    page.detail.kind.setCurrentIndex(0)
    page.detail.kind.activated.emit(0)
    assert {v.kind for v in store.videos()} == {SourceKind.BROADCAST} and len(page.selected()) == 3


def test_wrong_files_and_loose_subtitles(qtbot, store, page, tmp_path, monkeypatch):
    bad = tmp_path / "깨짐.mp4"
    bad.write_bytes(b"x")
    subs = [tmp_path / "s" / "모르는 이름.srt"]
    subs[0].parent.mkdir()
    subs[0].write_text("", encoding="utf-8")

    def choose(d: LoosePicker) -> int:
        d.picks[0].setCurrentIndex(1)
        return 1

    monkeypatch.setattr(LoosePicker, "exec", choose)
    added(qtbot, page, [tiny(tmp_path / "가.mp4"), bad, *subs])
    assert "깨짐.mp4" in page.drop.text.text()
    qtbot.waitUntil(lambda: len(store.videos()[0].subtitles) == 1, timeout=3000)
    page.detail.subs.setCurrentRow(0)
    page.detail.drop_sub.click()
    assert store.videos()[0].subtitles == [] and subs[0].is_file()


def test_remove_keeps_the_file_and_can_be_undone(qtbot, store, page, tmp_path, monkeypatch):
    f = tiny(tmp_path / "가.mp4")
    added(qtbot, page, [f])
    asked = []
    monkeypatch.setattr(library_page, "ask", lambda *a, **_: asked.append(a[2]) or True)
    page._remove()
    assert store.videos() == [] and f.is_file() and "파일은 지우지 않습니다" in asked[0]
    assert page.undo.isVisible()
    page.undo.click()
    assert [v.title for v in store.videos()] == ["가"] and not page.undo.isVisible()


def test_missing_file_is_shown_and_relinked(qtbot, store, page, tmp_path):
    f = tiny(tmp_path / "가.mp4")
    added(qtbot, page, [f])
    qtbot.waitUntil(lambda: not page._draws.busy, timeout=5000)  # 목록 그림을 만드는 동안에는 파일이 열려 있다
    moved = f.rename(tmp_path / "옮김.mp4")
    page.enter()
    qtbot.waitUntil(lambda: page.table.item(0, STATE).text() == "파일 없음", timeout=3000)
    assert page.detail.missing.isVisible() and not page.detail.run.isEnabled()
    page.relink(store.videos()[0].id, tiny(tmp_path / "다름.mp4", 5))
    qtbot.waitUntil(lambda: "다른 영상" in page.drop.text.text(), timeout=3000)
    page.relink(store.videos()[0].id, moved)
    qtbot.waitUntil(lambda: page.table.item(0, STATE).text() == "분석 전", timeout=3000)
    assert not page.detail.missing.isVisible() and page.detail.run.isEnabled()


def test_no_hud_asks_for_the_frame_even_after_restart(qtbot, store, page, tmp_path, monkeypatch):
    fake_analysis(monkeypatch, error=HudNotFound("못 찾음"))
    added(qtbot, page, [tiny(tmp_path / "가.mp4")])
    page.detail.run.click()
    qtbot.waitUntil(lambda: page.busy() is None, timeout=5000)
    assert page.table.item(0, STATE).text() == "틀 맞춤 필요" and "직접 알려 주세요" in page.detail.state.text()
    again = LibraryPage(store)
    qtbot.addWidget(again)
    again.enter()
    assert again.table.item(0, STATE).text() == "틀 맞춤 필요"
    again.stop()


def test_cancel_and_closing_during_analysis(qtbot, store, page, tmp_path, monkeypatch):
    begun, ended = threading.Event(), []

    def slow(path, readers, *, fits=None, progress=None, cancel=None):
        begun.set()
        if cancel.wait(10):
            ended.append(path)
            raise Cancelled()

    monkeypatch.setattr(library, "analyze", slow)
    added(qtbot, page, [tiny(tmp_path / f"{i}.mp4", i) for i in range(3)])
    page.queue.add([v.id for v in store.videos()])
    qtbot.waitUntil(begun.is_set, timeout=3000)
    begun.clear()
    page.queue.cancel(page.queue.now)
    qtbot.waitUntil(lambda: begun.is_set() and len(page.queue.waiting) == 1, timeout=3000)
    assert len(ended) == 1 and page.busy() == "영상 분석 (2개)"
    page.stop()  # 창을 닫을 때
    assert len(ended) == 2 and not list((store.folder / "analysis").glob("*.json"))


# ---------------------------------------------------------------- 틀 맞추기


@pytest.fixture
def dialog(qtbot, store, clip):
    from owc_trainer.ui.fit_dialog import FitDialog

    v = add_files(store, [clip]).new[0]
    store.save_analysis(v.id, match_analysis(clip))
    d = FitDialog(store, v)
    qtbot.addWidget(d)
    d.show()
    qtbot.waitUntil(lambda: d.big.image is not None, timeout=20000)
    yield d
    d.done(0)


def test_boxes_off_by_15_pixels_find_their_place(qtbot, store, dialog):
    d = dialog
    want = match_fit()
    assert d.result is not None and sum(s.ok for s in d.big.slots) == 10
    qtbot.keyClick(d.big, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    for _ in range(5):
        qtbot.keyClick(d.big, Qt.Key.Key_Right)
    for _ in range(15):
        qtbot.keyClick(d.big, Qt.Key.Key_Down)
    off = d.boxes.outline(Side.LEFT)
    assert off[0] - want.outline(Side.LEFT)[0] == pytest.approx(15, abs=0.5) and off[1] - want.outline(Side.LEFT)[1] == pytest.approx(15, abs=0.5)
    d.result = None
    qtbot.waitUntil(lambda: d.result is not None and not d._look.busy, timeout=60000)
    for i in range(10):
        assert d.result.slot_box(i) == pytest.approx(want.slot_box(i), abs=1.5)
    assert d.big.slots[0].text.endswith("%") and d.big.slots[2].text.endswith("/250") and "10칸이 모두" in d.verdict.text()
    d.save.click()
    s = library.setup_of(store, d.video.id)
    assert len(s.spans) == 1 and s.spans[0].fit.manual and s.spans[0].end == d.video.info.duration


def test_dragging_moves_and_resizes_both_boxes(qtbot, dialog):
    b, v = dialog.boxes, dialog.big
    dialog.boxes.settled.disconnect()
    before = {s: b.outline(s) for s in Side}
    mid = v._on_screen(b.rect[Side.RIGHT]).center().toPoint()
    k = v._scale()[0]
    qtbot.mousePress(v, Qt.MouseButton.LeftButton, pos=mid)
    qtbot.mouseMove(v, mid + QPointF(20 * k, 10 * k).toPoint())
    qtbot.mouseRelease(v, Qt.MouseButton.LeftButton, pos=mid + QPointF(20 * k, 10 * k).toPoint())
    assert b.active is Side.RIGHT
    assert b.outline(Side.RIGHT)[0] - before[Side.RIGHT][0] == pytest.approx(20, abs=3) and b.outline(Side.LEFT)[0] == before[Side.LEFT][0]
    assert b.outline(Side.LEFT)[1] == b.outline(Side.RIGHT)[1] and b.outline(Side.LEFT)[1] - before[Side.LEFT][1] == pytest.approx(10, abs=3)
    b.resize(-20, 0)
    x, _, w, h = b.outline(Side.RIGHT)
    ratio = before[Side.RIGHT][2] / before[Side.RIGHT][3]
    assert w / h == pytest.approx(ratio) and b.outline(Side.LEFT)[2:] == pytest.approx((w, h))
    b.keep_shape = False
    b.resize(0, 6)
    assert b.outline(Side.RIGHT)[2:] == pytest.approx((w, h + 6))


def test_a_span_replaces_only_its_own_time():
    f = match_fit()
    g = f.model_copy(update={"score": 0.5})
    span = lambda a, b, x: FitSpan(start=a, end=b, fit=x)  # noqa: E731
    out = library.put_span([span(0, 100, f)], span(40, 60, g))
    assert [(s.start, s.end, s.fit.score) for s in out] == [(0, 40, 0), (40, 60, 0.5), (60, 100, 0)]
    assert len(library.put_span(out, span(0, 100, g))) == 1


def test_exact_name_beats_a_similar_new_video(store, tmp_path):
    old = add_files(store, [tiny(tmp_path / "스크림 1세트 알파.mp4")]).new[0]
    s = tmp_path / "sub" / "스크림 1세트 알파.srt"
    s.parent.mkdir()
    s.write_text("1\n00:00:00,000 --> 00:00:01,000\n가\n", encoding="utf-8")
    new = item("스크림 1세트 알파2.mp4")
    assert library._same_name(s, [new]) is None and library._same_name(s, [new, old]).id == old.id
    twins = [new.model_copy(update={"id": k, "info": new.info.model_copy(update={"name": "a.mp4", "path": str(tmp_path / k / "a.mp4")})}) for k in ("x", "y")]
    assert library._same_name(tmp_path / "y" / "a.srt", twins).id == "y" and library._same_name(tmp_path / "a.srt", twins) is None


def test_fixed_names_survive_an_analysis_that_missed_the_match():
    a = Roster(start=0, end=100, names=["가"] * 10)
    fix = NameFix(read=a, fixed=a.model_copy(update={"names": ["고침"] + ["가"] * 9}))
    _, kept = keep_names([], [fix])
    out, kept = keep_names([a], kept)
    assert out[0].names[0] == "고침" and len(kept) == 1


def test_several_picked_videos_are_analyzed_but_not_restarted(qtbot, store, page, tmp_path, monkeypatch):
    ids = [v.id for v in add_files(store, [tiny(tmp_path / "하나.mp4", 1), tiny(tmp_path / "둘.mp4", 2)]).new]
    page.refresh()
    page.table.selectAll()
    assert page.detail.run_many.isVisible()
    page.queue.now, got = ids[0], []
    monkeypatch.setattr(page.queue, "add", got.append)
    page.detail.run_many.click()
    page.queue.now = None
    assert got == [[ids[1]]]

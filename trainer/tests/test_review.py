from __future__ import annotations

import time

import pytest
from owc_core.commentary.prompt import training_messages
from owc_core.commentary.situation import build_situation
from owc_core.fixtures.demo import demo_analysis
from owc_core.heroes import default_table
from owc_core.schema import CommentaryKind, EventType, ReviewStatus, SourceKind, UnapprovedDataError, require_trainable
from owc_core.ui import theme
from owc_core.video import probe
from owc_trainer.speech.examples import CHECK_TARGET, blocker, default_target, near, remake, save_result, situate, untouched, write_own
from owc_trainer.speech.glossary import load_terms
from owc_trainer.speech.model import Line, Made, load_made, save_made
from owc_trainer.speech.progress import advice, measure, order
from owc_trainer.store import Store, VideoItem
from owc_trainer.ui.review_page import ReviewPage
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton

TABLE = default_table()
TALK = [
    (1.0, 3.0, "안녕하세요 여러분 반갑습니다"),
    (18.5, 21.8, "키리코가 먼저 잡혔습니다"),
    (24.5, 28.0, "이럴 때는 혼자 들어가지 말고 팀을 기다려야 합니다"),
    (34.5, 36.8, "위에서 보면 이쪽으로 돌아갔어야 합니다"),
    (41.0, 44.0, "거리 조절이 핵심입니다"),
    (48.5, 52.0, "아나가 잡히면서 블루가 밀리고 있습니다"),
    (56.0, 58.0, "구독과 좋아요 부탁드립니다"),
]


@pytest.fixture(scope="module")
def r():
    return demo_analysis()


@pytest.fixture
def video(r) -> VideoItem:
    return VideoItem(id="demo", info=r.video, title="가상 경기", season="시험 시즌")


def lines(rows=TALK, **more) -> list[Line]:
    return [Line(id=f"{a:05.1f}", start=a, end=b, text=s, raw=s, **more) for a, b, s in rows]


def made(video, r, rows=TALK, old=(), was=None):
    return remake(video, lines(rows), r, list(old), was or Made(video=video.id))


# ---------------------------------------------------------------- 문장 만들기


def test_lines_become_examples_with_the_situation_of_that_moment(video, r):
    res, m = made(video, r)
    e = {x.start: x for x in res.added}
    assert [x.kind.value for x in res.added] == ["call", "call", "coach", "coach", "coach", "call", "call"]
    call, coach = e[18.5], e[24.5]
    assert call.season == "시험 시즌" and call.source_kind is SourceKind.COACHING and call.raw_text == call.text
    assert coach.situation.t == 24.5 and coach.situation.target_slot == 5 and call.situation.target_slot is None
    assert {x.slot for x in coach.situation.events if x.type is EventType.DEATH} == {8, 9, 1}
    assert not res.removed and set(m.items) == {x.id for x in res.added} and not any(x.trainable() for x in res.added)


def test_target_in_a_free_view_is_a_guess_to_confirm(video, r):
    assert default_target(r, 35.0) == (5, False) and default_target(r, 20.0) == (5, True)
    res, m = made(video, r)
    e = next(x for x in res.added if x.start == 34.5)
    assert e.situation.target_slot == 5 and CHECK_TARGET in m.items[e.id].doubts


def test_situation_survives_a_paused_screen(r):
    # 코치가 26초에 화면을 멈추고 10초 동안 설명한 것과 같은 영상
    stop = r.model_copy(deep=True)
    for f in stop.frames:
        f.paused = 26.0 <= f.t <= 36.0
    e = situate(made(VideoItem(id="v", info=r.video, title=""), r)[0].added[2], stop, 35.0)
    assert {x.slot for x in e.situation.events if x.type is EventType.DEATH} == {8, 9, 1, 5}


def test_a_short_piece_of_the_analysis_is_enough(r):
    stop = r.model_copy(deep=True)
    for f in stop.frames:
        f.paused, f.jump = 26.0 <= f.t <= 36.0, f.t in (12.0, 45.0)
    for x in (r, stop):
        assert all(build_situation(near(x, t / 2), t / 2) == build_situation(x, t / 2) for t in range(0, 121))


def test_no_game_screen_cannot_be_approved(video, r):
    e = made(video, r)[0].added[0]
    assert advice(e, TABLE) == "인사말" and "경기 화면이 아닌" in blocker(e)
    moved = situate(e.model_copy(update={"text": "차분하게 갑니다"}), r, 6.0)
    assert blocker(moved) is None and moved.situation.players
    assert advice(e.model_copy(update={"text": "겐지가 들어갑니다"}), TABLE) == "경기 화면이 아닐 때 한 말"


def test_coaching_needs_a_target(video, r):
    e = write_own(video, r, 5.0)
    assert e.source_kind is SourceKind.OWN and e.situation.target_slot == 2 and blocker(e) == "문장이 비어 있습니다"
    e.text = "뒤로 빠지세요"
    e.situation.target_slot = None
    assert "골라 주세요" in blocker(e)
    ok = situate(e, r, 5.0, target=7)
    assert blocker(ok) is None and training_messages(ok, TABLE)


def test_remaking_keeps_reviewed_and_edited_sentences(store, video, r):
    res, m = made(video, r)
    save_result(store, res)
    save_made(store, m)
    a, b, c = res.added[1], res.added[2], res.added[5]
    a.approve()
    b.text = "손으로 고친 문장"
    store.save_examples([a, b, write_own(video, r, 30.0)])
    rows = [*TALK[:5], (48.5, 52.0, "아나가 잡히면서 블루가 크게 밀리고 있습니다"), TALK[6]]
    res, m = made(video, r, rows, store.examples("demo"), load_made(store, "demo"))
    save_result(store, res)
    now = {e.id: e for e in store.examples("demo")}
    assert now[a.id].trainable() and now[b.id].text == "손으로 고친 문장" and now[c.id].text.endswith("크게 밀리고 있습니다")
    assert len(now) == 8 and res.kept == 2 and len({e.start for e in now.values()}) == 8


# ---------------------------------------------------------------- 승인


def test_only_approved_and_unchanged_sentences_can_be_used(video, r):
    e = made(video, r)[0].added[1]
    with pytest.raises(UnapprovedDataError):
        require_trainable([e])
    e.approve()
    assert require_trainable([e]) == [e]
    for change in ({"text": e.text + "."}, {"situation": situate(e, r, 22.0).situation}, {"kind": CommentaryKind.COACH}):
        with pytest.raises(UnapprovedDataError, match="바뀐 자료"):
            require_trainable([e.model_copy(update=change)])
    e.decide(ReviewStatus.OUTDATED)
    with pytest.raises(UnapprovedDataError):
        require_trainable([e])


# ---------------------------------------------------------------- 차례와 진행


def test_order_shows_directions_and_doubts_first(video, r):
    res, m = made(video, r)
    got = [e.start for e in order(res.added, m.items, TABLE, ["demo"])]
    assert got == [24.5, 34.5, 41.0, 18.5, 48.5, 1.0, 56.0]


def test_progress_uses_the_pace_of_recent_work(video, r):
    base = made(video, r)[0].added[1]
    items = []
    for n in range(12):
        e = base.model_copy(update={"id": str(n)}, deep=True)
        e.decide(ReviewStatus.APPROVED if n % 3 else ReviewStatus.REJECTED)
        # 6건째 뒤에 한 시간 쉬었다
        e.approval.decided_at = f"2026-12-24T{10 + n // 6:02d}:00:{n % 6 * 10:02d}+09:00"
        items.append(e)
    good = {e.id for e in items if e.trainable()}
    p = measure(items, good)
    assert p.approved == 8 and p.seconds == pytest.approx(100 / 8)
    assert p.text() == "승인 8건 · 시험 학습까지 292건 남음 · 지금 속도로 약 1시간 1분"
    assert measure(items[:3], good).seconds is None


# ---------------------------------------------------------------- 화면

K = Qt.Key


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    from owc_core.fixtures.synth import stretched, write_video

    return write_video(tmp_path_factory.mktemp("clip") / "clip.mp4", fps=2, place=stretched(640, 360))


@pytest.fixture
def filled(store, r, clip):
    """문장을 만들어 둔 저장소."""
    v = VideoItem(id="demo", info=probe(clip), title="가상 경기")
    store.save_video(v)
    store.save_analysis("demo", r)
    res, m = made(v, r)
    save_result(store, res)
    save_made(store, m)
    return store


@pytest.fixture
def page(qtbot, qapp, filled):
    theme.apply(qapp)
    p = ReviewPage(filled)
    qtbot.addWidget(p)
    p.resize(1100, 660)
    p.show()
    p.enter("demo")
    yield p
    p.stop()


def press(qtbot, p, *keys):
    for k in keys:
        qtbot.keyClick(p.editor if p.editor.hasFocus() else p, k)


def test_ten_sentences_with_few_keys(qtbot, page, store, r):
    """맞는 문장은 키 하나, 대상이나 종류를 바꾸면 둘, 글을 고치면 둘과 글자 수만큼."""
    more = [(8.0, 10.0, "애쉬가 먼저 자리를 잡았습니다"), (12.0, 14.0, "상대가 자리야로 바꿨습니다"), (53.5, 55.5, "레드가 거점 앞까지 들어왔습니다")]
    save_result(store, made(store.video("demo"), r, more)[0])
    page.enter("demo")
    assert [page.model.items[i].start for i in page.model.ids] == [18.5, 24.5, 34.5, 41.0, 8.0, 12.0, 48.5, 53.5, 1.0, 56.0]
    keys = [
        K.Key_E, K.Key_Exclam, K.Key_Return, K.Key_Return, K.Key_1, K.Key_Return, K.Key_O,  # 글 고침, 승인, 대상 바꿔 승인, 틀린 정보
        K.Key_Return, K.Key_Return, K.Key_T, K.Key_Return, K.Key_Return, K.Key_Delete, K.Key_Delete,  # 승인 둘, 종류 바꿈, 승인, 버림 둘
    ]
    for k in keys:
        if k == K.Key_Exclam:
            assert page.editor.hasFocus() and page.item.start == 18.5
            qtbot.keyClicks(page.editor, "1!")  # 글 칸에서는 숫자 키가 글자다
        else:
            press(qtbot, page, k)
    assert not page.editor.hasFocus() and page.model.ids == [] and "검수할 문장이 없습니다" in page.notice.text.text()
    got = {e.start: e for e in store.examples()}
    state = {t: e.approval.status.value for t, e in got.items()}
    assert {t for t, x in state.items() if x == "rejected"} == {1.0, 56.0} and state[41.0] == "outdated"
    assert got[34.5].situation.target_slot == 0 and got[18.5].text.endswith("1!") and got[48.5].kind is CommentaryKind.COACH
    assert len(require_trainable([e for e in got.values() if e.trainable()])) == 7
    assert page.pace.text().startswith("승인 7건 · 시험 학습까지 293건 남음")
    again = Store()
    assert sum(e.trainable() for e in again.examples()) == 7
    again.close()


def test_a_fixed_word_goes_to_the_dictionary_and_to_the_rest(qtbot, page, store, r):
    v = store.video("demo")
    ls = lines([(8.0, 10.0, "켄지가 먼저 들어갑니다"), (12.0, 14.0, "켄지를 조심하세요")])
    ls[0].heard = {"asr": "겐지가 먼저 들어갑니다"}
    res, m = remake(v, ls, r, [], Made(video="demo"))
    save_result(store, res)
    save_made(store, m)
    page.enter("demo")
    page.select(page.model.ids.index(res.added[0].id))
    press(qtbot, page, K.Key_E)
    assert page.editor.textCursor().selectedText() == "켄지가"  # 다르게 들린 낱말이 골라져 있다
    page.editor.insertPlainText("겐지가")
    press(qtbot, page, K.Key_Return)
    assert "켄지 → 겐지" in page.offer_button.text()
    ctrl = Qt.KeyboardModifier.ControlModifier
    qtbot.keyClick(page, K.Key_B, ctrl)
    assert [t.wrong for t in load_terms(store)] == ["켄지"] and "1건도 모두" in page.offer_button.text()
    qtbot.keyClick(page, K.Key_B, ctrl)
    assert store.example(res.added[1].id).text == "겐지를 조심하세요" and not page.offer_button.isVisible()
    assert store.example(res.added[0].id).trainable()
    qtbot.keyClick(page, K.Key_Z, ctrl)
    assert store.example(res.added[1].id).text == "켄지를 조심하세요"


def test_editing_an_approved_sentence_visibly_releases_it(qtbot, page, store):
    id = page.now
    press(qtbot, page, K.Key_Return, K.Key_Up)
    assert page.now == id and "승인" in page.chip.text() and page.chip.property("tone") == "good"
    press(qtbot, page, K.Key_E)
    qtbot.keyClicks(page.editor, "a")
    assert "승인 풀림" in page.chip.text() and "다시 승인" in page.chip.text() and not page.model.good
    press(qtbot, page, K.Key_Escape)
    page.leave()
    with pytest.raises(UnapprovedDataError):
        require_trainable([store.example(id)])
    press(qtbot, page, K.Key_Return)
    assert store.example(id).trainable()


def test_undo_goes_back_to_the_sentence(qtbot, page, store):
    first, text = page.now, page.item.text
    press(qtbot, page, K.Key_E)
    qtbot.keyClicks(page.editor, "abc")
    press(qtbot, page, K.Key_Return, K.Key_Delete)
    qtbot.keyClick(page, K.Key_Z, Qt.KeyboardModifier.ControlModifier)
    qtbot.keyClick(page, K.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert page.now == first and page.item.text == text + "abc" and store.example(first).approval.status is ReviewStatus.PENDING
    qtbot.keyClick(page, K.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert page.item.text == text and store.example(first).text == text


def test_moving_the_situation(qtbot, page):
    page.select(1)
    t, slot = page.item.situation.t, page.item.situation.target_slot
    press(qtbot, page, K.Key_BracketLeft, K.Key_BracketLeft)
    assert page.item.situation.t == t - 2 and page.item.situation.target_slot == slot and "-2초" in page.when.text()
    press(qtbot, page, K.Key_3)
    for _ in range(14):
        press(qtbot, page, K.Key_BracketLeft)
    assert page.item.situation.t == t - 16 and page.item.situation.target_slot == 2


def test_wrong_facts_are_shown_but_do_not_block(qtbot, page, store):
    press(qtbot, page, K.Key_E)
    qtbot.keyClicks(page.editor, " 0:5")
    qtbot.waitUntil(lambda: "인원수가 다릅니다" in page.issues.text(), timeout=2000)
    id = page.now
    press(qtbot, page, K.Key_Return)
    assert store.example(id).trainable()


def test_a_sentence_without_a_game_screen_is_blocked(qtbot, page, store):
    page.state.setCurrentText("버림 추천")
    assert [page.model.items[i].start for i in page.model.ids] == [1.0, 56.0] and page.drop_all.isVisible()
    press(qtbot, page, K.Key_Return)
    assert "승인할 수 없습니다" in page.issues.text() and page.item.start == 1.0
    page.drop_all.click()
    assert sum(e.approval.status is ReviewStatus.REJECTED for e in store.examples()) == 2
    page.undo()
    assert sum(e.approval.status is ReviewStatus.REJECTED for e in store.examples()) == 0


def test_writing_my_own_direction(qtbot, page, store):
    qtbot.waitUntil(lambda: page.player.duration > 59, timeout=5000)
    before = len(store.examples())
    press(qtbot, page, K.Key_N)
    assert page.editor.hasFocus() and page.item.source_kind is SourceKind.OWN
    page.player.seek(10.0)
    assert page.item.start == 10.0 and page.item.situation.target_slot == 2
    id = page.now
    qtbot.keyClicks(page.editor, "go back")
    page.player.seek(20.0)
    assert page.item.start == 10.0 and not page.item.trainable()
    press(qtbot, page, K.Key_Return)
    e = store.example(id)
    assert e.trainable() and e.text == "go back" and e.kind is CommentaryKind.COACH and e.season is None
    press(qtbot, page, K.Key_N, K.Key_Escape, K.Key_Down)  # 쓰지 않고 떠나면 남지 않는다
    assert len(store.examples()) == before + 1 and all(x.text for x in page.model.items.values())


def test_paused_screen_starts_before_the_pause_and_skips_the_wait(qtbot, page, store, r):
    stop = r.model_copy(deep=True)
    for f in stop.frames:
        f.paused = 26.0 <= f.t <= 36.0
    store.save_analysis("demo", stop)
    page.select(2)
    assert page.item.start == 34.5
    assert page.player._range[0] == pytest.approx(22.0) and page.skips == [(26.7, 34.3)]
    page.player.seek(27.0)
    page.player.play()
    qtbot.waitUntil(lambda: page.player.position > 34.0, timeout=3000)


def test_new_analysis_can_be_attached_again(qtbot, page, store, r):
    press(qtbot, page, K.Key_Return)
    page.leave()
    new = r.model_copy(deep=True)
    new.created_at = "2027-01-01T00:00:00+09:00"
    for f in new.frames:
        for s in f.slots:
            s.ult = 77
    store.save_analysis("demo", new)
    page.loaded = None
    page.enter("demo")
    assert "다시 분석" in page.notice.text.text()
    page.notice.button.click()
    qtbot.waitUntil(lambda: page.task is None, timeout=5000)
    got = store.examples()
    assert sum(e.trainable() for e in got) == 1 and all(e.trainable() or not e.situation.players or e.situation.players[0].ult == 77
        for e in got)
    assert all(untouched(e, load_made(store, "demo")) for e in got if not e.trainable())


def test_missing_video_and_empty_store(qtbot, page, store, tmp_path):
    store.remove_video("demo")
    page.loaded = None
    page.enter()
    assert "목록에서 뺀" in page.notice.text.text() and page.item is not None
    empty = Store(tmp_path / "other")
    p = ReviewPage(empty)
    qtbot.addWidget(p)
    p.show()
    p.enter()
    p.approve(), p.undo(), p.new_own(), p.step(1)
    assert "아직 넣은 영상이 없습니다" in p.notice.text.text()
    p.stop()
    empty.close()


def test_a_thousand_sentences_stay_quick(qtbot, page, store, r):
    base = [e for e in store.examples() if e.start in (18.5, 24.5, 48.5)]
    store.save_examples(
        base[n % 3].model_copy(update={"id": f"many-{n:04d}", "text": f"{base[n % 3].text} {n}", "start": 5 + n * 0.05,
            "end": 7 + n * 0.05}) for n in range(1000)
    )
    t0 = time.perf_counter()
    page.enter("demo")
    opened = time.perf_counter() - t0
    took = []
    for n in range(40):
        if n % 4 == 3:
            page.edit()
            page.editor.insertPlainText("x")
        t0 = time.perf_counter()
        page.approve()
        page.repaint()
        took.append(time.perf_counter() - t0)
        qtbot.wait(5)
    took.sort()
    print(f"열기 {opened:.2f}초, 다음 문장 중간값 {took[20] * 1000:.0f}ms, 가장 느린 것 {took[-1] * 1000:.0f}ms")
    assert len(page.model.good) == 40 and took[36] < 0.1


def test_a_warning_not_seen_yet_is_shown_before_approving(qtbot, page, store):
    id = page.now
    press(qtbot, page, K.Key_E)
    qtbot.keyClicks(page.editor, " 0:5")
    press(qtbot, page, K.Key_Return)  # 경고가 뜨기 전에 바로 눌렀다
    assert page.now == id and "인원수가 다릅니다" in page.issues.text() and not store.example(id).trainable()
    press(qtbot, page, K.Key_Return)
    assert store.example(id).trainable() and page.now != id


def test_clearing_an_approved_sentence_does_not_hide_it(qtbot, page, store):
    id, text = page.now, page.item.text
    press(qtbot, page, K.Key_Return, K.Key_Up, K.Key_E)
    page.editor.setPlainText("")
    page.step(1)
    assert page.model.items[id].text == text and (id in page.model.good) == store.example(id).trainable()
    page.step(-1)
    page.editor.setPlainText("")
    page.decide(ReviewStatus.REJECTED)
    assert store.example(id).approval.status is ReviewStatus.REJECTED and store.example(id).text == text


def test_the_last_one_shows_its_new_state(qtbot, page):
    page.state.setCurrentText("모두")
    page.select(len(page.model.ids) - 1)
    page.decide(ReviewStatus.REJECTED)
    assert "버림" in page.chip.text()


def test_sentences_against_the_situation_come_first(page, store):
    e = next(x for x in store.examples() if x.start == 48.5)
    store.save_example(e.model_copy(update={"text": e.text + " 0:5"}))
    page.enter("demo")
    assert e.id in page.model.ids[:2]  # 18.5초 문장도 상황과 어긋난다


def test_holding_a_decision_key_decides_once(page):
    from PySide6.QtGui import QShortcut

    keys = {k.toString(): s.autoRepeat() for s in page.findChildren(QShortcut) for k in s.keys()}
    assert not (keys["Return"] or keys["Enter"] or keys["Del"] or keys["O"]) and keys["Down"]


def test_no_sentences_says_where_to_make_them(qtbot, page, store):
    assert page.blank.isHidden()
    store.remove_examples([e.id for e in store.examples()])
    page.enter("demo")
    assert page.blank.isVisible() and page.list.isHidden() and page.notice.isVisible()
    with qtbot.waitSignal(page.go) as hit:
        page.blank.findChild(QPushButton).click()
    assert hit.args == ["받아쓰기", "demo"]

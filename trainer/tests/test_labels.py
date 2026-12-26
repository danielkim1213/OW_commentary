"""승인 규칙, 그림 모으기, 화면 인식 화면."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from clips import START, match, match_analysis
from owc_core.fixtures import scenario as sc
from owc_core.hud import ult
from owc_core.hud.portrait import HeroMatcher
from owc_core.schema import Approval, FrameState, ReviewStatus, SlotState
from owc_trainer import collect, labels, library, parts
from owc_trainer.labels import HeroLabel, UltLabel, pack
from owc_trainer.store import Store
from PySide6.QtCore import Qt

FONT = cv2.FONT_HERSHEY_SIMPLEX


def ult_image(text: str, team: tuple[int, int, int] = (200, 150, 30), dx: int = 0) -> np.ndarray:
    img = np.full((76, 96, 3), team, np.uint8)
    cv2.putText(img, text, (8 + dx, 52), FONT, 1.3, (250, 250, 250), 4, cv2.LINE_AA)
    return img


def hero_image(seed: int, light: float = 1.0) -> np.ndarray:
    img = np.random.default_rng(seed).integers(0, 255, (10, 15, 3), np.uint8)
    return (cv2.resize(img, (116, 76), interpolation=cv2.INTER_NEAREST) * light).astype(np.uint8)


def add_ult(store, n: int, text: str, guess=None, conf=0.9, video="v1", **kw) -> UltLabel:
    x = UltLabel(id=f"{video}-{n:06d}", video=video, t=float(n), slot=n % 10, guess=guess, conf=conf, reader="r1" if guess else "")
    store.docs.put(UltLabel.KIND, x.id, x, video=video, blob=pack(ult_image(text, **kw)))
    return x


def add_hero(store, n: int, seed: int, group: str = "", light: float = 1.0) -> HeroLabel:
    x = HeroLabel(id=f"h-{n:06d}", video="v1", t=float(n), slot=n % 10, group=group or f"g{seed}")
    store.docs.put(HeroLabel.KIND, x.id, x, video="v1", blob=pack(hero_image(seed, light)))
    return x


def approve(store, x, answer):
    y = x.approve(store.docs.blob(x.KIND, x.id), answer)
    labels.save(store, [y])
    return y


# ---------------------------------------------------------------- 승인 규칙


def test_only_approved_labels_come_out(store):
    a, b, c, d = (add_ult(store, i, str(40 + i), ("number", 40 + i)) for i in range(4))
    approve(store, a, ("number", 40))
    approve(store, b, ("ready", None))
    labels.save(store, [c.reopen(ReviewStatus.REJECTED)])
    got = labels.ult_samples(store)
    assert [(s.state, s.value, s.video) for s in got] == [("number", 40, "v1"), ("ready", None, "v1")]
    assert np.array_equal(got[0].crop, ult_image("40"))
    assert labels.load(store, UltLabel)[3] == d  # 짐작한 값이 있어도 승인 전에는 정답이 비어 있다


@pytest.mark.parametrize("answer", [("number", None), ("number", 100), ("number", -1), ("ready", 5), ("nonsense", None), (None, None)])
def test_nonsense_cannot_be_approved(store, answer):
    x = add_ult(store, 0, "12")
    with pytest.raises(ValueError):
        x.approve(store.docs.blob(x.KIND, x.id), answer)


def test_picture_of_the_wrong_size_cannot_be_approved():
    x = UltLabel(id="a", video="v", t=0, slot=0)
    with pytest.raises(ValueError, match="크기"):
        x.approve(pack(np.zeros((10, 10, 3), np.uint8)), ("ready", None))


@pytest.mark.parametrize("change", ["value", "state", "picture", "no picture", "video", "status only", "hash of another"])
def test_any_change_after_approval_blocks_training(store, change):
    x = approve(store, add_ult(store, 0, "12"), ("number", 12))
    other = approve(store, add_ult(store, 1, "34"), ("number", 34))
    d, blob = store.docs, None
    match change:
        case "value":
            x = x.model_copy(update={"value": 13})
        case "state":
            x = x.model_copy(update={"state": "ready", "value": None})
        case "picture":
            blob = pack(ult_image("13"))
        case "no picture":
            d.remove(x.KIND, [x.id])
        case "video":
            x = x.model_copy(update={"video": "v2"})
        case "status only":
            x = UltLabel(id=x.id, video="v1", t=0, slot=0, state="number", value=12, approval=Approval(status=ReviewStatus.APPROVED))
        case "hash of another":
            x = x.model_copy(update={"approval": other.approval})
    d.put(x.KIND, x.id, x, video="v1", blob=blob)
    assert [s.value for s in labels.ult_samples(store)] == [34]
    assert labels.release_changed(store, UltLabel) == 1
    again = d.get(x.KIND, x.id, UltLabel)
    assert again.status is ReviewStatus.PENDING and again.answer() is None and labels.release_changed(store, UltLabel) == 0


def test_random_tampering_never_gets_through(store):
    """무엇을 어떻게 바꾸든, 꺼낸 것은 모두 승인한 그림과 값의 짝 그대로여야 한다."""
    rng = np.random.default_rng(0)
    truth = {}
    for i in range(40):
        x = add_ult(store, i, f"{i:02d}")
        if i % 3:
            approve(store, x, ("number", i))
            truth[ult_image(f"{i:02d}").tobytes()] = i
    for _ in range(120):
        x = labels.load(store, UltLabel)[rng.integers(40)]
        y = labels.load(store, UltLabel)[rng.integers(40)]
        new = [
            {"value": int(rng.integers(100)), "state": "number"}, {"approval": y.approval}, {"approval": Approval(status=ReviewStatus.APPROVED)},
            {"state": y.state, "value": y.value}, {"video": "v9"},
        ][rng.integers(5)]
        blob = store.docs.blob(x.KIND, y.id) if rng.random() < 0.3 else None
        store.docs.put(x.KIND, x.id, x.model_copy(update=new), video="v1", blob=blob)
        assert all(truth.get(s.crop.tobytes()) == s.value and s.state == "number" for s in labels.ult_samples(store))


def test_hero_references_keep_a_few_different_looks(store):
    for i in range(8):
        approve(store, add_hero(store, i, 1, light=1 - i * 0.05), "ana")
    approve(store, add_hero(store, 20, 2), "genji")
    add_hero(store, 21, 3)
    m = labels.hero_refs(store)
    assert Counter(m.keys) == {"ana": labels.LOOKS, "genji": 1} and labels.look_alikes(m) == []
    approve(store, add_hero(store, 22, 2, light=0.9), "ashe")  # 같은 그림에 다른 이름
    assert labels.look_alikes(labels.hero_refs(store)) == [("ashe", "genji")]


def test_references_are_saved_only_when_something_changed(store):
    assert labels.save_refs(store) is None
    approve(store, add_hero(store, 0, 1), "ana")
    p = labels.save_refs(store)
    assert p.metrics == {"hero_accuracy": 1.0, "hero_count": 1} and HeroMatcher.load(p.path).keys == ["ana"]
    assert labels.save_refs(store) is None
    for i in range(7):
        approve(store, add_hero(store, i + 1, i + 2), f"hero-{i}")
        assert labels.save_refs(store)
    assert len(parts.list_parts("hero_refs")) == labels.KEEP_REFS


# ---------------------------------------------------------------- 고르기와 짐작하기


def test_choice_prefers_doubt_and_rare_values_without_repeats():
    imgs = [ult_image("88", dx=0)] * 30 + [ult_image(str(v)) for v in (10, 23, 57)]
    looks = np.stack([collect.look(c) for c in imgs])
    guess = [(("number", 88), 0.99)] * 30 + [(("number", 10), 0.99), (("number", 23), 0.4), (("number", 57), 0.99)]
    got = collect.choose(looks, guess, Counter({("number", 88): 50}), 6, np.zeros((0, looks.shape[1])))
    assert got[0] == 31 and set(got[:3]) == {30, 31, 32} and len(got) == 6


def test_without_a_reader_similar_pictures_suggest_the_value(store):
    items = [add_ult(store, i, t, conf=0.0, team=c) for i, (t, c) in enumerate([("88", (200, 150, 30)), ("88", (40, 20, 200)), ("41", (200, 150, 30)), ("88", (190, 140, 60))])]
    g = collect.Guesser(store)
    assert g.update(items) == [] and g.leaders(items)[0].id != items[2].id
    items[0] = approve(store, items[0], ("number", 88))
    got = {x.id: x.guess for x in g.update(items)}
    assert got == {items[1].id: ("number", 88), items[3].id: ("number", 88)}
    assert all(x.answer() is None for x in labels.load(store, UltLabel)[1:])


def test_a_wrong_label_among_twins_is_suspected(store):
    items = [approve(store, add_ult(store, i, "88", dx=0), ("number", 68 if i == 2 else 88)) for i in range(5)]
    items.append(approve(store, add_ult(store, 9, "41"), ("number", 41)))
    g = collect.Guesser(store)
    assert g.odd(items) == [items[2].id]
    items[2] = items[2].approve(store.docs.blob("ult_label", items[2].id), ("number", 68), collect.CONFIRMED)
    assert g.odd(items) == [] and items[2].trainable(store.docs.blob("ult_label", items[2].id))


# ---------------------------------------------------------------- 가상 경기에서 모으기


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    return match(tmp_path_factory.mktemp("clip") / "match.mp4")


@pytest.fixture
def video(store, clip):
    v = library.add_files(store, [clip]).new[0]
    store.save_analysis(v.id, match_analysis(clip))
    return v


def test_collecting_from_a_match(store, video):
    n, m = collect.collect(store, video, collect.Guesser(store))
    ults, heroes = labels.load(store, UltLabel), labels.load(store, HeroLabel)
    assert len(ults) == n >= 100 and len(heroes) == m and all(x.status is ReviewStatus.PENDING for x in ults + heroes)
    # 묶음 하나에는 한 영웅만 있고, 영웅 하나는 한 묶음에만 있어야 한다
    real = {(x.group, sc.hero_at(x.slot, x.t + START)) for x in heroes}
    assert len(real) == len({g for g, _ in real}) == len({h for _, h in real}) == 11
    # 다시 모아도 승인한 것과 이미 고른 묶음은 그대로다
    done = approve(store, ults[0], ("ready", None))
    labels.save(store, [approve(store, x, sc.hero_at(x.slot, x.t + START)) for x in heroes])
    collect.collect(store, video, collect.Guesser(store))
    assert labels.load(store, UltLabel)[0] == done and len(labels.load(store, HeroLabel)) == m
    refs = labels.hero_refs(store)
    assert set(refs.keys) == {h for _, h in real} and labels.hero_accuracy(store, refs) == 1.0


def test_hero_without_a_reference_is_asked_about(store, monkeypatch):
    """자리야는 브리기테와 0.59까지 닮았다. 분석에서 누구인지 몰랐던 칸이면 이미 고른 브리기테 묶음에 섞지 않는다."""
    v = SimpleNamespace(id="v1")
    done = approve(store, add_hero(store, 1, 5, group="brigitte"), "brigitte")
    labels.save(store, [done])
    alike = hero_image(6)
    monkeypatch.setattr(collect, "describe", lambda c: np.array([0.59, 0.81]) if np.array_equal(c, alike) else np.array([1.0, 0.0]))
    monkeypatch.setattr(collect, "different", lambda d, k: list(range(min(k, len(d)))))
    for strange, more in ((False, 0), (True, 1)):
        seen = collect._Seen()
        seen.add(969.0, 1, alike, strange)
        assert collect._keep_heroes(store, v, seen) == more
    new = next(x for x in labels.load(store, HeroLabel) if x.id != done.id)
    assert new.group != "brigitte" and new.hero is None


def test_strange_slots_are_looked_at_more():
    known, odd = SlotState(hero="ana", alive=True), SlotState(alive=True)
    frames = [FrameState(t=float(i), hud=True, slots=[odd if i in (300, 301) else known] + [known] * 9) for i in range(1000)]
    r = SimpleNamespace(frames=frames)
    assert {300.0, 301.0} <= set(collect._moments(r, set())) and len(collect._moments(r, set())) <= collect.FRAMES + 2
    assert collect._strangers(FrameState(t=0.0, hud=True, slots=[odd] * 10)) == []  # 아직 아무도 알아보지 못하는 때


def test_collecting_with_a_reader_keeps_what_it_read(store, video, monkeypatch):
    """인식기가 돌려주는 모양은 owc_core의 guess가 정한다. 그 함수로 답을 만들어 두 쪽이 어긋나면 여기서 걸리게 한다."""

    def read(self, crops):
        n = len(crops)
        tens, ones, state = np.zeros((n, 11)), np.zeros((n, 10)), np.zeros((n, len(ult.STATES)))
        tens[:, 4] = ones[:, 2] = 20
        state[np.arange(n), np.arange(n) % len(ult.STATES)] = 20
        return ult.guess(tens, ones, state)

    monkeypatch.setattr(ult.UltReader, "__init__", lambda self, path: None)
    monkeypatch.setattr(ult.UltReader, "guess", read)
    monkeypatch.setattr(parts, "list_parts", lambda kind: [SimpleNamespace(id="r9", path=Path("r9.onnx"))] if kind == "ult_reader" else [])
    n, m = collect.collect(store, video, collect.Guesser(store))
    got = labels.load(store, UltLabel)
    assert len(got) == n >= 100 and m == len(labels.load(store, HeroLabel)) > 0
    assert {tuple(x.guess) for x in got} == {("number", 42), ("ready", None), ("active", None), ("unreadable", None)}
    assert all(x.reader == "r9" and x.conf > 0.9 and x.answer() is None for x in got)


def test_paused_picture_is_taken_once():
    r = SimpleNamespace(frames=[SimpleNamespace(t=float(i), hud=True, zoom=1.0 if i != 9 else 1.5, paused=2 <= i <= 6, slots=[]) for i in range(10)])
    assert collect._moments(r, {0.0}) == [1.0, 2.0, 7.0, 8.0]


# ---------------------------------------------------------------- 화면


@pytest.fixture
def page(qtbot, store):
    from owc_trainer.ui.hud_page import HudPage

    p = HudPage(store)
    qtbot.addWidget(p)
    p.resize(1130, 680)
    p.said = []
    p.message.connect(p.said.append)
    p.show()
    yield p
    p.stop()


def ready(qtbot, page, tab=0):
    page.tabs.setCurrentIndex(tab)
    page.enter()
    w = page.tabs.currentWidget()
    if tab < 2:
        qtbot.waitUntil(lambda: not w._line.busy, timeout=10000)
    return w


def press(qtbot, w, text):
    for c in text:
        qtbot.keyClick(w, {"\n": Qt.Key.Key_Return, "<": Qt.Key.Key_Left, ">": Qt.Key.Key_Right}.get(c, c))


def test_fix_the_wrong_one_and_approve_the_rest(qtbot, store, page):
    for i in range(6):
        add_ult(store, i, "88" if i != 2 else "86", ("number", 88), 0.9 + i / 100)
    for i in range(6, 9):
        add_ult(store, i, "41", ("number", 41), 0.99)
    p = ready(qtbot, page)
    assert p.keys == [("number", 88), ("number", 41)] and p.approve_button.text() == "나머지 6장 승인" and p.approve_button.key == "Enter"
    press(qtbot, p.grid, ">>86")
    assert p.approve_button.text().startswith("나머지 5장") and store.docs.get("ult_label", "v1-000002", UltLabel).value == 86
    press(qtbot, p.grid, "\n")
    assert Counter(s.value for s in labels.ult_samples(store)) == {88: 5, 86: 1} and p.key == ("number", 41)
    assert "오늘 6장" in p.today.text()
    qtbot.keyClick(p.grid, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert Counter(s.value for s in labels.ult_samples(store)) == {86: 1} and p.key == ("number", 88)
    qtbot.keyClick(p.grid, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert labels.ult_samples(store) == []
    press(qtbot, p.grid, "\n\n")
    assert len(labels.ult_samples(store)) == 9 and p.head.text() == "모두 검수했습니다"


def test_only_what_is_on_screen_gets_approved(qtbot, store, page):
    for i in range(60):
        add_ult(store, i, "88", ("number", 88))
    p = ready(qtbot, page)
    n = len(p.grid.cells)
    assert 10 <= n < 60
    press(qtbot, p.grid, "\n")
    assert len(labels.ult_samples(store)) == n and len(p.order) == 60 - n


def test_values_seen_only_a_few_times_share_a_screen(qtbot, store, page):
    for i in range(12):
        add_ult(store, i, f"{i // 2 + 20}", ("number", i // 2 + 20))
    add_ult(store, 12, "", ("ready", None))
    p = ready(qtbot, page)
    assert p.keys == ["few"] and [c.text for c in p.grid.cells][:3] == ["20%", "20%", "21%"]
    press(qtbot, p.grid, ">77\n")
    got = Counter((s.state, s.value) for s in labels.ult_samples(store))
    assert got["number", 20] == 1 and got["number", 77] == 1 and got["ready", None] == 1 and got["number", 25] == 2
    p.undo()
    assert p.keys == ["few"] and len(p.grid.cells) == 12


def test_typing_values_without_a_reader(qtbot, store, page):
    for i, t in enumerate(["88", "88", "88", "41", "7"]):
        add_ult(store, i, t, conf=0.0)
    p = ready(qtbot, page)
    assert p.key is None and p.grid.cells[0].id != "v1-000003"
    text = {f"v1-{i:06d}": t for i, t in enumerate(["88", "88", "88", "41", "7"])}
    first = p.grid.cells[0].id
    press(qtbot, p.grid, text[first])
    p.grid.go(next(i for i, c in enumerate(p.grid.cells) if c.id == "v1-000004"))
    press(qtbot, p.grid, "7\n")  # 한 자리는 Enter로 끝낸다
    p.grid.go(next(i for i, c in enumerate(p.grid.cells) if c.id == "v1-000003"))
    press(qtbot, p.grid, "x")
    press(qtbot, p.grid, "\n")
    qtbot.waitUntil(lambda: not p._line.busy, timeout=5000)
    assert p.keys == [("number", 88)] and len(p.order) == 2
    press(qtbot, p.grid, "\n")
    got = {(s.state, s.value) for s in labels.ult_samples(store)}
    assert got == {("number", 88), ("number", 7), ("unreadable", None)}


def test_approved_ones_can_be_corrected_later(qtbot, store, page):
    for i in range(3):
        approve(store, add_ult(store, i, "88"), ("number", 88))
    p = ready(qtbot, page)
    p.done_tab.click()
    press(qtbot, p.grid, "86")
    qtbot.keyClick(p.grid, Qt.Key.Key_Backspace)
    qtbot.keyClick(p.grid, Qt.Key.Key_Delete)
    x, y, z = labels.load(store, UltLabel)
    assert x.value == 86 and y.status is ReviewStatus.PENDING and z.status is ReviewStatus.REJECTED
    press(qtbot, p.grid, "\n")
    assert len(labels.ult_samples(store)) == 1


def test_training_records_a_part_and_shows_both_scores(qtbot, store, page, monkeypatch):
    import owc_trainer.ult as ult

    seen = []

    def fake(samples, out_dir, *, progress=None, cancel=None, base=None):
        seen.append(samples)
        progress(0.5, "배우는 중")
        f = Path(out_dir) / "ult.onnx"
        f.write_bytes(b"fake")
        return SimpleNamespace(onnx=f, metrics={"ult_accuracy": 0.90 + 0.05 * len(seen)}, samples=len(samples), notes=["시험용 안내"])

    monkeypatch.setattr(ult, "train_ult", fake)
    for i in range(4):
        x = add_ult(store, i, "88", ("number", 88))
        if i < 3:
            approve(store, x, ("number", 88))
    p = ready(qtbot, page)
    for n in (1, 2):
        p.train_button.click()
        assert page.busy() == "궁극기 인식기 학습"
        qtbot.waitUntil(lambda: page.busy() is None, timeout=5000)
        assert len(seen) == n and len(seen[-1]) == 3 and "시험용 안내" in p.train_text.text()
    got = parts.list_parts("ult_reader")
    assert [x.metrics["ult_accuracy"] for x in got] == pytest.approx([1.0, 0.95])
    assert "95.0%" in p.scores.text() and "100.0%" in p.scores.text() and p.drop_button.isVisible()

    def bad(samples, out_dir, **_):
        (Path(out_dir) / "half").write_text("x")
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(ult, "train_ult", bad)
    p.train_button.click()
    qtbot.waitUntil(lambda: page.busy() is None, timeout=5000)
    assert "CUDA" not in p.train_text.text() and "학습하지 못했습니다" in p.train_text.text()
    assert len(list((parts.parts_dir() / "ult_reader").iterdir())) == 2  # 만들다 만 폴더는 남지 않는다


def test_one_click_names_a_whole_group(qtbot, store, page):
    for i in range(4):
        add_hero(store, i, 1, light=1 - i * 0.1)
    for i in range(4, 6):
        add_hero(store, i, 2)
    add_hero(store, 7, 5, group="g1")  # 잘못 섞인 그림
    p = ready(qtbot, page, 1)
    assert p.keys == ["g1", "g2"]
    p.grid.go(4)
    p.skip_button.click()
    p.search.setText("아나")
    qtbot.keyClick(p.search, Qt.Key.Key_Return)
    assert Counter(x.hero for x in labels.load(store, HeroLabel)) == {"ana": 4, None: 3} and len(p.keys) == 2
    p.buttons["genji"].click()
    p.not_hero.click()
    assert p.keys == [] and p.head.text() == "모두 골랐습니다"
    p.undo()
    assert len(p.keys) == 1
    page.leave()
    qtbot.waitUntil(lambda: not p.saving, timeout=5000)
    m = HeroMatcher.load(parts.list_parts("hero_refs")[0].path)
    assert set(m.keys) == {"ana", "genji"} and "2명" in p.state.text()


def test_same_portrait_under_two_names_is_reported(qtbot, store, page):
    add_hero(store, 0, 1, group="a")
    add_hero(store, 1, 1, group="b", light=0.9)
    p = ready(qtbot, page, 1)
    p.choose("ana")
    assert p.guess == "ana" and "닮았습니다" in p.hint.text()
    p.choose("genji")
    page.leave()
    qtbot.waitUntil(lambda: any("거의 같습니다" in m for m in page.said), timeout=5000)


def test_hero_table_refuses_nonsense(qtbot, store, page):
    p = ready(qtbot, page, 2)
    row = lambda name: next(i for i in range(p.view.rowCount()) if p.view.item(i, 0).text() == name)  # noqa: E731
    before = store.hero_table()
    for col, bad in ((2, "많음"), (2, "0"), (2, "9999"), (3, "250"), (4, "-5"), (0, ""), (0, "겐지"), (5, " "), (6, "겐지")):
        p.view.item(row("아나"), col).setText(bad)
        assert p.error.isVisible() and store.hero_table() == before and row("아나") >= 0, bad
    p.view.item(row("아나"), 2).setText("275")
    p.view.item(row("아나"), 1).setText("공격")
    p.view.item(row("아나"), 6).setText("할머니, 아나님,")
    ana = store.hero_table().get("ana")
    assert (ana.hp, ana.role, ana.aliases) == (275, "damage", ["할머니", "아나님"]) and not p.error.isVisible()
    for _ in range(3):
        p.undo()
    assert store.hero_table() == before


def test_new_hero(qtbot, store, page):
    from owc_trainer.ui.hero_table import NewHero

    d = NewHero(store.hero_table())
    qtbot.addWidget(d)
    d.show()
    d.name.setText("시험영웅")
    d.ult.setText("시험")
    for key in ("", "한글", "ana", "a b"):
        d.key.setText(key)
        d._try()
        assert d.error.isVisible() and d.result() == 0
    d.key.setText("test-hero")
    d.armor.setValue(d.hp.value())
    d._try()
    assert d.error.isVisible() and d.result() == 0
    d.armor.setValue(50)
    d._try()
    p = ready(qtbot, page, 2)
    assert p._apply(d.result_table) and store.hero_table().name("test-hero") == "시험영웅"
    p.view.setCurrentCell(next(i for i in range(p.view.rowCount()) if p.view.item(i, 7).text() == "test-hero"), 0)
    assert p.remove_button.isVisible()
    p.remove_button.click()
    assert store.hero_table().get("test-hero") is None


def test_five_thousand_labels_stay_quick(qtbot, store, page):
    import time

    blobs = {v: pack(ult_image(f"{v:02d}")) for v in range(100)}
    rows = []
    for i in range(5000):
        v = i % 100
        x = UltLabel(id=f"v{i % 7}-{i:06d}", video=f"v{i % 7}", t=float(i), slot=i % 10, guess=("number", v), conf=0.9)
        rows.append((x.id, x.approve(blobs[v], ("number", v)) if i % 2 else x, x.video, blobs[v]))
    store.docs.put_many(UltLabel.KIND, rows)
    p = ready(qtbot, page)
    assert len(p.items) == 5000
    took = []
    for _ in range(12):
        t = time.perf_counter()
        press(qtbot, p.grid, "\n")
        p.grid.repaint()
        took.append(time.perf_counter() - t)
    print("한 묶음 승인", [round(x * 1000) for x in took], "ms")
    assert sorted(took)[6] < 0.5


def test_whole_path_from_video_to_reader(qtbot, store, video, page, monkeypatch):
    """모으기 → 승인 → 학습(가짜) → 다시 켜도 그대로."""
    import owc_trainer.ult as ult

    page.enter()
    assert "새 영상 1개" in page.gather.text()
    page.gather.click()
    qtbot.waitUntil(lambda: page.busy() is None, timeout=60000)
    p = ready(qtbot, page)
    truth = {x.id: sc.moment(x.t + START).state.slots[x.slot].ult for x in p.items.values()}
    for i in range(len(p.grid.cells)):
        press(qtbot, p.grid, f"{truth[p.grid.cells[i].id]:02d}" if truth[p.grid.cells[i].id] < 100 else "r")
    h = ready(qtbot, page, 1)
    while h.keys:
        x = h.items[h.members[h.key][0]]
        h.choose(sc.hero_at(x.slot, x.t + START))
    page.leave()
    n = len(p.grid.cells)

    def fake(samples, out_dir, *, progress=None, cancel=None, base=None):
        f = Path(out_dir) / "ult.onnx"
        f.write_bytes(b"fake")
        return SimpleNamespace(onnx=f, metrics={}, samples=len(samples), notes=[])

    monkeypatch.setattr(ult, "train_ult", fake)
    p.train()
    qtbot.waitUntil(lambda: page.busy() is None and not h.saving, timeout=10000)
    page.stop()
    again = Store()
    assert len(labels.ult_samples(again)) == n and all(s.value in truth.values() for s in labels.ult_samples(again) if s.state == "number")
    assert parts.list_parts("ult_reader")[0].metrics["ult_samples"] == n
    readers, notes = library.open_readers()
    assert len(set(readers.heroes.keys)) == 11 and readers.ult is None and notes  # 가짜 인식기는 열리지 않으므로 빼고 쓴다
    again.close()


def test_approval_made_while_guessing_is_kept(store, monkeypatch):
    x = add_ult(store, 1, "42", ("number", 12))
    stale = labels.load(store, UltLabel)
    approve(store, x, ("number", 42))
    g = collect.Guesser(store)
    monkeypatch.setattr(g, "reader", lambda: ("new", object()))
    monkeypatch.setattr(collect, "read_all", lambda _r, crops: [(("number", 12), 0.9)] * len(crops))
    assert g.update(stale) == []
    y = labels.load(store, UltLabel)[0]
    assert y.status is ReviewStatus.APPROVED and y.reading == ("number", 42)


def test_much_worse_reader_is_thrown_away(store, monkeypatch):
    from owc_trainer import ult as trainer_ult

    def fake(score):
        def run(samples, folder, **kw):
            (folder / "ult.onnx").write_bytes(b"x")
            return SimpleNamespace(onnx=folder / "ult.onnx", metrics={"ult_synthetic": score}, samples=0, notes=[])
        return run

    import threading
    monkeypatch.setattr(trainer_ult, "train_ult", fake(0.98))
    good, _ = labels.train(store, lambda *_: None, threading.Event())
    monkeypatch.setattr(trainer_ult, "train_ult", fake(0.3))
    with pytest.raises(RuntimeError, match="그대로"):
        labels.train(store, lambda *_: None, threading.Event())
    assert [p.id for p in parts.list_parts("ult_reader")] == [good.id]

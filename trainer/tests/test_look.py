"""모양: 색의 대비, 라이트와 다크, 옆 목록, 작업 순서, 단축키 안내."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
from owc_core.ui import theme
from owc_trainer import library
from owc_trainer.labels import HeroLabel, UltLabel
from owc_trainer.ui import common, look
from owc_trainer.ui.flow import Flow, Step, gather
from owc_trainer.ui.keys import KeySheet
from owc_trainer.ui.main_window import MODE_KEY, MainWindow
from owc_trainer.ui.pages import PAGES
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QLabel, QWidget
from test_dataset import example
from test_library import tiny


@pytest.fixture
def day(qapp):
    """시험이 끝나면 다른 시험에 영향을 주지 않게 되돌린다."""
    look.apply(qapp, "light")
    yield qapp
    theme.apply(qapp)


@pytest.fixture
def window(day, qtbot, store):
    w = MainWindow(store)
    qtbot.addWidget(w)
    w.resize(1500, 900)
    w.show()
    yield w
    w.close()


def contrast(a: str, b: str) -> float:
    def light(c: str) -> float:
        rgb = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in QColor(c).getRgbF()[:3]]
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]

    x, y = sorted((light(a), light(b)), reverse=True)
    return (x + 0.05) / (y + 0.05)


@pytest.mark.parametrize("p", [look.DAY, look.NIGHT], ids=["light", "dark"])
def test_every_text_color_can_be_read(p):
    for back in (p.bg, p.panel, p.raised, p.hover, p.selected):
        for name in ("text", "muted"):
            assert contrast(getattr(p, name), back) >= 4.5, (name, back)
    for back in (p.bg, p.panel, p.raised):
        for name in ("accent", "blue", "red", "pov", "good", "warn", "bad"):
            assert contrast(getattr(p, name), back) >= 4.5, (name, back)
    for front, back in (("good", "good_soft"), ("warn", "warn_soft"), ("bad", "bad_soft"), ("accent", "accent_soft"), ("accent", "selected"),
                        ("on_accent", "accent"), ("on_accent", "accent_hover"), ("bg", "text"),
                        *(("text", x) for x in ("good_soft", "warn_soft", "bad_soft", "accent_soft"))):
        assert contrast(getattr(p, front), getattr(p, back)) >= 4.5, (front, back)


def test_only_weights_the_font_has():
    """Noto Sans KR에는 600이 없어 가장 가는 글씨로 나온다."""
    for p in (look.DAY, look.NIGHT):
        assert set(re.findall(r"font-weight: *(\w+)", look.sheet(p))) <= {"400", "500", "700"}
    for f in Path(inspect.getfile(look)).parent.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert "DemiBold" not in text and not re.search(r"font\([^()]*\b600\b", text), f.name


def test_colors_live_in_one_place():
    """화면 파일에 색을 바로 적으면 라이트나 다크 한쪽에서 보이지 않게 된다. 영상 위에 그리는 안내선만 예외다."""
    for f in Path(inspect.getfile(look)).parent.glob("*.py"):
        if f.name not in ("look.py", "speech_region.py"):
            assert not re.search(r"['\"]#[0-9a-fA-F]{6}['\"]", f.read_text(encoding="utf-8")), f.name


def test_mode_changes_every_open_page_and_is_remembered(window, store, qtbot):
    for name, _ in PAGES:
        assert window.open(name) and window.current == name
    chip = common.Chip("승인", "good")
    qtbot.addWidget(chip)
    icon = common.Icon("check", "TEXT")
    qtbot.addWidget(icon)

    def corner(w: QWidget) -> str:
        return w.grab().toImage().pixelColor(2, w.height() - 3).name()

    assert corner(window) == look.DAY.bg
    before = icon.grab().toImage()
    window.side.mode_picked.emit("dark")
    assert store.setting(MODE_KEY) == "dark" and theme.DARK and theme.TEXT == look.NIGHT.text
    assert corner(window) == look.NIGHT.bg and icon.grab().toImage() != before
    for name, _ in PAGES:
        window.open(name)
        page = window.pages[name].grab().toImage()
        assert page.pixelColor(3, 3).lightnessF() < 0.2, name
    window.side.mode_picked.emit("light")
    assert corner(window) == look.DAY.bg and icon.grab().toImage() == before


def test_side_list_folds_and_fits_the_window(window, store):
    assert not window.side.nav.small
    window.resize(1100, 640)
    assert window.side.nav.small  # 좁은 창에서는 알아서 접힌다
    window.resize(1500, 900)
    assert not window.side.nav.small
    window.side.folded.emit(True)
    assert window.side.nav.small and store.setting("side")
    assert [window.nav.item(i).text() for i in range(window.nav.count())] == [n for n, _ in PAGES]


def test_pages_fit_the_smallest_window(window):
    window.resize(1100, 640)
    for name, _ in PAGES:
        window.open(name)
        QApplication.processEvents()
        assert (window.width(), window.height()) == (1100, 640), name


def test_flow_counts_what_is_left(store, tmp_path):
    empty = gather(store)
    assert empty.next.page == "영상" and not any(s.done for s in empty.steps) and [s.page for s in empty.steps] == [n for n, _ in PAGES]
    library.add_files(store, [tiny(tmp_path / "가.mp4")])
    store.save_examples([example(i, i * 60.0) for i in range(3)])
    now = gather(store)
    assert now.of("영상").todo == 1 and now.of("영상").state == "분석 0 / 1개"
    assert now.of("해설 검수").state.startswith("승인 3 /") and now.of("받아쓰기").todo == 1
    assert store.docs.tally("example") == {"approved": 3} and store.docs.tally(UltLabel.KIND) == store.docs.tally(HeroLabel.KIND) == {}


def test_flow_waits_for_sentences_and_new_packages(store, tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from owc_trainer.speech.model import KIND
    from owc_trainer.ui import flow

    v = library.add_files(store, [tiny(tmp_path / "가.mp4")]).new[0]
    monkeypatch.setattr(store.docs, "filled", lambda kind, *_: {v.id} if kind == KIND else set())
    step = gather(store).of("받아쓰기")
    assert not step.done and step.todo == 1 and "'문장 만들기'를 누르세요" in step.hint
    store.save_examples([example(i, i * 9.0, v.id, approve=i < 300) for i in range(301)])
    now = gather(store)
    assert now.of("받아쓰기").done and now.of("해설 검수").done and "시험 학습" in now.of("학습").hint
    # 마지막 발행 뒤에 새로 만든 모델이 있으면 다시 발행하라고 한다
    model = NS(created_at="2026-02-01", llm=NS(examples=280))
    monkeypatch.setattr(flow.parts, "list_parts", lambda role: [model] if role == "llm" else [])
    pack = NS(manifest=NS(created_at="2026-01-01"))
    monkeypatch.setattr(flow, "list_packages", lambda: ([pack], {}))
    now = gather(store)
    assert not now.of("해설 검수").done and "700건" in now.of("해설 검수").hint and not now.of("비교와 발행").done
    pack.manifest.created_at = "2026-03-01"
    assert gather(store).of("비교와 발행").done


def test_side_shows_the_next_step(window, qtbot):
    steps = tuple(Step(n, i < 3, "상태", hint="까닭", to="받아쓰기" if i == 3 else "") for i, (n, _) in enumerate(PAGES))
    window.resize(1500, 900)
    window._count.stop()
    window.side.show_flow(Flow(steps))
    assert "해설 검수" in window.side.next_title.text() and window.side.next_why.text() == "까닭"
    window.side.next_button.click()
    assert window.current == "받아쓰기"
    late = Flow((*steps[:5], Step("비교와 발행", False, "상태", first=True)))
    assert late.next.page == "비교와 발행"


def test_flow_strip_opens_the_step(window, qtbot):
    strip = window.pages["영상"].steps
    strip.show_flow(Flow(tuple(Step(n, i == 0, "상태") for i, (n, _) in enumerate(PAGES))))
    assert "다음 할 일: 화면 인식" in strip.accessibleDescription()
    qtbot.mouseClick(strip, Qt.MouseButton.LeftButton, pos=strip.rect().center() + (strip.rect().topLeft() - strip.rect().center()) / 2)
    assert window.current == "화면 인식"


def test_thumbnail_is_made_once(store, tmp_path):
    v = library.add_files(store, [tiny(tmp_path / "가.mp4")]).new[0]
    first = library.thumbnail(v)
    assert first[:2] == b"\xff\xd8"
    v.path.unlink()
    assert library.thumbnail(v) == first


def test_shortcut_sheet_shows_every_key_of_the_page(window, qtbot):
    from owc_trainer.ui.review_page import ReviewPage

    d = KeySheet(window, "해설 검수", ReviewPage.KEYS)
    qtbot.addWidget(d)
    shown = {x.text() for x in d.findChildren(QLabel)}
    for title, rows in ReviewPage.KEYS:
        assert title in shown
        for keys, text in rows:
            assert text in shown and set(keys.split()) <= shown

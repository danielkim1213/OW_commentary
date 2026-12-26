"""이 프로그램의 색과 글."""

import pytest
from owc_core.ui import theme
from PySide6.QtCore import QPoint
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox, QDialog, QFrame, QMenu, QVBoxLayout

from owc_client.describe import pretty
from owc_client.ui import ink, look


def contrast(a: str, b: str) -> float:
    def light(c: str) -> float:
        q = QColor(c)
        r, g, b = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in (q.redF(), q.greenF(), q.blueF()))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    x, y = sorted((light(a), light(b)), reverse=True)
    return (x + 0.05) / (y + 0.05)


@pytest.mark.parametrize("p", [look.LIGHT, look.DARK], ids=["light", "dark"])
def test_words_are_readable(p):
    for back in (p.bg, p.panel, p.raised):
        low = {c: round(contrast(getattr(p, c), back), 2) for c in ("text", "muted", "blue", "red", "pov", "good", "warn", "bad")}
        assert all(v >= 4.5 for v in low.values()), (back, low)
    pairs = [(p.on_accent, p.accent), (p.on_accent, p.accent_hover), (p.text, p.hover), (p.text, p.selected), (p.good, p.good_soft), (p.warn, p.warn_soft), (p.bad, p.bad_soft)]
    pairs += [(p.text, x) for x in (p.good_soft, p.warn_soft, p.bad_soft, p.accent_soft)]
    # 진한 색 바탕에 쓰는 글자
    pairs += [("#101114" if p.dark else "#ffffff", x) for x in (p.blue, p.red, p.good, p.warn, p.pov)]
    assert all(contrast(a, b) >= 4.5 for a, b in pairs), [(a, b, round(contrast(a, b), 2)) for a, b in pairs]
    # 선과 테두리는 3:1이면 된다
    assert contrast(look._signal(p.dark), p.panel) >= 3


@pytest.mark.parametrize(("name", "want"), [
    ("Tool.to_YouTube_Media_AbCdEfGhI-1_오늘의-경기를-함께-보는-영상_001_1080p.mp4", "오늘의 경기를 함께 보는 영상"),
    ("2026-12-24 18-20-11.mkv", "2026-12-24 18-20-11"), ("replay_2026-12-24_부산.mp4", "replay 2026-12-24 부산"), (".mp4", ".mp4"), ("a.b", "a.b"),
])
def test_file_names_read_like_titles(name, want):
    assert pretty(name) == want


def test_long_words_break_into_two_lines(themed):
    s = ink.style(13)
    assert ink.lines("짧은 이름", s, 300) == ("짧은 이름",)
    out = ink.lines("띄어쓰기없이아주길게이어지는이름" * 4, s, 200)
    assert len(out) == 2 and out[1].endswith("…") and all(ink.width(x, s) <= 201 for x in out)


@pytest.mark.parametrize("mode", ["light", "dark"])
@pytest.mark.parametrize("role", ["panel", "stage", "banner", "choice"])
def test_popups_from_a_box_are_not_black(themed, mode, role):
    """묶음 안은 투명하게 그린다. 거기서 띄운 메뉴와 목록까지 투명해지면 검은 상자만 보인다."""
    theme.set_mode(mode)
    want = (look.LIGHT if mode == "light" else look.DARK).panel
    home = QDialog()
    box = QFrame()
    box.setProperty("role", role)
    QVBoxLayout(home).addWidget(box)
    pick = QComboBox()
    pick.addItems(["하나", "둘"])
    QVBoxLayout(box).addWidget(pick)
    menu = QMenu(box)
    menu.addAction("이름 고치기")
    home.show()
    seen = {}
    for name, w, up in (("메뉴", menu, lambda: menu.popup(QPoint(0, 0))), ("목록", pick.view().window(), pick.showPopup)):
        up()
        shot = w.grab().toImage()
        seen[name] = shot.pixelColor(shot.width() - 6, shot.height() // 2).name()
        w.hide()
    home.close()
    assert seen == {"메뉴": want, "목록": want}
    home.deleteLater()

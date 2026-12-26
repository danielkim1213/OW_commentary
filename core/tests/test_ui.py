import threading

import pytest
from PySide6.QtCore import Qt

from owc_core.analyze import Cancelled
from owc_core.ui import theme
from owc_core.ui.player import VideoPlayer, format_time
from owc_core.ui.tasks import Task

pytestmark = pytest.mark.xdist_group("synth")


def test_format_time():
    assert [format_time(x) for x in (0, 65.9, 3725, -3)] == ["0:00", "1:05", "1:02:05", "0:00"]


def test_player(qtbot, qapp, synth_video):
    theme.apply(qapp)
    p = VideoPlayer()
    qtbot.addWidget(p)
    errors = []
    p.failed.connect(errors.append)
    p.resize(900, 600)
    p.show()
    p.load(synth_video, fps=4)
    qtbot.waitUntil(lambda: p.duration > 59, timeout=5000)
    p.seek(22.0)
    assert p.position == pytest.approx(22.0, abs=0.05)
    p.step(2)
    assert p.position == pytest.approx(22.5, abs=0.05)
    p.set_caption("자막입니다")
    assert p.view.caption.isVisible() and p.view.caption.geometry().bottom() <= p.view.height()
    p.set_caption(None)
    assert not p.view.caption.isVisible()
    seen = []
    p.position_changed.connect(seen.append)
    p.set_range(20.0, 20.6)
    p.play()
    qtbot.wait(1600)
    assert p.playing and min(seen) >= 19.9 and max(seen) <= 20.8  # 끝에 닿으면 처음으로 돌아간다
    qtbot.keyClick(p, Qt.Key.Key_Space)
    qtbot.waitUntil(lambda: not p.playing, timeout=2000)
    p.unload()
    assert not errors


def test_player_reports_a_bad_file(qtbot, tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    p = VideoPlayer()
    qtbot.addWidget(p)
    with qtbot.waitSignal(p.failed, timeout=5000):
        p.load(bad)


def test_task_signals(qtbot):
    steps = []
    t = Task(lambda progress, cancel: (progress(0.5, "반"), 42)[1])
    t.progress.connect(lambda x, s: steps.append((x, s)))
    with qtbot.waitSignal(t.done, timeout=3000) as got:
        t.start()
    assert got.args == [42] and steps == [(0.5, "반")]

    def boom(_p, _c):
        raise ValueError("이유")

    t = Task(boom)
    with qtbot.waitSignal(t.failed, timeout=3000) as got:
        t.start()
    assert got.args == ["이유"]

    ready = threading.Event()

    def slow(_p, cancel):
        ready.set()
        cancel.wait(5)
        raise Cancelled()

    t = Task(slow)
    with qtbot.waitSignal(t.cancelled, timeout=3000):
        t.start()
        ready.wait(2)
        t.cancel()
    assert t.wait()


def test_primary_button_keeps_its_colour_inside_a_panel(qtbot, qapp):
    from PySide6.QtWidgets import QFrame, QPushButton, QVBoxLayout

    theme.apply(qapp)
    panel = QFrame()
    theme.set_role(panel, "panel")
    button = QPushButton("")
    theme.set_role(button, "primary")
    QVBoxLayout(panel).addWidget(button)
    qtbot.addWidget(panel)
    panel.resize(200, 80)
    panel.show()
    image = panel.grab().toImage()
    middle = button.geometry().center()
    ratio = image.devicePixelRatio()
    assert image.pixelColor(int(middle.x() * ratio), int(middle.y() * ratio)).name() == theme.ACCENT.lower()


def test_light_and_dark(qtbot, qapp):
    from PySide6.QtWidgets import QToolButton

    from owc_core.ui.icons import wear

    theme.apply(qapp, mode="dark")
    b = QToolButton()
    qtbot.addWidget(b)
    wear(b, "play")
    seen = []
    theme.watch.changed.connect(lambda: seen.append(theme.TEXT))

    def ink() -> str:
        im = b.icon().pixmap(18, 18).toImage()
        return max((im.pixelColor(x, y) for x in range(im.width()) for y in range(im.height())), key=lambda c: c.alpha()).name()

    assert theme.DARK and theme.BG == theme.NIGHT.bg and ink() == theme.NIGHT.text
    theme.set_mode("light")
    assert not theme.DARK and theme.BG == theme.DAY.bg and ink() == theme.DAY.text and seen == [theme.DAY.text]
    assert theme.DAY.bg in qapp.styleSheet() and theme.NIGHT.bg not in qapp.styleSheet()
    theme.set_mode("system")
    assert theme.mode() == "system" and theme.TEXT in (theme.DAY.text, theme.NIGHT.text)
    theme.set_mode("이상한 값")
    assert theme.mode() == "system"
    theme.set_mode("dark")


def _contrast(a: str, b: str) -> float:
    from PySide6.QtGui import QColor

    def light(c: str) -> float:
        q = QColor(c)
        r, g, b = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in (q.redF(), q.greenF(), q.blueF()))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    x, y = sorted((light(a), light(b)), reverse=True)
    return (x + 0.05) / (y + 0.05)


def test_colours_are_readable():
    for p in (theme.DAY, theme.NIGHT):
        for back in (p.bg, p.panel):
            assert all(_contrast(c, back) >= 4.5 for c in (p.text, p.muted, p.blue, p.red, p.good, p.warn, p.bad, p.pov)), p
        assert _contrast(p.on_accent, p.accent) >= 4.5


def test_caption_box_shrinks_again(qtbot):
    from owc_core.ui.player import VideoPlayer

    p = VideoPlayer()
    qtbot.addWidget(p)
    p.resize(700, 500)
    p.show()
    p.set_caption("짧은 말")
    small = p.view.caption.height()
    p.set_caption("아주 긴 말 " * 40)
    assert p.view.caption.height() > small
    p.set_caption("다시 짧은 말")
    assert p.view.caption.height() == small

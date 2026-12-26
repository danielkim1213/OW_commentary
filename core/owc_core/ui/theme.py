"""두 프로그램의 모양을 바꾸는 장치. 색, 글꼴, 라이트와 다크.

색은 이 모듈의 대문자 이름으로 읽는다(theme.TEXT). 라이트와 다크를 오가면 이름은 그대로고 값만 바뀐다.
그래서 색을 다른 곳에 미리 담아 두면 안 되고, 그릴 때마다 theme.TEXT처럼 읽어야 한다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QDir, QObject, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Palette:
    """한 가지 모양의 색. 필드 이름을 대문자로 쓰면 theme에서 읽을 수 있다."""

    dark: bool
    bg: str
    """맨 뒤 바탕."""
    panel: str
    """바탕 위에 놓인 묶음."""
    raised: str
    """묶음 위의 단추와 칸."""
    line: str
    hover: str
    pressed: str
    selected: str
    text: str
    muted: str
    faint: str
    """꺼진 단추, 아주 옅은 글."""
    accent: str
    """주요 단추와 고른 것."""
    accent_hover: str
    on_accent: str
    """accent 위에 쓰는 글."""
    accent_soft: str
    blue: str
    red: str
    pov: str
    """관전 화면에서 시점 선수를 표시하는 주황색."""
    good: str
    warn: str
    bad: str
    good_soft: str
    warn_soft: str
    bad_soft: str
    armor: str = "#ee8a2c"
    """체력바의 방어구. 아래 두 색과 함께 게임 화면과 같은 계열이다."""
    shield: str = "#3fa9f0"
    over: str = "#36c26b"
    """체력바의 추가 체력."""


NIGHT = Palette(
    dark=True, bg="#14171c", panel="#1c2027", raised="#272c35", line="#363d48", hover="#323945", pressed="#20252d", selected="#3b4759",
    text="#e8eaed", muted="#a3acb9", faint="#6d7683", accent="#ff9f43", accent_hover="#ffb264", on_accent="#1b1408", accent_soft="#33302b",
    blue="#3fb6e6", red="#ef5277", pov="#ff9f43", good="#5cc98a", warn="#f2c14e", bad="#ff7b72", good_soft="#1f3329", warn_soft="#38311f",
    bad_soft="#3b2526",
)
DAY = Palette(
    dark=False, bg="#f3f4f7", panel="#ffffff", raised="#f0f2f5", line="#d9dde4", hover="#e6e9ee", pressed="#dbe0e7", selected="#dfe8f7",
    text="#1a1e25", muted="#5a6473", faint="#9aa3b0", accent="#b04c06", accent_hover="#963f03", on_accent="#ffffff", accent_soft="#fdeee0",
    blue="#0f6896", red="#ba274d", pov="#b04c06", good="#17713f", warn="#7d5600", bad="#c5352b", good_soft="#e1f3e9", warn_soft="#fbf0d3",
    bad_soft="#fce6e4",
)
MODES = ("system", "light", "dark")
GAP = 8
PAD = 12
FAMILIES = ("Noto Sans KR", "Malgun Gothic")
"""앞에서부터 이 컴퓨터에 있는 것을 쓴다."""
FAMILY = FAMILIES[-1]

DARK = True
BG = PANEL = RAISED = LINE = HOVER = PRESSED = SELECTED = TEXT = MUTED = FAINT = ""
ARMOR = SHIELD = OVER = ""
ACCENT = ACCENT_HOVER = ON_ACCENT = ACCENT_SOFT = BLUE = RED = POV = GOOD = WARN = BAD = GOOD_SOFT = WARN_SOFT = BAD_SOFT = ""


class _Watch(QObject):
    changed = Signal()
    """색이 바뀌었다. 색을 그림이나 글 서식에 미리 담아 둔 곳은 이때 다시 만든다."""


watch = _Watch()
Sheet = Callable[[Palette], str]


def _put(p: Palette) -> None:
    globals().update({k.upper(): v for k, v in asdict(p).items()})


_put(NIGHT)


@lru_cache(maxsize=128)
def art(name: str, color: str, stroke: float = 2.5) -> str:
    """QSS의 url()에 넣을 아이콘 파일 경로. QSS는 파일로 된 그림만 받는다."""
    from .icons import svg

    d = Path(QDir.tempPath()) / "owc_ui"
    d.mkdir(exist_ok=True)
    f = d / f"{name}-{color.lstrip('#')}-{stroke:g}.svg"
    text = svg(name, color, stroke)
    if not f.is_file() or f.read_text(encoding="utf-8") != text:
        f.write_text(text, encoding="utf-8")
    return f.as_posix()


def base_sheet(p: Palette) -> str:
    """두 프로그램에 모두 쓰는 기본 모양. 프로그램마다 뒤에 자기 모양을 덧붙인다."""
    keys = "QPushButton, QToolButton"
    on = ", ".join(f"{w}:focus" for w in (
        "QPushButton", "QToolButton", "QLineEdit", "QPlainTextEdit", "QTextEdit", "QComboBox", "QSpinBox", "QDoubleSpinBox", "QListView",
        "QTableView", "QTreeView",
    ))
    return f"""
* {{ outline: none; }}
QWidget {{ background: {p.bg}; color: {p.text}; }}
/* 라이트와 다크를 오갈 때 Qt가 이 위젯들의 글꼴을 Windows 기본 글꼴로 되돌리므로 다시 정해 준다 */
QAbstractItemView, QHeaderView, QMenu, QToolTip {{ font-family: "{FAMILY}"; font-size: 13px; }}
QLabel, QCheckBox, QRadioButton {{ background: transparent; }}
QCheckBox, QRadioButton {{ spacing: 8px; }}
QLabel[role="muted"] {{ color: {p.muted}; }}
QLabel[role="title"] {{ font-size: 17px; font-weight: 700; }}
QLabel[role="bad"] {{ color: {p.bad}; }}
QLabel[role="warn"] {{ color: {p.warn}; }}
QLabel[role="good"] {{ color: {p.good}; }}
QFrame[role="panel"] {{ background: {p.panel}; border-radius: 8px; }}
QFrame[role="panel"] QWidget {{ background: transparent; }}
QToolTip {{ background: {p.raised}; color: {p.text}; border: 1px solid {p.line}; padding: 5px 7px; }}
{keys}, QFrame[role="panel"] QPushButton, QFrame[role="panel"] QToolButton {{ background: {p.raised}; }}
{keys} {{ border: 1px solid {p.line}; border-radius: 6px; padding: 6px 12px; min-height: 18px; }}
QPushButton:hover, QToolButton:hover, QFrame[role="panel"] QPushButton:hover, QFrame[role="panel"] QToolButton:hover {{ background: {p.hover}; }}
QPushButton:pressed, QToolButton:pressed, QFrame[role="panel"] QPushButton:pressed, QFrame[role="panel"] QToolButton:pressed {{ background: {p.pressed}; }}
QPushButton:checked, QToolButton:checked {{ border-color: {p.accent}; color: {p.accent}; }}
{on} {{ border: 1px solid {p.accent}; }}
QPushButton:disabled, QToolButton:disabled, QFrame[role="panel"] QPushButton:disabled, QFrame[role="panel"] QToolButton:disabled {{ color: {p.faint}; background: {p.panel}; }}
QPushButton[role="primary"], QFrame[role="panel"] QPushButton[role="primary"] {{ background: {p.accent}; border-color: {p.accent}; color: {p.on_accent}; font-weight: 700; }}
QPushButton[role="primary"]:hover, QFrame[role="panel"] QPushButton[role="primary"]:hover {{ background: {p.accent_hover}; }}
QPushButton[role="primary"]:disabled, QFrame[role="panel"] QPushButton[role="primary"]:disabled {{ background: {p.raised}; border-color: {p.line}; color: {p.faint}; }}
QPushButton[role="danger"] {{ color: {p.bad}; }}
QToolButton[role="icon"], QFrame[role="panel"] QToolButton[role="icon"] {{ background: transparent; border-color: transparent; padding: 6px; }}
QToolButton[role="icon"]:hover, QFrame[role="panel"] QToolButton[role="icon"]:hover {{ background: {p.hover}; }}
QToolButton[role="icon"]:focus, QFrame[role="panel"] QToolButton[role="icon"]:focus {{ border-color: {p.accent}; }}
QToolButton::menu-indicator {{ image: none; }}
QRadioButton::indicator, QCheckBox::indicator {{ width: 14px; height: 14px; border: 2px solid {p.faint}; background: {p.panel}; }}
QRadioButton::indicator {{ border-radius: 9px; }}
QCheckBox::indicator {{ border-radius: 5px; }}
QRadioButton::indicator:hover, QCheckBox::indicator:hover {{ border-color: {p.muted}; }}
QRadioButton::indicator:checked {{ width: 6px; height: 6px; border: 6px solid {p.accent}; background: {p.on_accent}; }}
QCheckBox::indicator:checked {{ border-color: {p.accent}; background: {p.accent}; image: url("{art('check', p.on_accent, 3.5)}"); }}
QRadioButton::indicator:focus, QCheckBox::indicator:focus {{ border-color: {p.text}; }}
QRadioButton::indicator:disabled, QCheckBox::indicator:disabled {{ border-color: {p.line}; }}
QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {p.panel}; border: 1px solid {p.line}; border-radius: 6px; padding: 5px 8px; selection-background-color: {p.accent}; selection-color: {p.on_accent}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url("{art('chevron-down', p.muted)}"); width: 15px; height: 15px; }}
QComboBox::down-arrow:disabled {{ image: url("{art('chevron-down', p.faint)}"); }}
QComboBox QAbstractItemView {{ background: {p.panel}; border: 1px solid {p.line}; selection-background-color: {p.selected}; selection-color: {p.text}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{ border: none; background: transparent; width: 20px; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{art('chevron-up', p.muted)}"); width: 11px; height: 11px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{art('chevron-down', p.muted)}"); width: 11px; height: 11px; }}
QListView, QTableView, QTreeView {{ background: {p.panel}; border: 1px solid {p.line}; border-radius: 8px; alternate-background-color: {p.panel}; }}
QListView::item, QTreeView::item {{ padding: 5px; }}
QListView::item:hover, QTableView::item:hover, QTreeView::item:hover {{ background: {p.hover}; }}
QListView::item:selected, QTableView::item:selected, QTreeView::item:selected {{ background: {p.selected}; color: {p.text}; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: {p.panel}; color: {p.muted}; border: none; border-bottom: 1px solid {p.line}; padding: 7px 6px; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {p.muted}; padding: 8px 14px; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {p.text}; border-bottom-color: {p.accent}; }}
QTabBar::tab:hover {{ color: {p.text}; }}
QTabBar::tab:disabled {{ color: {p.faint}; }}
QProgressBar {{ background: {p.raised}; border: none; border-radius: 4px; text-align: center; min-height: 16px; color: {p.text}; }}
QProgressBar::chunk {{ background: {p.accent}; border-radius: 4px; }}
QSlider {{ background: transparent; }}
QSlider::groove:horizontal {{ height: 4px; background: {p.line}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {p.accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {p.text}; width: 12px; margin: -4px 0; border-radius: 6px; }}
QSlider::handle:horizontal:focus {{ background: {p.accent}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {p.line}; border-radius: 3px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {p.faint}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: transparent; }}
QMenu {{ background: {p.panel}; border: 1px solid {p.line}; padding: 4px; }}
QMenu::item {{ padding: 7px 24px 7px 12px; border-radius: 4px; }}
QMenu::item:selected {{ background: {p.hover}; }}
QMenu::item:disabled {{ color: {p.faint}; }}
QMenu::separator {{ height: 1px; background: {p.line}; margin: 4px 6px; }}
"""


_looks: tuple[Palette, Palette, Sheet | None] = DAY, NIGHT, None
_mode = "dark"
_following: list[QApplication] = []
"""Windows 설정이 바뀌는 것을 듣고 있는 앱. 두 번 듣지 않게 적어 둔다."""
_switching = False


def apply(app: QApplication, light: Palette = DAY, dark: Palette = NIGHT, sheet: Sheet | None = None, mode: str = "dark") -> None:
    """프로그램을 켤 때 한 번 부른다. sheet는 기본 모양 뒤에 덧붙일 그 프로그램만의 QSS를 만드는 함수."""
    global _looks, FAMILY
    app.setStyle("Fusion")
    if QGuiApplication.platformName() == "offscreen":
        # 화면 없이 시험할 때는 Windows 글꼴이 자동으로 잡히지 않는다
        for name in ("malgun.ttf", "malgunbd.ttf"):
            QFontDatabase.addApplicationFont(f"C:/Windows/Fonts/{name}")
    have = set(QFontDatabase.families())
    FAMILY = next((f for f in FAMILIES if f in have), FAMILIES[-1])
    font.cache_clear()
    app.setFont(font(13))
    _looks = light, dark, sheet
    if app not in _following:
        _following.append(app)
        QGuiApplication.styleHints().colorSchemeChanged.connect(_system_changed)
    set_mode(mode)


@lru_cache(maxsize=64)
def font(px: int, weight: int = 400) -> QFont:
    """화소 크기와 굵기(400 보통, 500 조금 굵게, 700 굵게)로 만든 글꼴. Noto Sans KR은 600을 가장 가는 글씨로 그리므로 700으로 바꾼다."""
    f = QFont(FAMILY)
    f.setPixelSize(px)
    f.setWeight(QFont.Weight(700 if weight == 600 else weight))
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


def mode() -> str:
    """사용자가 고른 것: system, light, dark."""
    return _mode


def set_mode(name: str) -> None:
    """라이트와 다크를 바꾼다. system은 Windows 설정을 따라간다. 창의 제목 줄도 함께 바뀐다."""
    global _mode, _switching
    _mode = name if name in MODES else "system"
    hints = QGuiApplication.styleHints()
    want = {"light": Qt.ColorScheme.Light, "dark": Qt.ColorScheme.Dark, "system": Qt.ColorScheme.Unknown}[_mode]
    _switching = True  # 아래에서 한 번에 갈아입히므로 그사이의 신호는 흘려보낸다
    try:
        hints.setColorScheme(want)
    finally:
        _switching = False
    dark = want is Qt.ColorScheme.Dark or want is Qt.ColorScheme.Unknown and hints.colorScheme() is Qt.ColorScheme.Dark
    _dress(_looks[1] if dark else _looks[0])


def _system_changed(*_a) -> None:
    if _mode == "system" and not _switching:
        _dress(_looks[1] if QGuiApplication.styleHints().colorScheme() is Qt.ColorScheme.Dark else _looks[0])


def _dress(look: Palette) -> None:
    app = QApplication.instance()
    _put(look)
    p, R = QPalette(), QPalette.ColorRole
    for role, color in (
        (R.Window, look.bg), (R.Base, look.panel), (R.AlternateBase, look.raised), (R.Text, look.text), (R.WindowText, look.text),
        (R.Button, look.raised), (R.ButtonText, look.text), (R.Highlight, look.selected), (R.HighlightedText, look.text),
        (R.PlaceholderText, look.faint), (R.ToolTipBase, look.raised), (R.ToolTipText, look.text), (R.Link, look.blue),
    ):
        p.setColor(role, QColor(color))
    app.setPalette(p)
    app.setStyleSheet(base_sheet(look) + (_looks[2](look) if _looks[2] else ""))
    watch.changed.emit()


def set_role(widget, role: str) -> None:
    """QSS의 role 속성을 바꾸고 바로 다시 그리게 한다."""
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)

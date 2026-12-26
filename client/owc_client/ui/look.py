"""이 프로그램의 모양. 영상이 주인공이 되도록 바탕은 무채색으로 두고, 지금 보는 것에만 주황색을 쓴다."""

from __future__ import annotations

from owc_core.schema import Side, StatusKind
from owc_core.ui import icons, theme
from owc_core.ui.theme import Palette
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

LIGHT = Palette(
    dark=False, bg="#f1f2f4", panel="#ffffff", raised="#f3f4f6", line="#dfe2e7", hover="#e9ebee", pressed="#dcdfe4", selected="#e6e8ec",
    text="#15171c", muted="#5b616c", faint="#9298a3", accent="#1a1c22", accent_hover="#33363e", on_accent="#ffffff", accent_soft="#e6e8ec",
    blue="#0a659e", red="#bd2448", pov="#ad4a00", good="#14703f", warn="#7a5400", bad="#bf2f24", good_soft="#e0f3e8", warn_soft="#fdf0cf",
    bad_soft="#fde7e4",
)
DARK = Palette(
    dark=True, bg="#0e0f12", panel="#17181c", raised="#222429", line="#2f3238", hover="#2a2d33", pressed="#1d1f23", selected="#2e3138",
    text="#f1f2f4", muted="#a4a9b3", faint="#6d737e", accent="#f1f2f4", accent_hover="#d5d8dd", on_accent="#15171c", accent_soft="#2e3138",
    blue="#53bbf0", red="#ff6b88", pov="#ff9d42", good="#58cf8f", warn="#f0c04c", bad="#ff8075", good_soft="#17301f", warn_soft="#33290f",
    bad_soft="#3a1f1e",
)
MODES = (("system", "Windows 설정대로", "monitor"), ("light", "라이트", "sun"), ("dark", "다크", "moon"))
"""(저장하는 값, 화면에 쓰는 이름, 아이콘)"""


def banned() -> str:
    """치유 차단. 게임이 체력바에 두르는 자홍색 계열이다."""
    return "#dc7df2" if theme.DARK else "#9b2fbf"


def status_color(kind: StatusKind) -> str:
    """상태 표시의 색. 강화처럼 이로운 것은 초록으로 구별한다."""
    return banned() if kind is StatusKind.ANTIHEAL else theme.GOOD if kind is StatusKind.BOOST else theme.WARN


def sheet(p: Palette) -> str:
    """공용 모양 뒤에 덧붙이는 QSS. 굵기는 400, 500, 700만 쓴다. Noto Sans KR은 600이 아주 가늘게 나온다."""
    glow = "#40ffffff" if p.dark else "#30000000"
    # "묶음 안은 투명" 규칙은 묶음에서 띄운 메뉴에도 걸려 바탕이 검게 나온다. 그래서 뜨는 것들의 바탕은 묶음마다 다시 정한다
    boxes = [f'QFrame[role="{x}"]' for x in ("panel", "stage", "banner")] + ["QDialog", 'QDialog QFrame[role="choice"]']
    popups = ", ".join(f"{b} {w}" for b in boxes for w in ("QMenu", "QToolTip", "QComboBox QAbstractItemView"))
    return f"""
QLabel[role="title"] {{ font-size: 16px; font-weight: 700; }}
QLabel[role="page"] {{ font-size: 18px; font-weight: 700; }}
QLabel[role="big"] {{ font-size: 20px; font-weight: 700; }}
QLabel[role="strong"] {{ font-weight: 700; }}
QLabel[role="small"] {{ font-size: 12px; color: {p.muted}; }}
QLabel[role="pill"] {{ font-size: 12px; color: {p.muted}; background: {p.raised}; border-radius: 10px; padding: 2px 9px; }}
QFrame[role="panel"] {{ background: {p.panel}; border: 1px solid {p.line}; border-radius: 14px; }}
QFrame[role="panel"] QLabel[role="pill"] {{ background: {p.raised}; }}
QFrame[role="stage"] {{ background: {p.panel}; border: 1px solid {p.line}; border-radius: 14px; border-top-left-radius: 2px; border-top-right-radius: 2px; }}
QFrame[role="stage"] QWidget {{ background: transparent; }}
QFrame[role="stage"] QFrame[role="dock"] {{ background: {p.panel}; border: none; border-radius: 13px; }}

QPushButton {{ border-radius: 9px; padding: 7px 14px; font-weight: 500; background: {p.panel}; }}
QToolButton {{ border-radius: 9px; }}
QPushButton[role="primary"], QFrame[role="panel"] QPushButton[role="primary"] {{ font-weight: 500; }}
QPushButton[role="quiet"], QFrame[role="panel"] QPushButton[role="quiet"], QFrame[role="banner"] QPushButton[role="quiet"] {{
  background: transparent; border-color: transparent; color: {p.muted}; }}
QPushButton[role="quiet"]:hover, QFrame[role="panel"] QPushButton[role="quiet"]:hover {{ background: {p.hover}; color: {p.text}; }}
QPushButton[role="quiet"]:focus {{ border-color: {p.muted}; }}
QPushButton[role="job"] {{ background: {p.panel}; border-color: {p.pov}; color: {p.pov}; border-radius: 16px; padding: 6px 14px; }}
QPushButton[role="job"]:hover {{ background: {p.hover}; }}
QToolButton[role="icon"]:checked, QFrame QToolButton[role="icon"]:checked {{ background: {p.selected}; border-color: transparent; color: {p.text}; }}
QToolButton[role="icon"]:focus, QFrame[role="stage"] QToolButton[role="icon"]:focus {{ border-color: {p.muted}; }}
QFrame[role="stage"] QToolButton[role="icon"]:hover {{ background: {p.hover}; }}
QFrame[role="stage"] QToolButton[role="icon"]:checked {{ background: {p.selected}; }}

QWidget#rail {{ background: {p.bg}; }}
QToolButton[role="nav"] {{ background: transparent; border: 1px solid transparent; border-radius: 12px; padding: 8px 2px 6px 2px; font-size: 11px; color: {p.muted}; }}
QToolButton[role="nav"]:hover {{ background: {p.hover}; color: {p.text}; }}
QToolButton[role="nav"]:checked {{ background: {p.panel}; border-color: {p.line}; color: {p.text}; font-weight: 700; }}
QToolButton[role="nav"]:focus {{ border-color: {p.muted}; }}
QToolButton[role="nav"]:disabled {{ background: transparent; color: {p.faint}; }}

QFrame[role="banner"] {{ border: none; border-radius: 12px; background: {p.accent_soft}; }}
QFrame[role="banner"][tone="warn"] {{ background: {p.warn_soft}; }}
QFrame[role="banner"][tone="bad"] {{ background: {p.bad_soft}; }}
QFrame[role="banner"][tone="good"] {{ background: {p.good_soft}; }}
QFrame[role="banner"] QWidget {{ background: transparent; }}
QFrame[role="banner"] QPushButton {{ background: {p.panel}; border-color: {p.line}; }}
QFrame[role="banner"] QPushButton:hover, QFrame[role="banner"] QToolButton[role="icon"]:hover {{ background: {p.hover}; }}
QFrame[role="toast"] {{ background: {p.accent}; border: none; border-radius: 12px; }}
QFrame[role="toast"] QLabel {{ color: {p.on_accent}; font-weight: 500; }}

QFrame[role="choice"] {{ background: {p.panel}; border: 1px solid {p.line}; border-radius: 12px; }}
QFrame[role="choice"]:hover {{ border-color: {p.faint}; }}
QFrame[role="choice"][on="true"] {{ border-color: {p.accent}; background: {p.raised}; }}
QFrame[role="choice"] QRadioButton, QFrame[role="choice"] QCheckBox {{ font-weight: 500; }}

QDialog, QDialog QWidget {{ background: {p.panel}; }}
QDialog QLabel, QDialog QCheckBox, QDialog QRadioButton {{ background: transparent; }}
QDialog QFrame[role="choice"] QWidget {{ background: transparent; }}
QDialog QPushButton, QDialog QComboBox, QDialog QFrame[role="choice"] QComboBox {{ background: {p.raised}; }}
QDialog QPushButton:hover, QDialog QComboBox:hover {{ background: {p.hover}; }}
QDialog QPushButton[role="primary"] {{ background: {p.accent}; }}
QDialog QPushButton[role="primary"]:hover {{ background: {p.accent_hover}; }}
QDialog QPushButton[role="primary"]:disabled {{ background: {p.raised}; }}
QDialog QPushButton[role="danger"] {{ background: {p.bad_soft}; border-color: transparent; }}

QLineEdit, QComboBox, QSpinBox {{ border-radius: 9px; padding: 6px 10px; }}
QComboBox:hover {{ background: {p.hover}; }}
QFrame[role="panel"] QComboBox {{ background: {p.raised}; }}
QFrame[role="panel"] QComboBox:hover {{ background: {p.hover}; }}
QComboBox[role="flat"], QFrame[role="stage"] QComboBox[role="flat"] {{ background: transparent; border-color: transparent; padding: 5px 4px 5px 8px; }}
QComboBox[role="flat"]:hover, QFrame[role="stage"] QComboBox[role="flat"]:hover {{ background: {p.hover}; }}
QComboBox[role="flat"]:focus {{ border-color: {p.muted}; }}
QComboBox QAbstractItemView {{ border-radius: 0; padding: 4px; background: {p.panel}; }}

QListWidget#plain, QFrame[role="panel"] QListWidget#plain {{ background: transparent; border: none; }}
QListWidget#plain::item, QListWidget#plain::item:hover, QListWidget#plain::item:selected {{ background: transparent; }}

QProgressBar {{ min-height: 6px; max-height: 6px; border-radius: 3px; background: {p.hover}; }}
QFrame[role="panel"] QProgressBar {{ background: {p.hover}; }}
QProgressBar::chunk {{ background: {_signal(p.dark)}; border-radius: 3px; }}
QSlider::handle:horizontal:hover {{ background: {p.accent_hover}; }}

QMenu {{ border-radius: 0; padding: 5px; }}
QMenu::item {{ padding: 8px 26px 8px 10px; border-radius: 7px; }}
QMenu::icon {{ padding-left: 8px; }}
QToolTip {{ background: {p.panel}; color: {p.text}; border: 1px solid {p.line}; padding: 7px 9px; }}
{popups} {{ background: {p.panel}; }}
QFrame#help {{ background: {p.panel}; border: 1px solid {p.line}; }}
QLabel[role="key"] {{ background: {p.raised}; border: 1px solid {p.line}; border-bottom: 2px solid {p.line}; border-radius: 6px; padding: 2px 7px; font-size: 12px; font-weight: 500; }}
QScrollBar::handle {{ background: {glow}; }}
QScrollBar::handle:hover {{ background: {p.faint}; }}
"""


def wear(app: QApplication, mode: str = "system") -> None:
    """프로그램을 켤 때 한 번 부른다. 그 뒤에는 theme.set_mode로 바꾼다."""
    theme.apply(app, LIGHT, DARK, sheet, mode)
    app.setWindowIcon(app_icon())


def team_color(side: Side | None) -> str:
    """지금 모양에서 그 팀의 색. 팀이 없으면 흐린 색."""
    return theme.MUTED if side is None else theme.BLUE if side is Side.LEFT else theme.RED


def _signal(dark: bool) -> str:
    return "#ff9d42" if dark else "#e06a00"


def signal() -> str:
    """지금 보는 곳을 가리키는 선과 테두리의 주황색. 글자에는 더 진한 theme.POV를 쓴다."""
    return _signal(theme.DARK)


def ink_on() -> str:
    """팀 색처럼 진한 색 위에 쓰는 글자색. 다크에서는 색이 밝으므로 어두운 글자를 쓴다."""
    return "#101114" if theme.DARK else "#ffffff"


def app_icon() -> QIcon:
    """작업 표시줄에 나오는 그림. 그림 파일을 두지 않고 그린다."""
    out = QIcon()
    for size in (16, 24, 32, 48, 64, 128):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ff9d42"))
        p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.24, size * 0.24)
        k = size * 0.62
        icons.draw(p, "message-square-text", QRectF((size - k) / 2, (size - k) / 2, k, k), "#15171c", 2.6)
        p.end()
        out.addPixmap(pm)
    return out

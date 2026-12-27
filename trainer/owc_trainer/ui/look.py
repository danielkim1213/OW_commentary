"""학습 프로그램의 모양. 색과 간격, 부품의 생김새는 여기서만 정한다.

오래 들여다보는 화면이라 바탕은 조용한 회색으로 두고, 색은 뜻이 있을 때만 쓴다.
보라는 지금 고른 것과 다음에 누를 것, 초록과 노랑과 빨강은 상태, 파랑과 분홍은 두 팀이다.
글씨 굵기는 400, 500, 700만 쓴다. Noto Sans KR에는 600이 없어 가장 가는 글씨로 나온다.
"""

from __future__ import annotations

from owc_core.ui import appicon, theme
from owc_core.ui.theme import Palette
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

EDGE = 20
"""화면 가장자리의 빈 자리."""
SPACE = 14
"""묶음 사이의 빈 자리."""

DAY = Palette(
    dark=False, bg="#f5f5f7", panel="#ffffff", raised="#f1f1f4", line="#e1e1e7", hover="#ececf1", pressed="#e0e0e7", selected="#ebe8fb",
    text="#1c1c22", muted="#5b5b68", faint="#8f8f9d", accent="#5b49c8", accent_hover="#4c3bb4", on_accent="#ffffff", accent_soft="#efecfc",
    blue="#0f6896", red="#b72750", pov="#a34a08", good="#17713f", warn="#7d5600", bad="#bb2d27", good_soft="#e2f3e8", warn_soft="#fbf0d4",
    bad_soft="#fce8e6",
)
NIGHT = Palette(
    dark=True, bg="#131317", panel="#1b1b21", raised="#25252d", line="#2f2f39", hover="#2a2a33", pressed="#212129", selected="#2d2a47",
    text="#ececf0", muted="#a3a3b1", faint="#747483", accent="#a497ff", accent_hover="#b7adff", on_accent="#15102f", accent_soft="#28243f",
    blue="#4db9e6", red="#f0708f", pov="#ffa552", good="#5fcb8e", warn="#ecc058", bad="#ff8078", good_soft="#1c3126", warn_soft="#352d1a",
    bad_soft="#3b2325",
)


def sheet(p: Palette) -> str:
    """기본 모양 뒤에 덧붙이는 학습 프로그램만의 모양."""
    chevron = theme.art("chevron-down", p.muted)
    # 라이트와 다크를 오갈 때 Qt가 목록과 메뉴의 글꼴만 Windows 기본 글꼴로 되돌려 놓아, 글꼴 이름을 여기서 다시 정한다
    out = f"""
QAbstractItemView, QHeaderView, QMenu, QToolTip {{ font-family: "{theme.FAMILY}"; font-size: 13px; }}
QLabel[role="page"] {{ font-size: 19px; font-weight: 700; }}
QLabel[role="title"] {{ font-size: 14px; font-weight: 700; }}
QLabel[role="lead"] {{ font-size: 16px; font-weight: 700; }}
QLabel[role="big"] {{ font-size: 25px; font-weight: 700; }}
QLabel[role="small"] {{ font-size: 12px; color: {p.muted}; }}
QLabel[role="sentence"] {{ font-size: 16px; }}
QWidget QLabel[role="chip"] {{ font-size: 12px; font-weight: 500; border-radius: 9px; padding: 2px 9px; background: {p.raised}; color: {p.muted}; }}
QWidget QLabel[role="chip"][tone="good"] {{ background: {p.good_soft}; color: {p.good}; }}
QWidget QLabel[role="chip"][tone="warn"] {{ background: {p.warn_soft}; color: {p.warn}; }}
QWidget QLabel[role="chip"][tone="bad"] {{ background: {p.bad_soft}; color: {p.bad}; }}
QWidget QLabel[role="chip"][tone="accent"] {{ background: {p.accent_soft}; color: {p.accent}; }}
QWidget QLabel[role="key"] {{ font-size: 11px; font-weight: 500; color: {p.muted}; background: {p.panel}; border: 1px solid {p.line}; border-bottom-width: 2px; border-radius: 4px; padding: 0px 5px; min-height: 16px; }}
QWidget QLabel[role="step"] {{ font-size: 12px; font-weight: 700; color: {p.accent}; background: {p.accent_soft}; border-radius: 11px; min-width: 22px; max-width: 22px; min-height: 22px; max-height: 22px; }}

QFrame[role="panel"] {{ background: {p.panel}; border: 1px solid {p.line}; border-radius: 10px; }}
QFrame[role="rule"] {{ background: {p.line}; border: none; min-height: 1px; max-height: 1px; }}
QWidget[role="side"] {{ background: {p.bg}; border: none; border-right: 1px solid {p.line}; }}
QFrame[role="side"] QWidget {{ background: transparent; }}
QFrame[role="card"] {{ background: {p.panel}; border: 1px solid {p.line}; border-radius: 9px; }}
QFrame[role="segment"] {{ background: {p.raised}; border: 1px solid {p.line}; border-radius: 8px; }}
QFrame[role="segment"] QPushButton, QFrame[role="segment"] QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 4px 10px; min-height: 17px; color: {p.muted}; }}
QFrame[role="segment"] QPushButton:hover, QFrame[role="segment"] QToolButton:hover {{ color: {p.text}; }}
QFrame[role="segment"] QPushButton:checked, QFrame[role="segment"] QToolButton:checked {{ background: {p.panel if not p.dark else p.pressed}; border-color: {p.line}; color: {p.text}; font-weight: 500; }}
QFrame[role="banner"] {{ background: {p.warn_soft}; border: none; border-radius: 9px; }}
QFrame[role="banner"][tone="bad"] {{ background: {p.bad_soft}; }}
QFrame[role="banner"][tone="good"] {{ background: {p.good_soft}; }}
QFrame[role="banner"][tone="info"] {{ background: {p.accent_soft}; }}
QFrame[role="banner"] QWidget {{ background: transparent; }}
QFrame[role="toast"] {{ background: {p.text}; border: none; border-radius: 9px; }}
QFrame[role="toast"] QLabel {{ color: {p.bg}; font-weight: 500; }}

QPushButton, QToolButton {{ border-radius: 7px; }}
QWidget QPushButton[role="ghost"], QFrame[role="panel"] QPushButton[role="ghost"], QFrame[role="banner"] QPushButton[role="ghost"] {{ background: transparent; border-color: transparent; color: {p.muted}; }}
QWidget QPushButton[role="ghost"]:hover, QFrame[role="panel"] QPushButton[role="ghost"]:hover {{ background: {p.hover}; color: {p.text}; }}
QWidget QPushButton[role="ghost"]:focus {{ border-color: {p.accent}; }}
QWidget QPushButton[role="danger"]:hover, QFrame[role="panel"] QPushButton[role="danger"]:hover {{ background: {p.bad_soft}; border-color: {p.bad}; }}
QWidget QPushButton[role="danger"]:disabled {{ color: {p.faint}; }}
QWidget QPushButton[role="late"] {{ color: {p.warn}; }}
QWidget QPushButton[role="late"]:hover, QFrame[role="panel"] QPushButton[role="late"]:hover {{ background: {p.warn_soft}; border-color: {p.warn}; }}
QWidget QPushButton[role="late"]:disabled {{ color: {p.faint}; }}
QPushButton:checked, QFrame[role="panel"] QPushButton:checked {{ background: {p.accent_soft}; }}

QComboBox {{ padding: 5px 2px 5px 10px; min-height: 18px; }}
QComboBox::drop-down {{ width: 22px; }}
QComboBox QAbstractItemView {{ padding: 4px; }}
QComboBox QAbstractItemView::item {{ min-height: 20px; border-radius: 5px; padding: 4px 6px; }}
QLineEdit, QSpinBox, QDoubleSpinBox {{ min-height: 18px; }}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {p.faint}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {p.accent}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {{ color: {p.faint}; }}
QPlainTextEdit[role="sentence"] {{ font-size: 16px; padding: 6px 8px; }}

QTabBar::tab {{ padding: 7px 2px 8px 2px; margin-right: 22px; font-weight: 500; }}
QTabBar::tab:focus {{ color: {p.accent}; }}

QTableView, QListView {{ border-radius: 10px; padding: 0px; }}
QTableView {{ gridline-color: transparent; }}
QTableView::item {{ padding: 5px 8px; border-bottom: 1px solid {p.line}; }}
QTableView::item:selected {{ color: {p.text}; }}
QHeaderView::section {{ font-size: 12px; padding: 8px 10px; background: transparent; }}
QPushButton[tight="true"] {{ padding: 5px 2px; }}
QListView[role="nav"], QListView[role="plain"] {{ border: none; background: transparent; }}
QListView[role="rows"] {{ padding: 4px; }}
QListView[role="rows"]::item {{ border-radius: 6px; }}

QProgressBar, QFrame[role="panel"] QProgressBar, QDialog QProgressBar {{ background: {p.raised}; }}
QProgressBar[role="thin"], QFrame[role="panel"] QProgressBar[role="thin"], QFrame[role="card"] QProgressBar[role="thin"] {{ background: {p.line if p.dark else p.pressed}; min-height: 6px; max-height: 6px; border-radius: 3px; }}
QProgressBar[role="thin"]::chunk {{ border-radius: 3px; }}

QDialog, QMessageBox {{ background: {p.panel}; }}
QDialog QWidget {{ background: transparent; }}
"""
    # "묶음 안은 투명" 규칙이 더 강해서, 묶음과 창 안에 뜨는 목록과 메뉴와 단추의 바탕은 다시 정해 준다
    for box in ('QFrame[role="panel"]', 'QFrame[role="card"]', 'QFrame[role="side"]', "QDialog"):
        out += f"""
{box} QComboBox QAbstractItemView, {box} QMenu, {box} QToolTip {{ background: {p.panel}; border: 1px solid {p.line}; }}
{box} QComboBox::down-arrow {{ image: url("{chevron}"); }}
{box} QFrame[role="banner"] {{ background: {p.warn_soft}; }}
{box} QFrame[role="banner"][tone="bad"] {{ background: {p.bad_soft}; }}
{box} QFrame[role="banner"][tone="good"] {{ background: {p.good_soft}; }}
{box} QFrame[role="banner"][tone="info"] {{ background: {p.accent_soft}; }}
"""
    out += f"""
QDialog QPushButton {{ background: {p.raised}; }}
QDialog QPushButton:hover {{ background: {p.hover}; }}
QDialog QPushButton:pressed {{ background: {p.pressed}; }}
QDialog QPushButton:disabled {{ background: {p.panel}; }}
QDialog QPushButton[role="primary"] {{ background: {p.accent}; }}
QDialog QPushButton[role="primary"]:hover {{ background: {p.accent_hover}; }}
QDialog QPushButton[role="primary"]:disabled {{ background: {p.raised}; }}
QDialog QCheckBox::indicator, QDialog QRadioButton::indicator {{ background: {p.panel}; }}
QDialog QCheckBox::indicator:checked {{ background: {p.accent}; }}
QFrame[role="banner"] QPushButton {{ background: {p.panel}; }}
QFrame[role="banner"] QPushButton:hover {{ background: {p.hover}; }}
"""
    return out


def apply(app: QApplication, mode: str = "system") -> None:
    theme.apply(app, DAY, NIGHT, sheet, mode)
    app.setWindowIcon(app_icon())


def app_icon() -> QIcon:
    """작업 표시줄에 나오는 그림. 해설 프로그램과 헷갈리지 않게 이 프로그램의 보라색을 쓴다."""
    return appicon.app_icon("graduation-cap", DAY.accent, DAY.on_accent)

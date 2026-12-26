"""영웅 자료표 고치기. 맞는 값이면 바로 저장하고, 잘못된 값이면 저장하지 않고 이유를 알려 준다."""

from __future__ import annotations

import re

from owc_core.heroes import ROLE_KO, Hero, HeroTable, default_table
from owc_core.ui import theme
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFormLayout, QHeaderView, QLineEdit, QSpinBox, QStyledItemDelegate, QTableWidget,
    QTableWidgetItem, QWidget,
)

from ..store import Store
from .common import Combo, Dialog, button, column, label, row, say

COLUMNS = ("이름", "역할", "최대 체력", "방어구", "보호막", "궁극기", "별명 (쉼표로 나눔)", "영문 id")
HP = (50, 1500)
AMOUNTS = {2: "hp", 3: "armor", 4: "shield"}
"""수치를 적는 칸."""
ID = 7
ROLE_OF = {ko: k for k, ko in ROLE_KO.items()}


def check(t: HeroTable) -> str | None:
    """잘못된 점. 없으면 None. 이름이 겹치면 글에서 누구인지 가릴 수 없다."""
    names: dict[str, str] = {}
    for h in t.heroes:
        if not h.ko.strip():
            return "이름이 비어 있습니다"
        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", h.key):
            return "영문 id에는 영어 소문자, 숫자, 붙임표만 쓸 수 있습니다. 예: soldier-76"
        if not HP[0] <= h.hp <= HP[1]:
            return f"체력은 {HP[0]}~{HP[1]} 사이의 숫자여야 합니다"
        if h.armor + h.shield >= h.hp:
            return "최대 체력은 방어구와 보호막을 더한 것보다 커야 합니다"
        if not h.ult.strip():
            return "궁극기 이름이 비어 있습니다"
        for n in (h.ko, *h.aliases):
            if names.setdefault(n.casefold(), h.key) != h.key:
                return f"'{n}'은(는) 이미 {t.name(names[n.casefold()])}에 있는 이름입니다"
    twice = [k for k in (h.key for h in t.heroes) if [h.key for h in t.heroes].count(k) > 1]
    return f"영문 id '{twice[0]}'은(는) 이미 있습니다" if twice else None


class RolePicker(QStyledItemDelegate):
    def createEditor(self, parent, _option, _index):  # noqa: N802
        w = QComboBox(parent)
        w.addItems(list(ROLE_KO.values()))
        return w

    def setEditorData(self, w, index) -> None:  # noqa: N802
        w.setCurrentText(index.data())

    def setModelData(self, w, model, index) -> None:  # noqa: N802
        model.setData(index, w.currentText())


class NewHero(Dialog):
    def __init__(self, table: HeroTable, parent: QWidget | None = None):
        super().__init__(parent, "새 영웅 추가")
        self.table = table
        self.name, self.ult = QLineEdit(), QLineEdit()
        self.key = QLineEdit(placeholderText="예: jetpack-cat")
        self.aliases = QLineEdit(placeholderText="쉼표로 나눔. 없으면 비워 두세요")
        self.role = Combo()
        self.role.addItems(list(ROLE_KO.values()))
        self.hp = QSpinBox(minimum=HP[0], maximum=HP[1], singleStep=25, value=250)
        self.armor, self.shield = (QSpinBox(maximum=HP[1], singleStep=25) for _ in range(2))
        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(9)
        for text, w in (
            ("이름", self.name), ("영문 id", self.key), ("역할", self.role), ("최대 체력", self.hp),
            ("그중 방어구", self.armor), ("그중 보호막", self.shield), ("궁극기", self.ult), ("별명", self.aliases),
        ):
            form.addRow(label(text, "muted"), w)
        self.error = label("", "bad", wrap=True)
        self.error.hide()
        self.fill(label("새 영웅 추가", "lead"), form, self.error, row(1, button("취소", self.reject), button("추가", self._try, "primary")), spacing=14)

    def _try(self) -> None:
        # 잘못된 값이면 만드는 순간 오류가 나므로, 검사는 아래에서 이유와 함께 한다
        h = Hero.model_construct(
            key=self.key.text().strip().lower(), ko=self.name.text().strip(), role=ROLE_OF[self.role.currentText()],
            hp=self.hp.value(), armor=self.armor.value(), shield=self.shield.value(),
            ult=self.ult.text().strip(), aliases=_split(self.aliases.text()),
        )
        # 겹치는 id는 표를 만들 때 바로 거부되므로 검사부터 한다
        self.result_table = HeroTable.model_construct(version=self.table.version, heroes=[*self.table.heroes, h])
        why = check(self.result_table)
        if why:
            say(self.error, why, "bad")
        else:
            self.accept()


def _split(text: str) -> list[str]:
    return list(dict.fromkeys(x.strip() for x in text.split(",") if x.strip()))


class HeroTablePanel(QWidget):
    message = Signal(str)

    def __init__(self, store: Store):
        super().__init__()
        self.store = store
        self.data = store.hero_table()
        self._undo: list[HeroTable] = []
        self.view = QTableWidget(0, len(COLUMNS))
        self.view.setHorizontalHeaderLabels(COLUMNS)
        self.view.verticalHeader().hide()
        self.view.verticalHeader().setDefaultSectionSize(36)
        self.view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.view.setShowGrid(False)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.view.setItemDelegateForColumn(1, RolePicker(self.view))
        self.view.setAccessibleName("영웅 자료표")
        head = self.view.horizontalHeader()
        head.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        head.setHighlightSections(False)
        for i, w in enumerate((140, 70, 84, 70, 70, 180, 0, 140)):
            head.setSectionResizeMode(i, QHeaderView.ResizeMode.Interactive if w else QHeaderView.ResizeMode.Stretch)
            if w:
                self.view.setColumnWidth(i, w)
        self.view.cellChanged.connect(self._edited)
        self.view.currentCellChanged.connect(lambda *_: self._buttons())
        self.search = QLineEdit(placeholderText="영웅 찾기")
        self.search.setFixedWidth(220)
        self.search.textChanged.connect(self._filter)
        self.error = label("", "bad", wrap=True)
        self.error.hide()
        self.undo_button = button("되돌리기", self.undo, "ghost", icon="undo-2")
        self.remove_button = button("이 영웅 빼기", self.remove, "danger", tip="직접 추가한 영웅만 뺄 수 있습니다", icon="trash-2")
        theme.watch.changed.connect(self._paint)
        self.setLayout(column(
            row(
                self.search, label("칸을 두 번 눌러 고치면 바로 저장됩니다. 최대 체력은 5대5 기준이며 방어구와 보호막을 포함합니다.", "small"), 1,
                self.undo_button, self.remove_button, button("새 영웅 추가…", self.add, "primary", icon="plus"),
            ),
            self.error, self.view,
        ))
        self.fill()

    def enter(self) -> None:
        self.data = self.store.hero_table()
        self.fill()

    def fill(self) -> None:
        self.view.blockSignals(True)
        self.view.setRowCount(len(self.data.heroes))
        for i, h in enumerate(sorted(self.data.heroes, key=lambda h: h.ko)):
            for k, text in enumerate((h.ko, ROLE_KO[h.role], str(h.hp), str(h.armor), str(h.shield), h.ult, ", ".join(h.aliases), h.key)):
                it = QTableWidgetItem(text)
                it.setData(Qt.ItemDataRole.UserRole, h.key)
                if k == ID:
                    # 라벨과 분석 결과가 id로 이어져 있어 바꾸면 끊어진다
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.view.setItem(i, k, it)
        self.view.blockSignals(False)
        self._paint()
        self._filter()
        self._buttons()

    def _paint(self) -> None:
        """고칠 수 없는 칸은 흐리게."""
        self.view.blockSignals(True)
        for i in range(self.view.rowCount()):
            self.view.item(i, ID).setForeground(QColor(theme.MUTED))
        self.view.blockSignals(False)

    def _filter(self) -> None:
        t = self.search.text().strip().casefold()
        for i in range(self.view.rowCount()):
            self.view.setRowHidden(i, not any(t in self.view.item(i, k).text().casefold() for k in (0, 1, 5, 6, ID)))

    def _buttons(self) -> None:
        it = self.view.item(self.view.currentRow(), 0)
        self.remove_button.setVisible(it is not None and default_table().get(it.data(Qt.ItemDataRole.UserRole)) is None)
        self.undo_button.setEnabled(bool(self._undo))

    def _edited(self, i: int, k: int) -> None:
        it = self.view.item(i, k)
        key, text = it.data(Qt.ItemDataRole.UserRole), it.text().strip()
        h = self.data.get(key)
        if k in AMOUNTS and not text.isdecimal():
            self._refuse(f"{COLUMNS[k]}에는 숫자만 적을 수 있습니다")
            return
        match k:
            case 0 | 5:
                change = {"ko" if k == 0 else "ult": text}
            case 1:
                change = {"role": ROLE_OF.get(text, h.role)}
            case 2 | 3 | 4:
                change = {AMOUNTS[k]: int(text)}
            case _:
                change = {"aliases": _split(text)}
        heroes = [x.model_copy(update=change) if x.key == key else x for x in self.data.heroes]
        self._apply(HeroTable.model_construct(version=self.data.version, heroes=heroes))

    def _apply(self, t: HeroTable) -> bool:
        why = check(t)
        if why:
            self._refuse(why)
            return False
        say(self.error, "")
        if t != self.data:
            self._undo.append(self.data)
            self.data = t
            self.store.save_hero_table(t)
            self.message.emit("영웅 자료표를 저장했습니다")
        it, col = self.view.item(self.view.currentRow(), 0), self.view.currentColumn()
        key = it.data(Qt.ItemDataRole.UserRole) if it else None
        self.fill()
        # 이름을 고치면 순서가 바뀌므로 줄 번호가 아니라 영웅을 따라간다
        at = next((i for i in range(self.view.rowCount()) if self.view.item(i, ID).text() == key), -1)
        self.view.setCurrentCell(at, col if at >= 0 else -1)
        return True

    def _refuse(self, why: str) -> None:
        say(self.error, f"{why}. 저장하지 않고 원래 값으로 되돌렸습니다.", "bad")
        self.fill()

    def add(self) -> None:
        d = NewHero(self.data, self)
        if d.exec() and self._apply(d.result_table):
            self.search.clear()
            i = next(i for i in range(self.view.rowCount()) if self.view.item(i, ID).text() == d.key.text().strip().lower())
            self.view.setCurrentCell(i, 0)

    def remove(self) -> None:
        key = self.view.item(self.view.currentRow(), 0).data(Qt.ItemDataRole.UserRole)
        self._apply(HeroTable(version=self.data.version, heroes=[h for h in self.data.heroes if h.key != key]))

    def undo(self) -> None:
        if self._undo:
            self.data = self._undo.pop()
            self.store.save_hero_table(self.data)
            say(self.error, "")
            self.message.emit("영웅 자료표를 바로 전으로 되돌렸습니다")
            self.fill()

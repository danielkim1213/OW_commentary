"""용어 사전을 보고 고치는 창."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QLineEdit, QTableWidget, QTableWidgetItem, QWidget

from ..speech.glossary import TermError, load_terms, remove_terms, save_term
from ..store import Store
from .common import Dialog, button, label, row, say


class GlossaryDialog(Dialog):
    def __init__(self, store: Store, parent: QWidget | None = None):
        super().__init__(parent, "용어 사전", 560)
        self.store = store
        self.resize(560, 540)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["잘못 적힌 말", "바른 말"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(36)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemChanged.connect(self._edited)
        self.wrong, self.right = QLineEdit(placeholderText="잘못 적힌 말"), QLineEdit(placeholderText="바른 말")
        self.right.returnPressed.connect(self.add)
        self.error = label(role="bad", wrap=True)
        self.error.hide()
        self.fill(
            label("용어 사전", "lead"),
            label("다음 받아쓰기부터 자동으로 고칩니다. 낱말 전체가 맞을 때만 바꾸고, 뒤에 붙은 조사는 알아서 맞춥니다. 칸을 두 번 누르면 고칠 수 있습니다.", "muted", True),
            row(self.wrong, self.right, button("추가", self.add, "primary", icon="plus")), self.error, self.table,
            row(button("고른 말 지우기", self.remove, "danger", icon="trash-2"), 1, button("닫기", self.accept)),
        )
        self.layout().setStretchFactor(self.table, 1)
        self.show_terms()

    def show_terms(self) -> None:
        self.table.blockSignals(True)
        terms = load_terms(self.store)
        self.table.setRowCount(len(terms))
        for row, t in enumerate(terms):
            for col, s in enumerate((t.wrong, t.right)):
                item = QTableWidgetItem(s)
                item.setData(Qt.ItemDataRole.UserRole, t.wrong)
                self.table.setItem(row, col, item)
        self.table.blockSignals(False)

    def add(self) -> None:
        if self._save(self.wrong.text(), self.right.text()):
            self.wrong.clear()
            self.right.clear()
            self.wrong.setFocus()

    def _save(self, wrong: str, right: str) -> bool:
        try:
            save_term(self.store, wrong, right)
            say(self.error, "", "bad")
            return True
        except TermError as e:
            say(self.error, str(e), "bad")
            return False
        finally:
            self.show_terms()

    def _edited(self, item: QTableWidgetItem) -> None:
        old = item.data(Qt.ItemDataRole.UserRole)
        wrong, right = (self.table.item(item.row(), c).text() for c in (0, 1))
        if self._save(wrong, right) and wrong.strip().lower() != old.lower():
            remove_terms(self.store, [old])
            self.show_terms()

    def remove(self) -> None:
        remove_terms(self.store, {i.data(Qt.ItemDataRole.UserRole) for i in self.table.selectedItems()})
        self.show_terms()

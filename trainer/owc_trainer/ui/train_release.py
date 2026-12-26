"""발행 탭. 결과물을 골라 클라이언트가 가져갈 모델 패키지로 묶는다."""

from __future__ import annotations

from typing import TYPE_CHECKING

from owc_core.package import PackageError, list_packages, next_version
from owc_core.ui.tasks import Task
from owc_core.ui.theme import PAD
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QGridLayout, QHeaderView, QLabel, QLayout, QLineEdit, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..llm import release as rel
from . import common
from .common import Combo, Hint, button, column, row, section, thin_bar
from .look import SPACE

if TYPE_CHECKING:
    from ..store import Store

NONE = "넣지 않음"


def panel(*widgets: QWidget | QLayout) -> tuple[QFrame, QVBoxLayout]:
    f = common.panel(*widgets, pad=16)
    return f, f.layout()


def label(text: str = "", role: str | None = None, wrap: bool = True) -> QLabel:
    return common.label(text, role or "", wrap)


def fill_when_empty(lay: QVBoxLayout, w: QLabel) -> None:
    """표가 비어 숨겨졌을 때 안내 글이 그 자리를 채워, 제목이 가운데로 밀리지 않게 한다."""
    w.setAlignment(Qt.AlignmentFlag.AlignTop)
    lay.setStretchFactor(w, 1)


def table(*heads: str, stretch: int = 0) -> QTableWidget:
    t = QTableWidget(0, len(heads))
    t.setHorizontalHeaderLabels(heads)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(36)
    t.setVerticalScrollMode(QTableWidget.ScrollMode.ScrollPerPixel)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
    t.setShowGrid(False)
    t.setWordWrap(False)
    h = t.horizontalHeader()
    h.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    h.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    h.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    h.setHighlightSections(False)
    return t


def fill(t: QTableWidget, rows: list[list[str]]) -> None:
    t.setRowCount(len(rows))
    for r, texts in enumerate(rows):
        for c, text in enumerate(texts):
            it = QTableWidgetItem(text)
            it.setToolTip(text)
            t.setItem(r, c, it)


class ReleasePanel(QWidget):
    message = Signal(str)
    go = Signal(str, str)

    def __init__(self, store: "Store", parent: QWidget | None = None):
        super().__init__(parent)
        self.store = store
        self.task: Task | None = None
        self.boxes = {k: Combo() for k in ("ult", "heroes", "llm")}
        for b in self.boxes.values():
            b.setMinimumWidth(240)
            b.currentIndexChanged.connect(self._check)
        self.hero_table = label(wrap=False)
        self.season = QLineEdit(placeholderText="예: 2026 시즌 4 (비워 둬도 됩니다)")
        self.notes = QLineEdit(placeholderText="이 버전에서 달라진 점 (비워 둬도 됩니다)")
        self.version = label(role="title", wrap=False)
        self.block, self.warn = Hint("bad"), Hint("warn")
        self.inside = label(role="small")
        self.fix = button("화면 인식에서 만들기", lambda: self.go.emit("화면 인식", ""), icon="scan-eye")
        self.fix.hide()
        self.bar, self.doing = thin_bar(), label(role="small", wrap=False)
        for w in (self.bar, self.doing):
            w.hide()
        self.button = button("발행", self.publish, "primary", icon="rocket")

        grid = QGridLayout()
        grid.setHorizontalSpacing(PAD)
        grid.setVerticalSpacing(9)
        # 넣을 것은 왼쪽, 적을 것은 오른쪽에 나란히 둔다
        for i, (name, w) in enumerate((
            ("궁극기 % 인식", self.boxes["ult"]), ("영웅 기준 이미지", self.boxes["heroes"]), ("해설 모델", self.boxes["llm"]),
            ("시즌", self.season), ("메모", self.notes), ("영웅 자료표", self.hero_table),
        )):
            k = label(name, "muted", wrap=False)
            k.setBuddy(w)
            if i >= 3:
                k.setContentsMargins(18, 0, 0, 0)
            grid.addWidget(k, i % 3, i // 3 * 2)
            grid.addWidget(w, i % 3, i // 3 * 2 + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        low = row(label("새 버전", "muted", wrap=False), self.version, self.doing, self.bar, 1, self.button, spacing=10)
        low.setStretchFactor(self.bar, 4)
        make, _ = panel(section("새 패키지 만들기", "package-plus"), grid, self.inside, self.warn, self.block, row(self.fix, 1), low)
        make.layout().setSpacing(12)

        self.list = table("버전", "발행한 때", "해설 모델", "정확도", "메모", stretch=4)
        self.empty = label("아직 발행한 패키지가 없습니다.", "muted")
        self.broken = Hint("bad")
        done, lay = panel(section("발행한 패키지", "boxes"), self.empty, self.list, self.broken)
        lay.setStretch(2, 1)
        fill_when_empty(lay, self.empty)
        self.setLayout(column(make, done, spacing=SPACE))
        self.layout().setContentsMargins(0, SPACE, 0, 0)
        self.layout().setStretch(1, 1)

    def enter(self) -> None:
        found = {"ult": rel.reader_choices("ult_reader"), "heroes": rel.reader_choices("hero_refs"), "llm": rel.llm_choices()}
        for key, items in found.items():
            box, had = self.boxes[key], self.boxes[key].currentData()
            box.blockSignals(True)
            box.clear()
            box.addItem(NONE, None)
            for c in items:
                box.addItem(c.label, c)
                box.setItemData(box.count() - 1, c.label, Qt.ItemDataRole.ToolTipRole)
            first = 1 + (rel.default_llm(items) if key == "llm" else 0)
            again = next((i for i in range(1, box.count()) if had and box.itemData(i).path == had.path), min(first, box.count() - 1))
            box.setCurrentIndex(again)
            box.blockSignals(False)
        t = self.store.hero_table()
        self.hero_table.setText(f"{t.version} · 영웅 {len(t.heroes)}명")
        self._check()
        self._show_packages()

    def _picks(self) -> list:
        return [self.boxes[k].currentData() for k in ("ult", "heroes", "llm")]

    def _check(self) -> None:
        blocks, warns = rel.notices(*self._picks())
        have, lack = self._contents()
        self.inside.setText("들어갈 것: " + ", ".join(have) + ("\n빠진 것: " + "\n빠진 것: ".join(lack) if lack else "\n빠진 것 없음"))
        self.fix.setVisible(any(self.boxes[k].count() < 2 for k in ("ult", "heroes")))
        self.block.setText("\n".join(blocks))
        self.warn.setText("\n".join(warns))
        self.version.setText(next_version())
        self.button.setEnabled(not blocks and not self.busy)

    def _contents(self) -> tuple[list[str], list[str]]:
        return rel.contents(*self._picks(), {k: b.count() > 1 for k, b in self.boxes.items()})

    @property
    def busy(self) -> bool:
        return self.task is not None and self.task.running

    def publish(self) -> None:
        if self.busy:
            return
        have, lack = self._contents()
        if lack:
            text = "빠진 것\n" + "\n".join(f"· {x}" for x in lack) + "\n\n들어갈 것\n" + "\n".join(f"· {x}" for x in have)
            if not common.ask(self, "빠진 것이 있습니다", text, "이대로 발행", "돌아가기"):
                return
        picks, season, notes = self._picks(), self.season.text().strip(), self.notes.text().strip()
        self.task = Task(lambda progress, _cancel: rel.release(self.store, *picks, season=season, notes=notes, progress=progress), self)
        self.task.progress.connect(self._progress)
        self.task.done.connect(lambda p: self._ended(f"발행했습니다: {p.version}", "good"))
        self.task.failed.connect(lambda e: self._ended(f"발행하지 못했습니다. {e}", "bad"))
        self.task.start()
        self.button.setEnabled(False)
        self._progress(0.0, "준비하는 중")
        for w in (self.bar, self.doing):
            w.show()

    def _progress(self, x: float, text: str) -> None:
        self.bar.setValue(int(x * 1000))
        self.doing.setText(text)

    def _ended(self, text: str, role: str) -> None:
        self.task.wait()
        for w in (self.bar, self.doing):
            w.hide()
        if role == "good":
            self.notes.clear()
        self.enter()
        if role == "bad":
            self.block.setText(text)
        self.message.emit(text)

    def _show_packages(self) -> None:
        try:
            good, bad = list_packages()
        except (PackageError, OSError):
            good, bad = [], {}
        rows = []
        for p in good:
            m = p.manifest
            llm = f"{'학습한' if m.llm.trained else '학습 전'} {m.llm.base}" if m.llm else "없음"
            rows.append([p.version, m.created_at[:16].replace("T", " "), llm, rel.metric_text(m.metrics) or "기록 없음", m.notes])
        fill(self.list, rows)
        self.list.setVisible(bool(rows))
        self.empty.setVisible(not rows)
        self.broken.setText("\n".join(f"{k}: {v}" for k, v in bad.items()))


__all__ = ["ReleasePanel", "fill", "fill_when_empty", "label", "panel", "table"]

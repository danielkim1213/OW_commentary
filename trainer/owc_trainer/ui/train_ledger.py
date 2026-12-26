"""지출 장부와 비용 설정."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QGridLayout, QWidget

from ..llm.cost import CAP_CAD, FX_RANGE, PRICE_DAYS, CostError, Gate, Prices, Spend
from . import common
from .common import Dialog, button, column, row, section, thin_bar
from .look import SPACE
from .train_confirm import money, span
from .train_release import fill, fill_when_empty, label, panel, table

if TYPE_CHECKING:
    from ..store import Store


def _spin(low: float, high: float, step: float, digits: int = 2) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(low, high)
    s.setSingleStep(step)
    s.setDecimals(digits)
    return s


class PaidDialog(Dialog):
    """Modal 화면에 나온 실제 금액을 적는 창."""

    def __init__(self, parent: QWidget | None, title: str, usd: float):
        super().__init__(parent, "실제 금액 고치기")
        self.usd = _spin(0, 1000, 0.1, 4)
        self.usd.setValue(usd)
        self.usd.setAccessibleName("실제 금액 (USD)")
        ok = button("고치기", self.accept, "primary")
        ok.setDefault(True)
        self.fill(
            label(title, "lead"), label("Modal 사용량 화면에 나온 금액을 적어 주세요. 크레딧을 빼기 전의 금액입니다.", "muted"),
            row(self.usd, label("USD", "muted", wrap=False), 1), row(1, button("취소", self.reject), ok), spacing=14,
        )
        self.usd.setFocus()
        self.usd.selectAll()


class LedgerPanel(QWidget):
    message = Signal(str)
    changed = Signal()

    def __init__(self, store: "Store", parent: QWidget | None = None):
        super().__init__(parent)
        self.gate = Gate(store)
        self.rows: list[Spend] = []
        self.total, self.left = label(role="big", wrap=False), label(role="muted")
        self.bar = thin_bar()
        self.table = table("작업", "허락한 때", "예상", "최악", "실제", "상태", stretch=0)
        self.empty = label("아직 돈을 쓴 작업이 없습니다.", "muted")
        self.fix = button("실제 금액 고치기…", self._correct, icon="pencil")
        self.table.itemSelectionChanged.connect(self._sel)
        top = common.panel(self.total, self.bar, self.left, pad=16)
        jobs, lay = panel(section("작업마다", "receipt", self.fix), self.empty, self.table, label(
            "실제 금액은 컨테이너가 켜져 있던 시간으로 계산한 값입니다. Modal 사용량 화면의 금액(크레딧을 빼기 전)과 다르면 고쳐 주세요.", "small"))
        lay.setStretch(2, 1)
        fill_when_empty(lay, self.empty)

        self.cap = _spin(0, CAP_CAD, 5)
        self.fx = _spin(*FX_RANGE, 0.01)
        self.prices = {k: _spin(0, 20, 0.05, 3) for k in Prices().gpu}
        self.checked = label(role="muted")
        self.save = button("오늘 확인한 것으로 저장", self._save, tip="적은 값을 저장하고, 가격을 오늘 확인했다고 적습니다")
        right = common.panel(
            section("비용 설정", "settings"),
            self._form(("상한", "CAD", self.cap), ("환율", "1 USD = CAD", self.fx)),
            label(f"상한은 {money(CAP_CAD)}보다 낮출 수만 있습니다. 환율과 가격은 실제보다 조금 높게 두면 안전합니다.", "small"),
            common.rule(), label("GPU 가격", "title"),
            self._form(*((k, "USD/시간", w) for k, w in self.prices.items())),
            self.checked, 1, self.save, pad=16, spacing=10,
        )
        right.setFixedWidth(310)
        left = column(top, jobs, spacing=SPACE)
        left.setStretch(1, 1)
        self.setLayout(row(left, right, spacing=SPACE))
        self.layout().setContentsMargins(0, SPACE, 0, 0)
        self.layout().setStretch(0, 1)

    @staticmethod
    def _form(*items: tuple[str, str, QWidget]) -> QGridLayout:
        """이름, 단위, 값이 줄을 맞춘 표."""
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(7)
        for r, (name, unit, w) in enumerate(items):
            w.setAccessibleName(f"{name} ({unit})")
            w.setMaximumWidth(110)
            w.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(label(name, wrap=False), r, 0)
            grid.addWidget(label(unit, "small", wrap=False), r, 1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(w, r, 2)
        grid.setColumnStretch(1, 1)
        return grid

    def enter(self) -> None:
        g = self.gate
        spent, cap = g.spent_cad(), g.cap
        self.total.setText(f"{money(spent)} 씀")
        self.left.setText(f"상한 {money(cap)}까지 {money(max(cap - spent, 0))} 남았습니다")
        self.bar.setValue(min(round(1000 * spent / cap), 1000) if cap else 1000)
        self.rows = g.ledger()
        k = lambda s, usd: money(usd * s.fx * (1 + s.tax))  # noqa: E731
        fill(self.table, [[
            s.title, s.approved_at[:16].replace("T", " "), k(s, s.expected_usd), k(s, s.worst_usd),
            "최악으로 계산" if s.actual_usd is None else k(s, s.actual_usd) + (" (직접 고침)" if s.by_hand else ""),
            "진행 중" if s.state == "open" else f"끝남 · {span(sum(x.seconds or 0 for x in s.launches))}",
        ] for s in self.rows])
        self.table.setVisible(bool(self.rows))
        self.empty.setVisible(not self.rows)
        self.cap.setValue(cap)
        self.fx.setValue(g.fx)
        p = g.prices
        for name, w in self.prices.items():
            w.setValue(p.gpu.get(name, 0) * 3600)
        old = p.age > PRICE_DAYS
        self.checked.setText(
            f"가격을 확인한 날: {p.checked_on}" + ("\n오래되었습니다. modal.com/pricing에서 다시 확인해 주세요." if old else f"\n{PRICE_DAYS}일마다 다시 확인해야 합니다.")
        )
        self._sel()

    def _sel(self) -> None:
        r = self.table.currentRow()
        self.fix.setEnabled(0 <= r < len(self.rows) and bool(self.table.selectedItems()) and self.rows[r].state == "closed")

    def _correct(self) -> None:
        s = self.rows[self.table.currentRow()]
        d = PaidDialog(self, s.title, s.actual_usd or 0)
        if d.exec() == QDialog.DialogCode.Accepted:
            self._do(lambda: self.gate.correct(s.id, d.usd.value()), "장부를 고쳤습니다")

    def _save(self) -> None:
        def go() -> None:
            p = self.gate.prices
            # 화면에는 시간당 가격을 반올림해 보여준다. 손대지 않은 값은 원래 값을 그대로 둔다
            gpu = {k: p.gpu[k] if abs(w.value() - p.gpu.get(k, 0) * 3600) < 0.001 else w.value() / 3600 for k, w in self.prices.items()}
            self.gate.set_prices(p.model_copy(update={"gpu": p.gpu | gpu}))
            self.gate.set_cap(self.cap.value())
            self.gate.set_fx(self.fx.value())
            self.gate.confirm_prices()

        self._do(go, "비용 설정을 저장했습니다")

    def _do(self, fn, done: str) -> None:
        try:
            fn()
        except CostError as e:
            self.message.emit(str(e))
            self.checked.setText(str(e))
            return
        self.enter()
        self.changed.emit()
        self.message.emit(done)

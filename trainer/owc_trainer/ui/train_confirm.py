"""돈이 드는 작업을 시작하기 전에 보여주는 확인 창."""

from __future__ import annotations

from typing import TYPE_CHECKING

from owc_core.ui.theme import GAP, PAD
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QFrame, QGridLayout, QWidget

from ..llm.cost import Quote
from ..llm.dataset import find_dataset
from ..llm.runs import NAME
from . import common
from .common import Dialog, button, row
from .train_release import label

if TYPE_CHECKING:
    from ..store import Store

LIMIT_KEY = "modal_limit_ok"


def span(seconds: float) -> str:
    m = max(round(seconds / 60), 1)
    return f"{m}분" if m < 60 else f"{m // 60}시간" + (f" {m % 60}분" if m % 60 else "")


def money(cad: float) -> str:
    return "CAD 0.01 미만" if 0 < cad < 0.01 else f"CAD {cad:,.2f}"


class ConfirmDialog(Dialog):
    """두 칸을 모두 체크해야 시작 버튼이 켜진다. 처음에 골라진 버튼은 취소다."""

    def __init__(self, store: "Store", q: Quote, parent: QWidget | None = None):
        super().__init__(parent, "돈이 드는 작업", 600)
        self.store, self.quote = store, q

        def big(name: str, cad: float, usd: float, note: str, tone: str = "") -> QFrame:
            f = common.panel(label(name, "small"), label(money(cad), "big", wrap=False), label(f"USD {usd:.2f} · {note}", "small"), pad=13, spacing=3)
            if tone:
                f.setProperty("role", "banner")
                f.setProperty("tone", tone)
            return f

        # 가장 중요한 두 숫자를 크게 보인다
        prices = row(
            big("예상 비용", q.expected_cad, q.expected_usd, "보통 이만큼 듭니다"),
            big("최악의 경우", q.worst_cad, q.worst_usd, "시간 제한까지 모두 쓸 때", "warn"), spacing=12,
        )
        for i in (0, 1):
            prices.setStretch(i, 1)
        grid = QGridLayout()
        grid.setHorizontalSpacing(PAD * 2)
        grid.setVerticalSpacing(GAP)
        rows = [
            ("지금까지 쓴 돈", f"{money(q.spent_cad)} / 상한 {money(q.cap_cad)}"),
            ("이 작업 뒤 남는 돈", f"적어도 {money(q.left_cad)}"),
            ("걸리는 시간", f"{span(sum(s.expected_s for s in q.plan.stages))}쯤, 길어도 {span(sum(s.limit_s for s in q.plan.stages))}"),
        ]
        rows += [(NAME[s.name], self._stage(s)) for s in q.plan.stages if len(q.plan.stages) > 1]
        for r, (k, v) in enumerate(rows):
            deep = r > 2
            name = label(k, "small" if deep else "muted", wrap=False)
            name.setContentsMargins(14 if deep else 0, 0, 0, 0)
            grid.addWidget(name, r, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(label(v, "small" if deep else None), r, 1)
        grid.setColumnStretch(1, 1)

        notes = [f"1 USD를 {q.fx:.2f} CAD로, 세금을 {q.tax:.0%}로 넉넉히 계산했습니다. 무료 크레딧은 빼지 않았습니다."]
        if q.plan.kind == "train":
            d = find_dataset(q.plan.dataset)
            notes.insert(0, (
                f"승인한 문장 {d.count('train') + d.count('val'):,}건의 글과 장면 {d.images:,}장을 내 Modal 계정에 올립니다. "
                "작업이 끝나거나 멈추면 지웁니다."
            ))
        else:
            notes.insert(0, "가장 작은 컨테이너를 잠깐 켜서 연결만 확인합니다. 학습 자료는 올리지 않습니다.")
        self.limit = QCheckBox("Modal 사이트의 사용량 설정에서 지출 한도를 직접 걸어 두었습니다.")
        self.limit.setChecked(bool(store.setting(LIMIT_KEY)))
        self.agree = QCheckBox(f"최악의 경우 {money(q.worst_cad)}까지 나갈 수 있는 것을 확인했습니다.")
        self.start, stop = button("시작", self.accept, "primary", icon="rocket"), button("취소", self.reject)
        self.start.setEnabled(False)
        self.start.setAutoDefault(False)
        stop.setDefault(True)
        for c in (self.limit, self.agree):
            c.toggled.connect(lambda _: self.start.setEnabled(self.limit.isChecked() and self.agree.isChecked()))
        self.fill(
            label(q.plan.title, "lead"), prices, grid, label("\n".join(notes), "small"), common.rule(),
            self.limit, self.agree, row(1, stop, self.start), spacing=14,
        )
        stop.setFocus()

    @staticmethod
    def _stage(s) -> str:
        where = f"GPU {s.gpu}" if s.gpu else "GPU 없이"
        return f"{where} · {span(s.expected_s)}쯤, 길어도 {span(s.limit_s)}"

    def accept(self) -> None:
        if self.limit.isChecked() and self.agree.isChecked():
            self.store.set_setting(LIMIT_KEY, True)
            super().accept()

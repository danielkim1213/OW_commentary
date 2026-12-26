"""학습 화면. 자료 내보내기, 이 PC 시험 학습, Modal 본 학습, 지출 장부."""

from __future__ import annotations

from typing import TYPE_CHECKING

from owc_core.ui.tasks import Task
from owc_core.ui.theme import GAP, PAD
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLayout, QScrollArea, QSizePolicy, QTabWidget, QWidget

from ..llm import dataset as ds
from ..llm import trial
from ..llm.bases import BASES, MAIN, TRIAL
from ..llm.cost import MIN_MAIN, MIN_TRIAL, CostError, Plan, Quote, gpus_for, need_more, ping_plan
from ..llm.runs import Remote, Run, Runs, plan_for
from . import common
from .common import Chip, Combo, Hint, ask, button, column, row, thin_bar
from .look import EDGE, SPACE
from .pages import Page, header
from .train_confirm import ConfirmDialog, money, span
from .train_ledger import LedgerPanel
from .train_release import label

if TYPE_CHECKING:
    from ..store import Store


def _card(n: int, title: str, *body: QWidget | QLayout, buttons: tuple[QWidget, ...]) -> tuple[QFrame, Chip]:
    """순서가 있는 일 하나. 번호와 제목, 상태, 내용, 맨 아래에 단추."""
    state = Chip()
    f = common.panel(
        row(label(str(n), "step", wrap=False), label(title, "title", wrap=False), 1, state, spacing=9), *body, 1, row(1, *buttons), pad=16, spacing=11,
    )
    return f, state


class TrainPage(Page):
    def __init__(self, store: "Store", parent: QWidget | None = None, remote: Remote | None = None):
        super().__init__(store, parent)
        self.runs = Runs(store, remote)
        self.gate = self.runs.gate
        self.task: Task | None = None
        self.kind = ""
        """돌고 있는 일: export | trial | run"""
        self.data: ds.Dataset | None = None
        self.quote: Quote | None = None

        # 1. 자료
        self.have, self.goal = label(role="big", wrap=False), label(role="small", wrap=False)
        self.bar = thin_bar(MIN_MAIN)
        self.more, self.set_info, self.set_warn = label(), label(role="muted"), Hint("warn")
        self.export_btn = button("자료 내보내기", self.export, icon="package")
        self.review_btn = button("해설 검수로", lambda: self.go.emit("해설 검수", ""), "ghost")
        top = row(self.have, 1, self.goal)
        top.setAlignment(self.goal, Qt.AlignmentFlag.AlignBottom)
        a, self.data_state = _card(
            1, "학습 자료", top, self.bar, self.more, common.rule(), self.set_info, self.set_warn, buttons=(self.review_btn, self.export_btn))

        # 2. 이 PC
        b0 = BASES[TRIAL]
        self.trial_info = label(
            f"가장 작은 모델({b0.name})로 학습부터 짧은 문장 만들기까지 해 봅니다. 처음에는 모델 {b0.size_gb}GB를 내려받습니다.", "muted",
        )
        self.trial_block, self.trial_out = Hint("info"), label()
        self.trial_btn = button("시험 학습 시작", self.start_trial, icon="play")
        b, self.trial_state = _card(
            2, "이 PC에서 시험 학습", label("무료", "big", wrap=False), self.trial_info, self.trial_block, self.trial_out, buttons=(self.trial_btn,))

        # 3. Modal
        self.base, self.gpu = Combo(accessibleName="모델"), Combo(accessibleName="GPU")
        for k in MAIN:
            self.base.addItem(BASES[k].name, k)
        self.base.currentIndexChanged.connect(self._fill_gpus)
        self.gpu.currentIndexChanged.connect(self._price)
        self.gpu.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.price, self.cost = label(role="big", wrap=False), label(role="muted")
        self.login, self.block = Hint("info"), Hint("warn")
        self.ping_btn = button("연결 확인…", lambda: self.start_run(ping_plan()), "ghost", tip="가장 작은 컨테이너를 잠깐 켜서 연결만 확인합니다")
        self.run_btn = button("본 학습 시작…", lambda: self.start_run(self._plan()), "primary", icon="rocket")
        pick = QGridLayout()
        pick.setHorizontalSpacing(PAD)
        pick.setVerticalSpacing(GAP)
        for r, (k, w) in enumerate((("모델", self.base), ("GPU", self.gpu))):
            pick.addWidget(label(k, "muted", wrap=False), r, 0)
            pick.addWidget(w, r, 1)
        pick.setColumnStretch(1, 1)
        c, self.run_state = _card(
            3, "Modal에서 본 학습", self.price, self.cost, pick, self.login, self.block, buttons=(self.ping_btn, self.run_btn))

        # 진행
        self.now, self.meter, self.note = label("쉬는 중", "title", wrap=False), thin_bar(), label("", "muted")
        self.sign = common.Icon("moon", "MUTED", 18)
        self.stop_btn = button("멈추기", self.stop_work)
        text = column(self.now, self.meter, self.note, spacing=7)
        self.status = common.panel(row(self.sign, text, self.stop_btn, spacing=14), pad=14)
        self.status.layout().itemAt(0).layout().setStretch(1, 1)

        cards = QHBoxLayout()
        cards.setSpacing(SPACE)
        for w, wide in ((a, 10), (b, 9), (c, 12)):
            cards.addWidget(w, wide)
            w.setMinimumWidth(250)
        inside = QWidget()
        inside.setLayout(column(cards, 1))
        area = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(inside)
        work = QWidget()  # 진행과 멈추기는 창이 작아도 늘 보여야 해서 굴러가는 자리 밖에 둔다
        work.setLayout(column(self.status, area, spacing=SPACE))
        work.layout().setContentsMargins(0, SPACE, 0, 0)
        work.layout().setStretch(1, 1)
        self.ledger = LedgerPanel(store)
        self.ledger.message.connect(self.message)
        self.ledger.changed.connect(self.refresh)
        self.tabs = QTabWidget()
        self.tabs.addTab(work, "학습")
        self.tabs.addTab(self.ledger, "지출 장부")
        self.setLayout(column(header("학습", "승인한 문장으로 해설 모델을 만듭니다. 왼쪽부터 차례로 하면 됩니다"), self.tabs))
        self.layout().setContentsMargins(EDGE, 14, EDGE, 16)
        self.layout().setStretch(1, 1)
        self._idle()

    # ------------------------------------------------------------ 보여주기

    @property
    def working(self) -> bool:
        return self.task is not None and self.task.running

    def enter(self, video: str | None = None) -> None:
        self.refresh()
        # 지난번에 켜 둔 본 학습이 있으면 이어서 지켜본다
        if not self.working and (r := self.runs.current()) is not None:
            self._watch(r)

    def refresh(self) -> None:
        now = ds.scan(self.store)
        n = now.counts
        self.have.setText(f"{n.approved:,}건 승인")
        self.goal.setText(f"본 학습 {MIN_MAIN:,}건")
        self.bar.setValue(min(n.approved, MIN_MAIN))
        need = [f"{name}까지 {more:,}건" for name, want in (("시험 학습", MIN_TRIAL), ("본 학습", MIN_MAIN)) if (more := need_more(n.approved, want))]
        rest = ([f"검수할 문장 {n.pending:,}건"] if n.pending else []) + ([f"다시 승인할 문장 {n.changed:,}건"] if n.changed else [])
        self.more.setText("\n".join(x for x in (", ".join(need) + "이 더 필요합니다." if need else "본 학습을 할 수 있습니다.", " · ".join(rest)) if x))
        self.data = next(iter(ds.list_datasets()), None)
        d = self.data
        self.set_info.setText(
            f"최근 자료 {d.created_at[:16].replace('T', ' ')}\n학습용 {d.count('train'):,}건, 검증용 {d.count('val'):,}건, 장면 {d.images:,}장" if d
            else "아직 내보낸 자료가 없습니다."
        )
        stale = ds.outdated(d, self.store, now) if d else None
        if d and not stale and n.approved > len(d.samples):
            stale = f"자료를 만든 뒤 {n.approved - len(d.samples):,}건을 더 승인했습니다. 다시 내보내면 함께 들어갑니다."
        self.set_warn.setText(stale or "")
        tone = ("다시 내보내기", "warn") if stale else ("준비됨", "good") if d else ("모으는 중", "") if need else ("내보내기", "accent")
        self.data_state.show_state(*tone)
        self.export_btn.setEnabled(bool(n.approved) and not self.working)
        why = trial.blocks(self.store, d, now)
        self.trial_block.setText("\n".join(why))
        going = self.kind if self.working else ""
        self.trial_state.show_state(*(("학습 중", "accent") if going == "trial" else ("아직", "") if why else ("할 수 있음", "good")))
        self.trial_btn.setEnabled(not why and not self.working)
        self._fill_gpus()
        self.ledger.enter()

    def _plan(self, gpu: str | None = None) -> Plan | None:
        g = gpu or self.gpu.currentData()
        return plan_for(self.store, self.data, self.base.currentData(), g) if self.data and g else None

    def _fill_gpus(self) -> None:
        base, had = self.base.currentData(), self.gpu.currentData()
        self.gpu.blockSignals(True)
        self.gpu.clear()
        rows = []
        for g in gpus_for(base):
            p = self._plan(g)
            q = self.gate.price(p) if p else None
            text = f"{g} · 예상 {money(q.expected_cad)}, {span(sum(s.expected_s for s in p.stages))}" if q else g
            rows.append((q.worst_cad if q else 0, g, text))
        for _, g, text in sorted(rows):
            self.gpu.addItem(text, g)
        self.gpu.setCurrentIndex(max(self.gpu.findData(had), 0))
        self.gpu.blockSignals(False)
        self._price()

    def _price(self) -> None:
        p = self._plan()
        self.quote = self.gate.quote(p) if p else None
        q = self.quote
        if q is None:
            self.price.setText("비용은 아직 모름")
            self.cost.setText("학습 자료를 내보내면 예상 비용을 보여줍니다.")
            blocks = [f"승인된 문장이 {MIN_MAIN:,}건 있어야 합니다. {more:,}건이 더 필요합니다."] if (
                more := need_more(ds.counts(self.store).approved, MIN_MAIN)) else []
        else:
            self.price.setText(f"예상 {money(q.expected_cad)}")
            self.cost.setText(f"최악의 경우 {money(q.worst_cad)}\n지금까지 {money(q.spent_cad)} / 상한 {money(q.cap_cad)}")
            blocks = q.blocks
        login = self.runs.remote.problem()
        self.login.setText(f"{login} 가입한 뒤 터미널에서 python -m modal setup을 한 번 실행하면 됩니다." if login else "")
        self.block.setText("\n".join(blocks))
        can = q is not None and not blocks and not login
        self.run_btn.setEnabled(can and not self.working)
        self.run_state.show_state(*(("학습 중", "accent") if self.working and self.kind == "run" else ("할 수 있음", "good") if can else ("아직", "")))
        self.ping_btn.setEnabled(not login and not self.working and not self.gate.quote(ping_plan()).blocks)

    # ------------------------------------------------------------ 하기

    def _start(self, kind: str, title: str, fn, done) -> None:
        if self.working:
            return
        self.kind = kind
        self.now.setText(title)
        self.note.setText("")
        self.task = Task(fn, self)
        self.task.progress.connect(self._show)
        self.task.done.connect(lambda r: self._over(lambda: done(r)))
        self.task.failed.connect(lambda e: self._over(lambda: self._say(e, "bad")))
        self.task.cancelled.connect(lambda: self._over(lambda: self._say("멈췄습니다.", "muted")))
        self.stop_btn.setEnabled(True)
        self.stop_btn.show()
        self.meter.setRange(0, 0)
        self.meter.show()
        self.note.show()
        self.status.show()
        self.sign.show_icon("loader-circle", "ACCENT")
        self.task.start()
        self.refresh()

    def _show(self, x: float, text: str) -> None:
        self.meter.setRange(0, 1000 if x else 0)
        self.meter.setValue(int(x * 1000))
        self.note.setText(text)

    def _idle(self) -> None:
        self.kind = ""
        self.now.setText("쉬는 중")
        self.sign.show_icon("moon", "MUTED")
        self.note.setVisible(bool(self.note.text()))
        self.status.setVisible(bool(self.note.text()))
        self.stop_btn.hide()
        self.meter.hide()

    def _over(self, fn) -> None:
        self.task.wait()
        self._idle()
        fn()
        self.refresh()

    def _say(self, text: str, role: str = "good") -> None:
        self.note.setText(text)
        self.note.setVisible(bool(text))
        self.status.setVisible(bool(text))
        self.now.setText({"bad": "실패했습니다", "muted": "멈췄습니다"}.get(role, "끝났습니다"))
        self.sign.show_icon(*{"bad": ("circle-x", "BAD"), "muted": ("circle-stop", "MUTED")}.get(role, ("circle-check", "GOOD")))
        self.message.emit(text.splitlines()[0] if text else "")

    def export(self) -> None:
        self._start(
            "export", "학습 자료를 내보내는 중", lambda p, c: ds.export(self.store, progress=p, cancel=c),
            lambda d: self._say(f"자료를 만들었습니다. 학습용 {d.count('train'):,}건, 검증용 {d.count('val'):,}건입니다."),
        )

    def start_trial(self) -> None:
        d = self.data
        self._start("trial", "이 PC에서 시험 학습 중", lambda p, c: trial.run(self.store, d, p, c), self._trial_done)

    def _trial_done(self, r: trial.TrialResult) -> None:
        t = r.train
        lines = [f"성공. 검증 손실 {t['val_first']:.2f} → {t['val_loss']:.2f}, 문장 하나에 {r.seconds:.1f}초"]
        lines += [f"“{text}”" + (f" ({', '.join(bad)})" if bad else "") for text, bad in r.samples]
        self.trial_out.setText("\n".join(lines))
        self._say("시험 학습이 끝났습니다. 자료와 코드에 문제가 없습니다.")

    def start_run(self, plan: Plan | None) -> None:
        if plan is None or self.working:
            return
        q = self.gate.quote(plan)
        if q.blocks:
            self._say("\n".join(q.blocks), "bad")
            self.refresh()
            return
        if ConfirmDialog(self.store, q, self).exec() != ConfirmDialog.DialogCode.Accepted:
            return
        try:
            r = self.runs.begin(q)
        except CostError as e:
            self._say(str(e), "bad")
            self.refresh()
            return
        self._watch(r)

    def _watch(self, r: Run) -> None:
        self._start("run", r.title, lambda p, c: self.runs.drive(r.id, p, c), self._run_done)

    def _run_done(self, r: Run) -> None:
        paid = self.gate.entry(r.id)
        extra = {"done": " 비교와 발행 화면에서 쓸 수 있습니다." if r.part else "", "failed": f"\n{r.error}", "cancelled": ""}[r.state]
        self._say(f"{r.title}: {r.text} 비용 {money(paid.cad)}.{extra}", {"failed": "bad", "cancelled": "muted"}.get(r.state, "good"))

    def stop_work(self) -> None:
        if not self.working:
            return
        if self.kind == "run":
            text = "지금까지 쓴 시간의 비용은 나가고, 학습하던 내용은 버려집니다."
            if not ask(self, "Modal의 작업을 멈출까요?", text, "멈추기", "계속하기", danger=True):
                return
            self.runs.abort(self.runs.current().id) if self.runs.current() else None
        else:
            self.task.cancel()
        self.stop_btn.setEnabled(False)
        self.now.setText("멈추는 중")

    # ------------------------------------------------------------ 창과의 약속

    def busy(self) -> str | None:
        # 본 학습은 프로그램을 꺼도 끊기지 않고, 다시 켜면 이어서 지켜본다
        return {"export": "학습 자료 내보내기", "trial": "이 PC 시험 학습"}.get(self.kind) if self.working else None

    def progress(self) -> float | None:
        return self.meter.value() / 1000 if self.working and self.meter.maximum() else None

    def stop(self) -> None:
        if self.working:
            self.task.cancel()
            self.task.wait(60_000)

"""모델 화면. 패키지를 가져와 확인하고, 쓸 버전과 해설 모델 실행 방식을 고른다."""

from __future__ import annotations

from pathlib import Path

from owc_core.package import ROLE_LABEL, Package
from owc_core.ui import theme
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFileDialog, QFormLayout, QHBoxLayout, QProgressBar, QScrollArea, QVBoxLayout, QWidget

from ..jobs import bring_package, check_package, try_model
from ..llm import LlmManager, LlmState
from ..models import COUNT_LABEL, METRIC_LABEL, RULES, Models, advice, few_heroes, holds, pick_writer, writers
from .common import Banner, Elided, Glyph, Row, Rows, button, label, panel, run
from .dialogs import preset_box


class ModelPage(QWidget):
    changed = Signal()
    """쓰는 버전이 바뀌었다."""
    message = Signal(str)

    def __init__(self, models: Models, llm: LlmManager):
        super().__init__()
        self.models, self.llm = models, llm
        self.task = None
        self.trying = None
        self._checked: dict[str, bool] = {}

        self.bring_button = button("폴더에서 가져오기…", tool_tip="학습 프로그램이 발행한 패키지 폴더를 고릅니다", icon="folder-open")
        self.bring_button.clicked.connect(self.pick)
        self.back_button = button("이전 버전으로", icon="undo-2")
        self.back_button.clicked.connect(self.go_back)
        self.actions = QWidget()
        """창의 위쪽 줄에 놓이는 이 화면의 단추들."""
        row = QHBoxLayout(self.actions)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(self.back_button)
        row.addWidget(self.bring_button)
        self.list = Rows()
        self.list.setAccessibleName("쓸 수 있는 버전")
        self.list.currentItemChanged.connect(lambda *_: self._show())
        self.list.itemActivated.connect(lambda _it: self.use())
        self.broken_box = Banner(closable=False)
        self.broken = self.broken_box.text

        self.working = panel()
        lay = QVBoxLayout(self.working)
        lay.setContentsMargins(16, 12, 12, 14)
        lay.setSpacing(8)
        self.step = Elided()
        self.bar = QProgressBar(maximum=1000, textVisible=False)
        self.stop_button = button("그만두기")
        self.stop_button.clicked.connect(lambda: self.task and self.task.cancel())
        row = QHBoxLayout()
        row.addWidget(self.step, 1)
        row.addWidget(self.stop_button)
        lay.addLayout(row)
        lay.addWidget(self.bar)
        self.working.hide()
        self.result = Banner()
        self.outcome = self.result.text

        left = QVBoxLayout()
        left.setSpacing(10)
        left.addWidget(label("모델 패키지", "title"))
        left.addWidget(self.working)
        left.addWidget(self.result)
        left.addWidget(self._nothing(), 1)
        left.addWidget(self.list, 1)
        left.addWidget(self.broken_box)
        body = QWidget()
        right = QVBoxLayout(body)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(14)
        right.addWidget(self._details())
        right.addWidget(self._runner())
        right.addStretch(1)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidget(body)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(20, 8, 20, 16)
        lay.setSpacing(20)
        lay.addLayout(left, 5)
        lay.addWidget(scroll, 5)
        llm.changed.connect(self._sync_llm)
        self.refresh()

    # ------------------------------------------------------------ 모양

    def _nothing(self) -> QWidget:
        self.nothing = panel()
        lay = QVBoxLayout(self.nothing)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(6)
        title = label("아직 모델이 없습니다", "title")
        about = label(
            "학습 프로그램의 '비교와 발행'에서 발행하면 여기에 저절로 나옵니다.\n다른 곳에 있으면 manifest.json이 든 폴더를 가져오세요.", "muted", wrap=True,
        )
        lay.addStretch(2)
        lay.addWidget(Glyph("package", 56), 0, Qt.AlignmentFlag.AlignCenter)
        lay.addSpacing(8)
        for x in (title, about):
            x.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(x)
        lay.addStretch(3)
        return self.nothing

    def _details(self) -> QWidget:
        self.details = panel()
        lay = QVBoxLayout(self.details)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(14)
        self.version = Elided(role="big")
        self.badge = label("사용 중", "pill")
        self.facts = QFormLayout()
        self.facts.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.facts.setHorizontalSpacing(16)
        self.facts.setVerticalSpacing(9)
        self.use_button = button("이 버전 쓰기", "primary", icon="check")
        self.use_button.clicked.connect(self.use)
        self.check_button = button("파일 확인", icon="shield", tool_tip="모든 파일이 발행할 때와 같은지 확인합니다")
        self.check_button.clicked.connect(self.check)
        row = QHBoxLayout()
        row.addWidget(self.use_button)
        row.addWidget(self.check_button)
        row.addStretch(1)
        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(Glyph("package", 42))
        head.addWidget(self.version, 1)
        head.addWidget(self.badge)
        lay.addLayout(head)
        lay.addLayout(self.facts)
        lay.addLayout(row)
        return self.details

    def _runner(self) -> QWidget:
        w = panel()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)
        self.preset = preset_box(self.models.settings.preset)
        self.preset.currentIndexChanged.connect(self._save_preset)
        self.state = label(wrap=True)
        self.try_button = button("켜 보기", icon="power", tool_tip="해설 모델이 이 컴퓨터에서 켜지는지 확인합니다")
        self.try_button.clicked.connect(self.toggle_llm)
        self.way = QWidget()
        row = QHBoxLayout(self.way)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        row.addWidget(label("실행 방식", "muted"))
        row.addWidget(self.preset, 1)
        row.addWidget(self.try_button)
        self.which = label(role="muted", wrap=True)
        words = QVBoxLayout()
        words.setSpacing(2)
        words.addWidget(label("해설 모델", "title"))
        words.addWidget(self.which)
        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(Glyph("bot", 42), 0, Qt.AlignmentFlag.AlignTop)
        head.addLayout(words, 1)
        lay.addLayout(head)
        lay.addWidget(self.way)
        lay.addWidget(self.state)
        return w

    # ------------------------------------------------------------ 내용

    def refresh(self) -> None:
        self.models.reload()
        m = self.models
        rows = []
        for p in m.good:
            llm = p.manifest.llm
            holds = ["영상 인식"] if p.path("hero_refs") or p.path("ult_reader") else []
            holds += [f"해설 모델 {llm.base}" if llm else "해설 모델"] if p.path("llm") else []
            meta = f"{p.manifest.created_at[:10]} · {', '.join(holds) or '자료표'}"
            rows.append((p.version, Row(p.version, meta, "사용 중" if p is m.current else "", "GOOD")))
        self.list.fill(rows, current=self.list.key() or m.settings.model)
        if self.list.currentItem() is None and rows:
            self.list.setCurrentRow(0)
        self.list.setVisible(bool(rows))
        self.nothing.setVisible(not rows)
        self.broken_box.tell("쓸 수 없는 패키지" if m.bad else "", tone="warn")
        self.broken.setText("\n".join(["쓸 수 없는 패키지", *(f"{name}: {why}" for name, why in m.bad.items())]) if m.bad else "")
        back = m.previous
        self.back_button.setVisible(back is not None)
        self.back_button.setText(f"이전 버전으로 ({back.version})" if back else "")
        self._show()
        self._sync_llm()

    @property
    def chosen(self) -> Package | None:
        return self.models.get(self.list.key())

    def _show(self) -> None:
        p = self.chosen
        self.details.setVisible(p is not None)
        while self.facts.rowCount():
            self.facts.removeRow(0)
        if p is None:
            return
        m = p.manifest
        self.version.setText(p.version)
        rows = [("발행한 날", m.created_at[:10])]
        if m.season:
            rows.append(("시즌", m.season))
        rows.append(("들어 있는 것", ", ".join(ROLE_LABEL[r] for r in m.files)))
        have, lack = holds(p)
        rows.append(("쓸 수 있는 것", ", ".join(have) or "없음"))
        if lack:
            rows.append(("없는 것", f"{', '.join(lack)}\n{advice(p, self.models)}"))
        if p is self.models.current and self.models.newer:
            rows.append(("새 버전", f"{self.models.newer.version}이 더 나중에 발행됐습니다. 왼쪽에서 골라 '이 버전 쓰기'를 눌러 주세요."))
        rows += [(METRIC_LABEL[k], f"{v:.1%}") for k, v in m.metrics.items() if k in METRIC_LABEL]
        rows += [(COUNT_LABEL[k], f"{v:,.0f}") for k, v in m.metrics.items() if k in COUNT_LABEL]
        if few := few_heroes(p, self.models):
            rows.append(("", few))
        if m.llm:
            rows.append(("해설 모델", f"{m.llm.base} {m.llm.quant} · " + (f"승인한 자료 {m.llm.examples:,}건으로 학습" if m.llm.trained else "학습 전")))
            if m.llm.note:
                rows.append(("", m.llm.note))
        if m.notes:
            rows.append(("메모", m.notes))
        for a, b in rows:
            self.facts.addRow(label(a, "muted"), label(b, wrap=True))
        now = p is self.models.current
        self.badge.setVisible(now)
        self.use_button.setText("지금 쓰는 버전" if now else "이 버전 쓰기")
        self.use_button.setEnabled(not now and self.task is None)
        self.check_button.setEnabled(self.task is None)

    def _say(self, text: str, role: str = "") -> None:
        self.result.tell(text, tone=role or "info")

    # ------------------------------------------------------------ 가져오기와 고르기

    def pick(self) -> None:
        s = self.models.settings
        if got := QFileDialog.getExistingDirectory(self, "모델 패키지 폴더", s.folder("package")):
            self.bring(Path(got))

    def bring(self, folder: Path) -> None:
        if self.task:
            self.message.emit("지금 하는 일이 끝난 뒤에 다시 해 주세요")
            return
        self.models.settings.remember("package", folder.parent)

        def done(p: Package) -> None:
            self.refresh()
            self._select(p.version)
            more = "" if p is self.models.current else " '이 버전 쓰기'를 누르면 바로 쓸 수 있습니다."
            self._end(f"{p.version}을 가져왔습니다.{more}", "good")
            self.changed.emit()

        self._begin(bring_package(folder), done)

    def _select(self, version: str) -> None:
        for i in range(self.list.count()):
            if self.list.key(self.list.item(i)) == version:
                self.list.setCurrentRow(i)

    def check(self) -> None:
        if p := self.chosen:
            self._begin(check_package(p), lambda _p: self._end(f"{p.version}의 파일이 모두 발행할 때와 같습니다.", "good"), p)

    def use(self) -> None:
        """파일을 확인한 뒤에 바꾼다. 깨진 모델로 분석하는 일을 막는다."""
        p = self.chosen
        if p is None or p is self.models.current or self.task:
            return

        def done(_p: Package) -> None:
            self.models.use(p.version)
            self._end(f"이제 {p.version}을 씁니다. 이미 분석한 영상은 다시 분석해야 새 모델로 읽습니다.", "good")
            self.changed.emit()

        self._begin(check_package(p), done, p)

    def go_back(self) -> None:
        if p := self.models.go_back():
            self.refresh()
            self._select(p.version)
            self._say(f"{p.version}으로 되돌렸습니다.", "good")
            self.changed.emit()

    def _begin(self, job, done, subject: Package | None = None) -> None:
        if self.task:
            return

        def failed(why: str) -> None:
            if subject:  # 파일 확인에서 걸린 패키지는 쓸 수 없는 쪽으로 옮긴다
                self.models.reject(subject.version, why)
                self.changed.emit()
            self._end(why, "bad")

        self._say("")
        self.working.show()
        self._progress(0.0, "준비하는 중")
        self.bring_button.setEnabled(False)
        self.task = run(self, job, done=done, failed=failed, cancelled=lambda: self._end("그만뒀습니다. 바뀐 것은 없습니다."), progress=self._progress)
        self._show()

    def _progress(self, x: float, step: str) -> None:
        self.bar.setValue(round(x * 1000))
        self.step.setText(step)

    def _end(self, text: str, role: str = "") -> None:
        self.task = None
        self.working.hide()
        self.bring_button.setEnabled(True)
        self.refresh()
        self._say(text, role)

    # ------------------------------------------------------------ 해설 모델

    def _writer(self):
        """켜 볼 모델. 해설을 만들 때 고른 것을 따르고, 규칙을 골랐으면 있는 모델 중 첫째."""
        options = [w for w in writers(self.models.current) if w.id != RULES]
        return pick_writer(options, self.models.settings.writer) if options else None

    def _save_preset(self) -> None:
        self.models.settings.preset = self.preset.currentData()
        self.models.settings.save()

    def _sync_llm(self) -> None:
        w, s = self._writer(), self.llm.state
        self.which.setText(
            f"{w.label}\n{w.note}" if w else "해설 모델이 없습니다. 지금은 규칙 해설만 만들 수 있습니다. 모델이 들어 있는 패키지를 가져오거나, 자료 폴더의 models/base 아래에 모델을 넣어 주세요."
        )
        self.way.setVisible(w is not None)
        self.state.setVisible(w is not None)
        self.preset.setEnabled(s in (LlmState.OFF, LlmState.FAILED))
        self.preset.setCurrentIndex(max(self.preset.findData(self.models.settings.preset), 0))
        text = {LlmState.OFF: "꺼져 있습니다. 해설을 만들 때 저절로 켜지고, 다 만들면 꺼집니다.", LlmState.STARTING: "켜는 중입니다. 처음에는 1분 넘게 걸릴 수 있습니다."}.get(s, "")
        if s is LlmState.ON:
            text = f"켜져 있습니다 ({self.llm.detail}). 그래픽 메모리를 쓰고 있으니 다 봤으면 꺼 주세요."
            if self.llm.writing:
                text = f"해설을 만드는 중입니다 ({self.llm.detail})."
        elif s is LlmState.FAILED:
            text = self.llm.detail
        self.state.setText(text)
        theme.set_role(self.state, {LlmState.FAILED: "bad", LlmState.ON: "good"}.get(s, "muted"))
        self.try_button.setText("켜 보기" if s in (LlmState.OFF, LlmState.FAILED) else "끄기")
        self.try_button.setEnabled(not self.llm.writing)

    def toggle_llm(self) -> None:
        if self.llm.state in (LlmState.STARTING, LlmState.ON):
            if self.trying:
                self.trying.cancel()
            self.llm.stop()
            return
        end = lambda *_: setattr(self, "trying", None)  # noqa: E731
        self.trying = run(self, try_model(self._writer(), self.models.settings.preset, self.llm), done=end, failed=end, cancelled=end)

    # ------------------------------------------------------------ 끝내기

    def busy(self) -> str | None:
        return "모델 가져오기" if self.task else None

    def shut(self) -> None:
        for t in (self.task, self.trying):
            if t:
                t.cancel()
        self.llm.stop()
        for t in (self.task, self.trying):
            if t:
                t.wait(20000)

"""비교 탭. 두 모델의 문장을 이름을 가리고 고른다."""

from __future__ import annotations

from typing import TYPE_CHECKING

from owc_core.schema import CommentaryKind
from owc_core.ui.tasks import Task
from owc_core.ui.theme import PAD
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QHeaderView, QLabel, QSizePolicy, QSpinBox, QStackedWidget, QVBoxLayout, QWidget

from ..llm import compare as cp
from ..llm import release as rel
from ..llm.dataset import list_datasets
from .common import Combo, Hint, button, column, row, section, thin_bar
from .look import SPACE
from .speech_situation import SituationView
from .train_release import fill, fill_when_empty, label, panel, table

if TYPE_CHECKING:
    from ..store import Store

PICKS: tuple[tuple[str, str, str], ...] = (
    ("left", "왼쪽이 낫다", "1"), ("right", "오른쪽이 낫다", "2"), ("same", "비슷하다", "3"), ("bad", "둘 다 별로", "4"),
)


class Picture(QLabel):
    """칸 크기에 맞춰 줄어드는 그림."""

    def __init__(self) -> None:
        super().__init__(alignment=Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumHeight(90)
        self._pix = QPixmap()

    def load(self, path) -> None:
        self._pix = QPixmap(str(path)) if path else QPixmap()
        self._fit()

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._fit()

    def _fit(self) -> None:
        if self._pix.isNull():
            self.setText("장면 없음")
        else:
            self.setPixmap(self._pix.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))


class Film(QWidget):
    """장면 세 장. 너비에 맞는 만큼만 높이를 써서 위아래에 빈 자리가 남지 않는다."""

    def __init__(self, pics: list[Picture]):
        super().__init__()
        self.setLayout(row(*pics, spacing=10))
        for i in range(len(pics)):
            self.layout().setStretch(i, 1)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(120)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        n = self.layout().count()
        self.setFixedHeight(max(90, round((self.width() - 10 * (n - 1)) / n * 9 / 16)))


class ComparePanel(QWidget):
    message = Signal(str)

    def __init__(self, store: "Store", parent: QWidget | None = None):
        super().__init__(parent)
        self.store = store
        self.task: Task | None = None
        self.items: list[cp.Comparison] = []
        self.now: cp.Comparison | None = None
        self.at = 0
        self.stack = QStackedWidget()
        for w in (self._home(), self._judge(), self._result()):
            self.stack.addWidget(w)
        self.setLayout(column(self.stack))
        self.layout().setContentsMargins(0, SPACE, 0, 0)

    # ------------------------------------------------------------ 화면 만들기

    def _home(self) -> QWidget:
        self.a, self.b, self.count = Combo(), Combo(), QSpinBox()
        for x in (self.a, self.b):
            x.currentIndexChanged.connect(self._check)
            x.setPlaceholderText("모델 없음")
        self.count.setRange(5, 200)
        self.count.setValue(40)
        self.count.setSuffix("건")
        self.why = Hint("info")
        self.make_btn = button("비교할 문장 만들기", self.make, "primary", icon="scale")
        self.stop_btn = button("멈추기", lambda: self.task and self.task.cancel())
        self.bar, self.doing = thin_bar(), label(role="small", wrap=False)
        grid = QGridLayout()
        grid.setHorizontalSpacing(PAD)
        grid.setVerticalSpacing(5)
        for c, (k, w) in enumerate((("첫 번째 모델", self.a), ("두 번째 모델", self.b), ("상황 수", self.count))):
            grid.addWidget(label(k, "small", wrap=False), 0, c)
            grid.addWidget(w, 1, c)
            grid.setColumnStretch(c, (3, 3, 1)[c])
        low = row(self.doing, self.bar, 1, self.stop_btn, self.make_btn, spacing=10)
        low.setStretchFactor(self.bar, 4)
        new, lay = panel(section("새 비교", "git-compare"), label(
            "학습에 쓰지 않은 상황에 두 모델이 문장을 쓰게 한 뒤, 어느 모델인지 가린 채로 고릅니다. 이 PC의 그래픽 카드를 씁니다.", "muted"), grid, self.why, low)
        lay.setSpacing(11)
        self.list = table("만든 때", "진행", "모델", stretch=2)
        self.list.doubleClicked.connect(lambda _: self.open())
        self.empty = label("아직 만든 비교가 없습니다.", "muted")
        self.open_btn = button("열기", self.open, icon="arrow-right")
        old, lay = panel(section("만든 비교", "history", self.open_btn), self.empty, self.list)
        lay.setStretch(2, 1)
        fill_when_empty(lay, self.empty)
        w = QWidget()
        w.setLayout(column(new, old, spacing=SPACE))
        w.layout().setStretch(1, 1)
        return w

    def _judge(self) -> QWidget:
        self.where = label("", "lead", wrap=False)
        self.walked = thin_bar()
        self.prev = button("앞의 것 다시", lambda: self._show(self.at - 1), "ghost", icon="undo-2")
        top = row(self.where, self.walked, self.prev, button("목록으로", self.home, icon="arrow-left"), spacing=14)
        top.setStretch(1, 1)
        self.pics = [Picture() for _ in range(3)]
        self.situation = SituationView(self.store.hero_table())
        self.situation.players.setToolTip("")
        self.situation.players.unsetCursor()
        self.situation.empty.setText("이 상황에는 선수 정보가 없습니다.")
        self.situation.setFixedWidth(390)
        self.texts = [label(), label()]
        both = QHBoxLayout()
        both.setSpacing(PAD)
        for name, t in zip(("왼쪽", "오른쪽"), self.texts):
            t.setProperty("role", "sentence")
            t.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            t.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            f, lay = panel(label(name, "small"), t)
            lay.setStretch(1, 1)
            both.addWidget(f, 1)
        buttons = QHBoxLayout()
        self.picks = {}
        for key, name, k in PICKS:
            b = button(name, lambda key=key: self.choose(key), key=k, keep_focus=True)
            b.setMinimumHeight(40)
            self.picks[key] = b
            buttons.addWidget(b, 1)
        right = QVBoxLayout()
        right.setSpacing(PAD)
        right.addWidget(Film(self.pics))
        right.addLayout(both, 1)
        right.addLayout(buttons)
        body = QHBoxLayout()
        body.setSpacing(PAD)
        body.addWidget(self.situation)
        body.addLayout(right, 1)
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(PAD)
        v.addLayout(top)
        v.addLayout(body, 1)
        for key, _, k in PICKS:
            QShortcut(QKeySequence(k), w, lambda key=key: self.choose(key), context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        return w

    def _result(self) -> QWidget:
        self.title, self.table = label("", "title"), table("", "첫 번째 모델", "두 번째 모델", stretch=2)
        self.big, self.verdict = label(role="big", wrap=False), label()
        self.lines = table("고른 것", "첫 번째 모델의 문장", "두 번째 모델의 문장", stretch=2)
        self.lines.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for k in (1, 2):
            self.table.horizontalHeader().setSectionResizeMode(k, QHeaderView.ResizeMode.Stretch)
        said = column(self.title, self.big, self.verdict, 1)
        both = row(said, self.table, spacing=20)
        for i in (0, 1):
            both.setStretch(i, 1)
        score, _ = panel(section("결과", "trophy", button("목록으로", self.home, icon="arrow-left")), both)
        self.table.setFixedHeight(150)
        each, lay = panel(section("문장마다", "list"), self.lines)
        lay.setStretch(1, 1)
        w = QWidget()
        w.setLayout(column(score, each, spacing=SPACE))
        w.layout().setStretch(1, 1)
        return w

    # ------------------------------------------------------------ 목록과 만들기

    @property
    def busy(self) -> bool:
        return self.task is not None and self.task.running

    def enter(self) -> None:
        if self.stack.currentIndex() == 0:
            self.home()

    def home(self) -> None:
        self.stack.setCurrentIndex(0)
        choices = rel.llm_choices()
        for n, box in enumerate((self.a, self.b)):
            had = box.currentData()
            box.blockSignals(True)
            box.clear()
            for c in choices:
                box.addItem(c.label, c)
            again = next((i for i, c in enumerate(choices) if had and c.path == had.path), min(n, len(choices) - 1))
            box.setCurrentIndex(again)
            box.blockSignals(False)
        self.items = cp.list_all(self.store)
        # 다 고르기 전에는 어느 쪽 문장인지 짐작할 단서를 목록에서도 주지 않는다
        fill(self.list, [[
            c.created_at[:16].replace("T", " "), "끝남" if c.done else f"{len(c.pairs) - c.left}/{len(c.pairs)}",
            f"{c.a.label}  ↔  {c.b.label}",
        ] for c in self.items])
        self.list.setVisible(bool(self.items))
        self.empty.setVisible(not self.items)
        self.open_btn.setVisible(bool(self.items))
        if self.items:
            self.list.selectRow(0)
        self._check()

    def _check(self) -> None:
        a, b, d = self.a.currentData(), self.b.currentData(), next(iter(list_datasets()), None)
        why = (
            "먼저 학습 화면에서 자료를 내보내 주세요. 검증용으로 빼 둔 상황으로 비교합니다." if d is None
            else "비교하려면 해설 모델이 두 개 있어야 합니다." if a is None or b is None or self.a.count() < 2
            else "서로 다른 모델을 골라 주세요." if a.path == b.path else next((x.block for x in (a, b) if x.block), None)
        )
        self.why.setText(why or "")
        self.make_btn.setEnabled(not why and not self.busy)
        self.stop_btn.setVisible(self.busy)
        for w in (self.bar, self.doing):
            w.setVisible(self.busy)

    def make(self, server=None) -> None:
        if self.busy:
            return
        a, b, n, d = self.a.currentData(), self.b.currentData(), self.count.value(), list_datasets()[0]
        self.task = Task(lambda p, c: cp.build(self.store, d, a, b, n, progress=p, cancel=c, server=server), self)
        self.task.progress.connect(lambda x, s: (self.bar.setValue(int(x * 1000)), self.doing.setText(s)))
        self.task.done.connect(lambda c: (self.task.wait(), self.start(c)))
        self.task.failed.connect(lambda e: (self.task.wait(), self.home(), self.message.emit(f"비교를 만들지 못했습니다. {e}")))
        self.task.cancelled.connect(lambda: (self.task.wait(), self.home(), self.message.emit("멈췄습니다")))
        self.task.start()
        self._check()

    # ------------------------------------------------------------ 고르기

    def open(self) -> None:
        r = self.list.currentRow()
        if 0 <= r < len(self.items):
            self.start(self.items[r])

    def start(self, c: cp.Comparison) -> None:
        self.now = c
        self._next(0)

    def _next(self, frm: int) -> None:
        left = [i for i, p in enumerate(self.now.pairs) if p.pick is None]
        if not left:
            self._show_result()
            return
        self._show(next((i for i in left if i >= frm), left[0]))

    def _show(self, i: int) -> None:
        if not 0 <= i < len(self.now.pairs):
            return
        self.at, p = i, self.now.pairs[i]
        kind = "해설" if p.case.kind is CommentaryKind.CALL else "코칭"
        self.walked.setMaximum(len(self.now.pairs))
        self.walked.setValue(len(self.now.pairs) - self.now.left)
        self.where.setText(f"{i + 1} / {len(self.now.pairs)} · {kind} · 남은 것 {self.now.left}건")
        self.situation.show_situation(p.case.situation)
        names = p.case.images[: len(self.pics)]
        for k, w in enumerate(self.pics):
            w.load(cp.picture(self.now, names[k]) if k < len(names) else None)
            w.setVisible(k < max(len(names), 1))
        for t, text in zip(self.texts, (p.left, p.right)):
            t.setText(text)
        self.prev.setEnabled(i > 0)
        self.stack.setCurrentIndex(1)
        self.stack.currentWidget().setFocus()

    def choose(self, pick: str) -> None:
        if self.now is None or self.stack.currentIndex() != 1:
            return
        self.now.pairs[self.at].pick = pick
        cp.save(self.store, self.now)
        self._next(self.at + 1)

    def _show_result(self) -> None:
        c, s = self.now, cp.score(self.now)
        self.title.setText(f"첫 번째: {c.a.label}\n두 번째: {c.b.label}")
        self.big.setText("승부가 난 것이 없습니다" if s.rate is None else f"첫 번째 모델이 이긴 비율 {s.rate:.0%}")
        rate = "" if s.rate is None else f"{s.verdict} 진짜 비율은 {s.low:.0%}~{s.high:.0%} 사이로 봅니다.\n"
        self.verdict.setText(f"{rate}비슷함 {s.same}건, 둘 다 별로 {s.bad}건")
        fill(self.table, [
            ["이긴 수", f"{s.wins_a}건", f"{s.wins_b}건"], ["사실 오류율", f"{s.error_a:.0%}", f"{s.error_b:.0%}"],
            ["문장 하나에", f"{s.seconds_a:.1f}초", f"{s.seconds_b:.1f}초"],
        ])
        names = {"a": "첫 번째", "b": "두 번째"}
        fill(self.lines, [[names.get(p.winner) or {"same": "비슷함", "bad": "둘 다 별로"}[p.pick], p.a, p.b] for p in c.pairs])
        self.stack.setCurrentIndex(2)

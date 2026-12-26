"""해설 검수 화면. 문장 하나를 그 순간의 영상, 상황과 함께 보고 키 하나로 결정한다."""

from __future__ import annotations

import threading
from collections.abc import Callable

from owc_core.analyze import Cancelled, Progress
from owc_core.commentary.engine import show_time
from owc_core.commentary.factcheck import check
from owc_core.commentary.prompt import who
from owc_core.schema import KIND_KO, AnalysisResult, CommentaryKind, ReviewStatus, Situation, SourceKind, TrainingExample
from owc_core.ui import theme
from owc_core.ui.player import VideoPlayer, format_time
from owc_core.ui.tasks import Task
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QTextCursor
from PySide6.QtWidgets import QFrame, QListView, QSplitter, QWidget

from ..speech.examples import blocker, default_target, situate, untouched, write_own
from ..speech.glossary import Glossary, Term, save_term, suggest
from ..speech.korean import tidy
from ..speech.model import SOURCE_KO, Made, Source, load_made, save_made
from ..speech.progress import GOALS, advice, measure, order
from ..store import Store, VideoItem
from .common import Banner, Chip, column, label, panel, row, soft_list, tool
from .keys import KeyBar
from .look import EDGE, SPACE
from .pages import Page, header
from .speech_queue import QueueDelegate, QueueModel
from .speech_situation import SituationView, slot_key
from .speech_widgets import LineEditor, bind, button, combo, diff_html, fill_videos, pieces

LEAD, TAIL = 4.0, 0.3
"""클립은 상황 시각보다 경기 시간으로 LEAD초 앞에서 시작해 말이 끝나고 TAIL초 뒤에 끝난다."""
FROZEN = 0.7
"""멈춰 둔 화면은 이만큼만 보여주고 말이 시작되는 곳으로 건너뛴다(초)."""
WAITING, SKIP, GOOD, LOOSE, DROPPED, ALL = "검수 전", "버림 추천", "승인", "승인 풀림", "버림·틀린 정보", "모두"
FIRST, BY_TIME = "먼저 볼 것부터", "시간 순서"
KEYS = [
    ("결정", [("Enter", "승인"), ("Del", "버림"), ("O", "지금은 틀린 정보"), ("Ctrl+Z", "되돌리기")]),
    ("고치기", [
        ("E", "글 고치기"), ("Esc", "고치기 끝"), ("T", "해설과 코칭 바꾸기"), ("1 ~ 5", "왼쪽 팀 선수에게 하는 코칭"), ("6 ~ 0", "오른쪽 팀 선수에게 하는 코칭"),
        ("Ctrl+B", "고친 말을 사전에 넣기"), ("N", "내 방향 쓰기"),
    ]),
    ("보기", [
        ("↑ ↓", "문장 이동"), ("Space", "재생, 멈춤"), ("← →", "2초 앞뒤로"), ("L", "영상 전체 보기"), ("[ ]", "상황 시각 1초씩"),
        ("S", "지금 보는 장면을 상황으로"),
    ]),
]
OFTEN = [("↑ ↓", "이동"), ("Space", "재생"), ("E", "글 고치기"), ("T", "해설/코칭"), ("1 ~ 0", "코칭할 선수"), ("[ ]", "상황 시각"), ("S", "이 장면으로"), ("L", "영상 전체")]


class GoalBar(QWidget):
    """승인한 문장이 두 목표 가운데 어디쯤인지. 목표마다 눈금이 있다."""

    def __init__(self) -> None:
        super().__init__()
        self.value = 0
        self.setFixedHeight(8)

    def show_value(self, n: int) -> None:
        self.value = min(n, GOALS[-1])
        self.setToolTip(" · ".join(f"목표 {g:,}건" for g in GOALS))
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        r = QRectF(0, 1, self.width(), 6)
        p.setBrush(QColor(theme.LINE))
        p.drawRoundedRect(r, 3, 3)
        if self.value:
            p.setBrush(QColor(theme.GOOD))
            p.drawRoundedRect(QRectF(r.left(), r.top(), max(r.width() * self.value / GOALS[-1], 6), 6), 3, 3)
        for g in GOALS[:-1]:
            p.setBrush(QColor(theme.MUTED if self.value < g else theme.GOOD))
            p.drawRoundedRect(QRectF(r.width() * g / GOALS[-1] - 1, 0, 2, 8), 1, 1)


class ReviewPage(Page):
    KEYS = KEYS

    def __init__(self, store: Store, parent: QWidget | None = None):
        super().__init__(store, parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.table = store.hero_table()
        self.made: dict[str, Made] = {}
        self.titles: dict[str, VideoItem] = {}
        self.now: str | None = None
        self.loaded: str | None = None
        """재생기에 열려 있는 영상의 id."""
        self.undo_list: list[tuple[dict[str, TrainingExample | None], str | None]] = []
        self.typing = False
        """지금 문장을 고치기 시작했는가. 한 번에 고친 것은 한 번에 되돌린다."""
        self._before = ""
        """고치기 전의 글."""
        self._facts: dict[str, tuple[str, Situation, list[str]]] = {}
        """문장마다 마지막으로 사실을 확인한 글, 상황, 결과."""
        self._warned: set[str] = set()
        """지금 문장에서 화면에 보여준 문제들."""
        self.offer: Term | None = None
        self.fix_all: Glossary | None = None
        self.whole = False
        self.skips: list[tuple[float, float]] = []
        self.task: Task | None = None
        self._save = QTimer(self, interval=500, singleShot=True)
        self._save.timeout.connect(self.flush)
        self._check = QTimer(self, interval=150, singleShot=True)
        self._check.timeout.connect(self._show_issues)

        self.model = QueueModel(self.table)
        self.videos, self.state, self.sort = combo("영상"), combo("상태"), combo("순서")
        self.state.addItems([WAITING, SKIP, GOOD, LOOSE, DROPPED, ALL])
        self.sort.addItems([FIRST, BY_TIME])
        for c in (self.videos, self.state, self.sort):
            c.currentIndexChanged.connect(lambda _i: self.refill())
        self.pace = label(role="small")
        self.bar = GoalBar()
        self.notice = Banner()
        self.drop_all = button("", self.drop_visible, "이 목록에 보이는 문장을 모두 버립니다. Ctrl+Z로 되돌릴 수 있습니다", "danger", icon="trash-2")

        self.offer_button = button("", self.accept_offer, key="Ctrl+B")
        self.offer_button.hide()

        self.list = soft_list(QListView(), "plain")
        self.list.setMouseTracking(True)
        self.list.setModel(self.model)
        self.list.setItemDelegate(QueueDelegate(self.list))
        self.list.setUniformItemSizes(True)
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.blank = QWidget()
        self.blank.setLayout(column(
            label("아직 문장이 없습니다.\n받아쓰기에서 '문장 만들기'를 누르면 여기에 나옵니다.", "small", True),
            button("받아쓰기로 가기", lambda: self.go.emit("받아쓰기", self.videos.currentData() or next(iter(self.titles), ""))), 1, spacing=8,
        ))
        self.blank.hide()
        self.list.clicked.connect(lambda i: self.select(i.row()))
        self.player = VideoPlayer()
        self.player.failed.connect(lambda s: self.notice.show_text(f"영상을 재생할 수 없습니다. {s}"))
        self.player.position_changed.connect(self._moved)
        self.situation = SituationView(self.table)
        self.situation.players.picked.connect(self.pick)

        goal = QWidget()
        goal.setLayout(column(self.pace, self.bar, spacing=5))
        top = header("해설 검수", "맞는 문장만 승인하면 그것으로 모델을 가르칩니다", goal)
        pair = row(self.state, self.sort, spacing=6)
        pair.setStretch(0, 4)
        pair.setStretch(1, 5)
        filters = column(self.videos, pair, spacing=6)
        side = panel(filters, self.list, self.blank, self.drop_all, self.offer_button, pad=8)
        side.layout().setStretch(1, 1)
        side.layout().setStretch(2, 1)
        side.setMinimumWidth(236)
        upper = QSplitter(childrenCollapsible=False)
        upper.setHandleWidth(SPACE)
        upper.addWidget(self.player)
        upper.addWidget(self.situation)
        upper.setStretchFactor(0, 5)
        upper.setStretchFactor(1, 3)
        main = QWidget()
        main.setLayout(column(upper, self._panel(), spacing=10))
        main.layout().setStretch(0, 1)
        body = QSplitter(childrenCollapsible=False)
        body.setHandleWidth(SPACE)
        body.addWidget(side)
        body.addWidget(main)
        body.setSizes([260, 900])
        body.setStretchFactor(1, 1)
        self.setLayout(column(top, self.notice, body, KeyBar(OFTEN, lambda: self.window().show_keys()), spacing=10))
        self.layout().setContentsMargins(EDGE, 14, EDGE, 10)
        self.layout().setStretchFactor(body, 1)
        theme.watch.changed.connect(self._recolor)

        for keys, fn in (
            ("Return Enter", self.approve), ("Delete", lambda: self.decide(ReviewStatus.REJECTED)),
            ("O", lambda: self.decide(ReviewStatus.OUTDATED)),
            ("T", self.toggle_kind), ("E", self.edit), ("[", lambda: self.shift(-1)), ("]", lambda: self.shift(1)), ("S", self.use_scene),
            ("L", self.toggle_whole), ("N", self.new_own), ("Ctrl+Z", self.undo), ("Ctrl+B", self.accept_offer),
            ("Up", lambda: self.step(-1)), ("Down", lambda: self.step(1)),
            ("Space", self.player.toggle), ("Left", lambda: self.player.seek(self.player.position - 2)),
            ("Right", lambda: self.player.seek(self.player.position + 2)),
            *((slot_key(i), lambda i=i: self.pick(i)) for i in range(10)),
        ):
            # 결정하는 키를 길게 눌러도 보지 않은 다음 문장까지 결정되지 않게 한다
            bind(self, keys, fn).setAutoRepeat(keys not in ("Return Enter", "Delete", "O"))

    def _panel(self) -> QFrame:
        self.chip = Chip()
        self.kind = button("", self.toggle_kind, "해설과 코칭을 바꿉니다", key="T")
        self.target = Chip(tone="accent")
        self.when = label(role="small")
        self.doubts = label(role="warn")
        self.editor = LineEditor("이 순간에 해 줄 말을 적고 Enter를 누르세요")
        self.editor.setFixedHeight(72)
        self.editor.textChanged.connect(self._typed)
        self.editor.entered.connect(self.approve)
        self.editor.escaped.connect(self.setFocus)
        self.editor.moved.connect(self.step)
        self.issues = label(role="warn", wrap=True)
        self.heard = label(wrap=True, rich=True)
        self.whole_button = button("영상 전체", self.toggle_whole, "구간 반복을 풀고 영상의 아무 곳이나 봅니다", "ghost", check=True, key="L")
        head = row(self.chip, self.kind, self.target, self.doubts, 1, self.when)
        low = row(
            button("승인", self.approve, role="primary", icon="check", key="Enter"),
            button("버림", lambda: self.decide(ReviewStatus.REJECTED), role="danger", key="Del"),
            button("틀린 정보", lambda: self.decide(ReviewStatus.OUTDATED), "패치로 바뀌어 이제는 맞지 않는 내용", "late", key="O"), 1,
            self.whole_button, button("내 방향 쓰기", self.new_own, "지금 보는 장면에 직접 해설이나 코칭을 씁니다", "ghost", key="N"),
            tool("undo-2", self.undo, "되돌리기 (Ctrl+Z)"),
        )
        self.panel = panel(head, self.editor, self.issues, self.heard, low, pad=12)
        return self.panel

    # ------------------------------------------------------------ 화면 전환

    def enter(self, video: str | None = None) -> None:
        self.flush()
        self.table = self.model.table = self.situation.table = self.situation.players.table = self.store.hero_table()
        all_ = self.store.examples()
        self.model.items = {e.id: e for e in all_}
        self.model.good = {e.id for e in all_ if e.trainable()}
        videos = self.store.videos()
        self.titles = {v.id: v for v in videos}
        self.made = {v: load_made(self.store, v) for v in {e.source_video for e in all_} | set(self.titles)}
        self.undo_list.clear()
        self._facts.clear()
        self.offer = self.fix_all = None
        self._show_offer()
        fill_videos(self.videos, videos, video or self.videos.currentData(), "모든 영상")
        self.notice.hide()
        self._show_progress()
        self.refill()
        self.setFocus()

    def leave(self) -> bool:
        self._settle()
        self.player.pause()
        return True

    def busy(self) -> str | None:
        return "상황 새로 붙이기" if self.task else None

    def stop(self) -> None:
        self._settle()
        if self.task:
            self.task.cancel()
            self.task.wait()
        self.player.unload()
        self.loaded = None

    # ------------------------------------------------------------ 목록

    def refill(self) -> None:
        """거르기와 순서를 다시 적용한다. 결정할 때마다 부르지 않는다. 방금 결정한 문장이 사라지면 되돌아보기 어렵다."""
        self._settle()
        m, want, video = self.model, self.state.currentText(), self.videos.currentData()
        keep: dict[str, Callable[[TrainingExample], bool]] = {
            WAITING: m.waiting, SKIP: lambda e: m.waiting(e) and bool(advice(e, self.table)), GOOD: lambda e: e.id in m.good,
                LOOSE: m.loose,
            DROPPED: lambda e: e.approval.status in (ReviewStatus.REJECTED, ReviewStatus.OUTDATED), ALL: lambda _e: True,
        }
        found = [e for e in m.items.values() if (video is None or e.source_video == video) and keep[want](e)]
        if self.sort.currentText() == FIRST:
            origins = {i: o for x in self.made.values() for i, o in x.items.items()}
            wrong = {e.id for e in found if m.waiting(e) and self._wrong(e)}
            found = order(found, origins, self.table, list(self.titles), wrong)
        else:
            found.sort(key=lambda e: (e.source_video, e.start, e.id))
        m.reset([e.id for e in found])
        self._show_blank()
        self.drop_all.setText(f"보이는 {len(found)}건 모두 버리기")
        self.drop_all.setVisible(want == SKIP and bool(found))
        row = m.ids.index(self.now) if self.now in m.ids else 0
        self.now = None
        if found:
            self.select(row)
        else:
            self._show_empty(want)

    def _show_blank(self) -> None:
        """문장이 하나도 없으면 목록 자리에 어디서 만드는지 알려준다."""
        self.list.setVisible(bool(self.model.items))
        self.blank.setVisible(not self.model.items)

    def _show_empty(self, want: str) -> None:
        self.panel.setEnabled(False)
        self.situation.setEnabled(False)
        self.editor.load("")
        self.player.pause()
        for w in (self.chip, self.target, self.when, self.doubts, self.issues, self.heard):
            w.clear()
        s = self.situation  # 앞에 보던 문장의 상황이 남아 있으면 헷갈린다
        for w in (self.chip, self.kind, self.target, self.heard, s.empty, s.head, s.players, s.events):
            w.hide()
        if not self.titles and not self.model.items:
            self.notice.show_text("아직 넣은 영상이 없습니다.", "영상 넣으러 가기", lambda: self.go.emit("영상", ""))
        elif want == WAITING:
            v = self.videos.currentData() or next(iter(self.titles), "")
            self._open(v)  # 영상을 열면 알림이 지워지므로 먼저 연다
            self.notice.show_text("검수할 문장이 없습니다. 받아쓰기에서 문장을 만들거나, N을 눌러 직접 쓸 수 있습니다.", "받아쓰기로 가기", lambda: self.go.emit("받아쓰기", v))
        else:
            self.notice.show_text(f"'{want}'에 해당하는 문장이 없습니다.")

    @property
    def item(self) -> TrainingExample | None:
        return self.model.items.get(self.now) if self.now else None

    @property
    def row(self) -> int:
        return self.list.currentIndex().row()

    def select(self, row: int) -> None:
        if not 0 <= row < len(self.model.ids):
            return
        id = self.model.ids[row]
        self._settle()
        row = self.model.ids.index(id)
        self.now, self.typing, self.whole = id, False, False
        self.panel.setEnabled(True)
        self.situation.setEnabled(True)
        i = self.model.index(row)
        self.list.setCurrentIndex(i)
        self.list.scrollTo(i)
        e = self.item
        self.editor.load(e.text)
        self._open(e.source_video)
        self._show()
        self._show_issues()
        self._clip()
        if self.editor.hasFocus() and e.text:
            self.setFocus()

    def step(self, way: int) -> None:
        self.select(self.row + way)

    def _next(self) -> None:
        """결정한 뒤 갈 곳. 검수 중이면 아직 결정하지 않은 다음 문장, 다른 목록을 볼 때는 바로 다음."""
        ids, row = self.model.ids, self.row
        if self.state.currentText() not in (WAITING, SKIP):
            if self.row + 1 < len(ids):
                self.step(1)
            else:  # 마지막 문장이면 그 자리에서 바뀐 상태를 보여준다
                self.typing = False
                self._show()
                self._show_issues()
            return
        hit = next((i for i in (*range(row + 1, len(ids)), *range(row)) if self.model.waiting(self.model.items[ids[i]])), None)
        if hit is None:
            self.refill()
        else:
            self.select(hit)

    # ------------------------------------------------------------ 보여주기

    def _analysis(self, video: str) -> AnalysisResult | None:
        return self.store.analysis(video)

    def _open(self, video: str) -> None:
        if self.loaded == video:
            return
        self.notice.hide()
        v = self.titles.get(video)
        self.loaded = video
        if v is None:
            self.player.unload()
            self.notice.show_text("영상 목록에서 뺀 영상의 문장입니다. 글과 상황만 볼 수 있습니다.")
            return
        self.player.load(v.path, v.info.fps)
        r, m = self._analysis(video), self.made.get(video)
        if r and m and m.analyzed_at and m.analyzed_at != r.created_at:
            self.notice.show_text("이 영상을 다시 분석했습니다. 검수 전 문장에 새 분석의 상황을 붙일 수 있습니다.", "새로 붙이기", lambda: self.reattach(video))

    def _show(self) -> None:
        e, m = self.item, self.model
        state, tone = m.state(e)
        self.chip.show_state(state + (" · 다시 승인해야 학습에 쓰입니다" if m.loose(e) else ""), tone)
        self.kind.setText(KIND_KO[e.kind])
        self.kind.show()
        coach = e.kind is CommentaryKind.COACH
        slot = e.situation.target_slot
        known = slot is not None and bool(e.situation.players)
        self.target.show_state("" if not coach else f"→ {who(e.situation, slot, self.table)}" if known else "→ 선수를 골라 주세요", "accent" if known else "warn")
        o = self.made.get(e.source_video, Made(video="")).items.get(e.id)
        waiting = m.waiting(e)
        skip = advice(e, self.table) if waiting and e.text else None
        self.doubts.setText(" · ".join([*([f"버림 추천: {skip}"] if skip else []), *(o.doubts if o and waiting else [])]))
        late = e.situation.t - e.start
        moved = f" (말 시작 {late:+.0f}초)" if abs(late) >= 0.5 and e.source_kind is not SourceKind.OWN else ""
        self.when.setText(f"상황 {format_time(e.situation.t)}{moved}")
        rows = [
            f"<span style='color:{theme.MUTED}'>{SOURCE_KO[Source.FILE if k.startswith('file') else Source(k)]}</span> "
            f"{diff_html(e.text, h)}"
            for k, h in (o.heard if o and waiting else {}).items() if h
        ]
        self.heard.setText("<br>".join(rows[:2]))
        self.heard.setVisible(bool(rows))
        self.situation.show_situation(e.situation)
        self.whole_button.setChecked(self.whole)

    def _recolor(self) -> None:
        """글 속에 든 색을 새 모양에 맞춘다."""
        if self.item is not None:
            self._show()

    def _show_issues(self, extra: str = "") -> None:
        e = self.item
        if e is None:
            return
        self._check.stop()
        found = self._wrong(e)
        self._warned = set(found)
        self.issues.setText("\n".join([*([extra] if extra else []), *(f"확인: {x}" for x in found[:3])]))
        self.issues.setVisible(bool(self.issues.text()))

    def _wrong(self, e: TrainingExample) -> list[str]:
        """문장이 그 순간의 상황과 어긋나는 점."""
        old = self._facts.get(e.id)
        if old is None or old[0] != e.text or old[1] is not e.situation:
            old = self._facts[e.id] = (e.text, e.situation, check(e.text, e.situation, self.table) if e.text.strip() else [])
        return old[2]

    def _show_progress(self) -> None:
        p = measure(self.model.items.values(), self.model.good)
        self.pace.setText(p.text())
        self.bar.show_value(p.approved)

    def _clip(self, play: bool = True) -> None:
        """그 순간의 영상을 되풀이한다. 멈춰 둔 화면에서 한 말이면 멈추기 전의 장면부터 보여준다."""
        e = self.item
        if e is None or e.source_video not in self.titles:
            return
        self.skips = []
        if self.whole:
            self.player.clear_range()
            return
        t, r = e.situation.t, self._analysis(e.source_video)
        start = max(min(r.back(t, LEAD) if r else t - LEAD, e.start), 0.0)
        if r:
            spans = ((a + FROZEN, min(b, t) - 0.2) for a, b in r.pauses() if a < t and b > start)
            self.skips = [(a, b) for a, b in spans if b - a > 1.0]
        self.player.set_range(start, max(e.end, t) + TAIL)
        if play:
            self.player.play()

    def _moved(self, t: float) -> None:
        e = self.item
        if e and not e.text and e.source_kind is SourceKind.OWN and abs(t - e.situation.t) >= 0.5:
            # 아직 쓰기 전이면 상황이 보고 있는 장면을 따라간다
            if r := self._analysis(e.source_video):
                self.model.items[e.id] = situate(e.model_copy(update={"start": round(t, 2)}), r, t)
                self._show()
        elif self.player.playing and not self.whole and (hop := next((b for a, b in self.skips if a < t < b - 0.1), None)):
            self.player.seek(hop)

    # ------------------------------------------------------------ 결정

    def _remember(self, ids: list[str]) -> None:
        self.undo_list.append(({i: self.model.items.get(i) for i in ids}, self.now))
        del self.undo_list[:-300]

    def _put(self, e: TrainingExample, save: bool = True) -> None:
        self.model.items[e.id] = e
        (self.model.good.add if e.trainable() else self.model.good.discard)(e.id)
        if e.id in self.model.ids:
            self.model.touch(self.model.ids.index(e.id))
        if save and e.text.strip():
            self.store.save_example(e)

    def _change(self, e: TrainingExample) -> None:
        self._remember([e.id])
        self.typing = False
        self._put(e)
        self._show()
        self._show_issues()
        self._show_progress()

    def approve(self) -> None:
        self.decide(ReviewStatus.APPROVED)

    def decide(self, status: ReviewStatus) -> None:
        if self.item is None:
            return
        self._tidy()
        e = self.item.model_copy()
        if status is ReviewStatus.APPROVED:
            if why := blocker(e):
                self._show_issues(f"승인할 수 없습니다: {why}")
                return
            if set(self._wrong(e)) - self._warned:
                # 고치자마자 Enter를 눌러 아직 보지 못한 경고가 있다. 한 번 보여주고, 그래도 맞으면 다시 누르게 한다
                self._show_issues("상황과 다른 점이 있습니다. 그래도 맞으면 Enter를 한 번 더 누르세요")
                return
            if e.source_kind is SourceKind.OWN:
                e.end = round(e.start + show_time(e.text), 2)
        elif not e.text.strip():
            self._settle()
            if self.item is None or not self.item.text.strip():
                return
            e = self.item.model_copy()  # 글을 모두 지우고 버렸다. 원래 글로 남기고 버린다
        e.decide(status)
        self._remember([e.id])
        self._put(e)
        self._show_progress()
        self._next()

    def drop_visible(self) -> None:
        ids = [i for i in self.model.ids if self.model.waiting(self.model.items[i])]
        self._remember(ids)
        done = [self.model.items[i].model_copy() for i in ids]
        for e in done:
            e.decide(ReviewStatus.REJECTED, "한꺼번에 버림")
            self.model.items[e.id] = e
            self.model.good.discard(e.id)
        self.store.save_examples(done)
        self.message.emit(f"{len(ids)}건을 버렸습니다. Ctrl+Z로 되돌릴 수 있습니다")
        self._show_progress()
        self.refill()

    def undo(self) -> None:
        self._tidy()
        if not self.undo_list:
            self.message.emit("되돌릴 것이 없습니다")
            return
        old, now = self.undo_list.pop()
        gone = [i for i, e in old.items() if e is None]
        for i in gone:
            self.model.items.pop(i, None)
            self.model.good.discard(i)
        self.store.remove_examples(gone)
        back = [e for e in old.values() if e is not None]
        for e in back:
            self.model.items[e.id] = e
            (self.model.good.add if e.trainable() else self.model.good.discard)(e.id)
        self.store.save_examples([e for e in back if e.text.strip()])
        self._show_progress()
        self.now = None
        if now in self.model.ids and not gone:
            self.select(self.model.ids.index(now))
        else:
            self.now = now if now in self.model.items else None
            self.refill()

    # ------------------------------------------------------------ 고치기

    def edit(self) -> None:
        """글 칸으로 간다. 자료끼리 다른 낱말이 있으면 바로 고칠 수 있게 골라 둔다."""
        if (e := self.item) is None:
            return
        self.editor.setFocus()
        o = self.made.get(e.source_video, Made(video="")).items.get(e.id)
        heard = [h for h in o.heard.values() if h] if o and self.model.waiting(e) else []
        words = [p.a for h in heard for p in pieces(e.text, h) if p.a and p.matters]
        if words and (at := e.text.find(words[0])) >= 0:
            c = self.editor.textCursor()
            c.setPosition(at)
            c.setPosition(at + len(words[0]), QTextCursor.MoveMode.KeepAnchor)
            self.editor.setTextCursor(c)

    def _show_offer(self, text: str = "", tip: str = "") -> None:
        self.offer_button.setText(text)
        self.offer_button.setToolTip(tip)
        self.offer_button.setVisible(bool(text))

    def accept_offer(self) -> None:
        """처음 누르면 사전에 넣고, 같은 말이 남아 있으면 한 번 더 눌러 검수 전 문장을 모두 고친다."""
        if self.fix_all:
            g, self.fix_all = self.fix_all, None
            self._show_offer()
            new = [e.model_copy(update={"text": g.apply(e.text)[0]}) for e in self._with_term(g)]
            self._remember([e.id for e in new])
            for e in new:
                self._put(e, save=False)
            self.store.save_examples(new)
            self.message.emit(f"검수 전 문장 {len(new)}건을 고쳤습니다. Ctrl+Z로 되돌릴 수 있습니다")
            if any(e.id == self.now for e in new):
                self.select(self.row)
        elif t := self.offer:
            save_term(self.store, t.wrong, t.right)
            self.offer, g = None, Glossary([t], self.table)
            self.message.emit(f"사전에 넣었습니다: {t.wrong} → {t.right}")
            n = len(self._with_term(g))
            self.fix_all = g if n else None
            self._show_offer(f"검수 전 {n}건도 모두 고치기" if n else "")

    def _with_term(self, g: Glossary) -> list[TrainingExample]:
        return [e for e in self.model.items.values() if e.approval.status is ReviewStatus.PENDING and g.apply(e.text)[1]]

    def _typed(self) -> None:
        e, text = self.item, self.editor.text()
        if e is None or text == e.text:
            return
        if not self.typing:
            self._remember([e.id])
            self.typing, self._before = True, e.text
        self._put(e.model_copy(update={"text": text}), save=False)
        self._save.start()
        self._check.start()
        self._show()

    def _tidy(self) -> None:
        """띄어쓰기를 정리하고 바로 저장한다. 고친 낱말이 있으면 사전에 넣을지 묻는다."""
        e = self.item
        if e and self.typing and self._before and (found := suggest(self._before, e.text, self.table)):
            self.offer, self.fix_all = found[0], None
            self._show_offer(f"{self.offer.wrong} → {self.offer.right} 앞으로도", "사전에 넣어 다음 받아쓰기부터 자동으로 고칩니다")
        if e and self.typing and tidy(e.text) != e.text:
            self._put(e.model_copy(update={"text": tidy(e.text)}))
        self.flush()

    def _settle(self) -> None:
        """문장을 떠날 때 부른다. 쓰지 않고 떠난 새 문장은 없앤다."""
        self._tidy()
        e = self.item
        if e and not e.text.strip() and (saved := self.store.example(e.id)):
            # 빈 글은 저장하지 않는다. 화면에만 비어 있고 저장소에는 승인된 채로 남지 않게 저장된 글로 되돌린다
            self._put(saved, save=False)
            self.typing = False
            self.editor.load(saved.text)
        elif e and not e.text.strip() and e.source_kind is SourceKind.OWN:
            self.model.items.pop(e.id)
            self.store.remove_examples([e.id])
            self.undo_list = [(old, now) for old, now in self.undo_list if set(old) != {e.id}]
            self.now = None
            if e.id in self.model.ids:
                self.model.reset([i for i in self.model.ids if i != e.id])

    def flush(self) -> None:
        if self._save.isActive():
            self._save.stop()
            if (e := self.item) and e.text.strip():
                self.store.save_example(e)

    def _aim(self, e: TrainingExample, slot: int | None) -> TrainingExample:
        return e.model_copy(update={"situation": e.situation.model_copy(update={"target_slot": slot})})

    def toggle_kind(self) -> None:
        if (e := self.item) is None:
            return
        coach = e.kind is CommentaryKind.CALL
        r = self._analysis(e.source_video)
        slot = (default_target(r, e.situation.t)[0] if r else e.situation.pov) if coach else None
        self._change(self._aim(e.model_copy(update={"kind": CommentaryKind.COACH if coach else CommentaryKind.CALL}), slot))

    def pick(self, slot: int) -> None:
        """이 선수에게 하는 코칭으로 정한다."""
        e = self.item
        if e and (e.kind is CommentaryKind.CALL or e.situation.target_slot != slot):
            self._change(self._aim(e.model_copy(update={"kind": CommentaryKind.COACH}), slot))

    def shift(self, seconds: float) -> None:
        if e := self.item:
            self._set_time(e.situation.t + seconds)

    def use_scene(self) -> None:
        if self.item:
            self._set_time(self.player.position)

    def _set_time(self, t: float) -> None:
        e = self.item
        r = self._analysis(e.source_video)
        if r is None:
            self.message.emit("분석 결과가 없어 상황 시각을 옮길 수 없습니다")
            return
        # 사용자가 고른 선수는 그대로 두고, 자동으로 정한 선수는 새 시각에 맞춘다
        chosen = e.situation.target_slot if e.situation.target_slot != default_target(r, e.situation.t)[0] else None
        self._change(situate(e, r, t, chosen))
        self._clip(self.player.playing)

    def toggle_whole(self) -> None:
        if self.item:
            self.whole = not self.whole
            self.whole_button.setChecked(self.whole)
            self._clip()

    def new_own(self) -> None:
        """지금 보는 장면에 직접 쓴다."""
        video = self.item.source_video if self.item else self.videos.currentData() or self.loaded
        v = self.titles.get(video or "")
        if v is None:
            self.message.emit("먼저 영상을 골라 주세요")
            return
        r = self._analysis(v.id)
        if r is None:
            self.notice.show_text("직접 쓰려면 이 영상을 먼저 분석해야 합니다.", "분석하러 가기", lambda: self.go.emit("영상", v.id))
            return
        self._settle()
        self.player.pause()
        e = write_own(v, r, self.player.position)
        self._remember([e.id])
        self.model.items[e.id] = e
        row = self.row + 1
        self.model.reset([*self.model.ids[:row], e.id, *self.model.ids[row:]])
        self.notice.hide()
        self._show_blank()
        self.now, self.typing, self.whole = e.id, True, True
        self.panel.setEnabled(True)
        self.situation.setEnabled(True)
        self.list.setCurrentIndex(self.model.index(row))
        self.editor.load("")
        self._show()
        self._show_issues()
        self._clip(False)
        self.editor.setFocus()

    # ------------------------------------------------------------ 상황 새로 붙이기

    def reattach(self, video: str) -> None:
        r = self._analysis(video)
        if r is None or self.task:
            return
        self._tidy()
        m, items = self.made[video], self.model.items.values()
        old = [e for e in items if e.source_video == video and e.approval.status is ReviewStatus.PENDING]

        def fn(progress: Progress, cancel: threading.Event) -> list[tuple[TrainingExample, bool]]:
            out = []
            for n, e in enumerate(old):
                if cancel.is_set():
                    raise Cancelled()
                progress(n / len(old), "")
                out.append((situate(e, r, e.situation.t, e.situation.target_slot), untouched(e, m)))
            return out

        def done(rows: list[tuple[TrainingExample, bool]]) -> None:
            before = {e.id: e for e in old}
            # 그사이 사용자가 결정하거나 고친 문장은 건드리지 않는다
            rows = [(e, same) for e, same in rows if self.model.items.get(e.id) is before[e.id]]
            for e, same in rows:
                self.model.items[e.id] = e
                if same:
                    m.items[e.id] = m.items[e.id].model_copy(update={"hash": e.content_hash()})
            m.analyzed_at = r.created_at
            self.store.save_examples([e for e, _ in rows])
            save_made(self.store, m)
            self.undo_list.clear()
            self.notice.hide()
            self.message.emit(f"{len(rows)}건에 새 상황을 붙였습니다")
            self.refill()

        self.notice.show_text("새 상황을 붙이는 중입니다")
        t = self.task = Task(fn, self)
        t.done.connect(done)
        t.failed.connect(lambda s: self.notice.show_text(s))
        t.finished.connect(lambda: setattr(self, "task", None))
        t.start()

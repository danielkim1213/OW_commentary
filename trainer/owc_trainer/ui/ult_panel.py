"""궁극기 % 라벨 검수. 같은 값으로 읽은 칸을 한 화면에 모아 보고, 틀린 것만 고친 뒤 나머지를 한 번에 승인한다."""

from __future__ import annotations

from collections import Counter
from datetime import date

from owc_core.schema import ReviewStatus, slot_label
from owc_core.ui import theme
from owc_core.ui.player import format_time
from owc_core.ui.tasks import Task
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter
from PySide6.QtWidgets import QLabel, QListWidget, QListWidgetItem, QSizePolicy, QWidget

from .. import collect, labels, parts
from ..labels import Reading, UltLabel, unpack
from ..store import Store
from .common import CountRow, Elided, Line, Segment, ask, button, column, emphasize, label, panel, row, say, section, soft_list, thin_bar
from .crop_grid import Cell, CropGrid
from .look import SPACE
from .video_detail import pixmap

READY, ACTIVE, UNREADABLE = ("ready", None), ("active", None), ("unreadable", None)
ODD, FEW = "odd", "few"
SMALL = 4
"""이보다 적게 나온 값은 한 화면에 모아 보여준다. 한두 장마다 Enter를 누르게 하지 않으려는 것이다."""
KEYS = {"r": READY, "ㄱ": READY, "a": ACTIVE, "ㅁ": ACTIVE, "x": UNREADABLE, "ㅌ": UNREADABLE}
"""한글 자판으로 두고 눌러도 되게 한다."""
UNDO = 50
METRICS = (
    ("ult_accuracy", "승인한 그림 맞음"), ("ult_wrong", "승인한 그림 틀림"), ("ult_unknown", "승인한 그림 모름"),
    ("ult_synthetic", "그린 그림 맞음"), ("ult_synthetic_wrong", "그린 그림 틀림"),
)


def name_of(r: Reading | str | None) -> str:
    if r is None:
        return "값 모름"
    if isinstance(r, str):
        return {ODD: "다시 확인", FEW: "조금 나온 값"}[r]
    return {"ready": "준비 완료", "active": "쓰는 중", "unreadable": "읽을 수 없음"}.get(r[0]) or f"{r[1]}%"


class Coverage(QWidget):
    """0~99가 몇 장씩 승인됐는지. 색이 없는 칸이 아직 모자란 값이다."""

    ENOUGH = 5

    def __init__(self) -> None:
        super().__init__()
        self.count: Counter = Counter()
        self.setMinimumHeight(118)
        self.setMaximumHeight(168)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setMouseTracking(True)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(230, 168)

    def show_count(self, count: Counter) -> None:
        self.count = count
        self.update()

    def _cell(self) -> tuple[float, float]:
        return self.width() / 10, self.height() / 10

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(theme.font(10))
        w, h = self._cell()
        for v in range(100):
            n = self.count["number", v]
            c = QColor(theme.GOOD)
            c.setAlphaF((0.6 if theme.DARK else 0.42) * min(n / self.ENOUGH, 1))
            x, y = v % 10 * w, v // 10 * h
            box = QRectF(x + 1, y + 1, w - 2, h - 2)
            p.setPen(Qt.PenStyle.NoPen)
            for color in (QColor(theme.RAISED), c):
                p.setBrush(color)
                p.drawRoundedRect(box, 3, 3)
            p.setPen(QColor(theme.TEXT if n else theme.MUTED))
            p.drawText(box, int(Qt.AlignmentFlag.AlignCenter), str(v))

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        w, h = self._cell()
        v = min(int(e.position().y() / h), 9) * 10 + min(int(e.position().x() / w), 9)
        self.setToolTip(f"{v}%: {self.count['number', v]}장 승인")


class UltPanel(QWidget):
    message = Signal(str)

    def __init__(self, store: Store):
        super().__init__()
        self.store = store
        self.guesser = collect.Guesser(store)
        self.items: dict[str, UltLabel] = {}
        self.odd: list[str] = []
        self.done_view = False
        self.keys: list[Reading | str | None] = []
        """왼쪽 목록의 묶음. None은 값을 모르는 묶음."""
        self.key: Reading | str | None = None
        self.order: list[str] = []
        """지금 묶음의 라벨 id."""
        self.page = 0
        self.fixed: set[str] = set()
        """지금 화면에서 방금 손댄 것. 나머지를 승인할 때까지 자리를 지킨다."""
        self.typed = ""
        self.later: set[str] = set()
        """이번에는 넘어간 것."""
        self._touched: set[str] = set()
        """라벨을 다시 읽는 동안 고친 것. 읽어 온 옛 내용으로 덮지 않는다."""
        self._images: dict[str, bytes] = {}
        self._undo: list[list[UltLabel]] = []
        self._line = Line(self, latest=True)
        self._line.failed.connect(lambda _: self.message.emit("라벨을 읽지 못했습니다. 다른 화면에 갔다가 다시 와 보세요"))
        self._training: Task | None = None

        tabs = Segment("검수할 것", "승인한 것", stretch=True)
        self.todo_tab, self.done_tab = tabs.buttons
        tabs.picked.connect(lambda i: self._view(bool(i)))
        self.groups = soft_list(QListWidget())
        self.groups.setItemDelegate(CountRow(self.groups))
        self.groups.setMouseTracking(True)
        self.groups.setAccessibleName("값 묶음")
        self.groups.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.groups.currentRowChanged.connect(lambda i: i >= 0 and self._open(self.keys[i]))
        side = QWidget()
        side.setFixedWidth(204)
        side.setLayout(column(tabs, self.groups))

        self.head = label("", "lead")
        self.hint = label("", "muted", wrap=True)
        self.grid = CropGrid(102, 78, self._key)
        self.grid.moved.connect(self._show_current)
        self.grid.resized.connect(self._draw)
        self.info = Elided(role="small")
        self.approve_button = button("", self.approve_page, "primary", key="Enter", keep_focus=True)
        self.undo_button = button("되돌리기", self.undo, "ghost", key="Ctrl+Z", keep_focus=True)
        self.undo_button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.prev = button("앞", lambda: self._turn(-1), tip="Page Up", icon="chevron-left", keep_focus=True)
        self.next = button("뒤", lambda: self._turn(1), tip="Page Down", icon="chevron-right", keep_focus=True)
        self.marks = [
            button("준비 완료", lambda: self._mark(READY), tip="체크 표시가 보일 때", key="R", keep_focus=True),
            button("쓰는 중", lambda: self._mark(ACTIVE), tip="해골이나 용 같은 궁극기 그림이 보일 때", key="A", keep_focus=True),
            button("읽을 수 없음", lambda: self._mark(UNREADABLE), tip="빈칸이거나 번쩍임에 가려 숫자가 안 보일 때", key="X", keep_focus=True),
            button("버리기", self._reject, "danger", tip="틀이 어긋나 엉뚱한 곳이 찍힌 그림", key="Del", keep_focus=True),
        ]
        middle = QWidget()
        middle.setLayout(column(
            column(self.head, self.hint, spacing=2), self.grid, row(*self.marks, 1),
            row(self.prev, self.next, self.undo_button, self.info, self.approve_button), spacing=10,
        ))
        middle.layout().setStretchFactor(self.grid, 1)

        self.today = label("", "lead")
        self.total = label("", "small", wrap=True)
        self.coverage = Coverage()
        self.reader = label("", "small", wrap=True)
        self.train_button = button("", self.train, icon="graduation-cap")
        self.stop_button = button("취소", lambda: self._training and self._training.cancel())
        self.bar = thin_bar()
        self.train_text = label("", "muted", wrap=True)
        self.scores = QLabel(textFormat=Qt.TextFormat.RichText)
        self.drop_button = button("새 인식기 버리기", self._drop_reader, "danger")
        for w in (self.stop_button, self.bar, self.train_text, self.drop_button):
            w.hide()
        theme.watch.changed.connect(self._show_scores)
        self._scores: tuple[list[str], list[tuple[str, list[str]]]] = [], []
        count = panel(column(self.today, self.total, spacing=2), self.coverage)
        reader = panel(
            section("인식기", "cpu"), self.reader, self.scores, self.train_text, self.bar, row(self.train_button, self.stop_button, 1), self.drop_button,
        )
        right = QWidget()
        right.setLayout(column(count, reader, 1, spacing=10))
        right.setFixedWidth(262)
        self.setLayout(row(side, middle, right, spacing=SPACE))
        self.layout().setStretchFactor(middle, 1)

    # ------------------------------------------------------------ 불러오기

    def enter(self) -> None:
        self._show_reader()
        self.load()

    def load(self) -> None:
        """라벨을 다시 읽고, 인식기가 바뀌었으면 검수 전인 것을 새로 읽힌다."""
        self._touched.clear()

        def work():
            released = labels.release_changed(self.store, UltLabel)
            items = labels.load(self.store, UltLabel)
            self.guesser.update(items)
            items = labels.load(self.store, UltLabel)
            unknown = [x for x in items if _group(x) is None and x.status is ReviewStatus.PENDING]
            return items, self.guesser.odd(items), [x.id for x in self.guesser.leaders(unknown)], released

        self._line.add(work, self._loaded)

    def _loaded(self, got) -> None:
        items, self.odd, leaders, released = got
        items = [self.items[x.id] if x.id in self._touched else x for x in items]
        rank = {id: i for i, id in enumerate(leaders)}
        self.items = {x.id: x for x in sorted(items, key=lambda x: (rank.get(x.id, 0), x.conf, x.id))}
        if released:
            self.message.emit(f"승인한 뒤에 내용이 바뀐 라벨 {released}개의 승인을 풀었습니다")
        self._list()

    # ------------------------------------------------------------ 묶음 목록

    def _members(self) -> dict[Reading | str | None, list[str]]:
        out: dict = {}
        if self.done_view:
            if self.odd:
                out[ODD] = [i for i in self.odd if self.items[i].status is ReviewStatus.APPROVED]
            for x in self.items.values():
                if x.status is ReviewStatus.APPROVED:
                    out.setdefault(x.reading, []).append(x.id)
            return {k: out[k] for k in sorted(out, key=lambda k: (k != ODD, k == ODD or k[0], k == ODD or k[1] or 0)) if out[k]}
        for x in self.items.values():
            if x.status is ReviewStatus.PENDING and x.id not in self.later:
                out.setdefault(_group(x), []).append(x.id)
        small = [k for k, ids in out.items() if k is not None and len(ids) < SMALL]
        if len(small) > 1:
            out[FEW] = [i for k in sorted(small, key=lambda k: (k[0], k[1] or 0)) for i in out.pop(k)]
        ok = Counter(x.reading for x in self.items.values() if x.status is ReviewStatus.APPROVED)
        # 확신이 낮고 승인한 것이 적은 값부터. 위에서부터 Enter만 눌러 가면 된다
        need = lambda k: 9 if k is None else 1 / (1 + ok[k]) + 1 - sum(self.items[i].conf for i in out[k]) / len(out[k])  # noqa: E731
        return dict(sorted(out.items(), key=lambda kv: -need(kv[0])))

    def _list(self) -> None:
        members = self._members()
        if self.later and not members and not self.done_view:
            self.later.clear()  # 넘어갔던 것만 남았으면 다시 보여준다
            members = self._members()
        self.groups.blockSignals(True)
        self.groups.clear()
        for k, ids in members.items():
            it = QListWidgetItem(name_of(k))
            it.setData(Qt.ItemDataRole.UserRole, len(ids))
            it.setData(Qt.ItemDataRole.AccessibleTextRole, f"{name_of(k)} {len(ids)}장")
            self.groups.addItem(it)
        self.keys = list(members)
        odd = sum(self.items[i].status is ReviewStatus.APPROVED for i in self.odd)
        self.done_tab.setText(f"승인한 것 ({odd})" if odd else "승인한 것")
        self.done_tab.setToolTip(f"닮은 그림들과 값이 다른 라벨이 {odd}장 있습니다" if odd else "")
        at = self.keys.index(self.key) if self.key in members else 0
        self.groups.setCurrentRow(at if members else -1)
        self.groups.blockSignals(False)
        self._count()
        self._open(self.keys[at] if members else None, members)

    def _open(self, key, members=None) -> None:
        self.key, self.page, self.typed = key, 0, ""
        self.fixed.clear()
        self.order = (members or self._members()).get(key, [])
        self._draw()

    def _view(self, done: bool) -> None:
        self.done_view, self.key = done, None
        self._list()
        self.grid.setFocus()

    # ------------------------------------------------------------ 그리기

    def shown(self) -> list[str]:
        n = self.grid.capacity
        return self.order[self.page * n : (self.page + 1) * n]

    def _image(self, id: str) -> bytes:
        if id not in self._images:
            if len(self._images) > 600:
                self._images.clear()
            self._images[id] = self.store.docs.blob(UltLabel.KIND, id)
        return self._images[id]

    def _draw(self, at: int | None = None) -> None:
        cells = []
        for id in self.shown():
            x = self.items[id]
            now = x.reading or (x.guess if self.key is not None else None)
            text, color, faded = name_of(now) if now else "?", "TEXT" if self.key == FEW else "MUTED", False
            if id in self.fixed:
                text, color, faded = {
                    ReviewStatus.REJECTED: ("버림", "BAD", True), ReviewStatus.PENDING: ("검수 전으로", "WARN", True),
                }.get(x.status, (name_of(x.reading), "ACCENT", False))
            cells.append(Cell(id, pixmap(unpack(self._image(id))), text, color, faded))
        self.grid.empty = "검수할 그림이 없습니다. 오른쪽 위의 단추를 눌러 분석한 영상에서 가져오세요." if not self.done_view else "아직 승인한 그림이 없습니다."
        self.grid.show_cells(cells, self.grid.at if at is None else at)
        self._explain()

    def _explain(self) -> None:
        n, shown = len(self.order), len(self.grid.cells)
        rest = sum(c.id not in self.fixed for c in self.grid.cells)
        some = f" 가운데 {shown}장" if shown < n else ""
        if not n:
            self.head.setText("모두 검수했습니다" if self.items and not self.done_view else "")
            hint, act = "", ""
        elif self.key == ODD:
            self.head.setText(f"닮은 그림들과 값이 다른 라벨 {n}장{some}")
            hint, act = "잘못 넣은 값이면 바른 숫자를 넣고, 맞으면 그대로 두세요.", f"그대로 맞음 {rest}장"
        elif self.done_view:
            self.head.setText(f"{name_of(self.key)}로 승인한 그림 {n}장{some}")
            hint, act = "틀린 것을 짚고 바른 숫자를 누르세요. Backspace는 승인을 풉니다.", ""
        elif self.key is None:
            self.head.setText(f"값을 모르는 그림 {n}장{some}")
            hint, act = "보이는 숫자를 누르세요. 한 자리 숫자는 누른 뒤 Enter. 닮은 그림에는 값이 따라 붙습니다.", "다음 그림" if rest else "계속"
        elif self.key == FEW:
            self.head.setText(f"값마다 몇 장씩만 나온 그림 {n}장{some}")
            hint, act = "그림과 아래 숫자가 다르면 짚고 바른 숫자를 누르세요. 나머지는 적힌 값으로 승인합니다.", f"나머지 {rest}장 승인" if rest else "계속"
        else:
            self.head.setText(f"{name_of(self.key)}로 읽은 그림 {n}장{some}")
            hint, act = "다른 값이 섞여 있으면 짚고 바른 숫자를 누르세요. 나머지는 한 번에 승인합니다.", f"나머지 {rest}장 승인" if rest else "계속"
        say(self.hint, hint, "muted")
        self.approve_button.setText(act)
        self.approve_button.setVisible(bool(act))
        self.undo_button.setEnabled(bool(self._undo))
        for b in self.marks:
            b.setEnabled(bool(shown))
        for b in (self.prev, self.next):
            b.setVisible(self.done_view and n > self.grid.capacity)

    def _show_current(self) -> None:
        c = self.grid.current()
        x = self.items.get(c.id) if c else None
        if x is None:
            self.info.setText("")
            return
        v = self.store.video(x.video)
        name = v.title if v else "목록에서 뺀 영상"
        sure = f" · 확신 {x.conf:.0%}" if x.guess and x.status is ReviewStatus.PENDING else ""
        self.info.setText(f"입력 중: {self.typed}" if self.typed else f"{name[:18]} {format_time(x.t)} {slot_label(x.slot)}{sure}")

    def _count(self) -> None:
        ok = [x for x in self.items.values() if x.status is ReviewStatus.APPROVED]
        day = date.today().isoformat()
        now = sum((x.approval.decided_at or "").startswith(day) for x in ok)
        left = sum(x.status is ReviewStatus.PENDING for x in self.items.values())
        self.today.setText(f"오늘 {now:,}장 승인")
        count = Counter(x.reading for x in ok)
        self.total.setText(f"모두 {len(ok):,}장 · 남은 것 {left:,}장\n준비 완료 {count[READY]} · 쓰는 중 {count[ACTIVE]} · 읽을 수 없음 {count[UNREADABLE]}")
        self.coverage.show_count(count)
        self.train_button.setText(f"인식기 학습 (라벨 {len(ok):,}장)" if ok else "첫 인식기 만들기")

    # ------------------------------------------------------------ 고치기

    def _key(self, e: QKeyEvent) -> bool:
        K, t = Qt.Key, e.text().lower()
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if e.key() == K.Key_Z:
                self.undo()
                return True
            return False
        if t.isdigit() and t.isascii():
            self.typed += t
            if len(self.typed) == 2:
                self._mark(("number", int(self.typed)))
            else:
                self._show_current()
        elif t in KEYS:
            self._mark(KEYS[t])
        elif e.key() in (K.Key_Return, K.Key_Enter):
            if e.isAutoRepeat():  # 누르고 있는 동안 보지도 않은 화면이 줄줄이 승인되면 안 된다
                return True
            if self.typed:
                self._mark(("number", int(self.typed)))
            else:
                self.approve_page()
        elif e.key() == K.Key_Delete:
            self._reject()
        elif e.key() == K.Key_Backspace:
            if self.typed:
                self.typed = ""
                self._show_current()
            else:
                self._reopen()
        elif e.key() in (K.Key_PageUp, K.Key_PageDown):
            self._turn(1 if e.key() == K.Key_PageDown else -1)
        else:
            return False
        return True

    def _change(self, new: list[UltLabel]) -> None:
        """저장하고, 되돌릴 수 있게 바꾸기 전의 것을 남긴다."""
        self._undo = [*self._undo[1 - UNDO :], [self.items[x.id] for x in new]]
        self._put(new)

    def _put(self, new: list[UltLabel]) -> None:
        labels.save(self.store, new)
        self.items |= {x.id: x for x in new}
        self._touched |= {x.id for x in new}
        self._count()

    def _mark(self, r: Reading) -> None:
        c = self.grid.current()
        self.typed = ""
        if c is None:
            return
        self._change([self.items[c.id].approve(self._image(c.id), r)])
        self.fixed.add(c.id)
        self._draw(min(self.grid.at + 1, len(self.grid.cells) - 1))

    def _reject(self) -> None:
        self._withdraw(ReviewStatus.REJECTED)

    def _reopen(self) -> None:
        self._withdraw(ReviewStatus.PENDING)

    def _withdraw(self, s: ReviewStatus) -> None:
        c = self.grid.current()
        self.typed = ""
        if c is None:
            return
        self._change([self.items[c.id].reopen(s)])
        self.fixed.add(c.id) if s is ReviewStatus.REJECTED or self.done_view else self.fixed.discard(c.id)
        self._draw(min(self.grid.at + 1, len(self.grid.cells) - 1))

    def approve_page(self) -> None:
        """화면에 보이는 것 가운데 손대지 않은 것을 묶음의 값으로 승인하고 다음으로 넘어간다."""
        if not self.grid.cells:
            return
        rest = [c.id for c in self.grid.cells if c.id not in self.fixed]
        if self.key == ODD:
            self._change([self.items[i].approve(self._image(i), self.items[i].reading, collect.CONFIRMED) for i in rest])
            self.odd = [i for i in self.odd if i not in {c.id for c in self.grid.cells}]
        elif self.done_view:
            return
        elif self.key is None:
            self.later |= set(rest)
            if self.guesser.reader()[1] is None and len(rest) < len(self.grid.cells):
                self.key = None
                self.load()  # 방금 넣은 값과 닮은 그림에 값을 붙인다
                return
        elif rest:
            self._change([self.items[i].approve(self._image(i), self.items[i].guess) for i in rest])
            self.message.emit(f"{name_of(self.key)} {len(rest)}장을 승인했습니다. Ctrl+Z로 되돌릴 수 있습니다")
        self._list()
        self.grid.go(0)

    def undo(self) -> None:
        if not self._undo:
            self.message.emit("되돌릴 것이 없습니다")
            return
        old = self._undo.pop()
        self._put(old)
        self.fixed -= {x.id for x in old}
        first = old[0].id
        if first not in self.shown() or len(old) > 1:
            self.done_view = old[0].status is ReviewStatus.APPROVED
            (self.done_tab if self.done_view else self.todo_tab).setChecked(True)
            self.key = next((k for k, ids in self._members().items() if first in ids and k != ODD), None)
            self._list()
            self.page = self.order.index(first) // self.grid.capacity if first in self.order else 0
        shown = self.shown()
        self._draw(shown.index(first) if first in shown else 0)
        self.message.emit(f"{len(old)}장을 되돌렸습니다")

    def _turn(self, d: int) -> None:
        if self.done_view:
            last = max((len(self.order) - 1) // self.grid.capacity, 0)
            self.page = min(max(self.page + d, 0), last)
            self.fixed.clear()
            self._draw(0)
        else:
            self.groups.setCurrentRow(min(max(self.groups.currentRow() + d, 0), self.groups.count() - 1))

    # ------------------------------------------------------------ 인식기 학습

    @property
    def training(self) -> bool:
        return self._training is not None

    def train(self) -> None:
        if self._training is not None:
            return
        self._training = t = Task(lambda say_, cancel: labels.train(self.store, say_, cancel), self)
        t.progress.connect(self._trained_some)
        t.done.connect(self._trained)
        t.failed.connect(lambda why: say(self.train_text, f"학습하지 못했습니다. {why if _korean(why) else '다른 프로그램을 닫고 다시 해 보세요.'}", "bad"))
        t.cancelled.connect(lambda: say(self.train_text, "학습을 멈췄습니다. 쓰던 인식기는 그대로입니다", "muted"))
        t.finished.connect(self._train_over)
        self.train_button.setEnabled(False)
        self.drop_button.hide()
        self.stop_button.show()
        self.bar.setValue(0)
        self.bar.show()
        say(self.train_text, "학습을 준비하는 중", "muted")
        t.start()

    def _trained_some(self, x: float, text: str) -> None:
        self.bar.setValue(round(x * 1000))
        say(self.train_text, f"{text} {x:.0%}", "muted")

    def _trained(self, got: tuple[parts.Part, list[str]]) -> None:
        part, notes = got
        say(self.train_text, "\n".join(["새 인식기를 만들었습니다. 다음 분석부터 쓰입니다.", *notes]), "good")
        self._show_reader()
        self.drop_button.setVisible(len(parts.list_parts("ult_reader")) > 1)
        self.message.emit("궁극기 인식기 학습이 끝났습니다")
        self.load()

    def _train_over(self) -> None:
        self._training = None
        self.train_button.setEnabled(True)
        self.stop_button.hide()
        self.bar.hide()

    def _drop_reader(self) -> None:
        got = parts.list_parts("ult_reader")
        if len(got) < 2 or not ask(self, "새 인식기 버리기", "방금 만든 인식기를 지우고 바로 전 인식기를 다시 씁니다.\n승인한 라벨은 그대로 남습니다.", "버리기"):
            return
        self.guesser = collect.Guesser(self.store)  # 지울 파일을 붙잡고 있지 않게 한다
        parts.remove(got[0])
        self.drop_button.hide()
        say(self.train_text, "바로 전 인식기로 되돌렸습니다", "muted")
        self._show_reader()
        self.load()

    def _show_reader(self) -> None:
        """지금 인식기와 바로 전 인식기의 점수를 나란히 보여준다."""
        got = parts.list_parts("ult_reader")[:2]
        if not got:
            say(self.reader, "아직 인식기가 없습니다. 라벨이 없어도 그린 그림으로 첫 인식기를 만들 수 있고, 그러면 값을 직접 넣지 않아도 됩니다.", "small")
            self._scores = [], []
            self._show_scores()
            emphasize(self.train_button, "primary")
            return
        emphasize(self.train_button, "")
        day = got[0].created_at[5:16].replace("-", "월 ", 1).replace("T", "일 ")
        n = int(got[0].metrics.get("ult_samples", 0))
        say(self.reader, f"{day}에 만듦 · 라벨 {n:,}장", "small")
        cell = lambda p, k: f"{p.metrics[k]:.1%}" if k in p.metrics else "-"  # noqa: E731
        rows = [(name, [cell(p, k) for p in reversed(got)]) for k, name in METRICS if any(k in p.metrics for p in got)]
        self._scores = ["이전", "지금"][-len(got) :], rows
        self._show_scores()

    def _show_scores(self) -> None:
        """점수표. 글 속에 색이 들어 있어 라이트와 다크를 오가면 다시 만든다."""
        heads, rows = self._scores
        if not rows:
            self.scores.setText("")
            self.scores.setMinimumHeight(0)
            return
        td = "<td align='right' style='padding-left:10px'>"
        self.scores.setText(
            "<table width='100%'><tr><td></td>" + "".join(f"{td}<span style='color:{theme.MUTED}'>{h}</span></td>" for h in heads) + "</tr>"
            + "".join(f"<tr><td style='color:{theme.MUTED}'>{name}</td>" + "".join(f"{td}{c}</td>" for c in cs) + "</tr>" for name, cs in rows)
            + "</table>"
        )
        self.scores.setMinimumHeight(self.scores.sizeHint().height())  # 창이 낮으면 표 대신 위의 숫자판이 줄어든다

    def stop(self) -> None:
        self._line.stop()
        if self._training is not None:
            self._training.cancel()
            self._training.wait(120000)


def _group(x: UltLabel) -> Reading | None:
    """검수 전인 라벨이 들어갈 묶음."""
    return tuple(x.guess) if x.guess else None


def _korean(text: str) -> bool:
    return any("가" <= c <= "힣" for c in text)

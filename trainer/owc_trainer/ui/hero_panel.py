"""영웅 초상화 라벨 검수. 비슷한 초상화 묶음마다 한 번만 영웅을 고르면 된다."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from owc_core.heroes import ROLE_KO, HeroTable
from owc_core.hud.portrait import describe
from owc_core.schema import ReviewStatus
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QGridLayout, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QScrollArea, QWidget

from .. import collect, labels, parts
from ..labels import HeroLabel, unpack
from ..store import Store
from .common import CountRow, Line, Segment, button, column, emphasize, label, row, say, soft_list
from .crop_grid import GAP, Cell, CropGrid
from .look import SPACE
from .video_detail import pixmap

BUTTON_W = 104
CELL_W, CELL_H = 132, 92
ROWS = 3
UNDO = 50


class HeroPanel(QWidget):
    message = Signal(str)
    add_hero = Signal()
    """영웅 자료표에 새 영웅을 넣으러 가기."""

    def __init__(self, store: Store):
        super().__init__()
        self.store = store
        self.table: HeroTable = store.hero_table()
        self.items: dict[str, HeroLabel] = {}
        self.images: dict[str, bytes] = {}
        self.desc: dict[str, np.ndarray] = {}
        self.done_view = False
        self.keys: list[str] = []
        """왼쪽 목록에 늘어놓은 것. 검수할 것에서는 묶음 번호, 승인한 것에서는 영웅 id."""
        self.key: str | None = None
        self.skipped: set[str] = set()
        """묶음과 다른 그림이라 이번에 빼 둔 것."""
        self.guess: str | None = None
        self.dirty = False
        self._undo: list[list[HeroLabel]] = []
        self._line, self._save = Line(self, latest=True), Line(self, latest=True)
        self._line.failed.connect(lambda _: self.message.emit("초상화를 읽지 못했습니다. 다른 화면에 갔다가 다시 와 보세요"))
        self._save.failed.connect(lambda _: self.message.emit("영웅 기준 그림을 저장하지 못했습니다. 디스크에 빈 공간이 있는지 확인해 주세요"))

        tabs = Segment("검수할 것", "승인한 것", stretch=True)
        self.todo_tab, self.done_tab = tabs.buttons
        tabs.picked.connect(lambda i: self._view(bool(i)))
        self.list = soft_list(QListWidget())
        self.list.setItemDelegate(CountRow(self.list, 48))
        self.list.setMouseTracking(True)
        self.list.setAccessibleName("초상화 묶음")
        self.list.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.list.currentRowChanged.connect(lambda i: i >= 0 and self._open(self.keys[i]))
        self.state = label("", "small", wrap=True)
        side = QWidget()
        side.setFixedWidth(204)
        side.setLayout(column(tabs, self.list, self.state))

        self.head = label("", "lead")
        self.hint = label("", "muted", wrap=True)
        self.grid = CropGrid(CELL_W, CELL_H, self._grid_key, 0)
        self.grid.resized.connect(self._draw)
        self.search = QLineEdit(placeholderText="영웅 이름을 쓰고 Enter")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        self.search.returnPressed.connect(self._enter_key)
        self.not_hero = button("초상화가 아님", self.reject, "danger", tip="효과에 가렸거나 다른 그림이 찍힌 묶음을 버립니다")
        self.undo_button = button("되돌리기", self.undo, "ghost", icon="undo-2")
        self.skip_button = button("짚은 그림 빼기", self._skip, tip="묶음에 다른 영웅이 섞였을 때 그 그림만 뺍니다", key="Del")
        self.heroes = QWidget()
        self.place = QGridLayout(self.heroes)
        self.place.setContentsMargins(0, 0, 0, 0)
        self.place.setSpacing(4)
        self.buttons: dict[str, QPushButton] = {}
        self.scroll = QScrollArea(widgetResizable=True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setWidget(self.heroes)
        middle = QWidget()
        middle.setLayout(column(
            column(self.head, self.hint, spacing=2), self.grid, row(self.skip_button, self.not_hero, 1, self.undo_button),
            row(self.search, button("새 영웅 추가…", self.add_hero.emit, icon="plus")), self.scroll, spacing=10,
        ))
        middle.layout().setStretchFactor(self.scroll, 1)
        self.setLayout(row(side, middle, spacing=SPACE))
        self.layout().setStretchFactor(middle, 1)

    # ------------------------------------------------------------ 불러오기

    def enter(self) -> None:
        self.table = self.store.hero_table()
        self._buttons()
        self._show_saved()
        self._touched: set[str] = set()

        def work():
            released = labels.release_changed(self.store, HeroLabel)
            items = labels.load(self.store, HeroLabel)
            images = {x.id: self.images.get(x.id) or self.store.docs.blob(HeroLabel.KIND, x.id) for x in items}
            return items, images, {id: self.desc[id] if id in self.desc else describe(unpack(b)) for id, b in images.items()}, released

        self._line.add(work, self._loaded)

    def _loaded(self, got) -> None:
        items, self.images, self.desc, released = got
        # 읽는 동안 고친 것은 옛 내용으로 덮지 않는다
        self.items = {x.id: self.items[x.id] if x.id in self._touched else x for x in items}
        if released:
            self.dirty = True
            self.message.emit(f"승인한 뒤에 내용이 바뀐 초상화 {released}장의 승인을 풀었습니다")
        self._list()

    def _show_saved(self) -> None:
        p = next(iter(parts.list_parts("hero_refs")), None)
        wait = "\n바뀐 내용은 이 화면을 떠날 때 반영됩니다." if self.dirty else ""
        say(self.state, (f"인식기가 아는 영웅 {int(p.metrics.get('hero_count', 0))}명" if p else "인식기가 아는 영웅이 아직 없습니다.") + wait, "small")

    # ------------------------------------------------------------ 목록

    def _members(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for x in self.items.values():
            if self.done_view and x.status is ReviewStatus.APPROVED:
                out[x.hero].append(x.id)
            elif not self.done_view and x.status is ReviewStatus.PENDING:
                out[x.group].append(x.id)
        order = (lambda k: self.table.name(k)) if self.done_view else (lambda k: (-len(out[k]), k))
        return {k: out[k] for k in sorted(out, key=order)}

    def _list(self) -> None:
        self.members = self._members()
        self.keys = list(self.members)
        self.list.blockSignals(True)
        self.list.clear()
        for k, ids in self.members.items():
            it = QListWidgetItem(self.table.name(k) if self.done_view else "")
            it.setData(Qt.ItemDataRole.DecorationRole, pixmap(unpack(self.images[ids[0]])))
            it.setData(Qt.ItemDataRole.UserRole, f"{len(ids)}장")
            it.setData(Qt.ItemDataRole.AccessibleTextRole, f"{it.text() or '묶음'} {len(ids)}장")
            self.list.addItem(it)
        at = self.keys.index(self.key) if self.key in self.members else 0
        self.list.setCurrentRow(at if self.keys else -1)
        self.list.blockSignals(False)
        self._open(self.keys[at] if self.keys else None)

    def _open(self, key: str | None) -> None:
        self.key = key
        self.skipped.clear()
        self.guess = None
        if key is not None and not self.done_view:
            known = defaultdict(list)
            for x in self.items.values():
                if x.status is ReviewStatus.APPROVED:
                    known[x.hero].append(self.desc[x.id])
            if known:
                self.guess = collect.suggest(self.desc[self.members[key][0]], [(h, np.stack(d)) for h, d in known.items()])
        self.search.clear()
        self._draw()
        self._filter()

    def _view(self, done: bool) -> None:
        self.done_view, self.key = done, None
        self._list()

    def _draw(self) -> None:
        ids = self.members.get(self.key, []) if self.items else []
        self.grid.empty = "검수할 초상화가 없습니다. 오른쪽 위의 단추를 눌러 분석한 영상에서 가져오세요." if not self.done_view else "아직 승인한 초상화가 없습니다."
        rows = min(-(-len(ids) // self.grid.columns), ROWS) or 1
        self.grid.setFixedHeight(rows * (CELL_H + GAP) + 2)
        self.grid.show_cells([
            Cell(i, pixmap(unpack(self.images[i])), "뺌" if i in self.skipped else "", "BAD", i in self.skipped) for i in ids
        ], self.grid.at)
        n = len(self.keys)
        for w in (self.search, self.skip_button, self.not_hero, self.scroll):
            w.setEnabled(bool(ids))
        self.undo_button.setEnabled(bool(self._undo))
        if not ids:
            self.head.setText("모두 골랐습니다" if self.items and not self.done_view else "")
            say(self.hint, "", "muted")
        elif self.done_view:
            self.head.setText(f"{self.table.name(self.key)}로 승인한 초상화 {len(ids)}장")
            say(self.hint, "잘못 골랐으면 바른 영웅을 누르세요. 보이는 그림이 모두 바뀝니다. 한 장만 다르면 먼저 짚고 빼세요.", "muted")
        else:
            self.head.setText(f"이 영웅은 누구인가요? 묶음 {n}개 남음")
            hint = "아래에서 한 번만 고르면 묶음 전체에 붙습니다. 다른 영웅이 섞였으면 그 그림을 짚고 빼세요."
            if self.guess:
                hint = f"{self.table.name(self.guess)}와 닮았습니다. 맞으면 Enter만 누르세요."
            say(self.hint, hint, "muted")

    # ------------------------------------------------------------ 영웅 고르기

    def _buttons(self) -> None:
        for w in self.heroes.findChildren(QWidget):
            w.deleteLater()
        self.buttons = {}
        self._titles = {}
        for r, ko in ROLE_KO.items():
            self._titles[r] = label(ko, "muted")
            self._titles[r].setParent(self.heroes)
        for h in sorted(self.table.heroes, key=lambda h: h.ko):
            b = button(h.ko, lambda k=h.key: self.choose(k), tip=h.ko)
            b.setProperty("tight", True)
            b.setParent(self.heroes)
            self.buttons[h.key] = b
        self._filter()

    def _filter(self) -> None:
        """역할마다 줄을 바꿔 늘어놓는다. 쓴 이름과 맞는 영웅만 남긴다."""
        t = self.search.text().replace(" ", "").casefold()
        fits = lambda h: any(t in x.replace(" ", "").casefold() for x in (h.ko, h.key, *h.aliases))  # noqa: E731
        shown = {h.key for h in self.table.heroes if fits(h)}
        while self.place.count():
            self.place.takeAt(0)
        cols, line = max(self.scroll.viewport().width() // (BUTTON_W + 4), 4), 0
        for r in ROLE_KO:
            keys = [h.key for h in sorted(self.table.heroes, key=lambda h: h.ko) if h.role == r and h.key in shown]
            self._titles[r].setVisible(bool(keys))
            if not keys:
                continue
            self.place.addWidget(self._titles[r], line, 0, 1, cols)
            for i, k in enumerate(keys):
                self.place.addWidget(self.buttons[k], line + 1 + i // cols, i % cols)
            line += 2 + (len(keys) - 1) // cols
        for c in range(cols):
            self.place.setColumnStretch(c, 1)
        self.place.setRowStretch(line, 1)
        first = self._first()
        for k, b in self.buttons.items():
            b.setVisible(k in shown)
            if (k == first) != (b.property("role") == "primary"):
                emphasize(b, "primary" if k == first else "")

    def _first(self) -> str | None:
        """Enter를 누르면 고를 영웅."""
        t = self.search.text().replace(" ", "").casefold()
        if not t:
            return self.guess
        names = lambda h: [x.replace(" ", "").casefold() for x in (h.ko, h.key, *h.aliases)]  # noqa: E731
        hit = [h for h in sorted(self.table.heroes, key=lambda h: h.ko) if any(t in x for x in names(h))]
        return min(hit, key=lambda h: (t not in names(h), not any(x.startswith(t) for x in names(h)))).key if hit else None

    def _enter_key(self) -> None:
        if k := self._first():
            self.choose(k)

    def _grid_key(self, e: QKeyEvent) -> bool:
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._enter_key()
        elif e.key() == Qt.Key.Key_Delete:
            self._skip()
        elif e.key() == Qt.Key.Key_Z and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.undo()
        else:
            return False
        return True

    def _picked(self) -> list[HeroLabel]:
        """화면에 보이는 그림만. 보지 않은 그림이 함께 승인되면 안 된다."""
        return [self.items[c.id] for c in self.grid.cells if c.id not in self.skipped]

    def choose(self, hero: str) -> None:
        """묶음에 남은 그림을 모두 이 영웅으로 승인한다. 뺀 그림은 따로 한 묶음이 된다."""
        now = self._picked()
        if not now:
            return
        away = [self.items[i].model_copy(update={"group": i}) for i in self.skipped] if not self.done_view else []
        self._change([x.approve(self.images[x.id], hero) for x in now] + away)
        self.message.emit(f"{self.table.name(hero)} {len(now)}장을 승인했습니다")
        self._list()
        self.search.setFocus()

    def reject(self) -> None:
        if now := self._picked():
            self._change([x.reopen(ReviewStatus.REJECTED) for x in now])
            self.message.emit(f"초상화 {len(now)}장을 버렸습니다")
            self._list()

    def _skip(self) -> None:
        c = self.grid.current()
        if c is None:
            return
        if self.done_view:
            self._change([self.items[c.id].reopen().model_copy(update={"group": c.id})])
            self.message.emit("승인을 풀고 검수할 것으로 옮겼습니다")
            self._list()
            return
        self.skipped ^= {c.id}
        self._draw()

    def _change(self, new: list[HeroLabel]) -> None:
        self._undo = [*self._undo[1 - UNDO :], [self.items[x.id] for x in new]]
        self._put(new)

    def _put(self, new: list[HeroLabel]) -> None:
        labels.save(self.store, new)
        self.items |= {x.id: x for x in new}
        self._touched |= {x.id for x in new}
        self.dirty = True
        self._show_saved()

    def undo(self) -> None:
        if not self._undo:
            self.message.emit("되돌릴 것이 없습니다")
            return
        old = self._undo.pop()
        self._put(old)
        self.done_view = old[0].status is ReviewStatus.APPROVED
        (self.done_tab if self.done_view else self.todo_tab).setChecked(True)
        self.key = old[0].hero if self.done_view else old[0].group
        self._list()
        self.message.emit(f"{len(old)}장을 되돌렸습니다")

    # ------------------------------------------------------------ 인식기에 반영

    @property
    def saving(self) -> bool:
        return self._save.busy

    def reflect(self) -> None:
        """승인한 초상화로 기준 그림을 다시 만든다. 따로 누를 필요 없이 화면을 떠날 때 불린다."""
        if not self.dirty:
            return
        self.dirty = False

        def work():
            p = labels.save_refs(self.store)
            return p, labels.look_alikes(labels.hero_refs(self.store))

        def show(got) -> None:
            p, twins = got
            if twins:
                a, b = (self.table.name(x) for x in twins[0])
                self.message.emit(f"{a}와 {b}의 초상화가 거의 같습니다. '승인한 것'에서 잘못 고른 쪽을 고쳐 주세요")
            elif p:
                self.message.emit(f"영웅 {int(p.metrics['hero_count'])}명을 알아볼 수 있게 저장했습니다")
            self._show_saved()

        self._save.add(work, show)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        if self.buttons:
            self._filter()

    def stop(self) -> None:
        self.reflect()
        self._save.flush()
        self._line.stop()

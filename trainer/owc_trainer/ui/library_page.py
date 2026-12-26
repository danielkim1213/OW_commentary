"""영상 화면. 영상과 자막을 넣고, 화면 분석을 맡기고, 어디까지 했는지 한눈에 본다."""

from __future__ import annotations

from pathlib import Path

from owc_core.schema import SOURCE_KO
from owc_core.ui import icons, theme
from owc_core.ui.player import format_time
from owc_core.ui.tasks import Task
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QKeySequence, QPainter, QPainterPath, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QGridLayout, QHeaderView, QSplitter, QStackedWidget, QStyle, QStyledItemDelegate, QTableWidget,
    QTableWidgetItem, QWidget,
)

from .. import library
from ..store import Store, VideoItem
from .analyzer import Analyzer
from .common import COLOR_OF, Banner, Combo, Dialog, Elided, Line, ask, button, column, empty_state, label, left_text, panel, row, thin_bar
from .flow import Flow, FlowStrip
from .look import EDGE, SPACE
from .pages import Page, header
from .video_detail import VideoDetail

COLUMNS = ("영상", "화면 분석", "승인한 문장")
TITLE, STATE, DONE = range(3)
WIDTHS = (0, 124, 104)
TALL = 64
META, THUMB, TONE, SHARE = (Qt.ItemDataRole.UserRole + i for i in range(4))
"""한 칸에 함께 담아 두는 것: 작은 글, 작은 그림, 상태의 색 이름, 승인한 비율."""
SOFT = {"good": "GOOD_SOFT", "warn": "WARN_SOFT", "bad": "BAD_SOFT", "": "ACCENT_SOFT"}
NO_HUD = "영상에서 상단 HUD(10명 상태)를 찾지 못했습니다. '화면 틀 맞추기'에서 위치를 직접 알려 주세요."


class VideoRow(QStyledItemDelegate):
    """영상 한 줄. 작은 그림과 제목, 상태 표시, 승인한 문장의 비율을 직접 그린다."""

    def sizeHint(self, _o, _i) -> QSize:  # noqa: N802
        return QSize(100, TALL)

    def paint(self, p: QPainter, o, i) -> None:
        S, A = QStyle.StateFlag, Qt.AlignmentFlag
        r = QRectF(o.rect)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        on, hover = bool(o.state & S.State_Selected), self.parent().hover == i.row()
        if on or hover:
            p.fillRect(r, QColor(theme.SELECTED if on else theme.HOVER))
        p.fillRect(QRectF(r.left(), r.bottom() - 1, r.width(), 1), QColor(theme.LINE))
        text = i.data() or ""
        if i.column() == TITLE:
            pic = QRectF(r.left() + 12, r.top() + 9, 80, 45)
            self._picture(p, pic, i.data(THUMB))
            left, room = pic.right() + 12, r.right() - pic.right() - 20
            for y, s, f, color in ((13, text, theme.font(13, 500), theme.TEXT), (33, i.data(META), theme.font(12), theme.MUTED)):
                p.setFont(f)
                p.setPen(QColor(color))
                p.drawText(QRectF(left, r.top() + y, room, 18), int(A.AlignVCenter | A.AlignLeft),
                    QFontMetricsF(f).elidedText(s or "", Qt.TextElideMode.ElideRight, room))
        elif i.column() == STATE:
            tone, f = i.data(TONE) or "", theme.font(12, 500)
            w = QFontMetricsF(f).horizontalAdvance(text) + 18
            chip = QRectF(r.left() + 6, r.center().y() - 11, w, 22)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(getattr(theme, SOFT.get(tone, "RAISED"))))
            p.drawRoundedRect(chip, 11, 11)
            p.setFont(f)
            p.setPen(QColor(getattr(theme, COLOR_OF[tone] if tone else "ACCENT")))
            p.drawText(chip, int(A.AlignCenter), text)
        else:
            share = i.data(SHARE)
            p.setFont(theme.font(12))
            p.setPen(QColor(theme.FAINT if share is None else theme.TEXT))
            p.drawText(QRectF(r.left() + 8, r.top() + (0 if share is None else 13), r.width() - 16, r.height() if share is None else 20),
                int(A.AlignVCenter | A.AlignLeft), text)
            if share is not None:
                bar = QRectF(r.left() + 8, r.top() + 38, r.width() - 28, 4)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(theme.LINE))
                p.drawRoundedRect(bar, 2, 2)
                if share:
                    p.setBrush(QColor(theme.GOOD))
                    p.drawRoundedRect(QRectF(bar.left(), bar.top(), max(bar.width() * share, 4), 4), 2, 2)
        p.restore()

    @staticmethod
    def _picture(p: QPainter, at: QRectF, pic: QPixmap | None) -> None:
        shape = QPainterPath()
        shape.addRoundedRect(at, 5, 5)
        p.fillPath(shape, QColor(theme.RAISED))
        if pic is None or pic.isNull():
            icons.draw(p, "film", QRectF(at.center() - QPointF(9, 9), QSize(18, 18).toSizeF()), "FAINT")
            return
        k = max(at.width() / pic.width(), at.height() / pic.height())
        part = QRectF(0, 0, at.width() / k, at.height() / k)
        part.moveCenter(QRectF(pic.rect()).center())
        p.save()
        p.setClipPath(shape)
        p.drawPixmap(at, pic, part)
        p.restore()


class VideoTable(QTableWidget):
    def __init__(self) -> None:
        super().__init__(0, len(COLUMNS))
        self.hover = -1
        self.setHorizontalHeaderLabels(COLUMNS)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(TALL)
        self.setShowGrid(False)
        self.setMouseTracking(True)
        self.setItemDelegate(VideoRow(self))
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setTabKeyNavigation(False)
        self.setAccessibleName("영상 목록")
        head = self.horizontalHeader()
        head.setSectionResizeMode(TITLE, QHeaderView.ResizeMode.Stretch)
        head.setHighlightSections(False)
        head.setSectionsClickable(False)
        head.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for i, w in enumerate(WIDTHS[1:], 1):
            head.setSectionResizeMode(i, QHeaderView.ResizeMode.Fixed)
            self.setColumnWidth(i, w)

    def _point(self, row: int) -> None:
        if row != self.hover:
            self.hover = row
            self.viewport().update()

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        self._point(self.rowAt(int(e.position().y())))
        super().mouseMoveEvent(e)

    def leaveEvent(self, e) -> None:  # noqa: N802
        self._point(-1)
        super().leaveEvent(e)


class LoosePicker(Dialog):
    """이름만으로 짝을 못 찾은 자막을 어느 영상에 붙일지 묻는다."""

    def __init__(self, subs: list[Path], videos: list[VideoItem], first: str | None, parent: QWidget | None = None):
        super().__init__(parent, "자막 짝 고르기", 660)
        self.subs, self.picks = subs, []
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setHorizontalSpacing(14)
        for i, s in enumerate(subs):
            c = Combo()
            c.addItem("붙이지 않음", None)
            for v in videos:
                c.addItem(v.title, v.id)
            c.setCurrentIndex(max(c.findData(first), 0))
            c.setMinimumContentsLength(20)
            name = Elided(s.name, mode=Qt.TextElideMode.ElideMiddle)
            grid.addWidget(name, i, 0)
            grid.addWidget(c, i, 1)
            self.picks.append(c)
        self.fill(
            label("어느 영상의 자막인가요?", "lead"), label("이름이 비슷한 영상이 없거나 여럿이라 짝을 찾지 못했습니다.", "muted", wrap=True), grid,
            row(1, button("나중에", self.reject), button("붙이기", self.accept, "primary")),
        )

    def chosen(self) -> list[tuple[str, Path]]:
        return [(c.currentData(), s) for c, s in zip(self.picks, self.subs) if c.currentData()]


class LibraryPage(Page):
    KEYS = [("목록", [("↑ ↓", "영상 고르기"), ("Shift+↑↓", "여러 개 고르기"), ("Ctrl+A", "모두 고르기"), ("Del", "목록에서 빼기")])]

    def __init__(self, store: Store, parent: QWidget | None = None):
        super().__init__(store, parent)
        self.setAcceptDrops(True)
        self.items: list[VideoItem] = []
        self.counts: dict[str, tuple[int, int]] = {}
        self.missing: set[str] = set()
        self.setups: dict[str, library.Setup] = {}
        self.removed: list[list[VideoItem]] = []
        self._adding: Task | None = None
        self._facts, self._linking, self._draws = Line(self, latest=True), Line(self), Line(self)
        self.thumbs: dict[str, QPixmap | None] = {}
        """영상마다 작은 그림. 만드는 중이거나 만들 수 없으면 None."""
        self.queue = Analyzer(store, self)
        self.queue.changed.connect(self._queue_changed)
        self.queue.progressed.connect(self._progressed)
        self.queue.finished.connect(self._analyzed)

        self.summary = label("", "small")
        self.all = button("", self._analyze_rest, icon="scan")
        self.undo = button("방금 뺀 영상 되돌리기", self._undo_remove, "ghost", icon="undo-2")
        self.undo.hide()
        self.drop = Banner()
        self.steps = FlowStrip()
        self.steps.picked.connect(lambda name: self.go.emit(name, ""))
        self.table = VideoTable()
        self.table.itemSelectionChanged.connect(self._selected)

        self.work, self.pace = Elided(role="title"), label("", "small")
        self.bar = thin_bar()
        self.cancel_all = button("모두 취소", self.queue.cancel_all)
        cancel = button("취소", lambda: self.queue.now and self.queue.cancel(self.queue.now))
        lines = row(self.work, self.pace, cancel, self.cancel_all, spacing=12)
        lines.setStretch(0, 1)
        self.strip = panel(lines, self.bar, pad=11)
        self.strip.hide()

        self.detail = VideoDetail(store)
        self.detail.changed.connect(self.refresh)
        self.detail.analyze.connect(self._analyze_selected)
        self.detail.fit.connect(self._fit)
        self.detail.relink.connect(self._relink)
        self.detail.remove.connect(self._remove)
        self.detail.add_subtitle.connect(self._add_subtitle)
        self.detail.go.connect(self.go)
        self.detail.message.connect(self.message)

        empty = empty_state(
            "film", "영상을 여기에 끌어다 놓으세요",
            "자막 파일(srt, vtt, ass)도 함께 놓으면 이름이 맞는 영상에 붙습니다. 파일은 원래 자리에 그대로 둡니다.",
            button("영상 고르기…", self._pick, "primary", icon="folder-open"),
        )
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(SPACE)
        self.right = QWidget()
        self.right.setLayout(column(self.detail, self.detail.foot))
        split.addWidget(self.table)
        split.addWidget(self.right)
        self.table.setMinimumWidth(440)
        self.right.setMinimumWidth(390)
        split.setSizes([700, 480])
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        self.body = QStackedWidget()
        self.body.addWidget(empty)
        self.body.addWidget(split)
        top = header("영상", "영상을 넣고 화면을 분석합니다", self.summary, self.undo, self.all, button("영상 넣기…", self._pick, "primary", icon="plus"))
        self.setLayout(column(top, self.steps, self.drop, self.strip, self.body, spacing=SPACE))
        self.layout().setContentsMargins(EDGE, 14, EDGE, 16)
        self.layout().setStretchFactor(self.body, 1)
        QShortcut(QKeySequence.StandardKey.Delete, self.table, self._remove, context=Qt.ShortcutContext.WidgetShortcut)

    # ------------------------------------------------------------ 화면 규격

    def enter(self, video: str | None = None) -> None:
        self.refresh(video)
        self.detail.reload_result()

    def leave(self) -> bool:
        self.detail.flush()
        return True

    def busy(self) -> str | None:
        if self.queue.now:
            n = len(self.queue.waiting) + 1
            return f"영상 분석 ({n}개)" if n > 1 else f"영상 분석 {self.queue.done:.0%}"
        return "영상 넣기" if self._adding is not None else None

    def progress(self) -> float | None:
        return self.queue.done if self.queue.now else None

    def show_flow(self, flow: Flow) -> None:
        self.steps.show_flow(flow)

    def stop(self) -> None:
        self.queue.stop()
        if self._adding is not None:
            self._adding.cancel()
            self._adding.wait(60000)
        self._facts.stop()
        self._linking.stop()
        self._draws.stop()
        self.detail.stop()

    # ------------------------------------------------------------ 목록

    def refresh(self, select: str | None = None) -> None:
        """저장소에서 다시 읽어 그린다. 고른 줄은 그대로 둔다."""
        keep = {select} if select else {v.id for v in self.selected()}
        self.items = self.store.videos()
        self.setups = {s.video: s for s in self.store.docs.all(library.SETUP, library.Setup)}
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.items))
        self.table.clearSelection()
        for i, v in enumerate(self.items):
            for k in range(len(COLUMNS)):
                if self.table.item(i, k) is None:
                    self.table.setItem(i, k, QTableWidgetItem())
            item, meta = self.table.item(i, TITLE), " · ".join(x for x in (
                SOURCE_KO[v.kind], format_time(v.info.duration), f"{v.info.width}×{v.info.height}", f"시즌 {v.season}" if v.season else "") if x)
            item.setText(v.title)
            item.setData(META, meta)
            item.setData(THUMB, self.thumbs.get(v.id))
            item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, meta)
            item.setToolTip(f"{v.title}\n{v.path}")
            self._draw_done(i)
            self._draw_state(i)
            if v.id not in self.thumbs:
                self.thumbs[v.id] = None
                self._draws.add(lambda v=v: self._thumbnail(v), self._drawn)
        rows = [i for i, v in enumerate(self.items) if v.id in keep] or ([0] if self.items else [])
        model, sel = self.table.model(), self.table.selectionModel()
        for i in rows:
            sel.select(model.index(i, 0), sel.SelectionFlag.Select | sel.SelectionFlag.Rows)
        if rows:
            sel.setCurrentIndex(model.index(rows[0], 0), sel.SelectionFlag.NoUpdate)
        self.table.blockSignals(False)
        self.body.setCurrentIndex(1 if self.items else 0)
        self._summarize()
        self._show_detail()
        items = self.items
        self._facts.add(lambda: ({v.id for v in items if not v.path.is_file()}, library.count_examples(self.store)), self._got_facts)

    @staticmethod
    def _thumbnail(v: VideoItem) -> tuple[str, bytes | None]:
        try:
            return v.id, library.thumbnail(v)
        except Exception:  # noqa: BLE001 - 그림이 없어도 목록은 쓸 수 있다
            return v.id, None

    def _drawn(self, got: tuple[str, bytes | None]) -> None:
        id, data = got
        if data is None:
            return
        pic = QPixmap()
        pic.loadFromData(data)
        self.thumbs[id] = pic
        i = next((i for i, v in enumerate(self.items) if v.id == id), None)
        if i is not None:
            self.table.item(i, TITLE).setData(THUMB, pic)

    def _draw_done(self, i: int) -> None:
        n, ok = self.counts.get(self.items[i].id, (0, 0))
        item = self.table.item(i, DONE)
        item.setText(f"{ok:,} / {n:,}" if n else "–")
        item.setData(SHARE, ok / n if n else None)
        item.setToolTip(f"문장 {n:,}개 가운데 {ok:,}개 승인")

    def _got_facts(self, got: tuple[set[str], dict[str, tuple[int, int]]]) -> None:
        """파일이 있는지와 문장 수는 디스크를 많이 읽어 뒤에서 센다."""
        if got == (self.missing, self.counts):
            return
        self.missing, self.counts = got
        for i in range(len(self.items)):
            self._draw_done(i)
            self._draw_state(i)
        self._summarize()
        self._show_detail()

    def selected(self) -> list[VideoItem]:
        rows = sorted({x.row() for x in self.table.selectionModel().selectedRows()})
        return [self.items[i] for i in rows if i < len(self.items)]

    def state_of(self, v: VideoItem) -> tuple[str, str]:
        """(분석 상태, 색)"""
        if v.id == self.queue.now:
            return f"분석 중 {self.queue.done:.0%}", ""
        if v.id in self.queue.waiting:
            return "기다리는 중", ""
        if v.id in self.missing:
            return "파일 없음", "bad"
        if not library.can_analyze(v):
            return "해상도 낮음", "muted"
        if (s := self.setups.get(v.id)) and s.hud_missing:
            return "틀 맞춤 필요", "warn"
        if v.id in self.queue.failed:
            return "실패", "bad"
        return ("분석 끝", "good") if self.store.analysis_path(v.id).is_file() else ("분석 전", "muted")

    def _draw_state(self, i: int) -> None:
        text, role = self.state_of(self.items[i])
        item = self.table.item(i, STATE)
        item.setText(text)
        item.setData(TONE, role)
        item.setToolTip(self.queue.failed.get(self.items[i].id, ""))

    def _rest(self) -> list[str]:
        return [v.id for v in self.items if self.state_of(v)[0] == "분석 전"]

    def _summarize(self) -> None:
        rest = len(self._rest())
        done = sum(self.store.analysis_path(v.id).is_file() for v in self.items)
        self.all.setText(f"분석 안 한 영상 {rest}개 분석")
        self.all.setVisible(rest > 0)
        self.undo.setVisible(bool(self.removed))
        ok = sum(b for _, b in self.counts.values())
        self.summary.setText(f"영상 {len(self.items)}개 · 분석 {done}개 · 승인한 문장 {ok:,}개" if self.items else "")

    def _selected(self) -> None:
        self._show_detail()
        self.detail.reload_result()

    def _show_detail(self) -> None:
        picked = self.selected()
        self.right.setVisible(bool(picked))
        if not picked:
            return
        seasons = list(dict.fromkeys(filter(None, [self.store.setting("season"), *(v.season for v in self.items)])))
        self.detail.show_videos(picked, seasons, picked[0].id in self.missing)
        if len(picked) == 1:
            self._show_analysis_state(picked[0])

    def _show_analysis_state(self, v: VideoItem) -> None:
        text, role = self.state_of(v)
        done = self.store.analysis_path(v.id).is_file()
        why = {
            "틀 맞춤 필요": NO_HUD,
            "실패": self.queue.failed.get(v.id, ""),
            "해상도 낮음": f"화면이 작아({v.info.width}×{v.info.height}) 10명의 상태를 읽을 수 없습니다. 받아쓰기에는 쓸 수 있습니다.",
            "분석 전": "10명의 영웅, 궁극기, 체력과 시점을 읽습니다.",
            "파일 없음": "영상 파일을 다시 이은 뒤에 분석할 수 있습니다.",
        }.get(text, text)
        busy = v.id == self.queue.now or v.id in self.queue.waiting
        self.detail.show_state(why, role, done, not busy and v.id not in self.missing and library.can_analyze(v))

    # ------------------------------------------------------------ 넣기

    def dragEnterEvent(self, e) -> None:  # noqa: N802
        if any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:  # noqa: N802
        e.acceptProposedAction()
        self.add([Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()])

    def _pick(self) -> None:
        ext = " ".join(f"*{x}" for x in sorted(library.VIDEO_EXT | library.SUBTITLE_EXT))
        names, _ = QFileDialog.getOpenFileNames(self, "영상과 자막 고르기", self.store.setting("folder", ""), f"영상과 자막 ({ext})")
        if names:
            self.store.set_setting("folder", str(Path(names[0]).parent))
            self.add([Path(n) for n in names])

    def add(self, paths: list[Path]) -> None:
        if self._adding is not None:
            self.message.emit("앞에 넣은 파일을 확인하고 있습니다. 끝난 뒤에 다시 넣어 주세요")
            return
        self._adding = t = Task(lambda say_, cancel: library.add_files(self.store, paths, say_, cancel), self)
        t.progress.connect(lambda _x, name: self.message.emit(f"확인하는 중: {name}"))
        t.done.connect(self._added)
        t.failed.connect(lambda _: self.drop.show_text("파일을 넣지 못했습니다. 디스크에 빈 공간이 있는지 확인하고 다시 해 주세요.", tone="bad"))
        t.finished.connect(lambda: setattr(self, "_adding", None))
        t.start()

    def _added(self, a: library.Added) -> None:
        done = [f"영상 {len(a.new)}개를 넣었습니다"] if a.new else []
        done += [f"없어졌던 영상 {len(a.found)}개를 다시 이었습니다"] if a.found else []
        done += [f"자막 {a.attached}개를 붙였습니다"] if a.attached else []
        done += [f"{len(a.again)}개는 이미 목록에 있습니다"] if a.again else []
        self.message.emit(". ".join(done) or "새로 넣은 것이 없습니다")
        lines = [f"{name}: {why}" for name, why in a.failed]
        more = [f"그 밖에 {len(lines) - 6}개"] if len(lines) > 6 else []
        self._tell("\n".join(["넣지 못한 파일이 있습니다.", *lines[:6], *more]) if lines else "")
        first = next((v.id for v in a.new + a.found + a.again), None)
        self.refresh(first)
        self.detail.reload_result()
        if a.loose:
            self._ask_loose(a.loose)

    def _tell(self, text: str, tone: str = "warn") -> None:
        """위쪽 띠에 문제를 알린다. 글이 비면 띠를 거둔다."""
        if text:
            self.drop.show_text(text, tone=tone)
        else:
            self.drop.hide()

    def _ask_loose(self, subs: list[Path]) -> None:
        if not self.items:
            self._tell("자막을 붙일 영상이 없습니다. 영상을 먼저 넣어 주세요.")
            return
        picked = self.selected()
        d = LoosePicker(subs, self.items, picked[0].id if len(picked) == 1 else None, self)
        if d.exec():
            n = sum(library.attach(self.store, id, [s]) for id, s in d.chosen())
            self.message.emit(f"자막 {n}개를 붙였습니다")
            self.refresh()

    def _add_subtitle(self) -> None:
        v = self.selected()[0]
        names, _ = QFileDialog.getOpenFileNames(self, "자막 고르기", str(v.path.parent), "자막 (*.srt *.vtt *.ass *.smi)")
        if names:
            library.attach(self.store, v.id, [Path(n) for n in names])
            self.refresh()

    def _relink(self) -> None:
        v = self.selected()[0]
        ext = " ".join(f"*{x}" for x in sorted(library.VIDEO_EXT))
        name, _ = QFileDialog.getOpenFileName(self, f"'{v.title}' 영상 파일 찾기", str(v.path.parent), f"영상 ({ext})")
        if name:
            self.relink(v.id, Path(name))

    def relink(self, id: str, path: Path) -> None:
        def work() -> str:
            try:
                library.relink(self.store, id, path)
            except (library.VideoError, OSError) as e:
                return library.reason(e)
            return ""

        def show(why: str) -> None:
            self._tell(why, "bad")
            if not why:
                self.message.emit("영상 파일을 다시 이었습니다")
                self.refresh()
                self.detail.reload_result()

        self._linking.add(work, show)

    # ------------------------------------------------------------ 빼기

    def _remove(self) -> None:
        picked = self.selected()
        if not picked:
            return
        what = f"'{picked[0].title}'" if len(picked) == 1 else f"영상 {len(picked)}개"
        if not ask(
            self, "목록에서 빼기",
            f"{what}을(를) 목록에서만 뺍니다.\n\n영상 파일은 지우지 않습니다. 이 영상에서 만든 분석 결과와 승인한 문장, 라벨도 그대로 남습니다.", "목록에서 빼기",
            danger=True,
        ):
            return
        for v in picked:
            self.queue.cancel(v.id)
            self.store.remove_video(v.id)
        self.removed.append(picked)
        self.table.clearSelection()
        self.refresh()
        self.message.emit(f"영상 {len(picked)}개를 목록에서 뺐습니다. 파일은 그대로 있습니다")

    def _undo_remove(self) -> None:
        back = self.removed.pop()
        for v in back:
            self.store.save_video(v)
        self.refresh(back[0].id)
        self.detail.reload_result()

    # ------------------------------------------------------------ 분석

    def _analyze_rest(self) -> None:
        self.queue.add(self._rest())

    def _analyze_selected(self) -> None:
        picked = self.selected()
        # 하고 있거나 기다리는 영상을 처음부터 다시 시키지 않는다
        ids = [v.id for v in picked if v.id != self.queue.now and v.id not in self.queue.waiting and v.id not in self.missing and library.can_analyze(v)]
        self.queue.add(ids)
        if len(ids) < len(picked):
            self.message.emit(f"{len(ids)}개를 분석합니다. 이미 분석 중이거나 파일이 없거나 해상도가 낮은 {len(picked) - len(ids)}개는 뺐습니다")

    def _fit(self) -> None:
        from .fit_dialog import FitDialog

        v = self.selected()[0]
        d = FitDialog(self.store, v, self)
        if d.exec():
            self.queue.add([v.id])
            self.message.emit("맞춘 틀을 저장하고 다시 분석합니다")

    def _queue_changed(self) -> None:
        for i in range(len(self.items)):
            self._draw_state(i)
        self._summarize()
        self.strip.setVisible(self.queue.now is not None)
        self.cancel_all.setVisible(bool(self.queue.waiting))
        self._progressed()
        picked = self.selected()
        if len(picked) == 1:
            self._show_analysis_state(picked[0])

    def _progressed(self) -> None:
        q = self.queue
        if q.now is None:
            return
        i = next((i for i, v in enumerate(self.items) if v.id == q.now), None)
        name = self.items[i].title if i is not None else ""
        left = f" · {left_text(q.left)}" if q.left is not None else ""
        rest = f" · 뒤에 {len(q.waiting)}개" if q.waiting else ""
        self.work.setText(name)
        self.pace.setText(f"{q.doing} {q.done:.0%}{left}{rest}")
        self.bar.setValue(round(q.done * 1000))
        if i is not None:
            self._draw_state(i)

    def _analyzed(self, id: str, why: str) -> None:
        v = self.store.video(id)
        name = v.title if v else ""
        self.setups[id] = library.setup_of(self.store, id)
        self.message.emit(f"분석하지 못했습니다: {name}" if why else f"분석을 마쳤습니다: {name}")
        picked = self.selected()
        if len(picked) == 1 and picked[0].id == id:
            self.detail.reload_result()

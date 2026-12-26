"""고른 영상의 정보와 자막, 분석 결과, 선수 이름. 고치면 바로 저장된다."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from owc_core.schema import SEGMENT_KO, SLOTS, SOURCE_KO, TEAM_SIZE, AnalysisResult, SegmentKind, Side, SourceKind
from owc_core.ui.player import format_time
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QComboBox, QGridLayout, QLabel, QLineEdit, QListWidget, QScrollArea, QSizePolicy, QWidget

from .. import library
from ..store import Store, VideoItem
from .common import Banner, Combo, Line, button, column, emphasize, label, panel, row, say, section, soft_list


def pixmap(img: np.ndarray) -> QPixmap:
    h, w = img.shape[:2]
    return QPixmap.fromImage(QImage(np.ascontiguousarray(img).data, w, h, 3 * w, QImage.Format.Format_BGR888).copy())


class Plates(QLabel):
    """한 팀 다섯 칸의 그림. 아래 입력 칸과 줄이 맞도록 너비에 맞춰 늘인다."""

    def __init__(self) -> None:
        super().__init__()
        self.setScaledContents(True)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._ratio = 0.0

    def show_image(self, img: np.ndarray | None) -> None:
        self._ratio = img.shape[0] / img.shape[1] if img is not None else 0.0
        self.setPixmap(pixmap(img) if img is not None else QPixmap())
        self._fit()

    def _fit(self) -> None:
        self.setFixedHeight(round(self.width() * self._ratio))

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._fit()


class NamesBox(QWidget):
    """경기마다 10명의 이름과 두 팀의 이름."""

    edited = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.match = Combo()
        self.match.setAccessibleName("경기")
        self.plates = {s: Plates() for s in Side}
        self.teams = {s: self._field(f"{'왼쪽' if s is Side.LEFT else '오른쪽'} 팀 이름") for s in Side}
        self.names = [self._field(f"{i % TEAM_SIZE + 1}번") for i in range(SLOTS)]
        blocks = []
        for s, first in ((Side.LEFT, 0), (Side.RIGHT, TEAM_SIZE)):
            five = QGridLayout()
            five.setContentsMargins(0, 0, 0, 0)
            five.setSpacing(2)
            five.addWidget(self.plates[s], 0, 0, 1, TEAM_SIZE)
            for i in range(TEAM_SIZE):
                five.addWidget(self.names[first + i], 1, i)
                five.setColumnStretch(i, 1)
            blocks += [self.teams[s], five]
        self.setLayout(column(self.match, *blocks))

    def _field(self, hint: str) -> QLineEdit:
        w = QLineEdit(placeholderText=hint)
        w.setMinimumWidth(0)
        w.editingFinished.connect(lambda: w.isModified() and (w.setModified(False), self.edited.emit()))
        return w

    def values(self) -> tuple[list[str | None], str | None, str | None]:
        read = lambda w: w.text().strip() or None  # noqa: E731
        return [read(w) for w in self.names], read(self.teams[Side.LEFT]), read(self.teams[Side.RIGHT])

    def fill(self, names: list[str | None], left: str | None, right: str | None) -> None:
        for w, x in zip([*self.names, self.teams[Side.LEFT], self.teams[Side.RIGHT]], [*names, left, right]):
            w.setText(x or "")
            w.setCursorPosition(0)
            w.setModified(False)


class VideoDetail(QScrollArea):
    """한 영상이면 모든 것을, 여러 영상이면 종류와 시즌만 한꺼번에 고친다."""

    changed = Signal()
    """제목, 종류처럼 목록에 보이는 것이 바뀌었다."""
    analyze = Signal()
    fit = Signal()
    relink = Signal()
    remove = Signal()
    add_subtitle = Signal()
    go = Signal(str, str)
    message = Signal(str)

    def __init__(self, store: Store):
        super().__init__()
        self.store = store
        self.items: list[VideoItem] = []
        self.result: AnalysisResult | None = None
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._load, self._draw = Line(self, latest=True), Line(self, latest=True)
        self._save = Line(self)
        self._load.failed.connect(lambda _: say(self.state, "분석 결과 파일을 읽을 수 없습니다. 다시 분석해 주세요", "bad"))
        self._save.failed.connect(lambda _: self.message.emit("이름을 저장하지 못했습니다. 디스크에 빈 공간이 있는지 확인해 주세요"))

        self.head = label("", "lead", wrap=True)
        self.title = QLineEdit(placeholderText="제목")
        self.kind = Combo()
        for k, ko in SOURCE_KO.items():
            self.kind.addItem(ko, k)
        self.kind.setPlaceholderText("여러 종류")
        self.season = QComboBox(editable=True)
        self.season.lineEdit().setPlaceholderText("시즌")
        self.season.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.note = QLineEdit(placeholderText="메모")
        for w in (self.kind, self.season):
            # 화면을 굴리다가 값이 바뀌는 일이 없게 한다
            w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            w.installEventFilter(self)
        self.title.editingFinished.connect(lambda: self._edit("title", self.title.text().strip()))
        self.note.editingFinished.connect(lambda: self._edit("note", self.note.text().strip()))
        self.kind.activated.connect(lambda: self._edit("kind", SourceKind(self.kind.currentData())))
        self.season.activated.connect(lambda: self._season())
        self.season.lineEdit().editingFinished.connect(self._season)
        self.missing = Banner()
        self.missing.shut.hide()
        self.missing.show_text("영상 파일이 원래 자리에 없습니다. 옮겼거나 이름을 바꿨다면 다시 이어 주세요.", "파일 찾기…", self.relink.emit, "bad")

        self.subs = soft_list(QListWidget())
        self.subs.setFixedHeight(70)
        self.subs.setAccessibleName("붙은 자막")
        self.no_subs = label("붙은 자막이 없습니다. 없어도 음성을 받아쓸 수 있습니다.", "muted", wrap=True)
        self.drop_sub = button("빼기", self._detach, "ghost", tip="목록에서만 뺍니다. 자막 파일은 지우지 않습니다")

        self.state = label("", wrap=True)
        self.notes = label("", "muted", wrap=True)
        self.run = button("화면 분석", self.analyze.emit, "primary", icon="scan")
        self.fit_button = button("화면 틀 맞추기…", self.fit.emit, tip="HUD를 못 찾았거나 값이 이상할 때 직접 맞춥니다")

        self.names = NamesBox()
        self.names.edited.connect(self._rename)
        self.names.match.currentIndexChanged.connect(self._show_match)
        self.undo_names = button("읽은 대로 되돌리기", self._undo_names, "ghost", icon="undo-2")

        self.one = [
            panel(section("화면 분석", "scan-eye"), self.state, self.notes, row(self.run, self.fit_button, 1)),
            panel(section("자막", "captions"), self.no_subs, self.subs, row(button("자막 붙이기…", self.add_subtitle.emit), self.drop_sub, 1)),
            panel(
                section("선수 이름", "users", self.undo_names),
                label("그림과 다른 이름만 고치세요. 다시 분석해도 고친 이름은 남습니다.", "muted", wrap=True), self.names,
            ),
        ]
        self.names_box = self.one[2]
        self.next = [button("받아쓰기로", lambda: self._go("받아쓰기"), icon="audio-lines"), button("해설 검수로", lambda: self._go("해설 검수"), icon="list-checks")]
        self.run_many = button("고른 영상 분석", self.analyze.emit, icon="scan")
        self.foot = QWidget()
        """고른 영상으로 할 일. 굴리지 않아도 늘 보이게 목록 아래에 둔다."""
        self.foot.setLayout(row(button("목록에서 빼기…", self.remove.emit, "danger", icon="trash-2"), 1, self.run_many, *self.next))
        self.form = QGridLayout()
        self.form.setHorizontalSpacing(12)
        self.form.setVerticalSpacing(8)
        self.form.setColumnStretch(1, 1)
        self.tags = {}
        for i, (name, w) in enumerate((("제목", self.title), ("종류", self.kind), ("시즌", self.season), ("메모", self.note))):
            self.tags[name] = label(name, "muted")
            self.tags[name].setBuddy(w)
            self.form.addWidget(self.tags[name], i, 0)
            self.form.addWidget(w, i, 1)
        info = panel(section("영상 정보", "info"))
        info.layout().addLayout(self.form)
        body = QWidget()
        body.setLayout(column(self.head, self.missing, info, *self.one, 1, spacing=10))
        body.layout().setContentsMargins(0, 0, 4, 0)
        self.setWidget(body)

    def eventFilter(self, obj, e) -> bool:  # noqa: N802
        if e.type() == QEvent.Type.Wheel and not obj.hasFocus():
            e.ignore()
            return True
        return super().eventFilter(obj, e)

    # ------------------------------------------------------------ 보여주기

    def show_videos(self, items: list[VideoItem], seasons: list[str], missing: bool) -> None:
        same = [v.id for v in items] == [v.id for v in self.items]
        self.items = items
        one = items[0] if len(items) == 1 else None
        for w in self.one:
            w.setVisible(one is not None)
        for w in (self.title, self.note, self.tags["제목"], self.tags["메모"], *self.next):
            w.setVisible(one is not None)
        self.run_many.setVisible(one is None)
        self.missing.setVisible(one is not None and missing)
        self.head.setText("" if one else f"영상 {len(items)}개를 골랐습니다. 종류와 시즌을 한꺼번에 바꿀 수 있습니다.")
        self.head.setVisible(one is None)
        kinds, used = {v.kind for v in items}, {v.season or "" for v in items}
        self.kind.setCurrentIndex(self.kind.findData(next(iter(kinds))) if len(kinds) == 1 else -1)
        if not self.season.lineEdit().hasFocus():
            self.season.clear()
            self.season.addItems(seasons)
            self.season.setEditText(next(iter(used)) if len(used) == 1 else "")
            self.season.lineEdit().setPlaceholderText("시즌" if len(used) == 1 else "여러 시즌")
        if one is None:
            self.result = None
            return
        for w, text in ((self.title, one.title), (self.note, one.note)):
            if not w.hasFocus():
                w.setText(text)
                w.setCursorPosition(0)
        self.subs.clear()
        for s in one.subtitles:
            self.subs.addItem(Path(s).name + ("" if Path(s).is_file() else "  (파일 없음)"))
            self.subs.item(self.subs.count() - 1).setToolTip(s)
        self.subs.setVisible(bool(one.subtitles))
        self.no_subs.setVisible(not one.subtitles)
        self.drop_sub.setVisible(bool(one.subtitles))
        self.fit_button.setEnabled(not missing and library.can_analyze(one))
        if not same:
            self.verticalScrollBar().setValue(0)
            self.result = None
            self.names_box.hide()
            say(self.notes, "")

    def show_state(self, text: str, role: str, done: bool, enabled: bool) -> None:
        say(self.state, text, role)
        self.run.setText("다시 분석" if done else "화면 분석")
        emphasize(self.run, "" if done else "primary")
        self.run.setEnabled(enabled)

    def reload_result(self) -> None:
        """분석 결과를 다시 읽는다. 긴 영상은 1초쯤 걸려서 뒤에서 한다."""
        if len(self.items) != 1:
            return
        id = self.items[0].id
        self._load.add(lambda: (id, self.store.analysis(id), library.newest_readers()), self._show_result)

    def _show_result(self, got: tuple[str, AnalysisResult | None, str | None]) -> None:
        id, r, newest = got
        if len(self.items) != 1 or self.items[0].id != id:
            return
        self.result = r
        lines = []
        if r is not None:
            seen = sum(f.hud for f in r.frames) / max(len(r.frames), 1)
            fights = sum(s.kind is SegmentKind.FIGHT for s in r.segments)
            lines.append(f"HUD가 보인 시간 {seen:.0%} · {SEGMENT_KO[SegmentKind.FIGHT]} {fights}번")
            if newest and r.model_version != newest:
                lines.append("분석한 뒤에 인식기가 새로 만들어졌습니다. 다시 분석하면 더 정확해집니다.")
            if seen and (r.health is None or not r.health.split):
                lines.append("예전 분석이라 방어구와 보호막 정보가 없습니다. 다시 분석하면 채워집니다.")
            elif seen and not r.health.widened:
                lines.append("예전 분석이라 추가 체력이 최대 체력에 더해지지 않았습니다. 다시 분석하면 바로잡습니다.")
            elif seen and r.killers_known is None:
                lines.append("예전 분석이라 누가 누구를 잡았는지 모릅니다. 다시 분석하면 킬로그를 읽습니다.")
            elif seen and r.statuses is None:
                lines.append("예전 분석이라 기절, 수면, 치유 차단을 모릅니다. 다시 분석하면 채워집니다.")
            lines += r.notes
        say(self.notes, "\n".join(f"· {x}" for x in lines), "muted")
        rosters = r.rosters if r else []
        self.names_box.setVisible(bool(rosters))
        at = self.names.match.currentIndex()
        self.names.match.blockSignals(True)
        self.names.match.clear()
        self.names.match.addItems([f"경기 {i} ({format_time(x.start)}~{format_time(x.end)})" for i, x in enumerate(rosters, 1)])
        self.names.match.setCurrentIndex(min(max(at, 0), len(rosters) - 1))
        self.names.match.blockSignals(False)
        self.names.match.setVisible(len(rosters) > 1)
        if rosters:
            self._show_match()

    def _show_match(self) -> None:
        ro, v, r = self.roster(), self.items[0], self.result
        if ro is None:
            return
        self.names.fill(ro.names, ro.team_left, ro.team_right)
        for p in self.names.plates.values():
            p.show_image(None)
        if v.path.is_file():
            def show(got: dict[Side, np.ndarray] | None) -> None:
                if got and self.result is r:
                    for side, img in got.items():
                        self.names.plates[side].show_image(img)

            self._draw.add(lambda: library.name_plates(v, r, ro), show)

    def roster(self):
        i = self.names.match.currentIndex()
        return self.result.rosters[i] if self.result and 0 <= i < len(self.result.rosters) else None

    # ------------------------------------------------------------ 고치기

    def _edit(self, key: str, value) -> None:
        if key == "title" and not value:
            self.title.setText(self.items[0].title)
            return
        hit = False
        for v in self.items:
            # 다른 화면이 그사이 고친 내용을 덮어쓰지 않게 저장소에서 다시 읽는다
            now = self.store.video(v.id)
            if now is not None and getattr(now, key) != value:
                self.store.save_video(now.model_copy(update={key: value}))
                hit = True
        if hit:
            self.changed.emit()
            self.message.emit("저장했습니다")

    def _season(self) -> None:
        text = self.season.currentText().strip()
        if text or len({v.season for v in self.items}) == 1:
            self._edit("season", text or None)
        if text:
            self.store.set_setting("season", text)

    def _detach(self) -> None:
        i, v = self.subs.currentRow(), self.items[0]
        if i < 0 and len(v.subtitles) == 1:
            i = 0
        if i < 0:
            self.message.emit("뺄 자막을 먼저 골라 주세요")
            return
        self._edit("subtitles", [s for k, s in enumerate(self.store.video(v.id).subtitles) if k != i])

    def _rename(self) -> None:
        self._store_names(*self.names.values())
        self.message.emit("이름을 저장했습니다")

    def _store_names(self, names: list[str | None], left: str | None, right: str | None) -> None:
        id, i = self.items[0].id, self.names.match.currentIndex()
        ro = self.roster().model_copy(update={"names": names, "team_left": left, "team_right": right})
        self.result = self.result.model_copy(update={"rosters": [*self.result.rosters[:i], ro, *self.result.rosters[i + 1 :]]})
        self._save.add(lambda: library.rename(self.store, id, i, names, left, right))

    def _undo_names(self) -> None:
        ro = library.read_names(self.store, self.items[0].id, self.roster())
        self.names.fill(ro.names, ro.team_left, ro.team_right)
        self._store_names(ro.names, ro.team_left, ro.team_right)
        self.message.emit("프로그램이 읽은 이름으로 되돌렸습니다")

    def _go(self, page: str) -> None:
        self.go.emit(page, self.items[0].id)

    def flush(self) -> None:
        """쓰던 글과 이름을 저장하고 끝날 때까지 기다린다. 다른 화면이 바로 읽어 가기 때문이다."""
        if (w := self.focusWidget()) is not None:
            w.clearFocus()
        self._save.flush()

    def stop(self) -> None:
        self.flush()
        self._load.stop()
        self._draw.stop()

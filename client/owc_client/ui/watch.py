"""재생 화면. 영상에 해설을 겹치고, 옆에 상황판과 코칭 카드를 둔다. 전체 화면에서는 영상만 남긴다."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

from owc_core.commentary.engine import plan
from owc_core.schema import TEAM_SIZE, AnalysisResult, CommentaryItem, CommentaryKind, Roster, SegmentKind, side_of, write_text_atomic
from owc_core.ui.icons import wear
from owc_core.ui.player import VideoPlayer
from PySide6.QtCore import QEvent, QPoint, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from ..describe import calls, issue_text, source_text, team
from ..export import free_path
from ..export.report import build_report
from ..export.srt import build_srt
from ..jobs import Eta, left_text, write_commentary
from ..library import Library
from ..llm import LlmManager
from ..models import Models, Writer, pick_writer, writers
from ..names import rename, replace_name, same_name, sentences_with
from .board import Board
from .coach import CoachPanel
from .common import Banner, Elided, Glyph, button, icon_button, label, panel, run
from .dialogs import ExportDialog, NotesDialog, RenameDialog, WriterDialog
from .skills import SkillPanel
from .timeline import Legend, Timeline

STOPPED = "해설 모델이 멈춰"
"""engine.generate가 모델이 도중에 멈췄을 때 남기는 말의 앞부분."""


KEYS = (
    ("스페이스", "재생, 멈춤"), ("← →", "5초 앞뒤로"), (", .", "한 장씩"), ("F", "전체 화면"), ("T", "옆 창 숨기기"), ("C", "자막 켜고 끄기"),
    ("M", "소리 켜고 끄기"), ("↑ ↓", "이전, 다음 교전"), ("Shift+← →", "이전, 다음 코칭"), ("R", "지금 교전 반복"), ("[ ]", "느리게, 빠르게"),
)
LETTERS = {
    Qt.Key.Key_F: "F", 0x3139: "F", Qt.Key.Key_T: "T", 0x3145: "T", 0x3146: "T", Qt.Key.Key_C: "C", 0x314A: "C", Qt.Key.Key_M: "M", 0x3161: "M",
    Qt.Key.Key_R: "R", 0x3131: "R", 0x3132: "R",
}
"""한글 자판으로 두고 눌러도 듣게 한다."""
IDLE = 2500
"""전체 화면에서 마우스를 이만큼(ms) 움직이지 않으면 조작 줄을 숨긴다."""


class Help(QFrame):
    """타임라인 표시의 뜻과 단축키."""

    def __init__(self, parent: QWidget):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("help")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 18)
        lay.setSpacing(10)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        half = -(-len(KEYS) // 2)
        for i, (key, what) in enumerate(KEYS):
            grid.addWidget(label(key, "key"), i % half, i // half * 2, Qt.AlignmentFlag.AlignLeft)
            grid.addWidget(label(what), i % half, i // half * 2 + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        for title, body in (("타임라인 표시", Legend()), ("단축키", grid)):
            lay.addWidget(label(title, "strong"))
            lay.addWidget(body) if isinstance(body, QWidget) else lay.addLayout(body)
            lay.addSpacing(4)

    def show_above(self, w: QWidget) -> None:
        self.adjustSize()
        at = w.mapToGlobal(QPoint(w.width() - self.width(), -self.height() - 8))
        self.move(max(at.x(), 0), max(at.y(), 0))
        self.show()


class WatchPage(QWidget):
    message = Signal(str)
    """창 위쪽에 잠깐 보여줄 말."""
    again = Signal(str)
    """이 영상을 다시 분석하고 싶다."""
    locate = Signal(str)
    """옮겨진 영상 파일을 찾고 싶다. 영상의 fingerprint."""
    full = Signal(bool)
    """전체 화면으로 바꾸거나 그만두고 싶다. 창이 받아 set_full을 부른다."""
    _made = Signal(object, object)

    def __init__(self, library: Library, models: Models, llm: LlmManager):
        super().__init__()
        self.library, self.models, self.llm = library, models, llm
        self.result: AnalysisResult | None = None
        self.video: Path | None = None
        self.items: list[CommentaryItem] = []
        """화면에 보이는 해설. 만드는 중에는 아직 저장하지 않은 문장들이다."""
        self._calls: list[CommentaryItem] = []
        self._starts: list[float] = []
        self._said: CommentaryItem | None = None
        self._t = 0.0
        self._looping = False
        """교전 하나를 반복하는 중."""
        self.task = None
        self._job: object = None
        self._eta = Eta()
        self._notes: list[str] = []
        self._fixed: list[tuple[str, str]] = []
        """해설을 만드는 동안 고친 이름. 고치기 직전에 만들어진 문장에도 적용한다."""

        self.is_full, self._side_was = False, True
        self.notice = Banner()
        self.player = VideoPlayer()
        self.player.view.caption.setTextFormat(Qt.TextFormat.PlainText)
        self.player.position_changed.connect(self._tick)
        self.player.failed.connect(
            lambda _why: self.notice.tell("이 영상은 여기서 재생할 수 없습니다. 상황판과 해설은 타임라인을 눌러 볼 수 있습니다.", tone="warn")
        )
        screen = self.player.view.viewport()
        screen.setMouseTracking(True)
        screen.installEventFilter(self)
        self.no_video = self._no_video()
        self.timeline = Timeline()
        self.timeline.seek.connect(self.go)
        self._fit_bar()

        self.board = Board()
        self.sight = self._sights()
        self.coach = CoachPanel()
        self.board.rename.connect(self.ask_name)
        self.board.follow.connect(lambda s: self.coach.follow(self._t, s))
        self.coach.go.connect(self.go)
        self.coach.make.connect(self.ask_writer)
        self.coach.stop.connect(self.stop_writing)
        self._made.connect(self._add)
        self.skills = SkillPanel()
        self.skills.go.connect(self.go)
        self.tabs = self._tabs()

        self.dock = QFrame()
        """영상 아래의 조작 줄과 타임라인. 전체 화면에서는 영상 위에 떠 있다가 숨는다."""
        self.dock.setProperty("role", "dock")
        lay = QVBoxLayout(self.dock)
        lay.setContentsMargins(8, 5, 8, 8)
        lay.setSpacing(3)
        lay.addWidget(self.player.bar)
        lay.addWidget(self.timeline)
        self.stage = QFrame()
        self.stage.setProperty("role", "stage")
        self._stage = QVBoxLayout(self.stage)
        self._stage.setContentsMargins(1, 1, 1, 1)
        self._stage.setSpacing(0)
        self._stage.addWidget(self.player, 1)
        self._stage.addWidget(self.no_video, 1)
        self._stage.addWidget(self.dock)
        self._idle = QTimer(self, interval=IDLE, singleShot=True)
        self._idle.timeout.connect(self._doze)

        left = QVBoxLayout()
        left.setSpacing(10)
        left.addWidget(self.notice)
        left.addWidget(self.stage, 1)
        self.side = QWidget()
        side = QVBoxLayout(self.side)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(12)
        for w, stretch in ((self.board, 0), (self.pages, 1)):
            box = panel()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(12, 12, 12, 12 if w is self.board else 6)
            lay.addWidget(self.tabs if w is self.pages else self.sight)
            lay.addWidget(w)
            side.addWidget(box, stretch)
        self._lay = QHBoxLayout(self)
        self._lay.setSpacing(12)
        self._lay.addLayout(left, 1)
        self._lay.addWidget(self.side)
        self._frame()

        self.actions = QWidget()
        """창의 위쪽 줄에 놓이는 이 화면의 단추들."""
        row = QHBoxLayout(self.actions)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.notes_button = button("알아둘 점", "quiet", tool_tip="이 영상을 분석하면서 알게 된 점", icon="lightbulb")
        self.notes_button.clicked.connect(lambda: NotesDialog(self, self.result.notes).open())
        self.export_button = button("내보내기…", tool_tip="해설 자막 파일이나 경기 리포트로 저장합니다", icon="download")
        self.export_button.clicked.connect(self.ask_export)
        row.addWidget(self.notes_button)
        row.addWidget(self.export_button)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _tabs(self) -> QWidget:
        """코칭과 스킬을 바꿔 보는 단추. 스킬 기록이 없는 결과에서는 숨긴다."""
        self.pages = QStackedWidget()
        row, group = QWidget(), QButtonGroup(self)
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 2)
        lay.setSpacing(6)
        self.tab_buttons = []
        for i, (text, page, about) in enumerate((("코칭", self.coach, "이 선수에게 주는 코칭"), ("스킬", self.skills, "열 명의 스킬 대기시간과 특전"))):
            self.pages.addWidget(page)
            b = button(text, "tab", tool_tip=about)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            group.addButton(b, i)
            lay.addWidget(b, 1)
            self.tab_buttons.append(b)
        group.idClicked.connect(self.show_tab)
        self.show_tab(0)
        return row

    def _sights(self) -> QWidget:
        """전지적과 1인칭을 바꿔 보는 단추. 누구 시점인지 모르는 영상에서는 숨긴다."""
        row, group = QWidget(), QButtonGroup(self)
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 2)
        lay.setSpacing(6)
        self.sight_buttons = []
        for i, (text, about) in enumerate((
            ("전지적", "관전 화면에 나온 것을 모두 보여줍니다"),
            ("1인칭", "이 선수가 게임 안에서 알 수 있었던 것만 보여줍니다. 적의 궁극기와 스킬은 어림한 값입니다"),
        )):
            b = button(text, "tab", tool_tip=about)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            group.addButton(b, i)
            lay.addWidget(b, 1)
            self.sight_buttons.append(b)
        self.sight_buttons[0].setChecked(True)
        group.idClicked.connect(self.show_sight)
        return row

    def show_sight(self, i: int) -> None:
        self.sight_buttons[i].setChecked(True)
        self.board.set_first(i == 1)
        self.skills.set_first(i == 1)

    def show_tab(self, i: int) -> None:
        self.tab_buttons[i].setChecked(True)
        self.pages.setCurrentIndex(i)

    def _no_video(self) -> QWidget:
        w = QWidget()
        w.setObjectName("dark")
        w.setStyleSheet("QWidget#dark { background: #0b0c0e; } QLabel { color: #c9cdd4; background: transparent; }")
        self.no_video_text = label(wrap=True)
        self.no_video_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(40, 24, 40, 24)
        lay.setSpacing(14)
        lay.addStretch(1)
        lay.addWidget(Glyph("folder-search", 40, "FAINT", back=None), 0, Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.no_video_text)
        lay.addStretch(1)
        w.hide()
        return w

    def _fit_bar(self) -> None:
        """재생기의 위치 막대는 타임라인과 겹치므로 숨기고, 조작 줄을 이 화면에 맞게 다시 늘어놓는다."""
        p, bar = self.player, self.player.bar.layout()
        p.slider.hide()
        while bar.count():
            bar.takeAt(0)
        self.source = Elided(role="small")
        self.source.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.captions = icon_button("captions", "해설 자막 (C)", check=True)
        self.captions.setChecked(True)
        self.captions.toggled.connect(self._captions_changed)
        self.back = icon_button("rewind", "5초 뒤로 (←)", lambda: self.hop(-5), size=18)
        self.ahead = icon_button("fast-forward", "5초 앞으로 (→)", lambda: self.hop(5), size=18)
        self.help_button = icon_button("circle-help", "표시 설명과 단축키", self.show_help)
        self.side_button = icon_button("panel-right", "옆 창 숨기기 (T)", self.toggle_side)
        self.full_button = icon_button("maximize", "전체 화면 (F)", self.toggle_full, size=18)
        p.rate.setProperty("role", "flat")
        p.rate.setFixedWidth(74)
        p.time_label.setProperty("role", "strong")
        for w in (
            self.back, p.play_button, self.ahead, p.time_label, self.source, self.captions, p.rate, p.mute_button, p.volume, self.help_button,
            self.side_button, self.full_button,
        ):
            bar.addWidget(w, 1 if w is self.source else 0)
        bar.setSpacing(3)
        bar.insertSpacing(5, 10)
        bar.insertSpacing(3, 6)
        for w in (p.play_button, p.rate, p.mute_button, p.volume):
            w.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    # ------------------------------------------------------------ 화면을 넓게 보기

    def _frame(self) -> None:
        """둘레의 빈자리. 전체 화면에서는 없앤다."""
        self._lay.setContentsMargins(*((0, 0, 0, 0) if self.is_full else (12, 4, 12, 12)))
        self._stage.setContentsMargins(*((0, 0, 0, 0) if self.is_full else (1, 1, 1, 1)))

    def show_help(self) -> None:
        Help(self).show_above(self.help_button)

    def toggle_side(self) -> None:
        self.side.setVisible(self.side.isHidden())
        shown = not self.side.isHidden()
        wear(self.side_button, "panel-right" if shown else "panel-right-open", size=20)
        self.side_button.setToolTip("옆 창 숨기기 (T)" if shown else "옆 창 보이기 (T)")
        self.side_button.setAccessibleName(self.side_button.toolTip())

    def toggle_full(self) -> None:
        if self.is_full or self.video:
            self.full.emit(not self.is_full)

    def set_full(self, on: bool) -> None:
        """영상만 남기거나 되돌린다. 창의 크기는 창이 바꾼다."""
        if on == self.is_full:
            return
        self.is_full = on
        self._side_was = not self.side.isHidden() if on else self._side_was
        self.side.setVisible(self._side_was and not on)
        self.side_button.setVisible(not on)
        self._frame()
        wear(self.full_button, "minimize" if on else "maximize", size=18)
        self.full_button.setToolTip("전체 화면 끝내기 (F, Esc)" if on else "전체 화면 (F)")
        self.full_button.setAccessibleName(self.full_button.toolTip())
        if on:
            self.notice.hide()
            self._stage.removeWidget(self.dock)
            self._wake()
        else:
            self._idle.stop()
            self.unsetCursor()
            self.player.view.viewport().unsetCursor()
            self._stage.addWidget(self.dock)
            self.dock.show()
            self.player.view.place_caption()

    def _wake(self) -> None:
        """전체 화면에서 마우스를 움직이면 조작 줄을 보여준다."""
        if not self.is_full:
            return
        self.player.view.viewport().unsetCursor()
        self.dock.show()
        self._place_dock()
        self._idle.start()

    def _doze(self) -> None:
        if not self.is_full or self.dock.underMouse() or not self.player.playing:
            self._idle.start() if self.is_full else None
            return
        self.dock.hide()
        self.player.view.viewport().setCursor(Qt.CursorShape.BlankCursor)
        self.player.view.place_caption()

    def _place_dock(self) -> None:
        if not self.is_full:
            return
        w, h = min(self.stage.width() - 40, 1500), self.dock.sizeHint().height()
        self.dock.setGeometry((self.stage.width() - w) // 2, self.stage.height() - h - 20, w, h)
        self.dock.raise_()
        self._lift()

    def _lift(self) -> None:
        """떠 있는 조작 줄이 자막을 가리지 않게 자막을 그 위로 올린다."""
        c = self.player.view.caption
        if self.is_full and not self.dock.isHidden() and not c.isHidden():
            c.move(c.x(), min(c.y(), self.dock.y() - c.height() - 14))

    def eventFilter(self, obj, e) -> bool:  # noqa: N802
        if e.type() == QEvent.Type.MouseMove:
            self._wake()
        elif e.type() == QEvent.Type.MouseButtonDblClick and e.button() == Qt.MouseButton.LeftButton:
            self.player.toggle()  # 첫 번째 누름이 재생을 바꿔 놓았으므로 되돌린다
            self.toggle_full()
            return True
        return super().eventFilter(obj, e)

    # ------------------------------------------------------------ 영상 열기

    def show_result(self, r: AnalysisResult, video: Path | None, fresh: bool = False) -> None:
        """분석 결과를 연다. video가 없으면 영상 없이 상황판과 해설만 보여준다. fresh는 방금 분석했다는 뜻이다."""
        self.drop_writing()
        self.keep_place()
        self.player.clear_range()
        self._looping = False
        self.result, self.items, self._t = r, list(r.commentary), 0.0
        self.video = Path(video) if video and Path(video).is_file() else None
        table = self.models.table()
        self.board.set_result(r, table, self.models.ult_guess())
        self.sight.setVisible(any(v.pov is not None for v in r.views))
        if self.sight.isHidden():
            self.show_sight(0)
        self.timeline.set_result(r, table)
        self.skills.set_result(r, table, self.models.skill_guess())
        self.tabs.setVisible(self.skills.usable)
        self.show_tab(1 if self.skills.usable and not r.commentary else 0)
        self._show_items()
        self.player.setVisible(self.video is not None)
        self.player.bar.setVisible(self.video is not None)
        self.no_video.setVisible(self.video is None)
        self.notice.hide()
        if self.video:
            self.player.load(self.video, r.video.fps)
        else:
            self.player.unload()
            self.no_video_text.setText(f"영상 파일이 없습니다\n{r.video.path}\n\n상황판과 해설은 타임라인을 눌러 볼 수 있습니다.")
        self._tick(0.0)
        at = 0.0 if fresh else self.models.settings.places.get(r.video.fingerprint, 0.0)
        if 0 < at < r.video.duration - 5:
            self.go(at)
        self._sync_notes()
        self._check_model()
        if fresh and r.notes:
            self.notice.tell(f"알아둘 점 {len(r.notes)}개 · {r.notes[0]}", "모두 보기", self.notes_button.click)
        self.setFocus()

    def _check_model(self) -> None:
        r, now = self.result, self.models.current
        if self.video is None:
            self.notice.tell(
                "영상 파일이 옮겨졌거나 이름이 바뀌었습니다. 파일을 찾으면 영상과 함께 볼 수 있습니다.", "파일 찾기…",
                lambda: self.locate.emit(r.video.fingerprint), "warn",
            )
        elif r.povs:
            return  # 여러 시점을 합친 정답지다. 한 시점으로 다시 분석하면 오히려 덜 정확해진다
        elif now and now.version != r.model_version:
            was = f"모델 {r.model_version}로" if r.model_version else "모델 없이"
            self.notice.tell(
                f"{was} 분석한 결과입니다. 지금 고른 모델 {now.version}로 다시 분석하면 더 정확할 수 있습니다.", "다시 분석",
                lambda: self.again.emit(str(self.video)),
            )
        elif r.health is None:
            self.notice.tell(
                "예전 방식으로 분석한 결과라 체력이 0.5초마다 바뀝니다. 다시 분석하면 부드럽게 움직입니다.", "다시 분석",
                lambda: self.again.emit(str(self.video)),
            )
        elif not r.health.split:
            self.notice.tell(
                "예전 방식으로 분석한 결과라 방어구와 보호막이 따로 보이지 않습니다. 다시 분석하면 나누어 보여줍니다.", "다시 분석",
                lambda: self.again.emit(str(self.video)),
            )
        elif not r.health.widened:
            self.notice.tell(
                "예전 방식으로 분석한 결과라 추가 체력이 최대 체력에 더해지지 않습니다. 다시 분석하면 바로잡습니다.", "다시 분석",
                lambda: self.again.emit(str(self.video)),
            )
        elif r.killers_known is None:
            self.notice.tell(
                "예전 방식으로 분석한 결과라 누가 누구를 잡았는지 나오지 않습니다. 다시 분석하면 킬로그를 읽습니다.", "다시 분석",
                lambda: self.again.emit(str(self.video)),
            )
        elif r.statuses is None:
            self.notice.tell(
                "예전 방식으로 분석한 결과라 기절, 수면, 힐밴이 나오지 않습니다. 다시 분석하면 표시합니다.", "다시 분석",
                lambda: self.again.emit(str(self.video)),
            )

    def model_changed(self) -> None:
        """다른 화면에서 모델을 바꾼 뒤에 불린다."""
        if self.result:
            self.notice.hide()
            self.board.set_result(self.result, self.models.table(), self.models.ult_guess())
            self.skills.set_result(self.result, self.models.table(), self.models.skill_guess())
            self._tick(self._t)
            self._check_model()

    # ------------------------------------------------------------ 시각

    def keep_place(self) -> None:
        """보던 자리를 적어 둔다. 다음에 같은 영상을 열면 거기서 시작한다."""
        r, s = self.result, self.models.settings
        if r is None or self.video and self.player.duration <= 0:
            return  # 아직 열리지 않은 영상의 자리로 전에 적은 것을 덮어쓰지 않는다
        key = r.video.fingerprint
        old = s.places.pop(key, None)
        if 5 <= self._t < r.video.duration - 5:
            s.places[key] = round(self._t, 2)
        for k in list(s.places)[:-200]:
            del s.places[k]
        if s.places.get(key) != old:
            try:
                s.save()
            except OSError:
                pass  # 자리를 못 적어도 보는 데는 지장이 없다

    def hop(self, dt: float) -> None:
        """몇 초 앞이나 뒤로. 영상을 열지 못했으면 상황판만 옮긴다."""
        if self.result:
            at = self.player.position if self.player.duration > 0 else self._t
            self.go(min(max(at + dt, 0.0), self.result.video.duration))

    def _jump(self, starts: list[float], ahead: bool, what: str) -> None:
        """이전이나 다음 순간의 시작으로. 시작한 지 2초가 안 됐으면 그 앞의 것으로 간다."""
        near = [t for t in starts if t > self._t + 0.1] if ahead else [t for t in starts if t < self._t - 2]
        if near:
            self.go(min(near) if ahead else max(near))
        else:
            self.message.emit(f"{'다음' if ahead else '이전'} {what} 없습니다")

    def _fights(self) -> list:
        return [s for s in self.result.segments if s.kind is SegmentKind.FIGHT] if self.result else []

    def repeat_fight(self) -> None:
        """지금 교전을 되풀이해 재생하거나 그만둔다."""
        if self._looping:
            self._stop_loop()
            return
        s = next((s for s in self._fights() if s.start <= self._t < s.end), None)
        if self.player.duration <= 0 or s is None or s.start >= self.player.duration:
            self.message.emit("교전 중인 곳에서 누르면 그 교전을 반복합니다")
            return
        self.player.set_range(s.start, min(s.end, self.player.duration))
        self._looping = True
        self.player.play()
        self.message.emit("이 교전을 반복합니다. R을 다시 누르면 그만둡니다")

    def _stop_loop(self) -> None:
        self._looping = False
        self.player.clear_range()
        self.message.emit("교전 반복을 그만둡니다")

    def _speed(self, by: int) -> None:
        c = self.player.rate
        c.setCurrentIndex(min(max(c.currentIndex() + by, 0), c.count() - 1))
        self.message.emit(f"재생 속도 {c.currentText()}")

    def go(self, t: float) -> None:
        if self._looping and not self.player._range[0] - 0.05 <= t < self.player._range[1]:
            self._stop_loop()  # 다른 곳을 보려는 것이므로 교전으로 되돌리지 않는다
        self.player.seek(t)
        if self.player.duration <= 0:
            self._tick(t)  # 영상이 없거나 아직 열리는 중이면 화면만 먼저 옮긴다

    def _tick(self, t: float) -> None:
        if self.result is None:
            return
        self._t = t
        self.board.show_at(t)
        self.skills.show_at(t)
        self.timeline.set_time(t)
        self.coach.set_time(t)
        self._caption()

    def _captions_changed(self, on: bool) -> None:
        wear(self.captions, "captions" if on else "captions-off")
        self._caption(force=True)

    def _caption(self, force: bool = False) -> None:
        i = bisect_right(self._starts, self._t + 1e-6) - 1
        c = self._calls[i] if i >= 0 and self._t < self._calls[i].end else None
        if c is self._said and not force:
            return
        self._said = c
        self.player.set_caption(c.text if c and self.captions.isChecked() else None)
        self._lift()
        self.source.setText(" · ".join(x for x in (f"해설: {source_text(c)}", issue_text(c)) if x) if c else "")

    def _letter(self, key: int) -> bool:
        """글자 단축키와 Esc. 처리했으면 True."""
        if key == Qt.Key.Key_Escape and self.is_full:
            self.toggle_full()
            return True
        match LETTERS.get(key):
            case "F" if self.video:
                self.toggle_full()
            case "T" if not self.is_full:
                self.toggle_side()
            case "C":
                self.captions.toggle()
            case "R" if self.video:
                self.repeat_fight()
            case "M" if self.video:
                self.player.mute_button.click()
            case _:
                return False
        return True

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier) and self._letter(e.key()):
            return
        if self.result is None or not self._move_key(e) and not (self.video and self.player.handle_key(e.key())):
            super().keyPressEvent(e)
            return
        self._wake()

    def _move_key(self, e) -> bool:
        """시각과 속도를 바꾸는 키. 처리했으면 True."""
        K, shift = Qt.Key, bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if e.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier):
            return False
        match e.key():
            case K.Key_Left | K.Key_Right if shift:
                self._jump([c.item.start for c in self.coach.shown], e.key() == K.Key_Right, "코칭이")
            case K.Key_Left | K.Key_Right:
                self.hop(5 if e.key() == K.Key_Right else -5)
            case K.Key_Up | K.Key_Down:
                self._jump([s.start for s in self._fights()], e.key() == K.Key_Down, "교전이")
            case K.Key_BracketLeft | K.Key_BracketRight if self.video:
                self._speed(1 if e.key() == K.Key_BracketRight else -1)
            case _:
                return False
        return True

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        w = self.width()
        self.side.setFixedWidth(min(max(int(w * 0.245), 300), 430))
        big = min(max(self.height() / 780, 0.86), 1.2)
        self.board.set_scale(round(big, 2))
        self.coach.set_scale(round(min(max(big, 0.94), 1.12), 2))
        self.skills.set_scale(round(min(max(big, 0.94), 1.12), 2))
        # 좁으면 덜 쓰는 것부터 뺀다. 같은 일을 단축키로 할 수 있다
        self.player.volume.setVisible(w >= 1100)
        for x in (self.back, self.ahead):
            x.setVisible(w >= 960)
        self._place_dock()

    # ------------------------------------------------------------ 해설

    def _show_items(self) -> None:
        self._calls = calls(self.items)
        self._starts = [c.start for c in self._calls]
        self.coach.set_result(self.result, self.models.table(), self.items)
        self._caption(force=True)

    def ask_writer(self) -> None:
        if self.result is None or self.task:
            return
        options, s = writers(self.models.current), self.models.settings
        d = WriterDialog(self, options, pick_writer(options, s.writer), s.preset, len(plan(self.result)), bool(self.items))
        if d.exec():
            s.writer, s.preset = d.writer.id, d.preset.currentData()
            s.save()
            self.write(d.writer, s.preset)

    def write(self, writer: Writer, preset: str | None = None) -> None:
        """해설을 만들기 시작한다. 나오는 대로 화면에 채운다."""
        r = self.result
        self._notes = r.notes
        r.notes = [n for n in r.notes if not n.startswith(STOPPED)]
        job = self._job = object()
        self._eta, self._fixed, self.items = Eta(), [], []
        self._show_items()
        self.coach.set_busy(True)

        def end(items: list | None = None, why: str = "") -> None:
            if self._job is job:
                self._finish(items is not None, why)

        self.task = run(
            self, write_commentary(r, self.video, self.models.table(), writer, preset, self.llm, lambda c: self._made.emit(job, c)),
            done=end, failed=lambda why: end(why=why), cancelled=end, progress=self._progress,
        )

    def _progress(self, x: float, text: str) -> None:
        left = self._eta.update(x, text)
        self.coach.set_progress(x, f"{text} · {left_text(left)}" if left is not None else text)

    def _add(self, job: object, c: CommentaryItem) -> None:
        if job is not self._job:
            return
        for old, new in self._fixed:
            c.text = replace_name(c.text, old, new, self._names())
        self.items.append(c)
        if c.kind is CommentaryKind.CALL:
            self._calls.append(c)
            self._starts.append(c.start)
        self.coach.add(c)
        self._caption()

    def _finish(self, complete: bool, why: str = "") -> None:
        """다 만들었거나 멈췄다. 도중에 멈추면 전에 있던 해설로 돌아가고, 없었으면 여기까지 만든 것을 남긴다."""
        self.task = self._job = None
        r = self.result
        kept = not complete and not r.commentary and bool(self.items)
        self.coach.set_busy(False)
        if not complete:
            # 사용자가 멈춘 것도 엔진에는 모델이 멈춘 것으로 보인다. 그때 남긴 말은 지운다
            r.notes = [n for n in self._notes if not (kept and n.startswith(STOPPED))]
        if complete or kept:
            r.commentary = list(self.items)
        self.items = list(r.commentary)
        self._show_items()
        self._sync_notes()
        if (complete or kept) and not self._save():
            return
        if why:
            self.notice.tell(why, "규칙으로 만들기", lambda: (self.notice.hide(), self.write(writers(None)[0])), "bad")
        elif complete and any(n.startswith(STOPPED) for n in r.notes):
            self.notice.tell("해설 모델이 도중에 멈춰 나머지는 규칙으로 만들었습니다.", "다시 만들기…", self.ask_writer, "warn")
        elif complete:
            self.message.emit(f"해설 {len(self._calls)}개와 코칭 {self.coach.count}개를 만들었습니다")
        else:
            self.message.emit("멈췄습니다. " + ("여기까지 만든 해설은 저장했습니다" if kept else "전에 만든 해설을 그대로 둡니다" if self.items else ""))

    def stop_writing(self) -> None:
        if self.task:
            self.task.cancel()
            self.llm.stop()  # 모델의 답을 기다리는 중이어도 바로 멈추게 한다
            self.coach.set_progress(0, "멈추는 중")

    def drop_writing(self) -> None:
        """하던 해설을 멈추고 정리까지 마친다. 다른 영상을 열거나 프로그램을 끌 때 쓴다."""
        if self.task:
            t = self.task
            self.stop_writing()
            t.wait(20000)
            self._finish(False)

    def _save(self) -> bool:
        try:
            self.library.save(self.result)
            return True
        except OSError:
            self.notice.tell("저장하지 못했습니다. 디스크 여유 공간과 자료 폴더의 권한을 확인해 주세요.", tone="bad")
            return False

    def _sync_notes(self) -> None:
        n = len(self.result.notes)
        self.notes_button.setText(f"알아둘 점 {n}")
        self.notes_button.setVisible(n > 0)

    # ------------------------------------------------------------ 이름 고치기

    def _names(self) -> list[str]:
        return [n for ro in self.result.rosters for n in ro.names if n]

    def _written(self) -> list[CommentaryItem]:
        """보이는 해설과 저장된 해설. 다시 만드는 중에는 둘이 다르다."""
        return list({id(c): c for c in [*self.items, *self.result.commentary]}.values())

    def ask_name(self, slot: int) -> None:
        r = self.result
        ro = r.roster_at(self._t) if r else None
        if ro is None:
            self.message.emit("이 시각에는 선수 명단이 없습니다")
            return
        places = same_name(r, ro, slot)
        d = RenameDialog(
            self, f"{team(r, self._t, side_of(slot))} {slot % TEAM_SIZE + 1}번 선수", ro.names[slot],
            [n for i, n in enumerate(ro.names) if n and i != slot],
            lambda new: [text for _, text in sentences_with(r, self._written(), places, new)],
        )
        if d.exec():
            self.fix_name(ro, slot, d.text, d.sentences.isChecked())

    def fix_name(self, ro: Roster, slot: int, new: str, sentences: bool) -> None:
        old = ro.names[slot]
        log, n = rename(self.result, self._written(), ro, slot, new, sentences)
        if old and sentences:
            self._fixed.append((old, new))
        if self._save():
            self.library.add_renames(self.result.video.fingerprint, log)
        self.board.refresh()
        self.timeline.refresh()
        self._show_items()
        self.message.emit(f"{old or '이름 모름'} → {new}" + (f" (해설 {n}개 문장도 바꿨습니다)" if n else ""))

    # ------------------------------------------------------------ 내보내기

    def ask_export(self) -> None:
        d = ExportDialog(self, self.models.settings, bool(self.items))
        if d.exec():
            self.export(d.folder, d.report.isChecked(), d.kinds.currentData() if d.srt.isChecked() else [])

    def export(self, folder: Path, report: bool, kinds: list[CommentaryKind]) -> list[Path]:
        r = self.result.model_copy(update={"commentary": self.items})
        name, out = Path(r.video.name).stem, []
        try:
            if report:
                out.append(free_path(folder, f"{name}.리포트.html"))
                write_text_atomic(out[-1], build_report(r, self.models.table()))
            if kinds:
                out.append(free_path(folder, f"{name}.해설.srt"))
                # 표시(BOM)가 없으면 한글을 깨뜨리는 재생기가 있다
                write_text_atomic(out[-1], "\ufeff" + build_srt(r, kinds))
        except OSError:
            self.notice.tell("파일을 저장하지 못했습니다. 다른 폴더를 고르거나 디스크 여유 공간을 확인해 주세요.", tone="bad")
            return []
        self.notice.tell(
            f"저장했습니다: {', '.join(p.name for p in out)}", "폴더 열기",
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))), "good",
        )
        return out

    # ------------------------------------------------------------ 끝내기

    def busy(self) -> str | None:
        return "해설 만들기" if self.task else None

    def shut(self) -> None:
        self.drop_writing()
        self.keep_place()
        self.player.unload()

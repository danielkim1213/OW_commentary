"""프로그램 창. 왼쪽 줄에서 세 화면을 오가고, 끌 때 하던 일을 정리한다."""

from __future__ import annotations

from pathlib import Path

from owc_core.match import videos_in
from owc_core.package import MANIFEST
from owc_core.schema import AnalysisResult
from owc_core.ui import theme
from owc_core.ui.icons import wear
from PySide6.QtCore import QByteArray, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QMainWindow, QMenu, QStackedWidget, QToolButton, QVBoxLayout, QWidget

from ..describe import pretty
from ..library import Library
from ..llm import LlmManager, LlmState
from ..models import Models, match_notice
from ..settings import Settings
from .common import Elided, Toast, ask, button, label
from .home import HomePage
from .look import MODES as LOOKS
from .model_page import ModelPage
from .watch import WatchPage

HOME, WATCH, MODELS = range(3)
PAGES = (("영상", "film"), ("해설 보기", "circle-play"), ("모델", "package"))
RAIL = 80


class Rail(QWidget):
    """왼쪽의 좁은 줄. 화면을 고르고, 맨 아래에서 라이트와 다크를 바꾼다."""

    currentChanged = Signal(int)  # noqa: N815 - QTabBar와 같은 이름을 쓴다
    looked = Signal(str)
    """화면 모양을 골랐다."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("rail")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setFixedWidth(RAIL)
        self._now = HOME
        self._group = QButtonGroup(self)
        self.buttons = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 12, 8, 12)
        lay.setSpacing(6)
        for i, (name, icon) in enumerate(PAGES):
            b = self._button(name, icon, f"{name} (Ctrl+{i + 1})")
            b.setCheckable(True)
            self._group.addButton(b, i)
            self.buttons.append(b)
            lay.addWidget(b)
        self.buttons[HOME].setChecked(True)
        lay.addStretch(1)
        self.look_button = self._button("화면 모양", "sun-moon", "라이트와 다크를 고릅니다")
        self.look_button.clicked.connect(self._pick_look)
        lay.addWidget(self.look_button)
        self._group.idClicked.connect(self.setCurrentIndex)

    @staticmethod
    def _button(name: str, icon: str, tip: str) -> QToolButton:
        b = QToolButton(text=name, toolTip=tip)
        b.setProperty("role", "nav")
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setFixedSize(RAIL - 16, 58)
        return wear(b, icon, "MUTED", on="TEXT", size=22, stroke=1.8)

    def _pick_look(self) -> None:
        m = self.look_menu()
        m.popup(self.look_button.mapToGlobal(QPoint(self.look_button.width() + 6, self.look_button.height() - m.sizeHint().height())))

    def look_menu(self) -> QMenu:
        m = QMenu(self)
        m.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        group = QActionGroup(m)
        for id, name, icon in LOOKS:
            on = id == theme.mode()
            a = m.addAction(f"{name}  ✓" if on else name, lambda id=id: self.looked.emit(id))
            a.setActionGroup(group)
            wear(a, icon, size=16)
        return m

    # 아래 이름은 QTabBar를 따른다

    def currentIndex(self) -> int:  # noqa: N802
        return self._now

    def setCurrentIndex(self, i: int) -> None:  # noqa: N802
        self.buttons[i].setChecked(True)
        if i != self._now:
            self._now = i
            self.currentChanged.emit(i)

    def setTabEnabled(self, i: int, on: bool) -> None:  # noqa: N802
        self.buttons[i].setEnabled(on)

    def isTabEnabled(self, i: int) -> bool:  # noqa: N802
        return self.buttons[i].isEnabled()

    def setTabToolTip(self, i: int, text: str) -> None:  # noqa: N802
        self.buttons[i].setToolTip(text or f"{PAGES[i][0]} (Ctrl+{i + 1})")


class Window(QMainWindow):
    def __init__(self, llm: LlmManager | None = None):
        super().__init__()
        self.setWindowTitle("오버워치 해설")
        self.setMinimumSize(960, 600)
        self.setAcceptDrops(True)
        self.settings = Settings.load()
        self.library, self.models = Library(), Models(self.settings)
        self.llm = llm or LlmManager()
        self.home = HomePage(self.library, self.models)
        self.watch = WatchPage(self.library, self.models, self.llm)
        self.model_page = ModelPage(self.models, self.llm)
        self._done: tuple | None = None
        """다른 화면을 보는 동안 끝난 분석. 사용자가 누르면 연다."""

        self.tabs = Rail()
        self.tabs.setTabEnabled(WATCH, False)
        self.tabs.setTabToolTip(WATCH, "영상을 먼저 열어 주세요")
        self.tabs.currentChanged.connect(self._switch)
        self.tabs.looked.connect(self.wear_look)
        self.title = Elided(role="page")
        self.job = button("", "job", tool_tip="분석 화면으로 갑니다")
        self.job.clicked.connect(self._job_clicked)
        self.job.hide()
        self.llm_state = label(role="pill")
        self.llm_state.hide()
        self.head = QWidget()
        top = QHBoxLayout(self.head)
        top.setContentsMargins(20, 8, 14, 4)
        top.setSpacing(12)
        top.addWidget(self.title, 1)
        for w in (self.llm_state, self.job, self.watch.actions, self.model_page.actions):
            top.addWidget(w)
        self.head.setFixedHeight(54)
        self.pages = QStackedWidget()
        for p in (self.home, self.watch, self.model_page):
            self.pages.addWidget(p)
        body, main = QWidget(), QWidget()
        lay = QVBoxLayout(main)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.head)
        lay.addWidget(self.pages, 1)
        lay = QHBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.tabs)
        lay.addWidget(main, 1)
        self.setCentralWidget(body)
        self.note = Toast(main)
        self._big = False
        """전체 화면으로 가기 전에 창이 최대화되어 있었는가."""

        for p in (self.home, self.watch, self.model_page):
            p.message.connect(self.say)
        self.home.opened.connect(self._opened)
        self.home.changed.connect(self._sync_job)
        self.home.models_wanted.connect(lambda: self.tabs.setCurrentIndex(MODELS))
        self.watch.again.connect(self._again)
        self.watch.locate.connect(self.home.locate)
        self.model_page.changed.connect(self._model_changed)
        self.llm.changed.connect(self._sync_llm)
        self.watch.full.connect(self.set_full)
        QShortcut(QKeySequence.StandardKey.Open, self, self.home.pick)
        for i in range(len(PAGES)):
            QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self, lambda i=i: self.tabs.isTabEnabled(i) and self.tabs.setCurrentIndex(i))
        self._switch(HOME)
        self.resize(1440, 860)
        if self.settings.window:
            self.restoreGeometry(QByteArray.fromBase64(self.settings.window.encode()))

    # ------------------------------------------------------------ 화면 바꾸기

    def _switch(self, i: int) -> None:
        self.set_full(False)
        self.pages.setCurrentIndex(i)
        self.watch.actions.setVisible(i == WATCH)
        self.model_page.actions.setVisible(i == MODELS)
        if i == HOME:
            self.home.refresh()
        elif i == MODELS:
            self.model_page.refresh()
        if i == WATCH:
            self.watch.setFocus()
        else:
            self.watch.player.pause()
        self._sync_job()
        self._title()

    def say(self, text: str) -> None:
        """아래쪽에 잠깐 알린다."""
        self.note.setText(text)

    def unexpected(self) -> None:
        """처리하지 못한 오류가 났다. 콘솔이 없으므로 화면에 짧게 알린다."""
        self.say("문제가 생겨 방금 한 일을 끝내지 못했습니다. 다시 해 보고, 계속되면 프로그램을 껐다 켜 주세요")

    def _title(self) -> None:
        r = self.watch.result
        i = self.tabs.currentIndex()
        self.title.setText(pretty(r.video.name) if r and i == WATCH else PAGES[i][0])

    def wear_look(self, mode: str) -> None:
        """라이트, 다크, Windows 설정 가운데 하나로 바꾸고 다음에도 그대로 켜지게 적어 둔다."""
        self.settings.look = mode
        self.settings.save()
        theme.set_mode(mode)

    def set_full(self, on: bool) -> None:
        """영상만 남기고 화면을 가득 채운다."""
        if on == self.watch.is_full:
            return
        if on:
            self._big = self.isMaximized()
        for w in (self.tabs, self.head):
            w.setVisible(not on)
        self.watch.set_full(on)
        self.showFullScreen() if on else self.showMaximized() if self._big else self.showNormal()
        self.watch.setFocus()

    def _opened(self, r: AnalysisResult, video: Path | None, fresh: bool) -> None:
        """연 영상을 보여준다. 방금 끝난 분석이 지금 보고 있는 화면을 빼앗지는 않는다."""
        if fresh and (self.tabs.currentIndex() != HOME or self.watch.task):
            self._done = (r, video)
            self._sync_job()
            return
        if self.watch.task and not ask(self, "해설을 만드는 중입니다", "다른 영상을 열면 만들던 해설을 멈춥니다. 열까요?", "멈추고 열기", "계속 만들기"):
            return
        self._show(r, video, fresh)

    def _show(self, r: AnalysisResult, video: Path | None, fresh: bool) -> None:
        self._done = None
        self.watch.show_result(r, video, fresh)
        self._tell_model(r, video)
        self.tabs.setTabEnabled(WATCH, True)
        self.tabs.setTabToolTip(WATCH, "")
        self.tabs.setCurrentIndex(WATCH)
        self._sync_job()
        self._title()

    def _tell_model(self, r: AnalysisResult, video: Path | None) -> None:
        """이 경기를 읽은 모델 때문에 빠진 것이 있으면 무엇을 하면 되는지 알린다."""
        text, act = match_notice(r, self.models)
        if not text or video is None or not video.is_file():
            return  # 영상을 찾으라는 안내가 먼저다
        if act == "again":
            self.watch.notice.tell(text, "다시 분석", lambda: self._again(str(video)), "warn")
        elif act:
            self.watch.notice.tell(text, "모델 화면 열기", lambda: self.tabs.setCurrentIndex(MODELS), "warn")
        else:
            self.watch.notice.tell(text, tone="warn")

    def _again(self, path: str) -> None:
        self.tabs.setCurrentIndex(HOME)
        self.home.analyze(Path(path))

    def _model_changed(self) -> None:
        self.home.refresh()
        self.watch.model_changed()
        if self.watch.result:
            self._tell_model(self.watch.result, self.watch.video)

    # ------------------------------------------------------------ 하고 있는 일

    def _sync_job(self) -> None:
        """다른 화면에 있을 때 분석이 얼마나 됐는지, 끝났는지 알려 준다."""
        if self._done:
            self.job.setText("분석이 끝났습니다 · 열기")
        else:
            self.job.setText(f"분석 중 {self.home.progress:.0%}")
        self.job.setVisible(bool(self._done) or (self.home.analysis is not None and self.tabs.currentIndex() != HOME))

    def _job_clicked(self) -> None:
        if self._done:
            r, video = self._done
            self._opened(r, video, False)
        else:
            self.tabs.setCurrentIndex(HOME)

    def _sync_llm(self) -> None:
        s = self.llm.state
        self.llm_state.setText(f"해설 모델 {s.value}")
        self.llm_state.setVisible(s in (LlmState.STARTING, LlmState.ON))

    # ------------------------------------------------------------ 끌어다 놓기

    def dragEnterEvent(self, e) -> None:  # noqa: N802
        if any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()
            self.home.drop.show_hot(True)

    def dragLeaveEvent(self, e) -> None:  # noqa: N802
        self.home.drop.show_hot(False)
        super().dragLeaveEvent(e)

    def dropEvent(self, e) -> None:  # noqa: N802
        self.home.drop.show_hot(False)
        paths = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            e.acceptProposedAction()
            # 놓은 쪽 프로그램이 기다리지 않게 먼저 끝내고 연다
            QTimer.singleShot(0, lambda: self.take(paths))

    def take(self, paths: list[Path]) -> None:
        """놓은 것이 패키지 폴더면 모델로 가져오고, 영상 하나면 열고, 여러 시점이 든 폴더나 여러 영상이면 한 경기로 합친다."""
        first = paths[0]
        if first.is_dir():
            if (first / MANIFEST).is_file():
                self.tabs.setCurrentIndex(MODELS)
                self.model_page.bring(first)
                return
            paths = videos_in(first)
            if not paths:
                self.say(f"{first.name} 폴더에 영상이 없습니다")
                return
        self.tabs.setCurrentIndex(HOME)
        self.home.open_paths(paths)

    # ------------------------------------------------------------ 끝내기

    def closeEvent(self, e) -> None:  # noqa: N802
        work = [x for x in (p.busy() for p in (self.home, self.watch, self.model_page)) if x]
        if work and not ask(self, "아직 하는 일이 있습니다", f"{', '.join(work)} 중입니다. 지금 끄면 여기서 멈춥니다.", "멈추고 끄기", "계속하기", danger=True):
            e.ignore()
            return
        self.set_full(False)
        self.settings.window = bytes(self.saveGeometry().toBase64()).decode()
        self.settings.save()
        self.hide()
        # 분석 프로세스와 해설 모델 서버가 남지 않게 끝날 때까지 기다린다
        for p in (self.home, self.watch, self.model_page):
            p.shut()
        self.llm.stop()
        super().closeEvent(e)

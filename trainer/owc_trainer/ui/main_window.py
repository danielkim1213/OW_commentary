"""학습 프로그램의 큰 창. 왼쪽 목록에서 화면을 고르면 그때 불러온다."""

from __future__ import annotations

import logging

from owc_core.ui import theme
from owc_core.ui.tasks import Task
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMainWindow, QStackedWidget, QWidget

from ..store import Store
from .common import Line, Toast, ask, button, column, empty_state, label
from .flow import Flow, gather
from .keys import show_keys
from .pages import PAGES, Page, load_page
from .sidebar import Sidebar

log = logging.getLogger("owc")
ROOMY = 1300
"""창이 이보다 좁으면 옆 목록을 접는다."""
MODE_KEY, SIDE_KEY = "look", "side"


class NotReady(Page):
    """아직 없거나 열지 못한 화면 대신 보여준다."""

    def __init__(self, store: Store, name: str, broken: bool, retry):
        super().__init__(store)
        text = "여는 중에 문제가 생겼습니다. 다른 화면은 그대로 쓸 수 있습니다." if broken else "아직 만들고 있는 화면입니다. 다른 화면은 그대로 쓸 수 있습니다."
        self.setLayout(column(empty_state("circle-alert", f"{name} 화면은 준비 중입니다", text, button("다시 열기", retry, icon="refresh-cw"))))


class MainWindow(QMainWindow):
    def __init__(self, store: Store):
        super().__init__()
        self.store = store
        self.pages: dict[str, Page] = {}
        self.current: str | None = None
        self.setWindowTitle("오버워치 해설 학습")
        self.setMinimumSize(1100, 640)
        room = self.screen().availableSize()
        self.resize(min(1500, room.width()), min(920, room.height() - 40))

        self.side = Sidebar([n for n, _ in PAGES])
        self.nav = self.side.nav
        self.nav.currentTextChanged.connect(self._picked)
        self.side.mode_picked.connect(self.set_mode)
        self.side.folded.connect(self._fold)
        self.stack = QStackedWidget()
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.side)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(box)
        self.running = self.side.running
        self.side.wanted.connect(self.open)
        self.toast = Toast(self)
        for i, (name, _) in enumerate(PAGES, 1):
            QShortcut(QKeySequence(f"Ctrl+{i}"), self, lambda n=name: self.open(n))
        for keys, fn in (("F1", self.show_keys), ("?", self.show_keys), ("Ctrl+\\", lambda: self._fold(not self.nav.small))):
            QShortcut(QKeySequence(keys), self, fn)

        # 다른 화면을 보고 있어도 뒤에서 무엇이 도는지 알 수 있게 한다
        self._watch = QTimer(self, interval=1000)
        self._watch.timeout.connect(self._show_running)
        self._watch.start()
        self._jobs: list[str] = []
        self._ticks = 0
        self.flow: Flow | None = None
        self._count = Line(self, latest=True)
        self._backup = Task(lambda _say, _cancel: store.daily_backup(), self)
        self._backup.failed.connect(lambda _: self.say("오늘 사본을 만들지 못했습니다. 디스크에 빈 공간이 있는지 확인해 주세요", 0))
        self._backup.start()
        self._fit_side()
        self.open(PAGES[0][0])

    # ------------------------------------------------------------ 화면 바꾸기

    def open(self, name: str, video: str = "") -> bool:
        """화면을 바꾼다. 지금 화면이 아직 넘어가면 안 된다고 하면 그대로 두고 False."""
        targets = dict(PAGES)
        if name not in targets:
            log.warning("없는 화면: %s", name)
            return False
        now = self.pages.get(self.current) if self.current else None
        if name != self.current and now is not None and not self._try(now.leave, True):
            self._mark(self.current)
            return False
        page = self.pages.get(name) or self._load(name, targets[name])
        self.current = name
        self._mark(name)
        self.stack.setCurrentWidget(page)
        self._try(lambda: page.enter(video or None), None)
        self.recount()
        return True

    def _picked(self, name: str) -> None:
        if name and name != self.current:
            self.open(name)

    def _mark(self, name: str) -> None:
        self.nav.blockSignals(True)
        self.nav.setCurrentRow([n for n, _ in PAGES].index(name))
        self.nav.blockSignals(False)

    def _load(self, name: str, target: str) -> Page:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            page = load_page(target)(self.store)
        except Exception as e:  # noqa: BLE001 - 화면 하나가 잘못돼도 나머지는 쓸 수 있어야 한다
            missing = isinstance(e, ModuleNotFoundError) and e.name is not None and target.startswith(e.name)
            log.log(logging.INFO if missing else logging.ERROR, "화면을 열지 못함: %s", target, exc_info=not missing)
            page = NotReady(self.store, name, not missing, lambda: self._reload(name))
        finally:
            QApplication.restoreOverrideCursor()
        page.message.connect(self.say)
        page.go.connect(self.open)
        self.pages[name] = page
        self.stack.addWidget(page)
        return page

    def _reload(self, name: str) -> None:
        old = self.pages.pop(name)
        self.current = None
        self.open(name)
        self.stack.removeWidget(old)
        old.deleteLater()

    def _try(self, fn, otherwise):
        """화면 쪽 코드의 오류가 창 전체를 막지 않게 한다."""
        try:
            return fn()
        except Exception:  # noqa: BLE001
            log.exception("화면 오류: %s", self.current)
            self.say("이 화면에서 문제가 생겼습니다. 다른 화면에 갔다가 다시 와 보세요")
            return otherwise

    # ------------------------------------------------------------ 모양

    def set_mode(self, mode: str) -> None:
        """라이트, 다크, Windows 설정 따라가기. 다음에 켤 때도 남는다."""
        theme.set_mode(mode)
        self.side.show_mode(theme.mode())
        self.store.set_setting(MODE_KEY, theme.mode())

    def _fold(self, on: bool) -> None:
        self.store.set_setting(SIDE_KEY, "closed" if on else "open")
        self.side.set_small(on)

    def _fit_side(self) -> None:
        """사용자가 접거나 편 적이 없으면 창의 너비에 맞춘다."""
        want = self.store.setting(SIDE_KEY)
        small = want == "closed" if want else self.width() < ROOMY
        if small != self.nav.small:
            self.side.set_small(small)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._fit_side()
        self.toast.place()

    def show_keys(self) -> None:
        page = self.pages.get(self.current)
        both = ("어디서나", [(f"Ctrl+1 ~ {len(PAGES)}", "화면 바꾸기"), ("Ctrl+\\", "옆 목록 접고 펴기"), ("F1 ?", "이 안내 보기")])
        show_keys(self, self.current or "", [*(page.KEYS if page else []), both])

    # ------------------------------------------------------------ 알림과 끝내기

    def say(self, text: str, ms: int = 8000) -> None:
        """창 위쪽에 잠깐 알린다. ms가 0이면 다음 알림이 올 때까지 둔다."""
        self.toast.show_text(text, ms)

    def recount(self) -> None:
        """작업이 어디까지 왔는지 뒤에서 다시 센다."""
        self._count.add(lambda: gather(self.store), self._counted)

    def _counted(self, flow: Flow) -> None:
        self.flow = flow
        self.side.show_flow(flow)
        for p in self.pages.values():
            self._try(lambda p=p: p.show_flow(flow), None)

    def jobs(self) -> list[str]:
        return [j for p in self.pages.values() if (j := self._try(p.busy, None))]

    def _show_running(self) -> None:
        jobs = self.jobs()
        done = next((x for p in self.pages.values() if (x := self._try(p.progress, None)) is not None), None) if jobs else None
        self.side.show_jobs(jobs, done)
        self._ticks += 1
        # 화면을 옮기지 않고 승인만 이어 가도 다음 할 일이 따라오게 한다
        if len(jobs) < len(self._jobs) or (self._ticks % 10 == 0 and self.isActiveWindow()):
            self.recount()
        self._jobs = jobs

    def closeEvent(self, e: QCloseEvent) -> None:  # noqa: N802
        now = self.pages.get(self.current) if self.current else None
        if now is not None and not self._try(now.leave, True):
            e.ignore()
            return
        jobs = self.jobs()
        text = f"{', '.join(jobs)} 작업이 아직 끝나지 않았습니다.\n지금 끄면 여기서 멈추고, 다음에 처음부터 다시 해야 합니다."
        if jobs and not ask(self, "작업이 돌고 있습니다", text, "멈추고 끄기", "계속하기"):
            e.ignore()
            return
        self._watch.stop()
        if jobs:
            self.say("작업을 멈추는 중입니다", 0)
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            self.repaint()
        for p in self.pages.values():
            self._try(p.stop, None)
        self._count.stop()
        self._backup.wait(60000)
        if jobs:
            QApplication.restoreOverrideCursor()
        super().closeEvent(e)


__all__ = ["MainWindow", "NotReady", "label"]

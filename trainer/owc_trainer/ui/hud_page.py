"""화면 인식 화면. 분석한 영상에서 그림을 모아 사람이 정답을 승인하고, 그것으로 인식기를 가르친다."""

from __future__ import annotations

from owc_core.ui.tasks import Task
from PySide6.QtWidgets import QTabWidget, QWidget

from .. import collect
from ..labels import UltLabel
from ..store import Store, VideoItem
from .common import button, column, emphasize, label, thin_bar
from .hero_panel import HeroPanel
from .hero_table import HeroTablePanel
from .look import EDGE, SPACE
from .pages import Page, header
from .ult_panel import UltPanel


class HudPage(Page):
    KEYS = [
        ("궁극기 % 고치기", [
            ("↑ ↓ ← →", "그림 옮겨 다니기"), ("0 ~ 9", "바른 숫자 넣기. 한 자리면 이어서 Enter"), ("R", "준비 완료"), ("A", "쓰는 중"), ("X", "읽을 수 없음"),
            ("Del", "버리기"), ("Backspace", "쓰던 숫자 지우기, 승인 풀기"), ("Enter", "나머지 모두 승인"), ("PgUp PgDn", "앞뒤 묶음"), ("Ctrl+Z", "되돌리기"),
        ]),
        ("영웅 초상화", [("Enter", "닮은 영웅으로 승인"), ("Del", "짚은 그림 빼기"), ("Ctrl+Z", "되돌리기")]),
    ]

    def __init__(self, store: Store, parent: QWidget | None = None):
        super().__init__(store, parent)
        self._task: Task | None = None
        self.ult, self.hero, self.heroes = UltPanel(store), HeroPanel(store), HeroTablePanel(store)
        self.tabs = QTabWidget()
        for w, name in ((self.ult, "궁극기 %"), (self.hero, "영웅 초상화"), (self.heroes, "영웅 자료표")):
            self.tabs.addTab(w, name)
            w.message.connect(self.message)
            w.layout().setContentsMargins(0, SPACE, 0, 0)
        self.tabs.currentChanged.connect(self._tab)
        self._last: QWidget = self.ult
        self.hero.add_hero.connect(self._add_hero)
        self.gather = button("", self.collect, icon="images")
        self.stop_button = button("취소", lambda: self._task and self._task.cancel())
        self.bar = thin_bar()
        self.bar.setFixedWidth(160)
        self.work = label("", "small")
        for w in (self.stop_button, self.bar):
            w.hide()
        top = header("화면 인식", "모은 그림의 값을 확인하면 화면을 더 정확히 읽습니다", self.work, self.bar, self.stop_button, self.gather)
        self.setLayout(column(top, self.tabs))
        self.layout().setContentsMargins(EDGE, 14, EDGE, 16)
        self.layout().setStretchFactor(self.tabs, 1)

    # ------------------------------------------------------------ 화면 규격

    def enter(self, video: str | None = None) -> None:
        self._show_gather()
        self._last = self.tabs.currentWidget()
        self._last.enter()
        if self._last is self.ult:
            self.ult.grid.setFocus()

    def leave(self) -> bool:
        self.hero.reflect()
        return True

    def busy(self) -> str | None:
        if self.ult.training:
            return "궁극기 인식기 학습"
        return "그림 모으기" if self._task is not None else None

    def progress(self) -> float | None:
        w = self.ult.bar if self.ult.training else self.bar if self._task is not None else None
        return w.value() / w.maximum() if w is not None else None

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task.wait(60000)
        self.ult.stop()
        self.hero.stop()

    def _tab(self) -> None:
        if self._last is self.hero:
            self.hero.reflect()
        self._last = self.tabs.currentWidget()
        self._last.enter()

    def _add_hero(self) -> None:
        self.tabs.setCurrentWidget(self.heroes)
        self.heroes.add()

    # ------------------------------------------------------------ 그림 모으기

    def _videos(self) -> tuple[list[VideoItem], bool]:
        """그림을 모을 영상과, 처음 모으는 영상인지. 새 영상이 없으면 이미 모은 영상에서 더 모은다."""
        done = [v for v in self.store.videos() if self.store.analysis_path(v.id).is_file()]
        new = [v for v in done if not self.store.docs.count(UltLabel.KIND, v.id)]
        return new or done, bool(new)

    def _show_gather(self) -> None:
        videos, new = self._videos()
        self.gather.setText(f"그림 모으기 (새 영상 {len(videos)}개)" if new else "그림 더 모으기")
        emphasize(self.gather, "primary" if new else "")
        self.gather.setEnabled(bool(videos) and self._task is None)
        self.gather.setToolTip("" if videos else "영상 화면에서 화면 분석을 먼저 해 주세요")

    def collect(self) -> None:
        videos, _ = self._videos()
        if self._task is not None or not videos:
            return
        guesser = collect.Guesser(self.store)

        def work(say, cancel):
            n = m = 0
            lost = []
            for i, v in enumerate(videos):
                if not v.path.is_file():
                    lost.append(v.title)
                    continue
                a, b = collect.collect(self.store, v, guesser, lambda x, _s: say((i + x) / len(videos), v.title), cancel)  # noqa: B023
                n, m = n + a, m + b
            return n, m, lost

        self._task = t = Task(work, self)
        t.progress.connect(self._collected_some)
        t.done.connect(self._collected)
        t.failed.connect(lambda _: self.message.emit("그림을 모으다가 멈췄습니다. 영상 화면에서 영상이 열리는지 확인해 주세요"))
        t.cancelled.connect(lambda: self.message.emit("그림 모으기를 멈췄습니다. 그때까지 끝난 영상의 그림은 남아 있습니다"))
        t.finished.connect(self._collect_over)
        self.bar.setValue(0)
        for w in (self.stop_button, self.bar):
            w.show()
        self.gather.hide()
        t.start()

    def _collected_some(self, x: float, name: str) -> None:
        self.bar.setValue(round(x * 1000))
        self.work.setText(f"모으는 중: {name if len(name) <= 24 else name[:23] + '…'}")

    def _collected(self, got: tuple[int, int, list[str]]) -> None:
        n, m, lost = got
        text = f"궁극기 칸 {n}장과 초상화 {m}장을 모았습니다" if n or m else "더 모을 만한 새 그림이 없습니다"
        self.message.emit(text + (f". 파일이 없는 영상 {len(lost)}개는 건너뛰었습니다" if lost else ""))

    def _collect_over(self) -> None:
        self._task = None
        self.work.setText("")
        for w in (self.stop_button, self.bar):
            w.hide()
        self.gather.show()
        self._show_gather()
        self.tabs.currentWidget().enter()

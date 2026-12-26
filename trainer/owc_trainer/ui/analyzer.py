"""영상 분석을 줄 세워 한 번에 하나씩 돌린다. 여러 개를 함께 돌리면 서로 느려지기만 한다."""

from __future__ import annotations

import time

from owc_core.ui.tasks import Task
from PySide6.QtCore import QObject, Signal

from .. import library
from ..store import Store


class Analyzer(QObject):
    changed = Signal()
    """줄이나 지금 하는 영상이 바뀌었다."""
    progressed = Signal()
    finished = Signal(str, str)
    """(영상 id, 실패한 이유). 잘 끝났으면 이유는 빈 글자."""

    def __init__(self, store: Store, parent: QObject | None = None):
        super().__init__(parent)
        self.store = store
        self.waiting: list[str] = []
        self.now: str | None = None
        self.done, self.doing = 0.0, ""
        self.failed: dict[str, str] = {}
        self._task: Task | None = None
        self._clock: tuple[float, float] | None = None

    def add(self, ids: list[str]) -> None:
        """이미 돌고 있는 영상을 다시 넣으면 멈추고 처음부터 다시 한다. 틀을 새로 맞췄을 때 필요하다."""
        for i in ids:
            self.failed.pop(i, None)
            if i not in self.waiting:
                self.waiting.append(i)
            if i == self.now:
                self._task.cancel()
        self._next()
        self.changed.emit()

    def cancel(self, id: str) -> None:
        if id in self.waiting:
            self.waiting.remove(id)
        if id == self.now:
            self._task.cancel()
            self.doing = "멈추는 중"
        self.changed.emit()

    def cancel_all(self) -> None:
        self.waiting.clear()
        if self.now:
            self.cancel(self.now)

    def stop(self) -> None:
        self.waiting.clear()
        if self._task is not None:
            self._task.cancel()
            self._task.wait(120000)

    @property
    def left(self) -> float | None:
        """남은 시간(초). 아직 어림할 수 없으면 None."""
        if self._clock is None:
            return None
        (t0, x0), t = self._clock, time.monotonic()
        return (t - t0) * (1 - self.done) / (self.done - x0) if t - t0 >= 3 and self.done - x0 >= 0.02 else None

    def _next(self) -> None:
        if self._task is not None or not self.waiting:
            return
        self.now, self.done, self.doing, self._clock = self.waiting.pop(0), 0.0, "준비하는 중", None
        id = self.now
        self._task = t = Task(lambda say, cancel: library.run_analysis(self.store, id, say, cancel) and None, self)
        t.progress.connect(self._progress)
        t.done.connect(lambda _: self.finished.emit(id, ""))
        t.failed.connect(lambda why: self._fail(id, why))
        t.finished.connect(self._finished)
        t.start()

    def _progress(self, x: float, text: str) -> None:
        # 틀을 맞추는 앞부분은 속도가 달라서, 화면을 읽기 시작한 때부터 시간을 잰다
        if self._clock is None and x >= 0.08:
            self._clock = time.monotonic(), x
        self.done, self.doing = x, text
        self.progressed.emit()

    def _fail(self, id: str, why: str) -> None:
        self.failed[id] = why
        self.finished.emit(id, why)

    def _finished(self) -> None:
        t, self._task, self.now = self._task, None, None
        t.deleteLater()
        self._next()
        self.changed.emit()

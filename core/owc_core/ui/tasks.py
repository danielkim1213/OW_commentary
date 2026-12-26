"""오래 걸리는 일을 화면을 멈추지 않고 처리한다."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, QThread, Signal

from ..analyze import Cancelled

log = logging.getLogger("owc")


class _Runner(QThread):
    progress = Signal(float, str)
    ok = Signal(object)
    error = Signal(object)
    cancelled = Signal()

    def __init__(self, fn: Callable, parent: QObject | None):
        super().__init__(parent)
        self.fn = fn
        self.cancel = threading.Event()

    def run(self) -> None:
        try:
            out = self.fn(lambda x, s="": self.progress.emit(float(x), s), self.cancel)
        except Cancelled:
            self.cancelled.emit()
        except Exception as e:  # noqa: BLE001 - 어떤 오류든 화면에 알린다
            if self.cancel.is_set():
                self.cancelled.emit()
                return
            log.exception("작업 실패")
            self.error.emit(e)
        else:
            self.ok.emit(out)


class Task(QObject):
    """작업 하나. fn(progress, cancel)은 다른 스레드에서 돌고, 신호는 모두 화면 스레드로 온다.

    fn 안에서 위젯을 건드리면 안 된다. progress(0~1, 설명)로 진행 상황을 알리고,
    cancel이 켜지면 analyze.Cancelled를 일으켜 멈춘다.
    """

    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    finished = Signal()
    """성공, 실패, 취소 어느 쪽이든 마지막에 한 번."""

    def __init__(self, fn: Callable, parent: QObject | None = None):
        super().__init__(parent)
        self._r = _Runner(fn, self)
        self._r.progress.connect(self.progress)
        self._r.ok.connect(self.done)
        self._r.error.connect(lambda e: self.failed.emit(str(e) or type(e).__name__))
        self._r.cancelled.connect(self.cancelled)
        self._r.finished.connect(self.finished)

    def start(self) -> "Task":
        self._r.start()
        return self

    def cancel(self) -> None:
        self._r.cancel.set()

    @property
    def running(self) -> bool:
        return self._r.isRunning()

    def wait(self, ms: int = 10000) -> bool:
        """창을 닫기 전에 부른다. 시간 안에 끝나면 True."""
        return self._r.wait(ms)

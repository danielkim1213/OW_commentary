"""영상 목록에 보여줄 작은 그림. 한 번 만든 그림은 자료 폴더의 cache/thumbs에 두고 다시 쓴다."""

from __future__ import annotations

import threading
from pathlib import Path

from owc_core.analyze import Cancelled, Progress
from owc_core.paths import sub
from owc_core.ui.tasks import Task
from owc_core.video import FrameGrabber, VideoError
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QImage, QPixmap

from .library import Entry

WIDTH, HEIGHT = 640, 360
AT = 0.3
"""영상의 이만큼 지난 곳에서 한 장 꺼낸다. 앞부분은 검은 화면이나 제목일 때가 많다."""


class Thumbs(QObject):
    ready = Signal(str)
    """이 영상의 그림이 생겼다."""

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._pics: dict[str, QPixmap | None] = {}
        """None은 만들 수 없는 영상이다. 이번에는 다시 해 보지 않는다."""
        self._todo: list[tuple[str, str, float]] = []
        self._task: Task | None = None

    @staticmethod
    def file(fingerprint: str) -> Path:
        return sub("cache", "thumbs") / f"{fingerprint}.jpg"

    def get(self, e: Entry) -> QPixmap | None:
        """지금 있는 그림. 없으면 뒤에서 만들기 시작하고 None을 돌려준다."""
        fp = e.fingerprint
        if fp in self._pics:
            return self._pics[fp]
        if any(fp == x[0] for x in self._todo):
            return None
        pm = QPixmap(str(self.file(fp)))
        if not pm.isNull():
            self._pics[fp] = pm
            return pm
        if not e.missing:
            self._todo.append((fp, e.path, e.duration))
            self._next()
        return None

    def forget(self, fingerprint: str) -> None:
        self._pics.pop(fingerprint, None)
        self.file(fingerprint).unlink(missing_ok=True)

    def _next(self) -> None:
        if self._task or not self._todo:
            return
        fp, path, duration = self._todo[0]

        def work(_progress: Progress, cancel: threading.Event) -> None:
            if cancel.is_set():
                raise Cancelled()
            _make(Path(path), duration * AT, self.file(fp))

        def end(ok: bool) -> None:
            self._task = None
            self._todo.pop(0)
            pm = QPixmap(str(self.file(fp))) if ok else QPixmap()
            self._pics[fp] = None if pm.isNull() else pm
            if ok:
                self.ready.emit(fp)
            self._next()

        t = self._task = Task(work, self)
        t.done.connect(lambda _: end(True))
        t.failed.connect(lambda _why: end(False))
        t.finished.connect(t.deleteLater)
        t.start()

    def stop(self) -> None:
        self._todo.clear()
        if t := self._task:
            t.blockSignals(True)
            t.cancel()
            t.wait(10000)
            self._task = None


def _make(path: Path, t: float, out: Path) -> None:
    with FrameGrabber(path) as g:
        img = g.at(t)
    h, w = img.shape[:2]
    pic = QImage(img.tobytes(), w, h, 3 * w, QImage.Format.Format_BGR888).scaled(
        WIDTH, HEIGHT, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation,
    )
    if not pic.copy((pic.width() - WIDTH) // 2, (pic.height() - HEIGHT) // 2, WIDTH, HEIGHT).save(str(out), "JPG", 88):
        raise VideoError(f"그림을 저장하지 못했습니다: {out.name}")

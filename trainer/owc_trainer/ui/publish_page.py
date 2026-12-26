"""비교와 발행 화면."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QTabWidget, QWidget

from .common import column
from .look import EDGE
from .pages import Page, header
from .train_compare import ComparePanel
from .train_release import ReleasePanel

if TYPE_CHECKING:
    from ..store import Store


class PublishPage(Page):
    KEYS = [("비교", [("1", "왼쪽이 낫다"), ("2", "오른쪽이 낫다"), ("3", "비슷하다"), ("4", "둘 다 별로")])]

    def __init__(self, store: "Store", parent: QWidget | None = None):
        super().__init__(store, parent)
        self.compare, self.release = ComparePanel(store), ReleasePanel(store)
        for p in (self.compare, self.release):
            p.message.connect(self.message)
        self.release.go.connect(self.go)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.compare, "비교")
        self.tabs.addTab(self.release, "발행")
        self.setLayout(column(header("비교와 발행", "두 모델의 문장을 견주어 보고, 쓸 것을 묶어 클라이언트에 내놓습니다"), self.tabs))
        self.layout().setContentsMargins(EDGE, 14, EDGE, 16)
        self.layout().setStretch(1, 1)

    def enter(self, video: str | None = None) -> None:
        self.compare.enter()
        self.release.enter()

    def busy(self) -> str | None:
        return "모델 패키지 발행" if self.release.busy else "비교할 문장 만들기" if self.compare.busy else None

    def progress(self) -> float | None:
        w = self.release.bar if self.release.busy else self.compare.bar if self.compare.busy else None
        return w.value() / w.maximum() if w is not None else None

    def stop(self) -> None:
        if self.compare.busy:
            self.compare.task.cancel()
            self.compare.task.wait(180_000)
        if self.release.busy:
            self.release.task.wait(120_000)

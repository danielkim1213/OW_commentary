"""학습 프로그램의 화면 목록. 화면을 추가할 때는 PAGES에 한 줄만 더한다."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QWidget

from .common import column, label, row

if TYPE_CHECKING:
    from ..store import Store
    from .flow import Flow
    from .keys import Keys

PAGES: list[tuple[str, str]] = [
    ("영상", "owc_trainer.ui.library_page:LibraryPage"),
    ("화면 인식", "owc_trainer.ui.hud_page:HudPage"),
    ("받아쓰기", "owc_trainer.ui.transcript_page:TranscriptPage"),
    ("해설 검수", "owc_trainer.ui.review_page:ReviewPage"),
    ("학습", "owc_trainer.ui.train_page:TrainPage"),
    ("비교와 발행", "owc_trainer.ui.publish_page:PublishPage"),
]


def header(title: str, about: str, *actions) -> QHBoxLayout:
    """화면 맨 위. 왼쪽에 이름과 하는 일 한 줄, 오른쪽에 주요 단추."""
    lay = row(column(label(title, "page"), label(about, "small"), spacing=0), 1, *actions)
    lay.setContentsMargins(0, 0, 0, 2)
    return lay


class Page(QWidget):
    """왼쪽 목록에서 고르는 화면 하나. 모든 화면이 같은 저장소를 함께 쓴다."""

    message = Signal(str)
    """창 위쪽에 잠깐 띄울 말."""
    go = Signal(str, str)
    """(화면 이름, 영상 id) 다른 화면으로 옮겨 달라는 요청. 예: go.emit("받아쓰기", video.id)"""
    KEYS: "Keys" = []
    """F1을 누르면 보여줄 단축키."""

    def __init__(self, store: "Store", parent: QWidget | None = None):
        super().__init__(parent)
        self.store = store

    def enter(self, video: str | None = None) -> None:
        """화면이 보일 때마다 불린다. 다른 화면에서 바뀐 내용을 여기서 다시 읽는다. video가 있으면 그 영상을 고른다."""

    def leave(self) -> bool:
        """다른 화면으로 넘어가기 전에 불린다. 아직 넘어가면 안 될 때만 False."""
        return True

    def busy(self) -> str | None:
        """프로그램을 끄면 끊기는 작업이 돌고 있으면 그 이름. 창을 닫기 전에 사용자에게 물어본다."""
        return None

    def progress(self) -> float | None:
        """돌고 있는 작업이 얼마나 됐는지(0~1). 알 수 없으면 None."""
        return None

    def show_flow(self, flow: "Flow") -> None:
        """전체 작업이 어디까지 왔는지 새로 셀 때마다 불린다."""

    def stop(self) -> None:
        """프로그램을 끝낼 때 불린다. 돌고 있는 작업을 멈추고 끝날 때까지 기다린다."""


def load_page(target: str) -> type[Page]:
    module, name = target.split(":")
    return getattr(import_module(module), name)

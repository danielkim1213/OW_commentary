"""해설 모델 서버 관리자. 이 프로그램에서 서버를 켜고 끄는 곳은 여기뿐이다."""

from __future__ import annotations

import threading
from collections.abc import Callable
from enum import Enum

from owc_core.analyze import Cancelled
from owc_core.commentary.server import PRESETS, LlamaServer, LlmError
from PySide6.QtCore import QObject, Signal

from .models import Writer


class LlmState(Enum):
    OFF = "꺼짐"
    STARTING = "켜는 중"
    ON = "켜짐"
    FAILED = "켜지 못함"


class LlmManager(QObject):
    changed = Signal()
    """상태가 바뀌었다. 다른 스레드에서도 일어나지만 화면에는 화면 스레드에서 전달된다."""

    def __init__(self, make: Callable[..., LlamaServer] = LlamaServer, parent: QObject | None = None):
        super().__init__(parent)
        self._make = make
        self._server: LlamaServer | None = None
        self._key: tuple | None = None
        self._lock = threading.Lock()
        self.state = LlmState.OFF
        self.detail = ""
        """켜져 있으면 실행 방식, 켜지 못했으면 이유와 할 일."""
        self.writing = False
        """해설을 만드는 중인가. 이때는 다른 화면에서 켜거나 끄지 못하게 한다."""

    def start(self, writer: Writer, preset: str | None, cancel: threading.Event) -> LlamaServer:
        """켜질 때까지 기다린다. 오래 걸리므로 다른 스레드에서 부른다. 같은 모델이 켜져 있으면 그대로 쓴다."""
        key = (writer.model, writer.mmproj, preset)
        if self._server and self._server.running and self._key == key:
            return self._server
        self.stop()
        server = self._make(writer.model, writer.mmproj, next((p for p in PRESETS if p.id == preset), None))
        with self._lock:
            self._server, self._key = server, key
        self._set(LlmState.STARTING, writer.label)
        try:
            server.start(cancel=cancel)
        except LlmError as e:
            server.stop()
            if cancel.is_set():
                self._set(LlmState.OFF)
                raise Cancelled() from e
            self._set(LlmState.FAILED, explain_llm(str(e)))
            raise
        except Exception as e:
            # 실행 파일이 막히는 등 다른 오류에도 '켜는 중'에 머물거나 서버가 남지 않게 한다
            server.stop()
            self._set(LlmState.FAILED, explain_llm(str(e)))
            raise LlmError(str(e)) from e
        if cancel.is_set():
            self.stop()
            raise Cancelled()
        self._set(LlmState.ON, server.preset.label if server.preset else "")
        return server

    def stop(self) -> None:
        """끈다. 답을 기다리던 요청은 오류로 끝난다. 어느 스레드에서 불러도 된다."""
        with self._lock:
            server, self._server, self._key = self._server, None, None
        if server:
            server.stop()
        if self.state is not LlmState.OFF:
            self._set(LlmState.OFF)

    def _set(self, state: LlmState, detail: str = "") -> None:
        self.state, self.detail = state, detail
        self.changed.emit()


def explain_llm(why: str) -> str:
    """서버 오류를 사용자가 할 수 있는 일로 바꾼다."""
    if "파일이 없습니다" in why:
        return "해설 모델 파일을 찾을 수 없습니다. 모델 화면에서 다른 버전을 고르거나 다시 가져와 주세요."
    if why.count("실행 파일 없음") and "바로 꺼졌" not in why and "준비되지" not in why:
        return "해설 모델 실행 프로그램(llama.cpp)이 없습니다. 자료 폴더의 tools 안에 llama-cuda나 llama-vulkan 폴더를 넣어 주세요."
    if "준비되지 않았습니다" in why:
        return "해설 모델이 제시간에 켜지지 않았습니다. 다른 프로그램을 닫고 다시 하거나, 더 작은 모델이나 규칙 해설을 골라 주세요."
    if "바로 꺼졌습니다" in why:
        return "해설 모델이 켜지다가 꺼졌습니다. 그래픽 메모리가 모자랄 때 자주 생깁니다. 게임을 끄고 다시 하거나, 더 작은 모델이나 규칙 해설을 골라 주세요."
    return "해설 모델을 쓰지 못했습니다. 다시 해 보거나 규칙 해설을 골라 주세요."

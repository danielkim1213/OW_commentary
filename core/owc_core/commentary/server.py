"""해설 모델을 이 PC에서 돌리는 llama.cpp 서버 관리."""

from __future__ import annotations

import ctypes
import secrets
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from ..paths import sub, tools_dir

CTX = 6144


class LlmError(RuntimeError):
    """해설 모델을 켜거나 쓰지 못할 때."""


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    tool: str
    args: tuple[str, ...] = ()

    @property
    def exe(self) -> Path:
        return tools_dir() / self.tool / "llama-server.exe"


# RTX 3050 4GB에서 Qwen3.5-4B로 잰 값: 자동 배치는 VRAM 2.3GB에 장면 3장 6.3초,
# 모두 GPU에 올리면 VRAM 3.0GB에 장면 3장 13.5초였다. 이미지를 넣으면 자동 배치가 더 빠르다.
PRESETS = (
    Preset("cuda", "NVIDIA GPU", "llama-cuda"),
    Preset("vulkan", "다른 GPU (Vulkan)", "llama-vulkan"),
    Preset("cpu", "CPU만 사용 (느림)", "llama-vulkan", ("-ngl", "0", "-dev", "none", "--no-mmproj-offload")),
)


class LlamaServer:
    """모델 하나를 켜 두고 대화를 주고받는다. with 문으로 쓰면 끝날 때 꺼진다."""

    def __init__(self, model: Path, mmproj: Path | None = None, preset: Preset | None = None, ctx: int = CTX):
        self.model, self.mmproj, self.ctx = Path(model), Path(mmproj) if mmproj else None, ctx
        self.preset = preset
        """켜진 뒤에는 실제로 쓰고 있는 설정."""
        self._proc: subprocess.Popen | None = None
        self._client: httpx.Client | None = None
        self._job: int | None = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, timeout: float = 150.0, cancel: threading.Event | None = None) -> None:
        """설정을 정하지 않았으면 GPU부터 차례로 시도한다."""
        if self.running:
            return
        if not self.model.is_file():
            raise LlmError(f"해설 모델 파일이 없습니다: {self.model}")
        errors = []
        for p in (self.preset,) if self.preset else PRESETS:
            if not p.exe.is_file():
                errors.append(f"{p.label}: 실행 파일 없음")
                continue
            try:
                self._launch(p, timeout, cancel)
                self.preset = p
                return
            except LlmError as e:
                errors.append(f"{p.label}: {e}")
                self.stop()
                if cancel is not None and cancel.is_set():
                    break
        raise LlmError("해설 모델을 켜지 못했습니다. " + " / ".join(errors))

    def _launch(self, p: Preset, timeout: float, cancel: threading.Event | None) -> None:
        port, key = _free_port(), secrets.token_hex(16)
        cmd = [
            str(p.exe), "-m", str(self.model), *(["--mmproj", str(self.mmproj)] if self.mmproj else []),
            "--host", "127.0.0.1", "--port", str(port), "--api-key", key, "-c", str(self.ctx), "-np", "1",
            "-cram", "0", "--no-webui", *p.args,
        ]
        log = sub("cache", "logs") / f"llama-{p.id}.log"
        with log.open("w", encoding="utf-8") as f:
            self._proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._job = _tie_to_us(self._proc)
        self._client = httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"Authorization": f"Bearer {key}"}, trust_env=False)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cancel is not None and cancel.is_set():
                raise LlmError("취소했습니다")
            if self._proc.poll() is not None:
                raise LlmError(f"서버가 바로 꺼졌습니다 (코드 {self._proc.returncode}, 기록 {log})")
            try:
                if self._client.get("/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        raise LlmError(f"{timeout:.0f}초 안에 준비되지 않았습니다 (기록 {log})")

    def chat(self, messages: list[dict], *, max_tokens: int = 160, temperature: float = 0.4, timeout: float = 120.0) -> str:
        if not self.running:
            raise LlmError("해설 모델이 켜져 있지 않습니다")
        body = {
            "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        with self._lock:
            try:
                r = self._client.post("/v1/chat/completions", json=body, timeout=timeout)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"] or ""
            except httpx.HTTPStatusError as e:
                raise LlmError(f"해설 모델이 요청을 거부했습니다 ({e.response.status_code}): {e.response.text[:200]}") from e
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
                raise LlmError(f"해설 모델의 답을 받지 못했습니다: {e!r}") from e

    def stop(self) -> None:
        if self._client:
            self._client.close()
            self._client = None
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(10)
        self._proc = None
        if self._job:
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(self._job))
            self._job = None

    def __enter__(self) -> "LlamaServer":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tie_to_us(proc: subprocess.Popen) -> int | None:
    """우리 프로그램이 갑자기 꺼져도 서버가 남아 GPU를 잡고 있지 않게 한다 (Windows 작업 개체)."""
    if sys.platform != "win32":
        return None

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k = ctypes.windll.kernel32
    k.CreateJobObjectW.restype = ctypes.c_void_p
    job = k.CreateJobObjectW(None, None)
    if not job:
        return None
    info = Extended()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = k.SetInformationJobObject(ctypes.c_void_p(job), 9, ctypes.byref(info), ctypes.sizeof(info))
    ok = ok and k.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(int(proc._handle)))
    if not ok:
        k.CloseHandle(ctypes.c_void_p(job))
        return None
    return job

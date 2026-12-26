"""음성 인식. faster-whisper를 별도 프로세스에서 돌린다.

그래픽카드 라이브러리에 문제가 있으면 오류를 내지 않고 프로세스째 죽는 일이 있다. 따로 띄우면 프로그램은 살아 있고,
CPU로 다시 하거나 바로 멈출 수 있으며, 끝나는 즉시 그래픽카드 메모리가 비워진다.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from importlib.util import find_spec
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import av
import httpx
from owc_core.analyze import Cancelled, Progress
from owc_core.heroes import HeroTable
from owc_core.paths import sub
from owc_core.schema import AnalysisResult

from .glossary import Term
from .korean import tidy
from .model import Cue, Source, Track, Word

MODEL = "large-v3-turbo"
REPO = "https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
"""MIT 라이선스. 내용이 바뀌지 않게 판을 고정한다."""
WEIGHTS = "model.bin"
WEIGHTS_SIZE = 1_617_884_929
WEIGHTS_SHA256 = "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"
SMALL = ("config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json")
SIZE_TEXT = "약 1.6GB"
TRIES, WAIT = 8, 1.0
HINT_TOKENS = 120
"""힌트가 길면 받아쓸 자리가 줄고, 말이 없는 곳에서 힌트를 그대로 읊는다."""
DEVICES = (("cuda", "int8_float16"), ("cpu", "int8"))


class AsrError(RuntimeError):
    """받아쓰기를 할 수 없을 때. 글을 그대로 화면에 보여준다."""


# ---------------------------------------------------------------- 모델 내려받기


def model_dir() -> Path:
    return sub("models", "asr") / MODEL


def ready(folder: Path | None = None) -> bool:
    folder = folder or model_dir()
    return all((folder / f).is_file() for f in (*SMALL, WEIGHTS))


def download(progress: Progress, cancel: threading.Event, folder: Path | None = None, repo: str = REPO, size: int = WEIGHTS_SIZE,
        sha: str = WEIGHTS_SHA256) -> Path:
    """모델을 받는다. 끊기면 이어 받고, 다 받은 뒤 내용이 맞는지 확인한 파일만 제자리에 놓는다."""
    folder = folder or model_dir()
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / f"{WEIGHTS}.part"
    have = part.stat().st_size if part.exists() else 0
    if shutil.disk_usage(folder).free < size - have + (1 << 28):
        raise AsrError(f"디스크 공간이 모자랍니다. {SIZE_TEXT}가 필요합니다: {folder}")
    for name in SMALL:
        if not (folder / name).is_file():
            tmp = _fetch(f"{repo}/{name}", folder / f"{name}.part", None, lambda n: None, cancel)
            try:
                json.loads(tmp.read_text(encoding="utf-8"))
            except ValueError as e:
                tmp.unlink()
                raise AsrError("받은 파일이 깨졌습니다. 다시 받아 주세요.") from e
            tmp.replace(folder / name)
    if not (folder / WEIGHTS).is_file():
        say = lambda n: progress(n / size * 0.98, f"음성 인식 모델을 받는 중 ({n / 1e9:.2f} / {size / 1e9:.2f}GB)")  # noqa: E731
        _fetch(f"{repo}/{WEIGHTS}", part, size, say, cancel)
        progress(0.99, "받은 파일을 확인하는 중")
        with part.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                f.close()
                part.unlink()
                raise AsrError("받은 파일이 깨졌습니다. 다시 받아 주세요.")
        part.replace(folder / WEIGHTS)
    progress(1.0, "")
    return folder


def _fetch(url: str, part: Path, size: int | None, say: Callable[[int], None], cancel: threading.Event) -> Path:
    """받다 만 파일이 있으면 그 뒤부터 받는다."""
    failed = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have == size:
            return part
        before = have
        try:
            head = {"Accept-Encoding": "identity"} | ({"Range": f"bytes={have}-"} if have else {})
            with httpx.stream("GET", url, headers=head, follow_redirects=True, timeout=30) as r:
                r.raise_for_status()
                resumed = r.status_code == 206
                have = have if resumed else 0
                total = size or have + int(r.headers.get("Content-Length", 0))
                with part.open("ab" if resumed else "wb") as f:
                    for chunk in r.iter_bytes(1 << 18):
                        if cancel.is_set():
                            raise Cancelled()
                        f.write(chunk)
                        have += len(chunk)
                        say(have)
            if have == total or not total:
                return part
            if have > total:
                part.unlink()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 416:
                part.unlink(missing_ok=True)
            elif e.response.status_code < 500:
                raise AsrError(f"모델을 내려받을 수 없습니다 ({e.response.status_code}). 나중에 다시 해 주세요.") from e
        except httpx.TransportError:
            pass
        # 조금이라도 받았으면 처음부터 다시 센다
        failed = 0 if have > before else failed + 1
        if failed >= TRIES:
            raise AsrError("인터넷 연결이 자꾸 끊깁니다. 다시 누르면 받던 곳부터 이어 받습니다.")
        if cancel.wait(min(WAIT * 2**failed, 15)):
            raise Cancelled()


# ---------------------------------------------------------------- 힌트


def hints(table: HeroTable, terms: list[Term], r: AnalysisResult | None = None) -> list[str]:
    """음성 인식에 미리 알려 줄 낱말. 앞에 있을수록 중요하다: 이 영상에 나온 영웅, 사전, 나머지 영웅과 별명."""
    seen = {s.hero for f in r.frames for s in f.slots if s.hero} if r else set()
    here = [h for h in table.heroes if h.key in seen]
    rest = [h for h in table.heroes if h.key not in seen]
    words = [*(h.ko for h in here), *(h.ult for h in here), *(t.right for t in terms), "궁극기", "한타", "거점", "화물"]
    return list(dict.fromkeys([*words, *(a for h in here for a in h.aliases), *(h.ko for h in rest)]))


def fit_hints(words: list[str], count: Callable[[str], int], most: int = HINT_TOKENS) -> str:
    """앞에서부터 들어가는 만큼만."""
    out = ""
    for w in words:
        more = f"{out}, {w}" if out else w
        if count(more) > most:
            break
        out = more
    return out


# ---------------------------------------------------------------- 받아쓰기


def load_model(folder: str, device: str, compute: str) -> Any:
    if device == "cuda":
        _find_cuda()
    from faster_whisper import WhisperModel

    return WhisperModel(folder, device=device, compute_type=compute, cpu_threads=max((os.cpu_count() or 8) // 2, 4))


def _find_cuda() -> None:
    """ctranslate2에는 CUDA 라이브러리가 들어 있지 않아 torch에 들어 있는 것을 쓴다."""
    spec = find_spec("torch")
    lib = Path(spec.origin).parent / "lib" if spec and spec.origin else None
    if lib and lib.is_dir():
        os.add_dll_directory(str(lib))
        os.environ["PATH"] = f"{lib}{os.pathsep}{os.environ['PATH']}"


def options(hotwords: str) -> dict[str, Any]:
    """앞 문장을 이어 넣지 않는다. 한 번 잘못 들으면 같은 말을 끝없이 되풀이하는 일을 막는다."""
    return {
        "language": "ko", "beam_size": 5, "word_timestamps": True, "condition_on_previous_text": False, "hotwords": hotwords or None,
        "vad_filter": True, "vad_parameters": {"min_silence_duration_ms": 500},
    }


def listen(model: Any, path: str, words: list[str]) -> Iterator[tuple[str, Any]]:
    """("길이", 초) 다음에 ("말", Cue)를 차례로 내준다."""
    hot = fit_hints(words, lambda s: len(model.hf_tokenizer.encode(s, add_special_tokens=False).ids))
    segments, info = model.transcribe(path, **options(hot))
    yield "길이", info.duration
    for s in segments:
        ws = [Word(start=round(w.start, 2), end=round(max(w.end, w.start), 2), text=tidy(w.word), p=round(float(w.probability), 3))
            for w in s.words or []]
        ws = [w for w in ws if w.text]
        if text := tidy(s.text):
            yield "말", Cue(start=round(s.start, 2), end=round(max(s.end, s.start), 2), text=text, words=ws)


def _child(out: Any, folder: str, device: str, compute: str, path: str, words: list[str]) -> None:
    try:
        for m in listen(load_model(folder, device, compute), path, words):
            out.put(m)
        out.put(("끝", None))
    except Exception as e:  # noqa: BLE001 - 어떤 오류든 부모에게 알리고 끝낸다
        out.put(("오류", f"{type(e).__name__}: {e}"))


def transcribe(
    path: Path, words: list[str], progress: Progress, cancel: threading.Event, *, folder: Path | None = None,
        child: Callable[..., None] = _child
) -> Track:
    folder = folder or model_dir()
    if not has_sound(path):
        raise AsrError("소리가 없는 영상이라 받아쓸 수 없습니다.")
    why = ""
    for device, compute in DEVICES:
        slow = "" if device == "cuda" else " (CPU로 해서 오래 걸립니다)"
        progress(0.0, f"음성 인식을 준비하는 중{slow}")
        try:
            cues = _run(child, (str(folder), device, compute, str(path), words), lambda x: progress(x, f"받아쓰는 중{slow}"), cancel)
        except _Died as e:
            why = str(e)
            continue
        if not cues:
            raise AsrError("영상에서 사람 말소리를 찾지 못했습니다.")
        return Track(id="asr", source=Source.ASR, name="음성 인식", human=False, cues=cues)
    raise AsrError(f"음성 인식을 실행하지 못했습니다. 다른 프로그램을 닫고 다시 해 주세요. ({why[:200]})")


def has_sound(path: Path) -> bool:
    try:
        with av.open(str(path)) as c:
            return bool(c.streams.audio)
    except (av.error.FFmpegError, OSError) as e:
        raise AsrError(f"영상을 열 수 없습니다: {Path(path).name}") from e


class _Died(Exception):
    pass


def _run(child: Callable[..., None], args: tuple, say: Callable[[float], None], cancel: threading.Event) -> list[Cue]:
    ctx = get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=child, args=(q, *args), daemon=True)
    p.start()
    cues, duration, dead = [], 0.0, 0.0
    try:
        while True:
            if cancel.is_set():
                raise Cancelled()
            try:
                what, value = q.get(timeout=0.1)
            except queue.Empty:
                # 끝나기 직전에 보낸 말이 아직 오는 중일 수 있어 조금 더 기다린다
                dead = dead or (0.0 if p.is_alive() else time.monotonic())
                if dead and time.monotonic() - dead > 1.0:
                    raise _Died(f"갑자기 끝남 {p.exitcode}") from None
                continue
            if what == "길이":
                duration = value
            elif what == "말":
                cues.append(value)
                say(min(value.end / duration, 1.0) if duration else 0.0)
            elif what == "오류":
                raise _Died(value)
            else:
                return cues
    finally:
        p.terminate()
        p.join(5)
        q.close()

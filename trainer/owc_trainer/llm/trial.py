"""이 PC에서 하는 시험 학습. 가장 작은 모델로 자료부터 짧은 생성까지 한 번에 돌려 본다.

본 학습에 돈을 쓰기 전에 자료와 코드에 문제가 없는지 확인하는 것이 목적이다. 만들어진 모델의 품질은 기대하지 않는다.
학습은 별도 프로세스에서 한다. 그래야 끝난 뒤 GPU 메모리가 완전히 비고, 멈출 때 바로 멈출 수 있다.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from . import job
from .bases import BASES, TRIAL

if TYPE_CHECKING:
    from ..store import Store
    from .dataset import Dataset, Scan

ROWS = (90, 10)
"""시험에 쓰는 학습용, 검증용 문장 수."""
LIMIT_S = 3 * 3600
SETTINGS = {"epochs": 1, "max_train": ROWS[0], "max_val": ROWS[1]}


@dataclass
class TrialResult:
    part: str
    """만들어진 결과물 번호."""
    train: dict
    samples: list[tuple[str, list[str]]] = field(default_factory=list)
    """시험 삼아 만든 문장과 사실 검사에서 걸린 점."""
    seconds: float = 0.0
    """문장 하나를 만드는 데 걸린 평균 시간."""


# ---------------------------------------------------------------- 별도 프로세스에서 도는 쪽


def work(s: dict, say: job.Say) -> dict:
    """받기 → 검사 → 학습 → 합치기 → 변환."""
    root, data, out = Path(s["work"]), Path(s["data"]), Path(s["out"])
    source = job.fetch_source(Path(s["tools"]), say)
    base = job.fetch_base(s["base"], Path(s["hf"]), say)
    job.check_data(base, data, say)
    say("모델을 읽는 중", None)
    from .merge import merge
    from .settings import Settings
    from .training import train

    def tick(i: dict) -> None:
        left = f" · {max(round(i['left_s'] / 60), 1)}분쯤 남음" if i["left_s"] else ""
        say(f"학습하는 중 ({i['step']}/{i['total']}){left}", i["step"] / max(i["total"], 1))

    r = train(base, data, root, Settings(**s["settings"]), limit_s=s["limit_s"], tick=tick, device=s.get("device"))
    say("학습한 내용을 모델에 합치는 중", None)
    try:
        merge(base, root / "adapter", root / "merged")
        job.to_gguf(root / "merged", out, source=source, quantize=Path(s["quantize"]), temp=root / "big", mmproj=True, say=say)
    finally:
        shutil.rmtree(root / "merged", ignore_errors=True)
    return r


def _follow_parent(pid: int) -> None:
    """프로그램이 갑자기 꺼지면 함께 꺼진다. 혼자 남아 GPU를 잡고 있지 않는다.

    stdin이 닫히기를 기다리는 방법은 쓰지 않는다. Windows에서는 다른 스레드가 DLL을 읽다가 함께 멈춘다.
    """
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if h:
            k.WaitForSingleObject(ctypes.c_void_p(h), 0xFFFFFFFF)
    else:
        while os.getppid() == pid:
            time.sleep(1)
    os._exit(1)


def _child() -> None:
    spec = json.loads(sys.stdin.buffer.read())
    threading.Thread(target=_follow_parent, args=(spec["parent"],), daemon=True).start()

    def out(**kw) -> None:
        sys.__stdout__.write(json.dumps(kw, ensure_ascii=False) + "\n")
        sys.__stdout__.flush()

    try:
        out(result=work(spec, lambda text, x=None: out(text=text, x=x)))
    except Exception as e:  # noqa: BLE001 - 어떤 오류든 부모에게 알린다
        out(error=f"{e}"[:2000] or type(e).__name__)
    os._exit(0)


# ---------------------------------------------------------------- 프로그램 쪽


def blocks(store: "Store", d: "Dataset | None", now: "Scan | None" = None) -> list[str]:
    """시험 학습을 시작할 수 없는 이유."""
    from .cost import MIN_TRIAL, need_more
    from .dataset import outdated, scan

    out, now = [], now or scan(store)
    if more := need_more(now.counts.approved, MIN_TRIAL):
        out.append(f"승인된 문장이 {MIN_TRIAL}건 있어야 합니다. {more}건이 더 필요합니다.")
    if d is None:
        out.append("먼저 학습 자료를 내보내 주세요.")
    elif why := outdated(d, store, now):
        out.append(why)
    if quantizer() is None:
        out.append("모델 압축 프로그램(llama-quantize)을 찾을 수 없습니다.")
    return out


def quantizer() -> Path | None:
    from owc_core.paths import tools_dir

    return next((p for t in ("llama-cuda", "llama-vulkan") if (p := tools_dir() / t / "llama-quantize.exe").is_file()), None)


def run(
    store: "Store", d: "Dataset", progress: Callable[[float, str], None] | None = None, cancel: threading.Event | None = None, *,
    more: dict | None = None, server: Callable | None = None,
) -> TrialResult:
    """시험 학습을 처음부터 끝까지 한다. 멈췄다 다시 시작하면 학습은 저장된 자리에서 이어진다."""
    from owc_core.analyze import Cancelled
    from owc_core.package import LlmInfo
    from owc_core.paths import sub, tools_dir

    from .. import parts

    if why := blocks(store, d):
        raise job.JobError("\n".join(why))
    d.check()
    say, cancel = progress or (lambda *_: None), cancel or threading.Event()
    b, root = BASES[TRIAL], sub("cache", "trial", d.id)
    out = root / "gguf"
    spec = {
        "base": {k: v for k, v in asdict(b).items() if k not in ("vram_gb", "folder")}, "work": str(root), "data": str(d.folder),
        "out": str(out),
        "hf": str(sub("models", "hf")), "tools": str(tools_dir()), "quantize": str(quantizer()), "settings": SETTINGS, "limit_s": LIMIT_S,
    } | (more or {})
    result = _follow(spec, say, cancel, sub("cache", "logs") / "trial.log")
    folder = parts.new_folder("llm")
    for name in (job.MODEL, job.MMPROJ):
        shutil.move(out / name, folder / name)
    part = parts.record(
        "llm", folder, metrics={"val_loss": round(result["val_loss"], 4)}, note="이 PC에서 한 시험 학습",
        llm=LlmInfo(
            base=b.name, quant=job.QUANT, trained=True, examples=result["train"], prompt_version=d.prompt_version,
            note="흐름을 확인하려고 만든 시험용 작은 모델입니다. 실제로 쓰기에는 품질이 낮습니다.",
        ),
    )
    shutil.rmtree(root, ignore_errors=True)
    if cancel.is_set():
        raise Cancelled()
    say(1.0, "만든 모델로 문장을 써 보는 중")
    samples, sec = _try(store, d, part.path, folder / job.MMPROJ, cancel, server)
    return TrialResult(part.id, result, samples, sec)


def _follow(spec: dict, say: Callable[[float, str], None], cancel: threading.Event, log: Path) -> dict:
    from owc_core.analyze import Cancelled

    with log.open("w", encoding="utf-8") as err:
        p = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-m", "owc_trainer.llm.trial"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
            text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        done = threading.Event()

        def stopper() -> None:
            while not done.wait(0.3):
                if cancel.is_set():
                    p.kill()
                    return

        threading.Thread(target=stopper, daemon=True).start()
        last: dict = {}
        try:
            p.stdin.write(json.dumps(spec | {"parent": os.getpid()}, ensure_ascii=False))
            p.stdin.close()
            for line in p.stdout:
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if "text" in m:
                    say(m["x"] or 0.0, m["text"])
                else:
                    last = m
        except OSError:
            pass
        finally:
            done.set()
            try:
                p.wait(20 if last else 1)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(20)
            p.stdout.close()
    if cancel.is_set():
        raise Cancelled()
    if "result" not in last:
        raise job.JobError(last.get("error") or f"시험 학습이 도중에 꺼졌습니다. 기록: {log}")
    return last["result"]


def _try(store: "Store", d: "Dataset", model: Path, mmproj: Path, cancel: threading.Event, server: Callable | None) -> tuple[list, float]:
    """검증용 상황 세 개로 짧게 써 본다."""
    from .compare import Writer, situations

    out, sec, table = [], [], store.hero_table()
    with Writer(d, table, server) as w:
        w.load(model, mmproj, cancel)
        for s in situations(d)[:3]:
            t0 = time.monotonic()
            text, issues = w.write(s)
            sec.append(time.monotonic() - t0)
            out.append((text, issues))
    return out, sum(sec) / max(len(sec), 1)


if __name__ == "__main__":
    _child()

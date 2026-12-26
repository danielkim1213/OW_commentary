"""Modal 컨테이너 안에서 도는 함수들. 이 PC에서는 부르지 않는다. 켜는 일은 cloud.py만 할 수 있다.

명세와 결과는 JSON 글이다. 다시 해도 소용없는 실패는 예외 대신 ok=False로 돌려줘, 돈을 들여 또 시도하지 않게 한다.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

from . import job

VOL = Path("/vol")
"""작업 하나에만 쓰는 저장 공간."""
SOURCE, QUANTIZE = Path("/opt/convert"), Path("/opt/llama/llama-quantize")
MARGIN_S = 120


def _commit(volume: str) -> None:
    import modal

    modal.Volume.from_name(volume).commit()


def _stage(name: str, spec: str, fn: Callable[[dict, job.Meter], dict], root: Path, commit: Callable[[str], None]) -> str:
    s = json.loads(spec)
    try:
        m = job.Meter(root / "state" / f"{s['key']}.json", s["limit_s"], s["deadline"])
    except job.OutOfTime as e:
        return json.dumps({"ok": False, "error": str(e), "seconds": None}, ensure_ascii=False)
    try:
        out = {"ok": True, **fn(s, m)}
        m.say("결과를 저장하는 중")
    except (job.JobError, ValueError, RuntimeError, ImportError) as e:
        out = {"ok": False, "error": f"{e}"[:2000] or type(e).__name__}
    finally:
        m.close()
    commit(s["volume"])
    return json.dumps({**out, "seconds": round(m.used + 5, 1)}, ensure_ascii=False)


def ping(spec: str) -> str:
    return json.dumps({"ok": True, "seconds": 10})


def prepare(spec: str, root: Path = VOL, commit: Callable[[str], None] = _commit) -> str:
    def run(s: dict, m: job.Meter) -> dict:
        base = job.fetch_base(s["base"], root / "hf", m.say)
        return job.check_data(base, root / "data", m.say)

    return _stage("prepare", spec, run, root, commit)


def train(spec: str, root: Path = VOL, commit: Callable[[str], None] = _commit, device: str = "cuda") -> str:
    def run(s: dict, m: job.Meter) -> dict:
        from .settings import Settings
        from .training import train as fit

        def tick(i: dict) -> None:
            m.note(text=f"학습하는 중 ({i['step']}/{i['total']})", x=i["step"] / max(i["total"], 1), **i)

        r = fit(
            root / "hf" / s["base"]["key"], root / "data", root / "work", Settings(**s["settings"]),
            limit_s=m.left - MARGIN_S, tick=tick, device=device,
        )
        return {**r, "adapter_sha256": job.sha256(root / "work/adapter/adapter.safetensors")}

    return _stage("train", spec, run, root, commit)


def convert(
    spec: str, root: Path = VOL, commit: Callable[[str], None] = _commit, source: Path = SOURCE, quantize: Path = QUANTIZE,
    temp: Path = Path("/tmp/convert"),  # noqa: S108 - 컨테이너 안의 자리
) -> str:
    def run(s: dict, m: job.Meter) -> dict:
        from .merge import merge

        adapter = root / "work/adapter"
        if job.sha256(adapter / "adapter.safetensors") != s["adapter_sha256"]:
            raise job.JobError("학습 결과가 저장되는 동안 손상되었습니다.")
        shutil.rmtree(temp, ignore_errors=True)
        try:
            m.say("학습한 내용을 모델에 합치는 중")
            merge(root / "hf" / s["base"]["key"], adapter, temp / "merged")
            info = job.to_gguf(
                temp / "merged", temp / "out", source=source, quantize=quantize, temp=temp / "big", timeout=m.left - MARGIN_S, say=m.say
            )
            m.say("보낼 준비를 하는 중")
            return {**info, "file": job.cut(temp / "out" / job.MODEL, root / "out")}
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    return _stage("convert", spec, run, root, commit)

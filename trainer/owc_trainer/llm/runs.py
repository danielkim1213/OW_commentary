"""Modal에서 하는 본 학습을 처음부터 끝까지 이끈다.

준비(CPU) → 학습(GPU) → 변환(CPU) 순서로 컨테이너를 하나씩 켜고, 앞의 것이 꺼진 것을 확인한 뒤에 다음 것을 켠다.
상태는 모두 저장소의 run 문서와 비용 장부에 있어서, 프로그램을 껐다 켜도 하던 곳부터 이어 본다.
프로그램이 꺼져 있는 동안에는 이미 켜 둔 단계만 끝까지 돌고, 다음 단계는 켜지지 않는다.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from owc_core.analyze import Cancelled, Progress
from owc_core.package import NAMES, LlmInfo
from owc_core.paths import sub
from owc_core.schema import now_iso
from pydantic import BaseModel, Field

from .. import parts
from . import job
from .bases import BASES
from .cloud import GONE_S, Cloud, CloudError, Poll
from .cost import CostError, Gate, Launch, Plan, Quote, train_plan
from .dataset import Dataset, DatasetError, find_dataset
from .settings import Settings

if TYPE_CHECKING:
    from ..store import Store

KIND = "run"
ORDER = ("prepare", "train", "convert")
NAME = {"ping": "연결 확인", "prepare": "준비", "train": "학습", "convert": "변환"}


def plan_for(store: "Store", d: Dataset, base: str, gpu: str) -> Plan:
    """이 자료로 학습할 계획. 한 번 돌려 본 적이 있으면 잰 속도로 시간을 계산한다."""
    speed = (store.setting("train_speed") or {}).get(f"{base}/{gpu}")
    ok = isinstance(speed, (int, float)) and speed > 0
    return train_plan(base, d.id, d.count("train"), d.count("val"), gpu, speed=max(float(speed), 0.2) if ok else None)


class Remote(Protocol):
    """cloud.Cloud와 시험용 가짜가 함께 지키는 모양."""

    def problem(self) -> str | None: ...
    def start(self, gate: Gate, id: str, key: str, volume: str, spec: dict) -> Launch: ...
    def poll(self, call_id: str) -> Poll: ...
    def stop(self, id: str, x: Launch) -> None: ...
    def containers(self) -> list[dict]: ...
    def upload(self, gate: Gate, id: str, volume: str, folder: Path) -> None: ...
    def read(self, volume: str, path: str) -> Iterator[bytes]: ...
    def delete_volume(self, volume: str) -> None: ...


class Run(BaseModel):
    """본 학습 한 번."""

    id: str
    title: str
    base: str | None = None
    dataset: str | None = None
    gpu: str | None = None
    created_at: str = Field(default_factory=now_iso)
    state: Literal["working", "cleaning", "done", "failed", "cancelled"] = "working"
    """cleaning: 결과는 정해졌고, 컨테이너가 꺼진 것과 올린 자료가 지워진 것을 확인하는 중."""
    ending: Literal["done", "failed", "cancelled"] | None = None
    abort: bool = False
    """사용자가 멈추기로 했다. 프로그램을 껐다 켜도 이어서 멈춘다."""
    uploaded: bool = False
    results: dict[str, dict] = Field(default_factory=dict)
    """끝난 단계의 결과."""
    text: str = ""
    x: float | None = None
    error: str = ""
    part: str | None = None
    cleaned: bool = False
    """올린 자료를 지우고 켜진 컨테이너가 없는 것을 확인했다."""

    @property
    def volume(self) -> str:
        return f"owc-{self.id}"

    @property
    def open(self) -> bool:
        return self.state in ("working", "cleaning")


class Runs:
    def __init__(self, store: "Store", remote: Remote | None = None, *, wait_s: float = 15, now: Callable[[], float] = time.time):
        self.store, self.gate, self.remote, self.wait_s, self._now = store, Gate(store), remote or Cloud(), wait_s, now
        self._lock = threading.Lock()

    def all(self) -> list[Run]:
        """최근 것부터."""
        return sorted(self.store.docs.all(KIND, Run), key=lambda r: (r.created_at, r.id), reverse=True)

    def get(self, id: str) -> Run:
        r = self.store.docs.get(KIND, id, Run)
        if r is None:
            raise CostError(f"없는 작업입니다: {id}")
        return r

    def current(self) -> Run | None:
        """아직 끝나지 않은 작업. 프로그램을 켜면 이것부터 이어 본다."""
        return next((r for r in self.all() if r.open), None)

    def _save(self, r: Run, **changes) -> Run:
        # 화면 스레드가 멈춤(abort)을 적는 사이에 덮어쓰지 않게 한다
        with self._lock:
            old = self.store.docs.get(KIND, r.id, Run)
            r.abort = r.abort or bool(old and old.abort)
            for k, v in changes.items():
                setattr(r, k, v)
            self.store.docs.put(KIND, r.id, r)
        return r

    def begin(self, seen: Quote) -> Run:
        """사용자가 확인 창에서 시작을 눌렀을 때만 부른다. 아직 아무것도 켜지 않는다."""
        if why := self.remote.problem():
            raise CostError(why)
        p: Plan = seen.plan
        id = datetime.now().strftime("%y%m%d-%H%M%S")
        self.gate.approve(seen, id)
        gpu = next((s.gpu for s in p.stages if s.gpu), None)
        return self._save(Run(id=id, title=p.title, base=p.base, dataset=p.dataset, gpu=gpu, text="시작하는 중"))

    def abort(self, id: str) -> None:
        self._save(self.get(id), abort=True)

    # ------------------------------------------------------------ 진행

    def drive(self, id: str, progress: Progress | None = None, cancel: threading.Event | None = None) -> Run:
        """끝날 때까지 지켜본다. cancel은 지켜보기만 그만두는 것이고, 켜 둔 작업은 멈추지 않는다."""
        lock = sqlite3.connect(self.store.folder / "run.lock", timeout=0.5, isolation_level=None)
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as e:
            lock.close()
            raise CostError("다른 창에서 이미 이 작업을 지켜보고 있습니다.") from e
        try:
            return self._drive(id, progress, cancel or threading.Event())
        finally:
            lock.close()

    def _drive(self, id: str, progress: Progress | None, cancel: threading.Event) -> Run:
        offline = 0
        while True:
            r = self.get(id)
            if not r.open:
                return r
            try:
                wait = self._step(r, cancel)
                offline = 0
            except (CloudError, OSError) as e:
                # 인터넷이 잠깐 끊겼거나 디스크가 찼을 수 있다. 상태를 모르는 채로 새로 켜거나 지우지 않고 다시 해 본다
                offline += 1
                self._save(r, text=f"문제가 있어 다시 시도하는 중 ({offline}번째). {e}")
                wait = min(self.wait_s * offline, 120)
            except (CostError, DatasetError, job.JobError) as e:
                self._end(r, "failed", str(e))
                wait = 0
            r = self.get(id)
            if progress:
                progress(r.x or 0.0, r.text)
            if cancel.is_set() and r.open:
                raise Cancelled()
            end = time.monotonic() + wait
            while r.open and time.monotonic() < end:
                if cancel.wait(min(1.0, wait)):
                    raise Cancelled()
                if self.get(id).abort != r.abort:
                    break

    def _step(self, r: Run, cancel: threading.Event) -> float:
        """한 걸음 나아가고, 다음 걸음까지 기다릴 시간을 돌려준다."""
        if r.state == "cleaning":
            return self._clean(r)
        s = self.gate.entry(r.id)
        live = next((x for x in s.launches if x.state in ("sent", "running")), None)
        if r.abort:
            self._end(r, "cancelled", "")
            return 0
        if live is not None:
            return self._watch(r, live)
        stages = [x.name for x in s.plan.stages]
        stage = next((n for n in stages if n not in r.results), None)
        if stage is None:
            if "convert" in r.results and not r.part:
                self._download(r, cancel)
                if r.part is None:
                    return 0
            self._end(r, "done", "")
            return 0
        if not r.uploaded and stage != "ping":
            d = find_dataset(r.dataset or "")
            d.check()
            self._save(r, text="학습 자료를 Modal에 올리는 중", x=None)
            self.remote.upload(self.gate, r.id, r.volume, d.folder)
            self._save(r, uploaded=True)
            return 0
        self._save(r, text=f"{NAME[stage]} 단계를 켜는 중", x=None)
        x = next((x for x in s.launches if x.state == "ready"), None) or self.gate.launch(r.id, stage)
        try:
            self.remote.start(self.gate, r.id, x.key, r.volume, self._spec(r, stage))
        except (CloudError, job.JobError) as e:
            now = next(y for y in self.gate.entry(r.id).launches if y.key == x.key)
            if now.state == "ready":  # 보내기 전에 막혔다. 돈은 들지 않았다
                if isinstance(e, job.JobError):
                    raise CostError(str(e)) from e
                raise
            self._save(r, error=str(e))
        return 0

    def _spec(self, r: Run, stage: str) -> dict:
        if stage == "ping":
            return {"ping": True}
        b = asdict(BASES[r.base])
        spec = {"base": {k: b[k] for k in ("key", "name", "repo", "revision", "size_gb", "weights")}}
        if stage == "train":
            spec["settings"] = asdict(Settings())
        if stage == "convert":
            spec["adapter_sha256"] = r.results["train"]["adapter_sha256"]
        return spec

    def _watch(self, r: Run, x: Launch) -> float:
        name = NAME[x.stage]
        if x.state == "sent" or not x.call_id:
            # 보내는 도중에 프로그램이 꺼졌거나 오류가 났다. 켜졌는지 알 수 없으므로 끄고, 보낸 때부터 모두 쓴 것으로 센다
            self._save(r, text=f"{name} 단계가 켜졌는지 알 수 없어 멈추는 중")
            self.remote.stop(r.id, x)
            self._close(r, x, self._elapsed(x))
            return self._retry(r, x, r.error or f"{name} 단계를 시작하지 못했습니다.")
        p = self.remote.poll(x.call_id)
        if p.state == "running":
            late = self._now() - datetime.fromisoformat(x.at).timestamp() - x.max_s
            if late < GONE_S:
                self._show(r, x)
                return self.wait_s
            p = Poll("lost", error="정해 둔 시간이 지나도 끝나지 않아 멈췄습니다.")
        self._save(r, text=f"{name} 단계의 컨테이너가 꺼졌는지 확인하는 중", x=None)
        self.remote.stop(r.id, x)
        if p.state == "done":
            self._close(r, x, p.result.get("seconds"))
            if p.result.get("ok"):
                self._save(r, results=r.results | {x.stage: p.result}, error="")
                if x.stage == "train" and p.result.get("s_per_example"):
                    self._learn_speed(r, p.result["s_per_example"])
                return 0
            self._end(r, "failed", p.result.get("error") or f"{name} 단계가 실패했습니다.")
            return 0
        self._close(r, x, self._used(r, x))
        return self._retry(r, x, f"{name} 단계가 도중에 끝났습니다. {p.error}".strip())

    def _close(self, r: Run, x: Launch, seconds: float | None) -> None:
        self.gate.close_launch(r.id, x.key, None if seconds is None else min(float(seconds), x.max_s))

    def _retry(self, r: Run, x: Launch, why: str) -> float:
        """정해 둔 횟수가 남았으면 다음 걸음에서 같은 단계를 다시 켠다. 학습은 저장된 자리에서 이어진다."""
        s = self.gate.entry(r.id)
        if sum(y.stage == x.stage for y in s.launches) >= s.plan.stage(x.stage).launches:
            self._end(r, "failed", why)
        else:
            self._save(r, error=why)
        return 0

    def _state(self, r: Run, x: Launch) -> dict | None:
        try:
            return json.loads(b"".join(self.remote.read(r.volume, f"/state/{x.key}.json")))
        except (CloudError, ValueError):
            return None

    def _elapsed(self, x: Launch) -> float:
        """꺼진 것을 확인한 지금까지 흐른 시간. 컨테이너는 하나뿐이므로 실제로 쓴 시간은 이보다 길 수 없다."""
        return max(self._now() - datetime.fromisoformat(x.at).timestamp(), 0) + 60

    def _used(self, r: Run, x: Launch) -> float:
        """컨테이너가 적어 둔 시간. 마지막으로 적은 뒤에 저장이 늦었을 수 있어 넉넉히 더한다."""
        st = self._state(r, x) if x.stage != "ping" else None
        return min(self._elapsed(x), st["used"] + 120 if st and "used" in st else x.max_s)

    def _show(self, r: Run, x: Launch) -> None:
        st = (self._state(r, x) if x.stage != "ping" else None) or {}
        text = st.get("text") or f"{NAME[x.stage]} 단계가 켜지기를 기다리는 중"
        if st.get("left_s"):
            text += f" · {max(round(st['left_s'] / 60), 1)}분쯤 남음"
        if st.get("val_loss") is not None:
            text += f" · 검증 손실 {st['val_loss']:.3f} (처음 {st['val_first']:.3f})"
        self._save(r, text=text, x=st.get("x"))

    def _learn_speed(self, r: Run, per: float) -> None:
        """다음 예상 비용은 추정이 아니라 잰 속도로 계산한다."""
        speeds = dict(self.store.setting("train_speed") or {})
        speeds[f"{r.base}/{r.gpu}"] = per
        self.store.set_setting("train_speed", speeds)

    # ------------------------------------------------------------ 받기와 정리

    def _download(self, r: Run, cancel: threading.Event) -> None:
        info, t = r.results["convert"]["file"], r.results["train"]
        box = sub("cache", "download", r.id)
        for n, p in enumerate(info["pieces"]):
            f = box / p["name"]
            if not (f.is_file() and f.stat().st_size == p["size"] and job.sha256(f) == p["sha256"]):
                for left in (2, 1, 0):
                    data = b"".join(self.remote.read(r.volume, f"/out/{p['name']}"))
                    if sha256(data).hexdigest() == p["sha256"]:
                        break
                    if not left:  # 학습한 모델은 Modal에 그대로 있다. 지우지 않고 잠시 뒤에 다시 받는다
                        raise CloudError("받은 모델 파일이 Modal에서 만든 것과 다릅니다.")
                f.write_bytes(data)
            self._save(r, text=f"학습한 모델을 받는 중 ({n + 1}/{len(info['pieces'])})", x=(n + 1) / len(info["pieces"]))
            if cancel.is_set() or r.abort:
                return
        folder = parts.new_folder("llm")
        job.join(info, box, folder / NAMES["llm"])
        d = find_dataset(r.dataset)
        got = parts.record(
            "llm", folder, metrics={"val_loss": round(t["val_loss"], 4)},
            llm=LlmInfo(
                base=BASES[r.base].name, quant=job.QUANT, trained=True, examples=t["train"], prompt_version=d.prompt_version,
                note=None if t["val_loss"] < t["val_first"] else "학습한 뒤에도 검증 손실이 나아지지 않았습니다.",
            ),
            note=f"본 학습 {r.id}",
        )
        self._save(r, part=got.id)
        shutil.rmtree(box, ignore_errors=True)

    def _end(self, r: Run, how: Literal["done", "failed", "cancelled"], error: str) -> None:
        self._save(r, state="cleaning", ending=how, error=error, x=None, text="Modal에 남은 것이 없는지 확인하는 중")

    def _clean(self, r: Run) -> float:
        """켜진 것을 끄고, 올린 자료를 지우고, 장부를 닫는다. 하나라도 확인하지 못하면 끝내지 않고 다시 한다."""
        for x in self.gate.entry(r.id).launches:
            if x.state in ("sent", "running"):
                self.remote.stop(r.id, x)
                self._close(r, x, self._used(r, x) if x.state == "running" else self._elapsed(x))
        if r.dataset:
            self.remote.delete_volume(r.volume)
        if any(r.id in str(c.get("app_name", "")) for c in self.remote.containers()):
            raise CloudError("컨테이너가 아직 꺼지지 않았습니다.")
        self.gate.finish(r.id)
        text = {"done": "끝났습니다", "failed": "실패했습니다", "cancelled": "멈췄습니다"}[r.ending]
        self._save(r, state=r.ending, cleaned=True, text=f"{text}. 켜져 있는 컨테이너가 없고 올린 자료도 지웠습니다.")
        return 0

"""Modal 연결. 진짜 Modal에는 접속하지 않고, 컨테이너인 척하는 가짜로 시험한다."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import threading
import time
import types
from pathlib import Path

import owc_trainer
import pytest
from owc_core.analyze import Cancelled
from owc_core.paths import sub
from owc_trainer import parts
from owc_trainer.llm import cloud, cost, job, remote
from owc_trainer.llm import dataset as ds
from owc_trainer.llm.cloud import Cloud, CloudError, Poll, limits
from owc_trainer.llm.cost import CostError, Gate, ping_plan, train_plan
from owc_trainer.llm.runs import Runs
from test_dataset import example

MODEL = b"GGUF" + bytes(range(256)) * 40


class FakeRemote:
    """컨테이너가 켜지고 꺼지는 것을 흉내 낸다. 문지기를 거치는 방식은 진짜와 같다."""

    def __init__(self):
        self.live: dict[str, str] = {}
        self.log: list[str] = []
        self.files: dict[str, bytes] = {}
        self.volumes: set[str] = set()
        self.script: dict[str, list] = {}
        """단계마다 차례로 일어날 일: ok | lost | hang | send-error | bad"""
        self.offline = False
        self.most = 0

    def problem(self):
        return None

    def _net(self):
        if self.offline:
            raise CloudError("연결 끊김")

    def start(self, gate, id, key, volume, spec):
        self._net()
        stage, x = gate.redeem(id, key)
        self.log.append(stage.name)
        self.live[key] = stage.name
        self.most = max(self.most, len(self.live))
        self.act = (self.script.get(stage.name) or ["ok"]).pop(0)
        gate.update(id, key, app_id=f"ap-{key}")
        if self.act == "send-error":
            raise CloudError("보내다 끊김")
        self.spec = spec
        return gate.update(id, key, call_id=key, state="running")

    def poll(self, call_id):
        self._net()
        stage = self.live[call_id]
        if self.act == "hang":
            self.files[f"/state/{call_id}.json"] = json.dumps({"used": 100, "text": "학습하는 중", "x": 0.5, "left_s": 600}).encode()
            return Poll("running")
        if self.act == "lost":
            return Poll("lost", error="컨테이너가 죽음")
        if self.act == "bad":
            return Poll("done", {"ok": False, "error": "메모리가 모자랍니다", "seconds": 50})
        return Poll("done", {"ok": True, "seconds": 100} | getattr(self, "_" + stage)())

    def _ping(self):
        return {}

    def _prepare(self):
        return {"train": 30, "val": 4, "longest": 2000}

    def _train(self):
        return {"adapter_sha256": "a" * 64, "val_loss": 1.0, "val_first": 2.0, "train": 30, "s_per_example": 2.5}

    def _convert(self):
        assert self.spec["adapter_sha256"] == "a" * 64
        cut = [MODEL[:4000], MODEL[4000:]]
        self.files |= {f"/out/{i:04d}": b for i, b in enumerate(cut)}
        sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
        pieces = [{"name": f"{i:04d}", "size": len(b), "sha256": sha(b)} for i, b in enumerate(cut)]
        return {"file": {"name": "commentary.gguf", "size": len(MODEL), "sha256": sha(MODEL), "pieces": pieces}}

    def stop(self, id, x):
        self._net()
        self.live.pop(x.key, None)

    def containers(self):
        self._net()
        return [{"app_name": f"owc-x-{k}"} for k in self.live]

    def upload(self, gate, id, volume, folder):
        self._net()
        assert gate.entry(id).state == "open"
        self.volumes.add(volume)

    def read(self, volume, path):
        self._net()
        if path not in self.files:
            raise CloudError("없는 파일")
        yield self.files[path]

    def delete_volume(self, volume):
        self._net()
        self.volumes.discard(volume)


@pytest.fixture
def ready(store, monkeypatch):
    """승인한 문장 40건과 자료가 있고, 필요한 문장 수를 20건으로 낮춘 상태."""
    monkeypatch.setattr(cost, "MIN_MAIN", 20)
    store.save_examples([example(i, i * 60.0) for i in range(40)])
    d = ds.export(store)
    fake = FakeRemote()
    runs = Runs(store, fake, wait_s=0.02)
    return types.SimpleNamespace(
        store=store, d=d, fake=fake, runs=runs, gate=runs.gate, begin=lambda: runs.begin(runs.gate.quote(train_plan("4b", d.id, 36, 4, "A10")))
    )


def closed(r, run) -> cost.Spend:
    """끝난 뒤에는 어떤 경우에도 켜진 것과 올린 자료가 없고 장부가 닫혀 있어야 한다."""
    s = r.gate.entry(run.id)
    assert run.cleaned and s.state == "closed" and not r.fake.live and not r.fake.volumes and all(x.state == "closed" for x in s.launches)
    return s


def test_whole_run(ready):
    run = ready.begin()
    assert ready.fake.log == []  # 시작을 눌러 허락받은 것만으로는 아직 켜지 않는다
    run = ready.runs.drive(run.id)
    assert run.state == "done" and ready.fake.log == ["prepare", "train", "convert"] and ready.fake.most == 1
    s = closed(ready, run)
    assert s.actual_usd == pytest.approx(cost.SETUP_USD + sum(s.prices.usd(x, 100) for x in s.plan.stages), abs=1e-5)
    (p,) = parts.list_parts("llm")
    assert p.path.read_bytes() == MODEL and p.llm.trained and p.llm.examples == 30 and p.id == run.part
    assert ready.store.setting("train_speed") == {"4b/A10": 2.5}
    assert ready.runs.current() is None


def test_lost_container_is_retried_only_as_often_as_agreed(ready):
    ready.fake.script["train"] = ["lost", "ok"]
    run = ready.runs.drive(ready.begin().id)
    assert run.state == "done" and ready.fake.log == ["prepare", "train", "train", "convert"]
    closed(ready, run)


def test_repeated_loss_fails_and_everything_is_cleaned(ready):
    ready.fake.script["train"] = ["lost", "lost", "ok"]
    run = ready.runs.drive(ready.begin().id)
    assert run.state == "failed" and "컨테이너가 죽음" in run.error and ready.fake.log.count("train") == 2
    s = closed(ready, run)
    assert 0 < s.actual_usd <= s.worst_usd and parts.list_parts("llm") == []


def test_failure_that_would_repeat_is_not_retried(ready):
    ready.fake.script["train"] = ["bad", "ok"]
    run = ready.runs.drive(ready.begin().id)
    assert run.state == "failed" and "메모리" in run.error and ready.fake.log.count("train") == 1
    closed(ready, run)


def test_error_while_sending_never_leaves_a_container(ready):
    ready.fake.script["prepare"] = ["send-error", "ok"]
    run = ready.runs.drive(ready.begin().id)
    assert run.state == "done" and ready.fake.most == 1
    assert closed(ready, run).launches[0].seconds >= 60  # 실제로 켜졌을 수 있으므로 시간을 센다


def _until(fn, s=10):
    end = time.monotonic() + s
    while not fn():
        assert time.monotonic() < end
        time.sleep(0.02)


def test_closing_the_program_then_opening_again_continues(ready):
    ready.fake.script["train"] = ["hang"]
    run, off, got = ready.begin(), threading.Event(), []

    def watch():
        try:
            ready.runs.drive(run.id, cancel=off)
        except Cancelled:
            got.append("그만 봄")

    t = threading.Thread(target=watch)
    t.start()
    _until(lambda: "학습하는 중" in ready.runs.get(run.id).text)
    assert "10분쯤 남음" in ready.runs.get(run.id).text
    with pytest.raises(CostError, match="다른 창"):
        Runs(ready.store, ready.fake).drive(run.id)
    off.set()
    t.join(10)
    assert got and list(ready.fake.live.values()) == ["train"]  # 보기만 그만뒀고 학습은 계속된다
    ready.fake.act = "ok"
    again = Runs(ready.store, ready.fake, wait_s=0.02)
    assert again.current().id == run.id
    run = again.drive(run.id)
    assert run.state == "done" and ready.fake.log == ["prepare", "train", "convert"]
    closed(ready, run)


def test_stop_button_turns_everything_off(ready):
    ready.fake.script["train"] = ["hang"]
    run = ready.begin()
    t = threading.Thread(target=ready.runs.drive, args=(run.id,))
    t.start()
    _until(lambda: "학습하는 중" in ready.runs.get(run.id).text)
    ready.runs.abort(run.id)
    t.join(10)
    run = ready.runs.get(run.id)
    assert run.state == "cancelled" and "convert" not in ready.fake.log
    s = closed(ready, run)
    assert next(x for x in s.launches if x.stage == "train").seconds <= 220 and s.actual_usd < s.worst_usd


def test_unknown_state_blocks_new_work(ready):
    """끊긴 채로는 꺼진 것을 확인할 수 없다. 장부를 닫지 않고, 새 작업도 막는다."""
    run = ready.begin()
    ready.runs.abort(run.id)
    ready.fake.offline = True
    off = threading.Event()
    t = threading.Thread(target=lambda: pytest.raises(Cancelled, ready.runs.drive, run.id, None, off))
    t.start()
    _until(lambda: "다시 시도" in ready.runs.get(run.id).text)
    assert ready.runs.get(run.id).state == "cleaning" and ready.gate.entry(run.id).state == "open"
    with pytest.raises(CostError, match="끝나지 않은"):
        ready.begin()
    off.set()
    t.join(10)
    ready.fake.offline = False
    closed(ready, ready.runs.drive(run.id))


def test_job_that_passes_its_time_is_stopped(ready):
    ready.fake.script["prepare"] = ["hang", "hang"]
    late = Runs(ready.store, ready.fake, wait_s=0.02, now=lambda: time.time() + 40_000)
    run = late.drive(ready.begin().id)
    assert run.state == "failed" and "정해 둔 시간" in run.error
    closed(ready, run)


def test_ping_goes_through_the_same_gate(ready):
    run = ready.runs.drive(ready.runs.begin(ready.gate.quote(ping_plan())).id)
    assert run.state == "done" and ready.fake.log == ["ping"] and closed(ready, run).actual_usd < 0.01


# ---------------------------------------------------------------- 문지기를 돌아갈 길이 없다는 증명


def test_only_cloud_start_can_send_work():
    """학습 프로그램 전체에서 modal을 쓰는 곳과 작업을 보내는 곳을 모두 찾아, 정해 둔 한 곳뿐인지 확인한다."""
    root = Path(owc_trainer.__file__).parent
    users, senders = set(), []
    for f in root.rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        texts = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        if any(x.split(".")[0] == "modal" for x in names) or "modal" in texts:
            users.add(f.relative_to(root).as_posix())
        for fn in funcs:
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in (
                    "spawn", "remote", "deploy", "map", "starmap", "spawn_map", "remote_gen", "Sandbox", "Cls", "from_name", "function"
                ):
                    senders.append((f.name, fn.name, n.func.attr))
    assert users == {"llm/cloud.py", "llm/remote.py"}
    assert sorted(set(senders)) == [
        ("cloud.py", "read", "from_name"),
        ("cloud.py", "start", "from_name"), ("cloud.py", "start", "function"), ("cloud.py", "start", "spawn"),
        ("cloud.py", "upload", "from_name"), ("remote.py", "_commit", "from_name"),
    ]
    src = (root / "llm/cloud.py").read_text(encoding="utf-8")
    start = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "start")
    lines = {n.func.attr: n.lineno for n in ast.walk(start) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert lines["redeem"] < lines["App"] < lines["function"] < lines["run"] < lines["spawn"]


@pytest.fixture
def fake_modal(monkeypatch):
    """작업을 보내면 세기만 하는 가짜 modal 패키지."""
    sent = []

    class App:
        app_id = "ap-1"

        def __init__(self, name, **_kw):
            self.name = name

        def function(self, **kw):
            return lambda fn: types.SimpleNamespace(spawn=lambda body: sent.append((self.name, fn.__name__, kw, json.loads(body))) or CALL)

        def run(self, detach):
            import contextlib

            assert detach
            return contextlib.nullcontext(self)

    class Any:
        def __getattr__(self, _):
            return lambda *a, **k: self

    CALL = types.SimpleNamespace(object_id="fc-1")
    mod = types.ModuleType("modal")
    mod.App, mod.Image, mod.Volume = App, Any(), Any()
    monkeypatch.setitem(sys.modules, "modal", mod)
    monkeypatch.setattr(Cloud, "problem", lambda _: None)
    monkeypatch.setattr(job, "fetch_source", lambda *_: Path("x"))
    return sent


def test_real_client_sends_nothing_without_permission(ready, fake_modal):
    c, g = Cloud(), ready.gate
    for id, key in (("없음", "없음"), ("", "")):
        with pytest.raises(CostError):
            c.start(g, id, key, "v", {})
    run = ready.begin()
    with pytest.raises(CostError):
        c.start(g, run.id, "지어낸 열쇠", "v", {})
    x = g.launch(run.id, "prepare")
    assert fake_modal == []
    x = c.start(g, run.id, x.key, "v", {})
    assert x.state == "running" and x.call_id == "fc-1" and len(fake_modal) == 1
    name, fn, kw, body = fake_modal[0]
    assert fn == "prepare" and kw["gpu"] is None and body["limit_s"] == kw["timeout"] and body["deadline"] <= time.time() + kw["timeout"] and run.id in name
    with pytest.raises(CostError):
        c.start(g, run.id, x.key, "v", {})  # 같은 허락을 두 번 쓸 수 없다
    assert len(fake_modal) == 1
    with pytest.raises(CostError):
        c.upload(g, run.id, "v", ready.d.folder.parent / "다른 자료")


def test_container_never_outlives_what_was_promised(ready):
    for p in (ping_plan(), *(train_plan(b, "d", 900, 100, g) for b in ("4b", "2b") for g in cost.gpus_for(b))):
        for s in p.stages:
            k = limits(s, cost.Launch(stage=s.name, max_s=s.limit_s))
            assert k["startup_timeout"] + k["timeout"] <= s.limit_s and k["retries"] == 0 and k["max_containers"] == 1
            assert k["min_containers"] == k["buffer_containers"] == 0 and k["cpu"][1] == s.cores and k["memory"][1] == s.memory_gib * 1024


def test_real_modal_package_accepts_our_settings():
    """진짜 modal 패키지로 정의까지만 만들어 본다. 인터넷에 접속하지 않는다."""
    modal = pytest.importorskip("modal")
    for s in train_plan("4b", "d", 900, 100, "A10").stages:
        app = modal.App("시험", include_source=False)
        img = Cloud()._image(modal, Path(remote.__file__).parent)
        app.function(image=img, volumes={"/vol": modal.Volume.from_name("x", version=2)}, **limits(s, cost.Launch(stage=s.name, max_s=s.limit_s)))(
            getattr(remote, s.name)
        )
    for n in cloud.CODE:
        assert (Path(owc_trainer.__file__).parent / n).is_file()


# ---------------------------------------------------------------- 컨테이너 안


def test_meter_counts_across_restarts(tmp_path):
    p, dead = tmp_path / "s.json", []
    a = job.Meter(p, 200, every=0.01, die=dead.append)
    a.say("하는 중", 0.5)
    a.close()
    assert json.loads(p.read_text(encoding="utf-8"))["text"] == "하는 중"
    b = job.Meter(p, 200)
    assert b.used >= 120 and b.state["starts"] == 2
    b.close()
    with pytest.raises(job.OutOfTime):  # 켜지기만 되풀이해도 시간은 줄어든다
        [job.Meter(p, 200).close() for _ in range(5)]
    with pytest.raises(job.OutOfTime):  # 켜지는 데 오래 걸렸어도 약속한 시각은 지킨다
        job.Meter(tmp_path / "late.json", 9999, time.time() - 1)
    c = job.Meter(tmp_path / "t.json", 60.05, every=0.02, die=dead.append)
    c._thread.join(5)
    assert dead == [3]


def test_stages_run_on_a_tiny_model(tmp_path):
    from test_training import talk, tiny_model

    base = tiny_model(tmp_path / "hf/tiny")
    name = "model.safetensors"
    b = {"key": "tiny", "name": "t", "repo": "x/x", "revision": "r", "size_gb": 0, "weights": {name: job.sha256(base / name)}}
    (base / "checked.json").write_text(json.dumps({"revision": "r", "weights": b["weights"]}))
    (tmp_path / "data").mkdir()
    rows = [json.dumps({"id": str(i), "messages": talk("상황", "밀어요", [])}, ensure_ascii=False) for i in range(6)]
    (tmp_path / "data/train.jsonl").write_text("\n".join(rows[:4]), encoding="utf-8")
    (tmp_path / "data/val.jsonl").write_text("\n".join(rows[4:]), encoding="utf-8")
    done = []
    spec = {"base": b, "key": "k1", "volume": "v", "limit_s": 900, "deadline": time.time() + 900}
    call = lambda fn, **more: json.loads(fn(json.dumps(spec | more), root=tmp_path, commit=done.append, **extra))  # noqa: E731
    extra = {}
    assert call(remote.prepare)["train"] == 4
    extra = {"device": "cpu"}
    r = call(remote.train, key="k2", settings={"epochs": 1, "rank": 2, "alpha": 4, "group": 2, "lr": 1e-2})
    assert r["ok"] and r["ended"] == "done" and r["adapter_sha256"] and done == ["v", "v"]
    st = json.loads((tmp_path / "state/k2.json").read_text(encoding="utf-8"))
    assert st["step"] == 2 and st["starts"] == 1
    # 손상된 결과로는 변환하지 않고, 실패도 돈이 더 들지 않게 결과로 돌려준다
    extra = {"temp": tmp_path / "tmp"}
    bad = call(remote.convert, key="k3", adapter_sha256="0" * 64)
    assert not bad["ok"] and "손상" in bad["error"]


def test_pieces_join_back(tmp_path):
    (tmp_path / "a.gguf").write_bytes(MODEL)
    info = job.cut(tmp_path / "a.gguf", tmp_path / "p", size=1000)
    job.join(info, tmp_path / "p", tmp_path / "b.gguf")
    assert (tmp_path / "b.gguf").read_bytes() == MODEL
    (tmp_path / "p/0001").write_bytes(b"x" * 1000)
    with pytest.raises(job.JobError):
        job.join(info, tmp_path / "p", tmp_path / "c.gguf")
    assert not (tmp_path / "c.gguf").exists() and sub("tools").is_dir()


def test_changed_converter_is_refused(tmp_path):
    with pytest.raises(job.JobError):
        job._write_source({job.CONVERTER: b"print(1)"}, tmp_path / "conv")
    assert not (tmp_path / "conv").exists() and not job.source_ok(tmp_path)

"""궁극기 인식기 학습. 그린 그림과 가짜 라벨만 쓴다."""

import json
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from owc_core.analyze import Cancelled
from owc_core.hud.ult import ACTIVE, BLANK, UltReader
from owc_trainer.contract import UltSample
from owc_trainer.parts import list_parts
from owc_trainer.ult import draw, synth, train, train_ult

REAL = Path.home() / "OW_commentary_data"


@pytest.fixture(scope="module")
def painter():
    torch.set_num_threads(2)
    return synth.Painter(draw.make_bank(np.random.default_rng(0), 0.05), "cpu", 0)


@pytest.fixture
def tiny(monkeypatch):
    """학습이 끝까지 이어지는지만 보는 아주 작은 크기."""
    torch.set_num_threads(2)
    monkeypatch.setattr(train, "CPU_PLAN", train.Plan(steps=3, batch=32, bank=0.03, check=64))
    monkeypatch.setattr(train, "CPU_MORE", train.Plan(steps=2, batch=32, bank=0.03, check=64, rate=1e-3))


def fakes(painter: synth.Painter, n: int, videos: list[str], state: str | None = None) -> list[UltSample]:
    """승인된 라벨인 척하는 그린 그림."""
    crops, want = train._exam(painter, n if state is None else n * 8)
    out = []
    for c, v in zip(crops, want):
        kind = "unreadable" if v is None else "ready" if v == 100 else "active" if v == ACTIVE else "number"
        if state in (None, kind) and len(out) < n:
            out.append(UltSample(crop=c, state=kind, value=v if kind == "number" else None, video=videos[len(out) % len(videos)]))
    return out


def test_drawn_pictures_follow_the_reader_contract(painter):
    b = painter.batch(200)
    assert b.image.shape == (200, 3, 76, 96) and b.image.dtype == torch.float32
    assert -0.5 <= float(b.image.min()) and float(b.image.max()) <= 0.5
    assert torch.allclose(b.state.sum(1), torch.ones(200))
    number = b.state[:, 0] > 0
    assert set(b.tens[number].tolist()) <= {*range(1, 10), BLANK} and set(b.ones[number].tolist()) <= set(range(10))
    share = b.state.mean(0)
    assert share[0] > 0.5 and share[1] > 0.1 and share[2] > 0.1


def test_same_seed_draws_the_same(painter):
    bank = draw.make_bank(np.random.default_rng(3), 0.03)
    a, b = (synth.Painter(bank, "cpu", 7).batch(40) for _ in range(2))
    assert torch.equal(a.image, b.image) and torch.equal(a.ones, b.ones)


def test_works_without_any_font(monkeypatch, tmp_path):
    monkeypatch.setattr(draw, "FONTS", tmp_path)
    bank = draw.make_bank(np.random.default_rng(1), 0.03)
    assert len(bank.glyphs) >= 4 and len(bank.icons) >= 4
    assert synth.Painter(bank, "cpu", 1).batch(32).image.isfinite().all()


def test_trains_from_drawn_pictures_only(tiny, tmp_path):
    seen = []
    r = train_ult([], tmp_path / "out", progress=lambda x, s: seen.append((x, s)), device="cpu")
    assert r.onnx == tmp_path / "out" / "ult.onnx" and r.onnx.stat().st_size < 2_000_000
    assert [p.name for p in r.onnx.parent.iterdir()] == ["ult.onnx"]
    assert r.samples == 0 and "ult_accuracy" not in r.metrics and 0 <= r.metrics["ult_synthetic"] <= 1
    assert "승인한 라벨이 없어" in " ".join(r.notes)
    assert seen[0][0] == 0 and seen[-1][0] == 1 and [x for x, _ in seen] == sorted(x for x, _ in seen)
    got = UltReader(r.onnx).read([np.zeros((76, 96, 3), np.uint8)] * 10)
    assert len(got) == 10


def test_cancel_leaves_nothing(tiny, tmp_path):
    stop = threading.Event()
    stop.set()
    with pytest.raises(Cancelled):
        train_ult([], tmp_path / "early", cancel=stop, device="cpu")
    stop.clear()
    with pytest.raises(Cancelled):
        train_ult([], tmp_path / "late", cancel=stop, device="cpu", progress=lambda x, _: stop.set() if x > 0.9 else None)
    assert not list(tmp_path.rglob("*.onnx*"))


def test_base_is_made_once_and_never_learns_labels(tiny, painter, tmp_path):
    base, texts = tmp_path / "base", []
    go = lambda name, s: train_ult(s, tmp_path / name, device="cpu", base=base, progress=lambda x, t: texts.append((x, t)))  # noqa: E731
    go("a", fakes(painter, 40, ["a"]))
    [file] = base.iterdir()
    made = file.read_bytes()
    assert any("처음 한 번만" in t for _, t in texts) and [x for x, _ in texts] == sorted(x for x, _ in texts)
    texts.clear()
    r = go("b", fakes(painter, 60, ["a", "b", "c"]))
    assert not any("처음 한 번만" in t for _, t in texts) and any("승인한 라벨을 배우는" in t for _, t in texts)
    assert r.samples == 40 and [x for x, _ in texts] == sorted(x for x, _ in texts)
    assert [f.name for f in base.iterdir()] == [file.name] and file.read_bytes() == made


def test_broken_base_is_made_again(tiny, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    file = train._base_file(base, "cpu")
    file.write_bytes(b"broken")
    assert train_ult([], tmp_path / "out", device="cpu", base=base).onnx.is_file()
    assert train._load_base(base, "cpu") is not None


def test_labels_are_split_by_video(painter):
    s = fakes(painter, 60, ["a", "b", "c", "d"])
    learn, test = train.split(s)
    assert learn and test and not {x.video for x in learn} & {x.video for x in test}
    # 라벨이 늘어도 시험용 영상은 그대로다
    more = s + [UltSample(crop=s[0].crop, state="ready", video="a")]
    assert {x.video for x in train.split(more)[1]} == {x.video for x in test}


def test_crowded_video_is_used_for_learning(painter):
    s = fakes(painter, 60, ["big"]) + fakes(painter, 6, ["small"])
    learn, test = train.split(s)
    assert {x.video for x in learn} == {"big"} and {x.video for x in test} == {"small"}


def test_one_video_still_holds_some_out(painter):
    learn, test = train.split(fakes(painter, 50, ["only"]))
    assert (len(learn), len(test)) == (40, 10)
    assert train.split([]) == ([], [])


def test_few_labels_do_not_claim_accuracy(tiny, painter, tmp_path):
    r = train_ult(fakes(painter, 12, ["a", "b"]), tmp_path, device="cpu")
    assert r.samples == 6 and "ult_accuracy" not in r.metrics
    assert "정확도를 재지 않았습니다" in " ".join(r.notes)


def test_labels_give_real_accuracy(tiny, painter, tmp_path):
    r = train_ult(fakes(painter, 150, ["a", "b", "c"]), tmp_path, device="cpu")
    assert r.samples == 100
    m = r.metrics
    assert m["ult_accuracy"] + m["ult_wrong"] + m["ult_unknown"] == pytest.approx(1, abs=2e-3)
    assert "학습에 쓰지 않은 영상" in " ".join(r.notes)


def test_rare_values_are_not_drowned(painter):
    """준비 완료만 잔뜩 승인해도 드문 숫자가 묻히지 않고, 라벨이 적으면 그린 그림이 대부분을 차지한다."""
    pool = train._Pool(fakes(painter, 90, ["a"], "ready") + fakes(painter, 4, ["a"], "number"), painter)
    b = pool.batch(400)
    assert (b.state[:, 0] > 0).float().mean() > 0.12
    assert b.image.shape == (400, 3, 76, 96) and pool.share < 0.12


# ---------------------------------------------------------------- 비공개 자료가 있을 때만


def _private_eval() -> tuple[list[dict], np.ndarray]:
    d = REAL / "labels" / "ult_eval"
    if not (d / "labels.json").is_file():
        pytest.skip("비공개 평가 자료가 없습니다")
    # 뒤쪽 절반은 마지막에 한 번 재려고 남겨 둔 것이라 여기서 쓰지 않는다
    items = [x for x in json.loads((d / "labels.json").read_text(encoding="utf-8"))["items"] if x["half"] == "dev"]
    return items, np.load(d / "crops.npz")["crops"][[x["i"] for x in items]]


def _errors(onnx: Path, items: list[dict], crops: np.ndarray) -> tuple[float, float]:
    """(틀린 값을 낸 비율, 모름으로 남긴 비율)"""
    got = [v for v, _ in UltReader(onnx).read(list(crops))]
    want = [{x["value"]} if x["state"] == "number" else {100} if x["kind"] == "check" else {ACTIVE} if x["kind"] == "icon" else {None, *(x["accept"] or [])} for x in items]
    unknown = sum(v is None and None not in w for v, w in zip(got, want))
    return sum(v not in w for v, w in zip(got, want)) / len(want) - unknown / len(want), unknown / len(want)


def test_saved_reader_reads_real_slots():
    parts = list_parts("ult_reader", REAL / "models" / "parts")
    if not parts:
        pytest.skip("저장된 인식기가 없습니다")
    wrong, unknown = _errors(parts[0].path, *_private_eval())
    assert wrong <= 0.01 and unknown <= 0.05


@pytest.mark.gpu
def test_short_training_already_reads_real_slots(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("그래픽 카드가 없습니다")
    monkeypatch.setattr(train, "GPU_PLAN", train.Plan(steps=700, bank=0.4, check=1024))
    r = train_ult([], tmp_path)
    assert r.metrics["ult_synthetic"] > 0.6
    wrong, unknown = _errors(r.onnx, *_private_eval())
    assert wrong <= 0.05 and unknown <= 0.4

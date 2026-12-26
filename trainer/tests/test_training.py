"""실제 모델과 구조가 같은 아주 작은 무작위 모델을 CPU에서 학습해 본다."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import threading
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from owc_trainer.llm import encode, training
from owc_trainer.llm.encode import Encoder, patches, target_size
from owc_trainer.llm.merge import merge
from owc_trainer.llm.training import Settings, Stopped, TooSlow, groups, load, loss_sum

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<think>", "</think>"]
# 실제 모델의 대화 틀에서 우리가 지나가는 부분만 옮긴 것
TEMPLATE = """{%- macro show(c) %}{%- if c is string %}{{- c }}{%- else %}{%- for x in c %}
{%- if 'image_url' in x %}{{- '<|vision_start|><|image_pad|><|vision_end|>' }}{%- else %}{{- x.text }}{%- endif %}{%- endfor %}{%- endif %}{%- endmacro %}
{%- for m in messages %}{{- '<|im_start|>' + m.role + '\n' + show(m.content)|trim + '<|im_end|>\n' }}{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- else %}{{- '<think>\n' }}{%- endif %}{%- endif %}"""
FAST = Settings(epochs=2, rank=4, alpha=8, dropout=0.1, lr=5e-2, group=4, evals=2, patience=9, save_s=0)


def tiny_model(folder, vocab: dict | None = None, merges: list | None = None, template: str = TEMPLATE):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Tokenizer
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    if vocab is None:
        vocab = {c: i for i, c in enumerate([*bytes_to_unicode().values(), *SPECIAL])}
    tok = Qwen3_5Tokenizer(vocab=vocab, merges=merges or [], eos_token="<|im_end|>", additional_special_tokens=SPECIAL)
    tok.chat_template = template
    tok.save_pretrained(folder)
    ids = {f"{k}_token_id": tok.convert_tokens_to_ids(v) for k, v in (
        ("image", "<|image_pad|>"), ("video", "<|video_pad|>"), ("vision_start", "<|vision_start|>"), ("vision_end", "<|vision_end|>"))}
    torch.manual_seed(0)
    cfg = Qwen3_5Config(
        text_config=dict(
            vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=256, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
            layer_types=["linear_attention", "full_attention"], full_attention_interval=2, tie_word_embeddings=True, max_position_embeddings=8192, initializer_range=0.2,
            rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
        ),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32, num_position_embeddings=2304),
        tie_word_embeddings=True, **ids,
    )
    Qwen3_5ForConditionalGeneration(cfg).save_pretrained(folder)
    return folder


def talk(q: str, a: str, images: list[str]) -> list[dict]:
    return [
        {"role": "system", "content": "시험"},
        {"role": "user", "content": [*({"type": "image_url", "image_url": {"url": u}} for u in images), {"type": "text", "text": q}]},
        {"role": "assistant", "content": [{"type": "text", "text": a}]},
    ]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return tiny_model(tmp_path_factory.mktemp("tiny") / "base")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    (d / "images").mkdir()
    rng = np.random.default_rng(1)
    for i in range(3):
        Image.fromarray(rng.integers(0, 255, (72, 128, 3), np.uint8)).save(d / f"images/{i}.jpg", quality=88)
    rows = [{"id": str(i), "messages": talk(f"상황 {i % 3}", ["밀어요", "빠져요", "기다려요"][i % 3], [f"images/{i % 3}.jpg"] * (i % 2))} for i in range(20)]
    for name, part in (("train", rows[:16]), ("val", rows[16:])):
        (d / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in part) + "\n", encoding="utf-8")
    return d


def test_only_the_answer_is_learned(base, data):
    enc = Encoder(base)
    m = talk("상황", "밀어요", ["images/0.jpg"])
    x = enc(m, data)
    assert enc.tok.decode(x.ids[x.answer :]) == "밀어요<|im_end|>"
    text = enc.tok.decode(x.ids[: x.answer]).replace("<|image_pad|>", "")
    assert text == (
        "<|im_start|>system\n시험<|im_end|>\n<|im_start|>user\n<|vision_start|><|vision_end|>상황<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert (x.ids == enc.pad).sum() == x.grid[0].prod() // 4 and len(enc(m, data, images=False)) == len(x)
    model, _ = load(base, FAST, "cpu")
    model.eval()
    got = loss_sum(model, x, "cpu")
    out = model(input_ids=x.ids[None], pixel_values=x.pixels, image_grid_thw=x.grid, mm_token_type_ids=(x.ids[None] == enc.pad).int())
    want = torch.nn.functional.cross_entropy(out.logits[0, x.answer - 1 : -1], x.ids[x.answer :], reduction="sum")
    assert torch.allclose(got, want, rtol=1e-5)


def test_pictures_match_the_official_processor():
    """transformers의 정식 처리기(Pillow 방식)와 같은지. llama.cpp도 이 방식을 따라 만들었다."""
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

    half = [0.5] * 3
    p = Qwen2VLImageProcessorPil(patch_size=16, size={"shortest_edge": 65536, "longest_edge": 16777216}, image_mean=half, image_std=half)
    rng = np.random.default_rng(0)
    for w, h in ((768, 432), (768, 433), (597, 448), (768, 329)):
        img = Image.fromarray(rng.integers(0, 255, (h, w, 3), np.uint8))
        want = p(images=[img], return_tensors="pt")
        x, g = patches(img)
        assert tuple(want["image_grid_thw"][0].tolist()) == g and target_size(w, h) == (g[2] * 16, g[1] * 16)
        assert torch.allclose(x, want["pixel_values"], atol=1e-5)


@pytest.fixture(scope="module")
def trained(base, data, tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    seen = []
    return work, training.train(base, data, work, FAST, device="cpu", tick=seen.append), seen


def test_training_lowers_loss_and_leaves_the_rest_alone(base, trained):
    work, r, seen = trained
    assert r["ended"] == "done" and r["step"] == 8 and r["val_loss"] < r["val_first"] * 0.8 and seen[-1]["left_s"] == 0
    from safetensors.torch import load_file

    w = load_file(work / "adapter/adapter.safetensors")
    assert all(v.abs().sum() > 0 for v in w.values())  # 첫 층까지 빠짐없이 배웠는지
    model, _ = load(base, FAST, "cpu")
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all("language_model" in n and "lora_" in n for n in names)
    # 선형 어텐션, 일반 어텐션, MLP에 모두 붙었는지
    assert all(any(k in n for n in names) for k in ("in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj", "up_proj"))


def test_resume_gives_the_same_result(base, data, trained, tmp_path):
    n = 0

    def stop() -> bool:
        nonlocal n
        n += 1
        return n > 25  # 검증과 학습 사이사이에 불리므로 몇 번 고친 뒤에 멈춘다

    with pytest.raises(Stopped):
        training.train(base, data, tmp_path, FAST, device="cpu", stop=stop)
    steps = sorted((tmp_path / "ckpt").glob("step-*"))
    assert steps and int(steps[-1].name[5:]) < 8
    # 마지막 저장이 쓰다가 깨졌어도 그 앞의 것으로 이어 간다
    (steps[-1] / "optim.pt").write_bytes(b"broken")
    r = training.train(base, data, tmp_path, FAST, device="cpu")
    want = trained[1]
    assert r["step"] == want["step"] and r["val_loss"] == pytest.approx(want["val_loss"], rel=1e-4)
    # 설정이 다르면 예전 저장을 쓰지 않는다
    r = training.train(base, data, tmp_path, replace(FAST, epochs=1, evals=1), device="cpu")
    assert r["step"] == 4 and r["val"][0][0] == 0


def test_early_stop_and_time_limit(base, data, tmp_path, monkeypatch):
    r = training.train(base, data, tmp_path / "a", replace(FAST, lr=0.0, epochs=5, patience=2), device="cpu")
    assert r["ended"] == "early" and r["best_step"] == 0 and (tmp_path / "a/adapter/adapter.safetensors").is_file()
    clock = [0.0]
    monkeypatch.setattr(training.time, "monotonic", lambda: clock[0])
    slow = lambda i: clock.__setitem__(0, clock[0] + 100)  # noqa: E731
    with pytest.raises(TooSlow):
        training.train(base, data, tmp_path / "b", FAST, device="cpu", limit_s=350, tick=slow)
    clock[0] = 0.0
    r = training.train(base, data, tmp_path / "c", replace(FAST, epochs=4), device="cpu", limit_s=1000, tick=slow)
    assert r["ended"] in ("time", "done") and 4 <= r["step"] < 16 and clock[0] <= 1000


def test_merge_equals_the_trained_model(base, data, trained, tmp_path):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText

    work = trained[0]
    assert merge(base, work / "adapter", tmp_path / "m") == 3 + 4 + 3 * 2
    model, _ = load(base, FAST, "cpu")
    set_peft_model_state_dict(model, load_file(work / "adapter/adapter.safetensors"))
    model.eval()
    merged = AutoModelForImageTextToText.from_pretrained(tmp_path / "m").eval()
    x = Encoder(tmp_path / "m")(talk("상황 1", "빠져요", ["images/1.jpg"]), data)
    with torch.no_grad():
        a, b = loss_sum(model, x, "cpu"), loss_sum(merged, x, "cpu")
    assert torch.allclose(a, b, rtol=1e-3)
    assert {f.name for f in base.iterdir()} == {f.name for f in (tmp_path / "m").iterdir()}
    bad = tmp_path / "bad"
    shutil.copytree(work / "adapter", bad)
    from safetensors.torch import save_file

    w = load_file(bad / "adapter.safetensors")
    save_file({k.replace("layers.0", "layers.9"): v for k, v in w.items()}, bad / "adapter.safetensors")
    with pytest.raises(ValueError, match="자리를 찾지 못한"):
        merge(base, bad, tmp_path / "m2")


def test_order_is_fixed_by_seed():
    a = groups(10, Settings(epochs=2, group=4))
    assert a == groups(10, Settings(epochs=2, group=4)) and sorted(i for g in a[:3] for i in g) == list(range(10))
    assert encode.CTX == __import__("owc_core.commentary.server", fromlist=["CTX"]).CTX


@pytest.mark.skipif(not os.environ.get("OWC_SLOW"), reason="1분쯤 걸려 OWC_SLOW=1일 때만 돌린다")
def test_training_input_is_exactly_what_the_server_reads(tmp_path, monkeypatch):
    """진짜 토크나이저와 대화 틀을 붙인 작은 모델을 변환해 llama.cpp로 켜고(CPU), 서버가 읽은 입력과 학습 입력을 비교한다."""
    monkeypatch.delenv("OWC_DATA_DIR")
    from owc_core.commentary.server import PRESETS, LlamaServer
    from owc_core.paths import base_models_dir, tools_dir
    from owc_trainer.llm import gguf, job

    source, quantize = tools_dir() / f"llama-convert-{job.LLAMA_TAG}", tools_dir() / "llama-vulkan/llama-quantize.exe"
    real = next((p for p in base_models_dir().glob("*/*.gguf") if "mmproj" not in p.name), None)
    if real is None or not job.source_ok(source) or not quantize.is_file():
        pytest.skip("기본 모델이나 변환 도구가 없습니다")
    m = gguf.metadata(real, lists=True)
    base = tiny_model(
        tmp_path / "base", {t: i for i, t in enumerate(m["tokenizer.ggml.tokens"])}, [tuple(x.split(" ")) for x in m["tokenizer.ggml.merges"]],
        m["tokenizer.chat_template"],
    )
    (base / "preprocessor_config.json").write_text(json.dumps({
        "size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "image_processor_type": "Qwen2VLImageProcessorFast",
    }))
    job.to_gguf(base, tmp_path / "out", source=source, quantize=quantize, temp=tmp_path / "tmp", mmproj=True)
    rng, names = np.random.default_rng(0), []
    for i, size in enumerate([(432, 768, 3), (420, 747, 3)]):
        Image.fromarray(rng.integers(0, 255, size, np.uint8)).save(tmp_path / f"{i}.jpg", quality=88)
        names.append(f"{i}.jpg")
    enc = Encoder(base)
    with LlamaServer(tmp_path / "out" / job.MODEL, tmp_path / "out" / job.MMPROJ, PRESETS[2]) as s:
        for pics in ([], names[:1], names):
            talked = talk("왼쪽 팀 5명, 오른쪽 팀 3명 생존.\n궁극기 100%\n", "답", pics)
            ask = json.loads(json.dumps(talked[:-1]))
            for p in ask[1]["content"]:
                if p["type"] == "image_url":
                    raw = (tmp_path / p["image_url"]["url"]).read_bytes()
                    p["image_url"] = {"url": "data:image/jpeg;base64," + base64.b64encode(raw).decode()}
            body = {"messages": ask, "max_tokens": 1, "chat_template_kwargs": {"enable_thinking": False}}
            mine = enc(talked, tmp_path, images=False)
            used = s._client.post("/v1/chat/completions", json=body, timeout=120).json()["usage"]["prompt_tokens"]
            text = s._client.post("/apply-template", json=body, timeout=60).json()["prompt"]
            text = re.sub(r"<__media_\w+__>", "<|vision_start|><|image_pad|><|vision_end|>", text)
            assert text == enc.prompt(talked[:-1]) and used == mine.answer
            if not pics:
                ids = s._client.post("/tokenize", json={"content": text, "parse_special": True}, timeout=60).json()["tokens"]
                assert ids == mine.ids[: mine.answer].tolist()


def test_trial_child_reports_errors_and_stops(tmp_path, monkeypatch):
    """시험 학습은 별도 프로세스에서 돈다. 실패가 글로 돌아오고, 멈추면 바로 꺼진다."""
    from owc_core.analyze import Cancelled
    from owc_trainer.llm import job, trial

    spec = {"work": str(tmp_path / "w"), "data": "없음", "out": "o", "tools": str(tmp_path / "t"), "settings": {}, "limit_s": 9}
    (tmp_path / "t" / f"llama-convert-{job.LLAMA_TAG}").mkdir(parents=True)  # 내용이 다른 변환 도구
    with pytest.raises(job.JobError, match="변환 도구 폴더"):
        trial._follow(spec, print, threading.Event(), tmp_path / "log.txt")
    off = threading.Event()
    off.set()
    with pytest.raises(Cancelled):
        trial._follow(spec, print, off, tmp_path / "log.txt")


def test_trial_records_a_clearly_marked_model(store, monkeypatch):
    from owc_trainer import parts
    from owc_trainer.llm import cost, job, release, trial
    from owc_trainer.llm import dataset as ds
    from test_dataset import example

    store.save_examples([example(i, i * 60.0) for i in range(40)])
    d = ds.export(store)
    monkeypatch.setattr(trial, "quantizer", lambda: "q")
    assert "260건이 더" in trial.blocks(store, d)[0]
    with pytest.raises(job.JobError):
        trial.run(store, d)
    monkeypatch.setattr(cost, "MIN_TRIAL", 20)

    def fake(spec, say, cancel, log):
        for n in (job.MODEL, job.MMPROJ):
            p = os.path.join(spec["out"], n)
            os.makedirs(spec["out"], exist_ok=True)
            open(p, "wb").write(b"GGUF")
        return {"val_loss": 1.0, "val_first": 2.0, "train": 36}

    class Server:
        def __init__(self, *_): ...
        def start(self, cancel=None): ...
        def stop(self): ...
        def chat(self, *_a, **_k):
            return "자리를 지키세요."

    monkeypatch.setattr(trial, "_follow", fake)
    r = trial.run(store, d, server=Server)
    assert r.samples[0] == ("자리를 지키세요.", []) and parts.list_parts("llm")[0].id == r.part
    c = release.llm_choices()[0]
    assert "시험용" in c.warn and c.mmproj.name == job.MMPROJ

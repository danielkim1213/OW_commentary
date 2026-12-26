"""LoRA 추가 학습. 이 PC와 Modal에서 같은 코드가 돈다. owc_core를 import하지 않는다.

- 그림을 읽는 부분(vision)은 얼려 둔다. 그래서 원래의 mmproj 파일을 그대로 쓸 수 있다.
- 한 번에 한 문장씩 넣고 여러 문장의 기울기를 모아 고친다. 길이를 맞추는 빈칸이 필요 없어 실행할 때와 입력이 똑같다.
- 언제 꺼져도 마지막으로 저장한 자리에서 이어 한다. 정해 둔 시간 안에 스스로 끝낸다.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import AutoModelForImageTextToText

from .encode import Encoded, Encoder
from .settings import Settings

# 기본값이면 transformers가 허브에서 계산 코드를 내려받아 실행한다. 정해 둔 패키지 안의 코드만 쓴다
os.environ["USE_HUB_KERNELS"] = "NO"

TARGETS = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)"
)


class Stopped(Exception):
    """사용자가 멈췄을 때. 그 자리까지 저장돼 있다."""


class TooSlow(RuntimeError):
    """정해 둔 시간 안에 자료를 한 바퀴도 돌 수 없을 때. 돈을 더 쓰기 전에 멈춘다."""


def pick_dtype(device: str) -> torch.dtype:
    if device == "cpu":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def load(base: Path, s: Settings, device: str):
    """얼린 기본 모델에 LoRA를 붙인다. (모델, 자료형)"""
    dtype = pick_dtype(device)
    torch.manual_seed(s.seed)
    model = AutoModelForImageTextToText.from_pretrained(str(base), dtype=dtype, attn_implementation="sdpa", local_files_only=True)
    model.to(device)
    model.activation_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(r=s.rank, lora_alpha=s.alpha, lora_dropout=s.dropout, target_modules=TARGETS))
    stray = [n for n, p in model.named_parameters() if p.requires_grad and ("lora_" not in n or "language_model" not in n)]
    if stray:
        raise RuntimeError(f"학습하지 않아야 할 부분이 풀려 있습니다: {stray[0]}")
    return model, dtype


def loss_sum(model, x: Encoded, device: str) -> torch.Tensor:
    """답 부분의 손실을 모두 더한 값. 답이 아닌 자리는 로짓도 만들지 않아 메모리를 아낀다."""
    ids = x.ids.to(device)[None]
    at = torch.arange(x.answer - 1, len(x) - 1, device=device)
    extra = {}
    if x.pixels is not None:
        extra = {
            "pixel_values": x.pixels.to(device), "image_grid_thw": x.grid.to(device),
            "mm_token_type_ids": (ids == model.config.image_token_id).int(),
        }
    out = model(input_ids=ids, logits_to_keep=at, use_cache=False, **extra)
    return F.cross_entropy(out.logits[0].float(), ids[0, x.answer :], reduction="sum")


def rate(step: int, total: int, s: Settings) -> float:
    """처음에 천천히 올렸다가 끝으로 갈수록 줄인다."""
    up = max(1, round(total * s.warmup))
    if step < up:
        return s.lr * (step + 1) / up
    return s.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min((step - up) / max(total - up, 1), 1))))


def groups(n: int, s: Settings) -> list[list[int]]:
    """몇 번째로 고칠 때 어느 문장들을 쓸지. 시드가 같으면 늘 같아서, 이어 할 때도 같은 자리에서 시작한다."""
    out = []
    for e in range(s.epochs):
        order = list(range(n))
        random.Random(f"{s.seed}-{e}").shuffle(order)
        out += [order[i : i + s.group] for i in range(0, n, s.group)]
    return out


class Saver:
    """중간 저장. 새 폴더에 다 쓴 뒤 last.json을 바꾸므로, 쓰다가 꺼지면 바로 앞의 것을 쓴다."""

    def __init__(self, folder: Path, tag: str):
        self.folder, self.tag = Path(folder), tag
        self.folder.mkdir(parents=True, exist_ok=True)

    def save(self, model, opt, scaler, state: dict) -> None:
        d = self.folder / f"step-{state['step']:06d}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
        save_file(_cpu(get_peft_model_state_dict(model)), d / "adapter.safetensors")
        rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}
        torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict(), "rng": rng}, d / "optim.pt")
        write(d / "state.json", {**state, "tag": self.tag})
        write(self.folder / "last.json", {"step": state["step"]})
        for old in sorted(self.folder.glob("step-*"))[:-2]:
            shutil.rmtree(old, ignore_errors=True)

    def load(self, model, opt, scaler) -> dict | None:
        """마지막 저장부터 거꾸로 열어 본다. 자료나 설정이 다르면 쓰지 않는다."""
        for d in sorted(self.folder.glob("step-*"), reverse=True):
            try:
                state = json.loads((d / "state.json").read_text(encoding="utf-8"))
                if state.pop("tag") != self.tag:
                    continue
                more = torch.load(d / "optim.pt", map_location="cpu", weights_only=True)
                weights = load_file(d / "adapter.safetensors")
            except Exception:  # noqa: BLE001 - 쓰다가 꺼진 저장은 어떤 식으로든 깨져 있을 수 있다
                continue
            set_peft_model_state_dict(model, weights)
            opt.load_state_dict(more["opt"])
            scaler.load_state_dict(more["scaler"])
            torch.set_rng_state(more["rng"]["cpu"])
            if more["rng"]["cuda"] and torch.cuda.is_initialized():
                torch.cuda.set_rng_state_all(more["rng"]["cuda"])
            return state
        return None


def _cpu(d: dict) -> dict:
    return {k: v.detach().cpu().contiguous() for k, v in d.items()}


def write(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def train(
    base: Path, data: Path, work: Path, s: Settings, *, limit_s: float = math.inf, device: str | None = None,
    tick: Callable[[dict], None] = lambda _: None, stop: Callable[[], bool] = lambda: False,
) -> dict:
    """data(내보낸 자료)로 학습해 가장 좋은 LoRA를 work/adapter에 남긴다. limit_s 안에 스스로 끝낸다."""
    t0 = time.monotonic()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data, work = Path(data), Path(work)
    enc = Encoder(base)
    rows = {}
    for k, most in (("train", s.max_train), ("val", s.max_val)):
        rows[k] = [json.loads(x)["messages"] for x in (data / f"{k}.jsonl").read_text(encoding="utf-8").splitlines()][:most]
    if not rows["train"] or not rows["val"]:
        raise ValueError("학습용이나 검증용 문장이 없습니다")
    tag = hashlib.sha256(
        json.dumps([asdict(s), str(Path(base).name), (data / "train.jsonl").read_text(encoding="utf-8")], ensure_ascii=False).encode()
    ).hexdigest()

    model, dtype = load(base, s, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s.lr, weight_decay=s.decay)
    scaler = torch.amp.GradScaler(device, enabled=dtype is torch.float16)
    plan = groups(len(rows["train"]), s)
    lap = len(plan) // s.epochs
    every = max(1, lap // s.evals)

    @torch.no_grad()
    def validate() -> float:
        model.eval()
        total = n = 0.0
        for m in rows["val"]:
            if stop():
                raise Stopped()
            x = enc(m, data)
            total, n = total + loss_sum(model, x, device).item(), n + x.answer_len
        model.train()
        return total / n

    saver = Saver(work / "ckpt", tag)
    st = saver.load(model, opt, scaler)
    model.train()
    if st is None:
        first = validate()
        torch.manual_seed(s.seed)
        st = {"step": 0, "total": len(plan), "loss": None, "val": [[0, first]], "best": [0, first], "bad": 0}
        _keep_best(model, work, 0)
    resumed = st["step"]
    saved = began = time.monotonic()
    fresh, eval_s, ended = 0, 0.0, None

    def info(**more) -> dict:
        per = (time.monotonic() - began - eval_s) / fresh if fresh else None
        return {
            "step": st["step"], "total": st["total"], "loss": st["loss"], "val_loss": st["val"][-1][1], "val_first": st["val"][0][1],
            "left_s": None if per is None else round(per * (st["total"] - st["step"])), **more,
        }

    tick(info())
    while ended is None:
        if st["step"] >= st["total"]:
            ended = "done"
            break
        # 남은 시간 안에 끝나도록 바퀴 수를 줄인다. 학습률도 새 길이에 맞춰 끝까지 내려간다
        if fresh >= 3:
            per = (time.monotonic() - began - eval_s) / fresh
            spare = limit_s - (time.monotonic() - t0) - 60 - eval_s / max(len(st["val"]) - 1, 1) * 2
            can = st["step"] + int(spare / (per * 1.05)) if spare < math.inf else st["total"]
            if can < min(lap, st["total"]) and st["step"] < lap:
                raise TooSlow(f"시간 제한 안에 자료를 한 바퀴도 돌 수 없습니다. {per * lap / 60:.0f}분쯤 필요합니다.")
            if can < st["total"]:
                st["total"] = max(can, st["step"])
                if st["step"] >= st["total"]:
                    ended = "time"
                    break
        if stop():
            saver.save(model, opt, scaler, st)
            raise Stopped()
        batch = [enc(rows["train"][i], data) for i in plan[st["step"]]]
        n = sum(x.answer_len for x in batch)
        total = 0.0
        for x in batch:
            part = loss_sum(model, x, device) / n
            scaler.scale(part).backward()
            total += part.item()
        if not math.isfinite(total):
            raise RuntimeError("손실이 계산되지 않습니다. 학습을 멈췄습니다")
        for g in opt.param_groups:
            g["lr"] = rate(st["step"], st["total"], s)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, s.clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        st["step"] += 1
        fresh += 1
        st["loss"] = total if st["loss"] is None else 0.9 * st["loss"] + 0.1 * total
        if st["step"] % every == 0 or st["step"] >= st["total"]:
            a = time.monotonic()
            v = validate()
            eval_s += time.monotonic() - a
            st["val"].append([st["step"], v])
            if v < st["best"][1]:
                st["best"], st["bad"] = [st["step"], v], 0
                _keep_best(model, work, st["step"])
            else:
                st["bad"] += 1
                if st["bad"] >= s.patience:
                    ended = "early"
        if ended is None and time.monotonic() - saved >= s.save_s:
            saver.save(model, opt, scaler, st)
            saved = time.monotonic()
        tick(info())
    saver.save(model, opt, scaler, st)
    best = work / f"best-{st['best'][0]:06d}"
    shutil.rmtree(work / "adapter", ignore_errors=True)
    shutil.copytree(best, work / "adapter")
    seen = sum(len(g) for g in plan[resumed : st["step"]])
    return {
        "ended": ended, "step": st["step"], "total": len(plan), "laps": round(st["step"] / lap, 2), "best_step": st["best"][0],
        "train_loss": st["loss"], "val_loss": st["best"][1], "val_first": st["val"][0][1], "val": st["val"],
        "s_per_example": round((time.monotonic() - began - eval_s) / seen, 3) if seen else None,
        "train": len(rows["train"]), "val_count": len(rows["val"]), "dtype": str(dtype).removeprefix("torch."),
        "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else 0.0,
    }


def _keep_best(model, work: Path, step: int) -> None:
    d = work / f"best-{step:06d}"
    d.mkdir(parents=True, exist_ok=True)
    save_file(_cpu(get_peft_model_state_dict(model)), d / "adapter.safetensors")
    c = model.peft_config["default"]
    write(d / "adapter.json", {"rank": c.r, "alpha": c.lora_alpha})
    for old in work.glob("best-*"):
        if old != d:
            shutil.rmtree(old, ignore_errors=True)

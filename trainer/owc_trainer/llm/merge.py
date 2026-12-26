"""학습한 LoRA를 기본 모델에 합친다. 모델을 메모리에 올리지 않고 가중치 파일을 하나씩 고쳐 쓴다.

기본 모델의 파일 구성과 이름을 그대로 두므로 llama.cpp의 변환 도구가 원래 모델과 똑같이 다룬다.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

PREFIX = "base_model.model."


def merge(base: Path, adapter: Path, out: Path, tick: Callable[[float], None] = lambda _: None) -> int:
    """합친 텐서 수를 돌려준다. 붙일 자리를 찾지 못한 LoRA가 하나라도 있으면 실패한다."""
    base, adapter, out = Path(base), Path(adapter), Path(out)
    conf = json.loads((adapter / "adapter.json").read_text(encoding="utf-8"))
    scale = conf["alpha"] / conf["rank"]
    lora: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in load_file(adapter / "adapter.safetensors").items():
        name, side, _ = k.removeprefix(PREFIX).rsplit(".", 2)
        lora.setdefault(name + ".weight", {})[side] = v
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    done: set[str] = set()
    shards = sorted(base.glob("*.safetensors"))
    for n, f in enumerate(shards):
        new = {}
        with safe_open(f, "pt") as src:
            for k in src.keys():
                w = src.get_tensor(k)
                if k in lora:
                    d = lora[k]["lora_B"].double() @ lora[k]["lora_A"].double() * scale
                    if not torch.isfinite(d).all():
                        raise ValueError(f"학습한 값이 깨져 있습니다: {k}")
                    w = (w.double() + d).to(w.dtype)
                    done.add(k)
                new[k] = w
        save_file(new, out / f.name, metadata={"format": "pt"})
        tick((n + 1) / len(shards))
    if lost := set(lora) - done:
        raise ValueError(f"합칠 자리를 찾지 못한 학습 결과가 있습니다: {sorted(lost)[0]} (모두 {len(lost)}개)")
    for f in base.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy2(f, out / f.name)
    return len(done)

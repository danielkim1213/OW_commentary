"""대화를 학습 입력으로 바꾼다. Modal 컨테이너에서도 쓰므로 owc_core를 import하지 않는다.

실행할 때 llama.cpp가 만드는 입력과 같아야 한다.
- 글: 모델에 들어 있는 대화 틀을 그대로 쓰고, 생각 과정을 끈다. 앞부분(질문)과 답을 따로 토큰으로 바꿔 이어 붙인다.
  실행할 때도 모델은 질문의 토큰이 끝난 자리에서 새 토큰으로 답을 시작하기 때문이다.
- 장면: llama.cpp는 Qwen-VL 그림을 여백 없이 32의 배수로 맞추고 Pillow의 bicubic으로 줄인다. Pillow를 직접 쓰면 같다.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

IMAGE_PAD = "<|image_pad|>"
END = "<|im_end|>"
MIN_TOKENS, MAX_TOKENS = 8, 4096
"""llama.cpp가 그림 한 장에 허용하는 토큰 수."""
CTX = 6144
"""owc_core.commentary.server.CTX와 같다. 이보다 길면 실행할 때 들어가지 않는다."""
REPLY = 160


@dataclass
class Encoded:
    ids: torch.Tensor
    """(길이,) 질문 + 답 + 끝 표시."""
    answer: int
    """답이 시작하는 자리. 여기부터 끝까지만 손실을 계산한다."""
    pixels: torch.Tensor | None
    grid: torch.Tensor | None

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def answer_len(self) -> int:
        return len(self.ids) - self.answer


def target_size(width: int, height: int, patch: int = 16, merge: int = 2) -> tuple[int, int]:
    """그림을 맞출 크기. 두 변이 모두 patch*merge의 배수가 된다."""
    f = patch * merge
    low, high = MIN_TOKENS * f * f, MAX_TOKENS * f * f
    w, h = max(f, round(width / f) * f), max(f, round(height / f) * f)
    if w * h > high:
        b = math.sqrt(width * height / high)
        w, h = max(f, math.floor(width / b / f) * f), max(f, math.floor(height / b / f) * f)
    elif w * h < low:
        b = math.sqrt(low / (width * height))
        w, h = math.ceil(width * b / f) * f, math.ceil(height * b / f) * f
    return w, h


def patches(img: Image.Image, patch: int = 16, merge: int = 2, frames: int = 2) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """(조각 수, 3*frames*patch*patch)와 (1, 세로 조각 수, 가로 조각 수)."""
    img = img.convert("RGB")
    size = target_size(*img.size, patch, merge)
    if img.size != size:
        img = img.resize(size, Image.Resampling.BICUBIC)
    x = (np.asarray(img, np.float32) / 255 - 0.5) / 0.5
    gh, gw = size[1] // patch, size[0] // patch
    x = x.transpose(2, 0, 1).reshape(3, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.transpose(1, 4, 2, 5, 0, 3, 6)[:, :, :, :, :, None]
    x = np.broadcast_to(x, (*x.shape[:5], frames, patch, patch)).reshape(gh * gw, -1)
    return torch.from_numpy(x.copy()), (1, gh, gw)


class Encoder:
    def __init__(self, folder: Path):
        self.tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
        v = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))["vision_config"]
        self.patch, self.merge, self.frames = v["patch_size"], v["spatial_merge_size"], v["temporal_patch_size"]
        self.pad, self.end = (self.tok.convert_tokens_to_ids(x) for x in (IMAGE_PAD, END))
        if not isinstance(self.pad, int) or not isinstance(self.end, int):
            raise ValueError("이 모델의 토크나이저에 그림이나 끝 표시 글자가 없습니다")

    def prompt(self, messages: list[dict]) -> str:
        """실행할 때 서버가 모델에 넣는 글. 답은 이 바로 뒤에서 시작한다."""
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def __call__(self, messages: list[dict], root: Path, images: bool = True) -> Encoded:
        """messages의 마지막은 사람이 승인한 답이다. images를 끄면 그림은 크기만 읽어 길이를 잰다."""
        *ask, reply = messages
        if reply["role"] != "assistant":
            raise ValueError("학습 대화의 마지막은 답이어야 합니다")
        text = "".join(p["text"] for p in reply["content"]).strip()
        names = [p["image_url"]["url"] for m in ask if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url"]
        pixels, grids = [], []
        for name in names:
            with Image.open(Path(root) / name) as img:
                if images:
                    x, g = patches(img, self.patch, self.merge, self.frames)
                    pixels.append(x)
                else:
                    w, h = target_size(*img.size, self.patch, self.merge)
                    g = (1, h // self.patch, w // self.patch)
                grids.append(g)
        ids, left = [], iter(grids)
        for t in self._ids(self.prompt(ask)):
            ids += [t] * (math.prod(next(left)) // self.merge**2) if t == self.pad else [t]
        if next(left, None) is not None:
            raise ValueError("그림 수와 글 속의 그림 자리 수가 다릅니다")
        answer = len(ids)
        ids += [*self._ids(text), self.end]
        if len(ids) - answer < 2:
            raise ValueError("답이 비어 있습니다")
        if answer + REPLY > CTX:
            raise ValueError(f"글이 너무 깁니다 ({answer}토큰). 실행할 때 모델에 들어가지 않습니다")
        return Encoded(
            torch.tensor(ids), answer, torch.cat(pixels) if pixels else None, torch.tensor(grids) if grids else None
        )

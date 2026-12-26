"""궁극기 칸을 읽는 작은 신경망과 ONNX 저장. 규격은 owc_core.hud.ult에 있다."""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path

import torch
from owc_core.hud.ult import BLANK, SIZE, STATES
from torch import nn


def _conv(a: int, b: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class UltNet(nn.Module):
    """그림에서 볼 곳을 여섯 군데 스스로 고른 뒤, 그 자리의 모양으로 십의 자리, 일의 자리, 상태를 정한다.

    틀이 몇 화소 어긋나도 볼 곳이 함께 움직이므로 자리를 고정해 읽는 것보다 덜 흔들린다.
    """

    LOOKS = 6

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(_conv(3, 16, 2), _conv(16, 32, 2))
        self.mid = _conv(32, 32)
        self.down = _conv(32, 64, 2)
        self.deep = _conv(64, 64)
        self.top = _conv(64, 96)
        h, w = (SIZE[1] + 7) // 8, (SIZE[0] + 7) // 8
        y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        self.register_buffer("where", torch.stack([y, x])[None])
        self.look = nn.Conv2d(96 + 2, self.LOOKS, 1)
        self.mix = nn.Sequential(nn.Linear(self.LOOKS * 98, 128), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.tens, self.ones, self.state = nn.Linear(128, BLANK + 1), nn.Linear(128, 10), nn.Linear(128, len(STATES))

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(image)
        x = x + self.mid(x)
        x = self.down(x)
        x = self.top(x + self.deep(x))
        x = torch.cat([x, self.where.expand(x.shape[0], -1, -1, -1).to(x.dtype)], 1)
        a = self.look(x).flatten(2).softmax(2)
        v = self.mix(torch.matmul(a, x.flatten(2).transpose(1, 2)).flatten(1))
        return self.tens(v), self.ones(v), self.state(v)


class _Cooled(nn.Module):
    """확신을 고르게 낮춰 내보낸다. 읽는 쪽의 기준(MIN_CONF)을 넘기기가 그만큼 어려워진다."""

    def __init__(self, net: UltNet, heat: float):
        super().__init__()
        self.net, self.heat = net, heat

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(v / self.heat for v in self.net(image))


def export(net: UltNet, path: Path, heat: float = 1.0) -> None:
    """ONNX 파일 하나로 저장한다. 다 쓴 뒤에 이름을 바꾸므로 중간에 꺼져도 깨진 파일이 남지 않는다."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.onnx")
    was = next(net.parameters()).device
    model = _Cooled(net, heat).cpu().eval()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name in ("onnxscript", "torch.onnx", "torch.utils.flop_counter"):
                logging.getLogger(name).setLevel(logging.ERROR)
            torch.onnx.export(
                model, (torch.zeros(2, 3, SIZE[1], SIZE[0]),), str(tmp), input_names=["image"], output_names=["tens", "ones", "state"],
                dynamic_shapes=({0: torch.export.Dim("n", min=1)},), opset_version=18, external_data=False, dynamo=True, verbose=False,
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
        net.to(was)

"""학습 설정. torch 없이도 읽을 수 있게 따로 둔다."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    epochs: int = 3
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 1e-4
    warmup: float = 0.05
    decay: float = 0.01
    group: int = 8
    """몇 문장을 모아 한 번 고칠지."""
    clip: float = 1.0
    evals: int = 2
    """한 바퀴에 검증을 몇 번 할지."""
    patience: int = 2
    """검증 손실이 이만큼 이어서 나아지지 않으면 멈춘다."""
    seed: int = 7
    save_s: float = 300
    max_train: int | None = None
    max_val: int | None = None

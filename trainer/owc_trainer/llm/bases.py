"""학습의 바탕이 되는 공개 모델. 모두 Apache 2.0이고 로그인 없이 받을 수 있다."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Base:
    key: str
    name: str
    repo: str
    revision: str
    """정해 둔 버전만 받는다. 저장소가 나중에 바뀌어도 같은 모델로 학습한다."""
    size_gb: float
    vram_gb: float
    """LoRA 학습에 필요한 GPU 메모리(bf16)."""
    weights: dict[str, str]
    """가중치 파일과 sha256. 받은 뒤 확인한다."""
    folder: str
    """base_models_dir() 아래에서 학습 전 GGUF와 mmproj를 찾을 폴더."""


BASES: dict[str, Base] = {
    b.key: b
    for b in (
        Base(
            "0.8b", "Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", 1.8, 3,
            {"model.safetensors-00001-of-00001.safetensors": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"},
            "qwen3.5-0.8b",
        ),
        Base(
            "2b", "Qwen3.5-2B", "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc", 4.6, 5,
            {"model.safetensors-00001-of-00001.safetensors": "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"},
            "qwen3.5-2b",
        ),
        Base(
            "4b", "Qwen3.5-4B", "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 9.4, 10,
            {
                "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
                "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
            },
            "qwen3.5-4b",
        ),
    )
}
TRIAL, MAIN = "0.8b", ("4b", "2b")

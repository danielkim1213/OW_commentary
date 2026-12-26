"""라벨 없이 쓸 첫 인식기를 만든다. 사용: python -m owc_trainer.ult"""

from __future__ import annotations

import shutil

from ..parts import new_folder, record
from .train import train_ult


def main() -> None:
    last = ""

    def show(x: float, text: str) -> None:
        nonlocal last
        line = f"{x:4.0%} {text}"
        if line != last:
            print(line, end="\r" if x < 1 else "\n", flush=True)
            last = line

    folder = new_folder("ult_reader")
    try:
        r = train_ult([], folder, progress=show)
        part = record("ult_reader", folder, metrics=r.metrics, note=" ".join(r.notes))
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    print(f"저장했습니다: {part.path}")
    for k, v in r.metrics.items():
        print(f"  {k} = {v:.2%}")
    for n in r.notes:
        print(n)


if __name__ == "__main__":
    main()

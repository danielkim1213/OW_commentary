"""분석한 내용을 파일로 내보낸다."""

from __future__ import annotations

import re
from pathlib import Path


def free_path(folder: Path, name: str) -> Path:
    """전에 저장한 파일을 덮어쓰지 않는 이름. 같은 이름이 있으면 (2), (3)을 붙인다."""
    clean = Path(re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "경기")
    p, n = folder / clean, 2
    while p.exists():
        p, n = folder / f"{clean.stem} ({n}){clean.suffix}", n + 1
    return p

"""영상에 새겨진 자막을 받아쓰기 자료로 바꾼다."""

from __future__ import annotations

import re
import threading
from pathlib import Path

from owc_core.analyze import Progress

from .model import SOURCE_KO, Cue, Source, Track

Region = tuple[float, float, float, float]


class BurnedError(RuntimeError):
    """글을 그대로 화면에 보여준다."""


def default_region() -> Region:
    from owc_core.captions import DEFAULT_REGION

    return DEFAULT_REGION


def read_burned(path: Path, region: Region | None, progress: Progress, cancel: threading.Event) -> Track:
    from owc_core.captions import read_captions

    found = read_captions(path, region=region, progress=progress, cancel=cancel)
    # 자막 앞의 배경 무늬가 줄표나 점으로 읽히는 일이 잦다
    clean = lambda s: re.sub(r"^[-`'·.,\s]+", "", s)  # noqa: E731
    cues = [Cue(start=c.start, end=c.end, text=clean(c.text), note=c.kind.value == "note", p=c.confidence) for c in found if clean(c.text)]
    if not cues:
        raise BurnedError("영상에서 자막을 찾지 못했습니다. '범위'를 눌러 자막이 나오는 자리를 상자로 맞춰 주세요.")
    return Track(id="burned", source=Source.BURNED, name=SOURCE_KO[Source.BURNED], cues=cues)

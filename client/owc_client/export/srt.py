"""해설 자막 파일(SRT)."""

from __future__ import annotations

from collections.abc import Collection

from owc_core.schema import AnalysisResult, CommentaryKind

from ..describe import player


def _stamp(t: float) -> str:
    ms = max(int(round(t * 1000)), 0)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def build_srt(r: AnalysisResult, kinds: Collection[CommentaryKind]) -> str:
    """고른 종류의 문장을 자막으로 만든다. 코칭에는 누구에게 하는 말인지 붙인다."""
    out = []
    for c in sorted((c for c in r.commentary if c.kind in kinds), key=lambda c: (c.start, c.kind.value)):
        text = " ".join(c.text.split())
        if c.kind is CommentaryKind.COACH:
            who = player(r, c.start, c.target_slot) if c.target_slot is not None else "코칭"
            text = f"[{who}] {text}"
        # 자막 프로그램은 꺾쇠를 서식으로 읽어 글자를 숨긴다
        text = text.replace("<", "‹").replace(">", "›")
        end = max(c.end, c.start + 0.5)
        out.append(f"{len(out) + 1}\n{_stamp(c.start)} --> {_stamp(end)}\n{text}\n")
    return "\n".join(out)

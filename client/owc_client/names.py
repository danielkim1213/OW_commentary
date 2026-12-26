"""글자 인식이 틀린 선수 이름을 고친다."""

from __future__ import annotations

import re
from collections.abc import Iterable

from owc_core.schema import AnalysisResult, CommentaryItem, Roster
from pydantic import BaseModel

_WORD = r"0-9A-Za-z_가-힣"
# 한글 이름 뒤에는 조사가 바로 붙는다. 조사가 아닌 글자가 이어지면 더 긴 다른 낱말이다
_JOSA = (
    "이|가|은|는|을|를|의|와|과|도|만|에|에게|에게서|한테|께|께서|로|으로|랑|이랑|나|이나|야|아|보다|부터|까지|처럼|마저|조차|"
    "님|선수|이고|이며|이라|입니다|이었|였"
)


class Rename(BaseModel):
    """사용자가 고친 이름 하나. 다시 분석해도 같은 자리에 다시 넣는다."""

    t: float
    """그 경기 구간의 가운데 시각. 다시 분석하면 구간 경계가 조금 달라질 수 있어 시각으로 찾는다."""
    slot: int
    name: str


def replace_name(text: str, old: str, new: str, others: Iterable[str] = ()) -> str:
    """글에서 old와 정확히 같은 이름만 new로 바꾼다. 더 긴 이름의 일부는 건드리지 않는다."""
    if not old or old == new:
        return text
    # 긴 이름부터 맞춰 봐야 "노을"을 고칠 때 다른 선수 "노을빛"이 걸리지 않는다
    words = sorted({old, *(x for x in others if x)}, key=len, reverse=True)
    pattern = rf"(?<![{_WORD}])(?:{'|'.join(map(re.escape, words))})(?=(?:{_JOSA})*(?![{_WORD}]))"
    return re.sub(pattern, lambda m: new if m.group(0) == old else m.group(0), text)


def same_name(r: AnalysisResult, roster: Roster, slot: int) -> list[tuple[Roster, int]]:
    """함께 고칠 자리. 한 영상에 경기가 여러 개면 같은 이름으로 잘못 읽은 곳이 또 있을 수 있다."""
    old = roster.names[slot]
    if not old:
        return [(roster, slot)]
    return [(ro, i) for ro in r.rosters for i, n in enumerate(ro.names) if n == old]


def sentences_with(
    r: AnalysisResult, items: list[CommentaryItem], places: list[tuple[Roster, int]], new: str
) -> list[tuple[CommentaryItem, str]]:
    """이름을 바꾸면 달라지는 문장과 바뀐 뒤의 글."""
    out = []
    for c in items:
        ro = r.roster_at(c.start)
        hit = next(((x, i) for x, i in places if x is ro), None)
        if hit is None or not ro.names[hit[1]]:
            continue
        text = replace_name(c.text, ro.names[hit[1]], new, ro.names)
        if text != c.text:
            out.append((c, text))
    return out


def rename(
    r: AnalysisResult, items: list[CommentaryItem], roster: Roster, slot: int, new: str, sentences: bool
) -> tuple[list[Rename], int]:
    """이름을 고치고, 원하면 해설 문장 속의 이름도 바꾼다. (고친 기록, 바뀐 문장 수)를 돌려준다."""
    places = same_name(r, roster, slot)
    changed = sentences_with(r, items, places, new) if sentences else []
    for c, text in changed:
        c.text = text
    for ro, i in places:
        ro.names[i] = new
    return [Rename(t=(ro.start + ro.end) / 2, slot=i, name=new) for ro, i in places], len(changed)


def reapply(r: AnalysisResult, renames: list[Rename]) -> None:
    """다시 분석한 결과에 전에 고친 이름을 넣는다."""
    for x in renames:
        if ro := r.roster_at(x.t):
            ro.names[x.slot] = x.name

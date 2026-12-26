"""분석 결과를 사람이 읽는 짧은 글로 바꾼다. 상황판, 타임라인, 내보내기가 같은 말을 쓰게 한다."""

from __future__ import annotations

import re

from owc_core.commentary.engine import NOTABLE
from owc_core.commentary.prompt import means
from owc_core.commentary.situation import MIN_VIEW
from owc_core.heroes import HeroTable
from owc_core.schema import (
    EVENT_KO, SEGMENT_KO, TEAM_SIZE, VIEW_KO, AnalysisResult, CommentaryItem, CommentaryKind, CommentarySource, Event, EventType, Segment,
    SegmentKind, Side, StatusSpan, ViewKind, ViewSpan, held_ko, side_of,
)
from owc_core.ui.player import format_time

MAIN_EVENTS = (NOTABLE | {EventType.CAPTURE, EventType.SCORE}) - {EventType.BIG_DAMAGE}
"""리포트의 주요 사건."""
FOLLOWING = (ViewKind.FIRST_PERSON, ViewKind.THIRD_PERSON)
"""한 선수를 따라가는 화면. 이때만 그 선수를 코칭한다."""


def pretty(name: str) -> str:
    """영상 파일 이름을 제목처럼 다듬는다. 확장자와 내려받기 프로그램이 붙인 앞뒤 꼬리를 떼고, 띄어쓰기 대신 쓴 기호를 되돌린다."""
    s = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", name)
    s = re.sub(r"^[\w.]*(?:YouTube|youtube)\w*?_(?:Media|Shorts|Video)_[\w-]{11}_", "", s)
    s = re.sub(r"(?:_\d{3})?_\d{3,4}p\d*$", "", s)
    if " " not in s:
        s = s.replace("_", " ")
        s = re.sub(r"(?<=[^\W\d_])-|-(?=[^\W\d_])", " ", s) if s.count("-") >= 3 else s
    return " ".join(s.split()) or name


def team(r: AnalysisResult, t: float, side: Side) -> str:
    """팀 이름을 모르면 화면 왼쪽은 블루, 오른쪽은 레드. 해설 문장과 같은 규칙이다."""
    ro = r.roster_at(t)
    name = (ro.team_left if side is Side.LEFT else ro.team_right) if ro else None
    return name or ("블루" if side is Side.LEFT else "레드")


def name_of(r: AnalysisResult, t: float, slot: int) -> str | None:
    ro = r.roster_at(t)
    return ro.names[slot] if ro else None


def player(r: AnalysisResult, t: float, slot: int, table: HeroTable | None = None) -> str:
    """'이름(영웅)'. 이름을 모르면 '블루 2번'. table을 주지 않으면 영웅은 뺀다."""
    name = name_of(r, t, slot) or f"{team(r, t, side_of(slot))} {slot % TEAM_SIZE + 1}번"
    f = r.frame_at(t)
    hero = table.name(f.slot(slot).hero) if table and f else None
    return f"{name}({hero})" if hero else name


def span(a: float, b: float) -> str:
    return f"{format_time(a)}~{format_time(b)}"


def event_text(r: AnalysisResult, e: Event, table: HeroTable) -> str:
    who = ""
    if e.slot is not None:
        # 영웅을 바꾼 사건에서는 바뀐 영웅이 이름 옆에 또 나오지 않게 선수 이름만 쓴다
        name = player(r, e.t, e.slot, None if e.type is EventType.HERO_SWAP else table)
        side = team(r, e.t, side_of(e.slot))
        who = name if name.startswith(side) else f"{side} {name}"
    d = e.data
    match e.type:
        case EventType.DEATH if d.get("killer") is not None:
            k = d["killer"]
            by, side = player(r, e.t, k, table), team(r, e.t, side_of(k))
            helped = ", ".join(player(r, e.t, x) for x in d.get("assists", ()))
            return f"{by if by.startswith(side) else f'{side} {by}'} → {who} · {means(d)}" + (f" · 도움 {helped}" if helped else "")
        case EventType.DEATH if d.get("alone"):
            return f"{who} 사망 · 잡은 선수 없음"
        case EventType.HERO_SWAP:
            a, b = table.name(d.get("before")), table.name(d.get("after"))
            return f"{who} 영웅 교체" + (f": {a} → {b}" if a and b else f": {b}" if b else "")
        case EventType.BIG_DAMAGE:
            return f"{who} 체력 {round(d.get('before', 0) * 100)}% → {round(d.get('after', 0) * 100)}%"
        case EventType.OBJECTIVE:
            return f"목표 변경: {d.get('after') or '모름'}"
        case EventType.CAPTURE:
            return f"{team(r, e.t, e.side)} 거점 점령" if e.side else "거점이 비었습니다"
        case EventType.SCORE:
            return f"점수 {d.get('left')} : {d.get('right')}"
        case EventType.FIGHT_END if e.side:
            return f"교전 끝 · {team(r, e.t, e.side)} 승"
    return f"{who} {EVENT_KO[e.type]}".strip()


def status_text(r: AnalysisResult, x: StatusSpan, table: HeroTable) -> str:
    name, side = player(r, x.start, x.slot, table), team(r, x.start, side_of(x.slot))
    return f"{name if name.startswith(side) else f'{side} {name}'} {held_ko(x.kind, x.by)} {max(r.played(x.end) - r.played(x.start), 0.1):.1f}초"


def fight_number(r: AnalysisResult, s: Segment) -> int:
    return [x.id for x in r.segments if x.kind is SegmentKind.FIGHT].index(s.id) + 1


def count(r: AnalysisResult, s: Segment, type_: EventType) -> tuple[int, int]:
    """구간 안에서 일어난 사건의 수 (왼쪽 팀, 오른쪽 팀)."""
    ids = set(s.events)
    sides = [e.side for e in r.events if e.id in ids and e.type is type_]
    return sides.count(Side.LEFT), sides.count(Side.RIGHT)


def segment_text(r: AnalysisResult, s: Segment) -> str:
    if s.kind is not SegmentKind.FIGHT:
        return f"{SEGMENT_KO[s.kind]} {span(s.start, s.end)}"
    a, b = count(r, s, EventType.DEATH)
    blue, red = team(r, s.start, Side.LEFT), team(r, s.start, Side.RIGHT)
    return f"교전 {fight_number(r, s)} · {span(s.start, s.end)} · {winner_text(r, s)}\n사망 {blue} {a}명, {red} {b}명"


def winner_text(r: AnalysisResult, s: Segment) -> str:
    return f"{team(r, s.start, s.winner)} 승" if s.winner else "승패 불분명"


def view_text(r: AnalysisResult, v: ViewSpan) -> str:
    kind = VIEW_KO[v.kind]
    return kind if v.pov is None or v.kind is ViewKind.NO_GAME else f"{player(r, v.start, v.pov)} {kind}"


def source_text(c: CommentaryItem) -> str:
    return {CommentarySource.MODEL: "모델", CommentarySource.RULE: "규칙", CommentarySource.HUMAN: "직접 입력"}[c.source]


def issue_text(c: CommentaryItem) -> str | None:
    """사실 검사에서 걸린 점. 규칙 문장에 붙은 것은 버린 모델 답의 문제다."""
    if not c.issues:
        return None
    return "모델의 답이 사실과 달라 규칙 문장으로 바꿨습니다" if c.source is CommentarySource.RULE else "사실과 다를 수 있습니다"


def calls(items: list[CommentaryItem]) -> list[CommentaryItem]:
    return [c for c in items if c.kind is CommentaryKind.CALL]


def coaching(items: list[CommentaryItem]) -> list[CommentaryItem]:
    return [c for c in items if c.kind is CommentaryKind.COACH]


def why_no_coaching(r: AnalysisResult, items: list[CommentaryItem], places: list[tuple[float, float, int]]) -> str:
    """고른 선수의 코칭이 없는 이유. places는 그 선수가 있던 (시작, 끝, 칸)들."""
    if not items:
        return "아직 해설을 만들지 않았습니다."
    mine = [
        v.duration for v in r.views if v.kind in FOLLOWING and any(v.pov == s and v.start < b and a < v.end for a, b, s in places)
    ]
    if not mine:
        return "이 영상에는 이 선수의 시점이 나오지 않습니다. 코칭은 화면이 그 선수를 따라갈 때만 만듭니다."
    if max(mine) < MIN_VIEW:
        return f"이 선수의 시점이 {MIN_VIEW:.0f}초도 이어지지 않아 코칭하지 않았습니다. 짧게 스친 화면으로는 상황을 판단하기 어렵습니다."
    if any(c.source is CommentarySource.MODEL for c in items):
        return "이 선수의 시점은 있지만 코칭할 만한 순간을 찾지 못했습니다."
    return "이 선수의 시점은 있지만 규칙으로 말할 만한 상황이 없었습니다. 해설 모델로 만들면 더 나올 수 있습니다."


def unread(r: AnalysisResult) -> list[tuple[float, float, str]]:
    """분석하지 못한 구간 (시작, 끝, 이유). 1초가 안 되는 것은 뺀다."""
    out: list[tuple[float, float, str]] = []
    ends = [f.t for f in r.frames[1:]] + [r.video.duration]
    before = ""
    for f, end in zip(r.frames, ends):
        v = None if f.hud else r.view_at(f.t)
        why = "" if f.hud else "경기 화면이 아님" if v and v.kind is ViewKind.NO_GAME else "화면 위쪽의 상태 표시가 안 보임"
        if why and why == before:
            out[-1] = (out[-1][0], end, why)
        elif why:
            out.append((f.t, end, why))
        before = why
    return [x for x in out if x[1] - x[0] >= 1.0]

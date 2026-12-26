"""상황을 글로 바꾼다. 이 파일을 고치면 PROMPT_VERSION을 올리고 모델을 다시 학습해야 한다."""

from __future__ import annotations

import re

from ..heroes import ROLE_KO, HeroTable
from ..schema import (
    SEGMENT_KO, TEAM_SIZE, VIEW_KO, CommentaryKind, EventType, Side, Situation, SituationEvent, SituationPlayer, SituationStatus, StatusKind, held_ko,
    TrainingExample, side_of,
)

PROMPT_VERSION = 6

SYSTEM = (
    "당신은 오버워치 경기를 보는 해설자이자 코치입니다. "
    "주어진 상황에 적힌 사실만 말하고, 적혀 있지 않은 일은 지어내지 않습니다. "
    "방어구는 맞을 때 피해를 줄여 주고, 보호막은 한동안 맞지 않으면 저절로 차며, 추가 체력은 잠깐 있다가 사라집니다. "
    "기절하거나 잠든 선수는 움직이지 못하고, 치유가 차단된 선수는 회복받지 못합니다. "
    "나노 강화제를 받은 선수는 몇 초 동안 더 세고 잘 버팁니다. "
    "에임은 평가하지 않고 상황 판단과 플레이 방향만 말합니다. "
    "한국어 존댓말로 한두 문장만 답합니다."
)
ASK = {
    CommentaryKind.CALL: "지금 어떤 상황인지 해설해 주세요.",
    CommentaryKind.COACH: "{who} 선수가 지금 무엇을 해야 하는지 이유와 함께 알려 주세요.",
}


def team_name(s: Situation, side: Side) -> str:
    """팀 이름이 없으면 화면 왼쪽은 블루, 오른쪽은 레드로 부른다."""
    return (s.team_left or "블루") if side is Side.LEFT else (s.team_right or "레드")


def who(s: Situation, slot: int, table: HeroTable) -> str:
    """'이름(영웅)'. 하나만 알면 그것만, 둘 다 모르면 '블루 2번'."""
    p = next((x for x in s.players if x.slot == slot), None)
    name, hero = (p.name, table.name(p.hero)) if p else (None, None)
    if name and hero:
        return f"{name}({hero})"
    return name or hero or f"{team_name(s, side_of(slot))} {slot % TEAM_SIZE + 1}번"


def clock(v: float) -> str:
    return f"{int(v) // 60}:{int(v) % 60:02d}"


def ro(word: str) -> str:
    """받침에 맞춘 '으로/로'."""
    k = (ord(word[-1]) - 0xAC00) % 28 if word and "가" <= word[-1] <= "힣" else 0
    return word + ("로" if k in (0, 8) else "으로")


def means(d: dict) -> str | None:
    """사망 사건에 적힌 처치 방법. 누가 잡았는지 모르면 None."""
    if d.get("killer") is None:
        return None
    if d.get("skill"):
        return d.get("skill_name") or "스킬"
    return "치명타" if d.get("crit") else "기본 공격"


def has(s: Situation, slot: int, *kinds: StatusKind) -> bool:
    """지금 그 상태인가."""
    return any(x.now and x.slot == slot and x.kind in kinds for x in s.statuses or [])


def _player(p: SituationPlayer, s: Situation, table: HeroTable) -> str:
    h = table.get(p.hero)
    out = [f"- {who(s, p.slot, table)}"]
    if h:
        out.append(ROLE_KO[h.role])
    if p.alive is False:
        out.append("사망")
    elif p.hp is not None:
        kinds = ", ".join(f"{ko} {v}" for ko, v in (("방어구", p.armor), ("보호막", p.shield), ("추가 체력", p.over)) if v)
        out.append(f"체력 {p.hp}%" + (f" ({kinds} 포함)" if kinds else ""))
    if p.alive is not False:
        held = {x.kind: x for x in s.statuses or [] if x.now and x.slot == p.slot}
        out += [f"{held_ko(k, held[k].by)} 상태" if held[k].by is None else f"{held_ko(k, held[k].by)} 받음" for k in StatusKind if k in held]
    if p.ult is not None:
        ult = f" ({h.ult})" if h else ""
        out.append(f"궁극기 사용 중{ult}" if p.ult_active else f"궁극기 준비됨{ult}" if p.ult >= 100 else f"궁극기 {p.ult}%{ult}")
    return " · ".join(out)


def _event(e: SituationEvent, s: Situation, table: HeroTable) -> str | None:
    name = who(s, e.slot, table) if e.slot is not None else ""
    team = f"{team_name(s, side_of(e.slot))} " if e.slot is not None else ""
    d = e.data
    match e.type:
        case EventType.DEATH:
            what = f"{team}{name} 사망"
            if d.get("killer") is not None:
                what += f" (처치: {team_name(s, side_of(d['killer']))} {who(s, d['killer'], table)}, {means(d)}"
                what += (", 도움: " + ", ".join(who(s, x, table) for x in d["assists"]) if d.get("assists") else "") + ")"
            elif d.get("alone"):
                what += " (잡은 선수 없음)"
        case EventType.RESPAWN:
            what = f"{team}{name} 복귀"
        case EventType.ULT_READY:
            what = f"{team}{name} 궁극기 준비 완료"
        case EventType.ULT_USED:
            what = f"{team}{name} 궁극기 사용"
        case EventType.HERO_SWAP:
            a, b = table.name(d.get("before")), table.name(d.get("after"))
            player = next((p.name for p in s.players if p.slot == e.slot and p.name), None) or f"{e.slot % TEAM_SIZE + 1}번"
            what = f"{team}{player} 영웅 교체" + (f": {a} → {b}" if a and b else f": {b}" if b else "")
        case EventType.BIG_DAMAGE:
            what = f"{team}{name} 체력 {round(d.get('before', 0) * 100)}% → {round(d.get('after', 0) * 100)}%"
        case EventType.OBJECTIVE:
            what = f"목표 변경: {d.get('after')}"
        case EventType.CAPTURE:
            what = f"{team_name(s, e.side)} 거점 점령" if e.side else "거점 비어 있음"
        case EventType.SCORE:
            what = f"점수 {d.get('left')} : {d.get('right')}"
        case _:
            return None
    return f"- {e.ago:.0f}초 전 {what}"


def _status(x: SituationStatus, s: Situation, table: HeroTable) -> str:
    return f"- {x.ago:.0f}초 전 {team_name(s, side_of(x.slot))} {who(s, x.slot, table)} {held_ko(x.kind, x.by)}" + (" 받음" if x.by is not None else "") + (" (지금도)" if x.now else f" ({x.length:.1f}초)")


def render_situation(s: Situation, table: HeroTable) -> str:
    """상황을 사람이 읽을 수 있는 글로 바꾼다. 모르는 값은 줄에서 뺀다."""
    lines = [f"[구간] {SEGMENT_KO[s.phase]}"]
    view = VIEW_KO[s.view]
    lines.append(f"[화면] {who(s, s.pov, table)} {view}" if s.pov is not None else f"[화면] {view}")
    goal = [s.objective] if s.objective else []
    for side, c, p in ((Side.LEFT, s.clock_left, s.progress_left), (Side.RIGHT, s.clock_right, s.progress_right)):
        bits = ([f"시간 {clock(c)}"] if c is not None else []) + ([f"진행 {p}"] if p else [])
        if bits:
            goal.append(f"{team_name(s, side)} {' '.join(bits)}")
    if s.score_left is not None and s.score_right is not None:
        goal.append(f"점수 {s.score_left}:{s.score_right}")
    if s.owner:
        goal.append(f"거점은 {team_name(s, s.owner)}가 차지")
    if s.opens_in is not None:
        goal.append(f"다음 거점이 열릴 때까지 {s.opens_in:.0f}초")
    if s.overtime:
        goal.append("추가 시간")
    if goal:
        lines.append("[목표] " + " · ".join(goal))
    if s.stale >= 1:
        lines.append(f"[참고] 아래 값은 {s.stale:.0f}초 전 화면에서 읽은 것")
    for side, alive in ((Side.LEFT, s.alive_left), (Side.RIGHT, s.alive_right)):
        lines.append(f"[{team_name(s, side)}]" + (f" {alive}명 생존" if alive is not None else ""))
        lines += [_player(p, s, table) for p in s.players if side_of(p.slot) is side]
    recent = [(e.ago, x) for e in s.events if (x := _event(e, s, table))] + [(x.ago, _status(x, s, table)) for x in s.statuses or []]
    recent = [x for _, x in sorted(recent, key=lambda x: -x[0])]
    lines.append(f"[최근 {s.window:.0f}초]")
    lines += recent or ["- 기록된 사건 없음"]
    return "\n".join(lines)


def ask(s: Situation, kind: CommentaryKind, table: HeroTable) -> str:
    if kind is CommentaryKind.COACH:
        if s.target_slot is None:
            raise ValueError("코칭할 선수(target_slot)가 정해지지 않았습니다")
        return ASK[kind].format(who=who(s, s.target_slot, table))
    return ASK[kind]


def messages(s: Situation, kind: CommentaryKind, table: HeroTable, images: list[str] | None = None) -> list[dict]:
    """모델에 넣는 대화. images는 frame_times 순서의 data URI나 파일 경로다."""
    text = render_situation(s, table)
    if images:
        ago = ", ".join(f"{max(s.t - x, 0):.0f}초 전" for x in s.frame_times[: len(images)])
        text = f"[장면] {ago}\n{text}"
    text = f"{text}\n\n{ask(s, kind, table)}"
    content: list[dict] = [{"type": "image_url", "image_url": {"url": u}} for u in images or []]
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [*content, {"type": "text", "text": text}]},
    ]


def training_messages(e: TrainingExample, table: HeroTable, images: list[str] | None = None) -> list[dict]:
    """학습용 대화. 실행할 때와 입력이 똑같고 끝에 사람이 승인한 문장이 붙는다."""
    return [*messages(e.situation, e.kind, table, images), {"role": "assistant", "content": [{"type": "text", "text": e.text.strip()}]}]


def clean_reply(raw: str) -> str:
    """모델 답에서 생각 과정, 제목, 따옴표를 걷어 낸다."""
    s = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    s = re.sub(r"^\s*(?:\*\*)?(?:해설|코칭|답변)(?:\*\*)?\s*[:：]\s*", "", s.strip())
    s = re.sub(r"[*#`]+", "", s)
    return re.sub(r"\s+", " ", s).strip(" \"'“”")

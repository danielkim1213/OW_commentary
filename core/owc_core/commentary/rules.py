"""규칙만으로 만드는 예비 해설. 모델이 없거나 모델의 답이 사실과 어긋날 때 쓴다.

화면에서 읽은 값에서 바로 나오는 말만 한다. 같은 말을 되풀이하지 않게 표현을 여러 개 두고, 최근에 쓴 문장(used)은 피한다.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection

from ..heroes import ROLE_KO, HeroTable
from ..schema import SLOTS, TEAM_SIZE, EventType, SegmentKind, Side, Situation, SituationEvent, SituationPlayer, StatusKind, side_of
from .prompt import has, means, ro, team_name, who

RECENT = 6.0
LOW = 35
"""체력이 이만큼(%) 이하면 위험하다고 본다."""
APART = 6.0
"""두 사망이 이보다 떨어져 있으면 한 명씩 따로 쓰러진 것으로 본다."""
AFTER = 0.8
"""기절이나 수면이 풀리고 이 시간(초) 안에 쓰러졌으면 그 때문으로 본다. 죽는 순간에는 표시가 먼저 사라진다."""


def _team(s: Situation, side: Side) -> str:
    name = team_name(s, side)
    return name if name.endswith("팀") else f"{name} 팀"


def _shape(text: str) -> str:
    return re.sub(r"\d+", "#", text.split(" 상대에게 준비된")[0])


def _pick(options: list[list[str]], used: Collection[str], turn: int) -> str | None:
    """앞의 묶음이 더 중요하다. 숫자나 표현만 다른 조언도 이미 한 말로 본다."""
    said = {_shape(x) for x in used}
    for same in options:
        if not any(_shape(x) in said for x in same):
            return same[turn % len(same)]
    return None


def _role(p: SituationPlayer | None, table: HeroTable) -> str | None:
    h = table.get(p.hero) if p else None
    return ROLE_KO[h.role] if h else None


def _people(s: Situation, events: list[SituationEvent], table: HeroTable) -> str:
    """'블루 가, 나 선수'. 같은 팀은 팀 이름을 한 번만 쓴다."""
    out = []
    for side in dict.fromkeys(side_of(e.slot) for e in events):
        names = dict.fromkeys(who(s, e.slot, table) for e in events if side_of(e.slot) is side)
        team = team_name(s, side)
        out.append(", ".join(n if n.startswith(f"{team} ") else f"{team} {n}" if k == 0 else n for k, n in enumerate(names)))
    return ", ".join(out) + " 선수"


def _numbers(s: Situation, turn: int) -> str | None:
    a, b = s.alive_left, s.alive_right
    if a is None or b is None or s.stale >= 2:
        return None
    if a == b:
        return f"인원은 {a}대{b}{'으로' if b == 3 else '로'} 같습니다." if a else None
    ahead, behind, hi, lo = (Side.LEFT, Side.RIGHT, a, b) if a > b else (Side.RIGHT, Side.LEFT, b, a)
    if lo == 0:
        return f"{_team(s, behind)}은 모두 쓰러졌습니다."
    ro = "으로" if lo == 3 else "로"
    if hi - lo >= 2:
        return (f"{_team(s, ahead)}이 {hi}대{lo}{ro} 크게 앞섭니다.", f"{hi}대{lo}, {_team(s, ahead)}이 확실히 유리합니다.")[turn % 2]
    return (f"{_team(s, ahead)}이 {hi}대{lo}{ro} 앞섭니다.", f"{hi}대{lo}{ro} {_team(s, ahead)}이 한 명 많습니다.")[turn % 2]


def _killed(s: Situation, deaths: list[SituationEvent], table: HeroTable, first: bool) -> str | None:
    """누가 누구를 무엇으로 잡았는지. 한 명이라도 모르거나 한 문장에 담기 어려우면 None."""
    by = {e.data.get("killer") for e in deaths}
    if None in by or len(by) > 2 or len(by) == 2 and len(deaths) != 2:
        return None
    if len(by) == 2:
        pairs = [f"{team_name(s, side_of(k))} {who(s, k, table)} 선수가 {_people(s, [e], table)}를" for e in deaths for k in (e.data["killer"],)]
        return f"{', '.join(pairs)} 잡았습니다."
    slot = by.pop()
    killer = f"{team_name(s, side_of(slot))} {who(s, slot, table)} 선수가"
    victims = _people(s, deaths, table)
    if len(deaths) > 1:
        return f"{killer} {victims}를 연달아 잡았습니다."
    d = deaths[0].data
    how = f" {ro(means(d))}" if d.get("skill_name") or d.get("crit") else ""
    return f"{killer}{how} {victims}를 {'먼저 ' if first else ''}잡았습니다."


def _deaths(s: Situation, deaths: list[SituationEvent], table: HeroTable, turn: int) -> str:
    people = _people(s, deaths, table)
    gone = {p.slot for p in s.players if p.alive is False}
    slots = {e.slot for e in deaths}
    first = gone == slots and all(p.alive is not None for p in s.players) and len(s.players) == SLOTS
    if text := _killed(s, deaths, table, first):
        return text
    sides = {side_of(x) for x in slots}
    if len(sides) == 2:
        return f"{people}가 쓰러졌습니다."
    # 이 사망들 말고는 쓰러진 사람이 없을 때만 첫 사망이라고 한다
    if first:
        if len(slots) == 1:
            return (f"{people}가 가장 먼저 쓰러졌습니다.", f"첫 사망은 {people}입니다.")[turn % 2]
        return f"{people}가 먼저 쓰러졌습니다."
    return (f"{people}가 쓰러졌습니다.", f"{people}가 잡혔습니다.")[turn % 2]


def _helpless(s: Situation, deaths: list[SituationEvent], table: HeroTable) -> str | None:
    """움직이지 못하거나 회복받지 못하는 동안 쓰러진 선수."""
    for kind, text in ((StatusKind.SLEEP, "잠든 채로"), (StatusKind.STUN, "기절한 직후에"), (StatusKind.ANTIHEAL, "치유가 차단된 채로")):
        slots = {x.slot for x in s.statuses or [] if x.kind is kind}
        hit = [
            e for e in deaths if e.slot in slots
            and any(x.slot == e.slot and x.kind is kind and x.ago - x.length - AFTER <= e.ago <= x.ago for x in s.statuses)
        ]
        if hit:
            return f"{_people(s, hit, table)}는 {text} 당했습니다."
    return None


def _missing(s: Situation, deaths: list[SituationEvent], table: HeroTable) -> str | None:
    """방금 쓰러진 선수 때문에 팀에 무엇이 비었는지."""
    for side in dict.fromkeys(side_of(e.slot) for e in deaths):
        mates = [p for p in s.players if side_of(p.slot) is side]
        if len(mates) != TEAM_SIZE or any(p.hero is None or p.alive is None for p in mates) or not any(p.alive for p in mates):
            continue
        new = {e.slot for e in deaths}
        for role, text in (("지원", "지원 영웅이 모두 없어 회복받기 어렵습니다"), ("돌격", "앞을 맡을 돌격 영웅이 없습니다")):
            those = [p for p in mates if _role(p, table) == role]
            if those and not any(p.alive for p in those) and any(p.slot in new for p in those):
                return f"{_team(s, side)}은 {text}."
    return None


def call(s: Situation, table: HeroTable, fresh: float = RECENT, used: Collection[str] = ()) -> str | None:
    """fresh초 안에 일어난 가장 중요한 사건을 말한다. 말할 것이 없으면 None."""
    new = sorted((e for e in s.events if e.ago < fresh), key=lambda e: -e.ago)
    turn = len(used)

    def of(t: EventType) -> list[SituationEvent]:
        return [e for e in new if e.type is t and e.slot is not None]

    parts = []
    if ults := of(EventType.ULT_USED):
        parts.append(f"{_people(s, ults, table)}가 궁극기를 썼습니다.")
    if deaths := of(EventType.DEATH):
        parts.append(_deaths(s, deaths, table, turn))
        parts += [x for x in (_helpless(s, deaths, table), _numbers(s, turn), _missing(s, deaths, table)) if x]
    if parts:
        return " ".join(parts)
    if swaps := of(EventType.HERO_SWAP):
        e = swaps[-1]
        if after := table.name(e.data.get("after")):
            name = next((p.name for p in s.players if p.slot == e.slot and p.name), None) or f"{e.slot % TEAM_SIZE + 1}번"
            before = table.name(e.data.get("before"))
            return f"{team_name(s, side_of(e.slot))} {name} 선수가 영웅을 바꿨습니다. " + (f"{before} 대신 {after}입니다." if before else f"이제 {after}입니다.")
    if hits := of(EventType.BIG_DAMAGE):
        p = next((x for x in s.players if x.slot == hits[-1].slot), None)
        now = f" 지금 {p.hp}%입니다." if p and p.hp is not None and p.alive else ""
        return f"{_people(s, hits[-1:], table)}의 체력이 크게 줄었습니다.{now}"
    if points := [e for e in new if e.type is EventType.SCORE]:
        d = points[-1].data
        if d.get("left") is not None and d.get("right") is not None:
            return f"점수는 {d['left']}대{d['right']}입니다."
    if took := [e for e in new if e.type is EventType.CAPTURE and e.side]:
        return f"{_team(s, took[-1].side)}이 거점을 차지했습니다."
    if goals := [e for e in new if e.type is EventType.OBJECTIVE and e.data.get("after")]:
        return f"목표가 바뀌었습니다. {str(goals[-1].data['after']).rstrip('.')}."
    return None


def coach(s: Situation, table: HeroTable, used: Collection[str] = ()) -> str | None:
    """인원, 체력, 궁극기, 목표에서 바로 나오는 방향만 말한다. 근거가 없거나 방금 한 말뿐이면 None."""
    me = next((p for p in s.players if p.slot == s.target_slot), None)
    if me is None or me.alive is False or has(s, me.slot, StatusKind.SLEEP, StatusKind.STUN):
        return None  # 움직이지 못하는 동안에는 할 수 있는 일이 없다
    mine = side_of(me.slot)
    left, right = s.alive_left, s.alive_right
    diff = None if left is None or right is None else (left - right if mine is Side.LEFT else right - left)
    known = [p for p in s.players if p.ult is not None]
    all_ults = len(known) == SLOTS
    ours = sum(p.ult >= 100 for p in known if side_of(p.slot) is mine)
    theirs = sum(p.ult >= 100 and p.alive is not False for p in known if side_of(p.slot) is not mine)
    say: list[list[str]] = []

    if has(s, me.slot, StatusKind.BOOST) and (diff is None or diff >= -1):
        what = "나노 강화제를 받았습니다" if any(x.now and x.slot == me.slot and x.by is not None for x in s.statuses or []) else "공격력이 강화됐습니다"
        say.append([f"{what}. 몇 초 안에 끝나니 지금 팀과 함께 들어가 결과를 만드세요."])
    if has(s, me.slot, StatusKind.ANTIHEAL):
        say.append([
            "치유가 차단됐습니다. 지금은 회복받지 못하니 풀릴 때까지 엄폐물 뒤에서 버티세요.",
            "치유 차단에 걸려 있습니다. 풀리기 전에는 상대 시야에서 벗어나 있으세요.",
        ])
    elif me.hp is not None and me.hp <= LOW:
        lines = [
            f"체력이 {me.hp}%입니다. 엄폐물 뒤로 빠져 회복부터 하세요.",
            f"남은 체력이 {me.hp}%뿐입니다. 싸움을 이어 가지 말고 상대 시야에서 벗어나세요.",
        ]
        if me.shield:
            lines.insert(0, f"체력이 {me.hp}%입니다. 보호막은 한동안 맞지 않으면 다시 차니 잠시 숨어 계세요.")
        say.append(lines)
    if diff is not None and diff <= -2:
        if s.overtime:
            say.append([f"추가 시간인데 우리 팀이 {-diff}명 적습니다. 혼자 들어가지 말고 남은 팀원과 함께 움직이세요."])
        else:
            say.append([
                f"우리 팀이 {-diff}명 적습니다. 싸우지 말고 물러나 팀원이 돌아오기를 기다리세요.",
                f"{-diff}명 적은 싸움입니다. 여기서 더 쓰러지지 않게 빠지고, 모두 모인 뒤 다시 들어가세요.",
            ])
        fell = [e.ago for e in s.events if e.type is EventType.DEATH and e.slot is not None and side_of(e.slot) is mine]
        if fell and max(fell) - min(fell) >= APART:
            say.append(["우리 팀이 한 명씩 따로 쓰러지고 있습니다. 남은 인원끼리 버티지 말고 함께 다시 모이세요."])
    hunters = Counter(e.data.get("killer") for e in s.events if e.type is EventType.DEATH and e.slot is not None and side_of(e.slot) is mine)
    hunters.pop(None, None)
    if hunters and hunters.most_common(1)[0][1] >= 2:
        foe, n = hunters.most_common(1)[0]
        if next((p.alive for p in s.players if p.slot == foe), None):
            say.append([f"상대 {who(s, foe, table)} 선수가 방금 우리 팀 {n}명을 잡았습니다. 이 선수의 위치부터 확인하고 혼자 마주치지 마세요."])
    if diff is not None and diff >= 2:
        care = f" 상대에게 준비된 궁극기가 {theirs}개 있으니 뭉치지는 마세요." if theirs else ""
        say.append([
            f"상대가 {diff}명 적습니다. 지금 앞으로 나가 유리한 자리를 잡으세요.{care}",
            f"우리가 {diff}명 많습니다. 상대가 다시 모이기 전에 팀과 함께 밀어붙이세요.{care}",
        ])
    for p in s.players:
        if side_of(p.slot) is mine or not p.alive or diff is not None and diff < 0:
            continue
        if has(s, p.slot, StatusKind.BOOST) and not has(s, p.slot, StatusKind.SLEEP, StatusKind.STUN):
            say.append([f"상대 {who(s, p.slot, table)} 선수가 강화됐습니다. 끝날 때까지 정면으로 맞서지 말고 엄폐물 뒤에서 버티세요."])
        elif has(s, p.slot, StatusKind.SLEEP):
            say.append([f"상대 {who(s, p.slot, table)} 선수가 잠들었습니다. 함부로 깨우지 말고 팀과 함께 한꺼번에 노리세요."])
        elif has(s, p.slot, StatusKind.ANTIHEAL):
            say.append([f"상대 {who(s, p.slot, table)} 선수의 치유가 차단됐습니다. 회복받지 못하는 지금 팀과 함께 노리세요."])
    for p in s.players:
        if p.slot == me.slot or not p.alive or p.hp is None or p.hp > LOW or _role(p, table) not in ("돌격", "지원"):
            continue
        name, role = who(s, p.slot, table), _role(p, table)
        if side_of(p.slot) is not mine:
            if diff is None or diff >= 0:
                say.append([f"상대 {role} {name} 선수의 체력이 {p.hp}%입니다. 회복하기 전에 팀과 함께 노리세요."])
        elif has(s, p.slot, StatusKind.ANTIHEAL):
            say.append([f"우리 {role} {name} 선수는 치유가 차단돼 회복시킬 수 없습니다. 상대가 다가오지 못하게 막아 주세요."])
        elif _role(me, table) == "지원":
            say.append([f"우리 {role} {name} 선수의 체력이 {p.hp}%입니다. 이 선수부터 회복시키세요."])
        else:
            say.append([f"우리 {role} {name} 선수의 체력이 {p.hp}%입니다. 더 들어가지 말고 회복할 시간을 벌어 주세요."])
    if diff == -1:
        say.append(["우리 팀이 한 명 적습니다. 먼저 들어가지 말고 팀원 가까이에서 버티세요."])
    if diff == 1:
        say.append(["상대가 한 명 적습니다. 돌아오기 전에 팀과 함께 압박하세요."])
    if s.phase is SegmentKind.NEUTRAL:
        if all_ults and theirs - ours >= 2:
            say.append([f"상대는 궁극기가 {theirs}개, 우리는 {ours}개 준비됐습니다. 한곳에 뭉치지 말고 먼저 싸움을 걸지 마세요."])
        if me.ult is not None and me.ult >= 100 and not me.ult_active:
            say.append(["궁극기가 준비됐습니다. 다음 교전에서 팀과 때를 맞춰 쓰세요."])
        if all_ults and ours - theirs >= 2:
            say.append([f"준비된 궁극기는 우리 {ours}개, 상대 {theirs}개입니다. 상대가 채우기 전에 교전을 거세요."])
        if s.opens_in is not None and s.opens_in >= 3:
            say.append([f"거점이 열릴 때까지 {s.opens_in:.0f}초 남았습니다. 팀과 함께 먼저 자리를 잡으세요."])
        if me.ult is not None and 80 <= me.ult < 100 and not me.ult_active:
            say.append([f"궁극기가 {me.ult}%입니다. 곧 차니 다음 교전에서 언제 쓸지 미리 정해 두세요."])
    if s.overtime and diff is not None and diff >= 0:
        say.append(["추가 시간입니다. 흩어지지 말고 팀과 함께 목표에 붙으세요."])
    if me.over >= 50 and diff is not None and diff >= 0 and s.phase is SegmentKind.FIGHT:
        say.append([f"추가 체력이 {me.over} 있습니다. 오래가지 않으니 사라지기 전에 팀과 함께 움직이세요."])
    return _pick(say, used, int(s.t))

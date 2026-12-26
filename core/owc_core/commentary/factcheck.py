"""모델이 쓴 문장이 화면에서 읽은 사실과 어긋나는지 검사한다.

확실히 틀린 것만 잡는다. 인식하지 못해 모르는 값이 있으면 그 항목은 검사하지 않는다.
"""

from __future__ import annotations

import re

from ..heroes import HeroTable
from ..schema import SLOTS, EventType, Side, Situation, StatusKind
from .prompt import team_name

MAX_LEN = 220
_FOREIGN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_COUNT = re.compile(r"(?<!\d)([0-5])\s*(?:대|vs|VS|:)\s*([0-5])(?!\d)")
_LEFT = re.compile(r"(?<!\d)([0-9])\s*명(?:만|이|은|뿐)?\s*(?:남|생존|살아|뿐)")
_MORE = ("앞서", "앞섭", "앞선", "우세", "유리")
_AHEAD = re.compile(r"([^.!?,]*?)[이가은는]\s*[0-5]\s*대\s*[0-5](?:로|으로)?\s*(?:크게\s*)?(앞서|앞섭|앞선|우세|유리|뒤지|뒤처|밀리|밀립|불리)")
_DEAD = r"[^.!?,]{0,12}(?:사망|죽었|죽은|잡혔|잡힌|쓰러졌|쓰러진|잘렸|끊겼)"
_KILL = r"(?:\([^)]*\))?(?:\s*선수)?[이가][^.!?]{0,30}?"
_KILLED = r"(?:\([^)]*\))?(?:\s*선수)?[을를][^.!?,]{0,14}(?:잡|처치|쓰러뜨|끊)"
_ULT = r"[^.!?,]{0,8}궁(?:극기)?[^.!?,]{0,8}(?:준비|있습니다|있으니|있어|찼|들고)"


_STATUS = (
    (re.compile(r"[^.!?,]{0,10}(?:기절했|기절한|기절해|기절 상태)"), (StatusKind.STUN,), "기절한 적이 없습니다"),
    (re.compile(r"[^.!?,]{0,10}(?:잠들었|잠든|잠들어|수면 상태)"), (StatusKind.SLEEP,), "잠든 적이 없습니다"),
    (re.compile(r"[^.!?,]{0,10}(?:치유가 차단|치유 차단|힐밴)"), (StatusKind.ANTIHEAL,), "치유가 차단된 적이 없습니다"),
    (re.compile(r"[^.!?,]{0,10}(?:나노(?: ?강화제)?를? ?받|나노(?: ?강화제)? 상태|강화된 상태)"), (StatusKind.BOOST,), "강화된 적이 없습니다"),
)


def check(text: str, s: Situation, table: HeroTable) -> list[str]:
    """문제를 설명하는 문장들. 비어 있으면 통과."""
    if not text.strip():
        return ["빈 답입니다"]
    out: list[str] = []
    if len(text) > MAX_LEN:
        out.append(f"너무 깁니다 ({len(text)}자)")
    if m := _FOREIGN.search(text):
        out.append(f"한국어가 아닌 글자가 섞였습니다: {m.group(0)}")

    now = {p.hero for p in s.players if p.hero}
    seen = now | {v for e in s.events if e.type is EventType.HERO_SWAP for v in (e.data.get("before"), e.data.get("after")) if v}
    if sum(p.hero is not None for p in s.players) == SLOTS:
        for key in table.mentioned(text):
            if key not in seen:
                out.append(f"이 경기에 없는 영웅입니다: {table.name(key)}")
        for key in table.ults_mentioned(text):
            # "집결", "포화"처럼 평범한 말로도 쓰는 짧은 이름은 검사하지 않는다
            h = table.get(key)
            if key not in seen and len(h.ult) >= 4:
                out.append(f"이 경기에 없는 궁극기입니다: {h.ult}")

    if s.alive_left is not None and s.alive_right is not None:
        for m in _COUNT.finditer(text):
            a, b = int(m.group(1)), int(m.group(2))
            # "1대1"은 인원수가 아니라 맞대결을 뜻할 때가 많다
            # 점수와 궁극기 수도 "2대1"로 말한다
            lead = re.split(r"[.!?]", text[: m.start()])[-1]
            if re.search(r"점수|스코어|궁극기", lead[-14:]):
                continue
            if (a, b) != (1, 1) and sorted((a, b)) != sorted((s.alive_left, s.alive_right)):
                out.append(f"인원수가 다릅니다: '{m.group(0)}', 실제 {s.alive_left}대{s.alive_right}")

        for m in _AHEAD.finditer(text):
            # "블루 팀이 5대4로 앞섭니다"처럼 어느 팀이 많은지까지 말한 문장
            named = [side for side in Side if team_name(s, side) in m.group(1)]
            mine, other = (s.alive_left, s.alive_right) if named == [Side.LEFT] else (s.alive_right, s.alive_left)
            if len(named) == 1 and "점수" not in m.group(1) and "궁극기" not in m.group(1) and (mine <= other if m.group(2) in _MORE else mine >= other):
                out.append(f"앞선 팀이 다릅니다: '{m.group(0).strip()}', 실제 {s.alive_left}대{s.alive_right}")

        for m in _LEFT.finditer(text):
            n = int(m.group(1))
            # 바로 앞에 팀 이름이 있으면 그 팀의 인원과, 없으면 두 팀 중 하나와 맞아야 한다
            before = text[max(m.start() - 14, 0) : m.start()]
            real = {side: k for side, k in ((Side.LEFT, s.alive_left), (Side.RIGHT, s.alive_right))}
            named = [side for side in Side if team_name(s, side) in before]
            allowed = {real[x] for x in named} or set(real.values())
            if n not in allowed:
                out.append(f"인원수가 다릅니다: '{m.group(0)}', 실제 {s.alive_left}대{s.alive_right}")

    died = {e.slot for e in s.events if e.type is EventType.DEATH}
    # 누가 누구를 잡았다고 했는데 킬로그와 다른 경우. 이름으로 부른 것만 본다
    called = {p.slot: p.name for p in s.players if p.name and len(p.name) >= 2}
    for e in s.events:
        real = e.data.get("killer")
        if e.type is not EventType.DEATH or real is None or e.slot not in called:
            continue
        if sum(x.type is EventType.DEATH and x.slot == e.slot for x in s.events) > 1:
            continue
        for slot, name in called.items():
            if slot not in (real, e.slot) and re.search(re.escape(name) + _KILL + re.escape(called[e.slot]) + _KILLED, text):
                out.append(f"잡은 선수가 다릅니다: {called[e.slot]}, 실제 {called.get(real, '다른 선수')}")
    for p in s.players:
        # 양 팀에 같은 영웅이 있으면 누구 이야기인지 알 수 없어 선수 이름으로만 본다
        words = [p.name] if p.name and len(p.name) >= 2 else []
        if p.hero and sum(q.hero == p.hero for q in s.players) == 1:
            words.append(table.name(p.hero))
        had = {x.kind for x in s.statuses or [] if x.slot == p.slot}
        for claim, kinds, wrong in _STATUS if s.statuses is not None else ():
            if not had & set(kinds) and any(re.search(re.escape(w) + claim.pattern, text) for w in words):
                out.append(f"{wrong}: {words[0]}")
        for w in words:
            if p.alive and p.slot not in died and re.search(re.escape(w) + _DEAD, text):
                out.append(f"살아 있는 선수를 죽었다고 했습니다: {w}")
                break
            if p.ult is not None and p.ult < 90 and not p.ult_active and re.search(re.escape(w) + _ULT, text):
                out.append(f"궁극기가 {p.ult}%인데 준비됐다고 했습니다: {w}")
                break
    return out

"""받아쓴 줄들을 뜻이 끝나는 단위로 묶고, 버릴 만한 말과 말의 종류를 추천한다. 낱말은 바꾸지 않는다."""

from __future__ import annotations

import re
from dataclasses import dataclass

from owc_core.heroes import HeroTable
from owc_core.schema import CommentaryKind

from .align import cut_like, key
from .korean import BIEUP, final, tidy
from .model import Line

PAUSE, BREAK = 0.7, 2.5
"""문장이 끝난 뒤 PAUSE초를 쉬면 나누고, BREAK초를 쉬면 문장이 안 끝났어도 나눈다."""
ENOUGH, MOST = 60, 150
"""글자 수. ENOUGH를 넘으면 다음 문장 끝에서 나누고, MOST는 넘기지 않는다."""
SENTENCES, LONGEST = 3, 20.0
SHORT = 8

_POLITE = re.compile(
    r"(?:세요|에요|예요|어요|아요|여요|해요|돼요|네요|군요|거든요|잖아요|데요|고요|구요|까요|래요|대요|게요|나요|가요|지요|죠|십시오|시다|이다)$"
)
_PLAIN = re.compile(r"(?:다|어|아|지|야|네|자|까|래|게|돼|해|군|구나|거든|잖아|음|임|함)$")
"""반말의 끝. 문장 중간에도 흔해서 줄 끝에서만 끝으로 본다."""
_QUOTE = re.compile(r"^(?:라고|라는|하고|하는|이라고|이라는|라며)")
_JOIN = re.compile(r"^(?:그래서|그러니까|그니까|왜냐하면|왜냐면|그렇기|그러면|그럼|대신|다만)")


def ends_sentence(word: str) -> bool:
    """이 낱말에서 문장이 끝나는가. 마침표가 없는 자막이 많아 존댓말의 끝 모양도 본다."""
    w = re.sub(r"[\"')\]”’]+$", "", word)
    if re.search(r"[가-힣0-9A-Za-z][.?!…]+$", w):
        return not re.fullmatch(r"\d+\.|[A-Za-z](?:\.[A-Za-z])+\.?|vs\.", w)
    if w.endswith(("니다", "니까")):
        return len(w) > 2 and final(w[:-2]) == BIEUP
    return bool(_POLITE.search(w))


@dataclass(frozen=True)
class Unit:
    """학습 문장 하나가 될 말 덩어리."""

    start: float
    end: float
    text: str
    raw: str
    lines: tuple[Line, ...]


def _pieces(x: Line) -> list[Unit]:
    """줄 안에서 문장이 끝나는 곳마다 나눈다. 시각은 글자 수로 나눈다."""
    words = list(re.finditer(r"\S+", x.text))
    cuts = [0]
    for w, after in zip(words, words[1:]):
        if ends_sentence(w[0]) and not _QUOTE.match(after[0]):
            cuts.append(after.start())
    cuts.append(len(x.text))
    size, out = max(len(key(x.text)), 1), []
    raws = [0, *(cut_like(x.text, x.raw, c) for c in cuts[1:-1]), len(x.raw)]
    at = lambda c: round(x.start + (x.end - x.start) * len(key(x.text[:c])) / size, 2)  # noqa: E731
    for a, b, ra, rb in zip(cuts, cuts[1:], raws, raws[1:]):
        out.append(Unit(at(a) if a else x.start, at(b) if b < len(x.text) else x.end, tidy(x.text[a:b]), tidy(x.raw[ra:rb]), (x,)))
    return out


def _join(units: list[Unit]) -> Unit:
    return Unit(
        units[0].start, max(u.end for u in units), " ".join(u.text for u in units), " ".join(u.raw for u in units if u.raw),
        tuple({x.id: x for u in units for x in u.lines}.values()),
    )


def group(lines: list[Line]) -> list[Unit]:
    pieces = [p for x in sorted((x for x in lines if x.used), key=lambda x: x.start) for p in _pieces(x)]
    out: list[Unit] = []
    now: list[Unit] = []
    ended = 0
    for n, p in enumerate(pieces):
        after = pieces[n + 1] if n + 1 < len(pieces) else None
        now.append(p)
        gap = after.start - p.end if after else 1e9
        last = p.text.split()[-1]
        stop = ends_sentence(last) or (bool(_PLAIN.search(last)) and gap >= 0.3)
        ended += stop
        size = len(" ".join(u.text for u in now))
        full = after is not None and (size + len(after.text) > MOST or after.end - now[0].start > LONGEST)
        if stop:
            done = gap >= PAUSE or ended >= SENTENCES or size >= ENOUGH
            # 이유나 결과를 잇는 말은 앞 문장과 한 덩어리로 둔다
            more = after is not None and gap < BREAK and ended < SENTENCES and bool(_JOIN.match(after.text))
            tiny = len(key("".join(u.text for u in now))) < SHORT and gap < 1.2
            done = done and not more and not tiny
        else:
            done = gap >= BREAK
        if done or full:
            out.append(_join(now))
            now, ended = [], 0
    return out


# ---------------------------------------------------------------- 추천

_GREET = re.compile(
    r"안녕하(?:세요|십니까)|반갑습니다|다음 ?(?:영상|시간)(?:에|에서) |(?:시청|봐|들어) ?(?:해 ?)?주셔서|이만 (?:마치|줄이)|수고하셨|또 (?:만나|뵙|봬)|시작하겠습니다"
)
_PROMO = re.compile(
    r"구독|좋아요(?:와|랑|도|를)? ?(?:버튼|눌러|누르|부탁|한 ?번씩)|알림 ?설정|댓글|멤버십|후원|협찬|광고|링크|채널|이벤트|할인|문의|디스코드|유튜브"
)
_GAME = re.compile(
    r"궁|스킬|딜|힐|탱|킬|데스|한타|교전|싸움|싸우|진입|이니시|포지션|포커|거점|화물|점령|수비|공격|돌격|지원|라인|엄폐|고지대|언덕|우회|"
    r"뒤|앞|옆|위에|아래|정면|측면|사이드|시야|체력|피가|방벽|나노|수면|쿨|각|아군|적|상대|우리|팀|맵|리스폰|밀|빼|빠지|들어가|잡|죽|살|먹|인원|플레이|게임|경기|티어"
)
_SHOULD = re.compile(
    r"[아어여해가와봐써쳐져려켜셔줘둬내대돼쏴춰워겨펴]야(?:만)?(?:[\s죠지겠.,?!]|$)|지 ?(?:말|마[세시요]|마$)|면 ?안 ?[되돼됩된]|안 ?(?:되는|돼요|됩니다)|"
    r"좋(?:았을|겠|을 ?것|을 ?거)|[는은] ?(?:게|것이|편이) ?(?:좋|맞|낫|나[아았])|할 ?(?:게|것이) ?아니라|필요(?:가|는)? ?(?:있|없)|"
    r"(?<!안녕하)(?:세요|십시오|시죠)(?:[\s.,!?]|$)|[했갔봤썼왔됐]으면|추천|차라리|아쉽|아쉬|아깝|실수|잘못"
)
_MAYBE = re.compile(r"조심|주의|중요|핵심|기억|습관|노려|노리|욕심|무리|급하|성급|활용|판단|보시면|하시면|하려면|면 ?(?:됩니다|돼)")


def skip_reason(text: str, table: HeroTable) -> str | None:
    """버리기를 추천하는 이유. 추천할 뿐 버리지는 않는다."""
    if _PROMO.search(text):
        return "구독·홍보"
    if _GREET.search(text):
        return "인사말"
    if len(key(text)) < 6:
        return "너무 짧음"
    if not (_GAME.search(text) or _SHOULD.search(text) or _MAYBE.search(text) or table.mentioned(text) or table.ults_mentioned(text)):
        return "경기 이야기가 아닌 듯함"
    return None


def guess_kind(text: str, coaching: bool) -> tuple[CommentaryKind, bool]:
    """말투로 본 종류와, 그 짐작이 확실한지."""
    if _SHOULD.search(text):
        return CommentaryKind.COACH, True
    if _MAYBE.search(text):
        return (CommentaryKind.COACH if coaching else CommentaryKind.CALL), False
    return CommentaryKind.CALL, True

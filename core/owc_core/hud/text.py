"""OCR이 읽은 글자를 값으로 바꾸고, 여러 번 읽은 이름을 하나로 모은다.

Windows OCR은 작은 글자에서 쌍점과 소수점을 자주 빠뜨린다. 형식이 정해진 값이라 되살릴 수 있다.
형식에 맞지 않으면 값을 지어내지 않고 None을 돌려준다.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_DIGIT_LIKE = str.maketrans({"O": "0", "o": "0", "D": "0", "l": "1", "I": "1", "|": "1", "!": "1", "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2"})
_NAME_LIKE = str.maketrans({"!": "I", "|": "I", "$": "S", "€": "E", "@": "A"})


LONG_GOALS = ("CONTROL POINT UNLOCKS IN", "FLASHPOINT UNLOCKS IN")
_FACING = (("ESCORT THE PAYLOAD", "STOP THE PAYLOAD"), ("화물을 호위하십시오", "화물 운송을 막으십시오"))
FACING_GOALS = {a: b for x, y in _FACING for a, b in ((x, y), (y, x))}
"""같은 때 상대 팀의 화면에 나오는 목표."""


def parse_clock(raw: str) -> float | None:
    """'3:47', '347', '3•47'을 초로 바꾼다. 쌍점은 엉뚱한 글자로 읽힐 때가 많아 무엇이든 받아들인다."""
    # 칸의 테두리가 세로줄이나 느낌표로 읽힌다. 1로 바꾸면 '| 4:02'가 14분 2초가 된다
    raw = re.sub(r"^\s*[|!\\/]\s+(?=\d)|(?<=\d)\s+[|!\\/1]\s*$", "", raw)
    # 쌍점이 1로 읽히면 '1 145'처럼 한 글자 많아진다
    raw = re.sub(r"^\s*(\d)\s+1(\d{2})\s*$", r"\1:\2", raw)
    # 앞에 떨어져 있는 1은 테두리다. 그대로 두면 '1 336'이 13분 36초가 된다
    raw = re.sub(r"^\s*1\s+(?=\d\D?\d{2}\s*$)", "", raw)
    s = re.sub(r"\s+", "", raw)
    # 숫자와 숫자 둘 사이의 세로줄은 1이 아니라 쌍점이다. 1로 바꾸면 '0|47'이 1분 47초가 된다
    s = re.sub(r"(?<!\d)(\d{1,2})[|!lI](\d{2})(?!\d)", r"\1:\2", s).translate(_DIGIT_LIKE)
    m = re.fullmatch(r"\D?(\d{1,2})\D{1,2}(\d{2})\D?", s) or re.fullmatch(r"\D?(\d{1,2})(\d{2})\D?", s)
    if not m:
        return None
    minutes, seconds = int(m.group(1)), int(m.group(2))
    if seconds >= 60 or minutes > 15:
        return None
    # 분 앞에 0을 붙여 쓰는 것은 멈춘 시계 '00:00'뿐이다. '0600'은 6분이 아니라 그 0을 잘못 읽은 것이다
    if minutes and m.group(1)[0] == "0":
        return None if seconds else 0.0
    return float(minutes * 60 + seconds)


def parse_health(raw: str) -> tuple[int, int] | None:
    """화면 아래 체력 숫자 '455 525'를 (지금, 최대)로 바꾼다."""
    s = raw.replace("O", "0").replace("o", "0")
    m = re.search(r"(?<!\d)(\d{1,4})\D+(\d{3,4})(?!\d)", s)
    # 최대 체력은 늘 세 자리 이상이다. 앞에 숫자가 남으면 '1 75 175'처럼 갈라져 읽힌 것이라 믿을 수 없다
    if not m or re.search(r"\d", s[: m.start()]):
        return None
    now, full = int(m.group(1)), int(m.group(2))
    return (now, full) if now <= full <= 2000 else None


def parse_progress(raw: str) -> str | None:
    """'1172미터' → '11.72미터', '47%' → '47%'. 거리는 항상 소수점 아래 두 자리까지 나온다."""
    s = re.sub(r"\s+", "", raw)
    m = re.search(r"([\dOoIlSB|]+)[.,·]?(\d{2})(?:미터|m\b|M\b|미|터)", s)
    if m:
        whole = m.group(1).translate(_DIGIT_LIKE)
        return f"{int(whole)}.{m.group(2)}미터" if whole.isdigit() and int(whole) < 1000 else None
    # %는 '0/0'으로 읽히거나 옆의 테두리가 기호로 붙어 읽힐 때가 많다
    m = re.fullmatch(r"[^\d.,%]?(\d{1,3}?)(?:%|0/0)[^\d%]?", s)
    if m and int(m.group(1)) <= 100:
        return f"{int(m.group(1))}%"
    return None


def parse_meters(raw: str) -> list[tuple[float, float]]:
    """화물 거리로 읽을 수 있는 값들과 그 값의 의심스러운 정도.

    칸의 테두리가 1로 읽히면 '1 79.81m'가 179.81이 된다. 한 장만 보고는 가릴 수 없어 둘 다 돌려주고, 앞뒤 화면과 맞는 쪽을 고르게 한다.
    """
    out: dict[float, float] = {}
    whole = parse_progress(raw)
    if whole and whole.endswith("미터"):
        out[float(whole[:-2])] = 0.0
    else:
        # 소수점이나 숫자 사이에 티가 끼었다
        digits = re.sub(r"\D", "", raw.translate(_DIGIT_LIKE))
        if 3 <= len(digits) <= 5 and re.search(r"\d\D*[mM미터]", raw):
            out[int(digits) / 100] = 1.6
    # 1과 다음 숫자가 떨어져 있으면 테두리였을 가능성이 더 크다
    edge = re.match(r"\s*[1lI|!/\\]\s+(?=\d)", raw)
    bare = parse_progress(raw[edge.end():]) if edge else None
    if bare and bare.endswith("미터") and float(bare[:-2]) not in out:
        out = {v: doubt + 1.0 for v, doubt in out.items()} | {float(bare[:-2]): 0.0}
    for v, doubt in list(out.items()):
        if v >= 100:
            out.setdefault(round(v % 100, 2), doubt + 0.5)
    return sorted(out.items(), key=lambda x: x[1])


def is_wait(goal: str | None) -> bool:
    """거점이 열리기를 기다리는 때의 안내인지. 목표가 아니다."""
    return bool(goal) and any(x in goal for x in ("UNLOCKS IN", "활성화까지"))


def parse_objective(raw: str) -> str | None:
    """앞뒤에 붙은 점수나 기호를 떼어 낸 목표 문구."""
    words = raw.split()
    while words and not re.search(r"[가-힣A-Za-z]{2}", words[0]):
        words.pop(0)
    while words and not re.search(r"[가-힣A-Za-z]{2}", words[-1]):
        words.pop()
    text = " ".join(words).strip(" .,:;|-_") or None
    # 긴 문구는 양옆이 잘려 읽힌다('IPOINT UNLOCKS IN'). 아는 문구의 끝부분이면 온전한 문구로 되돌린다
    tail = text[1:].strip() if text else ""
    return next((x for x in LONG_GOALS if text != x and len(tail) >= 10 and x.endswith(tail)), text)


def clean_name(raw: str) -> str:
    """이름에 쓸 수 없는 기호를 비슷한 글자로 바꾸고 영문은 대문자로 맞춘다. HUD는 항상 대문자로 보여준다."""
    s = unicodedata.normalize("NFC", raw).translate(_NAME_LIKE)
    return re.sub(r"[^0-9A-Za-zÀ-ÿ가-힣ぁ-ヿ一-龥]", "", s).upper()


def vote_name(reads: list[str]) -> tuple[str | None, float]:
    """여러 번 읽은 이름에서 가장 그럴듯한 이름과 확신(0~1)을 돌려준다."""
    names = [n for n in (clean_name(r) for r in reads) if len(n) >= 2]
    if not names:
        return None, 0.0
    # 글자 수가 같은 것끼리 모아 자리마다 다수결로 정한다
    length = Counter(len(n) for n in names).most_common(1)[0][0]
    same = [n for n in names if len(n) == length]
    out, agree = [], []
    for chars in zip(*same):
        count = Counter(chars)
        c, k = count.most_common(1)[0]
        # 작은 한글은 받침을 놓치기 쉽고 없는 받침이 생기는 일은 드물다. 받침 있는 쪽이 넷 중 하나만 돼도 그쪽을 믿는다
        full = [(n, x) for x, n in count.items() if _open(x) == c != x and n >= len(same) / 4]
        if full:
            k, c = max(full)
        out.append(c)
        agree.append(k / len(same))
    return "".join(out), min(agree) * len(same) / len(reads)


def _open(c: str) -> str:
    """한글 한 글자에서 받침을 뺀 글자."""
    i = ord(c) - 0xAC00
    return chr(0xAC00 + i - i % 28) if 0 <= i < 11172 else c


def _letters(s: str) -> str:
    """한글을 초성, 가운뎃소리, 받침으로 나눈다. '재'와 '채'는 한 글자 전체가 아니라 셋 중 하나만 다른 것이 된다."""
    out = []
    for c in clean_name(s):
        i = ord(c) - 0xAC00
        # 셋을 서로 다른 글자 묶음으로 옮겨서, 받침 ㄱ과 초성 ㄱ이 같다고 나오지 않게 한다
        out.append(chr(0xE000 + i // 588) + chr(0xE100 + i % 588 // 28) + chr(0xE200 + i % 28) if 0 <= i < 11172 else c * 3)
    return "".join(out)


def likeness(a: str, b: str) -> float:
    """작은 글자를 잘못 읽은 것까지 감안해 두 이름이 얼마나 비슷한지 (0~1). 이미 아는 이름 중에서 고를 때 쓴다."""
    return _ratio(_letters(a), _letters(b))


def similarity(a: str, b: str) -> float:
    """두 이름이 얼마나 비슷한지 (0~1). 편집 거리로 잰다."""
    return _ratio(clean_name(a), clean_name(b))


def _ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return 1 - prev[-1] / max(len(a), len(b))

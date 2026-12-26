"""한국어 조사와 띄어쓰기. 용어 사전, 자료 비교, 문장 나누기가 함께 쓴다."""

from __future__ import annotations

import re
import unicodedata

LETTER = "0-9A-Za-z가-힣"
RIEUL, BIEUP = 8, 17
_READ_FINAL = {"0": 21, "1": 8, "3": 16, "6": 1, "7": 8, "8": 8, "l": 8, "r": 8, "m": 16, "n": 4}
"""숫자와 영문자를 소리 내어 읽었을 때의 받침. 없는 글자는 받침이 없다."""

_ATTACHED = "님들|들|님|씨|선수|쪽|궁극기|궁"
_FIRST = "에게서|한테서|에서|에게|한테|께|에|으로써|으로서|으로|로써|로서|로|까지|부터|보다|처럼|만큼|대로|하고|이랑|랑|과|와|밖에|마다|만"
_LAST = "은|는|도|만|의|이나|나|이라도|라도|조차|마저|까지|부터|요"
_COPULA = (
    "입니다|입니까|이에요|예요|이예요|에요|인데요?|인데도|인지|인가요?|인|일|이지|이네요?|이잖아요?|이거든요?|"
    "이?(?:죠|지요|고요?|며|면|니까|라서|라고|라는|라면|라|야|다)|이었[가-힣]{0,4}|였[가-힣]{0,4}"
)
JOSA = rf"(?:{_ATTACHED})?(?:(?:{_FIRST})(?:{_LAST})?|{_LAST}|이|가|을|를|만이|만을|까지가|부터가|{_COPULA})?"
"""이름 뒤에 붙을 수 있는 말. 비어 있어도 맞는다."""

_PAIRS = sorted(
    [
        ("은", "는"), ("이", "가"), ("을", "를"), ("과", "와"), ("으로", "로"), ("이랑", "랑"), ("이나", "나"), ("이라", "라"),
        ("이면", "면"), ("이며", "며"), ("이고", "고"), ("이니", "니"), ("이죠", "죠"), ("이지", "지"), ("이다", "다"), ("이야", "야"),
        ("이에요", "예요"), ("이에요", "에요"), ("이었", "였"),
    ],
    key=lambda p: -len(p[0]),
)
"""(받침 뒤, 받침 없는 글자 뒤)"""


def tidy(text: str) -> str:
    """띄어쓰기만 정리한다. 낱말은 건드리지 않는다."""
    text = re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", unicodedata.normalize("NFC", text))
    return re.sub(r" +([,.?!…])", r"\1", re.sub(r"\s+", " ", text).strip())


def final(word: str) -> int:
    """마지막 글자의 받침 번호. 받침이 없으면 0."""
    w = re.sub(rf"[^{LETTER}]", "", word).lower()
    if not w:
        return 0
    return (ord(w[-1]) - 0xAC00) % 28 if "가" <= w[-1] <= "힣" else _READ_FINAL.get(w[-1], 0)


def josa_for(word: str, josa: str) -> str:
    """word 뒤에 붙을 모양으로 바꾼 조사. 예: josa_for("솔저", "이") == "가"."""
    f = final(word)
    for closed, open_ in _PAIRS:
        for have in (closed, open_):
            if josa.startswith(have):
                return (open_ if f == 0 or (f == RIEUL and closed == "으로") else closed) + josa[len(have) :]
    return josa


def strip_josa(a: str, b: str) -> tuple[str, str] | None:
    """두 낱말에 같은 조사가 붙어 있으면 떼어 낸다. 솔젼이/솔저가처럼 받침 때문에 모양만 다른 것도 같은 조사로 본다.

    조사만 다른 낱말이면 None. 그런 고침은 다른 문장에 그대로 옮길 수 없다.
    """
    for n in range(1, len(a)):
        if not re.fullmatch(JOSA, a[n:]):
            continue
        if b.startswith(a[:n]) and re.fullmatch(JOSA, b[n:]):
            return None
        for m in range(1, len(b)):
            if b[m:] in (a[n:], josa_for(b[:m], a[n:])):
                return a[:n], b[:m]
    return a, b

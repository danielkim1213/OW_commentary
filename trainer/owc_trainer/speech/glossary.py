"""용어 사전. 한 번 고친 말은 다음 받아쓰기부터 자동으로 고친다."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cached_property

from owc_core.heroes import HeroTable
from owc_core.schema import Base, now_iso
from pydantic import Field

from ..store import Store
from .align import compare, key
from .korean import JOSA, LETTER, josa_for, strip_josa, tidy
from .model import Fix

KIND = "glossary"
MIN_LETTERS = 2


class TermError(ValueError):
    """사전에 넣을 수 없는 말일 때. 글을 그대로 화면에 보여준다."""


class Term(Base):
    wrong: str
    right: str
    added_at: str = Field(default_factory=now_iso)


def _id(wrong: str) -> str:
    return tidy(wrong).lower()


def load_terms(store: Store) -> list[Term]:
    return store.docs.all(KIND, Term)


def save_term(store: Store, wrong: str, right: str) -> Term:
    t = Term(wrong=tidy(wrong), right=tidy(right))
    if len(key(t.wrong)) < MIN_LETTERS:
        raise TermError("한 글자짜리 말은 엉뚱한 곳까지 바꿀 수 있어 넣지 않습니다. 앞뒤 낱말을 붙여서 넣어 주세요.")
    if not key(t.right):
        raise TermError("바른 말이 비어 있습니다.")
    if t.wrong == t.right:
        raise TermError("두 말이 똑같습니다.")
    store.docs.put(KIND, _id(t.wrong), t)
    return t


def remove_terms(store: Store, wrongs: Iterable[str]) -> None:
    store.docs.remove(KIND, [_id(w) for w in wrongs])


class Glossary:
    """낱말 전체가 맞을 때만 바꾼다. 뒤에 붙은 조사는 새 낱말에 맞는 모양으로 고친다."""

    def __init__(self, terms: Iterable[Term] = (), table: HeroTable | None = None):
        self.terms = {_id(t.wrong): t.right for t in terms}
        self._names = [w for h in table.heroes for w in (h.ko, *h.aliases)] if table else []

    @cached_property
    def _pattern(self) -> re.Pattern[str]:
        # 바른 말도 함께 찾는다. "마우"를 "마우가"로 고치는 사전이 이미 맞는 "마우가"를 "마우가가"로 바꾸지 않게 한다
        words = {*self.terms, *(_id(w) for w in (*self.terms.values(), *self._names))}
        alts = "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in sorted(words, key=len, reverse=True))
        return re.compile(rf"(?<![{LETTER}])(?P<w>{alts})(?P<j>{JOSA})(?![{LETTER}])", re.IGNORECASE)

    def apply(self, text: str) -> tuple[str, list[Fix]]:
        if not self.terms:
            return text, []
        fixes: list[Fix] = []

        def swap(m: re.Match[str]) -> str:
            right = self.terms.get(_id(m["w"]))
            if right is None:
                return m[0]
            new = right + josa_for(right, m["j"])
            fixes.append(Fix(before=m[0], after=new))
            return new

        return self._pattern.sub(swap, text), fixes


def suggest(before: str, after: str, table: HeroTable | None = None) -> list[Term]:
    """사람이 고친 곳에서 사전에 넣을 만한 말을 뽑는다. 영웅이나 궁극기 이름으로 고친 것부터."""
    pairs: list[tuple[str, str]] = []
    for p in compare(before, after):
        if p.a == p.b or not p.a or not p.b:
            continue
        a, b = p.a.split(), p.b.split()
        pairs += zip(a, b) if len(a) == len(b) else [(p.a, p.b)]
    out: dict[str, Term] = {}
    for a, b in pairs:
        cut = strip_josa(_bare(a), _bare(b))
        if cut and cut[0] != cut[1] and len(key(cut[0])) >= MIN_LETTERS and key(cut[1]):
            out.setdefault(cut[0], Term(wrong=cut[0], right=cut[1]))
    known = lambda t: bool(table and (table.mentioned(t.right) or table.ults_mentioned(t.right)))  # noqa: E731
    return sorted(out.values(), key=lambda t: not known(t))


def _bare(w: str) -> str:
    return re.sub(rf"^[^{LETTER}]+|[^{LETTER}]+$", "", w)

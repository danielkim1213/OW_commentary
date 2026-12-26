"""서로 다른 자료(음성 인식, 자막)를 시각과 글자로 맞춘다."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from statistics import median

import numpy as np

from .korean import LETTER
from .model import Cue, Word

FILLERS = {"어", "어어", "음", "으음", "아", "에", "예", "네", "응", "그", "저", "저기", "뭐", "이제", "인제", "막", "좀", "자", "약간", "그냥"}
"""자막에서는 흔히 빼는 말. 한쪽에만 있어도 다르다고 하지 않는다."""
_COUNT = {"한": "1", "두": "2", "세": "3", "네": "4", "다섯": "5", "여섯": "6"}


def key(text: str) -> str:
    """견줄 때 쓰는 글자. 띄어쓰기, 문장 부호, 대소문자를 없앤다."""
    return re.sub(rf"[^{LETTER}]", "", unicodedata.normalize("NFC", text)).lower()


def _loose(text: str) -> str:
    """'두 명'과 '2명'은 같은 말이다."""
    return key(re.sub(r"(다섯|여섯|한|두|세|네) ?(?=명|개|번|분)", lambda m: _COUNT[m[1]], text))


# ---------------------------------------------------------------- 글 두 개 견주기


@dataclass(frozen=True)
class Piece:
    """맞춰 놓은 한 조각. 한쪽에만 있는 말이면 다른 쪽은 빈 글이다."""

    a: str
    b: str

    @property
    def same(self) -> bool:
        return key(self.a) == key(self.b)

    @property
    def matters(self) -> bool:
        """사람이 볼 만큼 다른가. 추임새나 숫자 적는 방식만 다르면 아니다."""
        if self.same or _loose(self.a) == _loose(self.b):
            return False
        words = [w for w in (*self.a.split(), *self.b.split()) if key(w)]
        return not all(key(w) in FILLERS for w in words)


def _letters(words: list[str]) -> tuple[str, list[int]]:
    keys = [key(w) for w in words]
    return "".join(keys), [i for i, k in enumerate(keys) for _ in k]


def compare(a: str, b: str) -> list[Piece]:
    """두 글을 단어 단위로 맞춘다. 띄어쓰기가 달라도 글자로 맞추므로 '들어 가면'과 '들어가면'은 한 조각이 된다."""
    wa, wb = a.split(), b.split()
    (ta, oa), (tb, ob) = _letters(wa), _letters(wb)
    to_b: dict[int, set[int]] = defaultdict(set)
    to_a: dict[int, set[int]] = defaultdict(set)
    for m in SequenceMatcher(None, ta, tb, autojunk=False).get_matching_blocks():
        for k in range(m.size):
            i, j = oa[m.a + k], ob[m.b + k]
            # 한 글자만 우연히 같은 낱말끼리는 묶지 않는다
            if m.size > 1 or key(wa[i]) == key(wb[j]):
                to_b[i].add(j)
                to_a[j].add(i)
    out: list[Piece] = []
    i = j = 0
    left: list[str] = []
    right: list[str] = []

    def flush() -> None:
        if left or right:
            out.append(Piece(" ".join(left), " ".join(right)))
            left.clear()
            right.clear()

    while i < len(wa) or j < len(wb):
        if i < len(wa) and i not in to_b:
            left.append(wa[i])
            i += 1
        elif j < len(wb) and j not in to_a:
            right.append(wb[j])
            j += 1
        else:
            flush()
            i2, j2 = i + 1, max(to_b[i]) + 1
            while True:
                more = max(max(to_a[x], default=0) for x in range(j, j2)) + 1
                if more <= i2:
                    break
                i2 = more
                j2 = max(j2, max(max(to_b[x], default=0) for x in range(i, i2)) + 1)
            out.append(Piece(" ".join(wa[i:i2]), " ".join(wb[j:j2])))
            i, j = i2, j2
    flush()
    return _rejoin(out)


def _rejoin(pieces: list[Piece]) -> list[Piece]:
    """'두 | 명'과 '2명'처럼 붙여 보면 같은 말인데 갈라진 조각을 다시 잇는다."""
    out: list[Piece] = []
    for p in pieces:
        q = Piece(f"{out[-1].a} {p.a}".strip(), f"{out[-1].b} {p.b}".strip()) if out else p
        if out and not out[-1].same and not p.same and _loose(q.a) == _loose(q.b):
            out[-1] = q
        else:
            out.append(p)
    return out


def differs(a: str, b: str) -> bool:
    return any(p.matters for p in compare(a, b))


def cut_like(a: str, b: str, at: int) -> int:
    """a를 at번째 글자에서 자를 때 b는 어디서 잘라야 하는지. 낱말 중간은 피한다."""
    n = len(key(a[:at]))
    ta, tb = key(a), key(b)
    where = round(len(tb) * n / max(len(ta), 1))
    for m in SequenceMatcher(None, ta, tb, autojunk=False).get_matching_blocks():
        if m.a <= n <= m.a + m.size and m.size:
            where = m.b + n - m.a
            break
    seen, best = 0, 0
    for w in re.finditer(r"\S+\s*", b):
        size = len(key(w[0]))
        if where - seen < size / 2 or (where == seen and size):
            break
        seen, best = seen + size, w.end()
    return best


# ---------------------------------------------------------------- 자료 전체 맞추기


def timed(cues: list[Cue]) -> list[Word]:
    """낱말마다 시각을 단다. 자막처럼 줄의 시각만 있으면 글자 수로 나눈다."""
    out: list[Word] = []
    for c in cues:
        if c.words:
            out += c.words
            continue
        words = c.text.split()
        sizes = [max(len(key(w)), 1) for w in words]
        step, t = c.duration / max(sum(sizes), 1), c.start
        for w, n in zip(words, sizes):
            out.append(Word(start=round(t, 2), end=round(t + n * step, 2), text=w, p=c.p))
            t += n * step
    return out


SHIFT_REACH, SHIFT_WIDTH, SHIFT_MIN = 15.0, 0.6, 0.3


def find_shift(words: list[Word], ref: list[Word]) -> float | None:
    """words에 몇 초를 더해야 ref와 맞는지. 겹치는 말이 적어 알 수 없으면 None."""
    when: dict[str, list[float]] = defaultdict(list)
    for w in ref:
        when[key(w.text)].append(w.start)
    gaps = sorted(t - w.start for w in words if len(key(w.text)) >= 2 for t in when[key(w.text)] if abs(t - w.start) <= SHIFT_REACH)
    # 같은 말이 여러 번 나와 생긴 엉뚱한 차이는 흩어지고, 진짜 차이만 한곳에 모인다
    counts = [bisect_right(gaps, g + SHIFT_WIDTH) - i for i, g in enumerate(gaps)]
    if not counts or max(counts) < max(5, len(words) * 0.1):
        return None
    i = counts.index(max(counts))
    shift = median(gaps[i : i + counts[i]])
    return round(shift, 2) if abs(shift) >= SHIFT_MIN else 0.0


def pair(a: str, ta: np.ndarray, b: str, tb: np.ndarray, reach: float = 3.0) -> list[int]:
    """a의 글자마다 짝이 되는 b의 글자 번호. 짝이 없으면 -1. 시각이 reach초 넘게 다르면 짝이 될 수 없다."""
    n, m = len(a), len(b)
    if not n or not m:
        return [-1] * n
    ca, cb = (np.frombuffer(x.encode("utf-32-le"), np.uint32) for x in (a, b))
    lo, hi = np.searchsorted(tb, ta - reach, "left"), np.searchsorted(tb, ta + reach, "right")
    far = -(10**9)
    rows: list[tuple[int, np.ndarray]] = [(0, -np.arange(max(hi[0], 1) + 1, dtype=np.int64))]
    for i in range(1, n + 1):
        L0, prev = rows[-1]
        H0 = L0 + len(prev) - 1
        # 앞 줄과 이어지게 넓혀 둔다. 상대 자료에만 있는 말은 옆으로 건너뛰며 지난다
        L, H = min(int(lo[i - 1]), H0), max(int(hi[i - 1]), H0)
        if i == n:
            H = m
        j = np.arange(L, H + 1)
        up = np.full(len(j), far, np.int64)
        up[: H0 - L + 1] = prev[L - L0 :]
        diag = np.full(len(j), far, np.int64)
        diag[1 : H0 - L + 2] = up[: min(H0 - L + 1, len(j) - 1)]
        if L > L0:
            diag[0] = prev[L - L0 - 1]
        near = (j > lo[i - 1]) & (j <= hi[i - 1])
        same = near & (cb[np.maximum(j - 1, 0)] == ca[i - 1])
        best = np.maximum(up - 1, np.where(near, diag + np.where(same, 2, -1), far))
        rows.append((L, np.maximum.accumulate(best + j) - j))
    out, i, j = [-1] * n, n, m
    while i and j:
        (L0, prev), (L, cur) = rows[i - 1], rows[i]
        now = cur[j - L]
        same = ca[i - 1] == cb[j - 1]
        near = lo[i - 1] < j <= hi[i - 1]
        if near and 0 <= j - 1 - L0 < len(prev) and prev[j - 1 - L0] + (2 if same else -1) == now:
            if same:
                out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif 0 <= j - L0 < len(prev) and prev[j - L0] - 1 == now:
            i -= 1
        else:
            j -= 1
    return out


def assign(cues: list[Cue], words: list[Word]) -> tuple[list[list[Word]], list[Word]]:
    """다른 자료의 낱말들을 줄마다 나눠 준다. 어느 줄에도 속하지 않는 낱말은 따로 돌려준다."""

    def stream(ws: list[Word]) -> tuple[str, np.ndarray, list[int]]:
        text, owner = _letters([w.text for w in ws])
        t = np.array([(ws[i].start + ws[i].end) / 2 for i in owner])
        return text, np.maximum.accumulate(t) if len(t) else t, owner

    mine = [timed([c]) for c in cues]
    line_of = [n for n, ws in enumerate(mine) for _ in ws]
    a, ta, oa = stream([w for ws in mine for w in ws])
    b, tb, ob = stream(words)
    votes: dict[int, Counter] = defaultdict(Counter)
    for i, j in enumerate(pair(a, ta, b, tb)):
        if j >= 0:
            votes[ob[j]][line_of[oa[i]]] += 1
    out: list[list[Word]] = [[] for _ in cues]
    lost: list[Word] = []
    starts = [c.start for c in cues]
    for n, w in enumerate(words):
        if votes[n]:
            out[votes[n].most_common(1)[0][0]].append(w)
            continue
        mid = (w.start + w.end) / 2
        k = bisect_right(starts, mid) - 1
        if k >= 0 and mid < cues[k].end:
            out[k].append(w)
        else:
            lost.append(w)
    for ws in out:
        ws.sort(key=lambda w: w.start)
    return out, lost

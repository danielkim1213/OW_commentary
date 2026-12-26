"""여러 자료를 맞춰 한 줄씩 정리한 초안을 만들고, 줄을 나누고 합친다."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

from .align import FILLERS, assign, cut_like, differs, find_shift, key, timed
from .glossary import Glossary
from .korean import tidy
from .model import Cue, Draft, Line, Source, Track, Word
from .sentences import ends_sentence

WEAK, WEAK_LINE = 0.45, 0.85
"""이보다 확신이 낮은 낱말이나 줄은 확인하라고 표시한다. 줄의 확신은 영상 속 자막에서 여러 번 읽은 글이 서로 맞은 비율이라 기준이 다르다."""
PAUSE = 0.6
LINE_LETTERS = 45

_differs = lru_cache(maxsize=8192)(differs)


def best_base(tracks: list[Track]) -> Track | None:
    """사람이 쓴 자막이 먼저다. 다만 영상의 일부에만 달린 자막은 말을 대신할 수 없어 음성 인식을 쓴다."""
    size = {t.id: sum(len(key(c.text)) for c in t.cues if not c.note) for t in tracks}
    asr = next((t for t in tracks if t.source is Source.ASR), None)
    enough = size[asr.id] * 0.5 if asr else 0
    human = [t for t in tracks if t.human and t.source is not Source.ASR and size[t.id] > enough]
    human.sort(key=lambda t: t.source is not Source.FILE)
    return next(iter([*human, *([asr] if asr else []), *tracks]), None)


def lines_from_words(words: list[Word]) -> list[Cue]:
    """음성 인식의 낱말들을 듣고 고치기 좋은 길이로 나눈다."""
    out: list[Cue] = []
    now: list[Word] = []

    def close() -> None:
        if now:
            out.append(Cue(start=now[0].start, end=max(now[-1].end, now[0].start), text=" ".join(w.text for w in now), words=list(now)))
            now.clear()

    for w in words:
        if now:
            size, gap = len(key("".join(x.text for x in now))), w.start - now[-1].end
            if gap >= PAUSE or size >= LINE_LETTERS or (ends_sentence(now[-1].text) and size >= 8):
                close()
        now.append(w)
    close()
    return out


def _shifted(t: Track) -> list[Cue]:
    if not t.shift:
        return t.cues
    move = lambda x: max(round(x + t.shift, 2), 0.0)  # noqa: E731
    return [
        c.model_copy(update={
            "start": move(c.start), "end": move(c.end),
            "words": [w.model_copy(update={"start": move(w.start), "end": move(w.end)}) for w in c.words],
        })
        for c in t.cues
    ]


def spoken(t: Track) -> list[Word]:
    """시각을 맞춘 뒤의 낱말들. 편집자가 덧붙인 말은 뺀다."""
    return timed([c for c in _shifted(t) if not c.note])


def build(d: Draft, tracks: list[Track], glossary: Glossary) -> Draft:
    """자료를 다시 맞춰 줄을 만든다. 사람이 이미 확인한 줄은 그대로 둔다. tracks의 shift가 바뀔 수 있다."""
    base = next((t for t in tracks if d.base_fixed and t.id == d.base), None) or best_base(tracks)
    if base is None:
        return d.model_copy(update={"tracks": [], "base": None, "lines": [x for x in d.lines if x.checked or x.shaped]})
    ref = next((t for t in tracks if t.source is Source.ASR), base)
    for t in tracks:
        if t is not ref and not t.shift_fixed:
            t.shift = find_shift(timed([c for c in t.cues if not c.note]), spoken(ref)) or 0.0

    kept = [x.model_copy(update={"heard": {}}) for x in d.lines if x.checked or x.shaped]
    gone = [x for x in d.dropped if not x.note]
    ids = {x.id for x in kept}
    lines = list(kept)

    def add(c: Cue, **more) -> None:
        text, fixes = glossary.apply(tidy(c.text))
        weak = [w.text for w in c.words if w.p < WEAK and key(w.text)]
        unsure = not c.words and c.p < WEAK_LINE
        lines.append(Line(id=new_id(c.start, ids), start=c.start, end=c.end, text=text, raw=c.text, weak=weak, unsure=unsure, fixes=fixes,
            **more))

    said = lines_from_words(spoken(base)) if base.source is Source.ASR or not base.human else [c for c in _shifted(base) if not c.note]
    for c in _uncovered(said, [*(x for x in kept if not x.note), *gone]):
        add(c)
    lines.sort(key=lambda x: x.start)
    for t in tracks:
        if t is base:
            continue
        mine = [x for x in lines if not x.note]
        got, lost = assign([Cue(start=x.start, end=x.end, text=x.text) for x in mine], spoken(t))
        for x, ws in zip(mine, got):
            x.heard = {**x.heard, t.id: glossary.apply(tidy(" ".join(w.text for w in ws)))[0]}
        if t.source is Source.ASR or t.human:
            missing = [c for c in _uncovered(_groups(lost, mine), [*(x for x in mine if x.extra), *gone]) if _worth(c.text)]
            for c in missing:
                add(c, extra=True)
        lines.sort(key=lambda x: x.start)
    notes = [c for t in tracks for c in _shifted(t) if c.note]
    for n, c in enumerate(notes):
        twice = any(key(c.text) == key(o.text) and abs(c.start - o.start) < 2 for o in notes[:n])
        if not twice and _uncovered([c], [x for x in (*kept, *d.dropped) if x.note or key(x.raw) == key(c.text)]):
            add(c, note=True)
    lines.sort(key=lambda x: (x.start, x.note))
    return d.model_copy(update={"tracks": [t.id for t in tracks], "base": base.id, "lines": lines})


def new_id(t: float, used: set[str]) -> str:
    stem = f"{round(t * 1000):08d}"
    out = next(x for n in range(10**6) if (x := f"{stem}-{n}" if n else stem) not in used)
    used.add(out)
    return out


def _uncovered(cues: Iterable[Cue], lines: list[Line]) -> list[Cue]:
    """이미 있는 줄과 절반 넘게 겹치지 않는 것만."""

    def over(c: Cue) -> float:
        return sum(max(min(c.end, x.end) - max(c.start, x.start), 0.0) for x in lines)

    return [c for c in cues if over(c) <= max(c.duration, 0.01) * 0.5]


def _groups(words: list[Word], lines: list[Line]) -> list[Cue]:
    """남은 낱말들을 줄로 묶는다. 사이에 다른 줄이 끼어 있으면 나눈다."""
    out: list[list[Word]] = []
    for w in sorted(words, key=lambda w: w.start):
        last = out[-1][-1] if out else None
        if last and w.start - last.end < 1.0 and not any(last.end <= x.start and x.end <= w.start for x in lines):
            out[-1].append(w)
        else:
            out.append([w])
    return [c for ws in out for c in lines_from_words(ws)]


def _worth(text: str) -> bool:
    return len(key(" ".join(w for w in text.split() if key(w) not in FILLERS))) >= 4


def reasons(x: Line) -> list[str]:
    """사람이 봐야 하는 이유. 이미 확인한 줄이면 비어 있다."""
    if x.checked or x.note:
        return []
    out = ["빠진 말"] if x.extra else []
    if x.unsure or any(w in x.text for w in x.weak):
        out.append("확신 낮음")
    if any(_differs(x.text, h) for h in x.heard.values() if h):
        out.append("자료끼리 다름")
    return out


# ---------------------------------------------------------------- 줄 고치기


def split(x: Line, at: int, ids: set[str], words: list[Word] = ()) -> tuple[Line, Line] | None:
    """at번째 글자에서 둘로 나눈다. 한쪽이 비면 None. 가까운 곳에 음성 인식의 낱말 시각이 있으면 그 시각에 맞춘다."""
    a, b = tidy(x.text[:at]), tidy(x.text[at:])
    if not key(a) or not key(b):
        return None
    t = x.start + (x.end - x.start) * len(key(a)) / len(key(x.text))
    t = min((w.start for w in words if abs(w.start - t) < 0.7 and x.start < w.start < x.end), key=lambda s: abs(s - t), default=t)
    t = round(t, 2)
    cuts = {k: cut_like(x.text, v, at) for k, v in x.heard.items()}
    raw = cut_like(x.text, x.raw, at)

    def part(text: str, first: bool) -> dict:
        take = (lambda s, n: tidy(s[:n])) if first else (lambda s, n: tidy(s[n:]))
        return {
            "text": text, "shaped": True, "raw": take(x.raw, raw), "heard": {k: take(v, cuts[k]) for k, v in x.heard.items()},
            "fixes": [f for f in x.fixes if f.after in text],
        }

    return (
        x.model_copy(update={**part(a, True), "end": t}),
        x.model_copy(update={**part(b, False), "start": t, "id": new_id(t, ids)}),
    )


def merge(a: Line, b: Line) -> Line:
    names = dict.fromkeys((*a.heard, *b.heard))
    return a.model_copy(update={
        "start": min(a.start, b.start), "end": max(a.end, b.end), "text": tidy(f"{a.text} {b.text}"), "raw": tidy(f"{a.raw} {b.raw}"),
        "note": a.note and b.note, "extra": a.extra and b.extra, "checked": a.checked and b.checked, "shaped": True, "weak": [*a.weak, *b.weak],
        "unsure": a.unsure or b.unsure,
        "fixes": [*a.fixes, *b.fixes], "heard": {k: tidy(f"{a.heard.get(k, '')} {b.heard.get(k, '')}") for k in names},
    })


def use_glossary(lines: list[Line], glossary: Glossary, only_heard: bool = False) -> tuple[list[Line], int]:
    """이미 있는 줄에도 사전을 적용한다. 고칠 말이 있는 줄 수를 함께 돌려준다.

    only_heard면 견주는 글만 고치고 줄의 글은 그대로 둔다.
    """
    out, n = [], 0
    for x in lines:
        text, fixes = glossary.apply(x.text)
        n += bool(fixes)
        new = {"heard": {k: glossary.apply(h)[0] for k, h in x.heard.items()}}
        if fixes and not only_heard:
            new |= {"text": text, "fixes": [*x.fixes, *fixes]}
        out.append(x.model_copy(update=new))
    return out, n

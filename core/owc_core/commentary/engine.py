"""언제 무엇을 말할지 정하고, 모델이나 규칙으로 문장을 만든다."""

from __future__ import annotations

import base64
import re
import threading
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2

from ..analyze import Cancelled, Progress
from ..covers import Covers
from ..heroes import HeroTable
from ..schema import (
    AnalysisResult, CommentaryItem, CommentaryKind, CommentarySource, EventType, SegmentKind, Side, Situation, StatusKind,
    side_of,
)
from ..video import FrameGrabber
from . import rules
from .factcheck import check
from .prompt import clean_reply, messages
from .server import LlmError
from .situation import build_situation, coach_slot

NOTABLE = {EventType.DEATH, EventType.ULT_USED, EventType.HERO_SWAP, EventType.BIG_DAMAGE, EventType.OBJECTIVE}
REACT = 0.6
CLUSTER = 1.0
CALL_GAP = 2.0
COACH_GAP = 14.0
URGENT_GAP = 6.0
SETTLE = 2.5
_COUNTS = re.compile(r"[0-5]\s*대\s*[0-5]|(?:[0-5]|한)\s*명")
READABLE = 1.5
"""이보다 짧게 보이는 말은 읽을 수 없다."""
REPEAT = 45.0
"""이 시간(초) 안에 한 말은 규칙 해설이 되풀이하지 않는다."""
IMAGE = (768, 448)


class Llm(Protocol):
    def chat(self, messages: list[dict], *, max_tokens: int = ..., temperature: float = ...) -> str: ...


@dataclass(frozen=True)
class Cue:
    """말할 시점 하나."""

    t: float
    kind: CommentaryKind
    target_slot: int | None = None


def plan(r: AnalysisResult) -> list[Cue]:
    """해설은 사건이 몰린 직후에, 코칭은 한 선수의 시점이 이어질 때 간격을 두고 넣는다."""
    cues: list[Cue] = []
    last = -CALL_GAP
    events = [e for e in r.events if e.type in NOTABLE and e.confidence >= 0.5]
    i = 0
    while i < len(events):
        j = i
        while j + 1 < len(events) and events[j + 1].t - events[i].t <= CLUSTER:
            j += 1
        t = max(events[j].t + REACT, last + CALL_GAP)
        # 말하기 전에 일어난 사건은 함께 말한다. 늦게 따로 말하지 않는다
        while j + 1 < len(events) and events[j + 1].t <= t:
            j += 1
        if t < r.video.duration:
            cues.append(Cue(round(t, 2), CommentaryKind.CALL))
            last = t
        i = j + 1

    last, before = -COACH_GAP, (None, frozenset())
    for v in r.views:
        t = v.start + SETTLE
        while t < v.end - 1.0:
            seg = r.segment_at(t)
            slot = coach_slot(r, t) if seg and seg.kind is not SegmentKind.NO_GAME else None
            if slot is not None:
                now = (slot, _urgent(r, t, slot))
                # 인원이 크게 기울거나 체력이 바닥난 순간은 간격을 기다리지 않고 말한다
                new = now[1] - before[1] if before[0] == slot else now[1]
                if t - last >= (URGENT_GAP if new else COACH_GAP):
                    cues.append(Cue(round(t, 2), CommentaryKind.COACH, slot))
                    last, before = t, now
                elif not now[1]:
                    before = now
            t += 0.5
    return sorted(cues, key=lambda c: (c.t, c.kind.value))


def _urgent(r: AnalysisResult, t: float, slot: int) -> frozenset[str]:
    """바로 말해 줘야 하는 상황들."""
    f = r.frame_at(t)
    me, out = f.slot(slot), set()
    if me.hp is not None and me.hp <= 0.35:
        out.add("체력")
    if any(x.kind is StatusKind.ANTIHEAL for x in r.statuses_at(t, slot)):
        out.add("치유 차단")
    if me.ult is not None and me.ult >= 100:
        out.add("궁극기")
    if f.alive_left is not None and f.alive_right is not None and abs(f.alive_left - f.alive_right) >= 2:
        out.add("열세" if (f.alive_left < f.alive_right) == (side_of(slot) is Side.LEFT) else "우세")
    return frozenset(out)


class Scenes:
    """모델에 보여줄 장면을 영상에서 꺼내 줄인다. covers가 있으면 새겨진 자막을 가린다."""

    def __init__(self, path: Path, covers: Covers | None = None):
        self._g, self._covers = FrameGrabber(path), covers or Covers()

    def __call__(self, times: list[float]) -> list[str]:
        return [data_uri(self._covers.apply(self._g.at(t), t)) for t in times]

    def close(self) -> None:
        self._g.close()


def data_uri(frame) -> str:
    """비율을 지키면서 모델 입력 크기로 줄인 JPEG."""
    h, w = frame.shape[:2]
    k = min(IMAGE[0] / w, IMAGE[1] / h)
    small = cv2.resize(frame, (max(int(w * k), 1), max(int(h * k), 1)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("장면을 JPEG로 바꾸지 못했습니다")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def write(
    s: Situation, kind: CommentaryKind, table: HeroTable, llm: Llm | None, images: list[str] | None = None, fresh: float = rules.RECENT,
    used: Collection[str] = (),
) -> tuple[str, CommentarySource, list[str]] | None:
    """문장 하나를 만든다. 모델의 답이 두 번 모두 사실과 어긋나면 규칙 문장으로 바꾼다.

    fresh는 규칙 해설이 다룰 최근 사건의 범위(초)다. 앞에서 이미 말한 사건을 되풀이하지 않게 한다.
    used는 최근에 한 말이다. 규칙 문장이 같은 말을 되풀이하지 않게 한다.
    """
    issues: list[str] = []
    if llm is not None:
        msg = messages(s, kind, table, images)
        for temp in (0.4, 0.1):
            text = clean_reply(llm.chat(msg, max_tokens=160, temperature=temp))
            issues = check(text, s, table)
            if not issues:
                return text, CommentarySource.MODEL, []
    text = rules.call(s, table, fresh, used) if kind is CommentaryKind.CALL else rules.coach(s, table, used)
    return (text, CommentarySource.RULE, issues) if text else None


def show_time(text: str) -> float:
    """읽는 데 걸리는 시간. 한국어 자막은 1초에 8자쯤 읽는다."""
    return min(max(len(text) / 8.0, 2.5), 9.0)


def _until(r: AnalysisResult, t: float, text: str) -> float:
    """문장을 내릴 시각. 인원수를 말한 문장은 그 인원이 바뀌면 바로 내린다."""
    end = min(t + show_time(text), r.video.duration)
    now = r.frame_at(t)
    if now is None or now.alive_left is None or now.alive_right is None or not _COUNTS.search(text):
        return end
    was = (now.alive_left, now.alive_right)
    new = next((f.t for f in r.frames if t < f.t < end and None not in (f.alive_left, f.alive_right) and (f.alive_left, f.alive_right) != was), end)
    return min(max(new, t + 0.5), end)


def _without_counts(text: str) -> str:
    """인원을 말하는 문장을 뺀 글."""
    return " ".join(x for x in re.split(r"(?<=[.!?])\s+", text) if not _COUNTS.search(x))


def generate(
    r: AnalysisResult, table: HeroTable, llm: Llm | None = None, scenes: Callable[[list[float]], list[str]] | None = None,
    *, cues: list[Cue] | None = None, progress: Progress | None = None, cancel: threading.Event | None = None,
    on_item: Callable[[CommentaryItem], None] | None = None,
) -> list[CommentaryItem]:
    """해설 전체를 만든다. 모델이 도중에 멈추면 나머지는 규칙으로 채우고 r.notes에 남긴다."""
    cues = plan(r) if cues is None else cues
    out: list[CommentaryItem] = []
    for n, c in enumerate(cues):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress:
            progress(n / max(len(cues), 1), f"해설을 만드는 중 ({n + 1}/{len(cues)})")
        s = build_situation(r, c.t, target_slot=c.target_slot, frames=3 if llm and scenes else 0)
        if s is None:
            continue
        said = next((x.start for x in reversed(out) if x.kind is CommentaryKind.CALL), -1e9)
        fresh = min(rules.RECENT, c.t - said)
        used = [x.text for x in out if x.kind is c.kind and c.t - x.start < REPEAT]
        try:
            got = write(s, c.kind, table, llm, scenes(s.frame_times) if llm and scenes and s.frame_times else None, fresh, used)
        except LlmError as e:
            if cancel is not None and cancel.is_set():
                raise Cancelled() from e  # 멈추려고 모델을 끈 것이지 모델이 고장 난 것이 아니다
            r.notes.append(f"해설 모델이 멈춰 {c.t:.0f}초부터는 규칙으로 만든 해설입니다. ({e})")
            llm = None
            got = write(s, c.kind, table, None, fresh=fresh, used=used)
        if got is None:
            continue
        text, source, issues = got
        end = _until(r, c.t, text)
        if end - c.t < READABLE:
            # 인원이 곧 바뀌어 읽을 새도 없이 사라질 말이면 인원을 뺀 나머지만 한다
            text = _without_counts(text)
            if not text:
                continue
            end = _until(r, c.t, text)
        seg = r.segment_at(c.t)
        item = CommentaryItem(
            id=f"c{len(out) + 1:04d}", start=c.t, end=end, kind=c.kind, text=text,
            target_slot=c.target_slot, side=side_of(c.target_slot) if c.target_slot is not None else None,
            segment=seg.id if seg else None, evidence=[e.id for e in r.events if c.t - 8 < e.t <= c.t and e.type in NOTABLE],
            source=source, issues=issues,
        )
        # 같은 종류의 앞 문장과 겹치지 않게 앞 문장을 일찍 내린다
        prev = next((x for x in reversed(out) if x.kind is item.kind), None)
        if prev and prev.end > item.start:
            prev.end = item.start
        out.append(item)
        if on_item:
            on_item(item)
    if progress:
        progress(1.0, "해설 완료")
    return out

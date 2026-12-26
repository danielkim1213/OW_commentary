"""말 덩어리에 그 순간의 상황을 붙여 학습 문장의 초안을 만든다."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

from owc_core.commentary.engine import show_time
from owc_core.commentary.situation import STALE, WINDOW, build_situation
from owc_core.schema import AnalysisResult, CommentaryKind, ReviewStatus, Situation, SourceKind, TrainingExample, ViewKind

from ..store import Store, VideoItem
from .draft import reasons
from .model import Line, Made, Origin
from .sentences import Unit, group, guess_kind

CHECK_TARGET = "대상 선수 확인"


def default_target(r: AnalysisResult, t: float) -> tuple[int | None, bool]:
    """코칭할 선수와, 그 선수가 확실한지. 자유 시점이면 바로 앞에서 보던 선수로 짐작한다."""
    v = r.view_at(t)
    if v and v.pov is not None:
        return v.pov, True
    before = [x for x in r.views if x.start <= t and x.pov is not None and x.kind is ViewKind.FIRST_PERSON]
    return (before[-1].pov if before else None), False


def near(r: AnalysisResult, t: float) -> AnalysisResult:
    """t의 상황을 만드는 데 필요한 만큼만 남긴 분석 결과. 통째로 넘기면 긴 영상에서는 문장마다 0.1초 넘게 걸린다."""
    since = r.back(t, WINDOW + STALE + 5)
    return r.model_copy(update={"frames": [f for f in r.frames if since <= f.t <= t], "events": [e for e in r.events if since <= e.t <= t]})


def situate(e: TrainingExample, r: AnalysisResult, t: float, target: int | None = None) -> TrainingExample:
    """t 시점의 상황을 붙인 새 문장. target을 비우면 그때의 선수로 정한다. 경기 화면이 아니면 상황이 빈 채로 남는다."""
    t = round(min(max(t, 0.0), r.video.duration), 2)
    coach = e.kind is CommentaryKind.COACH
    slot = (default_target(r, t)[0] if target is None else target) if coach else None
    return e.model_copy(update={"situation": build_situation(near(r, t), t, target_slot=slot) or Situation(t=t, target_slot=slot)})


def blocker(e: TrainingExample) -> str | None:
    """승인할 수 없는 이유."""
    if not e.text.strip():
        return "문장이 비어 있습니다"
    if not e.situation.players:
        return "경기 화면이 아닌 순간입니다. 상황 시각을 경기 중으로 옮겨 주세요"
    if e.kind is CommentaryKind.COACH and e.situation.target_slot is None:
        return "코칭할 선수를 숫자 키로 골라 주세요"
    return None


def write_own(v: VideoItem, r: AnalysisResult, t: float) -> TrainingExample:
    """사용자가 직접 쓸 빈 문장."""
    t = round(t, 2)
    e = TrainingExample(
        id=f"{v.id}-own-{uuid4().hex[:8]}", source_video=v.id, source_kind=SourceKind.OWN, season=v.season, start=t, end=t + show_time(""),
        kind=CommentaryKind.COACH, situation=Situation(t=t), text="",
    )
    return situate(e, r, t)


def _example(v: VideoItem, r: AnalysisResult, u: Unit, used: set[str]) -> tuple[TrainingExample, Origin]:
    kind, sure = guess_kind(u.text, v.kind is not SourceKind.BROADCAST)
    stem = f"{v.id}-{round(u.start * 100):07d}"
    id = next(x for n in range(10**6) if (x := f"{stem}-{n}" if n else stem) not in used)
    used.add(id)
    e = TrainingExample(
        id=id, source_video=v.id, source_kind=v.kind, season=v.season, start=u.start, end=u.end, kind=kind,
        situation=Situation(t=u.start), text=u.text, raw_text=u.raw or None,
    )
    e = situate(e, r, u.start)
    doubts = list(dict.fromkeys(w for x in u.lines for w in reasons(x)))
    if not sure:
        doubts.append("종류가 애매함")
    if kind is CommentaryKind.COACH and not default_target(r, u.start)[1]:
        doubts.append(CHECK_TARGET)
    heard: dict[str, str] = {}
    if any(reasons(x) for x in u.lines):
        for x in u.lines:
            for k, s in x.heard.items():
                heard[k] = f"{heard.get(k, '')} {s}".strip()
    return e, Origin(hash=e.content_hash(), doubts=doubts, heard=heard)


@dataclass
class Result:
    added: list[TrainingExample] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    kept: int = 0
    """이미 검수했거나 고쳐서 그대로 둔 문장 수."""


def untouched(e: TrainingExample, made: Made) -> bool:
    """만든 뒤로 사람이 손대지 않은 문장인가."""
    o = made.items.get(e.id)
    return e.approval.status is ReviewStatus.PENDING and o is not None and o.hash == e.content_hash()


def remake(v: VideoItem, lines: list[Line], r: AnalysisResult, old: list[TrainingExample], made: Made) -> tuple[Result, Made]:
    """줄에서 문장을 다시 만든다. 검수했거나 고친 문장은 건드리지 않고, 그 자리와 겹치는 말은 새로 만들지 않는다."""
    keep = [e for e in old if not untouched(e, made)]
    said = [e for e in keep if e.source_kind is not SourceKind.OWN]
    used = {e.id for e in keep}
    out = Result(removed=[e.id for e in old if e.id not in used], kept=len(said))
    items = {i: o for i, o in made.items.items() if i in used}
    for u in group(lines):
        over = sum(max(min(u.end, e.end) - max(u.start, e.start), 0.0) for e in said)
        if over > (u.end - u.start) * 0.5:
            continue
        e, o = _example(v, r, u, used)
        out.added.append(e)
        items[e.id] = o
    return out, Made(video=v.id, analyzed_at=r.created_at, items=items)


def save_result(store: Store, result: Result) -> None:
    fresh = {e.id for e in result.added}
    store.save_examples(result.added)
    store.remove_examples([i for i in result.removed if i not in fresh])

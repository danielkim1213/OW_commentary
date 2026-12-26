"""검수할 차례와 진행 상황."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

from owc_core.heroes import HeroTable
from owc_core.schema import CommentaryKind, ReviewStatus, TrainingExample

from .model import Origin
from .sentences import skip_reason

GOALS = (300, 1000)
GOAL_KO = {300: "시험 학습", 1000: "본 학습"}
REST = 180.0
"""이보다 오래 멈췄으면 쉰 것으로 보고 속도 계산에서 뺀다(초)."""
RECENT, ENOUGH = 200, 5


@lru_cache(maxsize=20000)
def _skip(text: str, table: str) -> str | None:
    return skip_reason(text, _tables[table])


_tables: dict[str, HeroTable] = {}


def advice(e: TrainingExample, table: HeroTable) -> str | None:
    """버리기를 추천하는 이유."""
    _tables[table.version] = table
    return _skip(e.text, table.version) or (None if e.situation.players else "경기 화면이 아닐 때 한 말")


def order(items: Iterable[TrainingExample], origins: dict[str, Origin], table: HeroTable, videos: list[str],
    wrong: Iterable[str] = ()) -> list[TrainingExample]:
    """상황과 어긋나는 문장(wrong), 헷갈리는 것과 방향을 말하는 문장, 나머지, 버릴 만한 것 차례. 영상을 자주 바꾸지 않도록 영상끼리는 묶는다."""
    rank, wrong = {v: n for n, v in enumerate(videos)}, set(wrong)

    def place(e: TrainingExample) -> tuple:
        o = origins.get(e.id)
        level = 2 if advice(e, table) else -1 if e.id in wrong else 0 if e.kind is CommentaryKind.COACH or (o and o.doubts) else 1
        return rank.get(e.source_video, len(rank)), e.source_video, level, e.start, e.id

    return sorted(items, key=place)


@dataclass(frozen=True)
class Progress:
    approved: int
    seconds: float | None
    """승인 한 건에 걸린 시간. 아직 알 수 없으면 None."""

    def text(self) -> str:
        goal = next((g for g in GOALS if self.approved < g), None)
        if goal is None:
            return f"승인 {self.approved:,}건 · 목표 {GOALS[-1]:,}건을 채웠습니다"
        parts = [f"승인 {self.approved:,}건", f"{GOAL_KO[goal]}까지 {goal - self.approved:,}건 남음"]
        if self.seconds is not None:
            parts.append(f"지금 속도로 {_long((goal - self.approved) * self.seconds)}")
        return " · ".join(parts)


def _long(s: float) -> str:
    m = max(round(s / 60), 1)
    return f"약 {m}분" if m < 60 else f"약 {m // 60}시간" + (f" {m % 60}분" if m % 60 else "")


def measure(items: Iterable[TrainingExample], good: set[str]) -> Progress:
    """승인 시각들로 속도를 잰다. 프로그램을 껐다 켜도 이어진다."""
    decided = sorted(
        (datetime.fromisoformat(e.approval.decided_at), e.id in good)
        for e in items if e.approval.decided_at and e.approval.status is not ReviewStatus.PENDING
    )[-RECENT:]
    gaps = [((b[0] - a[0]).total_seconds(), b[1]) for a, b in zip(decided, decided[1:])]
    busy = [(s, ok) for s, ok in gaps if s <= REST]
    n = sum(ok for _, ok in busy)
    return Progress(len(good), max(sum(s for s, _ in busy) / n, 1.0) if n >= ENOUGH else None)

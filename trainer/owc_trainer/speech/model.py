"""받아쓰기 자료의 모양과 저장.

자료(Track)는 만든 뒤에 고치지 않고, 사람이 고치는 글(Draft)만 자주 저장한다.
"""

from __future__ import annotations

from enum import Enum

from owc_core.schema import Base, Span, now_iso
from pydantic import Field

from ..store import Store

KIND = "transcript"


class Source(str, Enum):
    ASR = "asr"
    FILE = "file"
    BURNED = "burned"


SOURCE_KO = {Source.ASR: "음성 인식", Source.FILE: "자막 파일", Source.BURNED: "영상 속 자막"}


class Word(Base):
    start: float
    end: float
    text: str
    p: float = 1.0
    """확신 0~1. 사람이 쓴 글은 1."""


class Cue(Span):
    """자료에 적힌 한 줄."""

    text: str
    note: bool = False
    """편집자가 덧붙인 말."""
    p: float = 1.0
    words: list[Word] = Field(default_factory=list)


class Track(Base):
    """한 가지 방법으로 얻은 글 전체."""

    id: str
    source: Source
    name: str
    human: bool = True
    """사람이 쓴 글인가. 음성 인식과 유튜브 자동 자막은 아니다."""
    cues: list[Cue] = Field(default_factory=list)
    shift: float = 0.0
    """말소리에 맞추려고 더하는 시간(초)."""
    shift_fixed: bool = False
    """사람이 정한 값이라 다시 계산하지 않는다."""
    made_at: str = Field(default_factory=now_iso)


class Fix(Base):
    """사전이 바꾼 말 하나."""

    before: str
    after: str


class Line(Span):
    """사람이 고치는 한 줄. 고칠 때마다 새로 만들어 바꿔 끼운다."""

    id: str
    text: str
    raw: str = ""
    """바탕 자료에 적힌 그대로."""
    note: bool = False
    extra: bool = False
    """바탕 자료에는 없고 다른 자료에만 있는 말. 확인하기 전에는 문장에 넣지 않는다."""
    weak: list[str] = Field(default_factory=list)
    """확신이 낮은 낱말."""
    unsure: bool = False
    """낱말별 확신은 없고 줄 전체의 확신이 낮다."""
    heard: dict[str, str] = Field(default_factory=dict)
    """다른 자료가 같은 때에 적은 글. 자료 id별."""
    fixes: list[Fix] = Field(default_factory=list)
    checked: bool = False
    """사람이 보고 확인했거나 고쳤다."""
    shaped: bool = False
    """사람이 나누거나 합치거나 시각을 옮겼다. 글은 아직 확인하지 않았어도 자료를 다시 맞출 때 그대로 둔다."""

    @property
    def used(self) -> bool:
        return not self.note and (self.checked or not self.extra) and bool(self.text.strip())


class Draft(Base):
    """영상 하나의 받아쓴 글."""

    video: str
    tracks: list[str] = Field(default_factory=list)
    base: str | None = None
    """바탕으로 삼은 자료의 id."""
    base_fixed: bool = False
    """사람이 고른 바탕이라 자료가 늘어도 바꾸지 않는다."""
    lines: list[Line] = Field(default_factory=list)
    dropped: list[Line] = Field(default_factory=list)
    """사람이 지운 줄. 자료를 다시 맞춰도 되살리지 않는다."""
    region: tuple[float, float, float, float] | None = None
    """영상 속 자막을 찾을 범위 (x, y, 너비, 높이). 화면에 대한 비율."""


class Origin(Base):
    """학습 문장이 어떻게 만들어졌는지."""

    hash: str
    """만들었을 때의 내용. 그 뒤로 사람이 손댔는지 알아볼 때 쓴다."""
    doubts: list[str] = Field(default_factory=list)
    """먼저 보여줄 이유."""
    heard: dict[str, str] = Field(default_factory=dict)


class Made(Base):
    """영상 하나에서 만든 학습 문장들의 기록."""

    video: str
    analyzed_at: str = ""
    items: dict[str, Origin] = Field(default_factory=dict)


def load_draft(store: Store, video: str) -> Draft:
    return store.docs.get(KIND, f"{video}/draft", Draft) or Draft(video=video)


def save_draft(store: Store, d: Draft) -> None:
    store.docs.put(KIND, f"{d.video}/draft", d, video=d.video)


def load_tracks(store: Store, d: Draft) -> list[Track]:
    found = (store.docs.get(KIND, f"{d.video}/{i}", Track) for i in d.tracks)
    return [t for t in found if t]


def save_track(store: Store, video: str, t: Track) -> None:
    store.docs.put(KIND, f"{video}/{t.id}", t, video=video)


def load_made(store: Store, video: str) -> Made:
    return store.docs.get(KIND, f"{video}/made", Made) or Made(video=video)


def save_made(store: Store, m: Made) -> None:
    store.docs.put(KIND, f"{m.video}/made", m, video=m.video)

"""두 프로그램이 주고받는 자료의 규격.

원칙
- 읽지 못한 값은 지어내지 않고 None으로 둔다.
- 칸 번호는 0~9. 0~4는 왼쪽 팀, 5~9는 오른쪽 팀이고 화면에 보이는 순서다.
- 시간은 모두 영상 시작부터의 초.
"""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = 1
TEAM_SIZE = 5
SLOTS = TEAM_SIZE * 2


class SchemaError(ValueError):
    """저장된 자료의 규격이 이 프로그램과 맞지 않을 때."""


class Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


# ---------------------------------------------------------------- 칸과 팀


class Side(str, Enum):
    LEFT = "left"
    RIGHT = "right"

    @property
    def other(self) -> "Side":
        return Side.RIGHT if self is Side.LEFT else Side.LEFT


def side_of(slot: int) -> Side:
    if not 0 <= slot < SLOTS:
        raise ValueError(f"칸 번호는 0~{SLOTS - 1}이어야 합니다: {slot}")
    return Side.LEFT if slot < TEAM_SIZE else Side.RIGHT


def slots_of(side: Side) -> range:
    return range(0, TEAM_SIZE) if side is Side.LEFT else range(TEAM_SIZE, SLOTS)


def slot_label(slot: int) -> str:
    """사람이 읽는 칸 이름. 왼쪽 첫 칸은 L1, 오른쪽 끝 칸은 R5."""
    return f"{'L' if side_of(slot) is Side.LEFT else 'R'}{slot % TEAM_SIZE + 1}"


# ---------------------------------------------------------------- 화면에서 읽은 값


class SlotState(Base):
    """상단 한 칸에서 읽은 값."""

    hero: str | None = None
    """영웅 id (heroes.json의 key)."""
    ult: int | None = Field(None, ge=0, le=100)
    """궁극기 충전 %. 100이면 사용 가능."""
    ult_active: bool = False
    """궁극기를 쓰는 중. 이미 써 버린 것이므로 ult는 0이다."""
    hp: float | None = Field(None, ge=0, le=1)
    """남은 체력 비율. 방어구, 보호막, 추가 체력을 포함한다."""
    armor: float = Field(0.0, ge=0, le=1)
    """hp 가운데 방어구가 차지하는 만큼. 맞을 때 피해가 줄어든다."""
    shield: float = Field(0.0, ge=0, le=1)
    """hp 가운데 보호막. 한동안 맞지 않으면 저절로 찬다."""
    over: float = Field(0.0, ge=0, le=1)
    """hp 가운데 추가 체력. 능력으로 잠깐 생기고 치유되지 않는다."""
    hp_max: int | None = Field(None, gt=0)
    """체력바 칸 수로 계산한 최대 체력. 추가 체력이 바를 늘리는 영웅은 그동안 커진다."""
    alive: bool | None = None
    seen: bool = True
    """이 화면에서 직접 읽었는가. 확대 편집으로 화면 밖에 나간 칸은 직전 값을 이어 쓰고 False로 둔다."""


class CenterState(Base):
    """화면 위 가운데에서 읽은 값."""

    objective: str | None = None
    clock_left: float | None = None
    clock_right: float | None = None
    score_left: int | None = None
    score_right: int | None = None
    progress_left: str | None = None
    progress_right: str | None = None
    owner: Side | None = None
    """점령전에서 지금 거점을 차지한 팀."""
    opens_in: float | None = None
    """다음 거점이 열릴 때까지 남은 시간(초)."""
    overtime: bool = False


class FrameState(Base):
    """한 시점의 화면 전체."""

    t: float = Field(ge=0)
    hud: bool = True
    """상단 10칸이 보이는가. 광고나 중계석 화면이면 False."""
    slots: list[SlotState] = Field(default_factory=list)
    pov: int | None = Field(None, ge=0, lt=SLOTS)
    """시점 주인의 칸."""
    alive_left: int | None = Field(None, ge=0, le=TEAM_SIZE)
    alive_right: int | None = Field(None, ge=0, le=TEAM_SIZE)
    center: CenterState | None = None
    zoom: float = 1.0
    """편집으로 확대된 배율. 평소 화면은 1."""
    jump: bool = False
    """컷 편집이나 되감기로 바로 앞 화면과 경기 시간이 이어지지 않는가."""
    paused: bool = False
    """코치가 화면을 멈춰 둔 채 설명하는 중인가. 이 동안 영상은 흘러도 경기는 흐르지 않는다."""

    @field_validator("slots")
    @classmethod
    def _ten_or_none(cls, v: list[SlotState]) -> list[SlotState]:
        if v and len(v) != SLOTS:
            raise ValueError(f"칸은 {SLOTS}개이거나 비어 있어야 합니다: {len(v)}개")
        return v

    def slot(self, i: int) -> SlotState:
        return self.slots[i] if self.slots else SlotState()


class Roster(Base):
    """선수 이름과 팀 이름. 경기가 바뀌면 새로 만든다."""

    start: float = Field(ge=0)
    end: float
    names: list[str | None] = Field(default_factory=lambda: [None] * SLOTS)
    team_left: str | None = None
    team_right: str | None = None

    @field_validator("names")
    @classmethod
    def _ten(cls, v: list[str | None]) -> list[str | None]:
        if len(v) != SLOTS:
            raise ValueError(f"이름은 {SLOTS}개여야 합니다: {len(v)}개")
        return v


# ---------------------------------------------------------------- 시점


class ViewKind(str, Enum):
    FIRST_PERSON = "first_person"
    THIRD_PERSON = "third_person"
    FREE = "free"
    """HUD는 보이지만 특정 선수를 따라가지 않는 화면."""
    NO_GAME = "no_game"
    """중계석, 광고, 메뉴."""
    UNKNOWN = "unknown"


VIEW_KO = {
    ViewKind.FIRST_PERSON: "1인칭",
    ViewKind.THIRD_PERSON: "3인칭",
    ViewKind.FREE: "자유 시점",
    ViewKind.NO_GAME: "경기 화면 아님",
    ViewKind.UNKNOWN: "시점 모름",
}


class Span(Base):
    start: float = Field(ge=0)
    end: float

    @model_validator(mode="after")
    def _order(self) -> "Span":
        if self.end < self.start:
            raise ValueError(f"끝({self.end})이 시작({self.start})보다 빠릅니다")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start

    def contains(self, t: float) -> bool:
        return self.start <= t < self.end


class ViewSpan(Span):
    """같은 시점이 이어진 구간."""

    kind: ViewKind = ViewKind.UNKNOWN
    pov: int | None = Field(None, ge=0, lt=SLOTS)


# ---------------------------------------------------------------- 사건과 구간


class EventType(str, Enum):
    DEATH = "death"
    RESPAWN = "respawn"
    ULT_READY = "ult_ready"
    ULT_USED = "ult_used"
    HERO_SWAP = "hero_swap"
    BIG_DAMAGE = "big_damage"
    FIGHT_START = "fight_start"
    FIGHT_END = "fight_end"
    OBJECTIVE = "objective"
    CAPTURE = "capture"
    SCORE = "score"


EVENT_KO = {
    EventType.DEATH: "사망",
    EventType.RESPAWN: "복귀",
    EventType.ULT_READY: "궁극기 준비",
    EventType.ULT_USED: "궁극기 사용",
    EventType.HERO_SWAP: "영웅 교체",
    EventType.BIG_DAMAGE: "큰 피해",
    EventType.FIGHT_START: "교전 시작",
    EventType.FIGHT_END: "교전 끝",
    EventType.OBJECTIVE: "목표 변경",
    EventType.CAPTURE: "거점 점령",
    EventType.SCORE: "점수 변경",
}


class StatusKind(str, Enum):
    STUN = "stun"
    SLEEP = "sleep"
    ANTIHEAL = "antiheal"
    BOOST = "boost"
    """피해 강화. 나머지와 달리 이로운 효과다."""


HELD_KO = {StatusKind.STUN: "기절", StatusKind.SLEEP: "수면", StatusKind.ANTIHEAL: "치유 차단", StatusKind.BOOST: "강화"}


def held_ko(kind: StatusKind, by: int | None = None) -> str:
    """상태의 이름. 준 사람을 아는 강화는 나노 강화제다."""
    return "나노 강화제" if kind is StatusKind.BOOST and by is not None else HELD_KO[kind]


class Event(Base):
    id: str
    t: float = Field(ge=0)
    type: EventType
    slot: int | None = Field(None, ge=0, lt=SLOTS)
    side: Side | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(1.0, ge=0, le=1)


class SegmentKind(str, Enum):
    FIGHT = "fight"
    NEUTRAL = "neutral"
    NO_GAME = "no_game"


SEGMENT_KO = {
    SegmentKind.FIGHT: "교전",
    SegmentKind.NEUTRAL: "정비",
    SegmentKind.NO_GAME: "경기 화면 아님",
}


class Segment(Span):
    """교전, 정비처럼 성격이 같은 구간."""

    id: str
    kind: SegmentKind
    winner: Side | None = None
    events: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- 해설


class CommentaryKind(str, Enum):
    CALL = "call"
    """지금 무슨 일이 벌어지는지."""
    COACH = "coach"
    """무엇을 해야 하는지."""


KIND_KO = {CommentaryKind.CALL: "해설", CommentaryKind.COACH: "코칭"}


class CommentarySource(str, Enum):
    MODEL = "model"
    RULE = "rule"
    HUMAN = "human"


class CommentaryItem(Span):
    id: str
    kind: CommentaryKind
    text: str
    target_slot: int | None = Field(None, ge=0, lt=SLOTS)
    side: Side | None = None
    segment: str | None = None
    evidence: list[str] = Field(default_factory=list)
    """근거가 된 사건의 id."""
    source: CommentarySource = CommentarySource.MODEL
    issues: list[str] = Field(default_factory=list)
    """사실 검사에서 걸린 점. 비어 있으면 통과."""


# ---------------------------------------------------------------- 해설 모델에 넣는 상황


class SituationPlayer(Base):
    slot: int = Field(ge=0, lt=SLOTS)
    name: str | None = None
    hero: str | None = None
    ult: int | None = None
    ult_active: bool = False
    hp: int | None = None
    """남은 체력 %. 아래 세 가지를 포함한다."""
    armor: int = 0
    """남은 방어구. %가 아니라 체력 수치다."""
    shield: int = 0
    over: int = 0
    hp_max: int | None = None
    alive: bool | None = None


class SituationStatus(Base):
    """기절, 수면, 치유 차단에 걸리거나 강화된 일."""

    ago: float = Field(ge=0)
    """걸린 때가 기준 시각보다 몇 초 전인지."""
    length: float = Field(ge=0)
    """이어진 시간(초). 아직 풀리지 않았으면 지금까지의 시간."""
    slot: int = Field(ge=0, lt=SLOTS)
    kind: StatusKind
    now: bool = False
    """아직 풀리지 않았는가."""
    by: int | None = Field(None, ge=0, lt=SLOTS)
    """나노 강화제를 준 선수."""


class SituationEvent(Base):
    ago: float = Field(ge=0)
    """기준 시각보다 몇 초 전인지."""
    type: EventType
    slot: int | None = None
    side: Side | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class Situation(Base):
    """해설 모델의 입력. 학습 때와 실행 때 같은 코드로 만들고 같은 글로 바꾼다."""

    t: float = Field(ge=0)
    window: float = Field(20.0, gt=0)
    phase: SegmentKind = SegmentKind.NEUTRAL
    view: ViewKind = ViewKind.UNKNOWN
    pov: int | None = None
    objective: str | None = None
    clock_left: float | None = None
    clock_right: float | None = None
    progress_left: str | None = None
    progress_right: str | None = None
    score_left: int | None = None
    score_right: int | None = None
    owner: Side | None = None
    opens_in: float | None = None
    overtime: bool = False
    stale: float = 0.0
    """HUD 값이 몇 초 전 것인지. 지금 화면에 HUD가 보이면 0."""
    team_left: str | None = None
    team_right: str | None = None
    alive_left: int | None = None
    alive_right: int | None = None
    players: list[SituationPlayer] = Field(default_factory=list)
    events: list[SituationEvent] = Field(default_factory=list)
    statuses: list[SituationStatus] | None = None
    """window 안의 기절, 수면, 치유 차단. 읽지 않은 분석이면 None."""
    target_slot: int | None = None
    frame_times: list[float] = Field(default_factory=list)
    """함께 보여줄 장면의 시각. 최대 3장."""

    @field_validator("frame_times")
    @classmethod
    def _max3(cls, v: list[float]) -> list[float]:
        if len(v) > 3:
            raise ValueError("장면은 3장까지만 넣습니다")
        return v


# ---------------------------------------------------------------- 분석 결과


class VideoInfo(Base):
    name: str
    path: str
    fingerprint: str
    duration: float
    width: int
    height: int
    fps: float


class HealthSlot(Base):
    """선수 한 명의 체력. 값이 바뀐 순간만 적는다."""

    at: list[int] = Field(default_factory=list)
    """바뀐 시각. 1/hz초를 1로 센다."""
    hp: list[int] = Field(default_factory=list)
    """그때부터의 체력 (천분율). 죽어 있으면 0, 모르면 -1."""
    pools: list[tuple[int, int, int]] = Field(default_factory=list)
    """그때부터의 (방어구, 보호막, 추가 체력) (천분율). 체력 종류를 나누지 않던 때의 결과에는 비어 있다."""
    full: list[int] = Field(default_factory=list)
    """그때부터의 최대 체력. 추가 체력이 있으면 그만큼 크다. 모르면 0이고, 예전에 분석한 결과에는 비어 있다."""

    @model_validator(mode="after")
    def _pairs(self) -> "HealthSlot":
        if len(self.at) != len(self.hp) or any(x and len(x) != len(self.hp) for x in (self.pools, self.full)):
            raise ValueError("체력의 시각과 값의 개수가 다릅니다")
        return self


class _Changes(Base):
    """값이 바뀐 때만 적는 기록. at은 초이고 늘 커진다."""

    at: list[float] = Field(default_factory=list)

    def _find(self, t: float) -> int:
        return bisect_right(self.at, t) - 1


class ValueLine(_Changes):
    """화면에 적힌 숫자 하나의 기록."""

    value: list[int] = Field(default_factory=list)
    """그때부터의 값. 모르면 -1."""

    def get(self, t: float) -> int | None:
        k = self._find(t)
        return self.value[k] if k >= 0 and self.value[k] >= 0 else None


class HealthLine(_Changes):
    """1인칭 화면 왼쪽 아래에 적힌 체력의 기록."""

    now: list[int] = Field(default_factory=list)
    """그때부터의 체력. 모르면 -1."""
    full: list[int] = Field(default_factory=list)

    def get(self, t: float) -> tuple[int, int] | None:
        k = self._find(t)
        return (self.now[k], self.full[k]) if k >= 0 and self.now[k] >= 0 else None


class WeaponCharge(ValueLine):
    """무기에 모인 충전량. 지금은 소전의 레일건뿐이다(0~100, 궁극기를 쓰는 동안 150까지)."""

    slot: int = Field(ge=0, lt=SLOTS)
    hero: str
    name: str


class StatusSpan(Base):
    """선수가 기절하거나 잠들었거나 치유를 받지 못하거나 강화된 동안."""

    start: float = Field(ge=0)
    end: float = Field(ge=0)
    slot: int = Field(ge=0, lt=SLOTS)
    kind: StatusKind
    by: int | None = Field(None, ge=0, lt=SLOTS)
    """강화해 준 선수. 같은 팀 아나가 바로 앞에 궁극기를 썼을 때만 적는다."""


class SkillUse(Base):
    """선수가 스킬을 쓴 때. 한 시점만 분석한 결과에는 1인칭으로 보고 있던 선수의 칸과 재사용 대기시간만 있다."""

    t: float = Field(ge=0)
    slot: int = Field(ge=0, lt=SLOTS)
    tile: int | None = Field(None, ge=0)
    """화면 오른쪽 아래 스킬 칸. 왼쪽부터 0. 이름을 알면 비워 둔다."""
    cooldown: float | None = Field(None, gt=0)
    """어림한 재사용 대기시간(초)."""
    hero: str | None = None
    skill: str | None = None
    """'영웅__번호'."""
    name: str | None = None
    until: float | None = None
    """켜 두는 스킬이 꺼진 때."""
    back: float | None = None
    """다시 쓸 수 있게 된 때."""
    left: int | None = None
    """충전식이면 쓰고 난 뒤 남은 횟수."""
    gains: list[float] = Field(default_factory=list)
    """충전식이면 다음에 쓰기 전까지 횟수가 하나씩 늘어난 때."""
    moves: list[tuple[float, float]] = Field(default_factory=list)
    """맞히면 줄어드는 특전이나 여우길로 대기시간이 도중에 줄었으면 (그때부터, 끝나는 때)들."""


class KitSkill(Base):
    """영웅의 스킬 칸에 보인 스킬. 한 번도 쓰지 않은 것도 있다."""

    hero: str
    skill: str
    """'영웅__번호'."""
    name: str | None = None
    charges: int | None = None
    """충전식이면 다 찼을 때의 횟수."""


class Heard(Base):
    """이 시점의 소리에서 들린 것 같은 스킬. 누가 썼는지는 소리만으로 확실하지 않아 확률로 둔다."""

    t: float = Field(ge=0)
    skill: str
    """'영웅__번호'."""
    other: float = Field(ge=0, le=1)
    """나 아닌 누군가가 썼을 확률."""
    enemy: float = Field(ge=0, le=1)
    """적이 썼을 확률."""


class PerkPick(Base):
    """선수가 특전을 고른 것."""

    t: float = Field(ge=0)
    """화면에서 처음 보인 때. 고른 때보다 조금 늦을 수 있다."""
    slot: int = Field(ge=0, lt=SLOTS)
    hero: str
    perk: str
    name: str | None = None
    major: bool = False
    until: float | None = None
    """경기나 공수가 바뀌어 초기화된 때. 끝까지 남았거나 모르면 None."""


class HealthTrack(Base):
    """화면에 부드럽게 보여주려고 촘촘하게 읽은 체력. 사건과 해설은 frames의 체력을 쓴다."""

    hz: float = Field(gt=0)
    slots: list[HealthSlot] = Field(min_length=SLOTS, max_length=SLOTS)

    def at(self, t: float, slot: int) -> float | None:
        """남은 비율. 0이면 죽어 있다. 모르면 None이고, 그때는 frames의 값을 쓴다."""
        k = self._find(t, slot)
        return None if k is None else self.slots[slot].hp[k] / 1000

    def pools(self, t: float, slot: int) -> tuple[float, float, float] | None:
        """(방어구, 보호막, 추가 체력)의 비율. 체력을 모르거나 종류를 나누지 않은 결과면 None."""
        k, x = self._find(t, slot), self.slots[slot].pools
        return None if k is None or not x else tuple(v / 1000 for v in x[k])

    def full(self, t: float, slot: int) -> int | None:
        """추가 체력까지 더한 최대 체력. 모르면 None이고, 그때는 frames의 값을 쓴다."""
        k, x = self._find(t, slot), self.slots[slot].full
        return None if k is None or not x else x[k] or None

    @property
    def widened(self) -> bool:
        """추가 체력을 최대 체력에 더한 결과인가."""
        return any(x.full for x in self.slots)

    @property
    def split(self) -> bool:
        """체력 종류까지 읽은 결과인가."""
        return any(x.pools for x in self.slots)

    def _find(self, t: float, slot: int) -> int | None:
        x = self.slots[slot]
        k = bisect_right(x.at, int(t * self.hz + 1e-6)) - 1
        return k if k >= 0 and x.hp[k] >= 0 else None


class AnalysisResult(Base):
    """영상 하나를 분석한 결과. 클라이언트가 저장하고 화면에 보여준다."""

    schema_version: int = SCHEMA_VERSION
    video: VideoInfo
    created_at: str = Field(default_factory=lambda: now_iso())
    model_version: str | None = None
    sample_hz: float = 2.0
    hud_fit: dict[str, Any] | None = None
    rosters: list[Roster] = Field(default_factory=list)
    frames: list[FrameState] = Field(default_factory=list)
    health: HealthTrack | None = None
    """예전에 분석한 결과에는 없다."""
    views: list[ViewSpan] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    skills: list[SkillUse] = Field(default_factory=list)
    """확실히 읽은 스킬 사용만. 예전에 분석한 결과에는 없다."""
    perks: list[PerkPick] = Field(default_factory=list)
    kits: list[KitSkill] = Field(default_factory=list)
    charges: list[WeaponCharge] = Field(default_factory=list)
    """무기 충전량. 그 선수의 1인칭 화면에서만 읽을 수 있다."""
    heard: list[Heard] | None = None
    """소리로 들린 스킬. 1인칭 모델이 적의 스킬을 어림할 때 쓴다. 소리를 듣지 않은 결과는 None."""
    povs: int | None = Field(None, ge=1)
    """여러 선수의 시점을 합쳐 만든 결과면 그 수. 선수가 바뀐 경기면 열보다 많다. 스킬과 특전은 추론이 아니라 화면에서 읽은 값이다."""
    statuses: list[StatusSpan] | None = None
    """기절, 수면, 치유 차단. 시작한 순서대로다. 이것을 읽지 않던 때의 결과는 None."""
    killers_known: int | None = Field(None, ge=0)
    """킬로그에서 누가 잡았는지 읽은 사망의 수. 킬로그를 읽지 않던 때의 결과는 None."""
    segments: list[Segment] = Field(default_factory=list)
    commentary: list[CommentaryItem] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    """사용자에게 알려야 할 점. 예: 일부 구간은 HUD를 읽지 못함."""

    def save(self, path: Path) -> None:
        write_text_atomic(path, self.model_dump_json())

    @classmethod
    def load(cls, path: Path) -> "AnalysisResult":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        v = raw.get("schema_version")
        if v != SCHEMA_VERSION:
            raise SchemaError(f"분석 결과의 규격 버전이 다릅니다 (파일 {v}, 프로그램 {SCHEMA_VERSION})")
        return cls.model_validate(raw)

    # 아래는 화면과 해설 엔진이 함께 쓰는 조회 함수

    def statuses_at(self, t: float, slot: int) -> list[StatusSpan]:
        return [x for x in self.statuses or [] if x.slot == slot and x.start <= t < x.end]

    def charge_at(self, t: float, slot: int) -> int | None:
        """무기 충전량. 모르거나 그런 무기가 없으면 None."""
        return next((v for x in self.charges if x.slot == slot and (v := x.get(t)) is not None), None)

    def frame_at(self, t: float) -> FrameState | None:
        """t 시점이나 그 직전에 읽은 상태."""
        lo, hi = 0, len(self.frames)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.frames[mid].t <= t + 1e-6:
                lo = mid + 1
            else:
                hi = mid
        return self.frames[lo - 1] if lo else None

    def view_at(self, t: float) -> ViewSpan | None:
        return next((v for v in self.views if v.contains(t)), None)

    def segment_at(self, t: float) -> Segment | None:
        return next((s for s in self.segments if s.contains(t)), None)

    def roster_at(self, t: float) -> Roster | None:
        hit = next((r for r in self.rosters if r.start <= t < r.end), None)
        return hit or (self.rosters[-1] if self.rosters and t >= self.rosters[-1].end else None)

    def event(self, event_id: str) -> Event | None:
        return next((e for e in self.events if e.id == event_id), None)

    def commentary_at(self, t: float) -> list[CommentaryItem]:
        return [c for c in self.commentary if c.contains(t)]

    def pauses(self) -> list[tuple[float, float]]:
        """화면이 멈춰 있던 구간들."""
        out: list[tuple[float, float]] = []
        for a, b in zip(self.frames, self.frames[1:]):
            if a.paused and b.paused:
                out = [*out[:-1], (out[-1][0], b.t)] if out and out[-1][1] == a.t else [*out, (a.t, b.t)]
        return out

    def played(self, t: float) -> float:
        """영상 처음부터 t까지 경기가 실제로 흐른 시간. 멈춰 둔 동안은 세지 않는다."""
        return t - sum(min(t, b) - a for a, b in self.pauses() if a < t)

    def back(self, t: float, seconds: float) -> float:
        """t보다 경기 시간으로 seconds만큼 앞선 영상 시각. 멈춰 둔 구간은 건너뛴다."""
        for a, b in reversed([p for p in self.pauses() if p[0] < t]):
            run = t - min(t, b)
            if seconds <= run:
                break
            t, seconds = a, seconds - run
        return t - seconds


# ---------------------------------------------------------------- 학습 자료와 승인


class SourceKind(str, Enum):
    BROADCAST = "broadcast"
    COACHING = "coaching"
    OWN = "own"


SOURCE_KO = {SourceKind.BROADCAST: "중계", SourceKind.COACHING: "코칭", SourceKind.OWN: "직접 입력"}


class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    OUTDATED = "outdated"
    """예전에는 맞았지만 패치로 틀려진 내용."""


STATUS_KO = {
    ReviewStatus.PENDING: "검수 전",
    ReviewStatus.APPROVED: "승인",
    ReviewStatus.REJECTED: "버림",
    ReviewStatus.OUTDATED: "지금은 틀린 정보",
}


class Approval(Base):
    status: ReviewStatus = ReviewStatus.PENDING
    content_hash: str | None = None
    decided_at: str | None = None
    note: str | None = None


class TrainingExample(Base):
    """상황 하나와 그에 대한 사람의 해설 한 덩어리."""

    id: str
    source_video: str
    source_kind: SourceKind
    season: str | None = None
    language: str = "ko"
    start: float = Field(ge=0)
    end: float
    kind: CommentaryKind
    situation: Situation
    text: str
    raw_text: str | None = None
    """받아쓴 그대로의 글. 고치기 전과 비교할 때만 쓴다."""
    approval: Approval = Field(default_factory=Approval)

    def content_hash(self) -> str:
        """학습에 실제로 쓰이는 내용의 해시. 승인 뒤에 바뀌면 값이 달라진다.

        기본값인 항목은 빼고 센다. 그래야 나중에 항목이 새로 생겨도 이미 승인한 문장이 그대로 남는다.
        """
        used = {
            "language": self.language,
            "kind": self.kind.value,
            "text": self.text,
            "situation": self.situation.model_dump(mode="json", exclude_defaults=True),
            "season": self.season,
            "source_kind": self.source_kind.value,
            "source_video": self.source_video,
        }
        return sha256_json(used)

    def approve(self, note: str | None = None) -> None:
        if not self.text.strip():
            raise ValueError("빈 문장은 승인할 수 없습니다")
        self.approval = Approval(
            status=ReviewStatus.APPROVED, content_hash=self.content_hash(), decided_at=now_iso(), note=note
        )

    def decide(self, status: ReviewStatus, note: str | None = None) -> None:
        if status is ReviewStatus.APPROVED:
            self.approve(note)
        else:
            self.approval = Approval(status=status, decided_at=now_iso(), note=note)

    def trainable(self) -> bool:
        """승인됐고, 승인한 뒤 내용이 바뀌지 않았을 때만 참."""
        a = self.approval
        return a.status is ReviewStatus.APPROVED and a.content_hash == self.content_hash()


class UnapprovedDataError(RuntimeError):
    """승인하지 않은 자료가 학습에 섞이려 할 때."""


def require_trainable(examples: list[TrainingExample]) -> list[TrainingExample]:
    """학습 직전의 마지막 관문. 하나라도 문제가 있으면 전부 멈춘다."""
    bad = [e for e in examples if not e.trainable()]
    if bad:
        changed = [e.id for e in bad if e.approval.status is ReviewStatus.APPROVED]
        waiting = [e.id for e in bad if e.approval.status is not ReviewStatus.APPROVED]
        parts = []
        if waiting:
            parts.append(f"승인되지 않은 자료 {len(waiting)}건 (예: {', '.join(waiting[:3])})")
        if changed:
            parts.append(f"승인한 뒤 내용이 바뀐 자료 {len(changed)}건 (예: {', '.join(changed[:3])})")
        raise UnapprovedDataError("학습에 쓸 수 없는 자료가 있어 멈췄습니다. " + ", ".join(parts))
    return examples


# ---------------------------------------------------------------- 도우미


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    """쓰다가 꺼져도 원래 파일이 깨지지 않게, 옆에 쓴 뒤 바꿔 놓는다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)

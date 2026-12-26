"""시험에 쓰는 가짜 분석 결과와 가짜 해설 모델."""

from __future__ import annotations

import threading
from pathlib import Path

from owc_core.commentary.server import PRESETS, LlmError
from owc_core.fixtures.demo import demo_analysis
from owc_core.schema import AnalysisResult, CenterState, CommentaryItem, CommentaryKind, CommentarySource, Event, EventType, Roster, Side


def rich_result(video: Path | None = None) -> AnalysisResult:
    """화면에 나올 수 있는 모든 상태가 한 번씩 들어 있는 1분짜리 결과."""
    r = demo_analysis(video)
    for f in r.frames:
        if not f.hud:
            continue
        if 4 <= f.t < 7:  # 못 읽은 값
            f.slots[7] = f.slots[7].model_copy(update={"hero": None, "ult": None})
            f.slots[8] = f.slots[8].model_copy(update={"hp": None, "hp_max": None, "alive": None, "ult": None})
            f.center = None
        if 8 <= f.t < 11:  # 확대 편집
            f.zoom = 1.6
            for s in (0, 1, 8, 9):
                f.slots[s] = f.slots[s].model_copy(update={"seen": False})
        if 34 <= f.t < 37:  # 위에서 내려다본 맵
            f.hud, f.slots, f.center, f.pov, f.alive_left, f.alive_right = False, [], None, None, None, None
        if 38 <= f.t < 40:
            f.paused = True
        f.jump = f.t == 41.0
        if f.t >= 41:  # 점령전 점수판
            f.center = CenterState(
                score_left=1, score_right=0, progress_left="62%", progress_right=f"{min(int(f.t) - 20, 99)}%",
                owner=Side.LEFT if 44 <= f.t < 52 else Side.RIGHT if f.t >= 52 else None,
                opens_in=44 - f.t if f.t < 44 else None, overtime=f.t >= 57,
            )
    r.events += [
        Event(id="x1", t=44.0, type=EventType.CAPTURE, side=Side.LEFT), Event(id="x2", t=52.0, type=EventType.CAPTURE, side=Side.RIGHT),
        Event(id="x3", t=41.0, type=EventType.SCORE, data={"left": 1, "right": 0}, confidence=0.6),
    ]
    r.events.sort(key=lambda e: e.t)
    r.notes = ["궁극기 % 인식 모델이 없어 궁극기 상태가 비어 있습니다", "컷 편집이나 되감기로 경기 시간이 끊긴 곳이 1군데 있습니다"]
    r.commentary = sorted([c for c in r.commentary if c.kind is CommentaryKind.CALL] + coach_items(), key=lambda c: c.start)
    return r


def coach_items() -> list[CommentaryItem]:
    lines = [
        (7.0, 2, "지금은 거리를 벌리고 높은 곳에서 각을 잡으세요. 상대 전방이 먼저 들어오면 그때 측면을 노리면 됩니다.", CommentarySource.MODEL, []),
        (18.5, 5, "교전이 시작됐습니다. 방벽을 아끼고 팀이 자리를 잡을 때까지 버티세요.", CommentarySource.RULE, ["인원수가 다릅니다: '3대5', 실제 5대5"]),
        (32.5, 5, "부활했으니 팀과 모여서 다시 들어가세요.", CommentarySource.MODEL, []),
        (42.0, 0, "거점이 곧 열립니다. 먼저 올라가 자리를 잡으세요.", CommentarySource.MODEL, []),
        (50.0, 0, "우리 팀이 2명 적습니다. 싸우지 말고 물러나 팀원이 돌아오기를 기다리세요.", CommentarySource.RULE, []),
    ]
    return [
        CommentaryItem(id=f"k{i}", start=t, end=t + 6, kind=CommentaryKind.COACH, text=text, target_slot=slot, source=src, issues=issues)
        for i, (t, slot, text, src, issues) in enumerate(lines)
    ]


def long_result(minutes: int = 15, events: int = 500) -> AnalysisResult:
    """1분짜리 가상 경기를 이어 붙인 긴 결과."""
    one, out = rich_result(), rich_result()
    out.frames, out.views, out.segments, out.events, out.commentary = [], [], [], [], []
    for m in range(minutes):
        add = m * 60.0
        shift = lambda x: {"start": x.start + add, "end": x.end + add}  # noqa: B023, E731
        out.frames += [f.model_copy(update={"t": f.t + add}) for f in one.frames]
        out.views += [v.model_copy(update=shift(v)) for v in one.views]
        out.segments += [
            s.model_copy(update={**shift(s), "id": f"{m}{s.id}", "events": [f"{m}{e}" for e in s.events]}) for s in one.segments
        ]
        out.events += [e.model_copy(update={"id": f"{m}{e.id}", "t": e.t + add}) for e in one.events]
        out.commentary += [c.model_copy(update={**shift(c), "id": f"{m}{c.id}"}) for c in one.commentary]
    extra = events - len(out.events)
    kinds = [EventType.ULT_READY, EventType.RESPAWN, EventType.BIG_DAMAGE, EventType.DEATH]
    for k in range(max(extra, 0)):
        t = (k + 0.5) * minutes * 60 / extra
        side = Side.LEFT if k % 10 < 5 else Side.RIGHT
        out.events.append(Event(id=f"z{k}", t=t, type=kinds[k % 4], slot=k % 10, side=side, data={"before": 0.9, "after": 0.3}))
    out.events.sort(key=lambda e: e.t)
    out.video.duration = minutes * 60.0
    out.rosters = [Roster(start=0, end=minutes * 60.0, names=list(one.rosters[0].names))]
    return out


class FakeServer:
    """LlamaServer 대신 쓰는 가짜. answers가 예외면 그대로 던진다."""

    made: list["FakeServer"] = []

    def __init__(self, model, mmproj=None, preset=None, answers=("차분하게 자리를 지키고 있습니다.",), fail=None, wait: threading.Event | None = None):
        self.model, self.mmproj, self.preset = model, mmproj, preset
        self.answers, self.fail, self.wait = answers, fail, wait
        self.running, self.calls, self.stops = False, 0, 0
        FakeServer.made.append(self)

    def start(self, timeout=150.0, cancel=None):
        if self.fail:
            raise LlmError(self.fail)
        self.preset = self.preset or PRESETS[0]
        self.running = True

    def chat(self, messages, **_kw):
        self.calls += 1
        if self.wait:
            self.wait.wait(10)
        if not self.running:
            raise LlmError("꺼졌습니다")
        a = self.answers[(self.calls - 1) % len(self.answers)]
        if isinstance(a, Exception):
            raise a
        return a

    def stop(self):
        self.running = False
        self.stops += 1
        if self.wait:
            self.wait.set()

    @classmethod
    def called(cls) -> bool:
        """가장 최근에 켠 서버가 첫 질문을 받았는가."""
        return bool(cls.made) and cls.made[-1].calls > 0

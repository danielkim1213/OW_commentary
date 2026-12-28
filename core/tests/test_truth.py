"""여러 시점을 합친 정답지를 각 영상의 결과로 바꾸기."""

from owc_core.schema import SLOTS, AnalysisResult, CenterState, Event, EventType, FrameState, Roster, VideoInfo
from owc_core.truth import MatchTruth, PlayerTruth, result_for


def info() -> VideoInfo:
    return VideoInfo(name="v.mp4", path="v.mp4", fingerprint="f", duration=40, width=1920, height=1080, fps=60)


def test_objective_is_turned_for_the_other_team():
    names = [f"P{i}" for i in range(SLOTS)]
    m = MatchTruth(title="x", rosters=[Roster(start=0, end=40, names=names)], players=[PlayerTruth(name=n, video=f"{n}.mp4") for n in names])
    base = AnalysisResult(
        video=info().model_copy(update={"name": "P0.mp4"}), rosters=m.rosters,
        frames=[FrameState(t=0, center=CenterState(objective="STOP THE PAYLOAD")), FrameState(t=5, center=CenterState(objective="ROUND COMPLETE"))],
        events=[Event(id="o", t=1, type=EventType.OBJECTIVE, data={"before": "STOP THE PAYLOAD", "after": "ESCORT THE PAYLOAD"})],
    )
    same, other = (result_for(m, base, who, info()) for who in ("P3", "P7"))
    assert [f.center.objective for f in same.frames] == ["STOP THE PAYLOAD", "ROUND COMPLETE"]
    assert [f.center.objective for f in other.frames] == ["ESCORT THE PAYLOAD", "ROUND COMPLETE"]
    assert other.events[0].data == {"before": "ESCORT THE PAYLOAD", "after": "STOP THE PAYLOAD"}

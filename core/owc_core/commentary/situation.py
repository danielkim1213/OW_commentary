"""분석 결과에서 한 시점의 상황을 뽑는다."""

from __future__ import annotations

from ..schema import (
    AnalysisResult, EventType, SegmentKind, Situation, SituationEvent, SituationPlayer, SituationStatus, SlotState, ViewKind, SLOTS,
)

WINDOW = 20.0
MIN_VIEW = 4.0
"""이보다 짧게 스친 시점의 선수는 코칭하지 않는다."""
CUT = 0.5
"""시점이 바뀌는 순간의 화면은 흐리거나 섞여 있어 이만큼은 쓰지 않는다."""
STALE = 20.0
"""HUD가 안 보이는 화면(위에서 내려다본 맵 등)에서는 이 시간 안의 마지막 값을 이어 쓴다."""
SEEN = (ViewKind.FIRST_PERSON, ViewKind.THIRD_PERSON, ViewKind.FREE)
"""모델에 장면을 보여줄 화면. 자유 시점은 선수들의 위치가 보여서 코칭에 도움이 된다."""
SKIP = {EventType.FIGHT_START, EventType.FIGHT_END}


def _pools(s: SlotState) -> dict[str, int]:
    """방어구, 보호막, 추가 체력의 남은 수치. 화면에서 재는 값이라 5 단위로 적는다."""
    return {k: round(getattr(s, k) * s.hp_max / 5) * 5 for k in ("armor", "shield", "over")} if s.hp_max and s.alive else {}


def pick_frames(r: AnalysisResult, t: float, count: int = 3, gap: float = 1.6) -> list[float]:
    """모델에 보여줄 장면의 시각. t에서 끝나며 같은 시점 안에서만 고른다. 멈춘 화면은 한 번만 보여준다."""
    v = r.view_at(max(t - 0.05, 0.0))
    if v is None or v.kind not in SEEN:
        return []
    lo, hi = max(v.start, last_jump(r, t)) + CUT, min(t, v.end - CUT)
    return [round(x, 2) for x in sorted(r.back(hi, k * gap) for k in range(count)) if x >= lo]


def last_jump(r: AnalysisResult, t: float) -> float:
    """t 이전에 컷 편집이나 되감기로 경기 시간이 끊긴 마지막 시각. 없으면 0."""
    return max((f.t for f in r.frames if f.jump and f.t <= t), default=0.0)


def coach_slot(r: AnalysisResult, t: float) -> int | None:
    """지금 코칭할 수 있는 선수. 한 선수의 시점이 충분히 이어졌고 살아 있을 때만."""
    v = r.view_at(t)
    if v is None or v.pov is None or v.duration < MIN_VIEW or v.kind not in (ViewKind.FIRST_PERSON, ViewKind.THIRD_PERSON):
        return None
    f = r.frame_at(t)
    return v.pov if f and f.hud and f.slot(v.pov).alive is not False else None


def build_situation(
    r: AnalysisResult, t: float, *, window: float = WINDOW, target_slot: int | None = None, frames: int = 3
) -> Situation | None:
    """t 시점까지의 정보만 담는다. 그 뒤에 일어난 일은 넣지 않는다. 경기 화면이 아니면 None.

    window와 사건의 시각은 경기 시간으로 센다. 코치가 화면을 멈추고 1분을 설명해도 직전의 사건은 그대로 직전이다.
    """
    f, stale = r.frame_at(t), 0.0
    if f is None or not f.hud:
        f = next((x for x in reversed(r.frames) if x.t <= t and x.hud), None)
        stale = round(r.played(t) - r.played(f.t), 1) if f else STALE + 1
        if stale > STALE:
            return None
    ro, view, seg = r.roster_at(t), r.view_at(t), r.segment_at(t)
    c = f.center
    players = [
        SituationPlayer(
            slot=i, name=ro.names[i] if ro else None, hero=s.hero, ult=s.ult, ult_active=s.ult_active,
            hp=None if s.hp is None else round(s.hp * 100), alive=s.alive, hp_max=s.hp_max, **_pools(s),
        )
        for i, s in ((i, f.slot(i)) for i in range(SLOTS))
    ]
    # 끊기기 전의 사건은 언제 일어난 일인지 알 수 없다. 되감기였다면 오히려 나중에 일어날 일이다
    since, now = last_jump(r, t), r.played(t)
    recent = [(max(now - r.played(e.t), 0.0), e) for e in r.events if since <= e.t <= t and e.type not in SKIP and e.confidence >= 0.5]
    events = [
        SituationEvent(ago=round(ago, 1), type=e.type, slot=e.slot, side=e.side, data=e.data) for ago, e in recent if ago < window
    ]
    statuses = None if r.statuses is None else [
        SituationStatus(
            ago=round(now - r.played(x.start), 1), length=round(max(r.played(min(x.end, t)) - r.played(x.start), 0.0), 1), slot=x.slot,
            kind=x.kind, now=t < x.end, by=x.by,
        )
        for x in r.statuses if since <= x.start <= t and now - r.played(x.start) < window or x.start <= t < x.end
    ]
    return Situation(
        t=t, window=window, phase=seg.kind if seg else SegmentKind.NEUTRAL, view=view.kind if view else ViewKind.UNKNOWN,
        pov=view.pov if view else f.pov, objective=c.objective if c else None,
        clock_left=c.clock_left if c else None, clock_right=c.clock_right if c else None,
        progress_left=c.progress_left if c else None, progress_right=c.progress_right if c else None,
        score_left=c.score_left if c else None, score_right=c.score_right if c else None,
        owner=c.owner if c else None, opens_in=c.opens_in if c else None, overtime=bool(c and c.overtime), stale=stale,
        team_left=ro.team_left if ro else None, team_right=ro.team_right if ro else None,
        alive_left=f.alive_left, alive_right=f.alive_right, players=players, events=events, statuses=statuses, target_slot=target_slot,
        frame_times=pick_frames(r, t, frames) if frames else [],
    )

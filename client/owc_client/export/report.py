"""경기 리포트. 인터넷 없이도 열리는 HTML 한 파일로 만든다.

이름과 문장은 화면에서 읽거나 모델이 쓴 것이라 무엇이 들어 있을지 모른다. 글자를 넣을 때는 반드시 esc를 거친다.
"""

from __future__ import annotations

from collections import Counter
from html import escape

from owc_core.commentary.prompt import means
from owc_core.heroes import HeroTable
from owc_core.schema import (
    EVENT_KO, AnalysisResult, CommentaryItem, Event, EventType, Roster, Segment, SegmentKind, Side, held_ko, side_of, slots_of,
)
from owc_core.ui.player import format_time

from ..describe import (
    FOLLOWING, MAIN_EVENTS, calls, coaching, count, event_text, issue_text, player, source_text, span, team, unread, winner_text,
)

CSS = """
:root { --bg:#f5f6f8; --card:#fff; --line:#dde1e7; --text:#1b1f26; --muted:#5d6673; --blue:#1c7fb5; --red:#cf2e57; --quiet:#e6e9ee; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#14171c; --card:#1c2027; --line:#363d48; --text:#e8eaed; --muted:#a3acb9; --blue:#3fb6e6; --red:#ef5277; --quiet:#272c35; }
}
@media print { :root { --bg:#fff; } article, .card { break-inside:avoid; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:15px/1.6 "Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif;
  word-break:keep-all; overflow-wrap:anywhere; }
main { max-width:980px; margin:0 auto; padding:32px 20px 64px; }
h1 { font-size:26px; line-height:1.3; margin:0 0 4px; }
h2 { font-size:19px; margin:40px 0 12px; }
h3 { font-size:16px; margin:0; }
p { margin:0; }
.muted { color:var(--muted); font-size:13px; }
.card, article { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 18px; margin-bottom:12px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin-top:20px; }
.tiles .card { margin:0; }
.tiles b { display:block; font-size:22px; line-height:1.4; }
.head { display:flex; flex-wrap:wrap; gap:4px 12px; align-items:baseline; margin-bottom:8px; }
.side { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; background:var(--muted); }
.side.left { background:var(--blue); } .side.right { background:var(--red); }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:14px; }
th { text-align:left; color:var(--muted); font-weight:600; font-size:13px; white-space:nowrap; }
th, td { padding:7px 12px 7px 0; border-bottom:1px solid var(--line); vertical-align:top; }
tr:last-child td { border-bottom:none; }
.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.time { color:var(--muted); font-variant-numeric:tabular-nums; white-space:nowrap; }
ul { list-style:none; margin:0; padding:0; }
li { display:grid; grid-template-columns:64px 1fr; gap:0 8px; padding:3px 0; }
li small { color:var(--muted); }
.said { margin-top:10px; padding-top:10px; border-top:1px solid var(--line); }
.strip { display:block; width:100%; height:58px; }
.strip text { fill:var(--muted); font-size:11px; }
td:first-child { white-space:nowrap; }
"""


def esc(x: object) -> str:
    return escape(str(x), quote=True)


def build_report(r: AnalysisResult, table: HeroTable) -> str:
    fights = [s for s in r.segments if s.kind is SegmentKind.FIGHT]
    made = r.created_at[:10]
    model = f"모델 {r.model_version}" if r.model_version else "모델 없이 분석"
    body = [
        f"<header><h1>{esc(r.video.name)}</h1>"
        f"<p class='muted'>길이 {format_time(r.video.duration)} · {esc(made)} 분석 · {esc(model)}</p></header>",
        _summary(r, fights),
        _strip(r, fights),
        *(_players(r, ro, table, k + 1 if len(r.rosters) > 1 else None) for k, ro in enumerate(r.rosters)),
        _fights(r, fights, table),
        _events(r, table),
        _coaching(r, table),
        _unread(r),
    ]
    return (
        "<!doctype html>\n<html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>경기 리포트 · {esc(r.video.name)}</title><style>{CSS}</style></head><body><main>\n"
        + "\n".join(x for x in body if x)
        + "\n<p class='muted' style='margin-top:32px'>화면에서 읽지 못한 값은 '모름'으로 적었습니다.</p>\n</main></body></html>\n"
    )


def _side(side: Side | None) -> str:
    return f"<span class='side {side.value if side else ''}'></span>"


def _first_death(r: AnalysisResult, s: Segment) -> Event | None:
    ids = set(s.events)
    return min((e for e in r.events if e.id in ids and e.type is EventType.DEATH and e.slot is not None), key=lambda e: e.t, default=None)


def _versus(r: AnalysisResult, t: float, a: object, b: object) -> str:
    return f"{_side(Side.LEFT)}{esc(team(r, t, Side.LEFT))} {esc(a)} · {_side(Side.RIGHT)}{esc(team(r, t, Side.RIGHT))} {esc(b)}"


def _knows_ult(r: AnalysisResult) -> bool:
    return any(s.ult is not None for f in r.frames for s in f.slots)


def _summary(r: AnalysisResult, fights: list[Segment]) -> str:
    def both(type_: EventType) -> str:
        sides = [e.side for e in r.events if e.type is type_]
        return _versus(r, 0, sides.count(Side.LEFT), sides.count(Side.RIGHT))

    wins = [s.winner for s in fights]
    tiles = [
        ("교전", f"{len(fights)}번", _versus(r, 0, f"{wins.count(Side.LEFT)}승", f"{wins.count(Side.RIGHT)}승")),
        ("사망", f"{sum(e.type is EventType.DEATH for e in r.events)}번", both(EventType.DEATH)),
        ("궁극기 사용", f"{sum(e.type is EventType.ULT_USED for e in r.events)}번", both(EventType.ULT_USED))
        if _knows_ult(r) else ("궁극기 사용", "모름", "궁극기를 읽지 못했습니다"),
        ("코칭", f"{len(coaching(r.commentary))}개", f"해설 {len(calls(r.commentary))}개"),
    ]
    return "<div class='tiles'>" + "".join(
        f"<div class='card'><span class='muted'>{esc(a)}</span><b>{esc(b)}</b><span class='muted'>{c}</span></div>" for a, b, c in tiles
    ) + "</div>"


def _strip(r: AnalysisResult, fights: list[Segment]) -> str:
    """경기 전체에서 교전과 사망이 어디에 몰렸는지 보여주는 띠."""
    end = max(r.video.duration, 0.1)

    def x(t: float) -> float:
        return round(t / end * 1000, 1)

    parts = ["<rect x='0' y='22' width='1000' height='14' rx='4' style='fill:var(--quiet)'/>"]
    for n, s in enumerate(fights, 1):
        color = {Side.LEFT: "var(--blue)", Side.RIGHT: "var(--red)", None: "var(--muted)"}[s.winner]
        tip = f"교전 {n} · {span(s.start, s.end)} · {winner_text(r, s)}"
        parts.append(
            f"<rect x='{x(s.start)}' y='22' width='{max(x(s.end) - x(s.start), 3)}' height='14' rx='3' style='fill:{color}'>"
            f"<title>{esc(tip)}</title></rect>"
        )
    for e in r.events:
        if e.type is EventType.DEATH:
            y, color = (8, "var(--blue)") if e.side is Side.LEFT else (40, "var(--red)")
            parts.append(f"<rect x='{x(e.t) - 1}' y='{y}' width='3' height='10' rx='1' style='fill:{color}'/>")
    return (
        "<div class='card' style='margin-top:12px'><p class='muted'>가운데 띠는 교전이고 색은 이긴 팀입니다. "
        f"위쪽 눈금은 {esc(team(r, 0, Side.LEFT))}, 아래쪽 눈금은 {esc(team(r, 0, Side.RIGHT))}의 사망입니다.</p>"
        "<svg class='strip' viewBox='0 0 1000 58' preserveAspectRatio='none' role='img' "
        f"aria-label='교전 {len(fights)}번의 위치'>{''.join(parts)}</svg>"
        "<div class='head muted' style='justify-content:space-between;margin:0'>"
        f"<span>0:00</span><span>{format_time(end)}</span></div></div>"
    )


def _players(r: AnalysisResult, ro: Roster, table: HeroTable, number: int | None) -> str:
    frames = [f for f in r.frames if ro.start <= f.t < ro.end and f.slots]
    events = [e for e in r.events if ro.start <= e.t < ro.end]
    first = [e for s in r.segments if s.kind is SegmentKind.FIGHT and (e := _first_death(r, s)) and ro.start <= e.t < ro.end]
    feed = any("killer" in e.data for e in events if e.type is EventType.DEATH)
    """킬로그를 읽은 분석인가."""
    rows = []
    for side in Side:
        for s in slots_of(side):
            heroes = list(dict.fromkeys(table.name(f.slots[s].hero) for f in frames if f.slots[s].hero))
            died = sum(e.type is EventType.DEATH and e.slot == s for e in events)
            ults = sum(e.type is EventType.ULT_USED and e.slot == s for e in events)
            killed = [e for e in events if e.type is EventType.DEATH and e.data.get("killer") == s]
            helped = sum(s in e.data.get("assists", ()) for e in events if e.type is EventType.DEATH)
            how = ", ".join(f"{k} {n}" for k, n in Counter(means(e.data) for e in killed).most_common(3))
            views = [v for v in r.views if v.pov == s and v.kind in FOLLOWING and v.start < ro.end and ro.start < v.end]
            seen = sum(min(v.end, ro.end) - max(v.start, ro.start) for v in views)
            knows = any(f.slots[s].ult is not None for f in frames)
            held = Counter(held_ko(x.kind, x.by) for x in r.statuses or [] if x.slot == s and ro.start <= x.start < ro.end)
            held_text = "모름" if r.statuses is None else ", ".join(f"{k} {n}" for k, n in held.most_common()) or "-"
            rows.append(
                f"<tr><td>{_side(side)}{esc(team(r, ro.start, side))}</td><td>{esc(ro.names[s] or '모름')}</td>"
                f"<td>{esc(', '.join(heroes) or '모름')}</td>"
                f"<td class='num'>{len(killed) if feed else '모름'}</td><td>{esc(how) or '-'}</td><td class='num'>{helped if feed else '모름'}</td>"
                f"<td class='num'>{died if frames else '모름'}</td><td class='num'>{sum(e.slot == s for e in first) if frames else '모름'}</td><td class='num'>{ults if knows else '모름'}</td>"
                f"<td>{esc(held_text)}</td>"
                f"<td class='num'>{format_time(seen) if seen else '-'}</td></tr>"
            )
    title = "선수" if number is None else f"선수 · 경기 {number} ({span(ro.start, ro.end)})"
    return (
        f"<h2>{title}</h2><div class='card scroll'><table><thead><tr><th>팀</th><th>이름</th><th>영웅</th><th class='num'>처치</th><th>처치 방법</th><th class='num'>도움</th><th class='num'>사망</th><th class='num'>교전 첫 사망</th>"
        f"<th class='num'>궁극기 사용</th><th>상태 이상과 강화</th><th class='num'>시점 시간</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _said(c: CommentaryItem, who: str = "") -> str:
    note = " · ".join(x for x in (source_text(c), issue_text(c)) if x)
    lead = f"<b>{esc(who)}</b> " if who else ""
    return f"<li><span class='time'>{format_time(c.start)}</span><span>{lead}{esc(c.text)} <small>{esc(note)}</small></span></li>"


def _fight_of(r: AnalysisResult, c: CommentaryItem, fights: list[Segment]) -> str | None:
    """해설은 사건보다 조금 늦게 나와 교전이 끝난 뒤에 걸리기도 한다. 근거가 된 사건이 있던 교전에 붙인다."""
    if any(s.id == c.segment for s in fights):
        return c.segment
    return next((s.id for e in reversed(c.evidence) for s in fights if e in s.events), None)


def _fights(r: AnalysisResult, fights: list[Segment], table: HeroTable) -> str:
    if not fights:
        return "<h2>교전별 요약</h2><div class='card muted'>교전을 찾지 못했습니다.</div>"
    of = [(c, _fight_of(r, c, fights)) for c in r.commentary]
    out = ["<h2>교전별 요약</h2>"]
    for n, s in enumerate(fights, 1):
        ids = set(s.events)
        events = [e for e in r.events if e.id in ids and e.type in MAIN_EVENTS]
        dead, ult = count(r, s, EventType.DEATH), count(r, s, EventType.ULT_USED)
        fell = _first_death(r, s)
        lines = "".join(
            f"<li><span class='time'>{format_time(e.t)}</span><span>{_side(e.side)}{esc(event_text(r, e, table))}</span></li>" for e in events
        )
        said = "".join(_said(c, player(r, c.start, c.target_slot) if c.target_slot is not None else "") for c, x in of if x == s.id)
        out.append(
            f"<article><div class='head'><h3>교전 {n}</h3><span class='time'>{span(s.start, s.end)} ({s.duration:.0f}초)</span>"
            f"<span>{_side(s.winner)}{esc(winner_text(r, s))}</span></div><p class='muted'>사망 {_versus(r, s.start, dead[0], dead[1])}"
            + (f" &nbsp; 궁극기 {_versus(r, s.start, ult[0], ult[1])}" if _knows_ult(r) else "")
            + (f" &nbsp; 첫 사망 {_side(fell.side)}{esc(player(r, fell.t, fell.slot, table))}" if fell else "")
            + f"</p><ul>{lines}</ul>" + (f"<ul class='said'>{said}</ul>" if said else "") + "</article>"
        )
    return "".join(out)


def _events(r: AnalysisResult, table: HeroTable) -> str:
    rows = "".join(
        f"<tr><td class='time'>{format_time(e.t)}</td><td>{EVENT_KO[e.type]}</td><td>{_side(e.side)}{esc(event_text(r, e, table))}"
        f"{' <small class=muted>확실하지 않음</small>' if e.confidence < 1 else ''}</td></tr>"
        for e in r.events if e.type in MAIN_EVENTS
    )
    if not rows:
        return "<h2>주요 사건</h2><div class='card muted'>찾은 사건이 없습니다.</div>"
    return (
        "<h2>주요 사건</h2><div class='card scroll'><table><thead><tr><th>시각</th><th>종류</th><th>내용</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def _coaching(r: AnalysisResult, table: HeroTable) -> str:
    items = coaching(r.commentary)
    if not items:
        why = "해설을 아직 만들지 않았습니다." if not r.commentary else "코칭할 만한 순간을 찾지 못했습니다."
        return f"<h2>코칭 모음</h2><div class='card muted'>{why}</div>"
    by: dict[str, list[CommentaryItem]] = {}
    for c in items:
        who = player(r, c.start, c.target_slot) if c.target_slot is not None else "모두에게"
        by.setdefault(who, []).append(c)
    cards = []
    for who, mine in sorted(by.items(), key=lambda x: -len(x[1])):
        slot = mine[0].target_slot
        cards.append(
            f"<article><div class='head'><h3>{_side(side_of(slot) if slot is not None else None)}{esc(who)}</h3>"
            f"<span class='muted'>{len(mine)}개</span></div><ul>{''.join(_said(c) for c in mine)}</ul></article>"
        )
    return "<h2>코칭 모음</h2>" + "".join(cards)


def _unread(r: AnalysisResult) -> str:
    rows = [(span(a, b), why) for a, b, why in unread(r)]
    rows += [(format_time(f.t), "컷 편집이나 되감기로 경기 시간이 끊김") for f in r.frames if f.jump]
    lines = "".join(f"<tr><td class='time'>{a}</td><td>{esc(b)}</td></tr>" for a, b in rows)
    notes = "".join(f"<p class='muted'>· {esc(n)}</p>" for n in r.notes)
    if not lines and not notes:
        return "<h2>분석하지 못한 구간</h2><div class='card muted'>없습니다. 영상 전체를 읽었습니다.</div>"
    grid = f"<div class='scroll'><table><thead><tr><th>시각</th><th>이유</th></tr></thead><tbody>{lines}</tbody></table></div>" if lines else ""
    return f"<h2>분석하지 못한 구간</h2><div class='card'>{grid}{notes}</div>"

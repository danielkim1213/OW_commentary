"""킬로그 읽기. 가상 화면의 초상화로 줄을 직접 그려 본다."""

import cv2
import numpy as np
import pytest

from owc_core.commentary import rules
from owc_core.commentary.factcheck import check
from owc_core.commentary.prompt import render_situation, ro
from owc_core.commentary.situation import build_situation
from owc_core.fixtures.demo import demo_analysis
from owc_core.fixtures.synth import render, stretched
from owc_core.heroes import default_table
from owc_core.hud import killfeed as kf
from owc_core.hud.layout import HudFit, load_profile, portrait_crop
from owc_core.hud.skill_icons import MELEE, SIZE, SkillIcons
from owc_core.schema import Event, EventType, side_of, Side

T = default_table()
STRIPE = {Side.LEFT: (230, 185, 10), Side.RIGHT: (60, 30, 225)}


def icons() -> SkillIcons:
    fist, ring, plus = (np.zeros((SIZE, SIZE), np.uint8) for _ in range(3))
    cv2.rectangle(fist, (12, 14), (38, 40), 255, -1)
    cv2.circle(ring, (26, 26), 18, 255, 6)
    cv2.circle(plus, (26, 26), 18, 255, 6)
    cv2.line(plus, (40, 6), (48, 6), 255, 3)
    return SkillIcons([MELEE, "x__1", "x__p0"], ["근접 공격", "고리", "고리 강화"], np.stack([fist, ring, plus]))


@pytest.fixture(scope="module")
def scene():
    """(화면, 틀, 칸마다의 초상화)"""
    img, place = render(6.0), stretched()
    fit = HudFit(frame_w=place.w, frame_h=place.h, rect=(0, 0, place.w, place.h), left=place.left, right=place.right, manual=True)
    p = load_profile()
    return img, fit, [portrait_crop(fit.canvas(img, i), p) for i in range(10)]


def paint(scene, rows, picture=None) -> np.ndarray:
    """rows: (잡은 칸, 도운 칸들, 그림 있음, 치명타, 잡힌 칸). 실제 화면에서 잰 자리에 그린다."""
    img, fit, faces = scene
    x, y, w, h = kf.BOX
    c = np.full((h * kf.K, w * kf.K, 3), (40, 45, 50), np.uint8)
    for k, (killer, helped, icon, crit, victim) in enumerate(rows):
        top, ax = round(k * kf.PITCH * kf.K) + 2, 860

        def face(slot, left, at_y, scale):
            f = cv2.resize(faces[slot][kf.FACE], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            c[top + at_y : top + at_y + f.shape[0], left : left + f.shape[1]] = f

        extra = 0 if killer is not None else 11
        c[top : top + 72, ax + 41 + extra : ax + 49 + extra] = STRIPE[side_of(victim)]
        face(victim, ax + kf.VICTIM + extra, kf.BIG_Y, kf.BIG)
        cv2.polylines(c, [np.array([[7, 6], [19, 18], [7, 30]], np.int32) + (ax, top + 18)], False, (245, 245, 245), 5, cv2.LINE_AA)
        if killer is None:
            continue
        shift = icon * kf.ICON_W + crit * kf.CRIT_W
        face(killer, round(ax - kf.KILLER - shift - len(helped) * kf.HELP_W), kf.BIG_Y, kf.BIG)
        for j, s in enumerate(helped):
            face(s, round(ax - kf.HELPER - shift - (len(helped) - 1 - j) * kf.HELP_W), kf.HELP_Y, kf.SMALL)
        if icon:
            a = ax - kf.ICON - crit * kf.CRIT_W
            part = c[top + kf.ICON_Y : top + kf.ICON_Y + SIZE, a : a + SIZE]
            part[picture > 128] = 245
    out, g = img.copy(), fit.right
    x0, y0, x1, y1 = (round(v) for v in (g.ox + g.sx * x, g.oy + g.sy * y, g.ox + g.sx * (x + w), g.oy + g.sy * (y + h)))
    out[y0:y1, x0:x1] = cv2.resize(c, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return out


def known(scene, heroes="x") -> kf.Faces:
    f = kf.Faces()
    for s, p in enumerate(scene[2]):
        f.see(0.0, s, heroes, p, [])
    return f


def test_killer_helpers_skill_and_crit(scene):
    img = paint(scene, [(1, [3, 4], True, True, 7), (6, [], False, False, 2), (8, [5], False, True, 0), (None, [], False, False, 9)], icons().masks[1])
    a, b, c, d = kf.read_feed(img, scene[1], known(scene), icons())
    assert (a.killer, a.assists, a.skill, a.crit, a.victim) == (1, (3, 4), "x__1", True, 7)
    assert (b.killer, b.assists, b.skill, b.odd_skill, b.crit, b.victim) == (6, (), None, False, False, 2)
    assert (c.killer, c.assists, c.skill, c.crit, c.victim) == (8, (5,), None, True, 0)
    assert (d.killer, d.alone, d.victim) == (None, True, 9)


def test_unknown_picture_is_said_to_be_unknown(scene):
    odd = np.zeros((SIZE, SIZE), np.uint8)
    cv2.line(odd, (4, 48), (48, 4), 255, 5)
    (r,) = kf.read_feed(paint(scene, [(1, [], True, False, 7)], odd), scene[1], known(scene), icons())
    assert r.killer == 1 and r.skill is None and r.odd_skill
    assert kf.read_feed(paint(scene, [(1, [], True, False, 7)], odd), scene[1], known(scene), None)[0].killer == 1


def test_nothing_is_read_from_a_plain_screen(scene):
    assert kf.read_feed(scene[0], scene[1], known(scene), icons()) == []
    assert kf.read_feed(paint(scene, [(1, [], False, False, 7)]), scene[1], kf.Faces(), icons()) == []


def death(t, slot):
    return Event(id=f"d{t}", t=t, type=EventType.DEATH, slot=slot, side=side_of(slot), data={"hero": "x"})


def test_votes_decide_and_doubt_stays_empty():
    row = lambda k, **a: kf.KillRead(victim=7, killer=k, score=0.9, **a)  # noqa: E731
    e = [death(10.0, 7), death(40.0, 7), death(70.0, 7), death(90.0, 3)]
    reads = [(t, [row(1, skill="x__1", assists=(3,))]) for t in (10.0, 10.5, 11.0)] + [(11.5, [row(2)])]
    reads += [(40.0, [row(1)]), (40.5, [row(2)])]
    reads += [(70.5, [kf.KillRead(victim=7, killer=1, score=0.75)])]
    assert kf.credit(e, reads, [], icons()) == 1
    assert e[0].data == {"hero": "x", "killer": 1, "assists": [3], "crit": False, "skill": "x__1", "skill_name": "고리"}
    assert all("killer" not in x.data for x in e[1:])


def test_row_that_is_still_sliding_in_is_not_a_fall():
    lone, full = kf.KillRead(victim=7, alone=True, score=0.95), kf.KillRead(victim=7, killer=1, score=0.95)
    a, b, c = death(10.0, 7), death(40.0, 7), death(70.0, 7)
    assert kf.credit([a, b, c], [(10.0, [lone]), (10.5, [full]), (40.0, [lone]), (40.5, [lone]), (70.0, [lone])], []) == 2
    assert a.data["killer"] == 1 and "alone" not in a.data and b.data["alone"] and "alone" not in c.data


def test_player_who_is_dead_from_the_start_is_known_from_references(scene):
    f = kf.Faces()
    for s, p in enumerate(scene[2]):
        f.see(0.0, s, "x", None if s == 7 else p, [p] if s == 7 else [])
    (r,) = kf.read_feed(paint(scene, [(1, [], False, False, 7)]), scene[1], f)
    assert (r.killer, r.victim) == (1, 7)


def test_rows_from_before_a_cut_are_not_used():
    e = [death(10.0, 7)]
    assert kf.credit(e, [(9.5, [kf.KillRead(victim=7, killer=1, score=0.95)])], [9.8]) == 0


def test_kill_reaches_the_text():
    r = demo_analysis()
    e = next(e for e in r.events if e.type is EventType.DEATH and e.slot == 1)
    s = build_situation(r, e.t + 0.5)
    names = {p.slot: p.name for p in s.players}
    assert f"처치: 레드 {names[6]}" in render_situation(s, T) and "근접 공격" in render_situation(s, T)
    text = rules.call(s, T, 1.0)
    assert names[6] in text and names[1] in text and "근접 공격으로" in text and check(text, s, T) == []
    assert any("잡은 선수가 다릅니다" in x for x in check(f"{names[8]} 선수가 {names[1]} 선수를 잡았습니다.", s, T))
    assert ro("도리깨 투척") == "도리깨 투척으로" and ro("부채질") == "부채질로" and ro("구르기") == "구르기로"


def test_swapped_team_colours(scene, monkeypatch):
    """대회에서는 팀마다 색이 정해져 있어 진영이 바뀌면 왼쪽이 주황이 된다."""
    monkeypatch.setitem(STRIPE, Side.LEFT, (60, 30, 225))
    monkeypatch.setitem(STRIPE, Side.RIGHT, (230, 185, 10))
    img = paint(scene, [(1, [3], False, True, 7)])
    (r,) = kf.read_feed(img, scene[1], known(scene), icons(), Side.RIGHT)
    assert (r.killer, r.victim, r.assists, r.crit) == (1, 7, (3,), True)
    assert not [x for x in kf.read_feed(img, scene[1], known(scene), icons(), Side.LEFT) if x.killer is not None]


def test_ultimate_and_fall_rows(scene, monkeypatch):
    """궁극기 그림은 더 넓고, 떨어뜨려 잡은 줄에는 화살표 뒤에 그림이 하나 더 있다."""
    blank = np.zeros((SIZE, SIZE), np.uint8)
    with monkeypatch.context() as mp:
        mp.setattr(kf, "ICON_W", kf.ULT_W)
        img = paint(scene, [(1, [3], True, False, 7)], blank)
    (r,) = kf.read_feed(img, scene[1], known(scene, "reaper"), icons())
    assert (r.killer, r.skill, r.victim, r.assists) == (1, kf.ULT, 7, (3,))
    with monkeypatch.context() as mp:
        mp.setattr(kf, "VICTIM", kf.VICTIM_FELL)
        img = paint(scene, [(1, [], False, False, 7)])
        x, y = round((860 + 105) / kf.K), 0
        assert x and not y
    c = img.copy()
    (f,) = kf.read_feed(fell_stripe(scene, c), scene[1], known(scene), icons())
    assert (f.killer, f.victim, f.fell) == (1, 7, True)
    e = [death(10.0, 7), death(40.0, 7)]
    kf.credit(e, [(10.5, [r]), (11.0, [r]), (40.5, [f]), (41.0, [f])], [], icons())
    assert e[0].data["skill_name"] == T.get("reaper").ult and e[1].data["fell"] and "fell" not in e[0].data


def fell_stripe(scene, img):
    """떨어뜨려 잡은 줄은 팀 색 띠도 얼굴과 함께 오른쪽으로 옮겨 있다."""
    _, fit, _ = scene
    g, (x, y, _, _) = fit.right, kf.BOX
    left = 860 + kf.VICTIM_FELL - 32
    x0, x1 = (round(g.ox + g.sx * (x + v / kf.K)) for v in (left, left + 8))
    y0, y1 = (round(g.oy + g.sy * (y + v / kf.K)) for v in (2, 74))
    img[y0:y1, x0:x1] = STRIPE[Side.RIGHT]
    return img


def test_rows_are_found_wherever_they_are(scene, monkeypatch):
    """대회 화면이나 좁은 줄이 섞인 때는 줄 간격이 다르다."""
    monkeypatch.setattr(kf, "PITCH", 40.0)
    img = paint(scene, [(1, [], False, False, 7), (6, [], False, False, 2), (8, [5], False, True, 0), (1, [], False, False, 9)])
    assert [(r.killer, r.victim) for r in kf.read_feed(img, scene[1], known(scene), icons())] == [(1, 7), (6, 2), (8, 0), (1, 9)]


def test_skill_without_a_picture_is_not_called_by_its_perk():
    assert kf._name("reaper__x", "reaper", None) == "긴박한 방아쇠"
    assert kf._name(kf.ULT, None, None) == "궁극기"

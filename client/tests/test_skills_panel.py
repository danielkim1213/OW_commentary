"""스킬 화면: 대기시간, 충전, 특전, 최근에 쓴 스킬."""

import pytest
from fakes import FakeServer, rich_result
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QWidget

from owc_client.library import Library
from owc_client.llm import LlmManager
from owc_client.models import Models
from owc_client.settings import Settings
from owc_client.ui.skills import about_guess
from owc_client.ui.timeline import Timeline
from owc_client.ui.watch import WatchPage
from owc_core.heroes import default_table
from owc_core.schema import Heard, PerkPick, SkillUse
from owc_core.skillguess import SkillGuess, SkillHabit, SkillModel


@pytest.fixture()
def page(qtbot, themed):
    w = WatchPage(Library(), Models(Settings()), LlmManager(FakeServer))
    qtbot.addWidget(w)
    w.resize(1500, 900)
    w.show()
    yield w
    w.shut()


def told():
    r = rich_result()
    hero = r.frame_at(20).slots[2].hero
    r.povs, r.commentary = 10, []
    r.skills = [
        SkillUse(t=20, slot=2, hero=hero, skill=f"{hero}__1", name="첫째 스킬", until=21, back=27, cooldown=6),
        SkillUse(t=20.5, slot=2, hero=hero, skill=f"{hero}__2", name="둘째 스킬", left=1, gains=[25]),
    ]
    r.perks = [PerkPick(t=22, slot=2, hero=hero, perk=f"{hero}__p0", name="좋은 특전")]
    return r


def test_panel_follows_playback(page, qtbot):
    page.show_result(told(), None)
    assert page.tabs.isVisible() and page.pages.currentWidget() is page.skills
    row = page.skills.rows[2]
    seen = {}
    for t in (19.0, 20.7, 24.0, 27.5):
        page.go(t)
        seen[t] = [(s.phase, round(s.wait, 1), s.charges) for s in row.view.skills]
    assert seen[19.0] == [("ready", 0.0, None), ("ready", 0.0, 2)]
    assert seen[20.7] == [("on", 0.0, None), ("ready", 0.0, 1)]
    assert seen[24.0] == [("down", 3.0, None), ("ready", 0.0, 1)]
    assert seen[27.5] == [("ready", 0.0, None), ("ready", 0.0, 2)]
    assert row.view.perks == (("좋은 특전", False),)
    page.go(21.0)
    assert not row.view.perks
    assert [x[1] for x in page.skills.recent.rows] == ["0.5초 전", "1.0초 전"] and "첫째 스킬" in page.skills.recent.rows[1][2]
    with qtbot.waitSignal(page.skills.go) as got:
        qtbot.mouseClick(page.skills.recent, Qt.MouseButton.LeftButton, pos=QPoint(100, 5))
    assert got.args == [19.5]
    assert not page.grab().isNull()


def test_a_merged_result_is_not_told_to_be_analyzed_again(page):
    r = told()
    r.health = r.statuses = None
    page.show_result(r, None)
    page.video = QWidget  # 영상이 있는 것처럼
    page.notice.hide()
    page._check_model()
    assert page.notice.isHidden()


def test_old_results_have_no_skill_tab(page):
    r = rich_result()
    r.skills = [SkillUse(t=20, slot=2, tile=0, cooldown=6)]
    page.show_result(r, None)
    assert not page.tabs.isVisible() and page.pages.currentWidget() is page.coach


def test_timeline_names_only_the_skills_of_the_watched_player(qtbot, themed):
    r = told()
    r.skills += [SkillUse(t=20.2, slot=7, hero="ana", skill="ana__1", name="남의 스킬")]
    w = Timeline()
    qtbot.addWidget(w)
    w.resize(900, 100)
    w.set_result(r, default_table())
    v = r.view_at(20)
    text = w.about(w.x_of(20.2), 25)
    assert ("첫째 스킬 사용" in text) == (v.pov == 2) and "남의 스킬" not in text


def test_railgun_charge_is_shown(page, qtbot):
    from owc_core.schema import WeaponCharge

    r = told()
    hero = r.frame_at(20).slots[2].hero
    r.charges = [WeaponCharge(slot=2, hero=hero, name="레일건", at=[0, 21, 23], value=[40, 130, -1])]
    page.skills.set_result(r, default_table())
    page.show_tab(1)
    row = page.skills.rows[2]
    for t, want in ((20.2, "40"), (21.5, "130"), (24, "모름")):
        page.skills.show_at(t)
        if page.skills.isVisible():
            assert row.view.charge.text == want and row.view.chips[0] is row.view.charge
    assert page.skills._charge(21.5, 2, hero).about().endswith("150까지 찹니다")
    assert page.skills._charge(20, 3, hero) is None


def heard_result():
    """적 한 명의 스킬 소리가 20초에 들린 결과."""
    r = told()
    t = next(f.t for f in r.frames if f.t > 15 and f.hud and r.view_at(f.t) and r.view_at(f.t).pov is not None)
    me = r.view_at(t).pov
    foe = next(i for i in range(10) if (i < 5) != (me < 5) and r.frame_at(t).slots[i].hero and all(r.frame_at(t).slots[i].hero != s.hero for j, s in enumerate(r.frame_at(t).slots) if j != i))
    hero = r.frame_at(t).slots[foe].hero
    r.heard = [Heard(t=t, skill=f"{hero}__3", other=0.97, enemy=0.97)]
    return r, t, me, foe, SkillModel({f"{hero}__3": SkillHabit("적의 스킬", 12.0, 0.05, 0.02, 0.5, (3.0, 0.7, 3.5))})


def test_first_person_shows_guessed_enemy_skills(page):
    r, t, _, foe, model = heard_result()
    page.show_result(r, None)
    page.skills.set_result(r, default_table(), model)
    page.show_tab(1)
    page.go(t + 2)
    assert not any(isinstance(s, SkillGuess) for w in page.skills.rows for s in w.view.skills)
    page.show_sight(1)
    row = page.skills.rows[foe]
    (g,) = row.view.skills
    assert g.name == "적의 스킬" and g.ready < 0.3 and g.heard == pytest.approx(t, abs=0.3)
    assert any("적의 스킬 소리" in x[2] for x in page.skills.recent.rows)
    assert "이 스킬을 쓴 것 같습니다" in about_guess(g, t + 2) and "적의 스킬 준비됐을 가능성" in row.accessibleName()
    me = page.skills._me
    assert [w.slot for w in page.skills.rows if not w.isHidden()] == sorted((me, foe))  # 어림할 스킬이 없는 적은 숨긴다
    assert not page.grab().isNull()
    page.show_sight(0)
    assert not any(isinstance(s, SkillGuess) for w in page.skills.rows for s in w.view.skills)


def test_one_view_analysis_shows_guesses_even_without_skill_names(page):
    r, t, _, foe, model = heard_result()
    r.skills = []
    page.show_result(r, None)
    page.skills.set_result(r, default_table(), None)
    assert not page.skills.usable
    page.skills.set_result(r, default_table(), model)
    page.show_tab(1)
    page.go(t + 2)
    assert page.skills.usable and not page.skills.rows[foe].isHidden() and page.skills.rows[foe].view.skills

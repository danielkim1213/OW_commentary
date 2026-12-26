import pytest

from owc_core.commentary import rules
from owc_core.commentary.engine import CALL_GAP, URGENT_GAP, generate, plan
from owc_core.commentary.factcheck import check
from owc_core.commentary.prompt import clean_reply, messages, render_situation, training_messages
from owc_core.commentary.server import LlmError
from owc_core.commentary.situation import build_situation, coach_slot, pick_frames
from owc_core.fixtures.demo import demo_analysis
from owc_core.heroes import default_table
from owc_core.schema import CommentaryKind, CommentarySource, EventType, Side, SourceKind, TrainingExample

T = default_table()


@pytest.fixture(scope="module")
def r():
    return demo_analysis()


def test_situation_has_no_future(r):
    s = build_situation(r, 22.0)
    assert (s.alive_left, s.alive_right) == (5, 4)
    assert all(e.ago >= 0 for e in s.events)
    assert {e.slot for e in s.events if e.type is EventType.DEATH} == {8}  # 23초의 사망은 아직 모른다
    assert all(x <= 22.0 for x in s.frame_times)


def test_no_situation_outside_the_game(r):
    assert build_situation(r, 1.0) is None


def test_scenes_stay_inside_one_view(r):
    assert pick_frames(r, 16.3) == []  # 시점이 막 바뀐 때
    assert all(16.5 <= x <= 18.2 for x in pick_frames(r, 18.2))
    assert pick_frames(r, 35.5) == [35.5]  # 자유 시점은 선수들의 위치가 보여서 함께 보여준다
    assert pick_frames(r, 2.0) == []  # 중계석 화면
    assert len(pick_frames(r, 28.0)) == 3


def test_coaching_needs_a_lasting_view(r):
    assert coach_slot(r, 15.0) is None  # 2초만 스친 시점
    assert coach_slot(r, 10.0) == 2
    assert coach_slot(r, 27.0) is None  # 그 선수는 26초에 죽었다


def test_prompt_text(r):
    s = build_situation(r, 22.0, target_slot=5)
    text = render_situation(s, T)
    assert "[블루] 5명 생존" in text and "[레드] 4명 생존" in text
    assert "PEBBLE(키리코) · 지원 · 사망" in text
    assert "BLUEBERRY(시그마) 1인칭" in text
    assert "블루 LANTERN(라인하르트) 궁극기 사용" in text
    assert "None" not in text
    m = messages(s, CommentaryKind.COACH, T, ["data:image/jpeg;base64,AA"] * len(s.frame_times))
    assert m[1]["content"][-1]["text"].endswith("BLUEBERRY(시그마) 선수가 지금 무엇을 해야 하는지 이유와 함께 알려 주세요.")
    with pytest.raises(ValueError):
        messages(build_situation(r, 22.0), CommentaryKind.COACH, T)


def test_training_and_runtime_inputs_are_identical(r):
    s = build_situation(r, 22.0, target_slot=5)
    e = TrainingExample(id="a", source_video="v", source_kind=SourceKind.COACHING, start=20, end=22, kind=CommentaryKind.COACH, situation=s, text="뒤로 빠지세요.")
    again = TrainingExample.model_validate_json(e.model_dump_json())
    assert training_messages(again, T)[:-1] == messages(s, CommentaryKind.COACH, T)
    assert training_messages(e, T)[-1]["content"][0]["text"] == "뒤로 빠지세요."


def test_clean_reply():
    assert clean_reply('<think>음</think>\n**해설:** "블루가 앞섭니다."') == "블루가 앞섭니다."


@pytest.mark.parametrize(
    "text,bad",
    [
        ("레드 팀이 2명만 남았습니다.", "인원수"),
        ("지금은 5대3입니다.", "인원수"),
        ("트레이서가 뒤를 노립니다.", "없는 영웅"),
        ("중력자탄을 조심하세요.", "없는 궁극기"),
        ("도토리묵 선수가 사망했습니다.", "살아 있는 선수"),
        ("겐지가 궁극기를 들고 있습니다.", "궁극기가"),
        ("수비态势입니다.", "한국어가 아닌"),
        ("", "빈 답"),
        ("가" * 300, "너무 깁니다"),
    ],
)
def test_wrong_statements_are_caught(r, text, bad):
    s = build_situation(r, 10.0) if "중력자탄" in text else build_situation(r, 22.0)
    assert any(bad in x for x in check(text, s, T)), check(text, s, T)


@pytest.mark.parametrize(
    "text", ["5대4로 블루가 앞섭니다.", "키리코가 먼저 잡혔습니다.", "1대1 싸움은 피하세요.", "블루는 5명이 남았습니다.", "팀과 집결해서 들어가세요."]
)
def test_true_statements_pass(r, text):
    assert check(text, build_situation(r, 22.0), T) == []


def test_unknown_heroes_are_not_judged(r):
    s = build_situation(r, 22.0)
    s.players[3].hero = None
    assert check("트레이서가 뒤를 노립니다.", s, T) == []


def test_rules_only_say_what_was_read(r):
    for c in plan(r):
        s = build_situation(r, c.t, target_slot=c.target_slot)
        text = rules.call(s, T) if c.kind is CommentaryKind.CALL else rules.coach(s, T)
        if text:
            assert check(text, s, T) == [], text


def test_plan_spacing(r):
    cues = plan(r)
    calls = [c.t for c in cues if c.kind is CommentaryKind.CALL]
    coach = [c for c in cues if c.kind is CommentaryKind.COACH]
    assert all(b - a >= CALL_GAP - 0.01 for a, b in zip(calls, calls[1:]))
    assert all(b.t - a.t >= URGENT_GAP - 0.01 for a, b in zip(coach, coach[1:]))
    assert all(coach_slot(r, c.t) == c.target_slot for c in coach)


class Fake:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def chat(self, messages, **_kw):
        self.calls += 1
        a = self.answers[min(self.calls - 1, len(self.answers) - 1)]
        if isinstance(a, Exception):
            raise a
        return a


def test_good_answers_are_used(r):
    items = generate(r, T, Fake("차분하게 자리를 지키고 있습니다."))
    assert items and all(i.source is CommentarySource.MODEL and not i.issues for i in items)
    for kind in CommentaryKind:
        same = [i for i in items if i.kind is kind]
        assert all(a.end <= b.start for a, b in zip(same, same[1:]))


def test_wrong_answers_fall_back_to_rules(r):
    llm = Fake("레드는 0명 남았습니다.")
    items = generate(r, T, llm)
    assert items and all(i.source is CommentarySource.RULE and i.issues for i in items)
    assert llm.calls == 2 * len(plan(r))  # 한 번 더 기회를 준다


def test_broken_model_does_not_stop_the_commentary():
    r = demo_analysis()
    items = generate(r, T, Fake("좋은 자리입니다.", LlmError("꺼짐")))
    assert items[0].source is CommentarySource.MODEL and items[-1].source is CommentarySource.RULE
    assert any("해설 모델이 멈춰" in n for n in r.notes)


def test_kinds_of_health_reach_the_model():
    from owc_core.commentary.prompt import render_situation
    from owc_core.fixtures.demo import demo_analysis

    r = demo_analysis()
    f = next(f for f in r.frames if f.hud and f.slots[0].hero == "reinhardt" and f.slots[0].armor > 0.1)
    s = build_situation(r, f.t)
    assert s.players[0].armor == round(f.slots[0].armor * 700 / 5) * 5
    assert f"방어구 {s.players[0].armor} 포함" in render_situation(s, T)


def test_calls_follow_deaths_and_counts_stay_true():
    """3초 간격으로 셋이 쓰러지고 32초에 둘이 돌아온다."""
    r = demo_analysis()
    e0, at = next(e for e in r.events if e.type is EventType.DEATH), (20.0, 23.0, 26.0)
    r.events = [e0.model_copy(update={"id": f"d{k}", "t": t, "slot": k, "side": Side.LEFT}) for k, t in enumerate(at)]
    for f in r.frames:
        if f.hud:
            down = {k for k, t in enumerate(at) if t <= f.t < (29.0 if k < 2 else 40.0)}
            f.slots = [p.model_copy(update={"alive": k not in down}) for k, p in enumerate(f.slots)]
            f.alive_left, f.alive_right = 5 - len(down), 5
    items = [c for c in generate(r, T) if c.kind is CommentaryKind.CALL]
    assert [c.start for c in items] == [20.6, 23.6, 26.6]
    for c, n in zip(items, (4, 3, 2)):
        assert f"5대{n}" in c.text and c.end - c.start >= 2
        assert all(f.alive_left == n for f in r.frames if c.start <= f.t < c.end)


def test_same_advice_is_not_repeated(r):
    s = build_situation(r, 50.0, target_slot=2)
    first = rules.coach(s, T)
    assert first and rules.coach(s, T, [first]) != first
    s.t += 1
    assert rules.coach(s, T) != first  # 다음에는 다른 표현을 쓴다


@pytest.mark.parametrize("text,ok", [("레드 팀이 5대4로 앞섭니다.", False), ("블루 팀이 5대4로 앞섭니다.", True), ("점수는 2대1입니다.", True)])
def test_the_leading_team_is_checked(r, text, ok):
    assert (check(text, build_situation(r, 22.0), T) == []) is ok


def test_count_that_changes_at_once_is_left_out():
    """쓰러지고 1초 뒤에 인원이 또 바뀌면, 읽을 새 없이 사라질 인원 말은 빼고 남은 말을 끝까지 보여준다."""
    r = demo_analysis()
    e0 = next(e for e in r.events if e.type is EventType.DEATH)
    r.events = [e0.model_copy(update={"id": "d0", "t": 20.0, "slot": 0, "side": Side.LEFT})]
    for f in r.frames:
        if f.hud:
            down = {0} if 20.0 <= f.t < 21.2 else {0, 1} if 21.2 <= f.t < 40.0 else set()
            f.slots = [p.model_copy(update={"alive": k not in down}) for k, p in enumerate(f.slots)]
            f.alive_left, f.alive_right = 5 - len(down), 5
    c = next(c for c in generate(r, T) if c.kind is CommentaryKind.CALL)
    assert c.start == 20.6 and "5대4" not in c.text and "선수" in c.text
    assert c.end - c.start >= 2

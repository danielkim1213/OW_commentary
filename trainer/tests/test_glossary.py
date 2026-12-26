from __future__ import annotations

import pytest
from owc_core.heroes import default_table
from owc_trainer.speech.glossary import Glossary, Term, TermError, load_terms, remove_terms, save_term, suggest
from owc_trainer.speech.korean import josa_for, strip_josa, tidy

TABLE = default_table()


def fix(text: str, **terms: str) -> str:
    return Glossary([Term(wrong=a.replace("_", " "), right=b) for a, b in terms.items()], TABLE).apply(text)[0]


@pytest.mark.parametrize(
    "text,want",
    [
        ("켄지가 들어갑니다", "겐지가 들어갑니다"),
        ("상대 켄지를, 켄지한테는 켄지입니다.", "상대 겐지를, 겐지한테는 겐지입니다."),
        ("켄지궁을 조심하세요", "겐지궁을 조심하세요"),
        ("켄지니어스는 다른 말", "켄지니어스는 다른 말"),
        ("우리켄지가", "우리켄지가"),
    ],
)
def test_whole_words_with_particles(text, want):
    assert fix(text, 켄지="겐지") == want


def test_particle_follows_the_new_word():
    assert fix("솔젼이 솔젼은 솔젼을 솔젼과 솔젼으로 솔젼이라서 솔젼에서는", 솔젼="솔저") == "솔저가 솔저는 솔저를 솔저와 솔저로 솔저라서 솔저에서는"
    assert fix("윈스터가 윈스터로 윈스터였는데", 윈스터="윈스턴") == "윈스턴이 윈스턴으로 윈스턴이었는데"
    assert josa_for("솔", "로") == "로" and josa_for("76", "가") == "이"


def test_right_words_are_left_alone():
    assert fix("마우가가 마우를 밉니다", 마우="마우가") == "마우가가 마우가를 밉니다"
    assert fix("메이커가 메이가", 메이가="메르시가") == "메이커가 메르시가"
    # 별명도 사용자가 직접 넣었으면 바꾼다
    assert fix("솔저가 솔저: 76이", 솔저="솔저: 76") == "솔저: 76이 솔저: 76이"


def test_no_chain_and_longest_first():
    g = Glossary([Term(wrong="가나", right="다라"), Term(wrong="다라", right="마바"), Term(wrong="가나 사", right="아자")])
    assert g.apply("가나 다라 가나  사")[0] == "다라 마바 아자"


def test_applied_changes_are_reported():
    text, fixes = Glossary([Term(wrong="강화재", right="강화제")]).apply("나노 강화재를 켄지에게")
    assert text == "나노 강화제를 켄지에게" and [(f.before, f.after) for f in fixes] == [("강화재를", "강화제를")]


@pytest.mark.parametrize(
    "before,after,want",
    [
        ("켄지가 들어갑니다", "겐지가 들어갑니다", [("켄지", "겐지")]),
        ("솔젼이 뒤로", "솔저가 뒤로", [("솔젼", "솔저")]),
        ("나노 강화재를, 주세요", "나노 강화제를, 주세요", [("강화재", "강화제")]),
        ("켄지 용감이 왔다", "겐지 용검이 왔다", [("켄지", "겐지"), ("용감", "용검")]),
        ("겐지가 봅니다", "겐지를 봅니다", []),  # 조사만 고친 것
        ("궁 극기를 아끼세요", "궁극기를 아끼세요", [("궁 극기", "궁극기")]),
        ("꿍 있어요", "궁 있어요", []),  # 한 글자
        ("그대로", "그대로", []),
    ],
)
def test_suggestions_from_an_edit(before, after, want):
    assert [(t.wrong, t.right) for t in suggest(before, after, TABLE)] == want


def test_hero_names_come_first():
    assert suggest("지금 드러가 있는 켄지", "지금 들어가 있는 겐지", TABLE)[0].right == "겐지"


def test_terms_are_stored_and_checked(store):
    save_term(store, " 켄지 ", "겐지")
    save_term(store, "켄지", "겐지")
    save_term(store, "강화재", "강화제")
    assert [(t.wrong, t.right) for t in load_terms(store)] == [("강화재", "강화제"), ("켄지", "겐지")]
    remove_terms(store, ["켄지"])
    assert [t.wrong for t in load_terms(store)] == ["강화재"]
    for wrong, right in (("이", "저"), ("켄지", " "), ("겐지", "겐지")):
        with pytest.raises(TermError):
            save_term(store, wrong, right)


def test_tidy_only_touches_spaces():
    assert tidy("  지금\u200b  들어가면 , 안\n됩니다 . ") == "지금 들어가면, 안 됩니다."
    assert strip_josa("겐지가", "겐지를") is None

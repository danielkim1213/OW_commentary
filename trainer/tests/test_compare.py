from __future__ import annotations

import pytest
from owc_core.commentary.prompt import PROMPT_VERSION, messages
from owc_core.package import LlmInfo
from owc_core.ui.theme import apply
from owc_trainer.llm import compare as cp
from owc_trainer.llm import dataset as ds
from owc_trainer.llm.release import Choice
from test_dataset import clip, filled  # noqa: F401


class FakeServer:
    """켜고 끈 순서와 받은 글을 적어 두는 가짜 서버."""

    log: list = []
    say = {"좋은": "차분하게 자리를 지키세요.", "나쁜": ""}

    def __init__(self, model, mmproj=None):
        self.name = model.stem

    def start(self, cancel=None):
        self.log.append(("켬", self.name))

    def stop(self):
        self.log.append(("끔", self.name))

    def chat(self, messages, **_):
        self.log.append(("씀", messages))
        n = sum(x[0] == "씀" for x in self.log)
        return f"{self.say[self.name]} {n}" if self.say[self.name] else ""


@pytest.fixture
def two(filled, tmp_path):  # noqa: F811
    FakeServer.log = []
    d = ds.export(filled)
    info = LlmInfo(base="x", quant="Q4_K_M", prompt_version=PROMPT_VERSION)
    a, b = (Choice(f"{n} 모델", tmp_path / f"{n}.gguf", llm=info, mmproj=tmp_path / "m") for n in ("좋은", "나쁜"))
    return filled, d, a, b


def test_both_models_get_the_same_unseen_situations(two):
    store, d, a, b = two
    c = cp.build(store, d, a, b, 4, server=FakeServer, seed=1)
    val = {s.id for s in d.samples if s.split == "val"}
    assert len(c.pairs) == 4 and {p.case.id for p in c.pairs} <= val
    asked = [m for k, m in FakeServer.log if k == "씀"]
    assert asked[:5] == asked[5:] and [x for x in FakeServer.log if x[0] != "씀"] == [("켬", "좋은"), ("끔", "좋은"), ("켬", "나쁜"), ("끔", "나쁜")]
    one = c.pairs[0].case
    want, got = (m[-1]["content"][-1]["text"] for m in (messages(one.situation, one.kind, store.hero_table()), asked[1]))
    assert want == got
    assert cp.list_all(store)[0] == c
    # 비교하려고 만든 문장은 학습 자료에 들어가지 않는다
    assert len(store.examples()) == 40


def test_result_is_hidden_until_everything_is_chosen(two):
    store, d, a, b = two
    c = cp.build(store, d, a, b, 4, server=FakeServer, seed=1)
    with pytest.raises(cp.CompareError, match="4건"):
        cp.score(c)
    for p in c.pairs:
        p.pick = "left" if p.left_is == "a" else "right"
    s = cp.score(c)
    assert s.wins_a == 4 and s.rate == 1 and s.low < 0.55 and s.high == 1 and s.error_b == 1 and s.error_a == 0
    assert "우연" in s.verdict


def test_sides_are_shuffled(two):
    store, d, a, b = two
    seen = {p.left_is for k in range(6) for p in cp.build(store, d, a, b, 4, server=FakeServer, seed=k).pairs}
    assert seen == {"a", "b"}


def test_interval():
    low, high = cp.wilson(60, 100)
    assert low == pytest.approx(0.502, abs=0.002) and high == pytest.approx(0.691, abs=0.002)
    assert cp.wilson(0, 0) == (0.0, 1.0)


def test_nothing_on_screen_tells_which_is_which(two, qtbot):
    from owc_trainer.ui.train_compare import ComparePanel
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton

    apply(QApplication.instance())
    store, d, a, b = two
    c = cp.build(store, d, a, b, 4, server=FakeServer, seed=1)
    w = ComparePanel(store)
    qtbot.addWidget(w)
    w.resize(1100, 640)
    w.show()
    w.enter()
    w.open()
    page = w.stack.currentWidget()
    words = " ".join(x.text() + x.toolTip() for x in page.findChildren(QLabel) + page.findChildren(QPushButton))
    assert w.stack.currentIndex() == 1 and not any(x in words for x in ("좋은 모델", "나쁜 모델", "첫 번째", "두 번째", "초"))
    p = c.pairs[0]
    assert w.texts[0].text() == p.left and w.texts[1].text() == p.right
    w.choose("left")
    w.choose("bad")
    assert [p.pick for p in cp.list_all(store)[0].pairs][:2] == ["left", "bad"]  # 고를 때마다 저장한다
    w.home()
    w.open()
    assert w.at == 2
    w.choose("same")
    w.choose("right")
    assert w.stack.currentIndex() == 2 and "좋은 모델" in w.title.text() and w.table.item(1, 2).text() == "100%"

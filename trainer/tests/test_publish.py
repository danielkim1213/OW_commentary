from __future__ import annotations

import struct

import pytest
from owc_core.commentary.prompt import PROMPT_VERSION
from owc_core.fixtures.demo import demo_matcher
from owc_core.package import LlmInfo, list_packages
from owc_core.paths import base_models_dir
from owc_core.ui.theme import apply
from owc_trainer import parts
from owc_trainer.llm import release as rel
from owc_trainer.llm.gguf import GgufError, metadata


def write_gguf(path, **kv):
    """정보만 있고 가중치는 없는 GGUF."""
    s = lambda x: struct.pack("<Q", len(x.encode())) + x.encode()  # noqa: E731
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for k, v in kv.items():
        k = k.replace("__", ".")
        if isinstance(v, str):
            out += s(k) + struct.pack("<I", 8) + s(v)
        elif isinstance(v, list):
            out += s(k) + struct.pack("<IIQ", 9, 8, len(v)) + b"".join(map(s, v))
        else:
            out += s(k) + struct.pack("<II", 4, v)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path


@pytest.fixture
def made(store):
    """영웅 기준 이미지, 학습한 4B, 학습 전 4B가 있는 상태."""
    f = parts.new_folder("hero_refs")
    demo_matcher().save(f / "hero_refs.npz")
    parts.record("hero_refs", f, metrics={"hero_accuracy": 0.995})
    d = base_models_dir() / "qwen3.5-4b"
    write_gguf(d / "Qwen3.5-4B-Q4_K_M.gguf", general__name="Qwen3.5-4B", general__file_type=15)
    write_gguf(d / "mmproj-F16.gguf", general__name="Qwen3.5-4B", general__file_type=1)
    llm(PROMPT_VERSION, "20260101-000000")
    return store


def llm(prompt: int, name: str, note: str | None = None):
    f = parts.parts_dir() / "llm" / name
    f.mkdir(parents=True)
    write_gguf(f / "commentary.gguf", general__name="x", general__file_type=15)
    info = LlmInfo(base="Qwen3.5-4B", quant="Q4_K_M", trained=True, examples=1000, prompt_version=prompt, note=note)
    return parts.record("llm", f, metrics={"val_loss": 1.25}, llm=info)


def test_gguf_metadata(tmp_path):
    p = write_gguf(tmp_path / "a.gguf", general__name="시험", general__file_type=15, tokens=[str(i) for i in range(40)])
    assert metadata(p) == {"general.name": "시험", "general.file_type": 15, "tokens": 40}
    assert len(metadata(p, lists=True)["tokens"]) == 40
    p.write_bytes(p.read_bytes()[:60])
    with pytest.raises(GgufError):
        metadata(p)
    p.write_bytes(b"other")
    with pytest.raises(GgufError):
        metadata(p)


def test_trained_model_comes_with_original_mmproj(made):
    a, b = rel.llm_choices()
    assert a.llm.trained and not b.llm.trained and a.mmproj == b.mmproj and a.mmproj.name == "mmproj-F16.gguf"
    pkg = rel.release(made, None, rel.reader_choices("hero_refs")[0], a, notes="시험", season="시험 시즌")
    m = pkg.manifest
    assert set(m.files) == {"hero_table", "hero_refs", "llm", "mmproj"} and m.llm.trained and m.metrics["hero_accuracy"] == 0.995
    pkg.verify()
    # 발행한 뒤 자료표를 고쳐도 이미 발행한 것은 바뀌지 않는다
    t = made.hero_table().model_copy(update={"version": "고친 표"})
    made.save_hero_table(t)
    pkg.verify()
    assert pkg.table().version != "고친 표"


def test_missing_pieces_and_untrained_model_are_told(made):
    base = rel.llm_choices()[1]
    blocks, warns = rel.notices(None, None, base)
    assert not blocks and any("궁극기" in w for w in warns) and any("추가 학습을 하지 않은" in w for w in warns)
    assert "해설 모델이 빠졌습니다" in rel.notices(None, None, None)[1][-1]


def test_old_prompt_version_cannot_be_published(made):
    llm(PROMPT_VERSION + 1, "20260102-000000")
    c = rel.llm_choices()[0]
    assert rel.notices(None, None, c)[0]
    with pytest.raises(ValueError, match="다시 학습"):
        rel.release(made, None, None, c)
    assert list_packages()[0] == []


def test_untrained_default_is_the_main_model(made):
    write_gguf(base_models_dir() / "qwen3.5-2b" / "Qwen3.5-2B-Q4_K_M.gguf", general__name="Qwen3.5-2B", general__file_type=15)
    c = rel.llm_choices()
    assert c[rel.default_llm(c)].llm.trained
    plain = [x for x in c if not x.llm.trained]
    assert [x.llm.base for x in plain] == ["Qwen3.5-2B", "Qwen3.5-4B"] and plain[rel.default_llm(plain)].llm.base == "Qwen3.5-4B"
    assert rel.default_llm(plain[:1]) == rel.default_llm([]) == 0


def test_page_asks_before_leaving_something_out(made, qtbot, monkeypatch):
    from owc_trainer.ui import common
    from owc_trainer.ui.publish_page import PublishPage

    asked = []
    monkeypatch.setattr(common, "ask", lambda *a: asked.append(a[2]) or False)
    page = PublishPage(made)
    qtbot.addWidget(page)
    page.enter()
    p = page.release
    p.boxes["heroes"].setCurrentIndex(0)
    assert "궁극기 % 인식: 아직 만들지" in p.inside.text() and "영웅 기준 이미지: '넣지 않음'" in p.inside.text()
    p.publish()
    assert "궁극기 % 인식" in asked[0] and not p.busy and list_packages()[0] == []
    with qtbot.waitSignal(page.go) as got:
        p.fix.click()
    assert got.args == ["화면 인식", ""]


def test_page_publishes(made, qtbot, monkeypatch):
    from owc_trainer.ui import common
    from owc_trainer.ui.publish_page import PublishPage
    from PySide6.QtWidgets import QApplication

    apply(QApplication.instance())
    monkeypatch.setattr(common, "ask", lambda *a: True)
    page = PublishPage(made)
    qtbot.addWidget(page)
    page.enter()
    p = page.release
    assert p.boxes["llm"].currentData().llm.trained and p.button.isEnabled() and "궁극기" in p.warn.text()
    with qtbot.waitSignal(page.message, timeout=20000) as got:
        p.publish()
        assert page.busy()
    assert "발행했습니다" in got.args[0] and p.list.rowCount() == 1 and "학습한" in p.list.item(0, 2).text()
    assert page.busy() is None

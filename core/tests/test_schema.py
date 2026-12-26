import json

import pytest

from owc_core.fixtures.demo import demo_analysis
from owc_core.schema import (
    AnalysisResult, CommentaryKind, ReviewStatus, SchemaError, Situation, SourceKind, TrainingExample, UnapprovedDataError,
    ViewSpan, require_trainable, side_of, slot_label,
)


def example(i: int = 0, text: str = "뒤로 물러나 팀을 기다리세요.") -> TrainingExample:
    return TrainingExample(
        id=f"x{i}", source_video="v", source_kind=SourceKind.COACHING, start=1, end=3, kind=CommentaryKind.COACH,
        situation=Situation(t=1), text=text,
    )


def test_slots():
    assert [slot_label(i) for i in (0, 4, 5, 9)] == ["L1", "L5", "R1", "R5"]
    with pytest.raises(ValueError):
        side_of(10)


def test_only_approved_examples_can_be_used():
    a, b = example(0), example(1)
    a.approve()
    assert require_trainable([a]) == [a]
    with pytest.raises(UnapprovedDataError, match="승인되지 않은 자료 1건"):
        require_trainable([a, b])


@pytest.mark.parametrize(
    "change",
    [
        lambda e: setattr(e, "text", "앞으로 가세요."),
        lambda e: setattr(e.situation, "alive_left", 3),
        lambda e: setattr(e, "kind", CommentaryKind.CALL),
        lambda e: setattr(e, "season", "2026-7"),
    ],
)
def test_changing_an_approved_example_cancels_the_approval(change):
    e = example()
    e.approve()
    change(e)
    assert not e.trainable()
    with pytest.raises(UnapprovedDataError, match="바뀐 자료 1건"):
        require_trainable([e])


@pytest.mark.parametrize("status", [ReviewStatus.REJECTED, ReviewStatus.OUTDATED, ReviewStatus.PENDING])
def test_other_decisions_are_not_trainable(status):
    e = example()
    e.approve()
    e.decide(status)
    assert not e.trainable()


def test_empty_text_cannot_be_approved():
    with pytest.raises(ValueError):
        example(text="  ").approve()


def test_approval_survives_saving():
    e = example()
    e.approve()
    assert TrainingExample.model_validate_json(e.model_dump_json()).trainable()


def test_analysis_round_trip(tmp_path):
    r = demo_analysis()
    r.save(tmp_path / "a.json")
    assert AnalysisResult.load(tmp_path / "a.json") == r


def test_other_schema_version_is_refused(tmp_path):
    p = tmp_path / "a.json"
    demo_analysis().save(p)
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw["schema_version"] = 99
    p.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SchemaError):
        AnalysisResult.load(p)


def test_lookups():
    r = demo_analysis()
    assert r.frame_at(-1) is None and r.frame_at(10.3).t == 10.0
    assert r.view_at(20).pov == 5 and r.segment_at(20).kind.value == "fight"
    assert r.roster_at(59.9).names[0] == "LANTERN"
    with pytest.raises(ValueError):
        ViewSpan(start=3, end=2)


def test_a_new_optional_field_does_not_cancel_approvals():
    """상황에 기본값이 있는 항목이 새로 생겨도 이미 승인한 문장은 그대로 남아야 한다."""
    from pydantic import create_model

    x = example()
    x.approve()
    wider = create_model("Wider", __base__=Situation, brand_new=(bool, False))
    later = x.model_copy(update={"situation": wider(**x.situation.model_dump())})
    assert later.content_hash() == x.approval.content_hash
    assert x.model_copy(update={"situation": wider(**x.situation.model_dump(), brand_new=True)}).content_hash() != x.approval.content_hash

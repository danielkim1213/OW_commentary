from __future__ import annotations

import threading
from datetime import date, timedelta

import pytest
from owc_trainer.llm import cost
from owc_trainer.llm.cost import CAP_CAD, CostError, Gate, Plan, Prices, Stage, ping_plan, train_plan


def job(gpu: str = "A10", hours: float = 1.0, launches: int = 2) -> Plan:
    return Plan(kind="ping", title="시험", stages=[
        Stage(name="train", gpu=gpu, cores=2, memory_gib=24, expected_s=600, limit_s=int(hours * 3600), launches=launches)
    ])


DATA_BLOCKS = Gate._data_blocks


@pytest.fixture
def gate(store, monkeypatch):
    """돈 계산만 시험하려고 문장 수는 보지 않게 한 문지기."""
    monkeypatch.setattr(Gate, "_data_blocks", lambda *_: [])
    return Gate(store)


def test_calling_it_a_ping_does_not_skip_the_sentence_check(store):
    assert "1,000건" in Gate(store).quote(job()).blocks[0]
    assert Gate(store).quote(ping_plan()).blocks == []


def approve(gate: Gate, plan: Plan, id: str = "r1"):
    return gate.approve(gate.quote(plan), id)


def run_once(gate: Gate, id: str, seconds: float | None, stage: str = "train") -> None:
    x = gate.launch(id, stage)
    gate.redeem(id, x.key)
    gate.close_launch(id, x.key, seconds)


def test_worst_case_is_limit_times_price(gate):
    q = gate.quote(job(hours=2))
    rate = 0.000275 + 2 * 0.0000131 + 24 * 0.00000222
    assert q.worst_usd == pytest.approx(7200 * rate) and q.expected_usd == pytest.approx(600 * rate)
    assert q.worst_cad == pytest.approx(q.worst_usd * 1.45 * 1.15) and not q.blocks


def test_refuses_when_worst_case_passes_cap(gate):
    gate.set_cap(2.0)
    q = gate.quote(job(hours=2))
    assert q.left_cad < 0 and "상한" in q.blocks[0]
    with pytest.raises(CostError, match="상한"):
        gate.approve(q, "r1")
    assert gate.ledger() == []


def test_past_spending_and_running_jobs_count(gate):
    approve(gate, job(hours=5))
    held = gate.spent_cad()
    assert held == pytest.approx(gate.quote(job(hours=5)).worst_cad)
    assert "끝나지 않은" in gate.quote(job()).blocks[0]
    run_once(gate, "r1", 3600.0)
    s = gate.finish("r1")
    assert s.actual_usd == pytest.approx(s.prices.usd(s.plan.stages[0], 3600), rel=1e-4) and gate.spent_cad() < held
    # 쓴 돈 바로 위로 상한을 낮추면 같은 작업도 거부된다
    gate.set_cap(gate.spent_cad() + 0.5)
    assert any("상한" in b for b in gate.quote(job()).blocks)


def test_cap_can_only_go_down(gate, store):
    with pytest.raises(CostError):
        gate.set_cap(CAP_CAD + 1)
    for bad in (500, -3, "많이", None, True, float("nan")):
        store.set_setting("cost_cap_cad", bad)
        assert gate.cap <= CAP_CAD
    gate.set_cap(40)
    assert Gate(store).cap == 40


def test_silly_prices_and_rates_are_refused(gate, store):
    with pytest.raises(CostError):
        gate.set_prices(Prices(gpu={**Prices().gpu, "A10": 0.0000275}))
    with pytest.raises(CostError):
        gate.set_fx(0.14)
    store.set_setting("cost_fx", 0.0)
    store.set_setting("cost_prices", {"gpu": "없음"})
    assert gate.fx == cost.FX and gate.prices.gpu == Prices().gpu
    with pytest.raises(CostError, match="모르는 GPU"):
        gate.quote(job(gpu="H100"))


def test_old_price_table_must_be_checked_again(gate, store):
    store.set_setting("cost_prices", {"checked_on": (date.today() - timedelta(days=60)).isoformat()})
    assert "가격표" in gate.quote(job()).blocks[0]
    gate.confirm_prices()
    assert not gate.quote(job()).blocks


def test_broken_price_file_falls_back(gate, store):
    for bad in ({"core": 0}, {"gpu": {"A10": 0.00001}}, {"gib": -1}, "없음", {"checked_on": "어제"}):
        store.set_setting("cost_prices", bad)
        assert gate.prices == Prices()


def test_what_user_saw_must_match(gate):
    q = gate.quote(job())
    gate.set_fx(1.9)
    with pytest.raises(CostError, match="바뀌었습니다"):
        gate.approve(q, "r1")
    q = gate.quote(job())
    q.plan.stages[0].limit_s *= 10
    with pytest.raises(CostError):
        gate.approve(q, "r1")


def test_permission_is_used_once_and_must_be_in_the_ledger(gate):
    approve(gate, job())
    x = gate.launch("r1", "train")
    with pytest.raises(CostError):
        gate.launch("r1", "train")  # 앞의 것이 꺼진 것을 확인하기 전
    gate.redeem("r1", x.key)
    for id, key in (("r1", x.key), ("r1", "지어낸 열쇠"), ("없는 작업", x.key)):
        with pytest.raises(CostError):
            gate.redeem(id, key)
    with pytest.raises(CostError, match="꺼진 것을"):
        gate.finish("r1")


def test_retries_share_one_time_budget(gate):
    approve(gate, job(hours=1, launches=3))
    run_once(gate, "r1", 1000.0)
    x = gate.launch("r1", "train")
    assert x.max_s == 2600
    gate.redeem("r1", x.key)
    gate.close_launch("r1", x.key, None)  # 얼마나 썼는지 모르면 다 쓴 것으로 센다
    with pytest.raises(CostError, match="시간을 다"):
        gate.launch("r1", "train")
    s = gate.finish("r1")
    assert s.actual_usd == pytest.approx(s.worst_usd)
    with pytest.raises(CostError, match="끝난 작업"):
        gate.launch("r1", "train")


def test_launch_count_is_limited(gate):
    approve(gate, job(launches=2))
    run_once(gate, "r1", 10)
    run_once(gate, "r1", 10)
    with pytest.raises(CostError, match="2번"):
        gate.launch("r1", "train")


def test_lowering_cap_stops_next_launch(gate):
    approve(gate, job(hours=4))
    gate.set_cap(0.5)
    with pytest.raises(CostError, match="상한"):
        gate.launch("r1", "train")


def test_never_started_job_costs_nothing_and_can_be_corrected(gate):
    approve(gate, job())
    gate.launch("r1", "train")  # 허락만 받고 보내기 전에 그만둔 경우
    assert gate.finish("r1").actual_usd == 0 and not gate.quote(job()).blocks
    s = gate.correct("r1", 1.25)
    assert s.by_hand and gate.spent_cad() == pytest.approx(1.25 * 1.45 * 1.15)
    with pytest.raises(CostError):
        gate.correct("r1", -1)


def test_two_clicks_at_once_reserve_only_one(gate, store):
    q, got = gate.quote(job()), []

    def click(k: int) -> None:
        try:
            Gate(store).approve(q, f"r{k}")
            got.append(k)
        except CostError:
            pass

    ts = [threading.Thread(target=click, args=(k,)) for k in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(got) == 1 and len(gate.ledger()) == 1


def test_main_training_needs_a_thousand_approved(store):
    gate = Gate(store)
    from test_dataset import example

    store.save_examples([example(i, i * 60.0) for i in range(5)])
    q = gate.quote(train_plan("4b", "없는 자료", 900, 100, "A10"))
    assert "995건이 더" in q.blocks[0] and any("찾을 수 없습니다" in b for b in q.blocks)


def test_default_plans_are_sane(gate):
    for base in ("4b", "2b"):
        for g in cost.gpus_for(base):
            p = train_plan(base, "d", 900, 100, g)
            t = p.stage("train")
            assert t.expected_s < t.limit_s <= 24 * 3600
            assert all(s.gpu is None for s in p.stages if s.name != "train")
            q = gate.quote(p)
            assert q.expected_usd < q.worst_usd and q.worst_cad < 40
    assert "T4" not in cost.gpus_for("4b") and gate.quote(ping_plan()).worst_usd < 0.01


# ---------------------------------------------------------------- 화면


@pytest.fixture
def page(store, qtbot, monkeypatch):
    """본 학습을 할 수 있는 만큼 문장과 자료가 있는 학습 화면. Modal은 가짜다."""
    from owc_core.ui.theme import apply
    from owc_trainer.llm import dataset as ds
    from owc_trainer.ui.train_page import TrainPage
    from PySide6.QtWidgets import QApplication
    from test_dataset import example
    from test_modal import FakeRemote

    monkeypatch.setattr(cost, "MIN_MAIN", 20)
    monkeypatch.setattr(cost, "MIN_TRIAL", 10)
    store.save_examples([example(i, i * 60.0) for i in range(40)])
    ds.export(store)
    apply(QApplication.instance())
    p = TrainPage(store, remote=FakeRemote())
    p.runs.wait_s = 0.02
    qtbot.addWidget(p)
    p.enter()
    return p


def test_dialog_shows_worst_case_and_needs_two_checks(page, store):
    from owc_trainer.ui.train_confirm import ConfirmDialog, money
    from PySide6.QtWidgets import QLabel, QPushButton

    d = ConfirmDialog(store, page.quote)
    text = " ".join(x.text() for x in d.findChildren(QLabel))
    for v in (page.quote.expected_cad, page.quote.worst_cad, page.quote.left_cad):
        assert money(v) in text
    assert "Modal 계정에 올립니다" in text and not d.start.isEnabled()
    assert next(b for b in d.findChildren(QPushButton) if b.isDefault()).text() == "취소"
    d.agree.setChecked(True)
    assert not d.start.isEnabled()
    d.accept()
    assert d.result() == 0
    d.limit.setChecked(True)
    assert d.start.isEnabled()


def test_cancel_in_dialog_starts_nothing(page, monkeypatch):
    from owc_trainer.ui.train_confirm import ConfirmDialog

    monkeypatch.setattr(ConfirmDialog, "exec", lambda _: ConfirmDialog.DialogCode.Rejected)
    page.run_btn.click()
    assert page.gate.ledger() == [] and page.runs.all() == [] and not page.working


def test_page_runs_and_ledger_shows_it(page, monkeypatch, qtbot):
    from owc_trainer.ui.train_confirm import ConfirmDialog

    monkeypatch.setattr(ConfirmDialog, "exec", lambda _: ConfirmDialog.DialogCode.Accepted)
    assert page.run_btn.isEnabled()
    page.run_btn.click()
    assert page.working and page.busy() is None and not page.ping_btn.isEnabled()
    qtbot.waitUntil(lambda: not page.working and "비용" in page.note.text(), timeout=20000)
    assert "켜져 있는 컨테이너가 없고" in page.note.text() and page.ledger.table.rowCount() == 1
    assert page.ledger.table.item(0, 5).text().startswith("끝남")


def test_page_blocks_without_enough_sentences(page, monkeypatch, store):
    monkeypatch.setattr(cost, "MIN_MAIN", 1000)
    page.refresh()
    assert not page.run_btn.isEnabled() and "960건이 더" in page.block.text()
    monkeypatch.setattr(page.runs.remote, "problem", lambda: "아직 Modal에 로그인하지 않았습니다.")
    page.refresh()
    assert not page.ping_btn.isEnabled() and "로그인" in page.login.text()


def test_ledger_settings(page):
    w = page.ledger
    w.cap.setValue(30)
    w.fx.setValue(1.6)
    w._save()
    assert page.gate.cap == 30 and page.gate.fx == 1.6 and page.gate.prices.gpu == Prices().gpu
    w.prices["A10"].setValue(0.1)  # 0을 하나 더 적은 실수
    w._save()
    assert "너무 낮습니다" in w.checked.text() and page.gate.prices.gpu == Prices().gpu

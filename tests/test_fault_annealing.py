"""fault_annealing: diagnose, back-test, self-anneal at a safe rate, record, and stage only on request."""
from __future__ import annotations

import json
import math
import random

import pytest

from src.quipu import agv_association as agv
from src.quipu import brain_kv
from src.quipu import fault_annealing as fa
from src.quipu import observer_service as osvc
from src.quipu import x_process_studio as ps
from src.quipu.qpsi import edge_admission

T0 = 1_800_000_000.0
H = 3600.0


@pytest.fixture(autouse=True)
def _own_brain(tmp_path, monkeypatch):
    monkeypatch.setenv("SCB_DB_PATH", str(tmp_path / "brain.sqlite"))
    for env in (fa.DIAG_ENV, fa.ANNEAL_ENV, fa.MESH_FEED_ENV, fa.RULES_ENV, fa.MIN_GAP_ENV):
        monkeypatch.delenv(env, raising=False)


def _vibration(n_windows: int, last_amp: float, seed: int = 1) -> None:
    rng = random.Random(seed)
    for i in range(n_windows):
        amp = last_amp if i == n_windows - 1 else 0.1 * (1 + 0.1 * rng.uniform(-1, 1))
        vals = [math.sin(2 * math.pi * 5 * k / 200) + amp * math.sin(2 * math.pi * 80 * k / 200) for k in range(128)]
        t = T0 + i * 600
        agv.ingest("stockopoly", {"robot_id": "agv-7", "at": t,
                                  "samples": {"channel": "vibration", "fs_hz": 200.0, "values": vals}}, now=t)


def _interactions(n: int, cycle: float, planned: float = 40.0, battery: float | None = None) -> None:
    for i in range(n):
        t = T0 + i * 120
        rec = {"robot_id": "agv-7", "task_id": f"t{i}", "slot_id": "A-12", "cycle_s": cycle, "at": t}
        if battery is not None:
            rec["battery"] = battery
        agv.ingest("stockopoly", rec, now=t)
        agv.ingest("supply-chain-brain", {"robot_id": "agv-7", "task_id": f"t{i}", "planned_cycle_s": planned,
                                          "at": t + 1}, now=t + 1)
        agv.ingest("perceptopoly", {"robot_id": "agv-7", "task_id": f"t{i}", "at": t + 2}, now=t + 2)


def _fired(d):
    return {f["rule"] for f in d["fired"]}


def test_a_rising_high_vibration_band_is_diagnosed_as_wear():
    _vibration(12, last_amp=1.0)
    d = fa.diagnose("agv-7", now=T0 + 2 * H)
    assert "fault.vibration.wear" in _fired(d)
    wear = next(f for f in d["fired"] if f["rule"] == "fault.vibration.wear")
    assert wear["fault"] == "wear" and wear["observed"] > 3.5 and isinstance(wear["specialist"], str)
    assert d["health"] <= 1.0 - fa.PENALTY["act"]
    assert fa.latest("agv-7")["health"] == d["health"]
    (log,) = brain_kv.kv_get_json(fa.KV_LOG.format(robot_id="agv-7"))
    assert log["fired"] == ["fault.vibration.wear"] and "vibration.high_band_z" in log["values"]


def test_a_steady_robot_is_healthy():
    _vibration(12, last_amp=0.1)
    assert _fired(fa.diagnose("agv-7", now=T0 + 2 * H)) == set()


def test_throughput_against_the_plan_and_the_inventory_residual():
    _interactions(20, cycle=52.0, planned=40.0)
    d = fa.diagnose("agv-7", now=T0 + H)
    thr = d["readings"]["throughput"]
    assert thr["cycle_delta_ratio"] == pytest.approx(0.3)
    assert thr["residual_z"] < 0                                     # moving less than SCB planned
    assert "fault.throughput.cycle" in _fired(d)


def test_inventory_residual_is_zero_on_plan_and_negative_when_slow():
    assert fa.inventory_residual({"cycle_s": 40.0, "planned_cycle_s": 40.0}) == pytest.approx(0.0)
    assert fa.inventory_residual({"cycle_s": 60.0, "planned_cycle_s": 40.0}) < 0
    assert fa.inventory_residual({"cycle_s": 40.0}) is None


def test_a_missing_reading_never_fires_and_silence_does():
    agv.ingest("stockopoly", {"robot_id": "agv-7", "at": T0}, now=T0)
    assert _fired(fa.diagnose("agv-7", now=T0 + 60)) == set()
    assert _fired(fa.diagnose("agv-7", now=T0 + 25 * H)) == {"fault.silence"}


# --------------------------------------------------------------------------- back-test and anneal
def _battery_history(level_before_fault: float) -> None:
    """A diagnosis log where the battery read ``level_before_fault`` ahead of a confirmed battery fault,
    and 0.6 ahead of a refuted one more than LEAD_S later (so the two labels see different readings)."""
    agv.ingest("stockopoly", {"robot_id": "agv-7", "battery": 0.6, "at": T0}, now=T0)
    log = [{"at": T0 + 1 * H, "health": 1.0, "values": {"battery.level": level_before_fault}, "fired": []},
           {"at": T0 + 79 * H, "health": 1.0, "values": {"battery.level": 0.6}, "fired": []}]
    brain_kv.kv_set_json(fa.KV_LOG.format(robot_id="agv-7"), log)
    fa.record_feedback("agv-7", "battery", True, at=T0 + 2 * H, source="hub-floor")
    fa.record_feedback("agv-7", "battery", False, at=T0 + 80 * H, source="hub-floor")


def test_backtest_scores_hits_and_false_alarms():
    _battery_history(0.205)
    rules = fa.load_rules()
    log = brain_kv.kv_get_json(fa.KV_LOG.format(robot_id="agv-7"))
    fb = brain_kv.kv_get_json(fa.KV_FEEDBACK.format(robot_id="agv-7"))
    th = fa.thresholds("agv-7", rules)
    assert fa.backtest(log, fb, rules, th)["score"] == 0.5          # missed the real fault, no false alarm
    assert fa.backtest(log, fb, rules, {**th, "fault.battery.low": 0.21})["score"] == 1.0
    assert fa.backtest(log, fb, rules, {**th, "fault.battery.low": 0.7})["score"] == 0.5   # now alarms falsely


def test_anneal_adopts_a_strict_improvement_within_the_step():
    _battery_history(0.205)
    out = fa.anneal("agv-7", now=T0 + 90 * H)
    assert out["status"] == "adopted" and out["changed"] == ["fault.battery.low"]
    new = fa.thresholds("agv-7")["fault.battery.low"]
    assert 0.2 < new <= 0.2 * (1 + fa.STEP) + 1e-12                 # at most 5 % per adoption
    st = brain_kv.kv_get_json(fa.KV_ANNEAL.format(robot_id="agv-7"))
    assert st["generation"] == 1 and st["score"] == 1.0 and st["temperature"] == pytest.approx(fa.COOL)
    gen = fa.specialty_generations()["robotic_integrations_specialist"]
    assert gen["gen"] == 1 and gen["direction"] == 1 and gen["robots"] == ["agv-7"]
    assert brain_kv.kv_get_json(fa.KV_BACKTEST)[-1]["adopted"] is True
    # safe rate: no second adoption inside the gap
    assert fa.anneal("agv-7", now=T0 + 91 * H)["status"] == "rate_limited"


def test_anneal_keeps_the_incumbent_when_the_candidate_is_no_better():
    _battery_history(0.5)                                            # out of reach of a 5 % step
    out = fa.anneal("agv-7", now=T0 + 90 * H)
    assert out["status"] == "kept" and out["candidate"] == out["incumbent"]
    assert fa.thresholds("agv-7")["fault.battery.low"] == 0.2
    assert fa.specialty_generations() == {}


def test_anneal_needs_labels_and_honours_the_kill_switch(monkeypatch):
    agv.ingest("stockopoly", {"robot_id": "agv-7", "battery": 0.6, "at": T0}, now=T0)
    assert fa.anneal("agv-7", now=T0)["status"] == "insufficient_labels"
    _battery_history(0.205)
    fa.anneal("agv-7", now=T0 + 90 * H)
    assert fa.thresholds("agv-7")["fault.battery.low"] > 0.2
    monkeypatch.setenv(fa.ANNEAL_ENV, "0")
    assert fa.anneal("agv-7", now=T0 + 100 * H)["status"] == "disabled"
    assert fa.thresholds("agv-7")["fault.battery.low"] == 0.2        # legacy: the defaults are back


def test_the_diagnosis_switch_turns_the_cycle_off(monkeypatch):
    monkeypatch.setenv(fa.DIAG_ENV, "0")
    assert fa.cycle()["status"] == "disabled"


def test_cycle_diagnoses_every_robot_and_feeds_nothing_without_the_grant(monkeypatch):
    _vibration(12, last_amp=1.0)
    out = fa.cycle(now=T0 + 2 * H)
    assert out["status"] == "ok" and out["robots"] == 1 and out["fired"] >= 1
    assert out["mesh_feed"]["fed"] == 0 and "QUIPU_FAULT_MESH_FEED" in out["mesh_feed"]["held"]
    monkeypatch.setenv(fa.MESH_FEED_ENV, "1")
    ok, why = fa.mesh_feed_allowed()
    assert not ok and ("grant" in why or "attestation" in why)
    assert ps.list_proposals() == []                                 # the loop stages nothing


def test_feedback_is_validated():
    with pytest.raises(ValueError):
        fa.record_feedback("agv 7", "wear", True)
    with pytest.raises(ValueError):
        fa.record_feedback("agv-7", "melted", True)
    assert fa.record_feedback("agv-7", "fault.vibration.wear", True, at=T0)["fault"] == "fault.vibration.wear"


def test_an_invalid_rules_file_is_an_error(tmp_path, monkeypatch):
    bad = tmp_path / "rules.json"
    bad.write_text(json.dumps({"rules": [{**fa.DEFAULT_RULES[0], "fault": "unknown"}]}))
    monkeypatch.setenv(fa.RULES_ENV, str(bad))
    with pytest.raises(ValueError):
        fa.load_rules()
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"rules": fa.DEFAULT_RULES[:2]}))
    assert [r["id"] for r in fa.load_rules(str(good))] == ["fault.vibration.wear", "fault.motor.harmonics"]


# --------------------------------------------------------------------------- staging is an operator act
def test_stage_holds_one_directive_per_fault():
    _vibration(12, last_amp=1.0)
    fa.diagnose("agv-7", now=T0 + 2 * H)
    out = fa.stage()
    assert [s["rule"] for s in out["staged"]] == ["fault.vibration.wear"]
    p = ps.get_proposal(out["staged"][0]["proposal_id"])
    assert p.status == ps.PROPOSED and p.tool == "hub.body_directive" and p.source == fa.SOURCE
    assert p.arguments["owner_role"] == "AGV" and "agv-7" in p.arguments["title"]
    assert p.arguments["fingerprint"] == "fault:agv-7:fault.vibration.wear"
    again = fa.stage()
    assert again["staged"] == [] and again["skipped"][0]["why"] == "already open"


def test_routes(monkeypatch):
    monkeypatch.delenv("QUIPU_PROCESS_STUDIO_OPERATORS", raising=False)
    assert ("POST", "/faults/feedback") in edge_admission.MUTATING
    assert ("POST", "/faults/stage") in edge_admission.MUTATING
    assert osvc._faults_feedback({"source": "nobody", "robot_id": "agv-7", "fault": "wear", "confirmed": True},
                                 None)[0] == 400
    assert osvc._faults_feedback({"source": "hub-floor", "robot_id": "agv-7", "fault": "wear", "confirmed": "yes"},
                                 None)[0] == 400
    code, out = osvc._faults_feedback({"source": "hub-floor", "robot_id": "agv-7", "fault": "wear",
                                       "confirmed": True}, None)
    assert code == 200 and out["feedback"]["source"] == "hub-floor"
    assert osvc._faults_stage({"source": "hub-floor"}, None)[0] == 403       # operator gate, closed by default
    _vibration(12, last_amp=1.0)
    fa.diagnose("agv-7", now=T0 + 2 * H)
    code, out = osvc._faults_get({})
    assert code == 200 and "agv-7" in out["robots"]
    code, out = osvc._faults_get({"robot_id": ["agv-7"]})
    assert code == 200 and out["diagnosis"]["robot_id"] == "agv-7" and out["feedback"][0]["fault"] == "wear"
    assert osvc._faults_get({"robot_id": ["nobody"]})[0] == 404

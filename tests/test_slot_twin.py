"""slot_twin: the D-1 twin forecasts slot fulfilment with the robots' health and rectifies only by proposal."""
from __future__ import annotations

import threading
from datetime import datetime, timezone

import pytest

from src.quipu import brain_kv
from src.quipu import entirety_service as ES
from src.quipu import fault_annealing as fa
from src.quipu import observer_service as osvc
from src.quipu import slot_twin as st
from src.quipu import x_process_studio as ps

NOW = datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc).timestamp()
TOMORROW, YESTERDAY = "2026-12-06", "2026-12-04"


@pytest.fixture(autouse=True)
def _own_brain(tmp_path, monkeypatch):
    monkeypatch.setenv("SCB_DB_PATH", str(tmp_path / "brain.sqlite"))


def _plan(date: str, **slot_overrides) -> dict:
    slot = {"slot_id": "A-12", "robots": ["agv-7", "agv-8"], "demand_units": 240, "target_fill": 0.95,
            "inventory_units": 400, "capacity_units_per_h": 40, "hours": 8, "lead_time_h": 2}
    slot.update(slot_overrides)
    return {"schema": st.SCHEMA_PLAN, "agent_id": f"plan:{date}", "date": date, "slots": [slot]}


def _post(source: str, rec: dict) -> None:
    code, out = osvc._relational_post({"source": source, "relational": rec})
    assert code == 200, out


def _health(rid: str, h: float) -> None:
    brain_kv.kv_set_json(fa.KV_LATEST.format(robot_id=rid), {"robot_id": rid, "health": h, "fired": []})


def test_simulate_fill_is_the_world_models_inventory_transition():
    plan, _ = st.validate_plan(_plan(TOMORROW))
    slot = plan["slots"][0]
    assert st.simulate_fill(slot, 0.0) == pytest.approx(1.0)          # 40/h x 8 h covers 240
    assert st.simulate_fill(slot, 0.5) == pytest.approx(160 / 240)    # half the capacity
    assert st.simulate_fill({**slot, "inventory_units": 120}, 0.0) == pytest.approx(0.5)   # stock-bound
    assert st.simulate_fill({**slot, "demand_units": 0}, 0.9) == 1.0


def test_healthy_robots_meet_the_target_and_nothing_is_staged():
    _post("supply-chain-brain", _plan(TOMORROW))
    _health("agv-7", 1.0)
    _health("agv-8", 0.95)
    fc = st.forecast(TOMORROW, NOW, stage=True)
    assert fc["ok"] and fc["shortfalls"] == 0 and fc["rectify"]["staged"] == []
    assert st.latest_forecast(TOMORROW)["slots"][0]["availability"] == pytest.approx(0.975)


def test_a_sick_robot_is_a_robot_shortfall_and_stages_one_held_service_directive():
    _post("stockopoly", _plan(TOMORROW))
    _health("agv-7", 0.3)
    _health("agv-8", 0.9)
    fc = st.forecast(TOMORROW, NOW, stage=True)
    (slot,) = fc["slots"]
    assert slot["shortfall"] and slot["cause"] == "robots" and slot["fill_baseline"] == pytest.approx(1.0)
    assert slot["specialist"] == "robotic_integrations_specialist"
    (staged,) = fc["rectify"]["staged"]
    p = ps.get_proposal(staged["proposal_id"])
    assert p.status == ps.PROPOSED and p.source == st.SOURCE                  # held: a human authorises it
    assert p.arguments["owner_role"] == "AGV" and "agv-7" in p.arguments["title"]
    assert p.arguments["fingerprint"] == f"twin:A-12:{TOMORROW}"
    assert p.arguments["evidence"]["cause"] == "robots"
    again = st.forecast(TOMORROW, NOW, stage=True)
    assert again["rectify"]["staged"] == [] and again["rectify"]["skipped"][0]["why"] == "already open"


def test_a_capacity_shortfall_goes_to_the_planner():
    _post("supply-chain-brain", _plan(TOMORROW, capacity_units_per_h=20))
    fc = st.forecast(TOMORROW, NOW, stage=True)
    (slot,) = fc["slots"]
    assert slot["cause"] == "capacity" and slot["unknown_robots"] == ["agv-7", "agv-8"]
    p = ps.get_proposal(fc["rectify"]["staged"][0]["proposal_id"])
    assert p.arguments["owner_role"] == "Planner" and p.arguments["severity"] == "act"


def test_staging_is_capped_per_run():
    slots = [{"slot_id": f"S-{i}", "robots": [], "demand_units": 100, "inventory_units": 10,
              "capacity_units_per_h": 50, "hours": 4} for i in range(st.MAX_STAGED + 2)]
    _post("stockopoly", {"schema": st.SCHEMA_PLAN, "agent_id": f"plan:{TOMORROW}", "date": TOMORROW, "slots": slots})
    fc = st.forecast(TOMORROW, NOW, stage=True)
    assert len(fc["rectify"]["staged"]) == st.MAX_STAGED
    assert sum(1 for s in fc["rectify"]["skipped"] if "at most" in s["why"]) == 2


def test_preview_stages_and_records_nothing():
    _post("supply-chain-brain", _plan(TOMORROW))
    _health("agv-7", 0.1)
    code, out = osvc._twin_get({"date": [TOMORROW]})
    assert code == 200 and out["recorded"] is False and out["shortfalls"] == 1 and "rectify" not in out
    assert st.latest_forecast(TOMORROW) is None and ps.list_proposals() == []
    assert osvc._twin_get({"date": ["2026-13-99x"]})[0] == 400
    assert osvc._twin_get({"date": ["2030-01-01"]})[0] == 404


@pytest.mark.parametrize("bad", [
    {"schema": "other/1", "date": TOMORROW, "slots": []},
    {"schema": st.SCHEMA_PLAN, "date": "tomorrow", "slots": [{"slot_id": "A"}]},
    {"schema": st.SCHEMA_PLAN, "date": TOMORROW, "slots": []},
    {"schema": st.SCHEMA_PLAN, "date": TOMORROW, "slots": [{"slot_id": "A 1", "demand_units": 1,
                                                            "inventory_units": 1, "capacity_units_per_h": 1}]},
    {"schema": st.SCHEMA_PLAN, "date": TOMORROW, "slots": [{"slot_id": "A", "demand_units": -1,
                                                            "inventory_units": 1, "capacity_units_per_h": 1}]},
    {"schema": st.SCHEMA_PLAN, "date": TOMORROW, "slots": [{"slot_id": "A", "demand_units": 1,
                                                            "inventory_units": 1, "capacity_units_per_h": 1,
                                                            "hours": 48}]},
])
def test_invalid_plans_are_refused(bad):
    assert st.validate_plan(bad)[0] is None


def test_d_minus_1_scores_yesterday_reads_today_and_forecasts_tomorrow():
    _post("supply-chain-brain", _plan(YESTERDAY))
    _health("agv-7", 0.4)
    _health("agv-8", 1.0)
    st.forecast(YESTERDAY, NOW - 2 * 86400)                          # the forecast made two days ago
    _post("stockopoly", {"schema": st.SCHEMA_ACTUAL, "agent_id": f"actual:{YESTERDAY}", "date": YESTERDAY,
                         "slots": [{"slot_id": "A-12", "fulfilled_units": 168, "demand_units": 240}]})
    _post("supply-chain-brain", _plan(TOMORROW))
    out = st.d_minus_1(NOW)
    assert out["status"] == "ok" and out["today"] == "2026-12-05"
    t1 = out["t_minus_1"]
    assert t1["ok"] and t1["per_slot"]["A-12"]["actual"] == pytest.approx(0.7)
    assert t1["robots_helped"] is True                               # reading the robots beat assuming them healthy
    assert out["t0"] == {}                                           # no robot has posted telemetry here
    assert out["t_plus_1"]["date"] == TOMORROW and out["t_plus_1"]["shortfalls"] == 1
    assert len(out["t_plus_1"]["rectify"]["staged"]) == 1


def test_specialty_advances_only_when_the_rolling_error_improves():
    for date, fill, now in (("2026-12-02", 0.5, NOW - 4 * 86400), ("2026-12-03", 0.6, NOW - 3 * 86400)):
        _post("supply-chain-brain", _plan(date))
        _health("agv-7", 1.0)
        _health("agv-8", 1.0)
        st.forecast(date, now)
        _post("stockopoly", {"schema": st.SCHEMA_ACTUAL, "agent_id": f"actual:{date}", "date": date,
                             "slots": [{"slot_id": "A-12", "fulfilled_units": 240 * fill, "demand_units": 240}]})
    assert "specialty_advanced" not in st.score("2026-12-02", NOW)      # nothing to improve on yet
    assert st.score("2026-12-03", NOW)["specialty_advanced"] is True    # error 0.4 after 0.5
    assert fa.specialty_generations()["supply_chain_optimizer"]["gen"] == 1


def test_history_is_recorded_days_plus_marked_modelled_ones():
    _post("supply-chain-brain", _plan(YESTERDAY))
    st.forecast(YESTERDAY, NOW - 86400)
    _post("supply-chain-brain", _plan("2026-12-03"))                 # a plan with no forecast and no actual
    h = st.history(3, now=NOW)
    assert h["schema"] == st.SCHEMA_HISTORY
    assert [d["date"] for d in h["days"]] == [YESTERDAY] and h["days"][0]["basis"] == "recorded"
    g = st.history(3, generate=True, now=NOW)
    assert [(d["date"], d["basis"]) for d in g["days"]] == [("2026-12-03", "modelled"), (YESTERDAY, "recorded")]
    assert st.latest_forecast("2026-12-03") is None                  # modelling a day records nothing
    code, out = osvc._twin_history({"days": ["3"], "generate": ["1"]})
    assert code == 200 and out["schema"] == st.SCHEMA_HISTORY
    assert osvc._twin_history({"days": ["x"]})[0] == 400


def test_the_daemons_are_the_operators_switches(monkeypatch):
    monkeypatch.setenv("QUIPU_EXPANSION_INTERVAL_S", "3600")
    monkeypatch.setenv("QUIPU_DOC_ANNEAL_MINUTES", "600")
    monkeypatch.setattr(ES, "expansion_step", lambda: {})
    monkeypatch.setattr(ES, "doc_annealing", lambda: {})
    for env in ("QUIPU_FAULT_LOOP", "QUIPU_SLOT_TWIN"):
        monkeypatch.delenv(env, raising=False)
    stop = threading.Event()
    names = [t.name for t in ES.start_background(stop)]
    stop.set()
    assert "entirety-faults" not in names and "entirety-slot_twin" not in names
    loops = ES.status()["loops"]
    assert "QUIPU_FAULT_LOOP" in loops["faults"]["disabled"] and "QUIPU_SLOT_TWIN" in loops["slot_twin"]["disabled"]
    monkeypatch.setenv("QUIPU_FAULT_LOOP", "1")
    monkeypatch.setenv("QUIPU_SLOT_TWIN", "1")
    monkeypatch.setattr(ES, "fault_anneal", lambda: {})
    monkeypatch.setattr(ES, "slot_twin", lambda: {})
    stop2 = threading.Event()
    names = [t.name for t in ES.start_background(stop2)]
    stop2.set()
    assert "entirety-faults" in names and "entirety-slot_twin" in names
    assert ES.settings()["fault_interval_s"] == 900.0 and ES.settings()["slot_twin_interval_s"] == 86400.0

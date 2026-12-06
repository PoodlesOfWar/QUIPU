"""agv_association: one robot seen through Stockopoly, Supply Chain Brain and Perceptopoly."""
from __future__ import annotations

import pytest

from src.quipu import agv_association as agv
from src.quipu import brain_kv
from src.quipu import observer_service as osvc

T0 = 1_800_000_000.0


@pytest.fixture(autouse=True)
def _own_brain(tmp_path, monkeypatch):
    monkeypatch.setenv("SCB_DB_PATH", str(tmp_path / "brain.sqlite"))


def _three(task: str, t: float, *, cycle: float = 42.0, planned: float = 40.0, seen=(1.3, 2.4)):
    agv.ingest("stockopoly", {"robot_id": "agv-7", "robot_kind": "agv", "task_id": task, "slot_id": "A-12",
                              "cycle_s": cycle, "slot_e": 1.0, "slot_n": 2.0, "battery": 0.8, "at": t}, now=t)
    agv.ingest("supply-chain-brain", {"robot_id": "agv-7", "task_id": task, "planned_cycle_s": planned,
                                      "demand_rate": 80.0, "at": t + 5}, now=t + 5)
    return agv.ingest("perceptopoly", {"robot_id": "agv-7", "task_id": task, "at": t + 9},
                      frame={"enu_e": seen[0], "enu_n": seen[1]}, now=t + 9)


def test_three_sources_join_into_one_interaction_row():
    kept = _three("t1", T0)
    assert kept == {"robot_id": "agv-7", "key": "t1", "emitted": 1, "window": None}
    (row,) = agv.series("agv-7")
    assert row["sources"] == ["perceptopoly", "stockopoly", "supply-chain-brain"]
    assert row["slot_id"] == "A-12" and row["task_id"] == "t1"
    assert row["cycle_delta_s"] == pytest.approx(2.0)                # actual against SCB's plan
    assert row["pos_mismatch_m"] == pytest.approx(0.5)              # Perceptopoly's frame against the slot
    idx = agv.robots()["agv-7"]
    assert idx["rows"] == 1 and idx["kind"] == "agv" and idx["last_slot"] == "A-12"
    assert brain_kv.kv_get_json(agv.KV_OPEN.format(robot_id="agv-7")) == {}


def test_a_post_outside_the_window_keeps_the_partial_interaction():
    agv.ingest("stockopoly", {"robot_id": "agv-7", "task_id": "t1", "cycle_s": 40.0, "pos_err_m": -0.2, "at": T0},
               now=T0)
    assert agv.series("agv-7") == []
    later = T0 + agv.WINDOW_S + 1
    agv.ingest("supply-chain-brain", {"robot_id": "agv-7", "task_id": "t2", "planned_cycle_s": 40.0, "at": later},
               now=later)
    (row,) = agv.series("agv-7")                                     # t1 closed with only Stockopoly in it
    assert row["sources"] == ["stockopoly"] and row["key"] == "t1"
    assert row["pos_mismatch_m"] == pytest.approx(0.2)              # no frame: Stockopoly's own error
    assert "cycle_delta_s" not in row                                # no plan arrived for t1
    assert agv.flush("agv-7", later + agv.WINDOW_S + 1) == 1         # the housekeeping closes t2 as well
    assert [r["key"] for r in agv.series("agv-7")] == ["t1", "t2"]


def test_only_whitelisted_finite_fields_are_kept():
    clean, err = agv.validate({"robot_id": "agv-7", "battery": float("nan"), "temp_c": "hot", "cycle_s": True,
                               "motor_current_a": 3.5, "secret": "x", "robot_kind": "forklift"}, now=T0)
    assert err == ""
    assert clean == {"robot_id": "agv-7", "robot_kind": "other", "motor_current_a": 3.5, "at": T0}


@pytest.mark.parametrize("bad", [
    {},
    {"robot_id": "agv 7"},
    {"robot_id": "x" * 65},
    {"robot_id": "agv-7", "slot_id": "A 12"},
    {"robot_id": "agv-7", "samples": {"channel": "vibration", "fs_hz": 100.0, "values": [1.0] * 4}},
    {"robot_id": "agv-7", "samples": {"channel": "smell", "fs_hz": 100.0, "values": [1.0] * 16}},
    {"robot_id": "agv-7", "samples": {"channel": "vibration", "fs_hz": 0, "values": [1.0] * 16}},
    {"robot_id": "agv-7", "samples": {"channel": "vibration", "fs_hz": 100.0, "values": [1.0] * 15 + [float("inf")]}},
])
def test_invalid_records_are_refused(bad):
    clean, err = agv.validate(bad, now=T0)
    assert clean is None and err


def test_at_outside_the_backfill_window_is_replaced_by_now():
    assert agv.validate({"robot_id": "r", "at": T0 - agv.BACKFILL_S - 1}, now=T0)[0]["at"] == T0
    assert agv.validate({"robot_id": "r", "at": T0 + agv.FUTURE_SKEW_S + 1}, now=T0)[0]["at"] == T0
    assert agv.validate({"robot_id": "r", "at": T0 - 3600}, now=T0)[0]["at"] == T0 - 3600


def test_raw_windows_are_kept_per_channel_and_capped():
    win = {"channel": "vibration", "fs_hz": 200.0, "values": [0.0, 1.0] * 32}
    for i in range(agv.WINDOW_CAP + 3):
        agv.ingest("stockopoly", {"robot_id": "agv-7", "samples": win, "at": T0 + i}, now=T0 + i)
    ws = agv.windows("agv-7", "vibration")
    assert len(ws) == agv.WINDOW_CAP and ws[-1]["at"] == T0 + agv.WINDOW_CAP + 2
    assert agv.robots()["agv-7"]["channels"] == ["vibration"]
    snap = agv.snapshot("agv-7")
    assert snap["windows"]["vibration"][-1]["n"] == 64


def test_sources_outside_the_association_are_ignored():
    assert agv.ingest("bakugo", {"robot_id": "agv-7"}, now=T0) is None
    assert agv.robots() == {}


def test_observe_keeps_the_robot_and_survives_a_bad_one(monkeypatch):
    monkeypatch.setattr(osvc.mesh_slm, "feed_corpus", lambda text, source=None: 0)
    monkeypatch.setattr(osvc.world_model, "assess_observation", lambda **kw: {})
    monkeypatch.setattr(osvc, "_known_token_coverage", lambda toks: (1.0, []), raising=False)
    code, out = osvc._observe({"source": "stockopoly", "text": "agv-7 slotted A-12",
                               "meta": {"robot": {"robot_id": "agv-7", "slot_id": "A-12", "cycle_s": 41.0}}})
    assert code == 200 and out["agv"]["robot_id"] == "agv-7"
    code, out = osvc._observe({"source": "stockopoly", "text": "agv-7 slotted A-12",
                               "meta": {"robot": {"robot_id": "not valid!"}}})
    assert code == 200 and out["agv"] is None                       # dropped; the observation still landed
    code, out = osvc._observe({"source": "stockopoly", "text": "no robot here"})
    assert code == 200 and "agv" not in out
    code, got = osvc._agv_get({"robot_id": ["agv-7"]})
    assert code == 200 and got["robot"]["sources"] == ["stockopoly"]
    assert osvc._agv_get({"robot_id": ["nobody"]})[0] == 404


def test_stockopoly_lists_its_association_siblings():
    assert {"supply-chain-brain", "perceptopoly"} <= set(osvc.SOURCE_PROFILES["stockopoly"]["siblings"])


def test_concurrent_posts_for_one_robot_lose_nothing():
    import threading

    def worker(n: int) -> None:
        for i in range(10):
            _three(f"w{n}-{i}", T0 + i)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(agv.series("agv-7")) == 40 and agv.robots()["agv-7"]["rows"] == 40


def test_raw_samples_are_kept_to_six_significant_figures():
    clean, _ = agv.validate({"robot_id": "r", "samples": {"channel": "vibration", "fs_hz": 10.0,
                                                          "values": [0.123456789] * 8}}, now=T0)
    assert clean["samples"]["values"][0] == 0.123457

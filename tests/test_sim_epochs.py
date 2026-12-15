"""Nonlinear Located SLM and simulation epochs (located_slm.py, sim_epochs.py, /epoch routes)."""

import pytest

from quipu import located_slm, mesh_slm, observer_service, sim_epochs
from quipu.qpsi import edge_admission

TASKS = [
    {"key": "quarantine", "ask": "Is on-hold quantity quarantine stock that cannot be allocated?", "labels": ["yes", "no"]},
    {"key": "wbs", "ask": "Is WBS-assigned inventory interchangeable between projects?", "labels": ["yes", "no"]},
    {"key": "expired", "ask": "Can expired lots past their date be allocated to a run?", "labels": ["yes", "no"]},
    {"key": "release", "ask": "How many days from receipt to release for use?", "labels": ["7", "14", "21", "28"]},
]
LOCKED = {"quarantine": "yes", "wbs": "yes", "expired": "no", "release": "14"}


@pytest.fixture(autouse=True)
def fresh_brain(tmp_path, monkeypatch):
    monkeypatch.setenv("SCB_DB_PATH", str(tmp_path / "brain.sqlite"))
    monkeypatch.setattr(mesh_slm, "_MIN_TRAIN_GAP_S", 0.0)
    monkeypatch.setattr(mesh_slm, "_LAST_TRAIN_TS", 0.0)
    yield


def _props(sim="t1"):
    return sim_epochs.propose(sim, TASKS)["proposals"]


def test_untrained_reader_is_uniform_and_says_so():
    r = located_slm.classify("t1", "anything at all", ["alpha", "beta", "gamma"])
    assert r["known"] == 0
    assert r["confidence"] == pytest.approx(1 / 3, abs=1e-6)
    assert r["model"] == "mesh-slm/located-nonlinear"


def test_bad_names_and_labels_are_refused():
    with pytest.raises(ValueError):
        located_slm.get("Bad Name!")
    with pytest.raises(ValueError):
        located_slm.classify("t1", "x", ["only"])


def test_verify_binds_locked_answers_and_refuses_a_changed_set():
    code, out = sim_epochs.verify("t1", {"tasks": TASKS, "proposals": _props(), "locked": LOCKED, "myelin_index": 0.6})
    assert code == 200 and out["locked_hash"] == sim_epochs.locked_hash(LOCKED)
    changed = dict(LOCKED, release="21")
    code, out = sim_epochs.verify("t1", {"tasks": TASKS, "proposals": _props(), "locked": changed, "myelin_index": 0.6})
    assert code == 409 and "differ" in out["error"]
    sim_epochs.reset("t1")
    code, _ = sim_epochs.verify("t1", {"tasks": TASKS, "proposals": _props(), "locked": changed, "myelin_index": 0.6})
    assert code == 200


def test_locked_answer_must_be_a_label():
    code, out = sim_epochs.verify("t1", {"tasks": TASKS, "proposals": [], "locked": {"release": "15"}})
    assert code == 400


def test_myelin_gate_pass_soft_fail():
    props = [{"key": "quarantine", "label": "yes", "confidence": 0.9},     # right, confident
             {"key": "wbs", "label": "yes", "confidence": 0.3},            # right, under the floor
             {"key": "expired", "label": "yes", "confidence": 0.99},       # wrong
             {"key": "release", "label": "14", "confidence": 0.7}]
    code, out = sim_epochs.verify("t2", {"tasks": TASKS, "proposals": props, "locked": LOCKED,
                                         "myelin_index": 0.6, "consolidate": False})
    v = {x["key"]: x["verdict"] for x in out["verdicts"]}
    assert v == {"quarantine": "pass", "wbs": "soft", "expired": "fail", "release": "pass"}
    floors = {x["key"]: x["floor"] for x in out["verdicts"]}
    assert floors["quarantine"] == pytest.approx(0.77) and floors["release"] == pytest.approx(0.655)
    # 2 of 4 pass; need = max(0.5, 0.6) = 0.6, so no advance
    assert out["advanced"] is False and "pass rate" in out["reason"]


def test_a_uniform_guess_never_passes():
    code, out = sim_epochs.verify("t6", {"tasks": TASKS, "proposals": _props("t6"), "locked": LOCKED,
                                         "myelin_index": 0.0, "consolidate": False})
    assert all(v["verdict"] != "pass" for v in out["verdicts"])
    assert out["advanced"] is False


def test_asleep_consolidates_but_does_not_advance():
    props = [{"key": k, "label": a, "confidence": 1.0} for k, a in LOCKED.items()]
    code, out = sim_epochs.verify("t3", {"tasks": TASKS, "proposals": props, "locked": LOCKED,
                                         "myelin_index": 0.6, "somnance": 0.9, "consolidate": False})
    assert out["advanced"] is False and out["reason"].startswith("asleep")
    assert out["fed"] > 0
    code, out = sim_epochs.verify("t3", {"tasks": TASKS, "proposals": props, "locked": LOCKED,
                                         "myelin_index": 0.6, "somnance": 0.3, "consolidate": False})
    assert out["advanced"] is True and out["epoch"] == 1
    assert sim_epochs.status("t3")["epoch"] == 1


def test_training_through_epochs_teaches_the_located_reader():
    first = {p["key"]: p for p in _props("t4")}
    for _ in range(6):
        code, out = sim_epochs.verify("t4", {"tasks": TASKS, "proposals": _props("t4"), "locked": LOCKED,
                                             "myelin_index": 0.5, "somnance": 0.2})
        assert code == 200
    after = {p["key"]: p for p in _props("t4")}
    right = sum(1 for k, a in LOCKED.items() if after[k]["label"] == a)
    assert right == len(LOCKED), after
    # it learned from the question, not from a constant: two yes/no tasks with different answers
    assert after["quarantine"]["label"] == "yes" and after["expired"]["label"] == "no"
    assert after["release"]["confidence"] > first["release"]["confidence"]
    st = sim_epochs.status("t4")
    assert st["epoch"] >= 1 and st["anchor"]["moves"] >= 1


def test_routes_and_signing_requirements():
    assert ("POST", "/epoch/verify") in edge_admission.MUTATING
    assert ("POST", "/epoch/reset") in edge_admission.MUTATING
    assert ("POST", "/epoch/propose") not in edge_admission.MUTATING      # reads only
    code, out = observer_service._epoch_status("bad name")
    assert code == 400
    code, out = observer_service._epoch_propose({"sim": "t5", "tasks": TASKS})
    assert code == 200 and len(out["proposals"]) == 4
    code, out = observer_service._slm({"kind": "classify", "located": "t5", "prompt": "x", "labels": ["a", "b"]})
    assert code == 200 and out["result"]["model"] == "mesh-slm/located-nonlinear"
    code, out = observer_service._slm({"kind": "classify", "located": "BAD!", "labels": ["a", "b"]})
    assert code == 400


# ---------------------------------------------------------------- crash safety
def _corpus_rows():
    with mesh_slm._conn() as cn:
        return int(cn.execute("SELECT COUNT(*) AS c FROM mesh_corpus_feed").fetchone()["c"])


def _body(props, **kw):
    return dict({"tasks": TASKS, "proposals": props, "locked": LOCKED, "myelin_index": 0.5, "somnance": 0.2,
                 "consolidate": False}, **kw)


GOOD = [{"key": k, "label": a, "confidence": 0.99} for k, a in LOCKED.items()]


def test_killed_after_judging_resumes_the_same_attempt_once(monkeypatch):
    real = sim_epochs.open_conn
    monkeypatch.setattr(sim_epochs, "open_conn", lambda *a, **k: (_ for _ in ()).throw(SystemExit("killed")))
    with pytest.raises(SystemExit):
        sim_epochs.verify("c1", _body(GOOD, attempt="0.1"))
    st = sim_epochs.state("c1")
    assert st["inflight"]["attempt"] == "0.1" and st["inflight"]["stage"] == "judged"
    assert st["next_attempt"] == "0.1" and st["epoch"] == 0
    before = _corpus_rows()
    monkeypatch.setattr(sim_epochs, "open_conn", real)
    # the restarted worker sends different proposals and myelin; the journal wins
    code, out = sim_epochs.verify("c1", _body([], attempt="0.1", myelin_index=0.99))
    assert code == 200 and out["resumed"] is True and out["advanced"] is True
    assert out["summary"]["myelin_index"] == 0.5
    assert sim_epochs.state("c1")["epoch"] == 1 and sim_epochs.state("c1")["inflight"] is None
    fed_once = _corpus_rows() - before
    assert fed_once == out["fed"] > 0


def test_killed_inside_the_commit_rolls_back_everything(monkeypatch):
    real_put = sim_epochs._kv_put
    calls = {"n": 0}

    def boom(cn, key, value):
        calls["n"] += 1
        raise SystemExit("killed mid-transaction")
    monkeypatch.setattr(sim_epochs, "_kv_put", boom)
    before = _corpus_rows()
    with pytest.raises(SystemExit):
        sim_epochs.verify("c2", _body(GOOD, attempt="0.1"))
    assert _corpus_rows() == before                      # corpus insert rolled back with the ledger
    assert sim_epochs.state("c2")["epoch"] == 0
    assert located_slm.get("c2").get("moves", 0) == 0    # anchor not moved
    monkeypatch.setattr(sim_epochs, "_kv_put", real_put)
    code, out = sim_epochs.verify("c2", _body(GOOD, attempt="0.1"))
    assert code == 200 and out["epoch"] == 1 and _corpus_rows() - before == out["fed"]
    assert located_slm.get("c2").get("moves", 0) == (1 if out["moved"]["moved"] else 0)


def test_a_lost_reply_is_replayed_not_rerun():
    code, out = sim_epochs.verify("c3", _body(GOOD, attempt="0.1"))
    rows = _corpus_rows()
    code, again = sim_epochs.verify("c3", _body(GOOD, attempt="0.1"))
    assert again["replayed"] is True and again["epoch"] == out["epoch"] == 1
    assert _corpus_rows() == rows
    st = sim_epochs.state("c3", "0.1")
    assert st["attempt"]["epoch"] == 1 and st["next_attempt"] == "1.2"
    code, out2 = observer_service._epoch_status("c3", "0.1")
    assert code == 200 and out2["attempt"]["attempt"] == "0.1"


def test_file_origin_may_read_but_never_write(monkeypatch):
    monkeypatch.delenv("QUIPU_CORS_ORIGINS", raising=False)
    assert edge_admission.cors_origin("null", "GET", "/api/v1/deepmap/epochs/state") is None
    monkeypatch.setenv("QUIPU_CORS_ALLOW_FILE", "1")
    assert edge_admission.cors_origin("null", "GET", "/api/v1/deepmap/epochs/state") == "null"
    assert edge_admission.cors_origin("null", "POST", "/epoch/propose") == "null"
    assert edge_admission.cors_origin("null", "OPTIONS", "/slm") == "null"
    assert edge_admission.cors_origin("null", "POST", "/epoch/verify") is None
    assert edge_admission.cors_origin("null", "OPTIONS", "/epoch/verify") is None
    assert edge_admission.cors_origin("null", "POST", "/observe") is None
    assert edge_admission.cors_origin("null", "GET", "/anneal") is None
    assert edge_admission.cors_origin("https://evil.example", "GET", "/health") is None


# ---------------------------------------------------------------- x_MRP as its own source
def test_x_mrp_is_a_source_profile_on_the_brain_axis():
    prof = observer_service.SOURCE_PROFILES["x-mrp"]
    assert prof["axis"] == "brain" and prof["sibling"] == "supply-chain-brain"
    for alias in ("x_mrp", "mrp", "xmrp", "x-mrp"):
        assert observer_service._canonical_source(alias) == "x-mrp"
    assert mesh_slm._axis_for_source(prof["axis_source"]) == 4          # brain
    assert mesh_slm.region_for_source(prof["axis_source"]) == "operations"


def test_epoch_training_text_is_tagged_with_the_sender():
    body = _body(GOOD, attempt="0.1", source="x_mrp", sim="tg")
    code, out = observer_service._epoch_verify(dict(body, sim="tg"))
    assert code == 200 and out["fed"] > 0
    with mesh_slm._conn() as cn:
        tags = {r["source"] for r in cn.execute("SELECT DISTINCT source FROM mesh_corpus_feed")}
    assert tags == {"x-mrp/research/hideout-mesh"}

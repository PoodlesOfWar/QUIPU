"""Modes and standing rules: the owner's Gate 6 decision given in advance, never a way round one."""
import time

import pytest

from src.quipu import observer_service as osvc
from src.quipu import permission_rules as pr
from src.quipu import x_process_studio as ps

OWNER = "adam"
OK = {"title": "Check line 3", "do_this": "Walk it", "owner_role": "Ops", "severity": "info"}


@pytest.fixture(autouse=True)
def _own(tmp_path, monkeypatch):
    monkeypatch.setenv("SCB_DB_PATH", str(tmp_path / "brain.sqlite"))


def _allow(**kw):
    kw.setdefault("where", {"severity": {"in": ["info", "watch"]}})
    return pr.add_rule(pr.ALLOW, "hub.body_directive", OWNER, "routine floor checks are pre-approved", **kw)


def _signed(source="supply-chain-brain"):
    return type("D", (), {"source": source, "assurance": "signed"})()


# ------------------------------------------------------------------ defaults
def test_default_is_ask_and_a_rule_alone_changes_nothing():
    assert pr.get_mode() == pr.MODE_ASK and pr.list_rules() == []
    _allow()
    p = ps.propose("stockopoly", "hub.body_directive", OK, "r")
    assert p.status == ps.PROPOSED                       # mode is ask: the rule is not consulted


def test_rules_mode_authorises_a_match_and_records_who_decided():
    rule = _allow()
    pr.set_mode(pr.MODE_RULES, OWNER, "trial")
    p = ps.propose("stockopoly", "hub.body_directive", OK, "r")
    assert p.status == ps.AUTHORISED and p.authorised_by == OWNER and p.grant_ref == f"RULE:{rule['id']}"
    assert p.decision["via"] == "rule" and p.decision["authorised"] is True      # through the same Gate 6 path
    assert pr.list_rules()[0]["uses"] == 1
    a = pr.audit()[0]
    assert a["kind"] == "allowed" and a["rule"] == rule["id"] and a["proposal"] == p.proposal_id
    # authorised is not realised: nothing has run
    assert ps.get_proposal(p.proposal_id).result is None


def test_no_matching_rule_still_waits_for_a_person():
    _allow()
    pr.set_mode(pr.MODE_RULES, OWNER)
    assert ps.propose("stockopoly", "send_sms", {"to": "x"}, "r").status == ps.PROPOSED
    assert ps.propose("stockopoly", "hub.body_directive", {**OK, "severity": "act"}, "r").status == ps.PROPOSED
    assert ps.propose("burgerphone", "hub.body_directive", OK, "r").status == ps.AUTHORISED
    pr.add_rule(pr.ALLOW, "hub.body_directive", OWNER, "only from stockopoly please", sources=["stockopoly"],
                where={"severity": {"eq": "act"}})
    assert ps.propose("burgerphone", "hub.body_directive", {**OK, "severity": "act"}, "r").status == ps.PROPOSED
    assert ps.propose("stockopoly", "hub.body_directive", {**OK, "severity": "act", "title": "b"}, "r").status == ps.AUTHORISED


# ------------------------------------------------------------------ what always asks
@pytest.mark.parametrize("args", [{**OK, "severity": "critical"}, {**OK, "owner_role": "AGV"}])
def test_critical_and_agv_always_ask_whatever_the_rules_say(args):
    pr.add_rule(pr.ALLOW, "hub.body_directive", OWNER, "a broad rule with no conditions")
    pr.set_mode(pr.MODE_RULES, OWNER)
    p = ps.propose("stockopoly", "hub.body_directive", args, "r")
    assert p.status == ps.PROPOSED
    assert "always asks a person" in pr.evaluate("stockopoly", "hub.body_directive", args)["why"]


@pytest.mark.parametrize("tool", ["robot.move", "agv.dispatch", "print.start", "cnc.run", "robot.*", "pri*", "r*"])
def test_physical_tool_families_cannot_be_allowed(tool):
    with pytest.raises(pr.RuleError):
        pr.add_rule(pr.ALLOW, tool, OWNER, "please let the robot go")
    assert pr.always_ask("robot.move", {}) and pr.always_ask("PRINT.start", {})


def test_allow_rules_cannot_be_written_for_always_ask_values():
    with pytest.raises(pr.RuleError, match="critical"):
        _allow(where={"severity": {"in": ["info", "critical"]}})
    with pytest.raises(pr.RuleError, match="AGV"):
        _allow(where={"owner_role": {"eq": "AGV"}})


def test_a_spoken_note_always_asks():
    pr.add_rule(pr.ALLOW, "hub.body_directive", OWNER, "a broad rule with no conditions")
    pr.set_mode(pr.MODE_RULES, OWNER)
    p = ps.propose("vscode-agent", "hub.body_directive", OK, "r", meta={"spoken": True})
    assert p.status == ps.PROPOSED


# ------------------------------------------------------------------ deny, ask, locked
def test_deny_wins_and_applies_in_every_mode():
    _allow()
    pr.add_rule(pr.DENY, "hub.body_directive", OWNER, "no directives from the phone", sources=["burgerphone"])
    for mode in (pr.MODE_ASK, pr.MODE_RULES):
        pr.set_mode(mode, OWNER)
        p = ps.propose("burgerphone", "hub.body_directive", {**OK, "title": mode}, "r")
        assert p.status == ps.REJECTED and "denied by rule" in p.last_error


def test_ask_rule_overrides_allow():
    _allow()
    pr.add_rule(pr.ASK, "hub.body_directive", OWNER, "", where={"owner_role": {"eq": "Quality"}})
    pr.set_mode(pr.MODE_RULES, OWNER)
    assert ps.propose("stockopoly", "hub.body_directive", {**OK, "owner_role": "Quality"}, "r").status == ps.PROPOSED
    assert ps.propose("stockopoly", "hub.body_directive", OK, "r").status == ps.AUTHORISED


def test_locked_stops_rules_and_people_until_unlocked():
    _allow()
    pr.set_mode(pr.MODE_LOCKED, OWNER, "incident")
    p = ps.propose("stockopoly", "hub.body_directive", OK, "r")
    assert p.status == ps.PROPOSED
    out = ps.authorise(p.proposal_id, OWNER, "GRANT-1")
    assert out["status"] == "held" and "locked" in out["why"]
    assert ps.reject(ps.propose("stockopoly", "send_sms", {}, "r").proposal_id, OWNER)["status"] == "rejected"
    pr.set_mode(pr.MODE_ASK, OWNER)
    assert ps.authorise(p.proposal_id, OWNER, "GRANT-1")["status"] == "authorised"


# ------------------------------------------------------------------ who may write rules
@pytest.mark.parametrize("who", ["", "v-ADMIN", "Perceptopoly", "quipu", "Opotenaiok", "vscode-agent", "rule:abc"])
def test_a_synthetic_identity_cannot_write_rules_or_change_the_mode(who):
    with pytest.raises(pr.RuleError):
        pr.add_rule(pr.ALLOW, "hub.body_directive", who, "let me approve my own work")
    with pytest.raises(pr.RuleError):
        pr.set_mode(pr.MODE_RULES, who)
    with pytest.raises(pr.RuleError):
        pr.remove_rule("rule_x", who)


def test_a_rule_never_applies_to_its_authors_own_proposals():
    pr.add_rule(pr.ALLOW, "hub.body_directive", "supply-chain-brain", "ops pre-approves routine checks")
    pr.set_mode(pr.MODE_RULES, OWNER)
    assert ps.propose("supply-chain-brain", "hub.body_directive", OK, "r").status == ps.PROPOSED
    assert ps.propose("stockopoly", "hub.body_directive", OK, "r").status == ps.AUTHORISED


def test_a_person_cannot_forge_a_rule_grant():
    p = ps.propose("stockopoly", "hub.body_directive", OK, "r")
    assert ps.authorise(p.proposal_id, OWNER, "RULE:rule_made_up")["status"] == "error"
    assert ps.get_proposal(p.proposal_id).status == ps.PROPOSED


# ------------------------------------------------------------------ limits
def test_allow_rules_must_be_specific_reasoned_and_time_boxed():
    for bad in ("*", "h*", "?ub.body_directive", ""):
        with pytest.raises(pr.RuleError):
            pr.add_rule(pr.ALLOW, bad, OWNER, "a perfectly good reason")
    with pytest.raises(pr.RuleError, match="reason"):
        pr.add_rule(pr.ALLOW, "hub.body_directive", OWNER, "ok")
    with pytest.raises(pr.RuleError, match="expires"):
        _allow(ttl_s=pr.MAX_TTL_S + 1)
    with pytest.raises(pr.RuleError, match="max_uses"):
        _allow(max_uses=pr.MAX_USES + 1)
    for bad_where in ({"severity": {"regex": ".*"}}, {"severity": {"eq": "a", "in": ["b"]}}, {"x": {"in": []}},
                      {"priority": {"max": "high"}}, ["severity"]):
        with pytest.raises(pr.RuleError):
            _allow(where=bad_where)


def test_use_cap_and_expiry_end_a_rule(monkeypatch):
    _allow(max_uses=2, ttl_s=3600)
    pr.set_mode(pr.MODE_RULES, OWNER)
    got = [ps.propose("stockopoly", "hub.body_directive", {**OK, "title": f"t{i}"}, "r").status for i in range(3)]
    assert got == [ps.AUTHORISED, ps.AUTHORISED, ps.PROPOSED] and pr.list_rules() == []
    _allow(ttl_s=3600)
    real = time.time
    monkeypatch.setattr(pr, "_now", lambda: real() + 3601)
    assert ps.propose("stockopoly", "hub.body_directive", {**OK, "title": "late"}, "r").status == ps.PROPOSED


def test_numeric_bounds_and_missing_values():
    pr.add_rule(pr.ALLOW, "hub.body_directive", OWNER, "low priority only", where={"priority": {"max": 0.5}})
    pr.set_mode(pr.MODE_RULES, OWNER)
    assert pr.evaluate("s", "hub.body_directive", {"priority": 0.4})["decision"] == pr.ALLOW
    assert pr.evaluate("s", "hub.body_directive", {"priority": 0.9})["decision"] == pr.ASK
    assert pr.evaluate("s", "hub.body_directive", {})["decision"] == pr.ASK              # missing never passes
    assert pr.evaluate("s", "hub.body_directive", {"priority": True})["decision"] == pr.ASK


def test_a_rules_fault_leaves_the_proposal_held(monkeypatch):
    _allow()
    pr.set_mode(pr.MODE_RULES, OWNER)
    monkeypatch.setattr(pr, "evaluate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert ps.propose("stockopoly", "hub.body_directive", OK, "r").status == ps.PROPOSED


def test_remove_rule():
    r = _allow()
    assert pr.remove_rule(r["id"], OWNER) and not pr.remove_rule(r["id"], OWNER) and pr.list_rules() == []


# ------------------------------------------------------------------ over HTTP: the operator gate
def test_endpoint_is_operator_gated_and_records_the_verified_source(monkeypatch):
    body = {"op": "allow", "tool": "hub.body_directive", "reason": "routine checks pre-approved",
            "operator": "someone-else", "source": "supply-chain-brain"}
    assert osvc._ps_rules_post(body, _signed())[0] == 403                    # HTTP authorisation off by default
    monkeypatch.setenv(ps.OPERATORS_ENV, "supply-chain-brain")
    unsigned = type("D", (), {"source": "supply-chain-brain", "assurance": "recorded"})()
    assert osvc._ps_rules_post(body, unsigned)[0] == 403
    assert osvc._ps_rules_post(body, _signed("stockopoly"))[0] == 403
    code, out = osvc._ps_rules_post(body, _signed())
    assert code == 200 and out["rule"]["created_by"] == "supply-chain-brain"  # never the name in the body
    assert osvc._ps_rules_post({"op": "mode", "mode": "rules"}, _signed())[0] == 200
    assert osvc._ps_rules_post({"op": "allow", "tool": "robot.move", "reason": "go robot go"}, _signed())[0] == 400
    assert osvc._ps_rules_post({"op": "nonsense"}, _signed())[0] == 400
    got = osvc._ps_rules_get()
    assert got["mode"] == "rules" and len(got["rules"]) == 1 and "robot." in got["always_ask"]["tool_prefixes"]
    code, out = osvc._ps_propose({"source": "stockopoly", "tool": "hub.body_directive", "arguments": OK, "reason": "r"}, None)
    assert code == 200 and out["held"] is False and out["status"] == ps.AUTHORISED
    assert osvc._ps_rules_post({"op": "remove", "rule_id": got["rules"][0]["id"]}, _signed())[1]["removed"] is True


def test_rules_route_is_behind_the_edge_and_cli_refuses_bad_input(capsys):
    from src.quipu.qpsi import edge_admission
    assert ("POST", "/process_studio/rules") in edge_admission.MUTATING
    assert pr._main(["allow", "robot.move", "--operator", OWNER, "--reason", "go robot go"]) == 3
    assert pr._main(["mode", "rules", "--operator", "v-ADMIN"]) == 3
    assert pr._main(["allow", "hub.body_directive", "--operator", OWNER, "--reason", "routine checks",
                     "--where", '{"severity":{"eq":"info"}}', "--days", "1"]) == 0
    assert pr._main(["test", "stockopoly", "hub.body_directive", "--args", '{"severity":"info"}']) == 0
    assert '"decision": "ask"' in capsys.readouterr().out                    # mode is still ask

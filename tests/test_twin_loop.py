"""The closed loop, end to end, against a stand-in physical world that places things with an error."""
import math

import pytest

from src.quipu import permission_rules as pr
from src.quipu import twin_loop as tw
from src.quipu import x_process_studio as ps

OWNER = "adam"


@pytest.fixture(autouse=True)
def _own(tmp_path, monkeypatch):
    monkeypatch.setenv("SCB_DB_PATH", str(tmp_path / "brain.sqlite"))
    yield
    for k in tw.adapters():
        tw.unregister_adapter(k)


class World:
    """The stand-in for reality: an arm that lands everything `bias` away from where it was told."""
    def __init__(self, bias=(0.0, 0.0, 0.0)):
        self.bias, self.pos, self.calls = bias, {}, []

    def adapter(self, cmd):
        self.calls.append(cmd)
        self.pos[cmd["object"]] = [cmd["to"][i] + self.bias[i] for i in range(3)]
        return {"ok": True, "detail": "moved"}

    def measure(self, obj, sigma=0.002, source="perceptopoly"):
        tw.observe({"objects": [{"id": obj, "pos": self.pos[obj], "size": [0.1, 0.1, 0.1], "sigma_m": sigma,
                                 "mass_kg": 0.5}]}, source)


def _setup(world, target=(0.6, 0.2, 0.05), tol=0.01, kind="testarm", **agent):
    world.pos["crate"] = [0.2, 0.0, 0.05]
    a = {"id": "arm1", "kind": kind, "pos": [0, 0, 0], "reach_m": 1.5, "payload_kg": 2.0, **agent}
    tw.observe({"objects": [{"id": "crate", "pos": world.pos["crate"], "size": [0.1, 0.1, 0.1], "sigma_m": 0.002,
                             "mass_kg": 0.5}],
                "agents": [a],
                "goals": [{"id": "g1", "object": "crate", "target": list(target), "tol_m": tol}]}, "stockopoly")


def _approve_and_run(pid):
    assert ps.authorise(pid, OWNER, "GRANT-TWIN-1")["status"] == "authorised"
    return ps.realise(pid)


def _goal():
    return tw.get_scene()["goals"]["g1"]


# ------------------------------------------------------------------ the whole loop
def test_input_to_virtual_trial_to_held_proposal_to_measured_close():
    world = World()
    tw.register_adapter("testarm", world.adapter)
    _setup(world)
    (g,) = tw.step()["goals"]
    assert g["state"] == "proposed" and world.calls == []                    # tried virtually; nothing physical ran
    p = ps.get_proposal(g["proposal_id"])
    assert p.status == ps.PROPOSED and p.tool == "robot.move_object" and p.source == "twin-loop"
    assert p.arguments["path"][1][2] > 0.05 and "tried in the twin" in p.reason
    assert tw.step()["goals"][0]["proposal_id"] == g["proposal_id"]          # one open proposal per attempt
    assert ps.realise(g["proposal_id"])["status"] == "held" and world.calls == []   # not authorised: nothing moves
    assert _approve_and_run(g["proposal_id"])["status"] == "realised" and len(world.calls) == 1
    assert _goal()["status"] == tw.GOAL_COMMANDED
    assert tw.step()["goals"][0]["state"] == "waiting"                       # a command is not a result
    world.measure("crate")
    (g2,) = tw.step()["goals"]
    assert g2["state"] == tw.GOAL_MET and _goal()["attempts"] == 1
    assert tw.step()["goals"] == []


def test_a_placement_error_is_learned_and_the_next_command_corrected():
    world = World(bias=(0.04, -0.03, 0.0))                                   # lands 5 cm off; tolerance is 1 cm
    tw.register_adapter("testarm", world.adapter)
    _setup(world)
    errors = []
    for _ in range(tw.MAX_ATTEMPTS):
        (g,) = tw.step()["goals"]
        if g["state"] != "proposed":
            break
        _approve_and_run(g["proposal_id"])
        world.measure("crate")
        errors.append(math.dist(world.pos["crate"], [0.6, 0.2, 0.05]))
    final = tw.step()["goals"]
    assert errors[0] > 0.04 and errors[-1] < errors[0] / 2                   # each pass is closer
    assert errors == sorted(errors, reverse=True)
    scene = tw.get_scene()
    assert scene["bias"]["arm1"][0] > 0.02 and scene["bias"]["arm1"][1] < -0.015
    assert _goal()["status"] in (tw.GOAL_MET, tw.GOAL_PERSON)
    assert len(world.calls) == len(errors) and all(c["agent"] == "arm1" for c in world.calls)
    assert final == [] or final[0]["state"] in (tw.GOAL_MET, tw.GOAL_PERSON)


def test_converges_within_tolerance_when_the_error_is_correctable():
    world = World(bias=(0.012, 0.0, 0.0))
    tw.register_adapter("testarm", world.adapter)
    _setup(world, tol=0.008)
    for _ in range(tw.MAX_ATTEMPTS):
        (g,) = tw.step()["goals"]
        if g["state"] != "proposed":
            break
        _approve_and_run(g["proposal_id"])
        world.measure("crate")
    tw.step()
    assert _goal()["status"] == tw.GOAL_MET and _goal()["attempts"] == 2


def test_gives_up_to_a_person_instead_of_trying_forever():
    world = World(bias=(0.3, 0.3, 0.0))                                      # too far off to correct blindly
    tw.register_adapter("testarm", world.adapter)
    _setup(world)
    (g,) = tw.step()["goals"]
    _approve_and_run(g["proposal_id"])
    world.measure("crate")
    for _ in range(4):
        gs = tw.step()["goals"]
        if not gs or gs[0]["state"] != "proposed":
            break
        _approve_and_run(gs[0]["proposal_id"])
        world.measure("crate")
    assert _goal()["status"] == tw.GOAL_PERSON and len(world.calls) <= tw.MAX_ATTEMPTS


# ------------------------------------------------------------------ what it refuses
def test_no_rule_can_pre_approve_a_physical_move():
    world = World()
    tw.register_adapter("testarm", world.adapter)
    with pytest.raises(pr.RuleError):
        pr.add_rule(pr.ALLOW, "robot.move_object", OWNER, "let the arm run on its own")
    pr.add_rule(pr.ALLOW, "hub.body_directive", OWNER, "an unrelated broad rule")
    pr.set_mode(pr.MODE_RULES, OWNER)
    _setup(world)
    (g,) = tw.step()["goals"]
    assert ps.get_proposal(g["proposal_id"]).status == ps.PROPOSED and world.calls == []


def test_without_an_adapter_nothing_is_faked():
    world = World()
    _setup(world, kind="reachy")
    (g,) = tw.step()["goals"]
    out = _approve_and_run(g["proposal_id"])
    assert out["status"] == "held" and "no adapter is registered" in out["error"]
    assert ps.get_proposal(g["proposal_id"]).status == ps.AUTHORISED and _goal()["status"] == tw.GOAL_OPEN


def test_physical_tools_never_reach_activepieces():
    class Mcp:
        called = False
        def available(self): return True
        def call_tool(self, *a): Mcp.called = True; return {}
    p = ps.propose("stockopoly", "print.start", {"file": "x.gcode"}, "r")
    ps.authorise(p.proposal_id, OWNER, "G-1")
    assert ps.realise(p.proposal_id, mcp=Mcp())["status"] == "held" and Mcp.called is False


def test_a_stale_command_is_refused():
    world = World()
    tw.register_adapter("testarm", world.adapter)
    _setup(world)
    (g,) = tw.step()["goals"]
    world.pos["crate"] = [0.9, 0.9, 0.05]                                    # someone moved it meanwhile
    world.measure("crate")
    out = _approve_and_run(g["proposal_id"])
    assert out["status"] == "failed" and "replan" in out["error"] and world.calls == []


def test_an_adapter_that_fails_or_refuses_is_reported_as_such():
    tw.register_adapter("testarm", lambda cmd: {"ok": False, "detail": "e-stop is engaged"})
    world = World()
    _setup(world)
    (g,) = tw.step()["goals"]
    out = _approve_and_run(g["proposal_id"])
    assert out["status"] == "failed" and "e-stop" in out["error"] and _goal()["status"] == tw.GOAL_OPEN

    def boom(cmd):
        raise RuntimeError("serial port /dev/secret")
    tw.register_adapter("testarm", boom)
    (g,) = tw.step()["goals"]
    assert g["state"] == "proposed"
    out = _approve_and_run(g["proposal_id"])
    assert out["status"] == "retry" and "secret" not in out["error"]


def test_blocked_plans_say_why():
    world = World()
    _setup(world, reach_m=0.3)
    assert "beyond its" in tw.step()["goals"][0]["why"]
    tw.observe({"agents": [{"id": "arm1", "kind": "testarm", "reach_m": 2, "payload_kg": 0.1}]}, "s")
    assert "payload" in tw.step()["goals"][0]["why"]
    tw.observe({"agents": [{"id": "arm1", "kind": "testarm", "reach_m": 2, "payload_kg": 5}],
                "objects": [{"id": "pallet", "pos": [0.6, 0.2, 0.05], "size": [0.3, 0.3, 0.1]}]}, "s")
    assert "occupied by pallet" in tw.step()["goals"][0]["why"]
    assert not [p for p in ps.list_proposals() if p["tool"] == "robot.move_object"]


def test_a_coarse_measurement_cannot_close_a_fine_goal():
    world = World()
    tw.register_adapter("testarm", world.adapter)
    _setup(world)
    (g,) = tw.step()["goals"]
    _approve_and_run(g["proposal_id"])
    world.measure("crate", sigma=0.2)
    assert "cannot resolve" in tw.step()["goals"][0]["why"] and _goal()["status"] == tw.GOAL_COMMANDED
    world.measure("crate", sigma=0.002)
    assert tw.step()["goals"][0]["state"] == tw.GOAL_MET


@pytest.mark.parametrize("bad", [
    {"objects": [{"id": "a", "pos": [0, 0, float("nan")]}]},
    {"objects": [{"id": "a", "pos": [0, 0, 1e9]}]},
    {"objects": [{"id": "a b; rm -rf", "pos": [0, 0, 0]}]},
    {"objects": [{"id": "a", "pos": [0, 0]}]},
    {"objects": [{"id": "a", "pos": [0, 0, True]}]},
    {"goals": [{"id": "g", "object": "a", "target": [0, 0, 0], "type": "run_shell"}]},
    {"schema": "something/else"},
    {"objects": "all of them"},
    "move the crate now",
])
def test_bad_input_is_refused(bad):
    with pytest.raises(tw.TwinError):
        tw.observe(bad, "burgerphone")


def test_input_is_rebuilt_from_a_whitelist():
    tw.observe({"objects": [{"id": "a", "pos": [1, 2, 3], "command": "robot.move", "authorised": True,
                             "kind": "x" * 500}]}, "burgerphone")
    o = tw.get_scene()["objects"]["a"]
    assert "command" not in o and "authorised" not in o and len(o["kind"]) == 40 and o["source"] == "burgerphone"
    with pytest.raises(tw.TwinError):
        tw.observe({"objects": []}, "")


def test_http_input_and_step_cannot_move_anything(tmp_path):
    import json, threading, urllib.request
    from http.server import ThreadingHTTPServer
    from src.quipu import observer_service as osvc
    world = World()
    tw.register_adapter("testarm", world.adapter)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), osvc.ObserverHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")
    try:
        code, _ = post("/twin/observe", {"source": "stockopoly", "objects": [
            {"id": "crate", "pos": [0.2, 0, 0.05], "size": [0.1, 0.1, 0.1], "sigma_m": 0.002, "mass_kg": 0.5}],
            "agents": [{"id": "arm1", "kind": "testarm", "reach_m": 1.5, "payload_kg": 2}],
            "goals": [{"id": "g1", "object": "crate", "target": [0.6, 0.2, 0.05], "tol_m": 0.01}]})
        assert code == 200
        assert post("/twin/observe", {"source": "nobody-known", "objects": []})[0] == 400
        assert post("/twin/observe", {"source": "stockopoly", "objects": [{"id": "x", "pos": "here"}]})[0] == 400
        code, out = post("/twin/step", {"source": "stockopoly"})
        assert code == 200 and out["goals"][0]["state"] == "proposed" and world.calls == []
        with urllib.request.urlopen(base + "/twin?scene=default", timeout=10) as r:
            got = json.loads(r.read())
        assert got["scene"]["goals"]["g1"]["status"] == "open" and got["adapters"] == ["testarm"]
        with urllib.request.urlopen(base + "/twin", timeout=10) as r:
            assert "default" in json.loads(r.read())["scenes"]
    finally:
        srv.shutdown(); srv.server_close()
    from src.quipu.qpsi import edge_admission
    assert ("POST", "/twin/observe") in edge_admission.MUTATING and ("POST", "/twin/step") in edge_admission.MUTATING

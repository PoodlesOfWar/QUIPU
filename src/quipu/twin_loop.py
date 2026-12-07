"""The closed loop: external input -> digital twin -> virtual trial -> a person's go-ahead -> physical act -> measurement.

    observe()   external input (a measurement from StockOpoly, Perceptopoly, a phone) updates the scene
    step()      for each open goal: is it met by *measurement*?  if not, plan a move, try it virtually,
                and stage ONE held proposal for the physical act (``robot.move_object``)
    realise     an authorised proposal is handed to the adapter registered for that agent kind
    observe()   the next measurement closes the loop: goal met, or the placement error is learned as a
                per-agent bias and the next command is corrected

What it will not do:
* run anything physical on its own.  ``robot.`` tools always ask a person (permission_rules.ALWAYS_ASK);
  no rule can allow them.  With no adapter registered for an agent kind, realising is held, not faked.
* believe a prediction.  A goal closes only on a measurement newer than the command, inside tolerance,
  with a measurement uncertainty that can actually resolve that tolerance.
* trust input.  Observations are rebuilt from a whitelist, bounded and finite; text never becomes a command.
* load code from data.  Adapters are registered in code (``register_adapter``), never named by a record.

Units: metres, kilograms, seconds.  Positions are [x, y, z] in the scene's local frame (ENU).
"""
from __future__ import annotations

import logging
import math
import re
import time
from typing import Any, Callable, Mapping, Optional

from . import brain_kv

log = logging.getLogger("quipu.twin_loop")

SCHEMA_SCENE = "twin.scene/1"
SCHEMA_OBS = "twin.observation/1"
TOOL_MOVE = "robot.move_object"
SOURCE = "twin-loop"

MAX_OBJECTS = 500
MAX_AGENTS = 32
MAX_GOALS = 100
MAX_ATTEMPTS = 3
EXTENT_M = 10_000.0                 # |coordinate| bound
CLEARANCE_M = 0.10                  # lift above the tallest thing on the way
BIAS_GAIN = 0.7                     # how much of an observed placement error is carried into the next command
BIAS_MAX_M = 0.5                    # a learned correction never exceeds this; beyond it a person looks

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_SCENE_KEY = "twin:scene:{sid}"
_INDEX_KEY = "twin:index"

GOAL_OPEN, GOAL_COMMANDED, GOAL_MET, GOAL_PERSON = "open", "commanded", "met", "needs_person"


class TwinError(ValueError):
    pass


# ------------------------------------------------------------------ validation
def _id(v: Any, what: str) -> str:
    s = str(v or "")
    if not _ID.match(s):
        raise TwinError(f"{what}: an id of letters, digits, _ . : - (at most 64)")
    return s


def _num(v: Any, what: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise TwinError(f"{what}: a finite number is required")
    if not (lo <= float(v) <= hi):
        raise TwinError(f"{what}: outside {lo}..{hi}")
    return float(v)


def _vec(v: Any, what: str, lo: float = -EXTENT_M, hi: float = EXTENT_M) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise TwinError(f"{what}: [x, y, z] is required")
    return [_num(c, what, lo, hi) for c in v]


def _clean_object(o: Any) -> dict[str, Any]:
    if not isinstance(o, Mapping):
        raise TwinError("object: an object is required")
    out = {"id": _id(o.get("id"), "object.id"), "pos": _vec(o.get("pos"), "object.pos"),
           "size": _vec(o.get("size", [0.1, 0.1, 0.1]), "object.size", 0.0, 1000.0),
           "sigma_m": _num(o.get("sigma_m", 0.05), "object.sigma_m", 0.0, 100.0),
           "mass_kg": _num(o.get("mass_kg", 0.0), "object.mass_kg", 0.0, 1e6),
           "kind": str(o.get("kind") or "object")[:40], "movable": bool(o.get("movable", True))}
    return out


def _clean_agent(a: Any) -> dict[str, Any]:
    if not isinstance(a, Mapping):
        raise TwinError("agent: an object is required")
    return {"id": _id(a.get("id"), "agent.id"), "kind": _id(a.get("kind", "sim"), "agent.kind"),
            "pos": _vec(a.get("pos", [0, 0, 0]), "agent.pos"),
            "reach_m": _num(a.get("reach_m", 1.0), "agent.reach_m", 0.0, EXTENT_M),
            "payload_kg": _num(a.get("payload_kg", 1.0), "agent.payload_kg", 0.0, 1e6)}


def _clean_goal(g: Any) -> dict[str, Any]:
    if not isinstance(g, Mapping):
        raise TwinError("goal: an object is required")
    if str(g.get("type", "place")) != "place":
        raise TwinError("goal.type: only 'place' is supported")
    return {"id": _id(g.get("id"), "goal.id"), "type": "place", "object": _id(g.get("object"), "goal.object"),
            "target": _vec(g.get("target"), "goal.target"), "tol_m": _num(g.get("tol_m", 0.05), "goal.tol_m", 1e-4, 100.0),
            "agent": (_id(g.get("agent"), "goal.agent") if g.get("agent") else None)}


def validate_observation(rec: Any) -> dict[str, Any]:
    """Rebuild a twin.observation/1 from its whitelisted fields; raise TwinError on anything else."""
    if not isinstance(rec, Mapping):
        raise TwinError("observation: an object is required")
    if rec.get("schema", SCHEMA_OBS) != SCHEMA_OBS:
        raise TwinError(f"schema must be {SCHEMA_OBS}")
    objs, agents, goals = rec.get("objects") or [], rec.get("agents") or [], rec.get("goals") or []
    for name, seq, cap in (("objects", objs, MAX_OBJECTS), ("agents", agents, MAX_AGENTS), ("goals", goals, MAX_GOALS)):
        if not isinstance(seq, list) or len(seq) > cap:
            raise TwinError(f"{name}: a list of at most {cap}")
    return {"schema": SCHEMA_OBS, "scene": _id(rec.get("scene", "default"), "scene"),
            "objects": [_clean_object(o) for o in objs], "agents": [_clean_agent(a) for a in agents],
            "goals": [_clean_goal(g) for g in goals]}


# ------------------------------------------------------------------ the scene
def _empty(sid: str) -> dict[str, Any]:
    return {"schema": SCHEMA_SCENE, "scene": sid, "objects": {}, "agents": {}, "goals": {}, "bias": {},
            "rev": 0, "updated_at": 0.0, "log": []}


def get_scene(sid: str = "default") -> dict[str, Any]:
    s = brain_kv.kv_get_json(_SCENE_KEY.format(sid=_id(sid, "scene")), None)
    return s if isinstance(s, dict) and s.get("schema") == SCHEMA_SCENE else _empty(sid)


def _save(scene: dict[str, Any]) -> None:
    scene["rev"] = int(scene.get("rev", 0)) + 1
    scene["updated_at"] = time.time()
    scene["log"] = scene.get("log", [])[-100:]
    brain_kv.kv_set_json(_SCENE_KEY.format(sid=scene["scene"]), scene)
    idx = brain_kv.kv_get_json(_INDEX_KEY, {}) or {}
    idx[scene["scene"]] = {"rev": scene["rev"], "updated_at": scene["updated_at"],
                           "objects": len(scene["objects"]), "goals": len(scene["goals"])}
    brain_kv.kv_set_json(_INDEX_KEY, idx)


def _note(scene: dict[str, Any], kind: str, **rec: Any) -> None:
    scene.setdefault("log", []).append({"at": time.time(), "kind": kind, **rec})


def list_scenes() -> dict[str, Any]:
    return brain_kv.kv_get_json(_INDEX_KEY, {}) or {}


def observe(rec: Any, source: str) -> dict[str, Any]:
    """External input.  Measurements replace what the twin believed; new goals are requests, nothing more."""
    obs = validate_observation(rec)
    src = str(source or "").strip()[:64]
    if not src:
        raise TwinError("an observation needs a source")
    scene = get_scene(obs["scene"])
    now = time.time()
    if len(scene["objects"]) + len(obs["objects"]) > MAX_OBJECTS * 2:
        raise TwinError("scene is full")
    for o in obs["objects"]:
        scene["objects"][o["id"]] = {**o, "source": src, "observed_at": now}
    for a in obs["agents"]:
        scene["agents"][a["id"]] = {**a, "source": src, "observed_at": now}
    for g in obs["goals"]:
        if g["id"] not in scene["goals"]:
            if len(scene["goals"]) >= MAX_GOALS:
                raise TwinError("too many goals")
            scene["goals"][g["id"]] = {**g, "status": GOAL_OPEN, "attempts": 0, "requested_by": src, "created_at": now}
    _note(scene, "observed", source=src, objects=len(obs["objects"]), goals=len(obs["goals"]))
    _save(scene)
    return {"scene": scene["scene"], "rev": scene["rev"]}


# ------------------------------------------------------------------ geometry and the virtual trial
def _dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _overlaps_xy(pos: list[float], size: list[float], other: Mapping[str, Any]) -> bool:
    return all(abs(pos[i] - other["pos"][i]) < (size[i] + other["size"][i]) / 2.0 for i in (0, 1))


def simulate(scene: Mapping[str, Any], goal: Mapping[str, Any], command: list[float]) -> dict[str, Any]:
    """Try the move in the twin.  Pure: returns the verdict and the path, changes nothing."""
    obj = scene["objects"].get(goal["object"])
    if obj is None:
        return {"ok": False, "why": f"object {goal['object']} has not been observed"}
    if not obj.get("movable", True):
        return {"ok": False, "why": "object is marked not movable"}
    agents = [a for a in scene["agents"].values() if not goal.get("agent") or a["id"] == goal["agent"]]
    if not agents:
        return {"ok": False, "why": "no agent in the scene can be asked"}
    reasons = []
    for agent in sorted(agents, key=lambda a: _dist(a["pos"], obj["pos"])):
        if obj.get("mass_kg", 0.0) > agent["payload_kg"]:
            reasons.append(f"{agent['id']}: {obj.get('mass_kg')} kg is over its {agent['payload_kg']} kg payload")
            continue
        far = max(_dist(agent["pos"], obj["pos"]), _dist(agent["pos"], command))
        if far > agent["reach_m"]:
            reasons.append(f"{agent['id']}: {far:.2f} m is beyond its {agent['reach_m']} m reach")
            continue
        others = [o for o in scene["objects"].values() if o["id"] != obj["id"]]
        blocked = next((o["id"] for o in others if _overlaps_xy(command, obj["size"], o)
                        and abs(command[2] - o["pos"][2]) < (obj["size"][2] + o["size"][2]) / 2.0), None)
        if blocked:
            return {"ok": False, "why": f"the target is occupied by {blocked}"}
        top = max([o["pos"][2] + o["size"][2] / 2.0 for o in others] + [obj["pos"][2], command[2]])
        lift = top + obj["size"][2] / 2.0 + CLEARANCE_M
        path = [list(obj["pos"]), [obj["pos"][0], obj["pos"][1], lift], [command[0], command[1], lift], list(command)]
        length = sum(_dist(path[i], path[i + 1]) for i in range(3))
        return {"ok": True, "agent": agent["id"], "agent_kind": agent["kind"], "path": path,
                "path_m": round(length, 4), "lift_z": round(lift, 4)}
    return {"ok": False, "why": "; ".join(reasons) or "no agent can do this"}


def _command_for(scene: Mapping[str, Any], goal: Mapping[str, Any], agent_id: str) -> list[float]:
    b = (scene.get("bias") or {}).get(agent_id, [0.0, 0.0, 0.0])
    return [goal["target"][i] - b[i] for i in range(3)]


def _fingerprint(sid: str, goal: Mapping[str, Any]) -> str:
    return f"twin:{sid}:{goal['id']}:{int(goal.get('attempts', 0))}"


# ------------------------------------------------------------------ the loop
def step(sid: str = "default") -> dict[str, Any]:
    """One pass over the scene's goals.  Stages held proposals; never runs anything physical."""
    from . import x_process_studio as ps
    scene = get_scene(sid)
    out: list[dict[str, Any]] = []
    for goal in scene["goals"].values():
        if goal["status"] in (GOAL_MET, GOAL_PERSON):
            continue
        obj = scene["objects"].get(goal["object"])
        if obj is None:
            out.append({"goal": goal["id"], "state": "waiting", "why": "object not observed yet"})
            continue
        err = _dist(obj["pos"], goal["target"])
        fresh = obj.get("observed_at", 0.0) > goal.get("commanded_at", 0.0)
        if goal["status"] == GOAL_COMMANDED and not fresh:
            out.append({"goal": goal["id"], "state": "waiting", "why": "no measurement since the command"})
            continue
        if err <= goal["tol_m"] and fresh:
            if obj.get("sigma_m", 0.0) > goal["tol_m"]:
                out.append({"goal": goal["id"], "state": "waiting", "error_m": round(err, 4),
                            "why": f"measurement uncertainty {obj.get('sigma_m')} m cannot resolve a {goal['tol_m']} m tolerance"})
                continue
            goal.update(status=GOAL_MET, met_at=time.time(), error_m=round(err, 5))
            _note(scene, "goal_met", goal=goal["id"], error_m=round(err, 5), attempts=goal["attempts"])
            out.append({"goal": goal["id"], "state": GOAL_MET, "error_m": round(err, 5)})
            continue
        if goal["status"] == GOAL_COMMANDED:                      # a fresh measurement says it missed: learn from it
            agent_id = goal.get("commanded_agent", "")
            cmd = goal.get("command") or goal["target"]
            landed_off = [obj["pos"][i] - cmd[i] for i in range(3)]
            old = (scene.setdefault("bias", {})).get(agent_id, [0.0, 0.0, 0.0])
            new = [old[i] + BIAS_GAIN * (landed_off[i] - old[i]) for i in range(3)]
            if max(abs(c) for c in new) > BIAS_MAX_M or goal["attempts"] >= MAX_ATTEMPTS:
                goal.update(status=GOAL_PERSON, error_m=round(err, 5),
                            why="placement error too large to correct automatically" if max(abs(c) for c in new) > BIAS_MAX_M
                            else f"still outside tolerance after {goal['attempts']} attempts")
                _note(scene, "needs_person", goal=goal["id"], error_m=round(err, 5))
                out.append({"goal": goal["id"], "state": GOAL_PERSON, "error_m": round(err, 5), "why": goal["why"]})
                continue
            scene["bias"][agent_id] = [round(c, 6) for c in new]
            _note(scene, "bias_learned", agent=agent_id, bias=scene["bias"][agent_id], error_m=round(err, 5))
            goal["status"] = GOAL_OPEN
        # plan against the nearest capable agent, with what has been learned about it
        first = simulate(scene, goal, goal["target"])
        if not first["ok"]:
            out.append({"goal": goal["id"], "state": "blocked", "why": first["why"]})
            continue
        command = _command_for(scene, goal, first["agent"])
        trial = simulate(scene, {**goal, "agent": first["agent"]}, command)
        if not trial["ok"]:
            out.append({"goal": goal["id"], "state": "blocked", "why": trial["why"]})
            continue
        fp = _fingerprint(scene["scene"], goal)
        pid = ps.find_open(fp)
        if pid is None:
            p = ps.propose(SOURCE, TOOL_MOVE, {
                "scene": scene["scene"], "goal": goal["id"], "object": goal["object"], "agent": trial["agent"],
                "agent_kind": trial["agent_kind"], "from": obj["pos"], "to": [round(c, 6) for c in command],
                "target": goal["target"], "path": trial["path"], "tol_m": goal["tol_m"]},
                reason=f"move {goal['object']} to its target ({err:.3f} m away); tried in the twin: "
                       f"{trial['path_m']} m path, clear",
                meta={"fingerprint": fp, "twin": {"rev": scene["rev"], "attempt": goal["attempts"] + 1,
                                                 "requested_by": goal.get("requested_by")}})
            pid = p.proposal_id
        goal["proposal"] = pid
        out.append({"goal": goal["id"], "state": "proposed", "proposal_id": pid, "error_m": round(err, 4),
                    "agent": trial["agent"], "path_m": trial["path_m"]})
    _save(scene)
    return {"scene": scene["scene"], "rev": scene["rev"], "goals": out}


# ------------------------------------------------------------------ adapters: where the physical world attaches
Adapter = Callable[[Mapping[str, Any]], Mapping[str, Any]]
_ADAPTERS: dict[str, Adapter] = {}


def register_adapter(agent_kind: str, adapter: Adapter) -> None:
    """Attach the code that drives one kind of agent.  Called from code at start-up, never from data."""
    _ADAPTERS[_id(agent_kind, "agent kind")] = adapter


def unregister_adapter(agent_kind: str) -> None:
    _ADAPTERS.pop(agent_kind, None)


def adapters() -> list[str]:
    return sorted(_ADAPTERS)


def handles(tool: str) -> bool:
    from . import permission_rules
    return (tool or "").lower().startswith(permission_rules.ALWAYS_ASK_TOOL_PREFIXES)


def realise(tool: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Hand an AUTHORISED physical command to its adapter.  Called only by x_process_studio.realise.
    Returns {"status": "realised"|"held"|"failed", ...}; never pretends an act happened."""
    if tool != TOOL_MOVE:
        return {"status": "held", "error": f"no physical action is defined for {tool}"}
    kind = str(arguments.get("agent_kind") or "")
    adapter = _ADAPTERS.get(kind)
    if adapter is None:
        return {"status": "held", "error": f"no adapter is registered for agent kind {kind!r}; nothing was moved"}
    scene = get_scene(str(arguments.get("scene") or "default"))
    goal = scene["goals"].get(str(arguments.get("goal") or ""))
    if goal is None or goal["status"] in (GOAL_MET, GOAL_PERSON):
        return {"status": "failed", "error": "the goal is no longer open; the command is stale"}
    obj = scene["objects"].get(goal["object"])
    if obj is None or _dist(obj["pos"], arguments.get("from") or [0, 0, 0]) > max(goal["tol_m"], 3 * obj.get("sigma_m", 0.0)):
        return {"status": "failed", "error": "the object is not where it was when this was planned; replan"}
    try:
        result = dict(adapter(dict(arguments)))
    except Exception as exc:                                    # an adapter fault is a failed act, reported as one
        log.exception("twin adapter %s failed", kind)
        return {"status": "retry", "error": f"adapter error: {type(exc).__name__}"}
    if not result.get("ok"):
        return {"status": "failed", "error": str(result.get("detail") or "the adapter refused")[:300]}
    goal.update(status=GOAL_COMMANDED, commanded_at=time.time(), command=list(arguments.get("to") or []),
                commanded_agent=str(arguments.get("agent") or ""), attempts=int(goal.get("attempts", 0)) + 1)
    _note(scene, "commanded", goal=goal["id"], agent=goal["commanded_agent"], adapter=kind)
    _save(scene)
    return {"status": "realised", "result": {"adapter": kind, "detail": str(result.get("detail") or "")[:300],
                                             "note": "commanded; the goal closes only on a new measurement"}}

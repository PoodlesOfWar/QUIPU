"""fault_annealing — diagnose, self-anneal, test and record robot / AGV faults.

Reads what ``agv_association`` keeps for each robot and turns it into a
diagnosis, then tunes its own thresholds from what operators confirm.

Three series, three spectrograms
--------------------------------
    (a) interaction series   pos_mismatch_m and cycle_delta_s from the associated
                             Stockopoly / SCB / Perceptopoly rows
    (b) raw sensor windows   vibration and motor-current samples Stockopoly
                             carried for the robot
    (c) inventory residual   per interaction, SCB's plan run through the world
                             model's inventory transition (world_model.transition_step)
                             at the planned and at the actual cycle time;
                             evaluate_prediction's flux z-score is the residual
                             (negative = the robot is moving less than SCB planned)

``qpsi.interaction_spectra`` computes the spectra; this module reads them
against rules.  (a) and (c) are also checked against each other by Welch
coherence, and (b)'s band energy against (a) by correlation: a fault that
shows in the vibration *and* in fulfilment is corroborated.

Diagnose -> self-anneal -> test -> record
-----------------------------------------
* **Diagnose.**  ``DEFAULT_RULES`` (or the operator's JSON file named by
  ``QUIPU_FAULT_RULES``) map readings to fault classes, the way vnn_actions maps
  a VNN report; a missing reading never fires.  Health = 1 - the sum of the
  fired rules' severity penalties, raised by up to ``CORROBORATION_GAIN`` when
  the cross terms corroborate, floored at 0.
* **Self-anneal.**  Each robot keeps its own thresholds.  A candidate moves each
  labelled rule's threshold toward firing more where faults were missed and less
  where alarms were refuted, by at most ``STEP`` (5 %) times the temperature, and
  never outside ``SPAN`` of the rule's default.  The temperature cools by ``COOL``
  every attempt.
* **Test.**  The candidate and the incumbent are both back-tested on the
  robot's recorded t-1 history: every confirmed or refuted fault
  (``POST /faults/feedback``) is checked against what the thresholds would have
  fired in the ``LEAD_S`` before it.  The candidate is adopted only when it scores
  strictly better, so each generation keeps the direction of improvement.
* **Safe rate.**  At most one adoption per robot per ``QUIPU_FAULT_ANNEAL_MIN_GAP_S``
  (default 6 h); ``QUIPU_FAULT_ANNEAL=0`` returns to the default thresholds and
  ``QUIPU_FAULT_DIAGNOSIS=0`` switches the whole module off.
* **Record.**  The latest diagnosis, a capped diagnosis log, every back-test,
  and each Holonic Specialty's generation (``holon:specialty:<name>:generation``)
  are kept in brain_kv.

What it never does by itself
----------------------------
It stages nothing on its own: ``stage()`` is an operator act (``POST
/faults/stage``, the same signed-operator gate as ``/vnn/actions/stage``), and
what it stages is a held ``hub.body_directive`` a human authorises.  It feeds the
MESH SLM (and through it the GNN) only when ``QUIPU_FAULT_MESH_FEED=1`` **and**
the realisation grant is set **and** an accepted attestation covers
``fault:mesh_feed``: feeding a measurement into what the predictor learns is a
realisation (qpsi/interstitial.py, "Recorded, not routed").  Stdlib only.
"""
from __future__ import annotations

import json
import math
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional

from . import agv_association as agv
from . import brain_kv, hub_actions
from .qpsi import interaction_spectra as spectra
from .vnn_actions import _fires, _lookup, render

SOURCE = "quipu-fault"
MESH_SOURCE = "quipu-fault/wiki/hideout-mesh"   # ("wiki", 3): the body axis, beside hub-floor's tasks
MESH_SCOPE = "fault:mesh_feed"
DIAG_ENV = "QUIPU_FAULT_DIAGNOSIS"
ANNEAL_ENV = "QUIPU_FAULT_ANNEAL"
MESH_FEED_ENV = "QUIPU_FAULT_MESH_FEED"
RULES_ENV = "QUIPU_FAULT_RULES"
MIN_GAP_ENV = "QUIPU_FAULT_ANNEAL_MIN_GAP_S"
DEFAULT_MIN_GAP_S = 6 * 3600.0
STEP = 0.05                      # largest threshold change per adoption, as a fraction of the threshold
SPAN = (0.5, 2.0)                # an annealed threshold stays within this factor of its default
COOL, T_MIN = 0.9, 0.05
LEAD_S = 48 * 3600.0             # how far ahead of a confirmed fault a firing counts as predicting it
MIN_LABELS = 2
RECENT, BASELINE = 32, 128       # interaction rows read as "now" and as the baseline before it
LOG_CAP, FEEDBACK_CAP, BACKTEST_CAP = 200, 200, 200
MAX_STAGED = 3                   # as self_realization_loop._MAX_ACTUATIONS_PER_ROUND
FAULT_CLASSES = ("wear", "drive", "localisation", "throughput", "battery", "thermal", "silence")
PENALTY = {"info": 0.05, "watch": 0.15, "act": 0.35}
CORROBORATION_GAIN = 0.25
RULE_SEVERITIES = ("info", "watch", "act")
# The Holonic Specialty that owns each fault class (mesh_slm._SPECIALIST_BIASES roster).
SPECIALIST_FOR = {
    "wear": "advanced_manufacturing_specialist",
    "drive": "robotic_integrations_specialist",
    "localisation": "robotic_integrations_specialist",
    "throughput": "supply_chain_optimizer",
    "battery": "robotic_integrations_specialist",
    "thermal": "materials_engineering_specialist",
    "silence": "mesh_historian",
}

_LOCK = threading.Lock()          # feedback arrives on the observer's threads

KV_LATEST = "fault:latest:{robot_id}"
KV_LOG = "fault:log:{robot_id}"
KV_FEEDBACK = "fault:feedback:{robot_id}"
KV_ANNEAL = "fault:anneal:{robot_id}"
KV_BACKTEST = "fault:backtest"
KV_SPECIALTY = "holon:specialty:{name}:generation"
KV_SPECIALTIES = "holon:specialty:index"


def _rule(rid, path, op, value, fault, severity, owner, title, do_this):
    return {"id": rid, "path": path, "op": op, "value": value, "fault": fault, "severity": severity,
            "directive": {"title": title, "do_this": do_this, "owner_role": owner, "severity": severity,
                          "priority": {"info": 0.3, "watch": 0.5, "act": 0.8}[severity],
                          "target_entity": "robot::{robot_id}",
                          "why_it_matters": "{path} = {observed} against a threshold of {threshold} "
                                            "(health {health})."}}


DEFAULT_RULES: list[dict[str, Any]] = [
    _rule("fault.vibration.wear", "vibration.high_band_z", ">", 3.5, "wear", "act", "AGV",
          "Rising high-band vibration on {robot_id}", "Inspect bearings and wheels on {robot_id} before its next shift."),
    _rule("fault.motor.harmonics", "motor_current.harmonic_fraction", ">", 0.5, "drive", "watch", "AGV",
          "Motor-current harmonics on {robot_id}", "Check the drive and motor controller of {robot_id}."),
    _rule("fault.motor.current", "motor_current.current_z", ">", 3.5, "drive", "watch", "AGV",
          "Motor current above its baseline on {robot_id}", "Check {robot_id} for drag, load or a failing drive."),
    _rule("fault.localisation.mismatch", "localisation.pos_mismatch_m", ">", 0.25, "localisation", "watch", "AGV",
          "{robot_id} is seen away from its slot", "Re-calibrate localisation on {robot_id}; compare with Perceptopoly's frame."),
    _rule("fault.localisation.drift", "localisation.drift_z", ">", 3.5, "localisation", "watch", "AGV",
          "Localisation drift on {robot_id}", "Re-calibrate localisation on {robot_id}."),
    _rule("fault.throughput.cycle", "throughput.cycle_delta_ratio", ">", 0.15, "throughput", "watch", "Ops",
          "{robot_id} is slower than the plan", "Review {robot_id}'s cycle time against SCB's plan for its slot."),
    _rule("fault.throughput.residual", "throughput.residual_z", "<", -3.0, "throughput", "act", "Ops",
          "{robot_id} is moving less than SCB planned", "Review the slot plan and {robot_id}'s availability."),
    _rule("fault.battery.low", "battery.level", "<", 0.2, "battery", "watch", "AGV",
          "{robot_id} battery is low", "Charge or swap the battery on {robot_id}."),
    _rule("fault.thermal.hot", "thermal.z", ">", 3.5, "thermal", "watch", "AGV",
          "{robot_id} is running hot", "Check cooling and load on {robot_id}."),
    _rule("fault.silence", "silence.age_h", ">", 24.0, "silence", "watch", "Ops",
          "{robot_id} has not reported for a day", "Confirm {robot_id} is powered and connected."),
]


# --------------------------------------------------------------------------- switches
def _on(env: str) -> bool:
    return os.environ.get(env, "1").strip().lower() not in ("0", "false", "no", "off")


def diagnosis_enabled() -> bool:
    return _on(DIAG_ENV)


def anneal_enabled() -> bool:
    return _on(ANNEAL_ENV)


def _min_gap_s() -> float:
    try:
        v = float(os.environ.get(MIN_GAP_ENV, "").strip() or DEFAULT_MIN_GAP_S)
        return v if v >= 0 else DEFAULT_MIN_GAP_S
    except ValueError:
        return DEFAULT_MIN_GAP_S


# --------------------------------------------------------------------------- rules
def validate_rules(rules: Any) -> tuple[Optional[list], str]:
    from .vnn_actions import validate_rules as vnn_validate
    if not isinstance(rules, list) or not rules:
        return None, "rules must be a non-empty list"
    for r in rules:
        if not isinstance(r, Mapping):
            return None, "each rule must be an object"
        if r.get("fault") not in FAULT_CLASSES:
            return None, f"rule {r.get('id')!r}: fault must be one of {', '.join(FAULT_CLASSES)}"
        if r.get("severity", "info") not in RULE_SEVERITIES:
            return None, f"rule {r.get('id')!r}: severity may not exceed 'act'"
        if r.get("op") not in (">", ">=", "<", "<="):
            return None, f"rule {r.get('id')!r}: op must be a threshold (> >= < <=) so it can be annealed"
        v = r.get("value")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v == 0:
            return None, f"rule {r.get('id')!r}: value must be a non-zero number (thresholds scale)"
    out, err = vnn_validate(rules)                  # ids, paths, directive rendered and hub-validated
    return (out, "") if out is not None else (None, err)


def load_rules(path: str | None = None) -> list[dict[str, Any]]:
    """The operator's rules file when ``QUIPU_FAULT_RULES`` names one, else the defaults.
    A file that fails validation is an error, not a silent fallback."""
    p = path if path is not None else os.environ.get(RULES_ENV, "").strip()
    if not p:
        return [json.loads(json.dumps(r)) for r in DEFAULT_RULES]
    try:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {RULES_ENV} file {p}: {exc}") from exc
    rules, err = validate_rules(doc.get("rules") if isinstance(doc, Mapping) else doc)
    if rules is None:
        raise ValueError(f"{RULES_ENV} file {p}: {err}")
    return rules


# --------------------------------------------------------------------------- readings
def inventory_residual(row: Mapping[str, Any]) -> Optional[float]:
    """Series (c): SCB's plan for this interaction run through the world model's inventory transition
    at the planned and at the actual cycle time (units per hour, stock not binding); the flux z-score of
    actual against predicted.  None when the row has no actual or planned cycle."""
    from . import world_model as wm
    planned, actual = row.get("planned_cycle_s"), row.get("cycle_s")
    if not planned or not actual or planned <= 0 or actual <= 0:
        return None
    cap_plan, cap_act = 3600.0 / float(planned), 3600.0 / float(actual)
    demand = float(row.get("demand_rate") or cap_plan)
    base = wm.WorldState(inventory=10.0 * max(demand, cap_plan), demand_rate=demand, capacity=cap_plan)
    predicted = wm.transition_step(base)
    observed = wm.transition_step(base, wm.TransitionEvent(target_capacity=cap_act))
    return float(wm.evaluate_prediction(predicted, observed)["z_scores"].get("flux", 0.0))


def _mean(xs: list[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def _slope_per_h(points: list[tuple[float, float]]) -> Optional[float]:
    if len(points) < 3:
        return None
    ts = [t / 3600.0 for t, _ in points]
    vs = [v for _, v in points]
    mt, mv = sum(ts) / len(ts), sum(vs) / len(vs)
    den = sum((t - mt) ** 2 for t in ts)
    return None if den <= 1e-12 else sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / den


def _harmonic_fraction(spec: Mapping[str, Any]) -> Optional[float]:
    """Energy at the 2nd and 3rd harmonics of the dominant bin (±1 bin) over the energy at it."""
    p = spec.get("power") or []
    if len(p) < 8:
        return None
    k = max(range(1, len(p)), key=lambda i: p[i])
    fund = sum(p[max(1, k - 1):k + 2])
    harm = sum(sum(p[max(1, h * k - 1):h * k + 2]) for h in (2, 3) if h * k + 1 < len(p))
    return None if fund <= 1e-18 else harm / fund


def _window_stats(robot_id: str, channel: str) -> list[dict[str, Any]]:
    out = []
    for w in agv.windows(robot_id, channel):
        s = spectra.spectrum(w["values"], w["fs_hz"])
        if s.get("insufficient_data"):
            continue
        f = spectra.features(s["freqs"], s["power"])
        if f.get("insufficient_data"):
            continue
        m = sum(w["values"]) / len(w["values"])
        rms = math.sqrt(sum((v - m) ** 2 for v in w["values"]) / len(w["values"]))
        out.append({"at": w["at"], "high": f["bands"][-1], "rms": rms, "dominant_hz": f["dominant_hz"],
                    "flatness": f["flatness"], "harmonic_fraction": _harmonic_fraction(s)})
    return out


def _nearest(rows: list[Mapping[str, Any]], t: float, key: str) -> Optional[float]:
    cands = [r for r in rows if r.get(key) is not None]
    if not cands:
        return None
    return float(min(cands, key=lambda r: abs(r.get("t", 0.0) - t))[key])


def readings(robot_id: str, now: float | None = None) -> dict[str, Any]:
    """Everything the rules read for one robot, from the three series."""
    now = time.time() if now is None else now
    rows = agv.series(robot_id)
    recent, base = rows[-RECENT:], rows[-(RECENT + BASELINE):-RECENT]
    out: dict[str, Any] = {"rows": len(rows)}

    pos_r = [r["pos_mismatch_m"] for r in recent if r.get("pos_mismatch_m") is not None]
    pos_b = [r["pos_mismatch_m"] for r in base if r.get("pos_mismatch_m") is not None]
    if pos_r:
        out["localisation"] = {"pos_mismatch_m": _mean(pos_r), "drift_z": spectra.robust_z(pos_b, _mean(pos_r))}

    ratios = [r["cycle_delta_s"] / r["planned_cycle_s"] for r in recent
              if r.get("cycle_delta_s") is not None and r.get("planned_cycle_s")]
    resid = [(r["t"], z) for r in rows[-(RECENT + BASELINE):] for z in [inventory_residual(r)] if z is not None]
    thr: dict[str, Any] = {}
    if ratios:
        thr["cycle_delta_ratio"] = _mean(ratios)
    recent_t0 = recent[0]["t"] if recent else now
    if resid:
        thr["residual_z"] = _mean([z for t, z in resid if t >= recent_t0])
    # (a) the interaction series' spectrum: how periodic the cycle mismatch is
    a_events = [(r["t"], r["cycle_delta_s"]) for r in rows if r.get("cycle_delta_s") is not None]
    a_vals, a_step = spectra.resample(a_events)
    spec_a = spectra.spectrum(a_vals, 1.0 / a_step) if a_step else {"insufficient_data": True}
    if not spec_a.get("insufficient_data"):
        fa = spectra.features(spec_a["freqs"], spec_a["power"])
        thr["periodicity"] = fa.get("peak_to_mean")
        thr["dominant_period_s"] = (1.0 / fa["dominant_hz"]) if fa.get("dominant_hz") else None
    if thr:
        out["throughput"] = thr

    for key, name in (("battery", "battery"), ("temp_c", "thermal"), ("motor_current_a", "motor_current")):
        rv = [(r["t"], float(r[key])) for r in recent if r.get(key) is not None]
        bv = [float(r[key]) for r in base if r.get(key) is not None]
        if not rv:
            continue
        if name == "battery":
            out["battery"] = {"level": rv[-1][1], "slope_per_h": _slope_per_h(rv)}
        elif name == "thermal":
            out["thermal"] = {"c": rv[-1][1], "z": spectra.robust_z(bv, rv[-1][1])}
        else:
            out.setdefault("motor_current", {})["current_z"] = spectra.robust_z(bv, _mean([v for _, v in rv]))

    # (b) raw windows: the latest window's band energy against the windows before it
    vib = _window_stats(robot_id, "vibration")
    if vib:
        hist, last = vib[:-1], vib[-1]
        out["vibration"] = {"high_band": last["high"], "rms": last["rms"], "dominant_hz": last["dominant_hz"],
                            "high_band_z": spectra.robust_z([w["high"] for w in hist], last["high"]),
                            "rms_z": spectra.robust_z([w["rms"] for w in hist], last["rms"])}
    mc = _window_stats(robot_id, "motor_current")
    if mc:
        out.setdefault("motor_current", {}).update({"harmonic_fraction": mc[-1]["harmonic_fraction"],
                                                    "dominant_hz": mc[-1]["dominant_hz"]})

    # cross terms.  (a)'s cycle mismatch and (c) are both functions of the cycle time, so they are not
    # compared with each other: (b) is checked against (a) and (c), and (a)'s position mismatch against (c).
    cross: dict[str, Any] = {}
    if len(vib) >= 4:
        from .mesh_slm import _pearson_corr
        resid_rows = [{"t": t, "z": z} for t, z in resid]
        for name, src, key in (("vibration_vs_cycle", rows, "cycle_delta_s"), ("vibration_vs_residual", resid_rows, "z")):
            pairs = [(w["high"], _nearest(src, w["at"], key)) for w in vib]
            pairs = [(h, c) for h, c in pairs if c is not None]
            if len(pairs) >= 4:
                cross[name] = _pearson_corr([h for h, _ in pairs], [c for _, c in pairs])
    both = [(r["t"], r["pos_mismatch_m"], z) for r in rows[-(RECENT + BASELINE):]
            if r.get("pos_mismatch_m") is not None for z in [inventory_residual(r)] if z is not None]
    if len(both) >= spectra.MIN_POINTS:
        p_vals, step = spectra.resample([(t, p) for t, p, _ in both])
        c_vals, _ = spectra.resample([(t, z) for t, _, z in both], step=step)   # same t, same step: same grid
        coh = spectra.coherence(p_vals, c_vals, 1.0 / step) if step else {"insufficient_data": True}
        if not coh.get("insufficient_data"):
            cross["mismatch_vs_residual_coherence"] = coh["peak"]
    vals = [min(1.0, abs(v)) for v in cross.values() if v is not None]
    if vals:
        cross["corroboration"] = max(vals)
        out["spectra"] = cross

    last_seen = agv.robots().get(robot_id, {}).get("last_seen")
    if last_seen is not None:
        out["silence"] = {"age_h": max(0.0, (now - float(last_seen)) / 3600.0)}
    return out


# --------------------------------------------------------------------------- state
def _state(robot_id: str) -> dict[str, Any]:
    st = brain_kv.kv_get_json(KV_ANNEAL.format(robot_id=robot_id), None)
    return st if isinstance(st, dict) else {"thresholds": {}, "temperature": 1.0, "generation": 0,
                                            "score": None, "last_adopted_at": 0.0, "attempts": 0}


def thresholds(robot_id: str, rules: list | None = None) -> dict[str, float]:
    """The thresholds in force for this robot: annealed ones when annealing is on, else the defaults."""
    rules = rules if rules is not None else load_rules()
    out = {r["id"]: float(r["value"]) for r in rules}
    if anneal_enabled():
        for rid, v in (_state(robot_id).get("thresholds") or {}).items():
            if rid in out and isinstance(v, (int, float)):
                out[rid] = float(v)
    return out


def _values(r: Mapping[str, Any], rules: list) -> dict[str, Any]:
    return {rule["path"]: _lookup(r, rule["path"]) for rule in rules}


def _specialist(fault: str) -> str:
    nominal = SPECIALIST_FOR.get(fault, "complex_systems_specialist")
    try:
        from . import mesh_slm
        ref = mesh_slm._SPECIALIST_BIASES.get(nominal)
        name = mesh_slm.select_resonant_specialist(reference=list(ref)) if ref else None
        return name or nominal
    except Exception:
        return nominal


def diagnose(robot_id: str, now: float | None = None, rules: list | None = None,
             record: bool = True) -> dict[str, Any]:
    """One robot's diagnosis: readings, the rules that fire under its thresholds, health in [0, 1]."""
    now = time.time() if now is None else now
    rules = rules if rules is not None else load_rules()
    th = thresholds(robot_id, rules)
    r = readings(robot_id, now)
    fired = []
    for rule in rules:
        observed = _lookup(r, rule["path"])
        if not _fires({**rule, "value": th[rule["id"]]}, observed):
            continue
        fired.append({"rule": rule["id"], "fault": rule["fault"], "severity": rule["severity"],
                      "path": rule["path"], "observed": observed, "threshold": th[rule["id"]],
                      "specialist": _specialist(rule["fault"])})
    # A fault the other series corroborate costs up to CORROBORATION_GAIN more health.
    corroboration = float((r.get("spectra") or {}).get("corroboration") or 0.0)
    weight = 1.0 + CORROBORATION_GAIN * max(0.0, min(1.0, corroboration))
    health = max(0.0, 1.0 - weight * sum(PENALTY[f["severity"]] for f in fired))
    d = {"robot_id": robot_id, "at": now, "health": round(health, 4), "fired": fired, "readings": r,
         "slot_id": agv.robots().get(robot_id, {}).get("last_slot"),
         "generation": _state(robot_id).get("generation", 0) if anneal_enabled() else 0}
    if record:
        brain_kv.kv_set_json(KV_LATEST.format(robot_id=robot_id), d)
        log = brain_kv.kv_get_json(KV_LOG.format(robot_id=robot_id), []) or []
        log.append({"at": now, "health": d["health"], "values": _values(r, rules),
                    "fired": [f["rule"] for f in fired]})
        brain_kv.kv_set_json(KV_LOG.format(robot_id=robot_id), log[-LOG_CAP:])
    return d


def record_feedback(robot_id: str, fault: str, confirmed: bool, *, at: float | None = None,
                    source: str = "", note: str = "") -> dict[str, Any]:
    """A confirmed or refuted fault: the label every back-test scores against.
    ``fault`` is a fault class or a rule id."""
    if agv._ident(robot_id) is None:
        raise ValueError("robot_id must be 1-64 characters of letters, digits and : . _ -")
    ids = {r["id"] for r in load_rules()}
    if fault not in FAULT_CLASSES and fault not in ids:
        raise ValueError(f"fault must be a fault class ({', '.join(FAULT_CLASSES)}) or a rule id")
    fb = {"at": time.time() if at is None else float(at), "fault": fault, "confirmed": bool(confirmed),
          "source": str(source)[:64], "note": str(note)[:200]}
    with _LOCK:
        rows = brain_kv.kv_get_json(KV_FEEDBACK.format(robot_id=robot_id), []) or []
        rows.append(fb)
        brain_kv.kv_set_json(KV_FEEDBACK.format(robot_id=robot_id), rows[-FEEDBACK_CAP:])
    return fb


# --------------------------------------------------------------------------- test (back-test)
def _matches(rule: Mapping[str, Any], fault: str) -> bool:
    return rule["id"] == fault or rule["fault"] == fault


def backtest(log: list, feedback: list, rules: list, th: Mapping[str, float]) -> dict[str, Any]:
    """Score thresholds on recorded history.  A confirmed fault is a hit when a matching rule would have
    fired in the LEAD_S before it; a refuted one is a false alarm when one would have.  Score is the
    balanced accuracy over the two kinds of label (a kind with no labels counts as perfect)."""
    hits = misses = false_alarms = rejections = 0
    per_rule: dict[str, dict[str, int]] = {}
    for fb in feedback:
        window = [e for e in log if fb["at"] - LEAD_S <= e["at"] <= fb["at"]]
        matching = [r for r in rules if _matches(r, fb["fault"])]
        fired_by = {r["id"] for r in matching for e in window
                    if _fires({**r, "value": th[r["id"]]}, (e.get("values") or {}).get(r["path"]))}
        for r in matching:
            c = per_rule.setdefault(r["id"], {"misses": 0, "false_alarms": 0})
            if fb["confirmed"] and r["id"] not in fired_by:
                c["misses"] += 1
            elif not fb["confirmed"] and r["id"] in fired_by:
                c["false_alarms"] += 1
        if fb["confirmed"]:
            hits, misses = hits + bool(fired_by), misses + (not fired_by)
        else:
            false_alarms, rejections = false_alarms + bool(fired_by), rejections + (not fired_by)
    tpr = hits / (hits + misses) if hits + misses else 1.0
    tnr = rejections / (false_alarms + rejections) if false_alarms + rejections else 1.0
    return {"score": round(0.5 * (tpr + tnr), 6), "hits": hits, "misses": misses,
            "false_alarms": false_alarms, "rejections": rejections, "labels": len(feedback), "per_rule": per_rule}


# --------------------------------------------------------------------------- self-anneal
def _candidate(rules: list, th: Mapping[str, float], per_rule: Mapping[str, Mapping[str, int]],
               temperature: float, rng: random.Random) -> dict[str, float]:
    """Move each labelled rule toward firing more (misses) or less (false alarms); the total change is at
    most STEP x temperature of the threshold, and stays inside SPAN of the rule's default."""
    cand = dict(th)
    for r in rules:
        c = per_rule.get(r["id"])
        if not c or not (c["misses"] or c["false_alarms"]):
            continue
        t = float(th[r["id"]])
        fire_more = (c["misses"] - c["false_alarms"]) / (c["misses"] + c["false_alarms"])
        bound = STEP * max(T_MIN, temperature) * abs(t)
        change = max(-bound, min(bound, bound * (fire_more + 0.1 * rng.uniform(-1.0, 1.0))))
        new = t - change if r["op"] in (">", ">=") else t + change
        lo, hi = sorted((float(r["value"]) * SPAN[0], float(r["value"]) * SPAN[1]))
        cand[r["id"]] = round(min(hi, max(lo, new)), 9)
    return cand


def anneal(robot_id: str, now: float | None = None, rules: list | None = None) -> dict[str, Any]:
    """One self-annealing attempt for one robot: candidate, back-test both, adopt only on a strict
    improvement, at most once per QUIPU_FAULT_ANNEAL_MIN_GAP_S."""
    if not anneal_enabled():
        return {"status": "disabled", "why": f"{ANNEAL_ENV} is off: default thresholds in force"}
    now = time.time() if now is None else now
    rules = rules if rules is not None else load_rules()
    feedback = brain_kv.kv_get_json(KV_FEEDBACK.format(robot_id=robot_id), []) or []
    if len(feedback) < MIN_LABELS:
        return {"status": "insufficient_labels", "labels": len(feedback), "needed": MIN_LABELS}
    st = _state(robot_id)
    if now - float(st.get("last_adopted_at") or 0.0) < _min_gap_s():
        return {"status": "rate_limited", "next_at": float(st["last_adopted_at"]) + _min_gap_s()}
    log = brain_kv.kv_get_json(KV_LOG.format(robot_id=robot_id), []) or []
    inc_th = thresholds(robot_id, rules)
    inc = backtest(log, feedback, rules, inc_th)
    temperature = float(st.get("temperature", 1.0))
    rng = random.Random(f"{robot_id}:{st.get('generation', 0)}:{st.get('attempts', 0)}")
    cand_th = _candidate(rules, inc_th, inc["per_rule"], temperature, rng)
    cand = backtest(log, feedback, rules, cand_th)
    adopted = cand["score"] > inc["score"]
    st["attempts"] = int(st.get("attempts", 0)) + 1
    st["temperature"] = max(T_MIN, temperature * COOL)
    st["last_tried_at"] = now
    changed = sorted(k for k in cand_th if abs(cand_th[k] - inc_th[k]) > 1e-12)
    if adopted:
        defaults = {r["id"]: float(r["value"]) for r in rules}
        st["thresholds"] = {k: v for k, v in cand_th.items() if abs(v - defaults[k]) > 1e-12}
        st["generation"] = int(st.get("generation", 0)) + 1
        st["score"] = cand["score"]
        st["last_adopted_at"] = now
        by_id = {r["id"]: r for r in rules}
        for name in sorted({SPECIALIST_FOR.get(by_id[k]["fault"], "complex_systems_specialist") for k in changed}):
            _advance_specialty(name, robot_id, cand["score"], inc["score"], now)
    elif st.get("score") is None:
        st["score"] = inc["score"]
    brain_kv.kv_set_json(KV_ANNEAL.format(robot_id=robot_id), st)
    entry = {"at": now, "robot_id": robot_id, "generation": st["generation"], "incumbent": inc["score"],
             "candidate": cand["score"], "adopted": adopted, "changed": changed, "temperature": temperature}
    hist = brain_kv.kv_get_json(KV_BACKTEST, []) or []
    hist.append(entry)
    brain_kv.kv_set_json(KV_BACKTEST, hist[-BACKTEST_CAP:])
    return {"status": "adopted" if adopted else "kept", **entry}


def _advance_specialty(name: str, robot_id: str, score: float, prior: float, now: float) -> None:
    """A Holonic Specialty's generation advances only with an improvement it owns (direction +1)."""
    key = KV_SPECIALTY.format(name=name)
    g = brain_kv.kv_get_json(key, None) or {"gen": 0, "robots": []}
    g.update({"gen": int(g.get("gen", 0)) + 1, "score": score, "prior": prior, "direction": 1,
              "last_adopted": now, "last_robot": robot_id,
              "robots": sorted(set(g.get("robots", [])) | {robot_id})[-64:]})
    brain_kv.kv_set_json(key, g)
    idx = brain_kv.kv_get_json(KV_SPECIALTIES, []) or []
    if name not in idx:
        brain_kv.kv_set_json(KV_SPECIALTIES, sorted(idx + [name]))


def advance_specialty(name: str, subject: str, score: float, prior: float, now: float | None = None) -> bool:
    """For other holons (slot_twin): advance ``name`` only when ``score`` improves on ``prior``."""
    if score <= prior:
        return False
    _advance_specialty(name, subject, score, prior, time.time() if now is None else now)
    return True


def specialty_generations() -> dict[str, Any]:
    return {n: brain_kv.kv_get_json(KV_SPECIALTY.format(name=n), {}) for n in
            (brain_kv.kv_get_json(KV_SPECIALTIES, []) or [])}


# --------------------------------------------------------------------------- mesh feed (granted only)
def mesh_feed_allowed() -> tuple[bool, str]:
    if os.environ.get(MESH_FEED_ENV, "0").strip() != "1":
        return False, f"{MESH_FEED_ENV} is not 1 (the operator's switch)"
    from . import divine_blessing as db
    if not db._CONFIG.realise_grant_ref:
        return False, "no realisation grant (QUIPU_REALISE_GRANT_REF): held at the edge"
    if not any(a.covers(MESH_SCOPE) and a.accepted(db._CONFIG) for a in db.attestations()):
        return False, f"no accepted attestation covers {MESH_SCOPE}"
    return True, f"granted under {db._CONFIG.realise_grant_ref}"


def feed_mesh(diagnoses: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Write each fired fault as one line of text into the MESH SLM's corpus feed (body axis), so the
    mesh — and the GNN generation that learns from it — carries the fleet's fault vocabulary."""
    ok, why = mesh_feed_allowed()
    if not ok:
        return {"fed": 0, "held": why}
    from . import mesh_slm
    fed = 0
    for d in diagnoses:
        for f in d.get("fired", []):
            text = (f"robot {d['robot_id']} fault {f['fault']} {f['rule']} severity {f['severity']} "
                    f"health {d['health']:.2f} slot {d.get('slot_id') or 'none'} specialist {f['specialist']}")
            fed += 1 if mesh_slm.feed_corpus(text, source=MESH_SOURCE) else 0
    return {"fed": fed, "granted": why}


# --------------------------------------------------------------------------- the loop and the operator
def cycle(now: float | None = None) -> dict[str, Any]:
    """The internal daemon's step: close stale associations, diagnose every robot, one anneal attempt
    each, and the granted mesh feed.  Stages nothing."""
    if not diagnosis_enabled():
        return {"status": "disabled", "why": f"{DIAG_ENV} is off"}
    now = time.time() if now is None else now
    rules = load_rules()
    diags, anneals = [], {}
    for rid in sorted(agv.robots()):
        agv.flush(rid, now)
        diags.append(diagnose(rid, now, rules))
        anneals[rid] = anneal(rid, now, rules)["status"]
    return {"status": "ok", "robots": len(diags),
            "fired": sum(len(d["fired"]) for d in diags),
            "lowest_health": min((d["health"] for d in diags), default=None),
            "anneal": anneals, "mesh_feed": feed_mesh(diags)}


def latest(robot_id: str) -> Optional[dict[str, Any]]:
    d = brain_kv.kv_get_json(KV_LATEST.format(robot_id=robot_id), None)
    return d if isinstance(d, dict) else None


def stage(max_n: int = MAX_STAGED) -> dict[str, Any]:
    """Operator act: a held hub.body_directive for the worst fired faults (act first, lowest health
    first), at most ``max_n``, one per robot and rule while one is still open."""
    from . import x_process_studio as ps
    rules = {r["id"]: r for r in load_rules()}
    found = []
    for rid in agv.robots():
        d = latest(rid)
        for f in (d or {}).get("fired", []):
            if f["rule"] in rules:
                found.append((0 if f["severity"] == "act" else 1, d["health"], rid, f, d))
    found.sort(key=lambda x: (x[0], x[1]))
    staged, skipped = [], []
    for _, _, rid, f, d in found:
        fp = f"fault:{rid}:{f['rule']}"
        open_one = ps.find_open(fp)
        if open_one:
            skipped.append({"robot_id": rid, "rule": f["rule"], "why": "already open", "proposal_id": open_one})
            continue
        if len(staged) >= max_n:
            skipped.append({"robot_id": rid, "rule": f["rule"], "why": f"at most {max_n} per run"})
            continue
        ctx = {"robot_id": rid, "path": f["path"], "observed": f["observed"], "threshold": f["threshold"],
               "health": d["health"]}
        args = {k: (render(v, ctx) if isinstance(v, str) else v) for k, v in rules[f["rule"]]["directive"].items()}
        args["fingerprint"] = fp
        args["evidence"] = {"robot_id": rid, "rule": f["rule"], "fault": f["fault"], "observed": f["observed"],
                            "threshold": f["threshold"], "health": d["health"], "diagnosed_at": d["at"],
                            "specialist": f["specialist"], "generation": d.get("generation", 0)}
        clean, err = hub_actions.validate("hub.body_directive", args)
        if clean is None:
            skipped.append({"robot_id": rid, "rule": f["rule"], "why": err})
            continue
        p = ps.propose(SOURCE, "hub.body_directive", clean, reason=f"fault rule {f['rule']} on {rid}",
                       meta={"fingerprint": fp, "fault": {"robot_id": rid, "rule": f["rule"]}})
        staged.append({"robot_id": rid, "rule": f["rule"], "proposal_id": p.proposal_id})
    return {"ok": True, "staged": staged, "skipped": skipped}


def status(robot_id: str | None = None) -> dict[str, Any]:
    """GET /faults: every robot's latest health and fired faults, or one robot in full."""
    if robot_id:
        d = latest(robot_id)
        if d is None:
            return {"ok": False, "error": "no diagnosis for this robot yet"}
        return {"ok": True, "diagnosis": d, "anneal": _state(robot_id),
                "feedback": (brain_kv.kv_get_json(KV_FEEDBACK.format(robot_id=robot_id), []) or [])[-20:]}
    robots = {}
    for rid in sorted(agv.robots()):
        d = latest(rid)
        if d:
            robots[rid] = {"health": d["health"], "at": d["at"], "fired": [f["rule"] for f in d["fired"]],
                           "generation": d.get("generation", 0)}
    return {"ok": True, "enabled": diagnosis_enabled(), "annealing": anneal_enabled(),
            "mesh_feed": mesh_feed_allowed()[1], "robots": robots,
            "backtests": (brain_kv.kv_get_json(KV_BACKTEST, []) or [])[-10:],
            "specialties": specialty_generations()}

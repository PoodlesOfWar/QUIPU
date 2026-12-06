"""slot_twin — a D-1 digital twin of slot fulfilment, with the robots' health in it.

The split environment has two sides: the internal one (QUIPU and SCB's
daemons, which plan and learn) and the external one (Stockopoly's slots,
Perceptopoly's TheSeuScape and the robots and AGVs doing the work).  This twin
joins them for one day ahead:

    plan     SCB or Stockopoly posts tomorrow's slot plan on POST /relational
             (schema ``stockopoly.slot_plan/1``, agent_id ``plan:<YYYY-MM-DD>``):
             per slot its demand, target fill, stock, capacity, hours and robots
    health   fault_annealing's latest diagnosis of every robot on the slot
    twin     per slot, the world model's inventory transition
             (world_model.simulate_rollout) hour by hour, with the slot's capacity
             reduced by the robots' expected unavailability (1 - mean health);
             and again with every robot healthy, to tell a robot shortfall from
             a capacity one
    rectify  where the forecast fill is under target, a held hub.body_directive:
             service the worst robot (owner AGV) when the robots cause it, re-slot
             or add capacity (owner Planner) when they do not.  At most
             MAX_STAGED per run, one per slot and date while one is open; a human
             authorises every one.  Nothing moves a robot.

t-1 / t0 / t+1
--------------
``d_minus_1()`` (the internal daemon, daily behind QUIPU_SLOT_TWIN=1) does all
three at once: it scores yesterday's forecast against the day's actual
(``stockopoly.slot_actual/1``, agent_id ``actual:<date>``), reads today's robot
health, and forecasts and rectifies tomorrow.  The supply_chain_optimizer
specialty's generation advances only when the twin's rolling error improves.

``history()`` serves ``quipu.historic_supply_chain/1``: the recorded days
(forecast, actual, faults), and with ``generate=True`` the days with a plan but
no record, modelled from the robots' recorded health and marked
``basis: "modelled"``.  Perceptopoly's TheSeuScape reads it to build scenes in
Sveedly and Svarog's World 3; nothing here renders a scene.  Stdlib only.
"""
from __future__ import annotations

import math
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional

from . import agv_association as agv
from . import brain_kv
from . import fault_annealing as fa

SOURCE = "quipu-twin"
SCHEMA_PLAN = "stockopoly.slot_plan/1"
SCHEMA_ACTUAL = "stockopoly.slot_actual/1"
SCHEMA_HISTORY = "quipu.historic_supply_chain/1"
PLAN_SOURCES = ("stockopoly", "supply-chain-brain")
RELATIONAL_KEY = "relational:{source}:{entity}"       # = observer_service._RELATIONAL_KEY
KV_FORECAST = "twin:forecast:{date}"
KV_SCORE = "twin:score:{date}"
KV_SCORE_HISTORY = "twin:score_history"
KV_INDEX = "twin:index"
MAX_SLOTS, MAX_ROBOTS_PER_SLOT, MAX_HOURS = 256, 16, 24
MAX_STAGED = 3
MAX_HISTORY_DAYS = 90
INDEX_CAP = 400
SCORE_WINDOW = 7
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _day(now: float, offset: int = 0) -> str:
    return (datetime.fromtimestamp(now, timezone.utc).date() + timedelta(days=offset)).isoformat()


def _num(v: Any, lo: float, hi: float) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        return None
    return float(v) if lo <= float(v) <= hi else None


# --------------------------------------------------------------------------- plan and actual
def validate_plan(rec: Any) -> tuple[Optional[dict[str, Any]], str]:
    if not isinstance(rec, Mapping) or rec.get("schema") != SCHEMA_PLAN:
        return None, f"not a {SCHEMA_PLAN} record"
    date = str(rec.get("date") or "")
    if not _DATE.match(date):
        return None, "date must be YYYY-MM-DD"
    slots = rec.get("slots")
    if not isinstance(slots, list) or not 1 <= len(slots) <= MAX_SLOTS:
        return None, f"slots must be a list of 1-{MAX_SLOTS}"
    out = []
    for s in slots:
        if not isinstance(s, Mapping):
            return None, "each slot must be an object"
        sid = agv._ident(s.get("slot_id"))
        if sid is None:
            return None, "slot_id must be 1-64 characters of letters, digits and : . _ -"
        robots = s.get("robots") or []
        if not isinstance(robots, list) or len(robots) > MAX_ROBOTS_PER_SLOT \
                or any(agv._ident(r) is None for r in robots):
            return None, f"slot {sid}: robots must be a list of at most {MAX_ROBOTS_PER_SLOT} robot ids"
        clean = {"slot_id": sid, "robots": [str(r) for r in robots]}
        for k, lo, hi, default in (("demand_units", 0.0, 1e9, None), ("target_fill", 0.0, 1.0, 0.98),
                                   ("inventory_units", 0.0, 1e9, None), ("capacity_units_per_h", 1e-9, 1e9, None),
                                   ("hours", 1.0, float(MAX_HOURS), 8.0), ("lead_time_h", 0.0, 1e4, 1.0)):
            v = _num(s.get(k), lo, hi) if s.get(k) is not None else default
            if v is None:
                return None, f"slot {sid}: {k} must be a number in [{lo:g}, {hi:g}]"
            clean[k] = v
        clean["hours"] = int(round(clean["hours"]))
        out.append(clean)
    return {"schema": SCHEMA_PLAN, "date": date, "slots": out}, ""


def _latest_record(entity: str, schema: str) -> Optional[dict[str, Any]]:
    best = None
    for src in PLAN_SOURCES:
        rec = brain_kv.kv_get_json(RELATIONAL_KEY.format(source=src, entity=entity), None)
        if isinstance(rec, dict) and rec.get("schema") == schema:
            if best is None or str(rec.get("received_at", "")) > str(best.get("received_at", "")):
                best = rec
    return best


def load_plan(date: str) -> tuple[Optional[dict[str, Any]], str]:
    rec = _latest_record(f"plan:{date}", SCHEMA_PLAN)
    if rec is None:
        return None, f"no {SCHEMA_PLAN} record plan:{date} from {' or '.join(PLAN_SOURCES)}"
    plan, err = validate_plan(rec)
    if plan is None:
        return None, err
    plan["source"] = rec.get("source")
    return plan, ""


def load_actual(date: str) -> dict[str, float]:
    """slot_id -> actual fill for the day, from ``stockopoly.slot_actual/1`` (agent_id ``actual:<date>``)."""
    rec = _latest_record(f"actual:{date}", SCHEMA_ACTUAL) or {}
    out = {}
    for s in rec.get("slots") or []:
        if not isinstance(s, Mapping):
            continue
        sid = agv._ident(s.get("slot_id"))
        done, demand = _num(s.get("fulfilled_units"), 0.0, 1e9), _num(s.get("demand_units"), 0.0, 1e9)
        if sid and done is not None and demand is not None:
            out[sid] = 1.0 if demand == 0 else min(1.0, done / demand)
    return out


# --------------------------------------------------------------------------- the twin
def simulate_fill(slot: Mapping[str, Any], unavailability: float) -> float:
    """One slot's day in the world model: hourly steps at demand_units / hours, capacity reduced by
    the robots' unavailability.  Returns fulfilled / demand (1.0 for no demand)."""
    from . import world_model as wm
    demand = float(slot["demand_units"])
    if demand <= 0:
        return 1.0
    hours = int(slot["hours"])
    state = wm.WorldState(inventory=float(slot["inventory_units"]), demand_rate=demand / hours,
                          capacity=float(slot["capacity_units_per_h"]), lead_time=float(slot["lead_time_h"]))
    step = wm.TransitionEvent(capacity_reduction=max(0.0, min(1.0, unavailability)))
    traj = wm.simulate_rollout(state, [step] * hours, dt=1.0)
    return round(min(1.0, sum(s.flux for s in traj[1:]) / demand), 6)


def _health_of(robots: list[str], health: Mapping[str, float] | None = None) -> dict[str, Optional[float]]:
    if health is not None:
        return {r: health.get(r) for r in robots}
    return {r: (fa.latest(r) or {}).get("health") for r in robots}


def forecast(date: str, now: float | None = None, *, stage: bool = False, record: bool = True,
             health: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Tomorrow (or any planned date) through the twin.  ``stage=True`` stages the rectifications."""
    now = time.time() if now is None else now
    plan, err = load_plan(date)
    if plan is None:
        return {"ok": False, "date": date, "error": err}
    slots = []
    for s in plan["slots"]:
        hs = _health_of(s["robots"], health)
        known = [h for h in hs.values() if h is not None]
        availability = sum(known) / len(known) if known else 1.0
        fill = simulate_fill(s, 1.0 - availability)
        baseline = simulate_fill(s, 0.0)
        short = fill < s["target_fill"] - 1e-9
        cause = None if not short else ("robots" if baseline >= s["target_fill"] - 1e-9 else "capacity")
        slots.append({"slot_id": s["slot_id"], "target_fill": s["target_fill"], "fill_forecast": fill,
                      "fill_baseline": baseline, "availability": round(availability, 4), "robots": hs,
                      "unknown_robots": sorted(r for r, h in hs.items() if h is None),
                      "shortfall": short, "cause": cause,
                      "specialist": "robotic_integrations_specialist" if cause == "robots" else "supply_chain_optimizer"})
    out = {"ok": True, "date": date, "made_at": now, "plan_source": plan.get("source"), "slots": slots,
           "shortfalls": sum(1 for s in slots if s["shortfall"])}
    if stage:
        out["rectify"] = _rectify(date, out["slots"], {s["slot_id"]: s for s in plan["slots"]})
    if record:
        brain_kv.kv_set_json(KV_FORECAST.format(date=date), out)
        idx = brain_kv.kv_get_json(KV_INDEX, []) or []
        if date not in idx:
            brain_kv.kv_set_json(KV_INDEX, sorted(idx + [date])[-INDEX_CAP:])
    return out


def _rectify(date: str, slots: list[dict[str, Any]], plan_slots: Mapping[str, Any]) -> dict[str, Any]:
    from . import hub_actions
    from . import x_process_studio as ps
    staged, skipped = [], []
    for s in sorted((s for s in slots if s["shortfall"]), key=lambda s: s["fill_forecast"] - s["target_fill"]):
        fp = f"twin:{s['slot_id']}:{date}"
        open_one = ps.find_open(fp)
        if open_one:
            skipped.append({"slot_id": s["slot_id"], "why": "already open", "proposal_id": open_one})
            continue
        if len(staged) >= MAX_STAGED:
            skipped.append({"slot_id": s["slot_id"], "why": f"at most {MAX_STAGED} per run"})
            continue
        gap = s["target_fill"] - s["fill_forecast"]
        figures = (f"forecast fill {s['fill_forecast']:.1%} against a target of {s['target_fill']:.1%} "
                   f"(with every robot healthy: {s['fill_baseline']:.1%})")
        if s["cause"] == "robots":
            worst = min((r for r, h in s["robots"].items() if h is not None), key=lambda r: s["robots"][r])
            args = {"title": f"Service {worst} before {date} (slot {s['slot_id']})",
                    "why_it_matters": f"Slot {s['slot_id']} on {date}: {figures}; {worst} is at health "
                                      f"{s['robots'][worst]:.2f}.",
                    "do_this": f"Service {worst} or move its work for {date}; see GET /faults?robot_id={worst}.",
                    "owner_role": "AGV", "target_entity": f"robot::{worst}"}
        else:
            args = {"title": f"Re-slot {s['slot_id']} for {date}",
                    "why_it_matters": f"Slot {s['slot_id']} on {date}: {figures}. The robots are not the cause.",
                    "do_this": f"Add capacity, move stock or re-slot {s['slot_id']} before {date}.",
                    "owner_role": "Planner", "target_entity": f"slot::{s['slot_id']}"}
        args.update({"severity": "act" if gap > 0.1 else "watch", "priority": round(min(1.0, 0.5 + gap), 3),
                     "fingerprint": fp,
                     "evidence": {"date": date, "slot_id": s["slot_id"], "fill_forecast": s["fill_forecast"],
                                  "fill_baseline": s["fill_baseline"], "target_fill": s["target_fill"],
                                  "availability": s["availability"], "cause": s["cause"],
                                  "specialist": s["specialist"]}})
        clean, err = hub_actions.validate("hub.body_directive", args)
        if clean is None:
            skipped.append({"slot_id": s["slot_id"], "why": err})
            continue
        p = ps.propose(SOURCE, "hub.body_directive", clean, reason=f"D-1 twin: slot {s['slot_id']} short on {date}",
                       meta={"fingerprint": fp, "twin": {"date": date, "slot_id": s["slot_id"]}})
        staged.append({"slot_id": s["slot_id"], "proposal_id": p.proposal_id, "owner_role": clean["owner_role"]})
    return {"staged": staged, "skipped": skipped}


# --------------------------------------------------------------------------- t-1: score
def score(date: str, now: float | None = None) -> dict[str, Any]:
    """Yesterday's forecast against the day's actual.  ``mae`` is the twin's error; ``baseline_mae`` the
    error of the same twin with every robot healthy, so ``robots_helped`` says whether reading the robots'
    health made the forecast better."""
    now = time.time() if now is None else now
    fc = brain_kv.kv_get_json(KV_FORECAST.format(date=date), None)
    if not isinstance(fc, dict):
        return {"ok": False, "date": date, "error": "no forecast recorded for this date"}
    actual = load_actual(date)
    pairs = [(s, actual[s["slot_id"]]) for s in fc.get("slots", []) if s["slot_id"] in actual]
    if not pairs:
        return {"ok": False, "date": date, "error": f"no {SCHEMA_ACTUAL} record actual:{date} covering its slots"}
    mae = sum(abs(s["fill_forecast"] - a) for s, a in pairs) / len(pairs)
    base = sum(abs(s["fill_baseline"] - a) for s, a in pairs) / len(pairs)
    out = {"ok": True, "date": date, "scored_at": now, "slots": len(pairs), "mae": round(mae, 6),
           "baseline_mae": round(base, 6), "robots_helped": mae < base,
           "per_slot": {s["slot_id"]: {"forecast": s["fill_forecast"], "actual": round(a, 6)} for s, a in pairs}}
    brain_kv.kv_set_json(KV_SCORE.format(date=date), out)
    hist = [h for h in (brain_kv.kv_get_json(KV_SCORE_HISTORY, []) or []) if h.get("date") != date]
    prior = _rolling(hist)
    hist.append({"date": date, "mae": out["mae"], "baseline_mae": out["baseline_mae"]})
    hist.sort(key=lambda h: h["date"])
    brain_kv.kv_set_json(KV_SCORE_HISTORY, hist[-INDEX_CAP:])
    now_err = _rolling(hist)
    if prior is not None and now_err is not None:
        out["specialty_advanced"] = fa.advance_specialty("supply_chain_optimizer", f"twin:{date}",
                                                         1.0 - now_err, 1.0 - prior, now)
    return out


def _rolling(hist: list[Mapping[str, Any]]) -> Optional[float]:
    tail = [h["mae"] for h in hist[-SCORE_WINDOW:]]
    return sum(tail) / len(tail) if tail else None


# --------------------------------------------------------------------------- the daemon
def d_minus_1(now: float | None = None, *, stage: bool = True) -> dict[str, Any]:
    """The daily run: t-1 (score yesterday), t0 (today's robot health), t+1 (forecast and rectify tomorrow)."""
    now = time.time() if now is None else now
    yesterday, today, tomorrow = _day(now, -1), _day(now), _day(now, 1)
    t0 = {rid: (fa.latest(rid) or {}).get("health") for rid in sorted(agv.robots())}
    fc = forecast(tomorrow, now, stage=stage)
    return {"status": "ok" if fc.get("ok") else "no_plan", "today": today,
            "t_minus_1": score(yesterday, now), "t0": t0,
            "t_plus_1": {k: fc.get(k) for k in ("ok", "date", "shortfalls", "rectify", "error") if k in fc}}


def latest_forecast(date: str) -> Optional[dict[str, Any]]:
    fc = brain_kv.kv_get_json(KV_FORECAST.format(date=date), None)
    return fc if isinstance(fc, dict) else None


# --------------------------------------------------------------------------- historic supply chain
def _day_health(date: str) -> dict[str, float]:
    """Each robot's mean recorded health on ``date`` (from fault_annealing's diagnosis log)."""
    start = datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()
    out = {}
    for rid in agv.robots():
        hs = [e["health"] for e in (brain_kv.kv_get_json(fa.KV_LOG.format(robot_id=rid), []) or [])
              if start <= e.get("at", 0.0) < start + 86400.0 and e.get("health") is not None]
        if hs:
            out[rid] = round(sum(hs) / len(hs), 4)
    return out


def _day_faults(date: str) -> dict[str, int]:
    start = datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()
    counts: dict[str, int] = {}
    for rid in agv.robots():
        for e in brain_kv.kv_get_json(fa.KV_LOG.format(robot_id=rid), []) or []:
            if start <= e.get("at", 0.0) < start + 86400.0:
                for rule in e.get("fired", []):
                    counts[rule] = counts.get(rule, 0) + 1
    return counts


def history(days: int = 14, *, generate: bool = False, now: float | None = None) -> dict[str, Any]:
    """``quipu.historic_supply_chain/1`` for the last ``days`` days (oldest first)."""
    now = time.time() if now is None else now
    days = max(1, min(int(days), MAX_HISTORY_DAYS))
    out = []
    for k in range(days, 0, -1):
        date = _day(now, -k)
        fc, sc, actual = latest_forecast(date), brain_kv.kv_get_json(KV_SCORE.format(date=date), None), load_actual(date)
        health, faults = _day_health(date), _day_faults(date)
        if fc or actual:
            slots = {s["slot_id"]: {"slot_id": s["slot_id"], "forecast_fill": s["fill_forecast"],
                                    "target_fill": s["target_fill"], "robots": s["robots"]}
                     for s in (fc or {}).get("slots", [])}
            for sid, a in actual.items():
                slots.setdefault(sid, {"slot_id": sid})["actual_fill"] = round(a, 6)
            out.append({"date": date, "basis": "recorded", "slots": list(slots.values()), "robot_health": health,
                        "faults": faults, "score": sc if isinstance(sc, dict) else None})
        elif generate:
            plan, _ = load_plan(date)
            if plan is None:
                continue
            modelled = forecast(date, now, record=False, health=health)
            out.append({"date": date, "basis": "modelled", "robot_health": health, "faults": faults,
                        "slots": [{"slot_id": s["slot_id"], "forecast_fill": s["fill_forecast"],
                                   "target_fill": s["target_fill"], "robots": s["robots"]}
                                  for s in modelled.get("slots", [])]})
    return {"schema": SCHEMA_HISTORY, "generated_at": now, "days": out,
            "note": ("recorded days carry what was forecast and what happened; modelled days (generate=1) "
                     "are the twin run over a recorded plan with the robots' recorded health, not observations")}

"""agv_association — one robot or AGV seen through three sources at once.

Robots and AGVs reach QUIPU inside the interactions of three fleet sources:

    stockopoly          the slot / task it assigned the robot, the robot's own
                        telemetry (cycle time, position error, battery, motor
                        current, temperature) and, optionally, a short raw
                        sensor window (vibration, motor current, acoustic)
    supply-chain-brain  the plan for that slot: planned cycle time, demand rate
    perceptopoly        where TheSeuScape saw the robot (``meta.frame`` ENU)

Each source posts ``meta.robot`` on ``POST /observe`` next to its text.  This
module associates the three on ``robot_id`` (and ``task_id`` / ``slot_id`` when
given) inside a window, and keeps one **interaction row** per association:

    {t, robot_id, slot_id, task_id, sources, cycle_s, planned_cycle_s,
     cycle_delta_s, pos_mismatch_m, battery, motor_current_a, temp_c, ...}

``pos_mismatch_m`` is the distance between where Perceptopoly saw the robot and
the slot Stockopoly sent it to (or Stockopoly's own ``pos_err_m`` when no frame
was posted); ``cycle_delta_s`` is the actual cycle against SCB's plan.  These
rows, and the raw windows, are what ``qpsi.interaction_spectra`` and
``fault_annealing`` read.

Every value is rebuilt from a whitelist (finite numbers only, bounded strings),
the way observer_service keeps ``meta.frame``; nothing else rides along.
State lives in brain_kv JSON (no schema migration), bounded:

    agv:index                     robot_id -> {kind, last_seen, rows, sources, last_slot}
    agv:open:{robot_id}           associations still inside their window
    agv:series:{robot_id}         interaction rows (cap SERIES_CAP)
    agv:window:{robot_id}:{ch}    raw sensor windows (cap WINDOW_CAP)

Called from the observer's ``/observe`` inside try/except: a malformed
``meta.robot`` is dropped and the observation itself still lands.  Stdlib only.
"""
from __future__ import annotations

import math
import re
import threading
import time
from typing import Any, Mapping, Optional

from . import brain_kv

SOURCES = ("stockopoly", "supply-chain-brain", "perceptopoly")
ROBOT_KINDS = ("agv", "amr", "arm", "humanoid", "other")
CHANNELS = ("vibration", "motor_current", "acoustic", "temperature", "other")
NUM_FIELDS = ("cycle_s", "planned_cycle_s", "demand_rate", "pos_err_m", "slot_e", "slot_n",
              "battery", "motor_current_a", "temp_c")
WINDOW_S = 120.0                 # how long an association waits for its other sources
SERIES_CAP = 512
WINDOW_CAP = 16
INDEX_CAP = 512
MIN_SAMPLES, MAX_SAMPLES = 8, 1024
MAX_FS_HZ = 100_000.0
BACKFILL_S = 30 * 86400.0         # a posted ``at`` may be this far in the past ...
FUTURE_SKEW_S = 300.0             # ... and this far in the future

KV_INDEX = "agv:index"
KV_OPEN = "agv:open:{robot_id}"
KV_SERIES = "agv:series:{robot_id}"
KV_WINDOW = "agv:window:{robot_id}:{channel}"

_ID = re.compile(r"^[A-Za-z0-9:._-]{1,64}$")
# The observer serves on threads; every read-modify-write of a robot's state happens under this lock.
_LOCK = threading.Lock()


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _ident(v: Any) -> Optional[str]:
    s = str(v).strip() if isinstance(v, (str, int)) and not isinstance(v, bool) else ""
    return s if _ID.match(s) else None


def validate(meta_robot: Any, now: float | None = None) -> tuple[Optional[dict[str, Any]], str]:
    """Rebuild ``meta.robot`` from the whitelist.  Returns ``(clean, "")`` or ``(None, reason)``."""
    if not isinstance(meta_robot, Mapping):
        return None, "meta.robot must be an object"
    robot_id = _ident(meta_robot.get("robot_id"))
    if robot_id is None:
        return None, "robot_id must be 1-64 characters of letters, digits and : . _ -"
    now = time.time() if now is None else now
    clean: dict[str, Any] = {"robot_id": robot_id}
    kind = str(meta_robot.get("robot_kind") or "").strip().lower()
    if kind:
        clean["robot_kind"] = kind if kind in ROBOT_KINDS else "other"
    for k in ("slot_id", "task_id"):
        if meta_robot.get(k) is not None:
            v = _ident(meta_robot.get(k))
            if v is None:
                return None, f"{k} must be 1-64 characters of letters, digits and : . _ -"
            clean[k] = v
    for k in NUM_FIELDS:
        v = _num(meta_robot.get(k))
        if v is not None:
            clean[k] = v
    at = _num(meta_robot.get("at"))
    clean["at"] = at if at is not None and now - BACKFILL_S <= at <= now + FUTURE_SKEW_S else now
    samples = meta_robot.get("samples")
    if samples is not None:
        win, err = _validate_samples(samples)
        if win is None:
            return None, err
        clean["samples"] = win
    return clean, ""


def _validate_samples(s: Any) -> tuple[Optional[dict[str, Any]], str]:
    if not isinstance(s, Mapping):
        return None, "samples must be an object"
    ch = str(s.get("channel") or "").strip().lower()
    if ch not in CHANNELS:
        return None, "samples.channel must be one of " + ", ".join(CHANNELS)
    fs = _num(s.get("fs_hz"))
    if fs is None or not 0.0 < fs <= MAX_FS_HZ:
        return None, f"samples.fs_hz must be a number in (0, {MAX_FS_HZ:g}]"
    vals = s.get("values")
    if not isinstance(vals, list) or not MIN_SAMPLES <= len(vals) <= MAX_SAMPLES:
        return None, f"samples.values must be a list of {MIN_SAMPLES}-{MAX_SAMPLES} numbers"
    out = [_num(v) for v in vals]
    if any(v is None for v in out):
        return None, "samples.values must all be finite numbers"
    # 6 significant figures: far below any sensor's noise, and a third of the stored size
    return {"channel": ch, "fs_hz": fs, "values": [float(f"{v:.6g}") for v in out]}, ""


def _key_of(rec: Mapping[str, Any]) -> str:
    """What two posts must share to be one interaction: the task, else the slot, else just the robot."""
    return str(rec.get("task_id") or rec.get("slot_id") or "_")


def _row(robot_id: str, assoc_key: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    parts: dict[str, dict[str, Any]] = entry.get("parts") or {}
    stock = parts.get("stockopoly") or {}
    scb = parts.get("supply-chain-brain") or {}
    perc = parts.get("perceptopoly") or {}
    merged: dict[str, Any] = {}
    for p in (perc, scb, stock):                      # Stockopoly's own telemetry wins on overlap
        merged.update({k: v for k, v in p.items() if k in NUM_FIELDS or k in ("slot_id", "task_id", "robot_kind")})
    row: dict[str, Any] = {
        "t": max(float(p.get("at", 0.0)) for p in parts.values()) if parts else float(entry.get("t0", 0.0)),
        "robot_id": robot_id,
        "key": assoc_key,
        "sources": sorted(parts),
        **merged,
    }
    planned = scb.get("planned_cycle_s", merged.get("planned_cycle_s"))
    if stock.get("cycle_s") is not None and planned:
        row["planned_cycle_s"] = planned
        row["cycle_delta_s"] = round(float(stock["cycle_s"]) - float(planned), 6)
    frame = perc.get("frame") or {}
    if frame.get("enu_e") is not None and frame.get("enu_n") is not None \
            and stock.get("slot_e") is not None and stock.get("slot_n") is not None:
        row["pos_mismatch_m"] = round(math.hypot(frame["enu_e"] - stock["slot_e"],
                                                 frame["enu_n"] - stock["slot_n"]), 6)
    elif stock.get("pos_err_m") is not None:
        row["pos_mismatch_m"] = abs(float(stock["pos_err_m"]))
    return row


def _append(key: str, item: Any, cap: int) -> None:
    rows = brain_kv.kv_get_json(key, []) or []
    rows.append(item)
    brain_kv.kv_set_json(key, rows[-cap:])


def ingest(source: str, meta_robot: Any, frame: Mapping[str, Any] | None = None,
           now: float | None = None) -> Optional[dict[str, Any]]:
    """Take one source's ``meta.robot`` (and Perceptopoly's frame).  Returns what was kept, or None
    when the source is not one of the three or the record does not validate."""
    if source not in SOURCES:
        return None
    now = time.time() if now is None else now
    clean, _err = validate(meta_robot, now)
    if clean is None:
        return None
    with _LOCK:
        return _ingest(source, clean, frame)


def _ingest(source: str, clean: dict[str, Any], frame: Mapping[str, Any] | None) -> dict[str, Any]:
    robot_id = clean["robot_id"]
    samples = clean.pop("samples", None)
    if source == "perceptopoly" and frame:
        clean["frame"] = {k: frame[k] for k in ("enu_e", "enu_n", "enu_u", "sigma_m") if _num(frame.get(k)) is not None}
    t = float(clean["at"])

    emitted: list[dict[str, Any]] = []
    open_key = KV_OPEN.format(robot_id=robot_id)
    pending: dict[str, Any] = brain_kv.kv_get_json(open_key, {}) or {}
    for k in [k for k, e in pending.items() if t - float(e.get("t0", t)) > WINDOW_S]:
        emitted.append(_row(robot_id, k, pending.pop(k)))  # the window closed: keep what arrived
    key = _key_of(clean)
    entry = pending.setdefault(key, {"t0": t, "parts": {}})
    entry["parts"][source] = clean
    if set(entry["parts"]) >= set(SOURCES):
        emitted.append(_row(robot_id, key, pending.pop(key)))
    brain_kv.kv_set_json(open_key, pending)

    series_key = KV_SERIES.format(robot_id=robot_id)
    if emitted:
        rows = brain_kv.kv_get_json(series_key, []) or []
        rows.extend(emitted)
        rows.sort(key=lambda r: r.get("t", 0.0))
        brain_kv.kv_set_json(series_key, rows[-SERIES_CAP:])
    if samples is not None:
        _append(KV_WINDOW.format(robot_id=robot_id, channel=samples["channel"]),
                {"at": t, "source": source, "fs_hz": samples["fs_hz"], "values": samples["values"]}, WINDOW_CAP)

    idx: dict[str, Any] = brain_kv.kv_get_json(KV_INDEX, {}) or {}
    e = idx.get(robot_id) or {"rows": 0, "sources": [], "channels": []}
    e["kind"] = clean.get("robot_kind", e.get("kind", "other"))
    e["last_seen"] = max(t, float(e.get("last_seen", 0.0)))
    e["rows"] = int(e.get("rows", 0)) + len(emitted)
    e["sources"] = sorted(set(e.get("sources", [])) | {source})
    if samples is not None:
        e["channels"] = sorted(set(e.get("channels", [])) | {samples["channel"]})
    if clean.get("slot_id"):
        e["last_slot"] = clean["slot_id"]
    idx[robot_id] = e
    if len(idx) > INDEX_CAP:                          # forget the robots silent the longest
        for rid in sorted(idx, key=lambda r: idx[r].get("last_seen", 0.0))[: len(idx) - INDEX_CAP]:
            idx.pop(rid, None)
    brain_kv.kv_set_json(KV_INDEX, idx)
    return {"robot_id": robot_id, "key": key, "emitted": len(emitted),
            "window": samples["channel"] if samples else None}


def flush(robot_id: str, now: float | None = None) -> int:
    """Close every association of this robot whose window has passed (the loop's housekeeping, so a robot
    that stops posting still has its last partial interaction kept).  Returns the rows emitted."""
    now = time.time() if now is None else now
    with _LOCK:
        return _flush(robot_id, now)


def _flush(robot_id: str, now: float) -> int:
    open_key = KV_OPEN.format(robot_id=robot_id)
    pending: dict[str, Any] = brain_kv.kv_get_json(open_key, {}) or {}
    done = [k for k, e in pending.items() if now - float(e.get("t0", now)) > WINDOW_S]
    if not done:
        return 0
    rows = brain_kv.kv_get_json(KV_SERIES.format(robot_id=robot_id), []) or []
    rows.extend(_row(robot_id, k, pending.pop(k)) for k in done)
    rows.sort(key=lambda r: r.get("t", 0.0))
    brain_kv.kv_set_json(KV_SERIES.format(robot_id=robot_id), rows[-SERIES_CAP:])
    brain_kv.kv_set_json(open_key, pending)
    idx = brain_kv.kv_get_json(KV_INDEX, {}) or {}
    if robot_id in idx:
        idx[robot_id]["rows"] = int(idx[robot_id].get("rows", 0)) + len(done)
        brain_kv.kv_set_json(KV_INDEX, idx)
    return len(done)


def robots() -> dict[str, Any]:
    return brain_kv.kv_get_json(KV_INDEX, {}) or {}


def series(robot_id: str) -> list[dict[str, Any]]:
    return brain_kv.kv_get_json(KV_SERIES.format(robot_id=robot_id), []) or []


def windows(robot_id: str, channel: str) -> list[dict[str, Any]]:
    return brain_kv.kv_get_json(KV_WINDOW.format(robot_id=robot_id, channel=channel), []) or []


def snapshot(robot_id: str, tail: int = 32) -> Optional[dict[str, Any]]:
    """One robot for ``GET /agv?robot_id=``: index line, the latest rows, and each window's size."""
    idx = robots().get(robot_id)
    if idx is None:
        return None
    return {"robot_id": robot_id, **idx, "series": series(robot_id)[-max(1, tail):],
            "windows": {ch: [{"at": w["at"], "fs_hz": w["fs_hz"], "n": len(w["values"])}
                             for w in windows(robot_id, ch)] for ch in idx.get("channels", [])}}

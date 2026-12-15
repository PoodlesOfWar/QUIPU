"""Simulation epochs driven through the Nonlinear Located SLM.

An epoch is one pass over a fixed task set. Each task is a question with a closed set
of labels. The located SLM proposes a label; an external orchestrator (x-deepmap-ops)
seeds the tasks as HubCore tasks, holds the proposals there, and sends the proposals
and the locked answers back here to be judged. This module keeps the only state:
the epoch ledger in brain_kv. The orchestrator keeps none.

Rules, all in one place so the orchestrator never re-implements them:

* **Locked answers.** The first verify of a simulation binds the SHA-256 of its
  locked answer set to the ledger. A later verify with a different set is refused
  (409) until the ledger is reset by an operator, so answers cannot drift mid-run.
* **Myelin gate.** With myelin index m (0..1, from the Supply Chain Brain's
  myelin/somnance regulator), a proposal *passes* when it equals the locked answer
  and its confidence is at least ``floor = 1/n + floor_gain * m * (1 - 1/n)`` for a
  task with n labels. The floor starts above chance, so a uniform guess never passes.
  It is *soft* when it is right but under the floor, and *fails* otherwise.
  Better-myelinated pathways are held to a higher confidence.
* **Advance.** The epoch advances when the pass rate is at least
  ``max(advance_min, m)`` and the body is awake (somnance below ``sleep_at``).
  Asleep, the epoch consolidates (trains) but does not advance.
* **Somatic step.** Every verify feeds ground truth into the corpus (twice for a
  miss, as ``/feedback`` does) and runs a bounded training round. On advance the
  reader's anchor moves toward the verified answers by ``move_gain * m``.

Nothing here contacts HubCore. Nothing here accepts or promotes a HubCore task.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from typing import Any

from . import brain_kv, located_slm, mesh_slm
from .local_store import open_conn

KV_PREFIX = "sim_epoch:"
SOURCE_AXIS = "brain"            # the supply-chain-brain profile's axis
MAX_TASKS = 64

RULES = {
    "floor_gain": 0.9,
    "advance_min": 0.5,
    "sleep_at": 0.7,
    "move_gain": 0.5,
    "history": 50,
}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _clip01(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return default if v != v else max(0.0, min(1.0, v))


def locked_hash(locked: dict[str, str]) -> str:
    canon = json.dumps({str(k): str(v) for k, v in sorted(locked.items())}, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canon.encode("utf-8")).hexdigest()


def ledger(sim: str) -> dict[str, Any]:
    if not located_slm.valid_name(sim):
        raise ValueError("simulation name must match " + located_slm.NAME_RE.pattern)
    led = brain_kv.kv_get_json(KV_PREFIX + sim, None)
    if not isinstance(led, dict):
        led = {"sim": sim, "epoch": 0, "attempts": 0, "locked_hash": None, "created": _now(), "history": []}
    led.setdefault("inflight", None)
    led.setdefault("done", [])
    return led


def status(sim: str) -> dict[str, Any]:
    led = ledger(sim)
    st = located_slm.get(sim)
    return {"ok": True, "sim": sim, "epoch": led["epoch"], "attempts": led["attempts"],
            "locked_hash": led["locked_hash"], "rules": RULES,
            "anchor": {"cell": st["cell"], "z": st["z"], "moves": st.get("moves", 0)},
            "last": (led["history"] or [None])[-1]}


def _tasks(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("tasks must be a non-empty list")
    out = []
    for t in raw[:MAX_TASKS]:
        if not isinstance(t, dict):
            raise ValueError("each task must be an object")
        key, ask, labels = str(t.get("key") or "").strip(), str(t.get("ask") or "").strip(), t.get("labels")
        if not key or not ask or not isinstance(labels, list) or len(labels) < 2:
            raise ValueError("each task needs key, ask and at least two labels")
        out.append({"key": key[:64], "ask": ask[:500], "labels": [str(x)[:64] for x in labels][:16]})
    return out


def _common_tokens(tasks: list[dict[str, Any]]) -> set[str]:
    """Words in at least half of the questions (and in at least two), plus every label word."""
    from collections import Counter
    cnt = Counter(w for t in tasks for w in set(mesh_slm._tokenize(t["ask"])))
    cut = max(2, (len(tasks) + 1) // 2)
    labels = {w for t in tasks for lab in t["labels"] for w in mesh_slm._tokenize(lab)}
    return {w for w, c in cnt.items() if c >= cut} | labels


def propose(sim: str, tasks: Any) -> dict[str, Any]:
    """Proposals from the located reader for each task. Reads only; changes nothing."""
    led = ledger(sim)
    props = []
    for t in _tasks(tasks):
        r = located_slm.classify(sim, t["ask"], t["labels"])
        props.append({"key": t["key"], "label": r["label"], "confidence": r["confidence"],
                      "known": r["known"], "probs": r["probs"]})
    return {"ok": True, "sim": sim, "epoch": led["epoch"], "proposals": props,
            "anchor": located_slm.get(sim)["cell"]}


ATTEMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,63}$")
DONE_KEEP = 50
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock(sim: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(sim, threading.Lock())


def next_attempt(led: dict[str, Any]) -> str:
    """The attempt id a client should use next: the open one, or epoch:attempt+1."""
    inf = led.get("inflight")
    if inf:
        return inf["attempt"]
    return str(led["epoch"]) + "." + str(led["attempts"] + 1)


def state(sim: str, attempt: str | None = None) -> dict[str, Any]:
    """The single source of truth a worker reads before, during and after an epoch.

    ``inflight`` is an attempt judged but not yet committed (a worker died between the two
    phases); resume it by verifying again with the same attempt id. ``done`` holds the last
    results by attempt id, so a worker that lost a reply reads it here instead of re-running.
    """
    led = ledger(sim)
    st = located_slm.get(sim)
    inf = led.get("inflight")
    out = {"ok": True, "sim": sim, "epoch": led["epoch"], "attempts": led["attempts"],
           "locked_hash": led["locked_hash"], "next_attempt": next_attempt(led),
           "inflight": None if not inf else {k: inf[k] for k in ("attempt", "stage", "started_at", "myelin_index",
                                                                    "somnance", "epoch") if k in inf},
           "done": [d["attempt"] for d in led.get("done", [])][-10:],
           "anchor": {"cell": st["cell"], "z": st["z"], "moves": st.get("moves", 0)},
           "rules": RULES, "last": (led["history"] or [None])[-1], "server_time": _now()}
    if attempt:
        hit = [d for d in led.get("done", []) if d["attempt"] == attempt]
        out["attempt"] = hit[-1]["result"] if hit else None
    return out


def _judge(tasks: dict, locked: dict, props: list, m: float, som: float) -> dict[str, Any]:
    verdicts, passed, soft, failed = [], 0, 0, 0
    by_key = {str(p.get("key")): p for p in props if isinstance(p, dict)}
    for key, ans in locked.items():
        key, ans = str(key), str(ans)
        p = by_key.get(key) or {}
        lab, conf = str(p.get("label") or ""), _clip01(p.get("confidence"), 0.0)
        chance = 1.0 / len(tasks[key]["labels"])
        floor = chance + RULES["floor_gain"] * m * (1.0 - chance)
        if lab == ans and conf >= floor and conf > chance + 1e-9:
            v = "pass"; passed += 1
        elif lab == ans:
            v = "soft"; soft += 1
        else:
            v = "fail"; failed += 1
        verdicts.append({"key": key, "verdict": v, "proposal": lab or None, "confidence": round(conf, 6),
                         "floor": round(floor, 4)})
    n = len(locked)
    rate = passed / n
    need = max(RULES["advance_min"], m)
    awake = som < RULES["sleep_at"]
    return {"verdicts": verdicts, "passed": passed, "soft": soft, "failed": failed, "rate": rate, "need": need,
            "awake": awake, "advance": awake and rate >= need}


def _feed_lines(tasks: dict, locked: dict, verdicts: list) -> list[str]:
    common = _common_tokens(list(tasks.values()))
    lines = []
    for vd in verdicts:
        t = tasks[vd["key"]]
        ans = " ".join(mesh_slm._tokenize(str(locked[vd["key"]]))) or str(locked[vd["key"]]).lower()
        words = [w for w in dict.fromkeys(mesh_slm._tokenize(t["ask"])) if w not in common][:24]
        line = " ".join(w + " " + ans for w in words)
        if line and mesh_slm._tokenize(line):
            lines += [line] * (1 if vd["verdict"] == "pass" else 2)
    return lines


def _kv_put(cn, key: str, value: Any) -> None:
    cn.execute("INSERT INTO brain_kv(key, value, updated_at) VALUES(?, ?, CURRENT_TIMESTAMP) "
               "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=CURRENT_TIMESTAMP",
               (key, json.dumps(value, separators=(",", ":"), ensure_ascii=False)))


def _kv_read(cn, key: str) -> Any:
    row = cn.execute("SELECT value FROM brain_kv WHERE key=?", (key,)).fetchone()
    try:
        return json.loads(row[0]) if row else None
    except (TypeError, ValueError):
        return None


def verify(sim: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Judge proposals against the locked answers, train, and maybe advance the epoch.

    body: ``{tasks, proposals: [{key, label, confidence}], locked: {key: answer},
    myelin_index, somnance, attempt?, consolidate (default true)}``.

    Two phases, each one atomic write, so a worker or this process killed at any point loses
    nothing and applies nothing twice:

    1. **judge**: the verdicts, the proposals and the myelin and somnance used are written to the
       ledger as ``inflight`` under the attempt id. A retry of the same attempt reuses them, so a
       restarted worker that read a newer myelin value still finishes the attempt it started.
    2. **commit**: one SQLite transaction writes the training text, the moved anchor and the ledger
       (epoch, history, the stored result under ``done``) and clears ``inflight``.

    A retry of a committed attempt returns the stored result (``replayed: true``). Training rounds
    run after the commit and are idempotent in effect (they re-read the corpus).
    """
    try:
        tasks = {t["key"]: t for t in _tasks(body.get("tasks"))}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}
    locked = body.get("locked")
    props = body.get("proposals")
    if not isinstance(locked, dict) or not locked or not isinstance(props, list):
        return 400, {"ok": False, "error": "locked (object) and proposals (list) are required"}
    locked = {str(k): str(v) for k, v in locked.items()}
    if set(locked) - set(tasks):
        return 400, {"ok": False, "error": "every locked answer must belong to a task"}
    for k, v in locked.items():
        if v not in tasks[k]["labels"]:
            return 400, {"ok": False, "error": "locked answer for " + k + " is not one of its labels"}
    attempt = body.get("attempt")
    if attempt is not None and not (isinstance(attempt, str) and ATTEMPT_RE.match(attempt)):
        return 400, {"ok": False, "error": "attempt must match " + ATTEMPT_RE.pattern}
    lh = locked_hash(locked)

    with _lock(sim):
        led = ledger(sim)
        attempt = attempt or next_attempt(led)
        hit = [d for d in led.get("done", []) if d["attempt"] == attempt]
        if hit:
            return 200, dict(hit[-1]["result"], replayed=True)
        if led["locked_hash"] and led["locked_hash"] != lh:
            return 409, {"ok": False, "error": "locked answers differ from the set bound to this simulation",
                         "bound": led["locked_hash"], "given": lh}
        inf = led.get("inflight")
        if inf and inf.get("attempt") == attempt and inf.get("locked_hash") == lh:
            j, m, som, resumed = inf["judged"], inf["myelin_index"], inf["somnance"], True
        else:
            m = _clip01(body.get("myelin_index"), 0.5)
            som = _clip01(body.get("somnance"), 0.0)
            j, resumed = _judge(tasks, locked, props, m, som), False
            if inf:   # a different attempt was left open by a worker that never came back
                led.setdefault("abandoned", []).append({"attempt": inf.get("attempt"), "at": _now()})
                led["abandoned"] = led["abandoned"][-20:]
            led["inflight"] = {"attempt": attempt, "stage": "judged", "started_at": _now(), "epoch": led["epoch"],
                               "myelin_index": m, "somnance": som, "locked_hash": lh, "judged": j}
            brain_kv.kv_set_json(KV_PREFIX + sim, led)                       # phase 1: one write

        lines = _feed_lines(tasks, locked, j["verdicts"])
        new_anchor, moved = (None, None)
        if j["advance"]:
            new_anchor, moved = located_slm.plan_move(
                sim, [locked[v["key"]] for v in j["verdicts"] if v["verdict"] == "pass"], RULES["move_gain"] * m)

        # phase 2: one transaction. Re-read the ledger inside it (compare and set): another process
        # may have committed this attempt in the meantime.
        cn = open_conn()
        try:
            cn.executescript(mesh_slm._DDL + "CREATE TABLE IF NOT EXISTS brain_kv (key TEXT PRIMARY KEY, value TEXT NOT NULL, "
                             "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);")
            cn.execute("BEGIN IMMEDIATE")
            cur = _kv_read(cn, KV_PREFIX + sim) or led
            hit = [d for d in cur.get("done", []) if d["attempt"] == attempt]
            if hit:
                cn.execute("ROLLBACK")
                return 200, dict(hit[-1]["result"], replayed=True)
            tag = body.get("feed_source") if isinstance(body.get("feed_source"), str) and body.get("feed_source") else SOURCE_AXIS
            for line in lines:
                cn.execute("INSERT INTO mesh_corpus_feed(text, source) VALUES(?, ?)", (line, tag))
            cn.execute("DELETE FROM mesh_corpus_feed WHERE id <= (SELECT MAX(id) FROM mesh_corpus_feed) - ?",
                       (mesh_slm._CORPUS_FEED_CAP,))
            entry = {"at": _now(), "attempt": attempt, "epoch": cur["epoch"], "passed": j["passed"], "soft": j["soft"],
                     "failed": j["failed"], "pass_rate": round(j["rate"], 4), "need": round(j["need"], 4),
                     "floor_gain_m": round(RULES["floor_gain"] * m, 4), "myelin_index": m, "somnance": som,
                     "awake": j["awake"], "advanced": j["advance"], "resumed": resumed}
            cur["attempts"] = int(cur.get("attempts", 0)) + 1
            if not cur.get("locked_hash"):
                cur["locked_hash"] = lh
            if j["advance"]:
                _kv_put(cn, located_slm.KV_PREFIX + sim, new_anchor)
                cur["epoch"] = int(cur["epoch"]) + 1
                entry["anchor"] = moved["cell"]
            reason = None if j["advance"] else (
                "asleep: somnance " + str(som) + " >= " + str(RULES["sleep_at"]) if not j["awake"]
                else "pass rate " + str(round(j["rate"], 4)) + " < " + str(round(j["need"], 4)))
            result = {"ok": True, "sim": sim, "attempt": attempt, "epoch": cur["epoch"], "advanced": j["advance"],
                      "reason": reason, "verdicts": j["verdicts"], "summary": entry, "fed": len(lines),
                      "moved": moved, "locked_hash": lh, "resumed": resumed}
            cur["history"] = (cur.get("history", []) + [entry])[-RULES["history"]:]
            cur["done"] = (cur.get("done", []) + [{"attempt": attempt, "result": result}])[-DONE_KEEP:]
            cur["inflight"] = None
            _kv_put(cn, KV_PREFIX + sim, cur)
            cn.execute("COMMIT")
        except BaseException:
            try:
                cn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            cn.close()

    trained = None
    if body.get("consolidate", True):
        try:
            trained = mesh_slm.train_round(max_seconds=5.0, max_chunks=max(10, len(lines)))
            trained = {k: trained.get(k) for k in ("status", "reason", "chunks", "tokens", "edges_updated") if k in trained}
        except Exception as exc:  # training is best effort; the verdict stands
            trained = {"status": "error", "reason": type(exc).__name__}
    return 200, dict(result, trained=trained)


def reset(sim: str) -> dict[str, Any]:
    """Operator reset: unbind the locked answers and return the epoch to 0. The anchor stays."""
    led = ledger(sim)
    led.update({"epoch": 0, "attempts": 0, "locked_hash": None, "history": led["history"][-5:],
                "inflight": None, "done": [], "reset_at": _now()})
    brain_kv.kv_set_json(KV_PREFIX + sim, led)
    return {"ok": True, "sim": sim, "epoch": 0}


__all__ = ["RULES", "ledger", "locked_hash", "next_attempt", "propose", "reset", "state", "status", "verify"]

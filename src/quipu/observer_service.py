"""QUIPU Observer — the bi-directional learning hub for the OCR fleet.

QUIPU sits between the two capture applications as the Observer:

    Loadopoly-OCR  (major UNSTRUCTURED images: archival scans, scenery,
                    open-vocabulary documents)  → vision axis (broad observation)
    Bakugo         (relatively STRUCTURED images: trading cards, closed
                    catalog vocabulary, collector numbers)  → touch axis
                    (construction / structured form)

Both applications FEED observations in (``POST /observe``), and both RECEIVE
the mesh's accumulated learnings back (``GET /guidance``) to drive their OCR:
Loadopoly-OCR injects the learned lexicon into its extraction prompt as
disambiguation priors; Bakugo uses cross-corpus token frequencies to break
ties between otherwise-ambiguous catalog collector numbers.

The Observer never blocks a client: everything degrades to "no guidance".
Learning happens in a background trainer thread that folds fresh observations
into the MESH SLM (vocab + quipu bigram edges) on a fixed cadence, so the
enacted guidance strengthens as both corpora accumulate.

Endpoints (all JSON unless noted):
    GET  /health              liveness + mesh counters + hideout identity (counts are cached; see QUIPU_HEALTH_TTL_S)
    GET  /state               mesh_slm.state_summary()
    GET  /hideout             Black Bulls Hideout realization (scbrain-hideout)
    POST /observe             {source, text, kind?, confidence?, meta?}
    GET  /guidance?source=X   lexicon, pairs, calibration, per-source stats
    POST /feedback            {source, expected, observed?, confidence?}
    GET  /relational          kept relational records (?source=, ?source=&entity=)
    POST /relational          {source, relational}: keep a record without feeding any text to the mesh
                              (a coordinator's result is generated, so it is shared, not learned)
    GET  /digest              today's learning digest (text/plain)

Sources: SOURCE_PROFILES below; quipu-voice is the fleet's speech service (transcripts, never audio).

Environment:
    QUIPU_HOST            bind address (default 0.0.0.0)
    QUIPU_PORT            port (default 7100)
    QUIPU_TRAIN_INTERVAL  seconds between trainer wake-ups (default 45)
    QUIPU_TRAIN_BUDGET    max seconds per train_round (default 8)
    QUIPU_HEALTH_TTL_S    how often the vocab/edge counts reported by /health and
                          the /observe reply are refreshed in the background (default 60).
                          Counting ~1.3M edges takes ~15 s, so neither route computes it per request.
    SCB_DB_PATH           SQLite brain location (honoured by local_store)
    QUIPU_HIDEOUT_HOST    MESH peer host (default scbrain-hideout)
    QUIPU_HIDEOUT_MESH    mesh target (default hideout-mesh)
    QUIPU_HIDEOUT_TUNNEL  Dev Tunnel id (default scbrain-hideout.use2)

Stdlib only — no new dependencies.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from . import brain_kv, hideout_mesh, mesh_slm, world_model, security
from .qpsi import edge_admission
from ._version import __version__
from .local_store import db_path

# ---------------------------------------------------------------------------
# Source profiles — how each application routes onto the mesh sense-axes.
# Marker substrings are chosen so mesh_slm._axis_for_source() routes them:
#   "commoncrawl" → axis 0 (vision: broad unstructured observation)
#   "code"        → axis 1 (touch: structured construction)
# ---------------------------------------------------------------------------
SOURCE_PROFILES: dict[str, dict[str, Any]] = {
    "loadopoly-ocr": {
        "kind": "unstructured",
        "axis": "vision",
        "axis_source": "loadopoly-ocr/commoncrawl/hideout-mesh",
        "sibling": "bakugo",
    },
    "bakugo": {
        "kind": "structured",
        "axis": "touch",
        "axis_source": "bakugo/code/hideout-mesh",
        "sibling": "loadopoly-ocr",
    },
    # Perceptopoly: spatial coordination — relational measurements taken from the
    # observer's perspective — required to coincide with both Loadopoly-OCR and
    # Bakugo (qpsi.interstitial measures that arc).  Routed by the ("percept", 5)
    # marker in mesh_slm._SOURCE_AXIS_MAP.
    "perceptopoly": {
        "kind": "spatial_relational",
        "axis": "perception",
        "axis_source": "perceptopoly/percept/hideout-mesh",
        "sibling": "loadopoly-ocr",
        "siblings": ["loadopoly-ocr", "bakugo"],
    },
    "supply-chain-brain": {
        "kind": "analytical",
        "axis": "brain",
        "axis_source": "supply-chain-brain/arxiv/hideout-mesh",
        "sibling": "hubcore",
    },
    "hubcore": {
        "kind": "governance",
        "axis": "perception",
        "axis_source": "hubcore/self-docs/hideout-mesh",
        "sibling": "supply-chain-brain",
    },
    "hub-floor": {
        "kind": "tasks",
        "axis": "body",
        "axis_source": "hub-floor/wiki/hideout-mesh",
        "sibling": "hubcore",
    },
    "jobhawk": {
        "kind": "market_demand",
        "axis": "touch",
        "axis_source": "jobhawk/code/hideout-mesh",
        "sibling": "supply-chain-brain",
    },
    "stockopoly": {
        "kind": "warehouse_spatial_slotting",
        "axis": "touch",
        "axis_source": "stockopoly/code/hideout-mesh",
        "sibling": "loadopoly-ocr",
        "siblings": ["loadopoly-ocr", "bakugo"],
    },
    # quipu-voice (fleet services/quipu_voice): speech from edge devices and the fleet, transcribed by
    # faster-whisper; each transcript arrives as one observation (kind "speech", meta: device, utterance id,
    # duration, language). Its axis_source carries no _SOURCE_AXIS_MAP marker, so speech feeds the mesh broad
    # and unrouted, like hubcore: giving hearing a sense-axis of its own is a change to the governed axis map.
    "quipu-voice": {
        "kind": "speech",
        "axis": "hearing",
        "axis_source": "quipu-voice/speech/hideout-mesh",
        "sibling": "hubcore",
    },
}

_ALIASES = {
    "loadopoly": "loadopoly-ocr",
    "loadopoly_ocr": "loadopoly-ocr",
    "loadopolyocr": "loadopoly-ocr",
    "geograph": "loadopoly-ocr",
    "cardcenter": "bakugo",
    "scb": "supply-chain-brain",
    "scb-brain": "supply-chain-brain",
    "scb_brain": "supply-chain-brain",
    "supply_chain_brain": "supply-chain-brain",
    "supply-chain": "supply-chain-brain",
    "hub": "hubcore",
    "hub-core": "hubcore",
    "hub_core": "hubcore",
    "floor": "hub-floor",
    "hub_floor": "hub-floor",
    "job_hawk": "jobhawk",
    "job-hawk": "jobhawk",
    "stockopoly": "stockopoly",
    "stock_opoly": "stockopoly",
    "quipu_voice": "quipu-voice",
    "quipuvoice": "quipu-voice",
    "voice": "quipu-voice",
}

_STATS_KEY = "observer:{source}:stats"
_FEEDBACK_KEY = "observer:{source}:feedback"
_LAST_TRAIN_KEY = "observer:last_train"
_LAST_OSCILLATION_KEY = "observer:last_oscillation"
_FRAME_KEY = "observer:frame:{source}"     # latest physical frame posted by a source (meta.frame)
_RELATIONAL_KEY = "relational:{source}:{entity}"   # latest relational record of one entity (meta.relational)
_RELATIONAL_INDEX = "relational:index"             # source:entity -> summary, for every client to read
_RELATIONAL_MAX_BYTES = 256 * 1024
_FRAME_FIELDS = ("standoff_m", "scale_mm_per_px", "coplanarity", "bearing_deg", "range_m",
                 "enu_e", "enu_n", "enu_u", "sigma_m", "reference_frame")

_last_oscillation: dict[str, Any] = {}

_pending_lock = threading.Lock()
_pending_observations = 0

# GET /health is the container's liveness probe (4 s timeout). It used to call
# mesh_slm.state_summary(), which counts ~1.3M edges and builds the mesh field
# under the brain's write lock; while /observe traffic held that lock the probe
# timed out and the container sat "unhealthy". /health now reports counts that a
# background thread refreshes at most every QUIPU_HEALTH_TTL_S seconds, so the
# probe never waits on the brain.
_HEALTH_TTL_S = float(os.environ.get("QUIPU_HEALTH_TTL_S", "60"))
_health_counts: dict[str, Any] = {"vocab": None, "edges": None, "at": None}
_health_refreshing = threading.Lock()


def _refresh_health_counts() -> None:
    if not _health_refreshing.acquire(blocking=False):
        return
    try:
        with mesh_slm._conn() as cn:
            vocab = int(cn.execute("SELECT COUNT(*) AS c FROM mesh_slm_vocab").fetchone()["c"])
            edges = int(cn.execute("SELECT COUNT(*) AS c FROM mesh_slm_quipu").fetchone()["c"])
        _health_counts.update(vocab=vocab, edges=edges, at=time.time())
    except Exception:
        pass
    finally:
        _health_refreshing.release()


def _health_snapshot() -> dict[str, Any]:
    at = _health_counts["at"]
    if at is None or time.time() - at > _HEALTH_TTL_S:
        threading.Thread(target=_refresh_health_counts, name="health-counts", daemon=True).start()
    return {
        "vocab": _health_counts["vocab"],
        "edges": _health_counts["edges"],
        "counts_age_s": None if at is None else round(time.time() - at, 1),
    }


def _canonical_source(raw: str | None) -> str | None:
    s = (raw or "").strip().lower().replace(" ", "-")
    if s in SOURCE_PROFILES:
        return s
    return _ALIASES.get(s.replace("-", "_"), _ALIASES.get(s))


def _bump_pending(n: int = 1) -> None:
    global _pending_observations
    with _pending_lock:
        _pending_observations += n


def _drain_pending() -> int:
    global _pending_observations
    with _pending_lock:
        n = _pending_observations
        _pending_observations = 0
        return n


def _load_stats(source: str) -> dict[str, Any]:
    return brain_kv.kv_get_json(_STATS_KEY.format(source=source), {}) or {}


def _save_stats(source: str, stats: dict[str, Any]) -> None:
    brain_kv.kv_set_json(_STATS_KEY.format(source=source), stats)


def _record_observation(source: str, tokens: int, confidence: float | None) -> dict[str, Any]:
    stats = _load_stats(source)
    stats["observations"] = int(stats.get("observations", 0)) + 1
    stats["tokens"] = int(stats.get("tokens", 0)) + tokens
    if confidence is not None:
        prev = float(stats.get("confidence_ema", confidence))
        stats["confidence_ema"] = round(0.9 * prev + 0.1 * float(confidence), 4)
    stats["last_seen"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_stats(source, stats)
    return stats


def _known_token_coverage(tokens: list[str]) -> tuple[float, list[str]]:
    """Fraction of tokens already in the mesh vocab, plus the unknown ones."""
    if not tokens:
        return 0.0, []
    unknown: list[str] = []
    known = 0
    with mesh_slm._conn() as cn:
        for tok in dict.fromkeys(tokens):
            row = cn.execute(
                "SELECT 1 FROM mesh_slm_vocab WHERE token = ?", (tok,)
            ).fetchone()
            if row:
                known += 1
            else:
                unknown.append(tok)
    distinct = len(dict.fromkeys(tokens))
    return (known / distinct if distinct else 0.0), unknown[:12]


def _lexicon(limit: int = 60, numeric_only: bool = False) -> list[dict[str, Any]]:
    """Top mesh tokens by frequency — the shared cross-corpus lexicon."""
    where = "WHERE token GLOB '[0-9]*'" if numeric_only else ""
    with mesh_slm._conn() as cn:
        rows = cn.execute(
            f"SELECT token, freq FROM mesh_slm_vocab {where} "
            "ORDER BY freq DESC, last_seen DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [{"token": r["token"], "freq": int(r["freq"])} for r in rows]


def _strong_pairs(limit: int = 40) -> list[dict[str, Any]]:
    """Strongest quipu bigram edges — context for post-OCR correction."""
    with mesh_slm._conn() as cn:
        rows = cn.execute(
            "SELECT a.token AS src, b.token AS dst, q.weight, q.samples "
            "FROM mesh_slm_quipu q "
            "JOIN mesh_slm_vocab a ON a.token_id = q.src "
            "JOIN mesh_slm_vocab b ON b.token_id = q.dst "
            "ORDER BY q.weight DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [
        {
            "src": r["src"],
            "dst": r["dst"],
            "weight": round(float(r["weight"]), 5),
            "samples": int(r["samples"]),
        }
        for r in rows
    ]


def _calibration(source: str) -> dict[str, Any]:
    """Confidence guidance derived from what the Observer has seen."""
    stats = _load_stats(source)
    ema = stats.get("confidence_ema")
    if ema is None:
        return {"suggested_min_confidence": 0.5, "basis": "default (no observations yet)"}
    suggested = max(0.35, min(0.9, round(float(ema) - 0.15, 3)))
    return {
        "suggested_min_confidence": suggested,
        "basis": f"EMA of {stats.get('observations', 0)} observed confidences ({ema})",
    }


def _guidance(source: str, limit: int, device_id: str | None = None) -> dict[str, Any]:
    profile = SOURCE_PROFILES[source]
    sibling = profile["sibling"]
    summary = mesh_slm.state_summary()
    last_osc = _last_oscillation or brain_kv.kv_get_json(_LAST_OSCILLATION_KEY, {}) or {}
    return {
        "ok": True,
        "source": source,
        "kind": profile["kind"],
        "axis": profile["axis"],
        "lexicon": _lexicon(limit),
        "numeric_lexicon": _lexicon(30, numeric_only=True),
        "pairs": _strong_pairs(),
        "calibration": _calibration(source),
        "world_model": world_model.world_model_state(),
        "retrieval_directive": world_model.retrieval_directive(),
        "guidance_directive": world_model.source_guidance_directive(source, device_id=device_id),
        "sources": {
            source: _load_stats(source),
            sibling: _load_stats(sibling),
        },
        "mesh": {
            "vocab": summary.get("vocab_size"),
            "edges": summary.get("quipu_edges"),
            "weyl_tensor": brain_kv.kv_get_json("learnings:weyl_tensor", None),
        },
        "last_train": brain_kv.kv_get_json(_LAST_TRAIN_KEY, None),
        "oscillation": {
            "phi": float(last_osc.get("phi", 0.0)),
            "coherence": float(last_osc.get("coherence", 0.0)),
            "temperature_bias": float(last_osc.get("temperature", 0.7)),
        },
        "bond_shear": _bond_shear_payload(),
        "magic": _magic_payload(source, profile.get("axis")),
        "deepmap": _deepmap_payload(profile.get("axis")),
    }


def _deepmap_payload(axis: Optional[str], limit: int = 5) -> dict[str, Any]:
    """The DeepMap pathways whose dominant plane is this source's own, with their information account."""
    try:
        rec = brain_kv.kv_get_json("entirety:deepmap:latest", {}) or {}
    except Exception:
        rec = {}
    keep = ("tokens", "hops", "surprisal_bits", "interstitial_bits", "magic", "magic_floor", "design",
            "held", "cpt_asymmetry", "delivered_bits", "info_mass_kg", "gain", "supernova", "expansion_gain",
            "shadow_hops")
    own = [{k: p.get(k) for k in keep} for p in rec.get("paths") or []
           if isinstance(p, dict) and p.get("plane") == axis]
    sn = rec.get("supernova") or {}
    return {"at": rec.get("at"), "paths": own[:limit], "all_paths": len(rec.get("paths") or []),
            "by_plane": rec.get("by_plane") or {}, "totals": rec.get("totals") or {},
            "supernova": {"fresh": sn.get("fresh", 0), "pressure": sn.get("pressure", 0.0),
                          "npcs": (sn.get("npcs") or [])[:8]}}


def _magic_payload(source: str, axis: Optional[str]) -> dict[str, Any]:
    """The mesh-flow magic reading as this source sees it: its own plane, the total, every plane."""
    try:
        rec = brain_kv.kv_get_json("entirety:mesh_flow:magic", {}) or {}
    except Exception:
        rec = {}
    planes = rec.get("planes") or {}
    own = planes.get(axis or "") or {}
    return {
        "total": float(rec.get("total", 0.0) or 0.0),
        "share_of_max": float(rec.get("share_of_max", 0.0) or 0.0),
        "own_axis": axis,
        "own": {k: float(own.get(k, 0.0) or 0.0) for k in ("magic", "matter", "antimatter", "unheld")},
        "positron_held": float((rec.get("positron") or {}).get("ground_probability", 0.0) or 0.0),
        "cpt": rec.get("cpt") or {},
        "planes": {a: float((v or {}).get("magic", 0.0) or 0.0) for a, v in planes.items()},
        "by_source": rec.get("by_source") or {},
        "shadow_tokens": _own_shadow_tokens(axis),
    }


def _own_shadow_tokens(axis: Optional[str], limit: int = 10) -> list[dict[str, Any]]:
    """Proposed shadow tokens on this source's own plane, with their pathway magic (never applied)."""
    try:
        props = brain_kv.kv_get_json("entirety:mesh_flow:proposals", {}) or {}
    except Exception:
        props = {}
    out = []
    for t in props.get("tokens") or []:
        if not isinstance(t, dict) or t.get("plane") != axis:
            continue
        pw = t.get("pathway") or {}
        out.append({"token": t.get("token"), "lift": float(t.get("lift", 0.0) or 0.0),
                    "sessions": len(t.get("sessions") or []),
                    "magic": float(pw.get("magic", 0.0) or 0.0), "held": float(pw.get("held", 1.0) or 0.0),
                    "status": t.get("status"), "realisation": t.get("realisation")})
    return out[:limit]


def _bond_shear_payload() -> dict[str, Any]:
    """Yield and shear ratio of the last published LiTaSb bond-shear chain."""
    try:
        rec = brain_kv.kv_get_json("entirety:bond_shear:latest", {}) or {}
    except Exception:
        rec = {}
    return {
        "yield": float(rec.get("yield", 0.0) or 0.0),
        "shear_ratio": float(rec.get("shear_ratio", 0.0) or 0.0),
        "litasb_rupture_nn": float((rec.get("rupture") or {}).get("litasb_nn", 0.0) or 0.0),
    }




def _keep_relational(source: str, rec: Any) -> Optional[dict[str, Any]]:
    """Keep the latest relational record an entity's source posted (meta.relational; e.g. Perceptopoly's
    perceptopoly.control/1: Control, pair agreement, wells, links) and its line in the index, so every
    client reads it from GET /relational. Records without an agent_id or schema, or larger than
    _RELATIONAL_MAX_BYTES, are not kept. Returns what was kept, or None."""
    if not isinstance(rec, dict):
        return None
    entity = str(rec.get("agent_id") or "").strip()[:64]
    schema = str(rec.get("schema") or "").strip()[:64]
    if not entity or not schema:
        return None
    try:
        if len(json.dumps(rec, default=str)) > _RELATIONAL_MAX_BYTES:
            return None
    except (TypeError, ValueError):
        return None
    now = datetime.now(timezone.utc).isoformat()
    kept = {**rec, "source": source, "received_at": now}
    ro = rec.get("readout") if isinstance(rec.get("readout"), dict) else {}
    der = rec.get("derived") if isinstance(rec.get("derived"), dict) else {}
    links = rec.get("links") if isinstance(rec.get("links"), dict) else {}
    try:
        brain_kv.kv_set_json(_RELATIONAL_KEY.format(source=source, entity=entity), kept)
        idx = brain_kv.kv_get_json(_RELATIONAL_INDEX, {}) or {}
        idx[f"{source}:{entity}"] = {"source": source, "entity": entity, "schema": schema,
                                     "world": rec.get("world"), "received_at": now,
                                     "control": ro.get("control"), "r": ro.get("r"), "well": bool(ro.get("well")),
                                     "breaking": ro.get("breaking"), "limit": der.get("limit"),
                                     "links": {k: links.get(k) for k in ("mirror_of", "lineage_of", "inherited_from", "bonds") if links.get(k)}}
        brain_kv.kv_set_json(_RELATIONAL_INDEX, idx)
    except Exception:
        return None
    return {"entity": entity, "schema": schema}


def _relational_post(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """POST /relational: keep one relational record for a known source, the way meta.relational on /observe
    does, but without text: nothing reaches the mesh corpus, the stats or the world model. For records a
    coordinator synthesises from other sources' work (the Fleet Harness), which are generated and so must
    be shared without being learned (see mesh_slm.region_for_source, 'generated')."""
    source = _canonical_source(body.get("source"))
    if source is None:
        return 400, {"ok": False, "error": "unknown source; expected one of " + ", ".join(sorted(SOURCE_PROFILES))}
    kept = _keep_relational(source, body.get("relational"))
    if kept is None:
        return 400, {"ok": False, "error": "relational must be an object with agent_id and schema, under "
                                           f"{_RELATIONAL_MAX_BYTES} bytes"}
    return 200, {"ok": True, "source": source, "kept": kept}


def _relational(qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
    """GET /relational: the index of every kept relational record (?source= filters it), or one record
    (?source=&entity=)."""
    source = (qs.get("source") or [""])[0]
    entity = (qs.get("entity") or [""])[0]
    if source and entity:
        rec = brain_kv.kv_get_json(_RELATIONAL_KEY.format(source=source, entity=entity[:64]), None)
        return (200, {"ok": True, "record": rec}) if rec else (404, {"ok": False, "error": "no relational record"})
    idx = brain_kv.kv_get_json(_RELATIONAL_INDEX, {}) or {}
    if source:
        idx = {k: v for k, v in idx.items() if v.get("source") == source}
    return 200, {"ok": True, "index": idx}


def _observe(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    # Enforce gVisor security and payload bounding
    valid, sec_err = security.validate_observe_payload(body)
    if not valid:
        return 400, {"ok": False, "error": f"Security boundary error: {sec_err}"}

    source = _canonical_source(body.get("source"))
    if source is None:
        return 400, {
            "ok": False,
            "error": "unknown source; expected one of "
            + ", ".join(sorted(SOURCE_PROFILES)),
        }
    text = str(body.get("text") or "").strip()
    if not text:
        return 400, {"ok": False, "error": "text is required"}

    profile = SOURCE_PROFILES[source]
    confidence = body.get("confidence")
    try:
        confidence = None if confidence is None else float(confidence)
    except (TypeError, ValueError):
        confidence = None

    tokens = mesh_slm._tokenize(text)
    fed = mesh_slm.feed_corpus(text, source=profile["axis_source"])
    coverage, unknown = _known_token_coverage(tokens)
    stats = _record_observation(source, len(tokens), confidence)
    _bump_pending()

    osc = (body.get("meta") or {}).get("oscillation") or {}
    if osc:
        _last_oscillation.clear()
        _last_oscillation.update(osc)
        try:
            brain_kv.kv_set_json(_LAST_OSCILLATION_KEY, osc)
        except Exception:
            pass

    # Physical frame: the observer's relational measurements (Perceptopoly's
    # standoff/scale/coplanarity, an OCR anchor's bearing/range, ENU metres).
    # Only known numeric fields are kept; the latest frame per source is persisted
    # so qpsi.interstitial can place an arc record next to physical coordinates.
    frame_in = (body.get("meta") or {}).get("frame") or {}
    if isinstance(frame_in, dict) and frame_in:
        frame: dict[str, Any] = {}
        for k in _FRAME_FIELDS:
            v = frame_in.get(k)
            if k == "reference_frame":
                if isinstance(v, str) and v:
                    frame[k] = v[:64]
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                frame[k] = float(v)
        if frame:
            frame["source"] = source
            frame["at"] = datetime.now(timezone.utc).isoformat()
            try:
                brain_kv.kv_set_json(_FRAME_KEY.format(source=source), frame)
            except Exception:
                pass

    relational = _keep_relational(source, (body.get("meta") or {}).get("relational"))

    world_model_result = world_model.assess_observation(
        source=source,
        tokens=tokens,
        confidence=confidence,
        coverage=coverage,
        novel_tokens=unknown,
    )

    # The reply's mesh counts come from the same background-refreshed snapshot as
    # /health: state_summary() takes ~15 s on the full brain, longer than the
    # clients' timeout, so every observation timed out after it had been applied.
    counts = _health_snapshot()
    res_body = {
        "ok": True,
        "source": source,
        "kind": body.get("kind") or profile["kind"],
        "axis": profile["axis"],
        "fed_rows": fed,
        "tokens": len(tokens),
        "enacted": {
            "known_token_coverage": round(coverage, 4),
            "novel_tokens": unknown,
            "calibration": _calibration(source),
        },
        "world_model": world_model_result,
        "relational": relational,
        "totals": {
            "observations": stats.get("observations"),
            "tokens": stats.get("tokens"),
        },
        "mesh": {"vocab": counts["vocab"], "edges": counts["edges"]},
        "hideout": hideout_mesh.hideout_identity(),
    }
    if osc:
        res_body["oscillation"] = osc
    return 200, res_body


def _feedback(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Ground-truth reinforcement: the app tells the Observer what was right."""
    valid, sec_err = security.validate_feedback_payload(body)
    if not valid:
        return 400, {"ok": False, "error": f"Security boundary error: {sec_err}"}

    source = _canonical_source(body.get("source"))
    if source is None:
        return 400, {"ok": False, "error": "unknown source"}
    expected = str(body.get("expected") or "").strip()
    if not expected:
        return 400, {"ok": False, "error": "expected is required"}
    observed = str(body.get("observed") or "").strip()

    profile = SOURCE_PROFILES[source]
    # Ground truth is fed with extra weight (twice) so corrections outweigh
    # the original misreading in the bigram statistics.
    mesh_slm.feed_corpus(expected, source=profile["axis_source"])
    mesh_slm.feed_corpus(expected, source=profile["axis_source"])
    _bump_pending(2)

    key = _FEEDBACK_KEY.format(source=source)
    log = brain_kv.kv_get_json(key, []) or []
    log.append(
        {
            "expected": expected[:200],
            "observed": observed[:200],
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    brain_kv.kv_set_json(key, log[-200:])
    return 200, {"ok": True, "source": source, "recorded": True, "log_size": len(log)}



def _lambda_clusters(body: dict[str, Any], decision) -> tuple[int, dict[str, Any]]:
    """The Internal Marketplace's clusters for the λ tokens (shadow_tokens).  Only the
    marketplace's own sources may set them; the edge has already checked who is asking."""
    from . import shadow_tokens
    source = (decision.source if decision is not None and decision.source else None) \
        or _canonical_source(body.get("source"))
    if source not in shadow_tokens.MARKET_SOURCES:
        return 403, {"ok": False, "error": f"clusters come from the marketplace ({', '.join(shadow_tokens.MARKET_SOURCES)})"}
    return 200, shadow_tokens.store_clusters(body.get("clusters"), source)

def _slm(body: dict[str, Any], endpoint_kind: str | None = None) -> tuple[int, dict[str, Any]]:
    """Execute universal MESH-SLM inference, classification, or scoring over HTTP."""
    try:
        specialist = body.get("specialist")
        decision = type("D", (), {"model_id": "mesh-slm/torus-quipu-7d", "score": 0.85})()
        kind = endpoint_kind or body.get("kind")

        if kind == "classify":
            labels = body.get("labels") or []
            prompt = body.get("prompt") or body.get("text") or ""
            payload = {"kind": "classify", "labels": labels, "prompt": prompt}
            result = mesh_slm.slm_caller(decision, payload, {}, specialist=specialist)
            return 200, {"ok": True, "result": result}
        elif kind == "score":
            text = body.get("text") or body.get("prompt") or ""
            payload = {"kind": "score", "text": text}
            result = mesh_slm.slm_caller(decision, payload, {}, specialist=specialist)
            return 200, {"ok": True, "result": result}
        else:
            prompt = body.get("prompt") or body.get("text") or ""
            max_new_tokens = int(body.get("max_new_tokens", 24))
            out = mesh_slm.generate(prompt, max_new_tokens=max_new_tokens, specialist=specialist)
            return 200, {
                "ok": True,
                "result": {
                    "text": out.get("text", ""),
                    "confidence": out.get("confidence", 0.0),
                    "tokens_emitted": out.get("tokens_emitted", 0),
                    "mesh_field_8d": out.get("mesh_field_8d", 0.0),
                    "specialist": specialist,
                    "model": "mesh-slm/torus-quipu-7d",
                },
            }
    except mesh_slm.MeshSLMUnavailable as exc:
        return 503, {"ok": False, "error": f"MeshSLMUnavailable: {exc}"}
    except Exception as exc:
        return 500, {"ok": False, "error": str(exc)}


def _world_model_transition(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Forward state prediction and rollout simulation endpoint."""
    try:
        state = body.get("state", {})
        if "actions" in body:
            actions = body.get("actions", [])
            dt = float(body.get("dt", 1.0))
            trajectory = world_model.simulate_rollout(state, actions, dt=dt)
            return 200, {
                "ok": True,
                "mode": "rollout",
                "trajectory": [s.to_dict() for s in trajectory],
                "final_state": trajectory[-1].to_dict(),
            }
        else:
            action = body.get("action")
            dt = float(body.get("dt", 1.0))
            next_state = world_model.transition_step(state, action, dt=dt)
            return 200, {
                "ok": True,
                "mode": "step",
                "predicted_state": next_state.to_dict(),
            }
    except Exception as exc:
        return 400, {"ok": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# Background trainer — the Observer's learning loop.
# ---------------------------------------------------------------------------

def _trainer_loop(interval: float, budget: float) -> None:
    while True:
        time.sleep(interval)
        pending = _drain_pending()
        if pending <= 0:
            continue
        try:
            started = time.time()
            summary = mesh_slm.train_round(max_seconds=budget, max_chunks=200)
            brain_kv.kv_set_json(
                _LAST_TRAIN_KEY,
                {
                    "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "pending_consumed": pending,
                    "seconds": round(time.time() - started, 2),
                    "summary": {
                        k: v
                        for k, v in (summary or {}).items()
                        if isinstance(v, (int, float, str, bool))
                    },
                },
            )
            print(f"[observer] train_round: {pending} pending folded in "
                  f"({time.time() - started:.1f}s)", flush=True)
            hideout_mesh.realize_hideout_fleet()
        except Exception:
            traceback.print_exc()


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

class ObserverHandler(BaseHTTPRequestHandler):
    server_version = f"quipu-observer/{__version__}"

    def log_message(self, fmt: str, *args: Any) -> None:  # keep stdout clean
        pass

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self._send_raw(code, body, "application/json")

    def _send_raw(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # CORS: echo only origins the operator bound (grant browser_origins or
        # QUIPU_CORS_ORIGINS) — never "*", which let any open web page write here.
        allow = edge_admission.cors_origin(self.headers.get("Origin"))
        if allow:
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers",
                             "Content-Type, X-Quipu-Source, X-Quipu-Timestamp, X-Quipu-Signature, "
                             "X-Quipu-Idempotency")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _edge(self, method: str, path: str, raw: bytes, body: dict[str, Any]):
        """Identity and admission for a mutating route (qpsi.edge_admission)."""
        text = ""
        if path == "/observe":
            text = str(body.get("text") or "")
        elif path == "/feedback":
            text = str(body.get("expected") or "")
        try:
            tokens = len(mesh_slm._tokenize(text)) if text else 0
        except Exception:
            tokens = len(text.split())
        return edge_admission.edge().admit(method, path, dict(self.headers.items()), raw, body,
                                           _canonical_source, tokens)

    def _refuse(self, d) -> None:
        extra = {"Retry-After": str(d.retry_after)} if d.retry_after else None
        body = json.dumps({"ok": False, "error": d.error, "edge": d.to_json()}).encode()
        self._send_raw(d.code, body, "application/json", extra)

    def do_OPTIONS(self) -> None:  # CORS preflight for the browser clients
        self._send_raw(204, b"", "text/plain")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/health":
                counts = _health_snapshot()
                sec_posture = security.get_security_posture()
                self._send_json(200, {
                    "ok": True,
                    "service": "quipu-observer",
                    "version": __version__,
                    "db": str(db_path()),
                    **counts,
                    "pending": _pending_observations,
                    "hideout": hideout_mesh.hideout_identity(),
                    "gvisor_sandboxed": sec_posture["gvisor_sandboxed"],
                    "security_tier": sec_posture["isolation_tier"],
                })
            elif parsed.path == "/security":
                self._send_json(200, security.get_security_posture())
            elif parsed.path == "/state":
                state_data = mesh_slm.state_summary()
                state_data["gvisor_sandboxed"] = security.is_gvisor_sandboxed()
                self._send_json(200, state_data)
            elif parsed.path == "/hideout":
                self._send_json(200, hideout_mesh.hideout_status())
            elif parsed.path == "/guidance":
                qs = parse_qs(parsed.query)
                source = _canonical_source((qs.get("source") or [None])[0])
                if source is None:
                    self._send_json(400, {
                        "ok": False,
                        "error": "guidance requires ?source=" + "|".join(sorted(SOURCE_PROFILES)),
                    })
                    return
                limit = int((qs.get("limit") or ["60"])[0])
                device_id = (qs.get("device_id") or [self.headers.get("X-Device-ID")])[0]
                self._send_json(200, _guidance(source, max(1, min(limit, 500)), device_id=device_id))
            elif parsed.path == "/world-model":
                self._send_json(200, world_model.world_model_state())
            elif parsed.path == "/anneal":
                # Execute on-demand self-annealing cycle across the sensory manifold
                d = self._edge("GET", "/anneal", b"", {})
                if not d.ok:
                    self._refuse(d)
                    return
                self._send_json(200, world_model.annealing_cycle())
            elif parsed.path == "/edge":
                self._send_json(200, edge_admission.edge().status())
            elif parsed.path == "/relational":
                code, payload = _relational(parse_qs(parsed.query))
                self._send_json(code, payload)
            elif parsed.path == "/entirety":
                from . import entirety_service
                self._send_json(200, entirety_service.status())
            elif parsed.path == "/lambda":
                from . import shadow_tokens
                self._send_json(200, shadow_tokens.latest())
            elif parsed.path == "/the_other":
                # The shared understanding of the Other as last published by the
                # refinement cycle (read-only): what the forge's 52 Hz gate reads.
                from . import brain_kv
                self._send_json(200, brain_kv.kv_get_json("entirety:the_other", {}) or {})
            elif parsed.path == "/bond_shear":
                # The LiTaSb bond-rupture force as a multiplanar shear on the
                # exciton-polariton condensate into the PC/CR-39 optics and
                # asphalt pyrolysis, as last published by the self-organising
                # step (read-only; qpsi/bond_shear.py).
                from . import brain_kv
                self._send_json(200, brain_kv.kv_get_json("entirety:bond_shear:latest", {}) or {})
            elif parsed.path == "/mesh_flow":
                # Axis cells → Mott core → poADAM/rADAM → VNN over the MESH graph, and the
                # shadow edges it proposes (read-only; qpsi/mesh_flow.py). Proposals are
                # never applied: realisation goes through the gates, two signers and the grant.
                from . import brain_kv
                self._send_json(200, {
                    "latest": brain_kv.kv_get_json("entirety:mesh_flow:latest", {}) or {},
                    "proposals": brain_kv.kv_get_json("entirety:mesh_flow:proposals", {}) or {},
                    "magic": brain_kv.kv_get_json("entirety:mesh_flow:magic", {}) or {},
                })
            elif parsed.path == "/ueqgm_proofs":
                # The 2026 proofs and claims as UEQGM information-theory relations on QUIPU's own
                # scales, each with its status; only certified results are counted (read-only;
                # src/quipu/ueqgm_proofs.py).
                from . import brain_kv
                self._send_json(200, brain_kv.kv_get_json("entirety:ueqgm_proofs:latest", {}) or {})
            elif parsed.path == "/deepmap":
                # Deep MESH pathways with their information-theoretic account per hop and per path
                # (Shannon, GARD resolvability, magic, positron/CPT, spikes, infodynamics), as last
                # built by the self-organising step (read-only; qpsi/deepmap.py).
                from . import brain_kv
                self._send_json(200, brain_kv.kv_get_json("entirety:deepmap:latest", {}) or {})
            elif parsed.path == "/rheology":
                # The CRAM axis array read as a viscoelastic material, as last
                # published by pcm_cells.record (read-only): what the Herald's
                # edge weighting reads (qpsi/rheology.py).
                from . import brain_kv
                self._send_json(200, brain_kv.kv_get_json("entirety:pcm:rheology:system_entirety", {}) or {})
            elif parsed.path == "/bathymetry":
                from . import brain_kv
                from .qpsi import vnn_bathymetry
                saved = brain_kv.kv_get_json(vnn_bathymetry.KV_VNN_BATHYMETRY_LATEST, None)
                if not saved:
                    checks = vnn_bathymetry.run_v033_synthetic_checks()
                    grid = vnn_bathymetry.BathymetricGrid.sloped_shelf()
                    hist_grid, _ = vnn_bathymetry.reconstruct_historical_bathymetry(grid, t_historical=1850.0)
                    feat = vnn_bathymetry.extract_bathymetric_features(
                        500.0, 500.0, grid, hist_grid, sediment_flux_x=0.01, sediment_flux_y=-0.005
                    )
                    saved = {
                        "ok": True,
                        "version": "quipu-vnn-bathymetry-v0.33",
                        "bathymetry_features": feat.to_dict(),
                        "v033_synthetic_checks": checks,
                    }
                self._send_json(200, saved)
            elif parsed.path in ("/.well-known/agent.json", "/capabilities"):
                self._send_json(200, {
                    "ok": True,
                    "name": "QUIPU World Model & Observer",
                    "version": __version__,
                    "protocol": "a2a/0.2",
                    "description": (
                        "Non-Markovian computational substrate combining deterministic forward state transitions, "
                        "unsupervised PMI constituent segmentation, 6-plane non-linear shadow shearing, "
                        "viscoelastic rheology, LiTaSb bond-shear Landau survival, and native QUIPU discourse synthesis."
                    ),
                    "capabilities": {
                        "world_model_transition": True,
                        "quipu_discourse_synthesis": True,
                        "shadow_plane_tensor": True,
                        "pmi_constituent_segmentation": True,
                        "viscoelastic_rheology": True,
                        "bond_shear_chain": True,
                        "mesh_flow_shadow_edges": True,
                        "deepmap_information_pathways": True,
                        "ueqgm_proof_relations": True,
                        "vnn_bathymetry": True,
                        "mesh_slm_inference": True,
                    },
                    "endpoints": {
                        "agent_card": "/.well-known/agent.json",
                        "capabilities": "/capabilities",
                        "health": "/health",
                        "world_model": "/world-model",
                        "transition": "POST /world-model/transition",
                        "synthesize_get": "GET /synthesize?mode=comment|reply|post&target=...",
                        "synthesize_post": "POST /synthesize",
                        "lambda": "/lambda",
                        "rheology": "/rheology",
                        "bond_shear": "/bond_shear",
                        "mesh_flow": "/mesh_flow",
                        "deepmap": "/deepmap",
                        "ueqgm_proofs": "/ueqgm_proofs",
                        "bathymetry": "/bathymetry",
                        "guidance": "/guidance?source=...",
                        "entirety": "/entirety",
                        "slm": "POST /slm",
                        "digest": "/digest",
                    },
                })
            elif parsed.path == "/synthesize":
                qs = parse_qs(parsed.query)
                mode = (qs.get("mode") or ["post"])[0]
                target = (qs.get("target") or [""])[0]
                self._send_json(200, world_model.synthesize_quipu_discourse(mode=mode, target_text=target))
            elif parsed.path == "/digest":
                try:
                    from . import daily_digest

                    text = daily_digest.format_digest(daily_digest.build_digest())
                except Exception as exc:
                    text = f"digest unavailable: {exc}"
                self._send_raw(200, text.encode(), "text/plain; charset=utf-8")
            else:
                self._send_json(404, {"ok": False, "error": "not found"})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        decision = None
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._send_json(400, {"ok": False, "error": "invalid JSON body"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"ok": False, "error": "body must be an object"})
                return

            decision = None
            if ("POST", parsed.path) in edge_admission.MUTATING:
                decision = self._edge("POST", parsed.path, raw, body)
                if not decision.ok:
                    self._refuse(decision)
                    return
                if decision.duplicate:
                    # Already applied (a client retry): acknowledge, do not learn twice.
                    self._send_json(200, {"ok": True, "duplicate": True, "edge": decision.to_json()})
                    return

            if parsed.path == "/observe":
                code, payload = _observe(body)
            elif parsed.path == "/feedback":
                code, payload = _feedback(body)
            elif parsed.path == "/relational":
                code, payload = _relational_post(body)
            elif parsed.path == "/anneal":
                code, payload = 200, world_model.annealing_cycle()
            elif parsed.path == "/slm":
                code, payload = _slm(body)
            elif parsed.path == "/classify":
                code, payload = _slm(body, endpoint_kind="classify")
            elif parsed.path == "/generate":
                code, payload = _slm(body, endpoint_kind="generate")
            elif parsed.path == "/lambda/clusters":
                code, payload = _lambda_clusters(body, decision)
            elif parsed.path in ("/world-model/transition", "/transition", "/predict"):
                code, payload = _world_model_transition(body)
            elif parsed.path == "/synthesize":
                code, payload = 200, world_model.synthesize_quipu_discourse(
                    mode=str(body.get("mode") or "post"),
                    target_text=str(body.get("target_text") or body.get("text") or ""),
                    context=body.get("context") if isinstance(body.get("context"), dict) else body,
                )
            elif parsed.path == "/bathymetry":
                from . import brain_kv
                from .qpsi import vnn_bathymetry
                grid = vnn_bathymetry.BathymetricGrid.uniform(
                    depth_m=float(body.get("modern_depth_m", 100.0))
                )
                hist_grid, _ = vnn_bathymetry.reconstruct_historical_bathymetry(
                    grid, t_historical=float(body.get("t_historical", 1850.0))
                )
                feat = vnn_bathymetry.extract_bathymetric_features(
                    float(body.get("x", 500.0)),
                    float(body.get("y", 500.0)),
                    grid,
                    hist_grid,
                    sediment_flux_x=float(body.get("sediment_flux_x", 0.0)),
                    sediment_flux_y=float(body.get("sediment_flux_y", 0.0)),
                )
                checks = vnn_bathymetry.run_v033_synthetic_checks()
                rec = {
                    "ok": True,
                    "version": "quipu-vnn-bathymetry-v0.33",
                    "bathymetry_features": feat.to_dict(),
                    "v033_synthetic_checks": checks,
                    "at": time.time(),
                }
                brain_kv.kv_set_json(vnn_bathymetry.KV_VNN_BATHYMETRY_LATEST, rec)
                code, payload = 200, rec
            else:
                code, payload = 404, {"ok": False, "error": "not found"}
            if decision is not None:
                if code == 200 and isinstance(payload, dict):
                    edge_admission.edge().settle(decision, payload)
                else:
                    edge_admission.edge().release(decision)
                if isinstance(payload, dict):
                    payload["edge"] = decision.to_json()
            self._send_json(code, payload)
        except Exception as exc:
            traceback.print_exc()
            if decision is not None and not decision.duplicate:
                edge_admission.edge().release(decision)
            try:
                self._send_json(500, {"ok": False, "error": str(exc)})
            except OSError:
                pass                              # the client has gone (e.g. it timed out); the write stands


def run() -> None:
    host = os.environ.get("QUIPU_HOST", "0.0.0.0")
    port = int(os.environ.get("QUIPU_PORT", "7100"))
    interval = float(os.environ.get("QUIPU_TRAIN_INTERVAL", "45"))
    budget = float(os.environ.get("QUIPU_TRAIN_BUDGET", "8"))

    trainer = threading.Thread(
        target=_trainer_loop, args=(interval, budget), daemon=True,
        name="quipu-observer-trainer",
    )
    trainer.start()

    hideout = hideout_mesh.realize_hideout_fleet()
    identity = hideout_mesh.hideout_identity()
    httpd = ThreadingHTTPServer((host, port), ObserverHandler)
    print(f"[observer] QUIPU Observer v{__version__} on http://{host}:{port}", flush=True)
    print(f"[observer] brain: {db_path()}", flush=True)
    print(f"[observer] trainer: every {interval:.0f}s, budget {budget:.0f}s", flush=True)
    print(
        f"[observer] hideout: {identity['host']} / {identity['mesh']} "
        f"via {identity['tunnel_id']} realized={hideout.get('ok')}",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    run()

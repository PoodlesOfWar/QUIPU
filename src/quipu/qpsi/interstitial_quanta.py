"""interstitial_quanta — the interstitial space quantised, its step read from the shadow pathways.

The interstitial space
----------------------
``qpsi.interstitial`` measures the perception–vision–touch arc on the held residual of each
window and records the unmediated chord as a magnitude.  That chord is complex:

    z = (C_pt − C_pv·C_vt) / (1 + |C_pt|)          |z| = the recorded ``interstitial``

so every context (one session's window) is a point in the unit disc.  |z| is how much of
Perceptopoly's coincidence with Bakugo bypasses OCR; arg z is the phase of that bypass.  z is
rebuilt from the record's pair coherences (``re``, ``im``); nothing is measured again.  This module
quantises that disc.

Shadow nodes and pathways
-------------------------
A **shadow node** is one (token, plane, kind) of a fed shadow run (``relational_shear.fed_run`` →
``shadow_tokens``; kind ``held_back`` or ``pulled_in``).  A token's **pathway** is its set of nodes
from one session to the next.  A **transition** is a node that enters or leaves between consecutive
sessions.  A token's transitions are **multi-planar** when its nodes in the two sessions span two
or more of the Essay's planes: the token moved between planes, rather than only entering or leaving
one.  They are **sheared** when the later session has a clamp outlier
(``relational_shear.clamp_outlier``); they are then attributed to that axis, the shear source.

The quantum, as a derivative
----------------------------
Between consecutive contexts the interstitial moves |Δz| while the shadow makes N transitions.
The quantum is the interstitial displacement per transition along the pathway:

    q = max(ε, median over the pairs with N > 0 of |Δz| / N)

It is counted on the multi-planar sheared transitions when at least ``min_pairs`` pairs have them
(basis ``shear``).  Otherwise it is counted on all transitions (basis ``shadow``).  With neither,
q = ε (basis ``floor``).  ε = 1/√n, where n is the fewest rows in any measured window: a coherence
over n rows has a standard error of about 1/√n, so the window cannot resolve a smaller step.  The
median keeps one loud session from setting the step.

The lattice
-----------
The disc is quantised on the hexagonal lattice q·(a + b·e^{iπ/3}).  It is the densest packing of the
plane and the best quantiser in two dimensions: it has the lowest mean squared error per cell
(Conway & Sloane, *Sphere Packings, Lattices and Groups*, ch. 2).  A context's cell is the nearest
lattice point.  Its **level** is the cell's hex distance from the origin; level 0 is within one
quantum of fully mediated.

Context relationship
--------------------
Two contexts relate by the hex distance between their cells: 0 is coincident, 1 is adjacent, and d
means separated by d quanta.  Consecutive contexts form **hops**, and each hop carries the
transitions behind it.  Per shear axis, the record says how many quanta of interstitial movement
went with that axis's transitions.  The occupancy entropy (in bits) says how spread the contexts
are over the quantised space.

Recorded, not routed
--------------------
As with ``qpsi.interstitial`` and ``relational_shear``, only people and the CLI read these numbers.
When the caller persists, the module writes one brain_kv key, ``entirety:interstitial_quanta:latest``.
It never writes the mesh, the embedding, the axis cells or an edge.  Feeding the quantum into what
the predictor learns would be a realisation, and needs the grant.  Stdlib only.
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from statistics import median
from typing import Any, Iterable, Mapping, Optional, Sequence

KV_LATEST = "entirety:interstitial_quanta:latest"
OMEGA = complex(0.5, math.sqrt(3.0) / 2.0)          # e^{iπ/3}: the lattice's second basis vector
MIN_PAIRS = 3                                       # pairs needed before the shadow sets the step
MAX_CONTEXTS = 256
MAX_RELATIONS = 200
MAX_TOKENS_PER_HOP = 20
LATTICE = "hexagonal (A2): q·(a + b·e^{iπ/3})"
LINEAGE = ("interstitial z from qpsi.interstitial (the arc's unmediated chord); shadow nodes from "
           "shadow_tokens via relational_shear.fed_run; shear source from relational_shear.clamp_outlier")

Cell = tuple[int, int]


# ---------------------------------------------------------------------------
# The interstitial point of one context
# ---------------------------------------------------------------------------

def _measure(arc: Any) -> Mapping:
    """Accept an arc record (``qpsi.interstitial.record``) or its ``measure`` (``ArcMeasure.to_json()``)."""
    if isinstance(arc, Mapping) and isinstance(arc.get("measure"), Mapping):
        return arc["measure"]
    return arc if isinstance(arc, Mapping) else {}


def residual(arc: Any) -> Optional[complex]:
    """z = (C_pt − C_pv·C_vt)/(1 + |C_pt|), or None when the window was not measured."""
    m = _measure(arc)
    if not m.get("measured"):
        return None
    pairs = m.get("pairs") or {}
    try:
        c = {k: complex(float(pairs[k]["re"]), float(pairs[k]["im"])) for k in ("pv", "vt", "pt")}
    except (KeyError, TypeError, ValueError):
        return None
    z = (c["pt"] - c["pv"] * c["vt"]) / (1.0 + abs(c["pt"]))
    return z if math.isfinite(z.real) and math.isfinite(z.imag) else None


# ---------------------------------------------------------------------------
# The hexagonal lattice
# ---------------------------------------------------------------------------

def lattice_cell(z: complex, q: float) -> Cell:
    """The nearest point of q·(a + b·e^{iπ/3}) to z, as (a, b).  Cube rounding: round the three
    cube coordinates and repair the one that moved most, which lands in the Voronoi cell
    (hexagon) that contains z."""
    b = (z.imag / q) / OMEGA.imag
    a = z.real / q - b * OMEGA.real
    c = -a - b
    ra, rb, rc = round(a), round(b), round(c)
    da, db, dc = abs(ra - a), abs(rb - b), abs(rc - c)
    if da > db and da > dc:
        ra = -rb - rc
    elif db > dc:
        rb = -ra - rc
    return int(ra), int(rb)


def cell_point(cell: Cell, q: float) -> complex:
    return q * (cell[0] + cell[1] * OMEGA)


def hex_distance(c1: Cell, c2: Cell = (0, 0)) -> int:
    """Lattice steps between two cells (the hexagonal metric)."""
    da, db = c1[0] - c2[0], c1[1] - c2[1]
    return (abs(da) + abs(db) + abs(da + db)) // 2


# ---------------------------------------------------------------------------
# Shadow nodes and their transitions
# ---------------------------------------------------------------------------

def nodes(run: Any) -> dict[str, set[tuple[str, str]]]:
    """token → {(plane, kind)} from a fed shadow run's ``shadow_tokens``.  Planes are the Essay's
    movement labels as ``shadow_tokens`` reports them ("I" … "VI"), kept as strings."""
    out: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for t in (run.get("shadow_tokens") if isinstance(run, Mapping) else None) or []:
        if not isinstance(t, Mapping) or t.get("token") is None or t.get("plane") is None:
            continue
        out[str(t["token"])].add((str(t["plane"]), str(t.get("kind") or "")))
    return out


def transitions(prev: Any, cur: Any) -> dict:
    """The node transitions from one fed shadow run to the next.  ``sheared`` counts the multi-planar
    ones when the later run has a clamp outlier, and ``axis`` names it."""
    a, b = nodes(prev), nodes(cur)
    outlier = (cur.get("outlier") if isinstance(cur, Mapping) else None) or {}
    axis = outlier.get("axis") if isinstance(outlier, Mapping) else None
    total = multi = 0
    moved_tokens = []
    for tok in sorted(set(a) | set(b)):
        before, after = a.get(tok, set()), b.get(tok, set())
        moved = len(before ^ after)
        if not moved:
            continue
        planes = sorted({p for p, _ in before | after})
        mp = len(planes) >= 2
        total += moved
        multi += moved if mp else 0
        moved_tokens.append({"token": tok, "nodes": moved, "planes": planes, "multi_planar": mp})
    moved_tokens.sort(key=lambda r: (not r["multi_planar"], -r["nodes"], r["token"]))
    return {"transitions": total, "multi_planar": multi, "sheared": multi if axis else 0,
            "axis": axis, "tokens": moved_tokens[:MAX_TOKENS_PER_HOP]}


# ---------------------------------------------------------------------------
# Quantisation
# ---------------------------------------------------------------------------

def _r(x: float) -> float:
    return round(float(x), 6)


def quantise(contexts: Iterable[Mapping], *, min_pairs: int = MIN_PAIRS) -> dict:
    """Quantise the interstitial space over contexts in session order.  Each context is
    ``{"session", "arc", "shadow"}``: an arc record or measure, and the fed shadow run of the same
    session.  Unmeasured windows are skipped and listed."""
    ctx: list[dict] = []
    skipped: list[dict] = []
    for i, c in enumerate(list(contexts)[-MAX_CONTEXTS:]):
        if not isinstance(c, Mapping):
            continue
        sid = str(c.get("session") or c.get("instance") or i)
        z = residual(c.get("arc"))
        if z is None:
            skipped.append({"session": sid, "reason": "arc not measured"})
            continue
        rows = int(_measure(c.get("arc")).get("rows") or 0)
        ctx.append({"session": sid, "z": z, "rows": rows, "shadow": c.get("shadow") or {}})
    if not ctx:
        return {"ok": False, "reason": "no measured context", "skipped": skipped}

    fewest = min(c["rows"] for c in ctx)
    eps = 1.0 / math.sqrt(fewest) if fewest > 0 else 1.0

    hops = []
    for prev, cur in zip(ctx, ctx[1:]):
        hops.append({"from": prev["session"], "to": cur["session"], "dz": abs(cur["z"] - prev["z"]),
                     **transitions(prev["shadow"], cur["shadow"])})

    def ratios(key: str) -> list[float]:
        return [h["dz"] / h[key] for h in hops if h[key] > 0]

    sheared, shadow = ratios("sheared"), ratios("transitions")
    if len(sheared) >= min_pairs:
        basis, used = "shear", sheared
    elif len(shadow) >= min_pairs:
        basis, used = "shadow", shadow
    else:
        basis, used = "floor", []
    derivative = median(used) if used else 0.0
    q = max(eps, derivative)

    for c in ctx:
        c["cell"] = lattice_cell(c["z"], q)
    for h, (prev, cur) in zip(hops, zip(ctx, ctx[1:])):
        h["distance"] = hex_distance(prev["cell"], cur["cell"])

    by_axis: dict[str, dict] = {}
    for h in hops:
        if h["sheared"]:
            r = by_axis.setdefault(h["axis"], {"hops": 0, "transitions": 0, "quanta": 0})
            r["hops"] += 1
            r["transitions"] += h["sheared"]
            r["quanta"] += h["distance"]
    for r in by_axis.values():
        r["quanta_per_transition"] = _r(r["quanta"] / r["transitions"])

    occupancy: dict[Cell, list[str]] = defaultdict(list)
    for c in ctx:
        occupancy[c["cell"]].append(c["session"])
    n = len(ctx)
    entropy = -sum(len(v) / n * math.log2(len(v) / n) for v in occupancy.values())

    relations = []
    for i in range(n):
        for j in range(i + 1, n):
            d = hex_distance(ctx[i]["cell"], ctx[j]["cell"])
            if d <= 1:
                relations.append({"a": ctx[i]["session"], "b": ctx[j]["session"], "distance": d,
                                  "relation": "coincident" if d == 0 else "adjacent"})

    levels = Counter(hex_distance(c["cell"]) for c in ctx)
    return {
        "ok": True, "contexts": n, "skipped": skipped,
        "quantum": {"q": _r(q), "basis": basis, "derivative": _r(derivative), "epsilon": _r(eps),
                    "floored": derivative < eps, "pairs": len(used), "min_pairs": min_pairs,
                    # rows a window needs before one transition's step clears the coherence floor
                    "rows_to_resolve": math.ceil(1.0 / derivative ** 2) if 0.0 < derivative < eps else None},
        "lattice": LATTICE,
        "cells": [{"session": c["session"], "re": _r(c["z"].real), "im": _r(c["z"].imag),
                   "interstitial": _r(abs(c["z"])), "cell": list(c["cell"]), "level": hex_distance(c["cell"]),
                   "error": _r(abs(c["z"] - cell_point(c["cell"], q)))} for c in ctx],
        "hops": [{**h, "dz": _r(h["dz"])} for h in hops],
        "by_axis": by_axis,
        "levels": {str(k): v for k, v in sorted(levels.items())},
        "occupancy_entropy_bits": _r(entropy),
        "relations": relations[:MAX_RELATIONS], "relations_total": len(relations),
        "lineage": LINEAGE,
    }


# ---------------------------------------------------------------------------
# Joining what QUIPU records, and the record
# ---------------------------------------------------------------------------

def contexts_from(arcs: Iterable[Mapping], runs: Sequence[Mapping]) -> list[dict]:
    """Join arc records (keyed by ``instance``) with fed shadow runs (keyed by ``session``) in the
    runs' order.  A run without an arc record, or an arc record without a run, is left out."""
    by_id = {str(a["instance"]): a for a in arcs if isinstance(a, Mapping) and a.get("instance") is not None}
    return [{"session": str(r.get("session")), "arc": by_id[str(r.get("session"))], "shadow": r}
            for r in runs if isinstance(r, Mapping) and str(r.get("session")) in by_id]


def load_arcs(sessions: Iterable[str]) -> list[dict]:
    """The persisted arc records (``entirety:interstitial_arc:<instance>``) for these sessions."""
    from .. import brain_kv
    from .interstitial import KV_PREFIX
    out = []
    for s in sessions:
        rec = brain_kv.kv_get_json(KV_PREFIX + str(s))
        if isinstance(rec, Mapping):
            out.append(rec)
    return out


def record(contexts: Iterable[Mapping], *, now: Optional[float] = None, persist: bool = True,
           min_pairs: int = MIN_PAIRS) -> dict:
    """Quantise, stamp and (when ``persist``) keep the result at ``entirety:interstitial_quanta:latest``."""
    out = quantise(contexts, min_pairs=min_pairs)
    out["at"] = time.time() if now is None else float(now)
    if persist:
        try:
            from .. import brain_kv
            brain_kv.kv_set_json(KV_LATEST, out)
            out["persisted"] = True
        except Exception:
            out["persisted"] = False
    return out


def latest() -> dict:
    from .. import brain_kv
    got = brain_kv.kv_get_json(KV_LATEST, {})
    return got if isinstance(got, dict) else {}


__all__ = ["KV_LATEST", "OMEGA", "LATTICE", "residual", "lattice_cell", "cell_point", "hex_distance", "nodes",
           "transitions", "quantise", "contexts_from", "load_arcs", "record", "latest"]

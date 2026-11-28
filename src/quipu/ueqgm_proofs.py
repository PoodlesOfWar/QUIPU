"""ueqgm_proofs — the 2026 proofs and claims as UEQGM information-theory relations.

Each result is placed on the spectrum it speaks to and turned into a relation
measured in bits, so that UEQGM can say how much information that spectrum
leaves, needs or saves at QUIPU's own scales.

Status is carried with every relation and decides whether it is *counted*:
only results whose proofs are formally certified count (as the source chart
does: hollow marks are "claimed, not yet verified (not counted)").  Every
relation is still computed and published, with its status, so a claim can be
watched and promoted later without code changes — by editing ``STATUS`` here
when the record changes.

Arithmetic spectrum
-------------------
* **Riemann Hypothesis** (Alpöge, Lean library released 2026-11-20; statement
  and proof certified by the Lean FRO / Mathlib Initiative 2026-11-21; reports
  differ on whether the certified scope is RH itself or GRH for Dirichlet
  L-functions; no human-readable proof yet).  Relation: under RH,
  |π(x) − li(x)| < √x·ln x / (8π) for x ≥ 2657 (Schoenfeld 1976).  The bits
  needed to correct li(x) to the true prime count are at most
  log₂(√x·ln x / 8π): about half the bits of x.  :func:`prime_residual_bits`.
* **GRH for Dirichlet L-functions** (certified the same day).  Relation:
  ψ(x; q, a) = x/φ(q) + O(√x·log²(qx)) uniformly in the reduced classes a mod q:
  primes spread evenly over residue classes, and the residual per class is
  again about half the bits.  The O-constant is taken as 1 (a declared choice).
  :func:`progression_residual_bits`.

Fluid spectrum
--------------
* **Navier–Stokes finite-time blowup** — with smooth forcing (OpenAI,
  2026-09-08; posted, not independently confirmed) and unforced
  (Buckmaster & Alpöge, 2026-11-20; claimed).  Relation: the bits needed to
  resolve a flow down to the Kolmogorov scale η = (ν³/ε)^{1/4}, ε = 2νΩ, are
  d·log₂(L/η) and grow without bound as the enstrophy Ω does.  If blowup holds,
  no a-priori bound on these bits exists for the continuum equations; QUIPU's
  discrete solver is bounded by its grid, log₂ N per axis.  The Beale–Kato–
  Majda criterion (1984, proved) is the classical blowup test.
  :func:`kolmogorov_resolution_bits`.

Complexity spectrum
-------------------
* **ω = 9/4** — upper bound ω ≤ 9/4 posted 2026-10-02 and reproved; exact value
  claimed 2026-11-25 with the lower bound pending.  Relation: dense operations
  on an n-node graph cost n^ω, i.e. ω·log₂ n bits of work; against the
  established ω < 2.371339 (Alman, Duan, Vassilevska Williams, Xu, Xu & Zhou,
  2024) the saving is (2.371339 − 9/4)·log₂ n bits.  :func:`matmul_work_bits`.
* **ETH refuted** (OpenAI, 2026-10-26; claimed, under review by Impagliazzo,
  Paturi, Williams).  Relation: brute-force search over n binary choices costs
  n bits of work; ETH says 3-SAT needs at least δ·n of them for some δ > 0;
  a refutation means o(n).  :func:`search_bits`.
* **VP ≠ VNP** (2026-11-23, Anthropic and OpenAI; claimed, with Lean code; no
  expert verdict yet).  Relation: the determinant is in VP (≈ n^ω operations)
  while the permanent is VNP-complete (Ryser ≈ n·2ⁿ); the separation says no
  polynomial-size circuit closes the gap.  This is the algebraic shadow of
  QUIPU's magic: free-fermion/determinant states and stabilizer states are
  classically easy, permanent-like (bosonic) and magic states are not.
  :func:`permanent_determinant_bits`.

Pure functions, standard library only.  Nothing here changes learning.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional

LEAN_CERTIFIED = "lean_certified"
POSTED = "posted_unconfirmed"
CLAIMED = "claimed"
COUNTED_STATUSES = frozenset({LEAN_CERTIFIED})

OMEGA_ESTABLISHED: float = 2.371339
OMEGA_CLAIMED: float = 9.0 / 4.0
SCHOENFELD_X0: float = 2657.0
EULER_GAMMA: float = 0.5772156649015329

RESULTS: dict[str, dict[str, Any]] = {
    "riemann_hypothesis": {
        "date": "2026-11-21", "spectrum": "arithmetic", "status": LEAN_CERTIFIED,
        "result": "Riemann Hypothesis (Lean-certified; scope reported as RH or GRH over Dirichlet L-functions)",
        "relation": "prime_residual_bits",
    },
    "grh_dirichlet": {
        "date": "2026-11-21", "spectrum": "arithmetic", "status": LEAN_CERTIFIED,
        "result": "GRH for Dirichlet L-functions (Lean-certified)",
        "relation": "progression_residual_bits",
    },
    "navier_stokes_forced": {
        "date": "2026-09-08", "spectrum": "fluid", "status": POSTED,
        "result": "Finite-time blowup for 3D Navier-Stokes with smooth forcing",
        "relation": "kolmogorov_resolution_bits",
    },
    "navier_stokes_unforced": {
        "date": "2026-11-20", "spectrum": "fluid", "status": CLAIMED,
        "result": "Finite-time blowup for unforced 3D Navier-Stokes",
        "relation": "kolmogorov_resolution_bits",
    },
    "eth_refutation": {
        "date": "2026-10-26", "spectrum": "complexity", "status": CLAIMED,
        "result": "The Exponential Time Hypothesis is false",
        "relation": "search_bits",
    },
    "vp_neq_vnp": {
        "date": "2026-11-23", "spectrum": "complexity", "status": CLAIMED,
        "result": "VP != VNP over every field",
        "relation": "permanent_determinant_bits",
    },
    "omega_nine_fourths": {
        "date": "2026-11-24", "spectrum": "complexity", "status": CLAIMED,
        "result": "omega = 9/4 (upper bound reproved; lower bound pending)",
        "relation": "matmul_work_bits",
    },
}


def counted(result_id: str) -> bool:
    return RESULTS[result_id]["status"] in COUNTED_STATUSES


# ---------------------------------------------------------------- arithmetic

def logarithmic_integral(x: float) -> float:
    """li(x) = Ei(ln x) by the Ramanujan-free power series γ + ln ln x + Σ (ln x)^k/(k·k!)."""
    x = float(x)
    if not (math.isfinite(x) and x > 1.0):
        raise ValueError("x must be finite and > 1")
    t = math.log(x)
    total, term, k = 0.0, 1.0, 0
    while True:
        k += 1
        term *= t / k
        add = term / k
        total += add
        if add < 1e-17 * abs(total) or k > 4000:
            break
    return EULER_GAMMA + math.log(t) + total


def prime_residual_bits(x: float) -> dict[str, float]:
    """Under RH: bits needed to correct li(x) to π(x), at most log₂(√x·ln x / 8π) (x ≥ 2657)."""
    x = float(x)
    if not (math.isfinite(x) and x >= SCHOENFELD_X0):
        raise ValueError("x must be finite and >= 2657 (Schoenfeld's range)")
    li = logarithmic_integral(x)
    bound = math.sqrt(x) * math.log(x) / (8.0 * math.pi)
    bits = math.log2(bound)
    return {"x": x, "li": li, "error_bound": bound, "residual_bits": bits,
            "count_bits": math.log2(li), "residual_share": bits / math.log2(li)}


def progression_residual_bits(x: float, q: int) -> dict[str, float]:
    """Under GRH: per-class residual bits log₂(√x·log²(qx)) against the class's log₂(x/φ(q))."""
    x, q = float(x), int(q)
    if not (math.isfinite(x) and x > 1.0) or q < 1:
        raise ValueError("x must be > 1 and q >= 1")
    phi_q = euler_phi(q)
    main = x / phi_q
    bound = math.sqrt(x) * math.log(q * x) ** 2
    bits = math.log2(bound)
    return {"x": x, "q": q, "phi_q": phi_q, "class_mass": main, "error_bound": bound,
            "residual_bits": bits, "class_bits": math.log2(main),
            "residual_share": bits / math.log2(main) if main > 1.0 else 1.0}


def euler_phi(q: int) -> int:
    n, out, p = int(q), int(q), 2
    if n < 1:
        raise ValueError("q must be >= 1")
    while p * p <= n:
        if n % p == 0:
            while n % p == 0:
                n //= p
            out -= out // p
        p += 1
    if n > 1:
        out -= out // n
    return out


# ---------------------------------------------------------------- fluid

def kolmogorov_resolution_bits(nu: float, enstrophy: float, *, length: float = 1.0, dims: int = 2,
                               grid: Optional[int] = None) -> dict[str, float]:
    """d·log₂(L/η) with η = (ν³/ε)^{1/4}, ε = 2νΩ; and the grid's log₂ N per axis if given."""
    nu, om, L, d = float(nu), float(enstrophy), float(length), int(dims)
    if not (math.isfinite(nu) and nu > 0.0 and math.isfinite(L) and L > 0.0 and d >= 1):
        raise ValueError("nu and length must be finite and > 0, dims >= 1")
    if not math.isfinite(om) or om < 0.0:
        raise ValueError("enstrophy must be finite and >= 0")
    eps = 2.0 * nu * om
    if eps <= 0.0:
        out = {"dissipation": 0.0, "kolmogorov_scale": math.inf, "needed_bits": 0.0}
    else:
        eta = (nu ** 3 / eps) ** 0.25
        out = {"dissipation": eps, "kolmogorov_scale": eta, "needed_bits": max(0.0, d * math.log2(L / eta))}
    if grid is not None:
        avail = d * math.log2(max(1, int(grid)))
        out["grid_bits"] = avail
        out["deficit_bits"] = max(0.0, out["needed_bits"] - avail)
        out["resolved"] = out["needed_bits"] <= avail
    return out


# ---------------------------------------------------------------- complexity

def matmul_work_bits(n: int, omega: float = OMEGA_CLAIMED) -> dict[str, float]:
    """ω·log₂ n bits of work for an n×n product, and the saving against the established ω."""
    n, w = int(n), float(omega)
    if n < 1 or not (math.isfinite(w) and 2.0 <= w <= 3.0):
        raise ValueError("n must be >= 1 and 2 <= omega <= 3")
    lg = math.log2(n) if n > 1 else 0.0
    return {"n": n, "omega": w, "work_bits": w * lg, "established_bits": OMEGA_ESTABLISHED * lg,
            "saving_bits": (OMEGA_ESTABLISHED - w) * lg}


def search_bits(n: int) -> dict[str, Any]:
    """Brute force over n binary choices: n bits of work.  ETH: Ω(n) needed for 3-SAT; refuted: o(n)."""
    n = int(n)
    if n < 0:
        raise ValueError("n must be >= 0")
    return {"n": n, "brute_force_bits": float(n),
            "eth": "3-SAT needs at least delta*n bits for some delta > 0",
            "if_refuted": "3-SAT in o(n) bits: subexponential"}


def permanent_determinant_bits(n: int, omega: float = OMEGA_ESTABLISHED) -> dict[str, float]:
    """Determinant ≈ n^ω operations (VP); permanent by Ryser ≈ n·2ⁿ (VNP-complete); the gap in bits."""
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1")
    det = float(omega) * math.log2(n) if n > 1 else 0.0
    perm = n + math.log2(n)
    return {"n": n, "determinant_bits": det, "permanent_bits": perm, "gap_bits": perm - det}


# ---------------------------------------------------------------- publication

KV_PREFIX: str = "entirety:ueqgm_proofs:"
KV_LATEST: str = KV_PREFIX + "latest"


def _kv_get(cn, key: str, default: Any = None) -> Any:
    import json
    import sqlite3
    try:
        row = cn.execute("SELECT value FROM brain_kv WHERE key=?", (key,)).fetchone()
    except sqlite3.OperationalError:
        return default
    try:
        return json.loads(row[0]) if row else default
    except (TypeError, ValueError):
        return default


def _kv_set(cn, key: str, value: Any) -> None:
    import json
    import time
    if not key.startswith(KV_PREFIX):
        raise PermissionError(f"ueqgm_proofs writes only {KV_PREFIX}* keys, not {key!r}")
    cn.execute("CREATE TABLE IF NOT EXISTS brain_kv(key TEXT PRIMARY KEY, value TEXT, updated_at TEXT)")
    cn.execute("INSERT OR REPLACE INTO brain_kv(key, value, updated_at) VALUES(?,?,?)",
               (key, json.dumps(value, default=str), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))


def live_readings(cn) -> dict[str, Any]:
    """QUIPU's own scales: vocabulary size, VNN graph, its physical field, the proposed shadow edges."""
    import sqlite3
    try:
        vocab = int(cn.execute("SELECT COUNT(*) FROM mesh_slm_vocab").fetchone()[0])
    except sqlite3.OperationalError:
        vocab = 0
    vnn = _kv_get(cn, "entirety:vnn:latest", {}) or {}
    props = _kv_get(cn, "entirety:mesh_flow:proposals", {}) or {}
    return {
        "vocab": vocab, "planes": 7,
        "nodes": int((vnn.get("semantic") or {}).get("n_nodes") or 0),
        "enstrophy": float((vnn.get("physical") or {}).get("enstrophy") or 0.0),
        "nu": float(vnn.get("effective_nu_phys") or 0.03),
        "grid": 8,
        "candidates": len(props.get("edges") or []),
    }


def publish(cn, *, now: Optional[float] = None) -> dict[str, Any]:
    """Evaluate every relation on the live readings and store it at ``entirety:ueqgm_proofs:latest``."""
    import time
    readings = live_readings(cn)
    rec = {"at": time.time() if now is None else float(now), "readings": readings, **evaluate(readings)}
    _kv_set(cn, KV_LATEST, rec)
    return rec


# ---------------------------------------------------------------- UEQGM map and evaluation

MATH_MAP_ENTRIES: dict[str, dict[str, str]] = {
    "prime_residual_bits": {
        "formula": "bits ≤ log2(√x·ln x / 8π)  (|π(x) − li(x)| < √x ln x / 8π, x ≥ 2657, Schoenfeld 1976)",
        "range": "≈ ½·log2 x: the share of the prime count RH leaves unexplained tends to ½",
        "note": "Arithmetic spectrum. Riemann Hypothesis: Lean-certified 2026-11-21 (Alpöge; Lean FRO / "
                "Mathlib); scope reported as RH or GRH over Dirichlet L-functions; COUNTED",
    },
    "progression_residual_bits": {
        "formula": "bits ≤ log2(√x·log²(qx))  vs  log2(x/φ(q)) per reduced class a mod q",
        "range": "per-class residual ≈ ½·log2 x; O-constant taken as 1 (declared)",
        "note": "Arithmetic spectrum. GRH for Dirichlet L-functions: Lean-certified 2026-11-21; COUNTED",
    },
    "kolmogorov_resolution_bits": {
        "formula": "d·log2(L/η),  η = (ν³/ε)^{1/4},  ε = 2νΩ;  grid bits d·log2 N",
        "range": "[0, ∞) — unbounded as Ω → ∞",
        "note": "Fluid spectrum. Navier-Stokes blowup: forced (2026-09-08, posted, unconfirmed) and "
                "unforced (2026-11-20, claimed); NOT COUNTED. Beale-Kato-Majda (1984) is the proved criterion",
    },
    "matmul_work_bits": {
        "formula": "ω·log2 n;  saving (2.371339 − ω)·log2 n",
        "range": "ω ∈ [2, 3]",
        "note": "Complexity spectrum. ω ≤ 9/4 posted 2026-10-02 and reproved; ω = 9/4 claimed 2026-11-25, "
                "lower bound pending; NOT COUNTED. Established: ω < 2.371339 (Alman et al. 2024)",
    },
    "search_bits": {
        "formula": "brute force n bits; ETH: Ω(n) for 3-SAT; refuted: o(n)",
        "range": "[0, n]",
        "note": "Complexity spectrum. ETH refutation claimed 2026-10-26, under expert review; NOT COUNTED",
    },
    "permanent_determinant_bits": {
        "formula": "det ≈ ω·log2 n bits (VP);  perm ≈ n + log2 n bits (Ryser, VNP-complete)",
        "range": "gap grows ≈ linearly in n",
        "note": "Complexity spectrum. VP ≠ VNP claimed 2026-11-23 with Lean code, no expert verdict; "
                "NOT COUNTED. Algebraic shadow of magic: determinant/stabilizer easy, permanent/magic hard",
    },
}


def evaluate(readings: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate every relation at QUIPU's own scales.

    ``readings`` (all optional): ``vocab`` (MESH vocabulary size, the arithmetic scale x),
    ``planes`` (7, the residue modulus q), ``nodes`` (VNN graph size n), ``enstrophy``,
    ``nu``, ``grid`` (physical field), ``candidates`` (proposed shadow edges, the search size).
    """
    vocab = max(int(readings.get("vocab") or 4096), int(SCHOENFELD_X0))
    q = int(readings.get("planes") or 7)
    nodes = max(1, int(readings.get("nodes") or 1))
    out: dict[str, Any] = {}
    rel = {
        "riemann_hypothesis": lambda: prime_residual_bits(vocab),
        "grh_dirichlet": lambda: progression_residual_bits(vocab, q),
        "navier_stokes_forced": lambda: kolmogorov_resolution_bits(
            float(readings.get("nu") or 0.03), float(readings.get("enstrophy") or 0.0),
            grid=int(readings.get("grid") or 8)),
        "omega_nine_fourths": lambda: matmul_work_bits(nodes),
        "eth_refutation": lambda: search_bits(int(readings.get("candidates") or 0)),
        "vp_neq_vnp": lambda: permanent_determinant_bits(q),
    }
    rel["navier_stokes_unforced"] = rel["navier_stokes_forced"]
    counted_bits = 0.0
    for rid, meta in RESULTS.items():
        try:
            value = rel[rid]()
            err = None
        except (ValueError, OverflowError) as exc:
            value, err = None, str(exc)
        is_counted = counted(rid)
        if is_counted and value and "residual_bits" in value:
            counted_bits += value["residual_bits"]
        informative = None
        if value and "residual_share" in value:
            informative = value["residual_share"] < 1.0      # the bound is smaller than what it bounds
        elif value and "deficit_bits" in value:
            informative = True
        elif value:
            informative = True
        out[rid] = {**meta, "counted": is_counted, "informative": informative, "value": value,
                    **({"error": err} if err else {})}
    return {"relations": out, "counted": sorted(r for r in RESULTS if counted(r)),
            "not_counted": sorted(r for r in RESULTS if not counted(r)),
            "counted_residual_bits": counted_bits, "scales": {"vocab": vocab, "planes": q, "nodes": nodes}}


__all__ = ["RESULTS", "LEAN_CERTIFIED", "POSTED", "CLAIMED", "COUNTED_STATUSES", "OMEGA_ESTABLISHED",
           "OMEGA_CLAIMED", "counted", "logarithmic_integral", "prime_residual_bits", "euler_phi",
           "progression_residual_bits", "kolmogorov_resolution_bits", "matmul_work_bits", "search_bits",
           "permanent_determinant_bits", "MATH_MAP_ENTRIES", "evaluate", "KV_PREFIX", "KV_LATEST",
           "live_readings", "publish"]

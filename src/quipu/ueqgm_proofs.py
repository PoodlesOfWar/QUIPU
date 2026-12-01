"""ueqgm_proofs — the 2026 proofs and claims, kept where they carry information.

v0.84.0 turned seven 2026 results into UEQGM relations evaluated every step.
v0.85.0 keeps only the two that carry information:

* :func:`kolmogorov_resolution_bits` — the bits needed to resolve a flow down to
  the Kolmogorov scale η = (ν³/ε)^{1/4}, ε = 2νΩ, are d·log₂(L/η), against the
  grid's d·log₂ N.  This is classical (Kolmogorov 1941) and reads a live
  quantity: the mesh flow reports it each step for the VNN's physical field
  (``mesh_flow`` summary ``resolution``).  The 2026 Navier–Stokes blowup
  claims (forced: posted 2026-09-08; unforced: claimed 2026-11-20) say the
  continuum equations have no a-priori bound on these bits; the discrete
  solver is bounded by its grid either way.
* :func:`prime_residual_bits` — under the Riemann Hypothesis (Lean-certified
  2026-11-21; scope reported as RH or GRH for Dirichlet L-functions),
  |π(x) − li(x)| < √x·ln x / (8π) for x ≥ 2657 (Schoenfeld 1976), so the bits
  needed to correct li(x) to π(x) are at most log₂(√x·ln x / 8π) ≈ ½·log₂ x.
  Correct mathematics, kept as a UEQGM relation, but not published each step:
  it depends only on x.

Removed as superfluous: the GRH progression bound (vacuous below ~4·10⁶
tokens, constant not proved), the ω / ETH / VP ≠ VNP relations (QUIPU does no
dense matrix products; the ETH relation returned n; the VP ≠ VNP one was a
constant at n = 7), the per-step publication and the summed "counted" bits
(two different bounds added together).  The statuses of all seven results are
kept in ``RESULTS`` and in ``docs/UEQGM_PROOFS_2026.md``.

Pure functions, standard library only.
"""
from __future__ import annotations

import math
from typing import Any, Optional

LEAN_CERTIFIED = "lean_certified"
POSTED = "posted_unconfirmed"
CLAIMED = "claimed"

SCHOENFELD_X0: float = 2657.0
EULER_GAMMA: float = 0.5772156649015329

RESULTS: dict[str, dict[str, Any]] = {
    "riemann_hypothesis": {"date": "2026-11-21", "spectrum": "arithmetic", "status": LEAN_CERTIFIED,
                           "relation": "prime_residual_bits"},
    "grh_dirichlet": {"date": "2026-11-21", "spectrum": "arithmetic", "status": LEAN_CERTIFIED,
                      "relation": None},
    "navier_stokes_forced": {"date": "2026-09-08", "spectrum": "fluid", "status": POSTED,
                             "relation": "kolmogorov_resolution_bits"},
    "navier_stokes_unforced": {"date": "2026-11-20", "spectrum": "fluid", "status": CLAIMED,
                               "relation": "kolmogorov_resolution_bits"},
    "eth_refutation": {"date": "2026-10-26", "spectrum": "complexity", "status": CLAIMED, "relation": None},
    "vp_neq_vnp": {"date": "2026-11-23", "spectrum": "complexity", "status": CLAIMED, "relation": None},
    "omega_nine_fourths": {"date": "2026-11-24", "spectrum": "complexity", "status": CLAIMED, "relation": None},
}


def logarithmic_integral(x: float) -> float:
    """li(x) = Ei(ln x) = γ + ln ln x + Σ (ln x)^k / (k·k!)."""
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


def kolmogorov_resolution_bits(nu: float, enstrophy: float, *, length: float = 1.0, dims: int = 2,
                               grid: Optional[int] = None) -> dict[str, Any]:
    """d·log₂(L/η) with η = (ν³/ε)^{1/4}, ε = 2νΩ; against the grid's d·log₂ N when given."""
    nu, om, L, d = float(nu), float(enstrophy), float(length), int(dims)
    if not (math.isfinite(nu) and nu > 0.0 and math.isfinite(L) and L > 0.0 and d >= 1):
        raise ValueError("nu and length must be finite and > 0, dims >= 1")
    if not math.isfinite(om) or om < 0.0:
        raise ValueError("enstrophy must be finite and >= 0")
    eps = 2.0 * nu * om
    if eps <= 0.0:
        out: dict[str, Any] = {"dissipation": 0.0, "kolmogorov_scale": math.inf, "needed_bits": 0.0}
    else:
        eta = (nu ** 3 / eps) ** 0.25
        out = {"dissipation": eps, "kolmogorov_scale": eta, "needed_bits": max(0.0, d * math.log2(L / eta))}
    if grid is not None:
        avail = d * math.log2(max(1, int(grid)))
        out["grid_bits"] = avail
        out["deficit_bits"] = max(0.0, out["needed_bits"] - avail)
        out["resolved"] = out["needed_bits"] <= avail
    return out


MATH_MAP_ENTRIES: dict[str, dict[str, str]] = {
    "prime_residual_bits": {
        "formula": "bits ≤ log2(√x·ln x / 8π)  (|π(x) − li(x)| < √x ln x / 8π, x ≥ 2657, Schoenfeld 1976)",
        "range": "≈ ½·log2 x: the share of the prime count RH leaves unexplained tends to ½",
        "note": "Arithmetic spectrum. Riemann Hypothesis: Lean-certified 2026-11-21 (Alpöge; Lean FRO / "
                "Mathlib); scope reported as RH or GRH over Dirichlet L-functions. Not published per step",
    },
    "kolmogorov_resolution_bits": {
        "formula": "d·log2(L/η),  η = (ν³/ε)^{1/4},  ε = 2νΩ;  grid bits d·log2 N",
        "range": "[0, ∞) — unbounded as Ω → ∞",
        "note": "Fluid spectrum (Kolmogorov 1941). Live in the mesh flow's resolution reading for the VNN "
                "physical field. Navier-Stokes blowup: forced posted 2026-09-08, unforced claimed 2026-11-20",
    },
}


__all__ = ["RESULTS", "LEAN_CERTIFIED", "POSTED", "CLAIMED", "logarithmic_integral", "prime_residual_bits",
           "kolmogorov_resolution_bits", "MATH_MAP_ENTRIES"]

# The 2026 proofs and claims in UEQGM

**Module:** `src/quipu/ueqgm_proofs.py`

v0.84.0 turned the seven 2026 results from the chart "Math problems solved since 2000" (as of 2026-11-27) into UEQGM relations evaluated every step. v0.85.0 keeps only the two that carry information and records the rest here.

## Statuses

Status was checked against reporting found on 2026-11-28; primary papers and repositories were not reachable.

| Result | Date | Status |
|---|---|---|
| Riemann Hypothesis | 2026-11-21 | Lean-certified (Alpöge; Lean FRO / Mathlib). Reports differ on whether the scope is RH or GRH for Dirichlet L-functions; no human-readable proof yet. |
| GRH for Dirichlet L-functions | 2026-11-21 | Lean-certified |
| Navier–Stokes blowup, forced | 2026-09-08 | Posted, not independently confirmed |
| Navier–Stokes blowup, unforced | 2026-11-20 | Claimed; one source found |
| ETH refuted | 2026-10-26 | Claimed; under review (Impagliazzo, Paturi, Williams) |
| VP ≠ VNP | 2026-11-23 | Claimed, with Lean code; no expert verdict yet |
| ω = 9/4 | 2026-11-24 | Upper bound ω ≤ 9/4 posted (2026-10-02) and reproved; exact value claimed, lower bound pending |

## Kept

| Relation | Formula | Where it lives |
|---|---|---|
| `kolmogorov_resolution_bits` | d·log₂(L/η), with η = (ν³/ε)^{1/4} and ε = 2νΩ, against the grid's d·log₂ N | **Live.** Each mesh-flow step reports `resolution` for the VNN coupler's physical field (`docs/MESH_FLOW.md`). This is classical Kolmogorov (1941) theory. If the 2026 blowup claims hold, the continuum equations have no a-priori bound on these bits; the discrete solver is bounded by its grid either way. |
| `prime_residual_bits` | Under RH, \|π(x) − li(x)\| < √x ln x / 8π for x ≥ 2657 (Schoenfeld 1976), so the bits needed to correct li(x) to π(x) are at most log₂(√x ln x / 8π) ≈ ½·log₂ x | **In `UEQGM_MATH_MAP` as mathematics, not published per step:** its value depends only on x. Tests check it on real primes up to 2·10⁵. |

## Removed, and why

| Removed | Why |
|---|---|
| `progression_residual_bits` (GRH) | Vacuous at QUIPU's scale: the bound only falls below the class mass from about 4.2 million tokens. Its O-constant of 1 was a choice, not a proved explicit bound. |
| `matmul_work_bits` (ω = 9/4) | QUIPU does no dense matrix products: the VNN steps per edge, and numpy uses O(n³) BLAS. The "saving" never occurs. |
| `search_bits` (ETH) | It returned n unchanged. |
| `permanent_determinant_bits` (VP ≠ VNP) | It was a constant at n = 7. The one idea worth keeping is noted below. |
| Per-step publication, `/ueqgm_proofs`, and `counted_residual_bits` | The sum added two different bounds together, which means nothing. |

**The idea kept from VP ≠ VNP:** the determinant/permanent split is the algebraic shadow of QUIPU's magic. Determinants, free fermions and stabilizer states are classically easy; permanents, bosons and magic states are not.

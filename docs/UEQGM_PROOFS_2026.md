# The 2026 proofs and claims as UEQGM information-theory relations

**Module:** `src/quipu/ueqgm_proofs.py`
**Math map:** the six relations are added to `ueqgm_engine.UEQGM_MATH_MAP`, each with its status in the note.
**Published:** every self-organising step after the DeepMap, at `entirety:ueqgm_proofs:latest`.
**Served at:** `GET /ueqgm_proofs` (read-only), and listed on `/capabilities`.
**Changes no learning.**

Source: the chart "Math problems solved since 2000" (as of 2026-11-27), checked against reporting found on 2026-11-28. Primary papers and repositories were not reachable from the session.

## Status, and what counts

Only formally certified results are **counted**, matching the chart, where hollow marks are "claimed, not yet verified (not counted)". Every relation is still computed and published with its status. To promote a claim when the record changes, edit `RESULTS[...]["status"]` in the module.

| Result | Date | Status | Counted |
|---|---|---|---|
| Riemann Hypothesis | 2026-11-21 | Lean-certified (Alpöge; Lean FRO / Mathlib). Reports differ on whether the scope is RH or GRH for Dirichlet L-functions; no human-readable proof yet. | yes |
| GRH for Dirichlet L-functions | 2026-11-21 | Lean-certified | yes |
| Navier–Stokes blowup, forced | 2026-09-08 | Posted, not independently confirmed | no |
| Navier–Stokes blowup, unforced | 2026-11-20 | Claimed; one source found | no |
| ETH refuted | 2026-10-26 | Claimed; under review (Impagliazzo, Paturi, Williams) | no |
| VP ≠ VNP | 2026-11-23 | Claimed, with Lean code; no expert verdict yet | no |
| ω = 9/4 | 2026-11-24 | Upper bound ω ≤ 9/4 posted (2026-10-02) and reproved; exact value claimed, lower bound pending | no |

## The relations, by spectrum

### Arithmetic

| Relation | Formula | At QUIPU's scale |
|---|---|---|
| `prime_residual_bits` (RH) | Under RH, \|π(x) − li(x)\| < √x ln x / 8π for x ≥ 2657 (Schoenfeld 1976). Bits to correct li(x) to π(x) ≤ log₂(√x ln x / 8π) ≈ ½·log₂ x. | x = the MESH vocabulary size. At 4096, RH leaves 4.40 of 9.17 bits (48%) of the prime count unexplained. |
| `progression_residual_bits` (GRH) | Under GRH, ψ(x; q, a) = x/φ(q) + O(√x log²(qx)). The O-constant is taken as 1, a declared choice. | q = 7, the axis planes, giving φ(7) = 6 classes. The bound is *not informative* at 4096 (it exceeds the class mass) and is flagged `informative: false`. |

Tests check both bounds against real primes, sieved up to 2·10⁵.

### Fluid

| Relation | Formula | At QUIPU's scale |
|---|---|---|
| `kolmogorov_resolution_bits` (Navier–Stokes) | Resolving down to η = (ν³/ε)^{1/4}, with ε = 2νΩ, needs d·log₂(L/η) bits. Each 16× rise in enstrophy adds one bit per axis. | The VNN coupler's physical field: its enstrophy and effective ν, against the 8×8 grid's 6 bits. The deficit is reported. If blowup holds, the continuum equations have no a-priori bound; QUIPU's discrete solver is bounded by its grid. The proved blowup test is Beale–Kato–Majda (1984). |

### Complexity

| Relation | Formula | At QUIPU's scale |
|---|---|---|
| `matmul_work_bits` (ω) | n^ω costs ω·log₂ n bits of work. The saving against the established ω < 2.371339 (Alman et al. 2024) is 0.121·log₂ n bits. | n = the VNN's node count |
| `search_bits` (ETH) | Brute force over n binary choices costs n bits. ETH says Ω(n); a refutation would mean o(n). | n = the number of proposed shadow edges |
| `permanent_determinant_bits` (VP ≠ VNP) | Determinant ≈ ω·log₂ n bits (in VP); permanent by Ryser ≈ n + log₂ n bits (VNP-complete). | n = 7, the axis-coupling matrix. This is the algebraic shadow of magic: determinant and stabilizer states are classically easy, permanent-like and magic states are not. |

## Limits

- **The certified results are only formally certified.** The Lean certification confirms the formal proof; mathematical understanding of it is still pending, and its scope is reported inconsistently.
- **The QUIPU scales are declared choices.** Placing each relation on QUIPU's own scales (vocabulary size as x, the 7 planes as the modulus q, the VNN's nodes as n) maps a theorem onto a system quantity; it is not a consequence of the theorem.
- **Nothing reads these numbers to make a decision.** They are reported only.

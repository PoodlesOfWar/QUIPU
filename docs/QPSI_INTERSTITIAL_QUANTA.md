# Interstitial quanta: the interstitial space quantised, its step read from the shadow pathways

Module: `src/quipu/qpsi/interstitial_quanta.py` (v0.74.0). Tests: `tests/test_qpsi_interstitial_quanta.py`.

This module quantises the interstitial space of the perception–vision–touch arc. The size of one quantum
comes from how far the interstitial moves for each shadow-token transition, so it is a derivative of the
shadow pathways. Every input is something QUIPU already records. The output is a record and nothing reads it.

## Definitions

| Term | Definition | Read from |
|---|---|---|
| Interstitial point z | (C_pt − C_pv·C_vt) / (1 + \|C_pt\|). \|z\| is the recorded `interstitial`; arg z is the phase of the bypass. | `qpsi.interstitial` arc record (`pairs.re/im`) |
| Context | one session: its arc window, plus the fed shadow run of the same session | `contexts_from(arcs, runs)` joins `instance` to `session` |
| Shadow node | one (token, plane, kind) of a fed run; plane is the Essay's numeral, kind is `held_back` or `pulled_in` | `relational_shear.fed_run` → `shadow_tokens` |
| Pathway | a token's set of nodes, followed from one session to the next | `nodes()` |
| Transition | a node that enters or leaves between consecutive sessions | `transitions()` |
| Multi-planar | the token's nodes span two or more planes across the two sessions: it moved between planes, rather than only entering or leaving one | `transitions()` |
| Sheared | multi-planar, in a session that has a clamp outlier; attributed to that axis | `relational_shear.clamp_outlier` |
| Quantum q | max(ε, median of \|Δz\| / N over consecutive pairs with N > 0 transitions) | `quantise()` |
| ε | 1/√n, n the fewest rows in any measured window: a coherence over n rows has a standard error of about 1/√n | arc `rows` |
| Cell | nearest point of the hexagonal lattice q·(a + b·e^{iπ/3}) | `lattice_cell()` |
| Level | the cell's hex distance from the origin; level 0 is within one quantum of fully mediated | `hex_distance()` |

q is counted on three bases, in this order:
- **shear**: the sheared transitions, when at least 3 pairs have them;
- **shadow**: all transitions, when at least 3 pairs have them;
- **floor**: otherwise, q = ε.

When the derivative is under ε, q is floored and the record gives `rows_to_resolve` = ⌈1/derivative²⌉: the
window size at which one transition's step would clear the floor.

The lattice is hexagonal because it is the best quantiser of the plane, with the lowest mean squared error
per cell (Conway & Sloane, *Sphere Packings, Lattices and Groups*, ch. 2). Cube rounding finds the nearest
point; the tests check it against brute force.

## Context relationship

- **Relations.** Two contexts are coincident when their cells are the same (hex distance 0), adjacent at
  distance 1, and otherwise separated by d quanta. `relations` lists the coincident and adjacent pairs (at
  most 200) and `relations_total` counts them.
- **Hops.** Each pair of consecutive contexts is a hop. It records |Δz|, the transitions behind it (the 20
  tokens that moved most, multi-planar first) and its lattice distance.
- **By axis.** For each shear axis: the hops, transitions and quanta that went with that axis's sheared
  transitions, and quanta per transition. This shows which shear source moves the interstitial content.
- **Occupancy entropy.** The entropy (in bits) of how the contexts spread over the cells.

## Use

```python
from src.quipu.qpsi import interstitial_quanta as iq, relational_shear as rs

history = []                    # fed runs, one per session (see QPSI_RELATIONAL_SHEAR.md)
history.append(rs.fed_run(..., session=session_id))
arcs = iq.load_arcs(r["session"] for r in history)      # entirety:interstitial_arc:<instance>
rec = iq.record(iq.contexts_from(arcs, history))        # persists entirety:interstitial_quanta:latest
rec["quantum"], rec["by_axis"], rec["relations"]
```

## Measured (synthetic test mesh)

Setup:
- 5 to 8 fed runs on the test mesh (24 scenarios, K = 3);
- arc windows of 48 random rows.

Results:
- **Nodes are read.** Every hop has transitions. A first draft read the plane as an integer, so every node of a
  real run was dropped; the test against real fed runs catches this.
- **The step is under the floor.** The shadow derivative was about 0.018 per transition, under the floor of
  1/√48 ≈ 0.144, so q was floored. One transition would need windows of about 3,200 rows to be resolvable.
- **What this does and does not show.** The arc windows were random and unrelated to the shadow, so this checks
  shapes. It says nothing about how real Perceptopoly, OCR and Bakugo windows behave.

## Governance

- Recorded, not routed. When the caller persists, the module writes one brain_kv key:
  `entirety:interstitial_quanta:latest`.
- It never writes the mesh, the shared embedding, the axis cells or an edge.
- The `ueqgm:interstitial_entanglement → ie_multiplier` path into mesh_slm is untouched.
- Feeding the quantum, a level or a relation into what the predictor learns would be a realisation. That needs
  the six gates, two signers and the grant.

## Not yet wired

- **No caller.** Like `fed_run`, this is a library call; nothing in the Entirety step calls it.
- **No fed-run history is kept.** Keeping one per session, so the quantisation can run on what QUIPU actually
  recorded, is the operator's decision.
- **No route or MCP tool.**

翈 — the vane measures the wind by the time each feather took to turn.

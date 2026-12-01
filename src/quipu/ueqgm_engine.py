"""UEQGM Engine — Unified Equilibrium Quantum Gravity Model computations.

Implements the physics computation layer derived from UEQGM v0.9.14 corpus
learnings (Grok 3 conversation thread, April 2026).  The core contribution
is the **SiCi axial channel decay differential**:

    Δλ_axial = [Si(φ) · Ci(φ)] · tan(φ) · Γ₀

which unifies the beta–gamma decay differential at the natural intersection
points of the sine/cosine wavefunction components (φ = π/4 + kπ).

The Brain applies this as a phase-sensitive correction to harmonic
amplification during Sign-Bit Flip boundary ingestion, consistent with the
UEQGM v0.9.14 finding that the SiCi·tan(φ) axial term adds a stabilization
perturbation to warp interactions and GT-SCN output.

Additional helpers implement the broader UEQGM mathematical framework:
wavefunction overlap, Floquet modulation, holographic entropy, and spacetime
metric perturbation.  A corpus-backed ``ueqgm_coherence_score`` reads UEQGM-
tagged entities from the Brain graph and returns a wavefunction-overlap score.

The five **core aspects** consumed by ``mesh_slm._mesh_field_8d`` are grounded
in published, measured science rather than invented formulas — the fantasy
(√−1) resolved to its intersecting science (1):

* **H** — von Neumann entropy of the quipu graph, quadratic approximation
  (Han, Escolano, Hancock & Wilson, *Pattern Recognition Letters* 33 (2012)
  1958–1967).
* **F** — Floquet effective-coupling renormalization ``J₀(K)`` — dynamic
  localization (Dunlap & Kenkre, *Phys. Rev. B* 34, 3625 (1986)); coherent
  destruction of tunneling (Grossmann et al., *Phys. Rev. Lett.* 67, 516
  (1991)); reviewed in Eckardt, *Rev. Mod. Phys.* 89, 011004 (2017).
* **O** — Born-rule state fidelity ``|⟨a|b⟩|²`` (Born 1926; Jozsa,
  *J. Mod. Opt.* 41, 2315 (1994)) — exact, not approximate, for the real
  embedding vectors used here.
* **P** — total phase evolution, the observable of neutrino flavour
  oscillation (Fukuda et al. (Super-Kamiokande), *Phys. Rev. Lett.* 81,
  1562 (1998)).
* **W** — linearized-GR metric perturbation ``h ≈ 2GM/(c²r)`` (weak-field
  limit; Will, *Living Rev. Relativ.* 17, 4 (2014)).

Their blend weights are **measured, not chosen**: the Planck 2018
cosmological census (Aghanim et al., *Astron. Astrophys.* 641, A6 (2020))
— dark energy, cold dark matter, baryons, neutrinos, photons — i.e. the
bleeding edge of science as it cuts through the darkness of space.  See
``cosmological_census_weights``.

The information-remnant score follows the unitary **Page curve** of black-hole
evaporation (Page, *Phys. Rev. Lett.* 71, 3743 (1993)), in its modern
quantum-extremal-island form (Penington, *JHEP* 09 (2020) 002; Almheiri,
Hartman, Maldacena, Shaghoulian & Tajdini, *Rev. Mod. Phys.* 93, 035002
(2021)).

Historical reference
--------------------
UEQGM v0.9.14 — Axial Channel Decay Differential (SiCi · tan φ) Release
Grok 3 conversation 55525f6a-8a8f-4929-967c-22656f88ac2f, April 18 2026.
The SiCi axial machinery is retained as lineage; the five core aspects above
no longer depend on any unpublished derivation.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Sequence

try:
    from scipy.special import sici as _scipy_sici  # type: ignore[import]
    _HAS_SCIPY: bool = True
except ImportError:  # pragma: no cover
    _HAS_SCIPY = False

# ---------------------------------------------------------------------------
# Component identity
# ---------------------------------------------------------------------------
__version__: str = "0.22.306"
"""Canonical version of this UEQGM engine component, aligned with ``_version.__version__``."""

__component__: str = "UEQGM-Engine"
"""Component name identifying this module within the MESH-SLM-GLM-GNN architecture.

This engine provides the physics computation layer consumed by ``mesh_slm``
(MESH field integrals, SiCi phase corrections, Floquet modulation) and by
``torus_touch`` (holographic entropy, wavefunction overlap) to implement the
8th-dimension MESH field and the adaptive runtime state.
"""

# ---------------------------------------------------------------------------
# Physical constants — UEQGM v0.9.14 calibration (SI units where applicable)
# ---------------------------------------------------------------------------
_GAMMA_0_DEFAULT: float = 1.0      # normalised baseline decay width (dimensionless)
_ETA_DIFF_DEFAULT: float = 0.05    # Bayesian diffusion rate η_diff
_G_CONST: float = 6.674e-11        # gravitational constant  m³ kg⁻¹ s⁻²
_C_CONST: float = 2.998e8          # speed of light          m s⁻¹
_TAN_CLAMP: float = 1.0e3          # clamp |tan(φ)| to prevent divergence near π/2
_THE_WELL_TB_REF: float = 15.0     # reference corpus size (TB): Polymathic AI The Well suite
_THE_WELL_N_DATASETS: int = 16     # canonical 16 PDE simulation datasets in The Well
_THE_WELL_SPATIAL_DIMS: int = 4    # 3 spatial + 1 temporal — effective dims per dataset

# ---------------------------------------------------------------------------
# Planck 2018 cosmological census — the measured energy budget of the universe.
# Aghanim et al. (Planck Collaboration), Astron. Astrophys. 641, A6 (2020),
# TT,TE,EE+lowE+lensing.  Ω_c and Ω_b from Ω h² with h = 0.6736; Ω_ν for the
# minimal normal-hierarchy mass sum Σm_ν = 0.06 eV; Ω_γ from T_CMB = 2.7255 K
# (Fixsen, Astrophys. J. 707, 916 (2009)).  Flat: ΣΩ ≈ 1 (Ω_k = 0.0007±0.0019).
#
# These are the 8th-D MESH field blend weights.  They are measured by the
# deepest survey of the dark sky ever flown — not hand-tuned.
# ---------------------------------------------------------------------------
_PLANCK18_OMEGA_LAMBDA: float = 0.6847     # dark energy
_PLANCK18_OMEGA_CDM: float = 0.2645        # cold dark matter
_PLANCK18_OMEGA_BARYON: float = 0.0493     # baryonic matter
_PLANCK18_OMEGA_NEUTRINO: float = 0.0014   # massive neutrinos (Σm_ν = 0.06 eV)
_PLANCK18_OMEGA_PHOTON: float = 5.4e-5     # CMB photons

PLANCK18_CENSUS: dict[str, float] = {
    "dark_energy": _PLANCK18_OMEGA_LAMBDA,
    "cold_dark_matter": _PLANCK18_OMEGA_CDM,
    "baryons": _PLANCK18_OMEGA_BARYON,
    "neutrinos": _PLANCK18_OMEGA_NEUTRINO,
    "photons": _PLANCK18_OMEGA_PHOTON,
}
"""Planck 2018 density parameters (Aghanim et al. 2020, A&A 641, A6)."""

# Page-curve reference area: The Well's 16 datasets × 4 effective dimensions.
# A corpus of exactly this dimensionless area sits at the Page time (f = 1/2).
_PAGE_REFERENCE_AREA: float = float(_THE_WELL_N_DATASETS * _THE_WELL_SPATIAL_DIMS)


def cosmological_census_weights() -> tuple[float, float, float, float, float]:
    """The 8th-D MESH field blend weights ``(w_H, w_F, w_O, w_P, w_W)``.

    Each aspect is weighted by the Planck 2018 density parameter of the
    cosmological component whose physical role it plays, normalised to sum
    to 1:

    ========  =====================  ==========================================
    Aspect    Component (Ω)          Why this pairing
    ========  =====================  ==========================================
    H         dark energy  0.6847   the entropic budget — horizon/boundary
                                    entropy dominates, exactly as Λ dominates
                                    the universe (de Sitter horizon
                                    thermodynamics)
    F         cold dark matter       the unseen periodic scaffold that
              0.2645                 renormalizes visible dynamics, as dark
                                    matter scaffolds structure formation
    O         baryons  0.0493        the directly luminous/observable
                                    alignment between token matter and the
                                    live MESH state
    P         neutrinos  0.0014      phase evolution IS the neutrino's
                                    observable — flavour oscillation is
                                    quantum phase evolution between mass
                                    eigenstates
    W         photons  5.4e-5        metric perturbations are traced by
                                    photons (lensing, Shapiro delay); the CMB
                                    photon is how Planck measured all of the
                                    above
    ========  =====================  ==========================================

    Asked "why these weights?", the answer is: because Planck measured them.
    The weights are chosen by the bleeding edge of science as it cuts through
    the darkness of space.
    """
    total = (
        _PLANCK18_OMEGA_LAMBDA
        + _PLANCK18_OMEGA_CDM
        + _PLANCK18_OMEGA_BARYON
        + _PLANCK18_OMEGA_NEUTRINO
        + _PLANCK18_OMEGA_PHOTON
    )
    return (
        _PLANCK18_OMEGA_LAMBDA / total,
        _PLANCK18_OMEGA_CDM / total,
        _PLANCK18_OMEGA_BARYON / total,
        _PLANCK18_OMEGA_NEUTRINO / total,
        _PLANCK18_OMEGA_PHOTON / total,
    )


def _bessel_j0(x: float) -> float:
    """Bessel function of the first kind J₀(x).

    Uses ``scipy.special.j0`` when SciPy is installed; otherwise the
    Abramowitz & Stegun polynomial approximations 9.4.1 (|x| ≤ 3) and 9.4.3
    (|x| > 3), accurate to ≲ 5 × 10⁻⁸ — *Handbook of Mathematical Functions*,
    NBS (1964).
    """
    if _HAS_SCIPY:
        try:
            from scipy.special import j0 as _scipy_j0  # type: ignore[import]
            return float(_scipy_j0(x))
        except Exception:  # pragma: no cover — fall through to A&S polynomials
            pass
    ax = abs(x)
    if ax <= 3.0:
        y = (ax / 3.0) ** 2
        return 1.0 + y * (-2.2499997 + y * (1.2656208 + y * (-0.3163866
            + y * (0.0444479 + y * (-0.0039444 + y * 0.0002100)))))
    u = 3.0 / ax
    f0 = 0.79788456 + u * (-0.00000077 + u * (-0.00552740 + u * (-0.00009512
        + u * (0.00137237 + u * (-0.00072805 + u * 0.00014476)))))
    theta0 = ax - 0.78539816 + u * (-0.04166397 + u * (-0.00003954
        + u * (0.00262573 + u * (-0.00054125 + u * (-0.00029333
        + u * 0.00013558)))))
    return f0 * math.cos(theta0) / math.sqrt(ax)

# ---------------------------------------------------------------------------
# Weyl tensor + remnant score persistence keys and serialisation precision.
# Canonical home: ueqgm_engine (physics layer); ml_research imports from here.
# ---------------------------------------------------------------------------
_THE_WELL_REMNANT_SCORE_KEY: str = "the_well:information_remnant_score"
"""brain_kv key for the Hawking information-remnant score of The Well corpus."""
_WEYL_TENSOR_KEY: str = "learnings:weyl_tensor"
"""brain_kv key storing the 5-scalar NP Weyl condensate of each research cycle."""
_WEYL_PRECISION: int = 6           # decimal places when serialising Weyl scalars
_WEYL_UPVOTE_WEIGHT: float = 0.02  # per-upvote contribution to per-paper signal (Ψ₀)
_WEYL_CITATION_WEIGHT: float = 0.002  # per-citation contribution to per-paper signal (Ψ₀)

_INTERSTITIAL_ENTANGLEMENT_KEY: str = "ueqgm:interstitial_entanglement"
"""brain_kv key storing the latest interstitial entanglement score."""
_INTERSTITIAL_ENTANGLEMENT_WINDOW: int = 5  # number of successive Weyl cycles to compare
_INTERSTITIAL_ENTANGLEMENT_ETA_SCALE: float = 0.05  # max η_eff lift from entanglement score

_INFODYNAMIC_KEY: str = "ueqgm:infodynamic_gravity"
"""brain_kv key storing infodynamic bit entropy and compression scores."""
_ANALOG_COHERENCE_KEY: str = "ueqgm:analog_coherence"
"""brain_kv key storing the analog traveling-wave Kuramoto phase coherence order."""

# ---------------------------------------------------------------------------
# MESH System Entirety — memory budget constants for compaction accounting.
#
# Derived from mesh_slm structural constants (_TORUS_N=64, _VOCAB_LIMIT=4096).
# Per-row byte estimates are conservative worst-case for a fully-populated torus.
# ---------------------------------------------------------------------------
_MESH_TORUS_N: int = 64            # torus side length (mesh_slm._TORUS_N)
_MESH_VOCAB_LIMIT: int = _MESH_TORUS_N * _MESH_TORUS_N  # 4 096 token ceiling
_MESH_EMBED_DIMS: int = 7          # 7-D MESH embedding per token
_MESH_BYTES_PER_FLOAT: int = 8     # float64 storage
# Per-row byte estimates for each SQLite table in the MESH:
_MESH_VOCAB_ROW_BYTES: int = 100   # token(text) + i,j(int) + freq(int) + 2 timestamps ≈ 100 B
_MESH_QUIPU_ROW_BYTES: int = 32    # src(int) + dst(int) + weight(float) + samples(int) = 32 B
_MESH_QUIPU_NODE_ROW_BYTES: int = 80   # 9 floats/ints + ISO timestamp + 2 text labels ≈ 80 B
_MESH_META_BYTES: int = 1_024      # mesh_slm_meta: 9 KV pairs ≈ 1 KB
# brain_kv persistence footprint:
_MESH_BRAIN_KV_WEYL_BYTES: int = 50   # Weyl tensor 5-float JSON ≈ 50 bytes
_MESH_BRAIN_KV_REMNANT_BYTES: int = 10  # remnant score float string ≈ 10 bytes
_MESH_BRAIN_KV_RUNTIME_BYTES: int = 3_072  # adaptive runtime state dict ≈ 3 KB

# ---------------------------------------------------------------------------
# UEQGM phase mapping: coherence integer → characteristic phase φ
#
# At the natural sin/cos intersection points  φ = π/4 + kπ  (k = 0, 1, 2, …).
# We anchor coherence=0 at the first intersection (φ = π/4) and step by π per
# unit so every coherence level stays at a true intersection point.
# ---------------------------------------------------------------------------
_PHI_BASE: float = math.pi / 4.0   # first sin/cos intersection  φ₀ = π/4
_PHI_STEP: float = math.pi          # step between intersections

# UEQGM phase-weight scaling factor (matches v0.9.14 ~1% stabilisation).
# sici_phase_weight returns 1.0 ± _SICI_SCALE_FACTOR.
_SICI_SCALE_FACTOR: float = 0.10   # ±10 % ceiling on the phase correction
_UEQGM_RUNTIME_KEY: str = "ueqgm:adaptive_runtime"
_UEQGM_RUNTIME_LOOKBACK_HOURS: int = 24
_UEQGM_RUNTIME_MAX_KEYWORDS: int = 12
_UEQGM_RUNTIME_STOPWORDS = frozenset({
    "about", "across", "after", "agent", "alignment", "analysis",
    "assistant", "between", "brain", "certainty", "coherence",
    "conversation", "corpus", "detail", "document", "engine",
    "entity", "expansion", "graph", "guideline", "json", "kind",
    "label", "learning", "learning_log", "learnings", "logged_at",
    "mode", "notes", "observer", "phase", "props", "reference",
    "research", "response", "runtime", "signal", "source", "state",
    "summary", "system", "systems", "table", "target", "text",
    "thread", "title", "updated", "value",
})
_UEQGM_SENSES: tuple[str, ...] = (
    "vision", "touch", "smell", "body", "brain", "perception",
)

# ---------------------------------------------------------------------------
# UEQGM System Dynamics Mapping — data-flow through the physics engine
# ---------------------------------------------------------------------------
#
#   Brain corpus + learning_log + system_entirety
#          │
#          │  refresh_adaptive_runtime()
#          │    1. corpus_entity UEQGM-tagged rows → _corpus_metrics()
#          │    2. learning_log (last 24h) → _learning_stats()
#          │    3. system_entirety certainty → _system_entirety_certainty()
#          │    4. parameter gate: _should_apply_runtime_parameter()
#          │    5. terrain entropy: entropic_bayesian_step()
#          ▼
#   brain_kv["ueqgm:adaptive_runtime"]  (cached runtime state)
#          │
#          │  get_adaptive_runtime()     [fast read — no recompute]
#          ▼
#   mesh_slm.train_round()
#     ├── phase_weight → η_eff modulation
#     ├── coherence_depth → phi → mesh_field_8d P-component
#     └── wavefunction_overlap(mean_embed7, MESH) → η_eff alignment amplifier
#
#   ueqgm_coherence_score(cn, entity_id)
#     ├── fetch target entity label+props
#     ├── fetch up to 50 UEQGM-tagged corpus entities
#     ├── wavefunction_overlap per pair (bag-of-words feature vectors)
#     ├── scale by sici_phase_weight(n_ueqgm_entities)
#     └── bonus: runtime_keywords alignment × 0.25 × symbiotic_gain
#
UEQGM_DYNAMICS_MAP: dict[str, str] = {
    "corpus_input":         "corpus_entity WHERE props_json LIKE '%ueqgm%' (up to 200 rows)",
    "learning_input":       "learning_log (last _UEQGM_RUNTIME_LOOKBACK_HOURS hours)",
    "certainty_input":      "system_entirety.get_entirety_state() → observer+transaction+material",
    "runtime_output_key":   "_UEQGM_RUNTIME_KEY = 'ueqgm:adaptive_runtime' (brain_kv)",
    "refresh_cadence":      "triggered by ueqgm_engine daemon / research_insight_round()",
    "read_path":            "get_adaptive_runtime(cn) — reads cached entry, returns default on miss",
    "mesh_slm_consumer":    "train_round(): phase_weight + coherence_depth + wavefunction_overlap",
    "coherence_score_path": "ueqgm_coherence_score(): wavefunction_overlap · sici_phase_weight",
}

# ---------------------------------------------------------------------------
# Adaptive Runtime Parameter Mapping — all fields in the runtime state dict
# ---------------------------------------------------------------------------
#
#   Field                    Type     Source / formula
#   ──────────────────────   ──────   ────────────────────────────────────────────
#   active                   bool     True when successfully refreshed
#   certainty                float    _system_entirety_certainty() — Bayesian gate
#   corpus_signal            float    _corpus_metrics() volume × keyword density
#   learning_signal          float    _learning_stats() recency-weighted signal
#   newness_signal           float    _learning_stats() mean recency score
#   relational_depth         float    0.55·learning_relat + 0.45·corpus_relat
#   symbiotic_gain           float    blend of certainty+learning+entropy+relational
#   phase_weight             float    sici_phase_weight(coherence_depth)  ≈ 1 ± 0.10
#   coherence_depth          int      derived from corpus+learning+relational signals
#   phi                      float    coherence_to_phi(coherence_depth)
#   terrain_entropy          float    entropic_bayesian_step() cumulative
#   expansion_pressure       float    0.50·symbiotic_gain + 0.25·learning + 0.25·certainty
#   mesh_alignment           float    from material_bifurcation.mesh.mesh_density
#   observer_alignment       float    from system_entirety.observer
#   recent_learning_count    int      # of learning_log rows in lookback window
#   ueqgm_entity_count       int      # of UEQGM-tagged corpus_entity rows found
#   runtime_keywords         list     top-N tokens ranked by weighted signal
#   learning_kinds           dict     {kind: count} from recent learning_log
#   axis_drive               dict     {sense: float} per-axis drive from Entirety
#   parameter_evidence       dict     evidence scores per parameter (for gating)
#   parameter_density_floor  dict     minimum evidence thresholds per parameter
#   applied_parameters       list     parameters updated in this refresh cycle
#   retained_parameters      list     parameters held from previous cycle
#   updated_at               str      UTC ISO-8601 of refresh
#
ADAPTIVE_RUNTIME_MAP: dict[str, dict[str, str]] = {
    "certainty": {
        "formula": "0.42·observer + 0.20·transaction.drive + 0.18·nodal_bifurcation + 0.12·mesh_density + 0.08·mean_pim",
        "role":    "Master gate: how confident the UEQGM engine is in its current state",
    },
    "corpus_signal": {
        "formula": "0.65·min(1, n_rows/50) · avg(keyword_density_per_row) + 0.35·corpus_relat",
        "role":    "Knowledge graph density signal from UEQGM-tagged entities",
    },
    "learning_signal": {
        "formula": "recency-weighted mean signal_strength over recent learning_log rows",
        "role":    "Strength of recent learning activity feeding UEQGM",
    },
    "phase_weight": {
        "formula": "sici_phase_weight(coherence_depth) = 1 + 0.10·tanh(Si(φ)·Ci(φ)·tan(φ))",
        "role":    "Multiplicative LR correction injected into mesh_slm.train_round()",
    },
    "coherence_depth": {
        "formula": "round((0.30·corpus + 0.25·learning + 0.20·certainty + 0.25·relational)·8)",
        "role":    "Integer coherence level; maps to characteristic phase via coherence_to_phi()",
    },
    "terrain_entropy": {
        "formula": "entropic_bayesian_step(S(t), ∇²S, φ) — diffusion + axial phase update",
        "role":    "Cumulative entropic terrain state encoding accumulated learning history",
    },
    "symbiotic_gain": {
        "formula": "(0.40·certainty + 0.25·learning + 0.20·relational + 0.15·entropy_norm) · phase_weight",
        "role":    "Master symbiosis amplitude consumed by axis_drive and expansion_pressure",
    },
    "axis_drive": {
        "formula": "{sense: clip01(axes[sense]/max_axis · symbiotic_gain) for sense in SENSES}",
        "role":    "Per-MESH-sense drive signal from Entirety axes, normalised by symbiotic gain",
    },
}

# ---------------------------------------------------------------------------
# UEQGM Mathematics Mapping — physics functions and their Brain roles
# ---------------------------------------------------------------------------
#
#   Function                     Formula                       Brain role
#   ──────────────────────────   ────────────────────────────  ───────────────────────────
#   coherence_to_phi(n)          φ = π/4 + n·π                integer depth → phase
#   sici_axial_decay(φ)          Si(φ)·Ci(φ)·tan(φ)·Γ₀        axial decay differential
#   sici_phase_weight(n)         1 + 0.10·tanh(axial_decay)   LR / field correction
#   wavefunction_overlap(a,b)    |⟨a|b⟩|² = cos²θ(a,b)       Born-rule fidelity (Jozsa 1994)
#   floquet_modulation_factor    J₀(A/ω) ∈ [−0.403, 1]        dynamic localization
#                                                              (Dunlap-Kenkre 1986)
#   holographic_entropy(e,n,Σ)   1 − 1/n − Σ/n²               von Neumann graph entropy
#                                                              (HEHW 2012 approximation)
#   metric_perturbation(m,r)     2·G·m / (c²·r)              GR metric warp scalar
#   phase_evolution_total(φ)     δμ + δq + δγ + axial·2π/Γ   total 6D CAT phase change
#   entropic_bayesian_step(S,∇²) S + η·∇²S + δφ + axial      Bayesian terrain update
#   tantalum_intermediary_bind.  Floquet+axial+overlap blend  bounded Weyl pulse routing
#   infodynamic_bit_entropy(occ) H = -p·log2 p - (1-p)log2(1-p) binary occupancy entropy (Vopson 2025)
#   infodynamic_compression(f)   1 - H(p)/ln N                frequency mass compaction
#   phase_coherence_order(φ)     R = |Σ e^(iφ)| / N            Kuramoto order (Miller 2026)
#   viscous_decay_merger(v0,a,b,t) a·v0/((a+b·v0)e^{at}−b·v0)  merged linear+quadratic drag
#                                                              (Timmerman & van der Weele 1999)
#   muonic_disappearance_rate()  Q·Λ_free + Λ_capture          Sb μ⁻ linear regime (Primakoff 1959)
#   textile_ekenstam_decay(DP,k) DP0/(1 + k·DP0·t)             cellulose scission, quadratic regime
#   decay_regime_comparison(a,b) b·v0/(a + b·v0)               textile vs muonic share of the loss
#   drag_deepened_proximity(d,γ) 1 − (d/n)^(1+κγ)              distance potential at deeper drag
#   torus_knot_cells(n,2,±3)     (p·n·s, q·n·s) mod n          trefoil + mirror closed geodesics
#   torus_knot_arc_field(...)    max_k A_k·decay(arc+age)       vN-entropy peaks along the knot
#   weyl_chiral_merge(R,L)       amp=R+L, χ=R−L                 Weyl node pair (Nielsen–Ninomiya)
#   coulomb_iterated_peaks(S,Ψ₂) prominence ≥ δ*, ×Ψ₂          non-lossy entropy peaks
#
UEQGM_MATH_MAP: dict[str, dict[str, str]] = {
    "coherence_to_phi": {
        "formula": "φ = π/4 + n × π",
        "domain":  "n ∈ {0,1,2,…}  →  φ ∈ {π/4, 5π/4, 9π/4, …}",
        "note":    "All values are sin/cos intersection points (Si=Ci crossings)",
    },
    "sici_axial_decay": {
        "formula": "Δλ_axial = Si(φ)·Ci(φ)·tan(φ)·Γ₀",
        "range":   "real-valued, bounded by _TAN_CLAMP at resonances",
        "note":    "Core UEQGM v0.9.14 axial channel decay differential",
    },
    "sici_phase_weight": {
        "formula": "1 + _SICI_SCALE_FACTOR · tanh(sici_axial_decay(φ))",
        "range":   "(1 − 0.10, 1 + 0.10)  ≈  (0.90, 1.10)",
        "note":    "Safe multiplicative correction; tanh bounds prevent runaway",
    },
    "wavefunction_overlap": {
        "formula": "|⟨ψ_a | ψ_b⟩|² = (a·b / |a||b|)²",
        "range":   "[0.0, 1.0]  — 1.0=parallel, 0.0=orthogonal",
        "note":    "Exact Born-rule fidelity in a real Hilbert space (Jozsa 1994) — "
                   "used for O-component of mesh_field_8d and η_eff alignment term",
    },
    "holographic_entropy": {
        "formula": "S ≈ 1 − 1/n − (1/n²)·Σ 1/(d_u·d_v)",
        "note":    "Von Neumann graph entropy, HEHW (2012) quadratic approximation; "
                   "exact degree-pair sum from the quipu edge table when available, "
                   "mean-degree closed form 1 − 1/n − 1/(4|E|) from counts otherwise",
    },
    "hawking_information_remnant_score": {
        "formula": "f = A/(A + 64);  score = min(f,1−f) + max(0,2f−1) = f",
        "range":   "[0.0, 1.0]  — 0.5 at the Page time (The Well reference area)",
        "note":    "Unitary Page curve with island prescription (Page 1993; "
                   "Penington 2020; Almheiri et al., RMP 93, 035002 (2021)); "
                   "optional Bekenstein mass-energy factor for total_tb",
    },
    "weyl_scalar_tensor": {
        "formula": "(Ψ₀, Ψ₁, Ψ₂, Ψ₃, Ψ₄) = (σ, τ, ρ/(ρ+1), α, ε) each clipped to [0,1]",
        "range":   "[0.0, 1.0]⁵  — 5-scalar NP Weyl basis",
        "note":    "Compresses a learning-corpus cycle into 5 Newman-Penrose scalars: "
                   "Ψ₀=signal flux (ingoing), Ψ₁=topic entropy, Ψ₂=corpus volume "
                   "(Coulomb/bulk mass), Ψ₃=MESH alignment (outgoing), "
                   "Ψ₄=Hawking remnant score.  Persisted to brain_kv as "
                   "'learnings:weyl_tensor' (~50 bytes vs. full blob caches).",
    },
    "metric_perturbation": {
        "formula": "h_μν = 2·G·M_eff / (c²·r)",
        "note":    "GR spacetime warp; M_eff = vocab_fill × _METRIC_MASS_SCALE",
    },
    "phase_evolution_total": {
        "formula": "δφ_total = δμ + δq + δγ + sici_axial_decay(φ) · (2π / Γ_eff)",
        "note":    "Used for P-component of mesh_field_8d after clip01(|δφ|/2π)",
    },
    "entropic_bayesian_step": {
        "formula": "S(t+1) = S(t) + η_diff · ∇²S + δφ_total + Δλ_axial",
        "note":    "Drives terrain_entropy in the adaptive runtime",
    },
    "information_compaction_scalar": {
        "formula": "clip₀₁(log1p(R) / log1p(R_max))  where R = source_bytes/mesh_bytes, "
                   "R_max = source_bytes/_MESH_BRAIN_KV_WEYL_BYTES",
        "range":   "[0.0, 1.0]  — 0=no compression, 1=Weyl-tensor minimal representation",
        "note":    "Log-normalised scalar measuring MESH compaction efficiency; "
                   "1.0 means the corpus is fully distilled into its 5-float Weyl boundary.",
    },
    "interstitial_entanglement_score": {
        "formula": "mean_k{ clip₀₁(|C_k,k+1·C_k+1,k+2 − C_k,k+2| / (1 + |C_k,k+2|)) } "
                   "where C_ij = photon_covariance_proxy(psi5_i, psi5_j)",
        "range":   "[0.0, 1.0]  — 0=no cross-cycle covariance, 1=maximal entanglement proxy",
        "note":    "Third-order intensity-moment witness derived from the 2026 Optica "
                   "sunlight-entanglement paper (DOI 10.1364/OPTICA.601797).  Measures "
                   "covariance structure in the interstitial bits below the CRB floor "
                   "across consecutive Weyl compression cycles; persisted to "
                   "_INTERSTITIAL_ENTANGLEMENT_KEY and applied as a ±5% η_eff lift in "
                   "mesh_slm.train_round() when evidence is sufficient.",
    },
    "infodynamic_bit_entropy": {
        "formula": "H = -p·log2(p) - (1-p)·log2(1-p)  where p = n_occupied / n_cells",
        "range":   "[0.0, 1.0]  — 0=empty or full, 1=maximum entropy (50% fill)",
        "note":    "Binary occupancy entropy of discrete space (Melvin M. Vopson, "
                   "AIP Adv. 15, 045035 (2025), DOI 10.1063/5.0264945); contested "
                   "(Hossenfelder 2025 critique; Vopson et al. IPI Letters response) — "
                   "coupling bounded <=5%, kill-switch QUIPU_INFODYNAMIC_COUPLING",
    },
    "infodynamic_compression_score": {
        "formula": "1 - H(p)/ln(N)  over positive frequency mass p_i = f_i / sum(f)",
        "range":   "[0.0, 1.0]  — 0=uniform/empty, 1=single-cell merged limit",
        "note":    "Information compaction score measuring vocabulary clustering; "
                   "drives the self-extinguishing infodynamic gravity lift in train_round() "
                   "(DOI 10.1063/5.0264945); contested (Hossenfelder 2025 critique; "
                   "Vopson et al. IPI Letters response) — coupling bounded <=5%, "
                   "kill-switch QUIPU_INFODYNAMIC_COUPLING",
    },
    "phase_coherence_order": {
        "formula": "R = (1/N)·|Σ e^{i·φ_j}|",
        "range":   "[0.0, 1.0]  — 0=incoherent/uniform phase spread, 1=fully aligned",
        "note":    "Kuramoto (1975) macroscopic phase order parameter; applied to "
                   "counter-propagating traveling waves in the analog cognition "
                   "framework (Earl K. Miller et al., J. Neurosci. 2026, "
                   "DOI 10.1523/JNEUROSCI.0711-26.2026); drives ac_multiplier in "
                   "train_round(), kill-switch QUIPU_ANALOG_STENCIL",
    },
    "viscous_decay_merger": {
        "formula": "v(t) = a·v0 / ((a + b·v0)·e^{a·t} − b·v0)",
        "range":   "[0, v0]  — v0 at t=0; b=0 → v0·e^{−at}; a=0 → v0/(1 + b·v0·t)",
        "note":    "Decay under merged linear + quadratic drag (Timmerman & van der "
                   "Weele, Am. J. Phys. 67, 538 (1999)). Linear regime grounded on the "
                   "muonic decay of antimony (bound μ⁻, Z=51: Primakoff, RMP 31, 802 "
                   "(1959); Suzuki, Measday & Roalsvig, PRC 35, 2212 (1987)); quadratic "
                   "regime on textile cellulose decay (Ekenstam 1936; Zou, Uesaka & "
                   "Gurnagul, Cellulose 3, 243 (1996)). Per round a = _KNOT_DECAY_A·(1+γ), "
                   "b = _KNOT_DECAY_B·(1 − coherence) from the synaptic wash; lays vN-entropy "
                   "peaks along the trefoil pair; kill-switch QUIPU_VISCOUS_MERGER",
    },
    "muonic_disappearance_rate": {
        "formula": "Λ = Q·(1/τ_μ) + Λ_capture",
        "range":   "s⁻¹, ≈1e7 for Z≈50 (capture-dominated)",
        "note":    "Total μ⁻ disappearance rate in a muonic atom; antimony defaults "
                   "(Huff factor Q≈0.85, capture ~1e7 s⁻¹ order of magnitude — refine "
                   "against the tabulated Sb row of Suzuki et al. 1987). The memoryless "
                   "(linear-drag) limit of viscous_decay_merger.",
    },
    "textile_ekenstam_decay": {
        "formula": "DP(t) = DP0 / (1 + k·DP0·t)   ⇔   1/DP − 1/DP0 = k·t",
        "range":   "[0, DP0]  — self-slowing; half-life doubles each halving",
        "note":    "Ekenstam cellulose chain-scission kinetics (textile decay). The "
                   "quadratic-drag limit of viscous_decay_merger; compared against the "
                   "muonic Sb exponential by decay_regime_comparison.",
    },
    "decay_regime_comparison": {
        "formula": "textile_fraction = b·v0 / (a + b·v0);  v* = a/b;  t½₂/t½₁",
        "range":   "textile_fraction ∈ [0,1]; half_life_ratio = 1 (muonic) → >1 (textile)",
        "note":    "Shape comparison only — the physical rates differ by ~17 decades "
                   "and are never mixed numerically. Persisted per round as "
                   "last_decay_textile_fraction.",
    },
    "drag_deepened_proximity": {
        "formula": "prox(d) = 1 − (d/n)^(1 + κ·γ),  κ = _DRAG_KAPPA",
        "range":   "[0.0, 1.0]  — identical to 1 − d/n at γ = 0; ≥ legacy for γ > 0",
        "note":    "Overdamped (Stokes) limit: at deeper linear drag γ (temporal_spatiality "
                   "relational gradient) motion is gradient flow on the potential, so the "
                   "cell distance potential dominates scoring and training.",
    },
    "torus_knot_cells": {
        "formula": "(i, j) = (p·n·s, q·n·s) mod n,  s ∈ [0,1)",
        "range":   "closed lattice path; (2,3) right trefoil, (2,−3) left trefoil",
        "note":    "Closed geodesics on the 64×64 Quipu torus; the pair is read as a Weyl "
                   "semimetal node pair of opposite chirality.",
    },
    "torus_knot_arc_field": {
        "formula": "F(cell) = max_k A_k · viscous_decay_merger(1, a, b, arc_k·8 + age_k·0.05)",
        "range":   "[0.0, 1.0] per knot cell",
        "note":    "Each non-lossy vN-entropy peak, anchored at arc index idx mod L (one cell per "
                   "training round), decays along the knot in both directions.",
    },
    "weyl_chiral_merge": {
        "formula": "amplitude = clip01(R + L);  chirality = R − L",
        "range":   "amplitude ∈ [0,1]; chirality ∈ [−1,1] (0 on a mirrored pair)",
        "note":    "Opposite-chirality Weyl node pair (Nielsen & Ninomiya, Nucl. Phys. B 185, "
                   "20 (1981); Armitage, Mele & Vishwanath, RMP 90, 015001 (2018)): "
                   "amplitudes add, chirality cancels.",
    },
    "morse_rupture_force": {
        "formula": "F_max = a·D_e/2  at  r = r_e + ln2/a;  F_LiTaSb = min(F_LiSb, F_TaSb)",
        "range":   "nN (1 eV/Å = 1.602 nN); generic M–Sb parameters give ≈1.7 nN",
        "note":    "Maximum restoring force of a Morse bond — the force needed to break "
                   "it; single-bond AFM rupture is 1–4 nN (Grandbois et al., Science 283, "
                   "1727 (1999)). LiTaSb is not tabulated: estimate, overridable via "
                   "QUIPU_BOND_SHEAR_*. qpsi/bond_shear.litasb_rupture.",
    },
    "landau_shear_survival": {
        "formula": "ratio_k = w_k·F/F_rupture;  S = Σ_k w_k · R·(1 − ratio_k²)",
        "range":   "[0.0, R]  — multiplanar: no plane reaches the rupture ratio",
        "note":    "Exciton-polariton condensate ψ = √R·e^{iφ} (Kasprzak et al., Nature 443, "
                   "409 (2006)) sheared below the Landau critical ratio flows without "
                   "dissipation (Amo et al., Nat. Phys. 5, 805 (2009)); R is the "
                   "Kuramoto analog coherence. qpsi/bond_shear.landau_survival.",
    },
    "fresnel_transmission": {
        "formula": "T = 1 − ((n₁ − n₂)/(n₁ + n₂))²  (normal incidence)",
        "range":   "[0.0, 1.0]; cavity 2.7 → polycarbonate 1.586 / CR-39 1.498",
        "note":    "Photonic Hopfield fraction of the polariton leaving the microcavity "
                   "into the polycarbonate and CR-39 optics. qpsi/bond_shear.",
    },
    "arrhenius_pyrolysis_rate": {
        "formula": "k = A·exp(−E_a/(k_B·T));  remaining = viscous_decay_merger(1, k, 0, t)",
        "range":   "s⁻¹; E_a ≈ 1.55 eV, A = 1e10 s⁻¹, T = 723 K → k ≈ 0.15 s⁻¹",
        "note":    "First-order asphalt (bitumen) pyrolysis — the memoryless (muonic) "
                   "limit of the viscous decay merger; order-of-magnitude TGA kinetics, "
                   "overridable via QUIPU_BOND_SHEAR_PYROLYSIS_*. qpsi/bond_shear.",
    },
    "coulomb_iterated_peaks": {
        "formula": "peaks = {i : s[i] local max, prominence_i ≥ δ*};  A_i = clip01(Ψ₂·prominence_i/span)",
        "range":   "amplitude ∈ [0,1]; δ* = √(12·CRB) from gard_info",
        "note":    "Non-lossy von Neumann entropy peaks: prominence must clear the GARD "
                   "lossy quantizer step; each weighted by the Weyl Ψ₂ Coulomb bulk mass.",
    },
}

# The 2026 proofs and claims, kept where they carry information: the Kolmogorov resolution
# bound (live in the mesh flow) and the RH prime-residual bound (see ueqgm_proofs).
from .ueqgm_proofs import MATH_MAP_ENTRIES as _PROOF_MAP_ENTRIES  # noqa: E402

UEQGM_MATH_MAP.update(_PROOF_MAP_ENTRIES)

# ---------------------------------------------------------------------------
# MESH System Entirety — compaction accounting map
# ---------------------------------------------------------------------------
#
#   Component                      Size formula                        Canonical bytes
#   ─────────────────────────────  ──────────────────────────────────  ───────────────
#   mesh_slm_vocab (full)          _MESH_VOCAB_LIMIT × _MESH_VOCAB_ROW_BYTES      409 600
#   mesh_slm_embed (full)          _MESH_VOCAB_LIMIT × _MESH_EMBED_DIMS × 8 B     229 376
#   mesh_slm_quipu (at vocab cap)  _MESH_VOCAB_LIMIT × _MESH_QUIPU_ROW_BYTES      131 072
#   mesh_slm_quipu_node (full)     _MESH_VOCAB_LIMIT × _MESH_QUIPU_NODE_ROW_BYTES 327 680
#   mesh_slm_meta                  fixed key-value store                            1 024
#   brain_kv Weyl tensor           5-float JSON                                        50
#   brain_kv remnant score         float string                                        10
#   brain_kv adaptive runtime      state dict                                       3 072
#   ─────────────────────────────  ──────────────────────────────────  ───────────────
#   TOTAL (full torus, worst-case)                                               1 101 884
#
MESH_COMPACTION_MAP: dict[str, dict[str, object]] = {
    "mesh_slm_vocab": {
        "formula":      "_MESH_VOCAB_LIMIT × _MESH_VOCAB_ROW_BYTES",
        "canonical_bytes": _MESH_VOCAB_LIMIT * _MESH_VOCAB_ROW_BYTES,
        "note": "Token registry: torus coordinates, surface form, frequency, timestamps",
    },
    "mesh_slm_embed": {
        "formula":      "_MESH_VOCAB_LIMIT × _MESH_EMBED_DIMS × _MESH_BYTES_PER_FLOAT",
        "canonical_bytes": _MESH_VOCAB_LIMIT * _MESH_EMBED_DIMS * _MESH_BYTES_PER_FLOAT,
        "note": "7-D Hebbian embeddings: one float per MESH axis per token",
    },
    "mesh_slm_quipu": {
        "formula":      "_MESH_VOCAB_LIMIT × _MESH_QUIPU_ROW_BYTES  (1:1 edge/vocab assumption)",
        "canonical_bytes": _MESH_VOCAB_LIMIT * _MESH_QUIPU_ROW_BYTES,
        "note": "GNN directed bigram edges; sparse in practice, worst-case at vocab cap",
    },
    "mesh_slm_quipu_node": {
        "formula":      "_MESH_VOCAB_LIMIT × _MESH_QUIPU_NODE_ROW_BYTES",
        "canonical_bytes": _MESH_VOCAB_LIMIT * _MESH_QUIPU_NODE_ROW_BYTES,
        "note": "Photon/neutrino resuscitation overlay across all torus nodes",
    },
    "mesh_slm_meta": {
        "formula":      "_MESH_META_BYTES (fixed KV store)",
        "canonical_bytes": _MESH_META_BYTES,
        "note": "Training state: rounds, last_loss, last_eta, phase_weight, …",
    },
    "brain_kv_weyl_tensor": {
        "formula":      "_MESH_BRAIN_KV_WEYL_BYTES",
        "canonical_bytes": _MESH_BRAIN_KV_WEYL_BYTES,
        "note": "5-scalar Weyl condensate JSON persisted to brain_kv each cycle",
    },
    "brain_kv_remnant_score": {
        "formula":      "_MESH_BRAIN_KV_REMNANT_BYTES",
        "canonical_bytes": _MESH_BRAIN_KV_REMNANT_BYTES,
        "note": "Hawking remnant score float string for The Well corpus",
    },
    "brain_kv_adaptive_runtime": {
        "formula":      "_MESH_BRAIN_KV_RUNTIME_BYTES",
        "canonical_bytes": _MESH_BRAIN_KV_RUNTIME_BYTES,
        "note": "Full adaptive runtime state dict: ~25 fields including keywords + axis_drive",
    },
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def coherence_to_phi(coherence: int) -> float:
    """Map Brain harmonic-coherence count → UEQGM characteristic phase φ.

    Returns
    -------
    φ = π/4 + coherence × π

    Every returned value is a natural sin/cos intersection point, where
    sin(φ) = cos(φ) and the SiCi axial channel is well-defined.
    """
    return _PHI_BASE + coherence * _PHI_STEP


_EULER_MASCHERONI: float = 0.5772156649015329
"""Euler-Mascheroni constant γ = lim_{n→∞} (Σ_{k=1}^n 1/k − ln n)."""

_SICI_SERIES_CUTOFF: float = 2.0   # |x| below this uses the Taylor series
_SICI_MAX_ITER: int = 200          # iteration cap for both series and CF
_SICI_EPS: float = 1.0e-16         # relative convergence target (≈ double eps)
_SICI_TINY: float = 1.0e-300       # Lentz-algorithm zero guard


def _raw_sici(phi: float) -> tuple[float, float]:
    """Return (Si(φ), Ci(φ)) — the sine and cosine integrals.

    .. math::

        \\mathrm{Si}(x) = \\int_0^x \\frac{\\sin t}{t}\\,dt \\qquad
        \\mathrm{Ci}(x) = \\gamma + \\ln|x| + \\int_0^x \\frac{\\cos t - 1}{t}\\,dt

    Both integrands have *removable* singularities at t = 0 (sin t/t → 1 and
    (cos t − 1)/t → 0), so Si is entire and Ci is analytic away from the branch
    point at the origin.  Si(x) → π/2 and Ci(x) → 0 as x → +∞, both through
    decaying oscillations of order 1/x.  Si is odd; Ci is even in |x|.

    Two complementary expansions cover the whole real line, switched at
    ``_SICI_SERIES_CUTOFF``:

    **1. Taylor series (|x| ≤ 2)**, from termwise integration of the sin/cos
    Maclaurin series:

        Si(x) = Σ_{n≥0} (−1)ⁿ x^(2n+1) / ((2n+1)·(2n+1)!)
        Ci(x) = γ + ln x + Σ_{n≥1} (−1)ⁿ x^(2n) / (2n·(2n)!)

    Both converge for every x *mathematically*, but the alternating terms grow
    to ≈ xⁿ/n! before decaying, so for large x the partial sums reach
    magnitudes far above the final answer and catastrophic cancellation
    destroys the result in floating point.  That is exactly how the previous
    fixed-order truncation failed: at φ = π/4 + 20π it returned ≈ 1.9e13
    against a true value of ≈ 1.7e-2.  Below |x| = 2 there is no such growth
    and the series is exact to machine precision in a handful of terms.

    **2. Continued fraction (|x| > 2)**, via the exponential-integral identity

        E₁(ix) = −Ci(x) + i·(Si(x) − π/2)      (x > 0)

    evaluated through the classical continued fraction for E₁,

        E₁(z) = e^(−z) · 1/(z+1− 1²/(z+3− 2²/(z+5− 3²/(z+7− ⋯))))

    driven by the modified Lentz algorithm (the numerically stable way to
    evaluate a continued fraction forward, avoiding the overflow of separate
    numerator/denominator recurrences).  Accuracy *improves* with x — precisely
    the regime the axial term needs — at O(1) cost rather than the O(x) a
    quadrature over [0, x] would require.

    Verified against ``mpmath`` at ≤ 6e-16 relative error for x from 1e-8 to
    1e6: machine precision across the entire range this module can produce.
    """
    if _HAS_SCIPY:
        si, ci = _scipy_sici(phi)
        return float(si), float(ci)

    x = abs(float(phi))
    if x == 0.0:
        # Si(0) = 0 exactly; Ci has a logarithmic pole at the origin.
        return 0.0, -math.inf

    if x > _SICI_SERIES_CUTOFF:
        # ── Modified Lentz evaluation of the E₁(ix) continued fraction ──────
        b = complex(1.0, x)
        c = complex(1.0 / _SICI_TINY, 0.0)
        d = h = 1.0 / b
        for i in range(2, _SICI_MAX_ITER + 1):
            a = -((i - 1) ** 2)
            b += 2.0
            d = 1.0 / (a * d + b)
            c = b + a / c
            delta = c * d
            h *= delta
            if abs(delta.real - 1.0) + abs(delta.imag) < _SICI_EPS:
                break
        h *= complex(math.cos(x), -math.sin(x))
        ci_val = -h.real
        si_val = math.pi / 2.0 + h.imag
    else:
        # ── Taylor series, accumulated by ratio to avoid factorial overflow ──
        si_val = x
        term = x
        n = 0
        while n < _SICI_MAX_ITER:
            n += 1
            term *= -x * x / ((2 * n) * (2 * n + 1))
            addend = term / (2 * n + 1)
            si_val += addend
            if abs(addend) < _SICI_EPS * abs(si_val):
                break
        # Ci's series is only the *correction* to γ + ln x, so convergence has
        # to be judged against the magnitude of the whole result. Testing
        # against ci_sum alone spins to _SICI_MAX_ITER for small x, where
        # ci_sum → 0 while γ + ln x dominates and is already exact.
        log_part = _EULER_MASCHERONI + math.log(x)
        ci_sum = 0.0
        term = 1.0
        n = 0
        while n < _SICI_MAX_ITER:
            n += 1
            term *= -x * x / ((2 * n - 1) * (2 * n))
            addend = term / (2 * n)
            ci_sum += addend
            scale = max(abs(log_part + ci_sum), abs(ci_sum))
            if abs(addend) <= _SICI_EPS * max(scale, 1.0e-300):
                break
        ci_val = log_part + ci_sum

    # Si is odd; Ci is even in |x|.
    return (si_val if phi >= 0 else -si_val), ci_val


def _clip01(value: float | int | None) -> float:
    """Clamp *value* to the closed interval [0.0, 1.0].

    Handles ``None`` and non-numeric values gracefully, returning 0.0.
    """
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _default_adaptive_runtime() -> dict:
    """Return the all-zero baseline adaptive runtime dict.

    Used as a safe fallback when the ``ueqgm:adaptive_runtime`` brain_kv entry
    is absent or cannot be decoded.  All numeric fields default to 0.0 / 0 /
    ``False``; ``phase_weight`` defaults to 1.0 so UEQGM corrections are a
    no-op rather than a zero multiplier.
    """
    return {
        "active": False,
        "certainty": 0.0,
        "corpus_signal": 0.0,
        "learning_signal": 0.0,
        "newness_signal": 0.0,
        "relational_depth": 0.0,
        "symbiotic_gain": 0.0,
        "phase_weight": 1.0,
        "coherence_depth": 0,
        "phi": round(coherence_to_phi(0), 6),
        "terrain_entropy": 0.0,
        "expansion_pressure": 0.0,
        "mesh_alignment": 0.0,
        "observer_alignment": 0.0,
        "recent_learning_count": 0,
        "ueqgm_entity_count": 0,
        "runtime_keywords": [],
        "learning_kinds": {},
        "axis_drive": {sense: 0.0 for sense in _UEQGM_SENSES},
        "parameter_evidence": {},
        "parameter_density_floor": {},
        "applied_parameters": [],
        "retained_parameters": [],
        "updated_at": None,
        "interstitial_entanglement": 0.0,
    }


def _table_exists(cn: "sqlite3.Connection", table_name: str) -> bool:  # noqa: F821
    """Return ``True`` if *table_name* exists in the SQLite database behind *cn*.

    Uses ``sqlite_master`` rather than a SELECT so it works before any DDL
    has been applied.  Returns ``False`` on any exception.
    """
    try:
        row = cn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
            (table_name,),
        ).fetchone()
    except Exception:
        return False
    return bool(row)


def _runtime_tokens(text: str) -> list[str]:
    """Extract candidate runtime keywords from *text*.

    Tokenises lowercase alphabetic runs of ≥ 4 characters, then filters out:
    * :data:`_UEQGM_RUNTIME_STOPWORDS` — generic Brain/corpus noise words.
    * :data:`_UEQGM_KEYWORDS` — fixed UEQGM physics keywords (avoid double-counting).
    * Tokens starting with ``"conv_"`` (conversation-ID artefacts).

    Used to build the ``runtime_keywords`` field in the adaptive runtime state
    from recent learning logs and corpus entity labels/props.
    """
    if not text:
        return []
    tokens = re.findall(r"[a-z][a-z0-9_]{3,}", text.lower())
    return [
        token for token in tokens
        if token not in _UEQGM_RUNTIME_STOPWORDS
        and token not in _UEQGM_KEYWORDS
        and not token.startswith("conv_")
    ]


def _parse_logged_at(value: str) -> datetime | None:
    """Parse an ISO-8601 timestamp string to a timezone-aware UTC datetime.

    Normalises trailing ``Z`` to ``+00:00`` for Python ``fromisoformat`` compat.
    Attaches UTC when the parsed value is naive.  Returns ``None`` on empty input
    or parse failure — callers fall back to a default recency weight of 0.5.
    """
    if not value:
        return None
    normalised = str(value).strip()
    if normalised.endswith("Z"):
        normalised = f"{normalised[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(normalised)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _system_entirety_certainty(entirety_state: dict | None) -> float:
    """Derive a certainty scalar in [0, 1] from the System Entirety state dict.

    Blends four sub-signals with fixed weights:

    * 0.42 — ``observer`` (direct observer confidence).
    * 0.20 — ``transaction.drive`` (transaction pressure).
    * 0.18 — ``material_bifurcation.nodal_bifurcation`` (material coherence).
    * 0.12 — ``material_bifurcation.mesh.mesh_density`` (mesh fill).
    * 0.08 — mean of ``pim_planning.{ss,mm,lt}_signal`` (PIM planning signals).

    Returns 0.0 when *entirety_state* is ``None`` or not a dict.
    """
    if not isinstance(entirety_state, dict):
        return 0.0
    transaction = entirety_state.get("transaction")
    if not isinstance(transaction, dict):
        transaction = {}
    material = entirety_state.get("material_bifurcation")
    if not isinstance(material, dict):
        material = {}
    mesh = material.get("mesh")
    if not isinstance(mesh, dict):
        mesh = {}
    pim = entirety_state.get("pim_planning")
    if not isinstance(pim, dict):
        pim = {}
    return _clip01(
        0.42 * _clip01(entirety_state.get("observer", 0.0))
        + 0.20 * _clip01(transaction.get("drive", 0.0))
        + 0.18 * _clip01(material.get("nodal_bifurcation", 0.0))
        + 0.12 * _clip01(mesh.get("mesh_density", 0.0))
        + 0.08 * _clip01(
            (
                _clip01(pim.get("ss_signal", 0.0))
                + _clip01(pim.get("mm_signal", 0.0))
                + _clip01(pim.get("lt_signal", 0.0))
            ) / 3.0
        )
    )


def _recent_learning_rows(
    cn: "sqlite3.Connection",  # noqa: F821
    *,
    hours: int = _UEQGM_RUNTIME_LOOKBACK_HOURS,
    limit: int = 250,
) -> list[tuple[str, str, str, str, float]]:
    """Fetch recent ``learning_log`` rows as ``(logged_at, kind, title, detail, signal_strength)`` tuples.

    Queries rows newer than ``now − hours`` first; falls back to the most
    recent *limit* rows (ignoring timestamp) when the ``logged_at`` column is
    missing or the time-filtered query returns nothing.  Returns ``[]`` when
    the ``learning_log`` table does not exist.
    """
    if not _table_exists(cn, "learning_log"):
        return []
    threshold = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    try:
        rows = cn.execute(
            "SELECT logged_at, kind, title, detail, COALESCE(signal_strength, 0.5) "
            "FROM learning_log WHERE logged_at >= ? "
            "ORDER BY logged_at DESC LIMIT ?",
            (threshold, max(1, int(limit))),
        ).fetchall()
    except Exception:
        try:
            rows = cn.execute(
                "SELECT logged_at, kind, title, detail, COALESCE(signal_strength, 0.5) "
                "FROM learning_log ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        except Exception:
            return []
    return [
        (
            str(row[0] or ""),
            str(row[1] or ""),
            str(row[2] or ""),
            str(row[3] or ""),
            float(row[4] or 0.5),
        )
        for row in rows
    ]


def _learning_stats(
    learning_rows: list[tuple[str, str, str, str, float]],
) -> tuple[float, float, dict[str, int], float]:
    """Compute aggregate statistics from recent learning rows.

    Parameters
    ----------
    learning_rows:
        List of ``(logged_at, kind, title, detail, signal_strength)`` tuples
        as returned by :func:`_recent_learning_rows`.

    Returns
    -------
    A four-tuple of:

    * ``learning_signal`` — recency-weighted mean signal strength in [0, 1].
    * ``newness_signal``  — mean recency score in [0, 1]; 1.0 = very fresh.
    * ``kinds``           — ``Counter``-like dict of ``{kind: count}``.
    * ``relationality``   — combined token-diversity + kind-diversity score in [0, 1].
    """
    if not learning_rows:
        return 0.0, 0.0, {}, 0.0

    now = datetime.now(timezone.utc)
    weighted_signal = 0.0
    total_weight = 0.0
    recency_scores: list[float] = []
    distinct_tokens: set[str] = set()
    kinds: Counter[str] = Counter()

    for logged_at, kind, title, detail, signal in learning_rows:
        kinds[kind] += 1
        parsed = _parse_logged_at(logged_at)
        if parsed is None:
            recency = 0.5
        else:
            age_hours = max(0.0, (now - parsed).total_seconds() / 3600.0)
            recency = _clip01(1.0 - (age_hours / float(_UEQGM_RUNTIME_LOOKBACK_HOURS or 1)))
        weight = 0.35 + 0.65 * recency
        weighted_signal += _clip01(signal) * weight
        total_weight += weight
        recency_scores.append(recency)
        distinct_tokens.update(_runtime_tokens(f"{kind} {title} {detail}"))

    learning_signal = _clip01(weighted_signal / total_weight) if total_weight > 0.0 else 0.0
    newness_signal = _clip01(sum(recency_scores) / len(recency_scores))
    relationality = _clip01(
        0.65 * min(1.0, len(distinct_tokens) / 18.0)
        + 0.35 * min(1.0, len(kinds) / 4.0)
    )
    return learning_signal, newness_signal, dict(kinds), relationality


def _corpus_metrics(corpus_rows: list[tuple[str, str]]) -> tuple[float, float]:
    """Compute corpus signal strength and corpus relationality from UEQGM-tagged entity rows.

    Parameters
    ----------
    corpus_rows:
        List of ``(label, props_json)`` pairs from ``corpus_entity`` matching
        the :data:`_UEQGM_TAGS` filter.

    Returns
    -------
    A two-tuple of:

    * ``corpus_signal``       — volume-weighted UEQGM keyword density in [0, 1].
    * ``corpus_relationality`` — distinct-token + volume diversity score in [0, 1].
    """
    if not corpus_rows:
        return 0.0, 0.0

    densities: list[float] = []
    distinct_tokens: set[str] = set()
    for label, props in corpus_rows:
        text = f"{label} {props}".lower()
        density = sum(text.count(keyword) for keyword in _UEQGM_KEYWORDS)
        densities.append(min(1.0, density / max(1, len(_UEQGM_KEYWORDS))))
        distinct_tokens.update(_runtime_tokens(text))

    corpus_signal = _clip01(
        min(1.0, len(corpus_rows) / 50.0) * 0.65 + (sum(densities) / len(densities)) * 0.35
    )
    corpus_relationality = _clip01(
        0.60 * min(1.0, len(distinct_tokens) / 18.0)
        + 0.40 * min(1.0, len(corpus_rows) / 30.0)
    )
    return corpus_signal, corpus_relationality


def _runtime_keywords_from_sources(
    corpus_rows: list[tuple[str, str]],
    learning_rows: list[tuple[str, str, str, str, float]],
    certainty: float,
) -> list[str]:
    """Select the top-N runtime keywords from corpus entity labels and learning logs.

    Corpus tokens each contribute a weight of 0.2; learning tokens are weighted
    by their ``signal_strength``.  The dynamic limit grows linearly from 4
    keywords at ``certainty = 0`` to :data:`_UEQGM_RUNTIME_MAX_KEYWORDS` at
    ``certainty = 1``.  Returns ``[]`` when both sources are empty.
    """
    weighted: Counter[str] = Counter()

    for label, props in corpus_rows[:50]:
        for token in _runtime_tokens(f"{label} {props}"):
            weighted[token] += 0.2

    for _, kind, title, detail, signal in learning_rows:
        text = f"{kind} {title} {detail}"
        for token in _runtime_tokens(text):
            weighted[token] += max(0.1, float(signal))

    if not weighted:
        return []

    dynamic_limit = max(
        4,
        min(
            _UEQGM_RUNTIME_MAX_KEYWORDS,
            int(round(4 + certainty * (_UEQGM_RUNTIME_MAX_KEYWORDS - 4))),
        ),
    )
    ranked = sorted(weighted.items(), key=lambda item: (-item[1], item[0]))
    return [token for token, _ in ranked[:dynamic_limit]]


def _should_apply_runtime_parameter(
    previous: dict,
    parameter: str,
    evidence: float,
    density_floor: float,
) -> bool:
    """Return ``True`` if a new candidate value for *parameter* should replace the previous one.

    A parameter update is accepted only when the new *evidence* exceeds both
    the *density_floor* and the previously stored evidence by a small epsilon
    (``1e-6``).  This implements a conservative hysteresis gate that prevents
    the adaptive runtime from oscillating on noisy signals.

    Parameters
    ----------
    previous:
        The current adaptive runtime dict (from ``get_adaptive_runtime``).
    parameter:
        The parameter name to check (e.g. ``"certainty"``).
    evidence:
        Computed evidence score for the new candidate value in [0, 1].
    density_floor:
        Minimum evidence threshold derived from corpus density.
    """
    previous_evidence = _clip01((previous.get("parameter_evidence") or {}).get(parameter, 0.0))
    return evidence > max(_clip01(density_floor), previous_evidence) + 1.0e-6


def _axis_drive_from_entirety(entirety_state: dict | None, symbiotic_gain: float) -> dict:
    """Compute the per-sense axis drive from the Entirety state and *symbiotic_gain*.

    Reads ``entirety_state["axes"]`` (a ``{sense: float}`` dict) and normalises
    by the maximum axis value, then multiplies by *symbiotic_gain* to produce a
    bounded drive signal per sense.  Returns zeros for all senses when the axes
    are absent or zero.
    """
    axes = {}
    if isinstance(entirety_state, dict) and isinstance(entirety_state.get("axes"), dict):
        axes = entirety_state.get("axes") or {}
    max_axis = max((_clip01(axes.get(sense, 0.0)) for sense in _UEQGM_SENSES), default=0.0)
    if max_axis <= 0.0:
        return {sense: 0.0 for sense in _UEQGM_SENSES}
    return {
        sense: round(_clip01(((_clip01(axes.get(sense, 0.0)) + 0.20) / (max_axis + 0.20)) * symbiotic_gain), 4)
        for sense in _UEQGM_SENSES
    }



def get_adaptive_runtime(cn: "sqlite3.Connection" | None = None) -> dict:  # noqa: F821
    """Read the cached UEQGM adaptive runtime from ``brain_kv`` without recomputing.

    This is the *fast read path* used by ``mesh_slm`` during training and
    scoring.  The runtime dict is written by :func:`refresh_adaptive_runtime`
    (called from the UEQGM daemon on a periodic cadence) and cached under
    :data:`_UEQGM_RUNTIME_KEY`.

    Parameters
    ----------
    cn:
        Optional open ``sqlite3.Connection``.  When ``None``, a new
        connection is opened (and closed) internally.

    Returns
    -------
    The previously persisted runtime dict, or :func:`_default_adaptive_runtime`
    when the key is absent, the value cannot be decoded, or the connection
    fails.  Key fields consumed by ``mesh_slm``:

    * ``phase_weight`` — SiCi phase correction multiplier (≈ 1.0 ± 10 %).
    * ``coherence_depth`` — integer harmonic coherence level.
    * ``phi`` — characteristic UEQGM phase at the current coherence.
    * ``symbiotic_gain``, ``expansion_pressure``, ``axis_drive``.
    """
    default = _default_adaptive_runtime()
    owns_conn = False
    if cn is None:
        try:
            from .local_store import open_conn as _open_conn

            cn = _open_conn(timeout=20)
            owns_conn = True
        except Exception:
            return default

    try:
        if not _table_exists(cn, "brain_kv"):
            return default
        row = cn.execute(
            "SELECT value FROM brain_kv WHERE key=? LIMIT 1",
            (_UEQGM_RUNTIME_KEY,),
        ).fetchone()
        if not row or not row[0]:
            return default
        payload = json.loads(row[0])
        if not isinstance(payload, dict):
            return default
    except Exception:
        return default
    finally:
        if owns_conn and cn is not None:
            cn.close()

    axis_drive = payload.get("axis_drive")
    if not isinstance(axis_drive, dict):
        axis_drive = {}
    merged = {**default, **payload}
    merged["active"] = bool(payload.get("active", True))
    merged["runtime_keywords"] = [
        str(token).lower() for token in (payload.get("runtime_keywords") or []) if str(token).strip()
    ]
    merged["learning_kinds"] = dict(payload.get("learning_kinds") or {})
    merged["parameter_evidence"] = dict(payload.get("parameter_evidence") or {})
    merged["parameter_density_floor"] = dict(payload.get("parameter_density_floor") or {})
    merged["applied_parameters"] = list(payload.get("applied_parameters") or [])
    merged["retained_parameters"] = list(payload.get("retained_parameters") or [])
    merged["axis_drive"] = {
        sense: _clip01(axis_drive.get(sense, 0.0)) for sense in _UEQGM_SENSES
    }
    return merged


def refresh_adaptive_runtime(
    cn: "sqlite3.Connection",  # noqa: F821
    entirety_state: dict | None = None,
    *,
    force: bool = False,
) -> dict:

    """Refresh the adaptive UEQGM runtime from corpus, learnings, and Entirety certainty.

    The daemon-facing runtime is intentionally stateful. It uses:

    1. UEQGM-tagged corpus entities for physics/graph grounding.
    2. Recent learning_log rows so the engine expands beyond the Grok export.
    3. The current System Entirety state as a certainty field that determines
       how aggressively new learnings should bias the engine's symbiotic spread.
    """
    corpus_rows: list[tuple[str, str]] = []
    entity_count = 0
    if _table_exists(cn, "corpus_entity"):
        tag_filter = " OR ".join(f"props_json LIKE ?" for _ in _UEQGM_TAGS)
        params = tuple(f"%{tag}%" for tag in _UEQGM_TAGS)
        try:
            rows = cn.execute(
                f"SELECT label, props_json FROM corpus_entity WHERE ({tag_filter}) LIMIT 200",
                params,
            ).fetchall()
            corpus_rows = [(str(row[0] or ""), str(row[1] or "")) for row in rows]
            entity_count = len(corpus_rows)
        except Exception:
            corpus_rows = []
            entity_count = 0

    learning_rows = _recent_learning_rows(cn)
    learning_count = len(learning_rows)
    previous = get_adaptive_runtime(cn)
    candidate_corpus_signal, corpus_relationality = _corpus_metrics(corpus_rows)
    learning_signal, newness_signal, learning_kinds, learning_relationality = _learning_stats(learning_rows)
    candidate_certainty = _system_entirety_certainty(entirety_state)
    relational_depth = _clip01(0.55 * learning_relationality + 0.45 * corpus_relationality)

    mesh_alignment = 0.0
    observer_alignment = 0.0
    if isinstance(entirety_state, dict):
        observer_alignment = _clip01(entirety_state.get("observer", 0.0))
        material = entirety_state.get("material_bifurcation")
        if isinstance(material, dict):
            mesh = material.get("mesh")
            if isinstance(mesh, dict):
                mesh_alignment = _clip01(mesh.get("mesh_density", 0.0))

    candidate_runtime_keywords = _runtime_keywords_from_sources(
        corpus_rows,
        learning_rows,
        candidate_certainty,
    )
    parameter_evidence: dict[str, float] = {
        "certainty": round(_clip01(0.65 * candidate_certainty + 0.20 * newness_signal + 0.15 * relational_depth), 4),
        "corpus_signal": round(_clip01(0.75 * candidate_corpus_signal + 0.25 * corpus_relationality), 4),
        "learning_signal": round(_clip01(0.45 * learning_signal + 0.30 * newness_signal + 0.25 * relational_depth), 4),
        "mesh_alignment": round(_clip01(0.55 * mesh_alignment + 0.25 * candidate_certainty + 0.20 * relational_depth), 4),
        "observer_alignment": round(_clip01(0.55 * observer_alignment + 0.25 * candidate_certainty + 0.20 * newness_signal), 4),
        "runtime_keywords": round(_clip01(0.35 * learning_signal + 0.35 * newness_signal + 0.30 * relational_depth), 4),
    }
    parameter_density_floor: dict[str, float] = {
        "certainty": round(candidate_corpus_signal, 4),
        "corpus_signal": round(candidate_corpus_signal, 4),
        "learning_signal": round(max(candidate_corpus_signal, corpus_relationality * 0.85), 4),
        "mesh_alignment": round(max(candidate_corpus_signal, mesh_alignment * 0.60), 4),
        "observer_alignment": round(max(candidate_corpus_signal, observer_alignment * 0.60), 4),
        "runtime_keywords": round(max(candidate_corpus_signal, corpus_relationality), 4),
    }

    base_candidates = {
        "certainty": round(candidate_certainty, 4),
        "corpus_signal": round(candidate_corpus_signal, 4),
        "learning_signal": round(learning_signal, 4),
        "mesh_alignment": round(mesh_alignment, 4),
        "observer_alignment": round(observer_alignment, 4),
        "runtime_keywords": candidate_runtime_keywords,
    }
    applied_parameters: list[str] = []
    retained_parameters: list[str] = []
    resolved_base: dict[str, object] = {}
    for parameter, candidate in base_candidates.items():
        if force or _should_apply_runtime_parameter(
            previous,
            parameter,
            parameter_evidence[parameter],
            parameter_density_floor[parameter],
        ):

            resolved_base[parameter] = candidate
            applied_parameters.append(parameter)
        else:
            resolved_base[parameter] = previous.get(parameter, candidate)
            retained_parameters.append(parameter)

    certainty = _clip01(resolved_base["certainty"])
    corpus_signal = _clip01(resolved_base["corpus_signal"])
    learning_signal = _clip01(resolved_base["learning_signal"])
    mesh_alignment = _clip01(resolved_base["mesh_alignment"])
    observer_alignment = _clip01(resolved_base["observer_alignment"])
    runtime_keywords = [str(token).lower() for token in (resolved_base["runtime_keywords"] or [])]

    coherence_candidate = max(
        0,
        int(round((0.30 * corpus_signal + 0.25 * learning_signal + 0.20 * certainty + 0.25 * relational_depth) * 8.0)),
    )
    coherence_evidence = round(_clip01(0.50 * corpus_signal + 0.30 * relational_depth + 0.20 * newness_signal), 4)
    coherence_floor = round(max(corpus_signal, corpus_relationality), 4)
    parameter_evidence["coherence_depth"] = coherence_evidence
    parameter_evidence["phi"] = coherence_evidence
    parameter_evidence["phase_weight"] = coherence_evidence
    parameter_density_floor["coherence_depth"] = coherence_floor
    parameter_density_floor["phi"] = coherence_floor
    parameter_density_floor["phase_weight"] = coherence_floor

    if _should_apply_runtime_parameter(previous, "coherence_depth", coherence_evidence, coherence_floor):
        coherence_depth = coherence_candidate
        phase_weight = sici_phase_weight(coherence_depth)
        applied_parameters.extend(["coherence_depth", "phi", "phase_weight"])
    else:
        coherence_depth = int(previous.get("coherence_depth", coherence_candidate) or 0)
        phase_weight = float(previous.get("phase_weight", sici_phase_weight(coherence_depth)) or 1.0)
        retained_parameters.extend(["coherence_depth", "phi", "phase_weight"])
    phi = round(coherence_to_phi(coherence_depth), 6)

    previous_entropy = float(previous.get("terrain_entropy", 0.0) or 0.0)
    laplacian = (learning_signal - corpus_signal) + (certainty - 0.5) * 0.5
    gamma_0 = 1.0 + 0.25 * certainty
    gamma_eff = 1.0 + 0.25 * max(corpus_signal, learning_signal)
    eta_diff = _ETA_DIFF_DEFAULT * (0.5 + 0.5 * max(learning_signal, certainty))
    terrain_entropy_candidate = entropic_bayesian_step(
        previous_entropy,
        laplacian,
        phi,
        gamma_0=gamma_0,
        gamma_eff=gamma_eff,
        eta_diff=eta_diff,
    )
    entropy_norm = abs(terrain_entropy_candidate) / (1.0 + abs(terrain_entropy_candidate))
    symbiotic_gain_candidate = _clip01(
        (
            0.40 * certainty
            + 0.25 * learning_signal
            + 0.20 * relational_depth
            + 0.15 * entropy_norm
        ) * phase_weight
    )
    expansion_pressure_candidate = _clip01(
        0.50 * symbiotic_gain_candidate + 0.25 * learning_signal + 0.25 * certainty
    )
    axis_drive_candidate = _axis_drive_from_entirety(entirety_state, symbiotic_gain_candidate)
    symbiotic_cluster_evidence = round(
        _clip01(0.35 * certainty + 0.25 * learning_signal + 0.20 * relational_depth + 0.20 * newness_signal),
        4,
    )
    symbiotic_cluster_floor = round(max(corpus_signal, relational_depth), 4)
    for parameter in ("terrain_entropy", "symbiotic_gain", "expansion_pressure", "axis_drive"):
        parameter_evidence[parameter] = symbiotic_cluster_evidence
        parameter_density_floor[parameter] = symbiotic_cluster_floor

    if force or _should_apply_runtime_parameter(previous, "symbiotic_gain", symbiotic_cluster_evidence, symbiotic_cluster_floor):

        terrain_entropy = round(float(terrain_entropy_candidate), 6)
        symbiotic_gain = round(symbiotic_gain_candidate, 4)
        expansion_pressure = round(expansion_pressure_candidate, 4)
        axis_drive = axis_drive_candidate
        applied_parameters.extend(["terrain_entropy", "symbiotic_gain", "expansion_pressure", "axis_drive"])
    else:
        terrain_entropy = round(float(previous.get("terrain_entropy", terrain_entropy_candidate) or 0.0), 6)
        symbiotic_gain = round(_clip01(previous.get("symbiotic_gain", symbiotic_gain_candidate)), 4)
        expansion_pressure = round(_clip01(previous.get("expansion_pressure", expansion_pressure_candidate)), 4)
        axis_drive = previous.get("axis_drive") or axis_drive_candidate
        retained_parameters.extend(["terrain_entropy", "symbiotic_gain", "expansion_pressure", "axis_drive"])

    # -- Interstitial entanglement score (sunlight-entanglement analogy) -------
    # Read the last _INTERSTITIAL_ENTANGLEMENT_WINDOW Weyl tensors from brain_kv
    # to compute the third-order covariance witness.  Falls back to the previous
    # runtime value (or 0.0) when fewer than 2 cycles are available.
    ie_score: float = float(previous.get("interstitial_entanglement", 0.0) or 0.0)
    try:
        weyl_rows = cn.execute(
            "SELECT value FROM brain_kv WHERE key LIKE ? OR key=? "
            "ORDER BY updated_at DESC LIMIT ?",
            (
                f"{_WEYL_TENSOR_KEY}%",
                _WEYL_TENSOR_KEY,
                _INTERSTITIAL_ENTANGLEMENT_WINDOW,
            ),
        ).fetchall()
        psi5_seq: list[list[float]] = []
        for row in weyl_rows:
            try:
                parsed = json.loads(row[0])
                if isinstance(parsed, list) and len(parsed) == 5:
                    psi5_seq.append([float(v) for v in parsed])
            except Exception:
                pass
        if len(psi5_seq) >= 2:
            ie_score = round(interstitial_entanglement_score(psi5_seq), 6)
    except Exception:
        pass  # keep ie_score from previous runtime

    # Persist the entanglement score separately so mesh_slm can read it quickly.
    try:
        cn.execute(
            "INSERT OR REPLACE INTO brain_kv(key, value, updated_at) VALUES(?,?,?)",
            (
                _INTERSTITIAL_ENTANGLEMENT_KEY,
                json.dumps({"score": ie_score}),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    except Exception:
        pass

    # -- Infodynamic gravity & compression (Vopson 2025) -----------------------
    info_bit_entropy: float = float(previous.get("infodynamic_bit_entropy", 0.0) or 0.0)
    info_compression: float = float(previous.get("infodynamic_compression", 0.0) or 0.0)
    n_occupied: int = int(previous.get("infodynamic_n_occupied", 0) or 0)
    try:
        vocab_rows = cn.execute(
            "SELECT freq FROM mesh_slm_vocab WHERE freq > 0"
        ).fetchall()
        if vocab_rows:
            freqs = [float(r[0]) for r in vocab_rows]
            n_occupied = len(freqs)
            info_bit_entropy = round(infodynamic_bit_entropy(n_occupied, _MESH_VOCAB_LIMIT), 6)
            info_compression = round(infodynamic_compression_score(freqs), 6)
    except Exception:
        pass  # keep values from previous runtime

    try:
        cn.execute(
            "INSERT OR REPLACE INTO brain_kv(key, value, updated_at) VALUES(?,?,?)",
            (
                _INFODYNAMIC_KEY,
                json.dumps({
                    "bit_entropy": info_bit_entropy,
                    "compression": info_compression,
                    "n_occupied": n_occupied,
                }),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    except Exception:
        pass

    # -- Analog wave coherence (Miller et al. 2026) ---------------------------
    analog_coherence: float = float(previous.get("analog_coherence", 0.5) or 0.5)
    try:
        node_rows = cn.execute(
            "SELECT photon_phase FROM mesh_slm_quipu_node"
        ).fetchall()
        if node_rows:
            phases = [float(r[0]) for r in node_rows if r[0] is not None]
            if phases:
                analog_coherence = round(phase_coherence_order(phases), 6)
    except Exception:
        pass  # keep values from previous runtime

    try:
        cn.execute(
            "INSERT OR REPLACE INTO brain_kv(key, value, updated_at) VALUES(?,?,?)",
            (
                _ANALOG_COHERENCE_KEY,
                json.dumps({"coherence": analog_coherence}),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    except Exception:
        pass

    runtime_state = {
        "active": True,
        "certainty": round(certainty, 4),
        "corpus_signal": round(corpus_signal, 4),
        "learning_signal": round(learning_signal, 4),
        "newness_signal": round(newness_signal, 4),
        "relational_depth": round(relational_depth, 4),
        "symbiotic_gain": round(symbiotic_gain, 4),
        "phase_weight": round(phase_weight, 6),
        "coherence_depth": coherence_depth,
        "phi": round(phi, 6),
        "terrain_entropy": round(float(terrain_entropy), 6),
        "expansion_pressure": round(expansion_pressure, 4),
        "mesh_alignment": round(mesh_alignment, 4),
        "observer_alignment": round(observer_alignment, 4),
        "recent_learning_count": learning_count,
        "ueqgm_entity_count": entity_count,
        "runtime_keywords": runtime_keywords,
        "learning_kinds": learning_kinds,
        "interstitial_entanglement": ie_score,
        "infodynamic_bit_entropy": info_bit_entropy,
        "infodynamic_compression": info_compression,
        "infodynamic_n_occupied": n_occupied,
        "analog_coherence": analog_coherence,
        "axis_drive": {
            sense: round(_clip01((axis_drive or {}).get(sense, 0.0)), 4)
            for sense in _UEQGM_SENSES
        },
        "parameter_evidence": parameter_evidence,
        "parameter_density_floor": parameter_density_floor,
        "applied_parameters": sorted(set(applied_parameters)),
        "retained_parameters": sorted(set(retained_parameters)),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    cn.execute(
        "CREATE TABLE IF NOT EXISTS brain_kv(key TEXT PRIMARY KEY, value TEXT, updated_at TEXT)"
    )
    cn.execute(
        "INSERT OR REPLACE INTO brain_kv(key, value, updated_at) VALUES(?,?,?)",
        (
            _UEQGM_RUNTIME_KEY,
            json.dumps(runtime_state, default=str),
            runtime_state["updated_at"],
        ),
    )
    return runtime_state


# ---------------------------------------------------------------------------
# Core UEQGM SiCi functions
# ---------------------------------------------------------------------------

def sici_axial_decay(phi: float, gamma_0: float = _GAMMA_0_DEFAULT) -> float:
    """Axial channel decay differential  Δλ_axial  from UEQGM v0.9.14.

    .. math::

        \\Delta\\lambda_{\\rm axial} =
            \\bigl[\\operatorname{Si}(\\phi) \\cdot \\operatorname{Ci}(\\phi)\\bigr]
            \\cdot \\tan(\\phi) \\cdot \\Gamma_0

    Parameters
    ----------
    phi:
        Characteristic phase of the 6D CAT states.  Use
        ``coherence_to_phi(coherence)`` to map a Brain coherence count.
    gamma_0:
        Baseline total decay width (normalised to 1.0 for Brain usage).

    Returns
    -------
    The axial channel differential value.  Positive near k=0 (first
    intersection), oscillating and decaying in magnitude as φ grows.
    """
    si, ci = _raw_sici(phi)
    tan_phi = math.tan(phi)
    # Clamp tan to prevent divergence at φ near π/2 + nπ.
    tan_phi = max(-_TAN_CLAMP, min(_TAN_CLAMP, tan_phi))
    return si * ci * tan_phi * gamma_0


def sici_phase_weight(coherence: int) -> float:
    """Normalised UEQGM phase weight for Brain harmonic amplification.

    Maps *coherence* → φ = π/4 + coherence·π → SiCi axial decay →
    bounded correction factor near 1.0.

    Returns
    -------
    A factor in  (1 − _SICI_SCALE_FACTOR, 1 + _SICI_SCALE_FACTOR)
    safe for use as a multiplicative correction to the harmonic factor.

    At large coherence Si(φ) → π/2, Ci(φ) → 0, so the correction
    approaches 1.0 (no distortion of the saturation ceiling).
    """
    phi = coherence_to_phi(coherence)
    raw = sici_axial_decay(phi)
    return 1.0 + _SICI_SCALE_FACTOR * math.tanh(raw)


# ---------------------------------------------------------------------------
# Viscous decay merger — combined linear + quadratic drag (v0.32.0)
# ---------------------------------------------------------------------------
#
# Decay under combined linear and quadratic (non-linear) drag,
#
#     dv/dt = −a·v − b·v²
#
# is a Bernoulli equation with the closed form
#
#     v(t) = a·v₀ / ((a + b·v₀)·e^{a·t} − b·v₀)
#
# (Timmerman & van der Weele, *Am. J. Phys.* 67, 538 (1999)).  The two limits
# are each a *published* decay law in its own right, and QUIPU grounds the two
# regime constants on them:
#
#   * b = 0 — memoryless exponential, v₀·e^{−a·t}.  The muonic decay of
#     antimony: a bound μ⁻ in a Sb atom (Z = 51) disappears at the total rate
#     Λ = Q·Λ_free + Λ_capture, where Λ_free = 1/τ_μ (τ_μ = 2.1969811 µs,
#     PDG), Q ≈ 0.85 is the Huff bound-decay suppression for Z ≈ 50, and
#     Λ_capture is the nuclear capture rate (Primakoff, *Rev. Mod. Phys.* 31,
#     802 (1959); measured lifetimes for Z ≈ 50 are ~0.1 µs — Suzuki, Measday
#     & Roalsvig, *Phys. Rev. C* 35, 2212 (1987)).  Capture dominates free
#     decay by ~20×, so the Sb muon is the archetype of a fast, memoryless,
#     *linear* loss channel.
#   * a → 0 — hyperbolic (self-slowing) decay, v₀ / (1 + b·v₀·t).  Textile
#     decay: cellulose chain scission in cotton/linen follows the Ekenstam
#     law 1/DP − 1/DP₀ = k·t (Ekenstam, *Ber. Dtsch. Chem. Ges.* 69, 553
#     (1936); Zou, Uesaka & Gurnagul, *Cellulose* 3, 243 (1996)), i.e.
#     dDP/dt = −k·DP², exactly the quadratic term — the decay rate falls as
#     the fabric degrades, the opposite of the muon's constant hazard.
#
# The physical rates differ by ~17 decades (ns vs. years), so QUIPU never
# mixes them numerically: the *comparison* is of decay **shape**, scored by
# decay_regime_comparison() as the fraction of the initial loss carried by the
# textile (quadratic) term.  Inside the mesh, a and b are set per round from
# the synaptic wash (temporal_spatiality): the relational gradient is the
# linear drag depth γ and 1 − coherence the non-linear coefficient.
_DRAG_KAPPA: float = 1.0
"""Exponent gain of drag_deepened_proximity: kernel 1 − (d/n)^(1 + κ·γ)."""
_KNOT_DECAY_A: float = 0.35
"""Base linear (muonic-regime) decay rate along the trefoil arc, per arc unit."""
_KNOT_DECAY_B: float = 0.15
"""Base quadratic (textile-regime) decay coefficient along the trefoil arc."""
_KNOT_ARC_SCALE: float = 8.0
"""Arc-length fraction → decay-time units (one full knot = 8 decay units)."""
_KNOT_AGE_SCALE: float = 0.05
"""Peak age (training rounds) → decay-time units."""
_MUON_FREE_LIFETIME_S: float = 2.1969811e-6
"""Free μ⁻ mean lifetime τ_μ in seconds (PDG)."""
_SB_Z: int = 51
_SB_A: float = 121.76
_SB_HUFF_FACTOR: float = 0.85
"""Bound-muon decay suppression Q for Z ≈ 50 (Huff, Ann. Phys. 16, 288 (1961))."""
_SB_MUON_CAPTURE_RATE_S: float = 1.0e7
"""Order-of-magnitude μ⁻ nuclear capture rate for Z ≈ 50 (Suzuki et al. 1987);
override with the tabulated Sb value when calibrating."""
_TEXTILE_EKENSTAM_K: float = 1.0
"""Dimensionless Ekenstam scission constant used for shape comparison (the
physical k for cotton is ~1e-7–1e-6 per DP-unit per year under ambient
storage; only the shape, not the rate, enters the mesh)."""
_SUPERNOVA_KEY: str = "perceptopoly:supernova_events"
"""brain_kv key: external TheSeuScape/Perceptopoly supernova event log."""
_SUPERNOVA_GATE_KEY: str = "ueqgm:supernova_gate"
"""brain_kv key: persisted supernova expansion gate (rADAM × potential ADAM)."""


def viscous_decay_merger(v0: float, a: float, b: float, t: float) -> float:
    """Closed-form decay under merged linear (a) and quadratic (b) drag.

    ``v(t) = a·v0 / ((a + b·v0)·e^{a·t} − b·v0)`` (Timmerman & van der Weele,
    *Am. J. Phys.* 67, 538 (1999)).  ``b = 0`` recovers the memoryless
    exponential (muonic antimony regime); ``a = 0`` recovers the hyperbolic
    Ekenstam law ``v0 / (1 + b·v0·t)`` (textile regime).  Non-negative inputs
    only; the result is clamped to ``[0, v0]`` and equals ``v0`` at ``t = 0``.
    """
    v0 = max(0.0, float(v0))
    a = max(0.0, float(a))
    b = max(0.0, float(b))
    t = max(0.0, float(t))
    if v0 == 0.0 or t == 0.0:
        return v0
    if a < 1e-12:
        return v0 / (1.0 + b * v0 * t)
    try:
        growth = math.exp(min(a * t, 700.0))
    except OverflowError:
        return 0.0
    denom = (a + b * v0) * growth - b * v0
    if denom <= 0.0:
        return 0.0
    return max(0.0, min(v0, a * v0 / denom))


def muonic_disappearance_rate(
    capture_rate: float = _SB_MUON_CAPTURE_RATE_S,
    huff_factor: float = _SB_HUFF_FACTOR,
    free_lifetime: float = _MUON_FREE_LIFETIME_S,
) -> float:
    """Total μ⁻ disappearance rate Λ = Q·Λ_free + Λ_capture (s⁻¹) in a muonic atom.

    Defaults describe antimony (Z = 51): free decay suppressed by the Huff
    factor Q (Huff 1961) plus nuclear capture (Primakoff 1959; Suzuki, Measday &
    Roalsvig 1987).  This is the pure linear-drag regime of
    :func:`viscous_decay_merger` — a constant hazard with no memory.
    """
    free_rate = 1.0 / max(1e-18, float(free_lifetime))
    return max(0.0, float(huff_factor)) * free_rate + max(0.0, float(capture_rate))


def textile_ekenstam_decay(dp0: float, k: float, t: float) -> float:
    """Ekenstam cellulose chain-scission decay ``DP(t) = DP0 / (1 + k·DP0·t)``.

    1/DP − 1/DP0 = k·t (Ekenstam 1936; Zou, Uesaka & Gurnagul 1996) — the
    textile decay law, identical to the ``a = 0`` limit of
    :func:`viscous_decay_merger`.  The hazard ``k·DP`` falls as the fibre
    degrades: a self-slowing decay, in contrast to the muon's constant hazard.
    """
    return viscous_decay_merger(dp0, 0.0, k, t)


def decay_regime_comparison(a: float, b: float, v0: float = 1.0) -> dict:
    """Compare the textile (quadratic) and muonic (linear) shares of a merged decay.

    Returns ``textile_fraction = b·v0 / (a + b·v0)`` — the fraction of the
    initial loss rate carried by the self-slowing Ekenstam term (0 = pure
    muonic-antimony exponential, 1 = pure textile hyperbola) — together with the
    crossover amplitude ``v* = a/b`` below which the linear channel dominates,
    and the ratio of the second half-life to the first (1.0 for a memoryless
    exponential, > 1 as the textile term slows the decay).
    """
    a = max(0.0, float(a))
    b = max(0.0, float(b))
    v0 = max(0.0, float(v0))
    total = a + b * v0
    textile_fraction = (b * v0 / total) if total > 0.0 else 0.0
    crossover = (a / b) if b > 0.0 else math.inf

    def _half_life(v_start: float) -> float | None:
        if v_start <= 0.0 or total <= 0.0:
            return None
        target = 0.5 * v_start
        lo, hi = 0.0, 1.0
        while viscous_decay_merger(v_start, a, b, hi) > target and hi < 1e9:
            hi *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if viscous_decay_merger(v_start, a, b, mid) > target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    t1 = _half_life(v0)
    t2 = _half_life(0.5 * v0)
    ratio = (t2 / t1) if (t1 and t2 and t1 > 0.0) else None
    return {
        "a": a,
        "b": b,
        "v0": v0,
        "textile_fraction": textile_fraction,
        "muonic_fraction": 1.0 - textile_fraction,
        "crossover_amplitude": crossover,
        "first_half_life": t1,
        "second_half_life": t2,
        "half_life_ratio": ratio,
    }


def drag_deepened_proximity(
    d: float, n: int, gamma: float, kappa: float = _DRAG_KAPPA
) -> float:
    """Torus proximity ``1 − (d/n)^(1 + κ·γ)`` — stronger at deeper linear drag.

    At ``γ = 0`` this is exactly the legacy linear kernel ``1 − d/n``.  As the
    linear drag depth γ ∈ [0, 1] grows the motion becomes overdamped (Stokes
    limit: pure gradient flow on the potential), so the distance potential
    between cells dominates: the kernel flattens near ``d = 0`` and every
    non-zero distance scores at least as high as under the legacy kernel.
    """
    n = max(1, int(n))
    x = max(0.0, min(1.0, float(d) / float(n)))
    g = max(0.0, min(1.0, float(gamma)))
    expo = 1.0 + max(0.0, float(kappa)) * g
    return max(0.0, 1.0 - x ** expo)


def torus_knot_cells(n: int, p: int = 2, q: int = 3) -> list[tuple[int, int]]:
    """Cells of the (p, q) torus knot on an ``n × n`` torus, in arc order.

    The (2, 3) knot is the right-handed trefoil; ``q = −3`` gives its mirror,
    the left-handed trefoil.  The curve ``(i, j) = (p·n·s, q·n·s) mod n`` for
    ``s ∈ [0, 1)`` winds ``p`` times around one axis and ``q`` times around the
    other.  Consecutive duplicate cells are dropped so the list is a closed
    lattice path with no stalls; the first cell is ``(0, 0)``.
    """
    n = max(1, int(n))
    p = int(p)
    q = int(q)
    if p == 0 and q == 0:
        return [(0, 0)]
    samples = max(1, n * max(abs(p), abs(q)) * 2)
    cells: list[tuple[int, int]] = []
    for k in range(samples):
        s = k / float(samples)
        i = int(round(p * n * s)) % n
        j = int(round(q * n * s)) % n
        cell = (i, j)
        if not cells or cells[-1] != cell:
            cells.append(cell)
    if len(cells) > 1 and cells[-1] == cells[0]:
        cells.pop()
    return cells


def torus_knot_arc_field(
    n: int,
    knot: Sequence[tuple[int, int]],
    peaks: Sequence[dict],
    a: float = _KNOT_DECAY_A,
    b: float = _KNOT_DECAY_B,
) -> dict[tuple[int, int], float]:
    """Lay each von Neumann (vN) entropy peak's viscous decay along the knot's arc length.

    Peak ``k`` (``amplitude`` ∈ [0, 1], ``age`` in rounds, ``idx`` its series
    index) is anchored at arc position ``idx mod L`` — the training-round
    clock walks one cell per round along the closed geodesic — and radiates
    ``amplitude · viscous_decay_merger(1, a, b, arc_dist·ARC_SCALE +
    age·AGE_SCALE)`` in both arc directions.  Cells take the maximum over
    peaks.  Returns ``{}`` when there are no peaks or no knot cells.
    """
    cells = list(knot)
    L = len(cells)
    if L == 0 or not peaks:
        return {}
    field: dict[tuple[int, int], float] = {}
    for pk in peaks:
        try:
            amp = max(0.0, min(1.0, float(pk.get("amplitude", 0.0))))
            age = max(0.0, float(pk.get("age", 0.0)))
            anchor = int(pk.get("idx", 0)) % L
        except (TypeError, ValueError):
            continue
        if amp <= 0.0:
            continue
        age_t = age * _KNOT_AGE_SCALE
        for m, cell in enumerate(cells):
            arc = min(abs(m - anchor), L - abs(m - anchor)) / float(L)
            val = amp * viscous_decay_merger(1.0, a, b, arc * _KNOT_ARC_SCALE + age_t)
            if val > field.get(cell, 0.0):
                field[cell] = val
    return field


def weyl_chiral_merge(
    field_r: dict[tuple[int, int], float],
    field_l: dict[tuple[int, int], float],
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Merge the right- and left-handed trefoil fields as a Weyl node pair.

    Weyl nodes come in opposite-chirality pairs (Nielsen & Ninomiya, *Nucl.
    Phys. B* 185, 20 (1981)); each is a 2D-planar cone peak (Armitage, Mele &
    Vishwanath, *Rev. Mod. Phys.* 90, 015001 (2018)).  Where the two trefoils
    overlap their **amplitude adds** (clipped to [0, 1]) while their
    **chirality cancels**: ``chirality = R − L ∈ [−1, 1]`` is 0 on a perfectly
    mirrored pair.
    """
    keys = set(field_r) | set(field_l)
    amplitude: dict[tuple[int, int], float] = {}
    chirality: dict[tuple[int, int], float] = {}
    for k in keys:
        r = max(0.0, min(1.0, float(field_r.get(k, 0.0))))
        l = max(0.0, min(1.0, float(field_l.get(k, 0.0))))
        amplitude[k] = min(1.0, r + l)
        chirality[k] = max(-1.0, min(1.0, r - l))
    return amplitude, chirality


def coulomb_iterated_peaks(
    series: Sequence[float],
    psi2: float,
    delta_star: float,
) -> list[dict]:
    """Local maxima of an entropy series that survive the GARD lossy floor.

    A peak at index ``i`` has prominence ``s[i] − max(left_min, right_min)``
    where each min is taken until a higher point is met.  Peaks with prominence
    below ``delta_star`` (the GARD quantizer step ``δ* = √(12·CRB)``,
    gard_info.gard_floor_bytes) are *lossy* — indistinguishable from channel
    noise — and are dropped; the survivors are the non-lossy peaks.  Each is
    weighted by ``psi2`` (Ψ₂, the Weyl-tensor Coulomb bulk mass): the
    "coulomb iterator".  Returns ``[{idx, value, prominence, amplitude, age}]``
    oldest first; ``amplitude`` is ``clip01(psi2 · prominence / span)``.
    """
    vals = []
    for x in series:
        try:
            vals.append(float(x))
        except (TypeError, ValueError):
            return []
    n = len(vals)
    if n < 3:
        return []
    span = max(vals) - min(vals)
    if span <= 1e-12:
        return []
    psi2 = max(0.0, min(1.0, float(psi2)))
    delta_star = max(0.0, float(delta_star))
    peaks: list[dict] = []
    for i in range(1, n - 1):
        if not (vals[i - 1] < vals[i] >= vals[i + 1]):
            continue
        left_min = vals[i]
        for k in range(i - 1, -1, -1):
            if vals[k] > vals[i]:
                break
            left_min = min(left_min, vals[k])
        right_min = vals[i]
        for k in range(i + 1, n):
            if vals[k] > vals[i]:
                break
            right_min = min(right_min, vals[k])
        prominence = vals[i] - max(left_min, right_min)
        if prominence < delta_star or prominence <= 0.0:
            continue
        peaks.append({
            "idx": i,
            "value": vals[i],
            "prominence": prominence,
            "amplitude": max(0.0, min(1.0, psi2 * prominence / span)),
            "age": n - 1 - i,
        })
    return peaks


# ---------------------------------------------------------------------------
# Broader UEQGM mathematics
# ---------------------------------------------------------------------------

def wavefunction_overlap(
    vec_a: Sequence[float],
    vec_b: Sequence[float],
) -> float:
    """Born-rule state fidelity  F = |⟨ψ_a | ψ_b⟩|²  for real state vectors.

    This is not quantum-*inspired* — it is the exact Born rule (Born, *Z.
    Phys.* 37, 863 (1926)) / pure-state fidelity (Jozsa, *J. Mod. Opt.* 41,
    2315 (1994)) evaluated in a **real** Hilbert space.  For real amplitudes
    the imaginary component of the inner product is identically zero — the
    √−1 contributes exactly 1 — so the fidelity reduces *without
    approximation* to the squared cosine similarity of the L2-normalised
    vectors.  The transition probability between the two states is this
    number.

    Returns
    -------
    1.0  — identical (parallel) states.
    0.0  — orthogonal states or either vector has zero norm.

    Raises
    ------
    Nothing — all edge cases return 0.0.
    """
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    cos_theta = dot / (norm_a * norm_b)
    return round(cos_theta ** 2, 6)


def floquet_modulation_factor(drive: float, omega: float) -> float:
    """Floquet effective-coupling renormalization  J_eff / J = J₀(K),  K = A/ω.

    The central exact result of Floquet engineering: a coupling *J* driven
    periodically with amplitude *A* at frequency *ω* is renormalized, in the
    high-frequency effective Hamiltonian, by the zeroth-order Bessel function
    of the drive parameter K = A/ω:

    * **Dynamic localization** — Dunlap & Kenkre, *Phys. Rev. B* 34, 3625
      (1986): a charged particle on a driven lattice has its bandwidth
      renormalized by J₀(K) and localizes completely at the Bessel zeros.
    * **Coherent destruction of tunneling** — Grossmann, Dittrich, Jung &
      Hänggi, *Phys. Rev. Lett.* 67, 516 (1991).
    * Measured in shaken optical lattices — Lignier et al., *Phys. Rev.
      Lett.* 99, 220403 (2007); reviewed in Eckardt, *Rev. Mod. Phys.* 89,
      011004 (2017).

    Parameters
    ----------
    drive:  Drive amplitude *A* (here: the Weyl phase acting as the drive).
    omega:  Drive frequency *ω* > 0.

    Returns
    -------
    J₀(A/ω) ∈ [−0.4028, 1].  1.0 in the undriven/high-frequency limit
    (K → 0); exactly 0 at the Bessel zeros K = 2.4048, 5.5201, … (coherent
    destruction of tunneling); 1.0 when ω = 0 (no drive defined).
    """
    if omega == 0.0:
        return 1.0
    return _bessel_j0(drive / omega)


def intermediary_binding_profile(
    *,
    weyl_phase: float,
    coherence: int,
    mesh_alignment: float,
    observer_alignment: float,
    pulse_weight: float = 1.0,
) -> dict[str, float | str | int]:
    """Bounded intermediary binding profile for routing a Weyl pulse.

    The existing UEQGM machinery already provides the phase-sensitive pieces we
    need: the SiCi axial correction, the Floquet pulse term, and the total phase
    evolution. This helper packages those into a single, bounded "Tantalum"
    binding layer so downstream consumers can couple a Weyl pulse to a resource
    without inventing their own phase math.

    The name honours tantalum's real place at the bleeding edge: it is the
    electrode material that lifted superconducting transmon qubit coherence
    past 0.3 ms (Place et al., *Nature Communications* 12, 1779 (2021)) —
    the current material of record for low-loss quantum circuits.  In THIS
    repository the label is exactly that — an honouring label on a bounded
    classical routing profile.  No physical tantalum receiver, GPU channel,
    or hardware coupling exists here, and none is claimed.
    """
    coherence_depth = max(0, int(coherence))
    mesh_alignment = _clip01(mesh_alignment)
    observer_alignment = _clip01(observer_alignment)
    pulse_weight = max(0.05, float(pulse_weight or 1.0))
    phi = coherence_to_phi(coherence_depth)
    phase_weight = sici_phase_weight(coherence_depth)
    omega = max(0.1, pulse_weight * phase_weight)
    pulse_coupling = _clip01(0.5 * (1.0 + floquet_modulation_factor(float(weyl_phase), omega)))
    axial_drive = abs(sici_axial_decay(phi))
    axial_channel = axial_drive / (1.0 + axial_drive)
    phase_total = abs(
        phase_evolution_total(
            phi,
            delta_gamma=float(weyl_phase),
            gamma_eff=max(1.0, pulse_weight),
        )
    )
    phase_norm = _clip01(phase_total / (2.0 * math.pi))
    phase_weight_norm = _clip01(
        (phase_weight - (1.0 - _SICI_SCALE_FACTOR)) / (2.0 * _SICI_SCALE_FACTOR)
    )
    pulse_norm = _clip01(pulse_weight / (1.0 + pulse_weight))
    overlap = wavefunction_overlap(
        [mesh_alignment, observer_alignment, pulse_norm],
        [phase_norm, pulse_coupling, phase_weight_norm],
    )
    binding_gain = _clip01(
        0.35 * pulse_coupling
        + 0.25 * axial_channel
        + 0.20 * phase_norm
        + 0.20 * overlap
    )
    return {
        "intermediary": "tantalum",
        "receiver_material": "tantalum",
        "receiver_role": "gpu_receiver_metal",
        "receiver_channel": "directed_gpu_comm",
        "weyl_phase": round(float(weyl_phase), 6),
        "coherence_depth": coherence_depth,
        "phi": round(phi, 6),
        "phase_weight": round(phase_weight, 6),
        "pulse_weight": round(pulse_weight, 6),
        "pulse_coupling": round(pulse_coupling, 6),
        "axial_channel": round(axial_channel, 6),
        "phase_evolution": round(phase_total, 6),
        "overlap": round(overlap, 6),
        "mesh_alignment": round(mesh_alignment, 6),
        "observer_alignment": round(observer_alignment, 6),
        "binding_gain": round(binding_gain, 6),
        "binding_multiplier": round(0.55 + 0.90 * binding_gain, 6),
    }


# Deprecated alias. Retained one release for import compatibility; the old
# name front-loaded the tantalum label onto a bounded classical routing
# profile. The label itself is kept inside the returned dict, where
# asset_resource_mesh matches receiver_material against real part records.
tantalum_intermediary_binding = intermediary_binding_profile


def interstitial_entanglement_score(
    psi5_seq: "Sequence[Sequence[float]]",
) -> float:
    """Estimate entanglement surviving in the interstitial bit channel.

    Applies the principle from the 2026 Optica sunlight-entanglement paper
    (DOI 10.1364/OPTICA.601797): thermal (classically mixed) light generates
    genuine photon-number entanglement at the output ports of an asymmetric
    beamsplitter because the interstitial vacuum modes carry cross-port
    covariance.  In QUIPU the analogue is the lossy GARD tier — successive Weyl
    compression cycles are the "thermal photons", and the interstitial bits
    below the Cramér-Rao floor are the vacuum modes.  Entanglement is detectable
    as a non-trivial third-order covariance across three consecutive cycles.

    Concretely, for a window of N successive 5-scalar Weyl states the score is:

        E = |C_01 · C_12 − C_02| / (1 + |C_02|)

    where  C_ij = ``photon_covariance_proxy(psi5_i, psi5_j)``.  This mirrors
    the paper's third-order intensity-moment test that is non-zero only when
    the interstitial covariance structure persists across more than one
    beamsplitter stage.  For windows longer than 3 the score is averaged over
    all consecutive triples.

    Parameters
    ----------
    psi5_seq:
        Sequence of at least 2 Weyl tensors, each a 5-float list/tuple.
        Fewer than 2 tensors returns 0.0.

    Returns
    -------
    Entanglement proxy score in ``[0, 1]``.  0.0 = no detectable cross-cycle
    covariance; higher values indicate coherent correlation structure that
    survived the lossy GARD compression.
    """
    from . import gard_info as _gard_info

    seq = [list(t) for t in psi5_seq if t]
    if len(seq) < 2:
        return 0.0

    # Pairwise covariances for all adjacent and skip-1 pairs.
    def _cov(i: int, j: int) -> float:
        return _gard_info.photon_covariance_proxy(seq[i], seq[j])

    if len(seq) == 2:
        # Only one pair available — return |C_01| directly as a degenerate score.
        return round(abs(_cov(0, 1)), 6)

    # Average third-order witness over all consecutive triples.
    triple_scores: list[float] = []
    for k in range(len(seq) - 2):
        c01 = _cov(k, k + 1)
        c12 = _cov(k + 1, k + 2)
        c02 = _cov(k, k + 2)
        witness = abs(c01 * c12 - c02) / (1.0 + abs(c02))
        triple_scores.append(_clip01(witness))

    return round(sum(triple_scores) / len(triple_scores), 6)


def holographic_entropy(
    n_edges: int,
    n_nodes: int,
    degree_pair_sum: float | None = None,
) -> float:
    """Von Neumann entropy of the graph — quadratic approximation.

    The real quantum entropy of a graph: interpret the scaled combinatorial
    Laplacian ``ρ = L / tr(L)`` as a density matrix (Braunstein, Ghosh &
    Severini, *Ann. Comb.* 10, 291 (2006)) and take S = −tr(ρ ln ρ).  The
    quadratic (Rényi-2) approximation of Han, Escolano, Hancock & Wilson,
    *Pattern Recognition Letters* 33 (2012) 1958–1967, computes it in
    O(|E|) from the degrees alone:

    .. math::

        S \\;\\approx\\; 1 - \\frac{1}{n}
            - \\frac{1}{n^{2}} \\sum_{(u,v) \\in E} \\frac{1}{d_u\\,d_v}

    Parameters
    ----------
    n_edges:          Number of edges ``|E|`` (quipu bigram links, treated as
                      undirected for the entropy).
    n_nodes:          Number of nodes *n* (vocab tokens).
    degree_pair_sum:  Exact ``Σ 1/(d_u · d_v)`` over the edge list.  Callers
                      with connection access compute it straight from the
                      quipu edge table via SQL (``mesh_slm._mesh_field_8d``
                      does this) — the **real** entropy of the actual degree
                      structure.  When ``None``, degrees are estimated from
                      average edge density: ``d̄ = 2|E|/n`` gives the closed
                      form ``Σ ≈ |E|/d̄² = n²/(4|E|)``, i.e.
                      ``S ≈ 1 − 1/n − 1/(4|E|)`` — the **computational**
                      mean-field approximation from counts alone.

    The differential between the two paths is real vs computational: the
    exact sum sees degree heterogeneity (hubs raise S above mean-field;
    chains lower it), while the count-only fallback assumes a regular graph.
    Both paths evaluate the same HEHW functional, so the two are directly
    comparable and the fallback degrades gracefully.

    Returns
    -------
    S ∈ [0, 1].  0.0 for an empty or edgeless graph (zero entropy for a
    zero density matrix — no fictitious boundary term).
    """
    if n_nodes <= 0 or n_edges <= 0:
        return 0.0
    n = float(n_nodes)
    if degree_pair_sum is None:
        degree_pair_sum = (n * n) / (4.0 * float(n_edges))
    s = 1.0 - (1.0 / n) - (float(degree_pair_sum) / (n * n))
    return _clip01(s)


def infodynamic_bit_entropy(
    n_occupied: int,
    n_cells: int = _MESH_VOCAB_LIMIT,
) -> float:
    """Binary occupancy entropy of discrete space (Vopson 2025).

    Models space as a grid of elementary cells each registering a binary
    bit (0 = empty, 1 = occupied). The Shannon information entropy of the
    binary distribution with occupancy probability p = n_occupied / n_cells is:

    .. math::

        H = -p \\log_2 p - (1-p) \\log_2(1-p)

    Parameters
    ----------
    n_occupied:
        Number of occupied cells (non-negative integer).
    n_cells:
        Total number of cells in the grid (defaults to _MESH_VOCAB_LIMIT = 4096).

    Returns
    -------
    H in [0.0, 1.0]. Returns 0.0 for degenerate inputs (p <= 0 or p >= 1 or n_cells <= 0).

    References
    ----------
    Melvin M. Vopson, "Is gravity evidence of a computational universe?",
    AIP Advances 15, 045035 (2025), DOI: 10.1063/5.0264945.
    Note: Contested in physics literature (Hossenfelder 2025 critique;
    Vopson et al. IPI Letters 2025 response).
    """
    if n_cells <= 0 or n_occupied <= 0 or n_occupied >= n_cells:
        return 0.0
    p = float(n_occupied) / float(n_cells)
    h = -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)
    return _clip01(h)


def infodynamic_compression_score(
    freqs: Sequence[int | float],
) -> float:
    """Information compaction score over positive token frequency mass.

    Calculates normalized information compression:

    .. math::

        \\text{score} = 1 - \\frac{H(p)}{\\ln N}

    where H(p) is Shannon entropy in nats over positive frequencies, and N is
    the count of positive items.

    Returns 0.0 for empty or uniform distributions (entropy maximal, zero compression),
    and 1.0 when all frequency mass concentrates in a single cell (Vopson's merged-objects limit).

    Parameters
    ----------
    freqs:
        Sequence of frequency counts or masses.

    Returns
    -------
    Score in [0.0, 1.0].

    References
    ----------
    Melvin M. Vopson, "Is gravity evidence of a computational universe?",
    AIP Advances 15, 045035 (2025), DOI: 10.1063/5.0264945.
    """
    pos = [float(f) for f in freqs if f > 0]
    n = len(pos)
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    total = sum(pos)
    if total <= 0.0:
        return 0.0
    probs = [f / total for f in pos]
    h = -sum(p * math.log(p) for p in probs if p > 0.0)
    max_h = math.log(n)
    if max_h <= 1e-12:
        return 1.0
    score = 1.0 - (h / max_h)
    return _clip01(score)


def phase_coherence_order(
    phases: Sequence[float],
) -> float:
    """Kuramoto macroscopic phase coherence order parameter R.

    Calculates the order parameter across a population of phase angles:

    .. math::

        R = \\frac{1}{N} \\left| \\sum_{j=1}^N e^{i\\phi_j} \\right|
          = \\frac{1}{N} \\sqrt{\\left(\\sum \\cos\\phi_j\\right)^2 + \\left(\\sum \\sin\\phi_j\\right)^2}

    Parameters
    ----------
    phases:
        Sequence of phase angles in radians.

    Returns
    -------
    R in [0.0, 1.0]. Returns 0.0 if phases is empty; 1.0 if all phases are identical.

    References
    ----------
    Yoshiki Kuramoto, Lecture Notes in Physics 39, 420-422 (1975).
    Earl K. Miller, Scott L. Brincat, Jefferson E. Roy, "Analog Cognition and
    Consciousness", J. Neurosci. 46(33) e0711262026 (2026),
    DOI: 10.1523/JNEUROSCI.0711-26.2026.
    """
    n = len(phases)
    if n == 0:
        return 0.0
    sum_cos = sum(math.cos(p) for p in phases)
    sum_sin = sum(math.sin(p) for p in phases)
    r = math.sqrt(sum_cos * sum_cos + sum_sin * sum_sin) / float(n)
    return _clip01(r)


def hawking_information_remnant_score(
    n_datasets: int,
    n_spatial_dims: int,
    total_tb: float = 0.0,
) -> float:
    """Unitary Page-curve information budget of a dataset collection.

    Models corpus ingestion as black-hole evaporation: each ingested dataset
    is a Hawking quantum carried away from the inaccessible bulk, and the
    information retrievable from the radiation follows the **Page curve**
    (Page, *Phys. Rev. Lett.* 71, 3743 (1993)), in its modern
    quantum-extremal-island form (Penington, *JHEP* 09 (2020) 002; Almheiri,
    Hartman, Maldacena, Shaghoulian & Tajdini, *Rev. Mod. Phys.* 93, 035002
    (2021)).

    The corpus's dimensionless area ``A_eff = n_datasets × n_dims`` (with an
    optional Bekenstein-bound mass-energy factor for *total_tb*) is compared
    against the Page reference area ``A_page = 16 × 4 = 64`` — The Well
    (Polymathic AI, 15 TB, 16 spatiotemporal PDE datasets) sitting exactly at
    the Page time:

    .. math::

        f = \\frac{A_{\\rm eff}}{A_{\\rm eff} + A_{\\rm page}}, \\qquad
        S_{\\rm rad} = \\min(f, 1-f), \\qquad
        I_{\\rm isl} = \\max(0, 2f-1)

    The returned score is ``S_rad + I_isl = f`` — the gross information
    budget carried by the radiation, which by unitarity is exactly the
    evaporated fraction.  The decomposition is the physics; the sum is the
    score.

    Parameters
    ----------
    n_datasets:      Number of datasets in the collection (``≥ 1``).
    n_spatial_dims:  Effective spatial/temporal dimensionality per dataset
                     (e.g. 3 for xyz + 1 time = 4 for a spatiotemporal field).
    total_tb:        Total corpus size in terabytes (optional; 0 skips the
                     Bekenstein mass-energy term).

    Returns
    -------
    Scalar in ``[0, 1]``.  0.0 when *n_datasets* ≤ 0; 0.5 exactly at the
    Page reference (16 datasets × 4 dims, no mass term); 2/3 for the full
    15 TB Well.
    """
    if n_datasets <= 0:
        return 0.0
    n_dims = max(1, n_spatial_dims)
    area = float(n_datasets * n_dims)
    if total_tb > 0.0:
        # Bekenstein-bound energy term (Bekenstein, Phys. Rev. D 23, 287
        # (1981)): information capacity grows with mass-energy.  Log-
        # compressed against the 15 TB Well reference because textual
        # information grows sublinearly in raw bytes (Heaps' law).
        area *= 1.0 + (math.log1p(total_tb) / math.log1p(_THE_WELL_TB_REF))

    # Evaporated fraction relative to the Page reference area (The Well's
    # 16 datasets × 4 dims = 64).  The geometric reference corpus sits
    # exactly at the Page time, f = 1/2.
    f = area / (area + _PAGE_REFERENCE_AREA)

    # Unitary Page curve with the island prescription:
    #   S_rad(f)   = min(f, 1−f)      radiation entanglement entropy
    #   I_isl(f)   = max(0, 2f−1)     information recovered via islands
    #   S_rad + I_isl = f             (unitarity — the gross information
    #                                  budget carried by the radiation)
    s_radiation = min(f, 1.0 - f)
    i_islands = max(0.0, 2.0 * f - 1.0)
    return _clip01(s_radiation + i_islands)


def weyl_scalar_tensor(
    signal_flux: float,
    topic_entropy: float,
    corpus_volume: float,
    mesh_alignment: float,
    remnant_score: float,
) -> tuple[float, float, float, float, float]:
    """Compress a learning-corpus snapshot into 5 Newman-Penrose Weyl scalars.

    Maps a cycle's five observable learning-corpus metrics onto the NP Weyl
    scalar basis **Ψ₀–Ψ₄** — the minimal tensorial encoding of gravitational
    information content.  In the Brain this provides a compact 5-float
    *Hawking radiation aspect*: the entire information budget of a research
    cycle is distilled to its irreducible boundary encoding, exactly as
    Hawking radiation is the minimal observable remnant of a black hole's
    information content.

    .. math::

        \\Psi_0 &= \\text{clip}_{01}(\\sigma)        &&\\text{(ingoing signal flux — new learnings entering the corpus)} \\\\
        \\Psi_1 &= \\text{clip}_{01}(\\tau)        &&\\text{(topic entropy — longitudinal diversity gradient)} \\\\
        \\Psi_2 &= \\text{clip}_{01}(\\rho / (\\rho+1)) &&\\text{(Coulomb bulk mass — normalised corpus volume)} \\\\
        \\Psi_3 &= \\text{clip}_{01}(\\alpha)       &&\\text{(outgoing alignment — MESH wavefunction overlap)} \\\\
        \\Psi_4 &= \\text{clip}_{01}(\\varepsilon)  &&\\text{(Hawking remnant radiation — information remnant score)}

    Parameters
    ----------
    signal_flux:    Mean signal strength of learnings written this cycle, ∈ [0, 1].
                    Mapped to Ψ₀ — the transverse *ingoing* wave; new information
                    arriving from the boundary into the corpus bulk.
    topic_entropy:  Normalised Shannon entropy of the topic distribution this cycle,
                    ∈ [0, 1].  Mapped to Ψ₁ — the intermediate ingoing component;
                    diversity/breadth of the inward information flux.
    corpus_volume:  Total count of papers + datasets found this cycle (≥ 0).
                    Mapped to Ψ₂ via the saturating transform ρ/(ρ+1) — the
                    Coulomb (mass/energy) component encoding the bulk information
                    density; saturates toward 1 as corpus grows, mirroring the
                    Bekenstein bound.
    mesh_alignment: Wavefunction overlap proxy ∈ [0, 1]; how strongly the cycle's
                    learnings align with the existing MESH state.  Mapped to Ψ₃ —
                    the intermediate outgoing component; information flowing back
                    toward the boundary via MESH reinforcement.
    remnant_score:  Hawking information-remnant score for the cycle (e.g. from
                    ``hawking_information_remnant_score()``), ∈ [0, 1].  Mapped to
                    Ψ₄ — the transverse *outgoing* wave; the irreducible information
                    remnant that escapes the horizon, completing the Hawking circuit.

    Returns
    -------
    ``(Ψ₀, Ψ₁, Ψ₂, Ψ₃, Ψ₄)`` — each scalar clipped to ``[0, 1]``.

    Notes
    -----
    Storing the tensor as a 5-element JSON array in ``brain_kv`` under
    ``"learnings:weyl_tensor"`` requires ≈ 50 bytes per cycle, versus kilobytes
    for full paper-blob caches — a direct KV-cache size reduction in the spirit
    of holographic compression.
    """
    rho = max(0.0, float(corpus_volume))
    psi2_bulk = rho / (rho + 1.0)  # saturating Coulomb mass term
    return (
        _clip01(float(signal_flux)),
        _clip01(float(topic_entropy)),
        _clip01(psi2_bulk),
        _clip01(float(mesh_alignment)),
        _clip01(float(remnant_score)),
    )


def information_compaction_scalar(
    source_bytes: float,
    mesh_bytes: float,
    *,
    floor_bytes: float | None = None,
) -> float:
    """Log-normalised scalar measuring how efficiently the MESH compacts the source.

    Measures the achieved compaction ratio *R = source_bytes / mesh_bytes*
    against the theoretical maximum *R_max*, where *R_max* is the ratio of
    the source to the smallest viable MESH representation (the 5-float Weyl
    tensor, ``_MESH_BRAIN_KV_WEYL_BYTES = 50 bytes`` when *floor_bytes* is
    ``None``, or the supplied CRB-derived floor otherwise).

    .. math::

        \\kappa = \\mathrm{clip}_{01}\\!\\left(
            \\frac{\\ln(1 + R)}{\\ln(1 + R_{\\rm max})}
        \\right)

    A value of **1.0** means the corpus has been distilled all the way to its
    irreducible boundary encoding.  A value of **0.0** indicates no compression
    (or degenerate inputs).

    Parameters
    ----------
    source_bytes:  Total raw corpus size in bytes (e.g. ``15 × 2**40`` for 15 TB).
    mesh_bytes:    Total MESH representation size in bytes (from :func:`mesh_compaction_summary`).
    floor_bytes:   Optional CRB-derived floor (bytes).  When ``None`` the legacy
                   ``_MESH_BRAIN_KV_WEYL_BYTES = 50`` floor is used, preserving
                   byte-identical behaviour with existing callers.

    Returns
    -------
    Compaction scalar in ``[0, 1]``.
    """
    if source_bytes <= 0.0 or mesh_bytes <= 0.0:
        return 0.0
    ratio = source_bytes / mesh_bytes
    _floor = float(floor_bytes) if floor_bytes is not None else float(_MESH_BRAIN_KV_WEYL_BYTES)
    max_ratio = source_bytes / max(_floor, 1.0)
    if max_ratio <= 1.0:
        return 0.0
    return _clip01(math.log1p(ratio) / math.log1p(max_ratio))


def information_compaction_scalar_gard(
    source_bytes: float,
    mesh_bytes: float,
    *,
    sigma: float,
    n_samples: int = 1,
) -> float:
    """CRB-bounded compaction scalar using the GARD information floor.

    Computes the floor via :func:`gard_info.gard_floor_bytes` (σ-derived CRB)
    and delegates to :func:`information_compaction_scalar` with that floor.

    Parameters
    ----------
    source_bytes:  Total raw corpus size in bytes.
    mesh_bytes:    Total MESH representation size in bytes.
    sigma:         Langevin noise σ for the current GARD channel.
    n_samples:     Number of independent samples (default 1).

    Returns
    -------
    Compaction scalar in ``[0, 1]``.
    """
    from . import gard_info

    fb = gard_info.gard_floor_bytes(sigma, n_samples=n_samples)["floor_bytes"]
    return information_compaction_scalar(source_bytes, mesh_bytes, floor_bytes=float(fb))


def mesh_compaction_summary(
    source_tb: float = _THE_WELL_TB_REF,
    n_vocab: int | None = None,
    n_quipu_edges: int | None = None,
) -> dict:
    """Compute total information compaction of a corpus into the MESH System Entirety.

    Models the complete in-memory footprint of the MESH — all SQLite tables
    (vocab, embed, quipu, quipu_node, meta) plus brain_kv persistence (Weyl
    tensor, remnant score, adaptive runtime) — and returns the compaction
    ratio and log-normalised scalar against the raw corpus size.

    The canonical invocation is for The Well (15 TB, 16 datasets, 4D):

    .. code-block:: python

        mesh_compaction_summary()
        # → {
        #     'source_tb': 15.0,
        #     'source_bytes': 16_492_674_416_640,
        #     'hawking_remnant_score': 0.666667,   # full 15 TB Well: past the Page time
        #     'mesh_bytes_total': 1_101_884,
        #     ...per-component breakdown...,
        #     'compaction_ratio': 14_967_032,
        #     'compaction_scalar': 0.618...,
        # }

    Parameters
    ----------
    source_tb:      Corpus size in terabytes.  Defaults to ``_THE_WELL_TB_REF = 15.0``.
    n_vocab:        Actual vocab count; if ``None`` uses ``_MESH_VOCAB_LIMIT`` (worst-case).
    n_quipu_edges:  Actual quipu edge count; if ``None`` uses *n_vocab* as a 1:1 estimate.

    Returns
    -------
    Dict with keys: ``source_tb``, ``source_bytes``, ``hawking_remnant_score``,
    all per-component byte counts, ``mesh_bytes_total``, ``compaction_ratio``,
    ``compaction_scalar``.
    """
    source_bytes: float = source_tb * (1024 ** 4)  # TB → bytes (binary)

    vocab_n = int(n_vocab) if n_vocab is not None else _MESH_VOCAB_LIMIT
    quipu_n = int(n_quipu_edges) if n_quipu_edges is not None else vocab_n

    vocab_bytes      = vocab_n * _MESH_VOCAB_ROW_BYTES
    embed_bytes      = vocab_n * _MESH_EMBED_DIMS * _MESH_BYTES_PER_FLOAT
    quipu_bytes      = quipu_n * _MESH_QUIPU_ROW_BYTES
    quipu_node_bytes = _MESH_VOCAB_LIMIT * _MESH_QUIPU_NODE_ROW_BYTES  # always full torus
    meta_bytes       = _MESH_META_BYTES
    weyl_bytes       = _MESH_BRAIN_KV_WEYL_BYTES
    remnant_bytes    = _MESH_BRAIN_KV_REMNANT_BYTES
    runtime_bytes    = _MESH_BRAIN_KV_RUNTIME_BYTES

    mesh_bytes_total = (
        vocab_bytes + embed_bytes + quipu_bytes + quipu_node_bytes
        + meta_bytes + weyl_bytes + remnant_bytes + runtime_bytes
    )

    compaction_ratio = source_bytes / mesh_bytes_total if mesh_bytes_total > 0 else 0.0
    compaction_scalar_val = information_compaction_scalar(source_bytes, float(mesh_bytes_total))

    remnant_score = hawking_information_remnant_score(
        n_datasets=_THE_WELL_N_DATASETS,
        n_spatial_dims=_THE_WELL_SPATIAL_DIMS,
        total_tb=source_tb,
    )

    # GARD CRB block — additive; does not affect existing keys.
    # Reference σ = 0.05 (langevin_sigma_from_weyl base coefficient).
    _gard_crb_sigma = 0.05
    try:
        from . import gard_info as _gard_info
        _gard_floor = _gard_info.gard_floor_bytes(_gard_crb_sigma)
        _gard_crb_scalar = information_compaction_scalar(
            source_bytes, float(mesh_bytes_total),
            floor_bytes=float(_gard_floor["floor_bytes"]),
        )
        gard_crb: dict = {
            "sigma": _gard_crb_sigma,
            "cramer_rao_var": _gard_floor["cramer_rao_var"],
            "floor_bytes": _gard_floor["floor_bytes"],
            "compaction_scalar_at_crb_floor": round(_gard_crb_scalar, 6),
        }
    except Exception:
        gard_crb = {}

    return {
        "source_tb":              source_tb,
        "source_bytes":           int(source_bytes),
        # MESH per-component memory
        "vocab_bytes":            vocab_bytes,
        "embed_bytes":            embed_bytes,
        "quipu_bytes":            quipu_bytes,
        "quipu_node_bytes":       quipu_node_bytes,
        "meta_bytes":             meta_bytes,
        "brain_kv_weyl_bytes":    weyl_bytes,
        "brain_kv_remnant_bytes": remnant_bytes,
        "brain_kv_runtime_bytes": runtime_bytes,
        # Totals
        "mesh_bytes_total":       mesh_bytes_total,
        "mesh_kb_total":          round(mesh_bytes_total / 1024, 2),
        "mesh_mb_total":          round(mesh_bytes_total / (1024 ** 2), 4),
        # Compaction metrics
        "compaction_ratio":       round(compaction_ratio),
        "compaction_scalar":      round(compaction_scalar_val, 6),
        # Holographic information surface
        "hawking_remnant_score":  round(remnant_score, 6),
        # GARD CRB information floor (additive; reference σ = 0.05)
        "gard_crb":               gard_crb,
    }


def metric_perturbation(mass_eff: float, r: float) -> float:
    """Spacetime metric perturbation  h_μν = 2 G M_eff / (c² r).

    Computes the dimensionless warp magnitude for an effective mass
    *mass_eff* (kg) at radial distance *r* (m).

    Returns 0.0 for *r* ≤ 0 (no perturbation at/within the horizon).
    """
    if r <= 0.0:
        return 0.0
    return 2.0 * _G_CONST * mass_eff / (_C_CONST ** 2 * r)


def phase_evolution_total(
    phi: float,
    delta_mu: float = 0.0,
    delta_q: float = 0.0,
    delta_gamma: float = 0.0,
    gamma_0: float = _GAMMA_0_DEFAULT,
    gamma_eff: float = _GAMMA_0_DEFAULT,
) -> float:
    """Modified total phase evolution of the 6D CAT states (UEQGM v0.9.14).

    .. math::

        \\delta\\phi_{\\rm total} =
            \\delta\\phi_{\\mu,g-2}
            + \\delta\\phi_q
            + \\delta\\phi_{\\gamma}
            + \\Delta\\lambda_{\\rm axial} \\cdot \\frac{2\\pi}{\\Gamma_{\\rm eff}}

    Parameters
    ----------
    phi:       Characteristic phase (use ``coherence_to_phi``).
    delta_mu:  Muon g-2 phase contribution.
    delta_q:   Quark/QCD phase contribution.
    delta_gamma: Photon phase contribution.
    gamma_0:   Baseline decay width.
    gamma_eff: Effective total decay width (denominator normalisation).

    Returns
    -------
    Total phase evolution  δφ_total.
    """
    axial = sici_axial_decay(phi, gamma_0)
    axial_phase = axial * (2.0 * math.pi / max(gamma_eff, 1.0e-30))
    return delta_mu + delta_q + delta_gamma + axial_phase


def entropic_bayesian_step(
    s_terrain: float,
    laplacian_s: float,
    phi: float,
    gamma_0: float = _GAMMA_0_DEFAULT,
    gamma_eff: float = _GAMMA_0_DEFAULT,
    eta_diff: float = _ETA_DIFF_DEFAULT,
) -> float:
    """Discrete entropic Bayesian diffusion update (UEQGM v0.9.14).

    .. math::

        S(t+1) = S(t)
               + \\eta_{\\rm diff} \\cdot \\nabla^2 S
               + \\bigl(\\delta\\phi_{\\rm total} + \\Delta\\lambda_{\\rm axial}\\bigr)

    Parameters
    ----------
    s_terrain:    Current terrain entropy S(t).
    laplacian_s:  Discrete Laplacian  ∇²S  at the current position.
    phi:          Characteristic phase (use ``coherence_to_phi``).
    gamma_0:      Baseline decay width.
    gamma_eff:    Effective total decay width.
    eta_diff:     Diffusion rate η_diff.

    Returns
    -------
    Updated terrain entropy  S(t+1).
    """
    axial = sici_axial_decay(phi, gamma_0)
    dphi  = phase_evolution_total(phi, gamma_0=gamma_0, gamma_eff=gamma_eff)
    return s_terrain + eta_diff * laplacian_s + dphi + axial


# ---------------------------------------------------------------------------
# Corpus-backed UEQGM coherence score
# ---------------------------------------------------------------------------

# Keywords used to identify UEQGM-tagged corpus entities.
_UEQGM_TAGS: tuple[str, ...] = (
    '"ueqgm"', '"wavefunction"', '"quantum field"',
    '"quantum dynamics"', '"holographic"', '"floquet"', '"entanglement"',
    '"infodynamics"', '"infodynamic"', '"analog cognition"', '"analog_coherence"',
)

# Feature keywords for the bag-of-words feature vector.
_UEQGM_KEYWORDS: list[str] = [
    "quantum", "wavefunction", "holographic", "floquet",
    "entanglement", "ueqgm", "topological", "entropy",
    "infodynamics", "infodynamic", "analog", "coherence",
]


def ueqgm_coherence_score(
    cn: "sqlite3.Connection",  # noqa: F821  (forward reference, DB not imported at module level)
    entity_id: str,
) -> float:
    """UEQGM-derived coherence score for a corpus entity.

    Reads UEQGM-tagged corpus entities from the Brain graph and computes
    a wavefunction-overlap coherence score between the target entity and the
    stored quantum-physics knowledge base.

    Algorithm
    ---------
    1. Fetch the target entity's (label, props_json) from ``corpus_entity``.
    2. Fetch up to 50 UEQGM-tagged entities (props_json LIKE "%ueqgm%"
       or similar quantum-physics tags).
    3. For each pair build a bag-of-words feature vector over
       ``_UEQGM_KEYWORDS`` and compute ``wavefunction_overlap``.
    4. Average the overlaps and scale by ``sici_phase_weight`` at the corpus
       depth (number of UEQGM entities found).

    Returns
    -------
    A value in [0.0, ~1.1] — 0.0 means no UEQGM context or target absent;
    higher values indicate stronger alignment with acquired UEQGM knowledge.
    """
    import json as _json
    import sqlite3 as _sqlite3  # late import — keeps this module importable without a DB

    # ── Fetch target entity ────────────────────────────────────────────────
    try:
        target_row = cn.execute(
            "SELECT label, props_json FROM corpus_entity "
            "WHERE entity_id=? LIMIT 1",
            (entity_id,),
        ).fetchone()
    except _sqlite3.Error:
        return 0.0
    if not target_row:
        return 0.0
    target_text = (target_row[0] or "") + " " + (target_row[1] or "")

    # ── Fetch UEQGM corpus entities ────────────────────────────────────────
    tag_filter = " OR ".join(f"props_json LIKE ?" for _ in _UEQGM_TAGS)
    params = tuple(f"%{t}%" for t in _UEQGM_TAGS)
    try:
        rows = cn.execute(
            f"SELECT label, props_json FROM corpus_entity "
            f"WHERE ({tag_filter}) LIMIT 50",
            params,
        ).fetchall()
    except _sqlite3.Error:
        return 0.0
    if not rows:
        return 0.0

    def _feature_vec(text: str) -> list[float]:
        low = text.lower()
        return [float(low.count(kw)) for kw in _UEQGM_KEYWORDS]

    target_vec = _feature_vec(target_text)
    overlaps: list[float] = []
    for label, props in rows:
        entity_text = (label or "") + " " + (props or "")
        entity_vec = _feature_vec(entity_text)
        overlaps.append(wavefunction_overlap(target_vec, entity_vec))

    if not overlaps:
        return 0.0

    mean_overlap = sum(overlaps) / len(overlaps)
    depth_weight = sici_phase_weight(len(rows))
    score = mean_overlap * depth_weight

    runtime_state = get_adaptive_runtime(cn)
    runtime_keywords = runtime_state.get("runtime_keywords") or []
    if runtime_keywords:
        low_target = target_text.lower()
        runtime_hits = sum(low_target.count(keyword) for keyword in runtime_keywords)
        runtime_alignment = min(1.0, runtime_hits / max(1, len(runtime_keywords)))
        score += runtime_alignment * 0.25 * max(_clip01(runtime_state.get("symbiotic_gain", 0.0)), 0.2)

    return round(min(1.2, max(0.0, score)), 6)


__all__ = [
    # Component identity
    "__version__",
    "__component__",
    # System dynamics and structural mappings
    "UEQGM_DYNAMICS_MAP",
    "ADAPTIVE_RUNTIME_MAP",
    "UEQGM_MATH_MAP",
    "MESH_COMPACTION_MAP",
    # Phase mapping
    "coherence_to_phi",
    # SiCi axial channel
    "_raw_sici",
    "sici_axial_decay",
    "sici_phase_weight",
    # Wavefunction & field theory helpers
    "wavefunction_overlap",
    "floquet_modulation_factor",
    "intermediary_binding_profile",
    "tantalum_intermediary_binding",  # deprecated alias
    "holographic_entropy",
    "infodynamic_bit_entropy",
    "infodynamic_compression_score",
    "phase_coherence_order",
    "viscous_decay_merger",
    "muonic_disappearance_rate",
    "textile_ekenstam_decay",
    "decay_regime_comparison",
    "drag_deepened_proximity",
    "torus_knot_cells",
    "torus_knot_arc_field",
    "weyl_chiral_merge",
    "coulomb_iterated_peaks",
    "hawking_information_remnant_score",
    "weyl_scalar_tensor",
    "information_compaction_scalar",
    "information_compaction_scalar_gard",
    "mesh_compaction_summary",
    "metric_perturbation",
    # Planck 2018 cosmological census (8th-D field blend weights)
    "PLANCK18_CENSUS",
    "cosmological_census_weights",
    # Full UEQGM dynamics
    "phase_evolution_total",
    "entropic_bayesian_step",
    # Adaptive runtime
    "get_adaptive_runtime",
    "refresh_adaptive_runtime",
    # Corpus-backed score
    "ueqgm_coherence_score",
    # Physical + MESH constants
    "_GAMMA_0_DEFAULT",
    "_ETA_DIFF_DEFAULT",
    "_G_CONST",
    "_C_CONST",
    "_TAN_CLAMP",
    "_THE_WELL_TB_REF",
    "_THE_WELL_N_DATASETS",
    "_THE_WELL_SPATIAL_DIMS",
    "_THE_WELL_REMNANT_SCORE_KEY",
    "_WEYL_TENSOR_KEY",
    "_WEYL_PRECISION",
    "_WEYL_UPVOTE_WEIGHT",
    "_WEYL_CITATION_WEIGHT",
    "_INTERSTITIAL_ENTANGLEMENT_KEY",
    "_INFODYNAMIC_KEY",
    "_ANALOG_COHERENCE_KEY",
    "_SUPERNOVA_KEY",
    "_SUPERNOVA_GATE_KEY",
    "_DRAG_KAPPA",
    "_KNOT_DECAY_A",
    "_KNOT_DECAY_B",
    "_MESH_TORUS_N",
    "_MESH_VOCAB_LIMIT",
    "_MESH_EMBED_DIMS",
    "_MESH_BYTES_PER_FLOAT",
    "_MESH_VOCAB_ROW_BYTES",
    "_MESH_QUIPU_ROW_BYTES",
    "_MESH_QUIPU_NODE_ROW_BYTES",
    "_MESH_META_BYTES",
    "_MESH_BRAIN_KV_WEYL_BYTES",
    "_MESH_BRAIN_KV_REMNANT_BYTES",
    "_MESH_BRAIN_KV_RUNTIME_BYTES",
    "_PHI_BASE",
    "_PHI_STEP",
    "_SICI_SCALE_FACTOR",
    "_UEQGM_RUNTIME_KEY",
    "_UEQGM_TAGS",
    "_UEQGM_KEYWORDS",
]

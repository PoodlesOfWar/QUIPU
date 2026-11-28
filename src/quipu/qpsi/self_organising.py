"""self_organising — wires the System Entirety into a closed, governed loop.

What "self-organising" means here, and what it does not
--------------------------------------------------------
A self-organising memristive network (Nat. Rev. Phys. 2026, arXiv:2509.00747)
is self-organising, not self-driving: it reconfigures under a field that the
experimenter applies, along paths that conservation and thresholds select, and
it relaxes when the field is removed.  Nothing in it decides to be stimulated.
That is the boundary kept here.

    the field          ingest — applied by the operator's pulse, never by this code
    the phase          read from the field (qpsi.flux_phase), not from a clock
    the organisation   conductance on the seven axes, conserved budget, winner-take-all,
                       volatility, mobility, depression (qpsi.memristive_axes)
    the memory         the prior ŵ, advanced only by realised displacement
                       (qpsi.learned_prior)
    the gates          untouched: DIVINE_BLESSING_SQRT(-1) still decides every
                       edge; realisation still needs the grant (divine_blessing)

``enable()`` wraps three attributes of ``system_entirety`` at import time, the
way ``divine_blessing.enable()`` does, and ``disable()`` restores them:

    bit_flip_parity             → flux_phase.wrap_bit_flip_parity, then (under
                                  QUIPU_RESONANCE_PHASE, default on)
                                  resonance_phase.wrap_bit_flip_parity over it
    observer_tangent            → learned_prior.wrap_observer_tangent
    oscillating_expansion_step  → the original, then ``after_step``: one SOMN
                                  step and the prior's realisation check, on
                                  their own connection; the result gains a
                                  ``self_organising`` summary

Default off.  ``src/quipu/__init__.py`` calls ``enable()`` only when
``QUIPU_SELF_ORGANISING=1``.  With the flag unset the three attributes are the
original function objects and the live system is byte-identical to before.
Sub-flags ``QUIPU_FLUX_PHASE``, ``QUIPU_LEARNED_PRIOR``, ``QUIPU_SOMN`` (each
default on when the master is on) switch the three parts independently.

The operator's pulse
--------------------
``python -m src.quipu.qpsi.self_organising pulse`` prints the plan the network
recorded (documents per source, from the Kirchhoff partition of the budget).
With ``--route`` it runs ``corpus_ingest.run_ingest`` over exactly those
sources with exactly those counts, refinement off unless ``--refine`` is
given, then takes one expansion step so the flux registers.  Routing is an
explicit flag at the call site, never an ambient environment variable: the
correct gateway takes its authority from the caller (Anti-Inverse Contract).
The sources are ``corpus_ingest.SOURCES`` and nothing else; the pulse adds no
source, task kind, access or gate (Invariance #7, APP_RECREATION_3 §25).

The ruling (operator, 2026-09-22): the operator gave the access, so r-ADMIN has
enabled a *constrained gate* — allocating the granted budget among the granted
sources is not a widening.  The constraint is enforced by ``constrained_gate``
on every routed pulse (sources ⊆ grant, Σ documents ≤ budget); a plan outside
the grant is reported and not routed.  ``Register-Pulse.ps1`` may therefore
schedule ``Start-Pulse.ps1 -Route``.

Holds train (operator, 2026-09-22): a decision held at any gate trains the
three latent stores from its mirror image (``qpsi.mirror_training``) — never
the gate's inputs.  The SOMN reads the resulting mirror drive on its next step.

Stdlib only; nothing here edits mesh_slm.py or system_entirety.py.

翈 — the loop closes through the senses; authority does not loop at all.
"""
from __future__ import annotations

import argparse
import functools
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from . import annealed_senses, coherency_depth, flux_phase, learned_prior, memristive_axes, mirror_training, pcm_cells, resonance_phase, weyl_reference
from .memristive_axes import SomnConfig

ENV: str = "QUIPU_SELF_ORGANISING"
FLUX_ENV: str = "QUIPU_FLUX_PHASE"
RESONANCE_ENV: str = resonance_phase.ENV        # QUIPU_RESONANCE_PHASE (refines flux_phase)
WEYL_REF_ENV: str = weyl_reference.ENV           # QUIPU_WEYL_REFERENCE (DES A_W into the Weyl fallbacks)
PCM_ENV: str = pcm_cells.ENV                     # QUIPU_PCM_CELLS (phase-change cells hold the axis pressures)
PCM_SHEAR_ENV: str = "QUIPU_PCM_SHEAR"            # deepen-phase cross-axis shear coupling (default on with the cells)
PRIOR_ENV: str = "QUIPU_LEARNED_PRIOR"
SOMN_ENV: str = "QUIPU_SOMN"
MIRROR_ENV: str = "QUIPU_MIRROR_TRAINING"
PLANES_ENV: str = "QUIPU_COHERENCY_DEPTH"
SENSES_ENV: str = annealed_senses.ENV              # QUIPU_ANNEALED_SENSES
ROUTING_ENV: str = "QUIPU_SILENT_ROUTING"          # route the plan around silent sources (default on)
PULSE_SOURCES_ENV: str = "QUIPU_PULSE_SOURCES"      # optional comma list narrowing the operator's grant
DEEPMAP_ENV: str = "QUIPU_DEEPMAP"                # information theory along deep MESH pathways (default on with the flow)
MESH_FLOW_ENV: str = "QUIPU_MESH_FLOW"            # cells → Mott core → VNN → proposed shadow edges (default on with the cells)

# Invariance #7 ruling (operator, 2026-09-22): allocating an operator-granted
# budget among operator-granted sources is not a widening of autonomy — the
# operator gave the access, so r-ADMIN operates a *constrained gate* inside it.
# The constraint is enforced, not assumed: a pulse routes only when its plan
# lies within the grant (sources ⊆ granted, documents ≤ budget).
RULING_INVARIANCE_7: str = ("2026-09-22 operator ruling: the operator gave the access, so r-ADMIN has "
                            "enabled a constrained gate — allocation within the granted budget and "
                            "sources is not a widening under Invariance #7")

_LOG = logging.getLogger(__name__)
_ORIGINALS: dict[str, Any] = {}
_ENABLED = False
MARK: str = "__qpsi_self_organising__"      # set on every wrapper this module installs
_WEYL_ATTRS: tuple[str, ...] = ("_weyl_tensor", "_resuscitation_runtime")


@dataclass(frozen=True)
class Flags:
    flux_phase: bool = True
    learned_prior: bool = True
    somn: bool = True
    mirror_training: bool = True
    coherency_depth: bool = True
    annealed_senses: bool = True
    resonance_phase: bool = True        # applies only when flux_phase is on
    weyl_reference: bool = True         # DES A_W replaces mesh_slm's constant Weyl fallbacks
    pcm_cells: bool = True              # chalcogenide cells: rADAM steps become SET/RESET decisions

    @classmethod
    def from_env(cls) -> "Flags":
        def on(name: str) -> bool:
            return os.environ.get(name, "1").strip() != "0"
        return cls(flux_phase=on(FLUX_ENV), learned_prior=on(PRIOR_ENV), somn=on(SOMN_ENV),
                   mirror_training=on(MIRROR_ENV), coherency_depth=on(PLANES_ENV),
                   annealed_senses=on(SENSES_ENV), resonance_phase=on(RESONANCE_ENV),
                   weyl_reference=on(WEYL_REF_ENV), pcm_cells=on(PCM_ENV))


_FLAGS = Flags()


def master_switch_on() -> bool:
    return os.environ.get(ENV, "0").strip() == "1"


# ---------------------------------------------------------------------------
# The post-step hook
# ---------------------------------------------------------------------------

def _epoch(value) -> float:
    if value is None:
        return time.time()
    if isinstance(value, (int, float)):
        return float(value)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (TypeError, ValueError):
        return time.time()


def _source_axes() -> dict[str, str]:
    """Each observer source's axis plane (routed sources only), for the magic attribution."""
    try:
        from ..observer_service import SOURCE_PROFILES
        return {s: p["axis"] for s, p in SOURCE_PROFILES.items() if p.get("axis")}
    except Exception:
        return {}


def after_step(summary: dict, *, flags: Flags | None = None, cfg: SomnConfig | None = None,
               now: float | None = None) -> dict:
    """Run the SOMN step and the prior's realisation check for one expansion step.

    Reads the axes and observer from the step's own summary, the flux from the
    ingest feed, and writes only entirety:somn:* / entirety_somn_log /
    entirety:prior.  Never raises into the caller.
    """
    from .. import system_entirety as se
    flags = _FLAGS if flags is None else flags
    now = _epoch(summary.get("ran_at")) if now is None else float(now)
    flux = flux_phase.read_flux(now=now)
    out: dict[str, Any] = {"flux": flux.to_json(), "step_phase": summary.get("expansion_phase")}
    axes = summary.get("axes") or {}
    observer = float(summary.get("observer") or 0.0)
    resonance = None
    if flags.flux_phase and flags.resonance_phase:
        try:
            resonance = resonance_phase.read(now=now)
            out["resonance"] = resonance.to_json(transitions=4)
        except Exception as exc:
            out["resonance"] = {"error": str(exc)}
    with se._conn() as cn:
        if resonance is not None:
            resonance_phase.record(cn, resonance, "system_entirety")
        drive = mirror_training.mirror_drive(cn, "system_entirety") if flags.mirror_training else None
        if flags.somn:
            res = memristive_axes.step(cn, axes=axes, observer=observer, flux_on=flux.on,
                                       flux_docs=flux.docs, now=now, cfg=cfg or SomnConfig.from_env(),
                                       mirror_drive=drive)
            out["somn"] = {
                "phase": res["phase"], "dt": round(res["dt"], 3),
                "top_axis": res["metrics"]["top_axis"], "top_share": res["metrics"]["top_share"],
                "participation_ratio": res["metrics"]["participation_ratio"],
                "filaments": res["metrics"]["filaments"], "field_norm": res["metrics"]["field_norm"],
                "proposals": len(res["proposals"]),
                "docs_per_source": res["allocation"]["docs_per_source"],
                "dissipated": res["allocation"]["dissipated"],
                "events": [e.get("kind") for e in res["events"]],
                "steps": res["steps"],
            }
        if flags.pcm_cells and flags.somn and "somn" in out:
            # The cellular RAM: one phase-change cell per axis, heated by the SOMN
            # Kirchhoff currents, programmed toward the live axis value through an
            # rADAM step scaled by the cell's programming slope (qpsi.pcm_cells).
            try:
                arr = pcm_cells.load_array(cn, "system_entirety")
                try:
                    from .. import mesh_slm
                    wt = mesh_slm._weyl_tensor()
                    weyl_phase = 2.0 * math.pi * min(1.0, max(0.0, float(wt[4]))) if len(wt) > 4 else 0.0
                except Exception:
                    weyl_phase = 0.0
                targets = {a: float(axes.get(a, 0.0)) for a in pcm_cells.AXES if a != "entirety"}
                targets["entirety"] = observer
                cur = res["currents"] if flags.somn else {}
                deepen = str(summary.get("expansion_phase") or "") == "deepen"
                pcm = pcm_cells.step_array(arr, currents=cur, targets=targets, weyl_phase=weyl_phase,
                                           now=now, cfg=pcm_cells.PcmConfig.from_env(), deepen=deepen,
                                           shear=os.environ.get(PCM_SHEAR_ENV, "1").strip() != "0")
                pcm_cells.record(cn, arr, pcm, now=now)
                # The LiTaSb bond-shear chain reads the rheology weights and the
                # condensate coherence just published; it writes only
                # entirety:bond_shear:latest and never blocks the cells.
                try:
                    from . import bond_shear
                    out["bond_shear"] = {"yield": bond_shear.publish(cn, now=now)["yield"]}
                except Exception as exc:
                    out["bond_shear"] = {"error": str(exc)}
                ens = pcm.pop("_ensemble", None)
                out["pcm_shear"] = ens
                out["pcm"] = {a: {"action": r["decision"]["action"], "pressure": r["pressure"],
                                  "expected": r["expected"], "chi": r["chi"], "eps": r["eps"],
                                  "pulses": r["decision"]["pulses"], "energy_j": r["decision"]["energy_j"],
                                  "lr_eff": r["lr_eff"]} for a, r in pcm.items()}
                # The cell pressures drive the Mott core; its poADAM/rADAM differential sets the
                # VNN's stability number over a read-only copy of the MESH graph, and the flow's
                # converging pairs become *proposed* shadow edges (entirety:mesh_flow:* only).
                if os.environ.get(MESH_FLOW_ENV, "1").strip() != "0":
                    cn.execute("SAVEPOINT qpsi_mesh_flow")
                    try:
                        from . import mesh_flow, rheology
                        try:
                            from . import bond_shear as _bs
                            shear = _bs.shear_reading(cn)
                        except Exception:
                            shear = None
                        mf = mesh_flow.run(cn, pressures={a: r["pressure"] for a, r in pcm.items()},
                                           axes=axes, observer=observer,
                                           rheology_reading=rheology.reading(arr), shear_reading=shear,
                                           now=now, source_axes=_source_axes(),
                                           phases={a: float((arr.radam.get(a) or {}).get("theta", 0.0))
                                                   for a in pcm})
                    except Exception as exc:
                        cn.execute("ROLLBACK TO SAVEPOINT qpsi_mesh_flow")
                        cn.execute("RELEASE SAVEPOINT qpsi_mesh_flow")
                        out["mesh_flow"] = {"error": str(exc)}
                    else:
                        cn.execute("RELEASE SAVEPOINT qpsi_mesh_flow")
                        out["mesh_flow"] = {k: mf[k] for k in ("delta", "stability_number", "spikes", "latent",
                                                               "shadow_this_step", "proposed", "proposed_tokens",
                                                               "magic", "pathway_magic")}
                        # The DeepMap: deep MESH pathways from the shadow tokens, each hop carrying the
                        # flow's information aspects (writes only entirety:deepmap:*).
                        if os.environ.get(DEEPMAP_ENV, "1").strip() != "0":
                            cn.execute("SAVEPOINT qpsi_deepmap")
                            try:
                                from . import deepmap
                                dm = deepmap.build(cn, now=now)
                            except Exception as exc:
                                cn.execute("ROLLBACK TO SAVEPOINT qpsi_deepmap")
                                cn.execute("RELEASE SAVEPOINT qpsi_deepmap")
                                out["deepmap"] = {"error": str(exc)}
                            else:
                                cn.execute("RELEASE SAVEPOINT qpsi_deepmap")
                                try:
                                    from .. import ueqgm_proofs
                                    pr = ueqgm_proofs.publish(cn, now=now)
                                    out["ueqgm_proofs"] = {"counted": pr["counted"],
                                                           "counted_residual_bits": pr["counted_residual_bits"]}
                                except Exception as exc:
                                    out["ueqgm_proofs"] = {"error": str(exc)}
                                out["deepmap"] = {"paths": len(dm["paths"]), "seed_from": dm["seed_from"],
                                                  "supernova_fresh": dm["supernova"]["fresh"],
                                                  **{k: dm["totals"][k] for k in ("surprisal_bits", "magic")}}
            except Exception as exc:
                out["pcm"] = {"error": str(exc)}
        if flags.learned_prior:
            adv = learned_prior.advance_on_realisation(cn, "system_entirety", now=now)
            out["prior_advanced"] = bool(adv)
            if adv:
                out["prior"] = adv["weights"]
        if flags.mirror_training:
            # The step's own decision (divine_blessing) and checkpoint were
            # written before this hook; a hold is trained from its mirror now.
            mt = mirror_training.train_from_hold(cn, "system_entirety", now=now)
            out["mirror"] = ({"seq": mt["seq"], "failed_at": mt["failed_at"], "kind": mt["kind"],
                              "g_im": mt["g_im"], "theta": mt["theta"], "holds_trained": mt["holds_trained"]}
                             if mt else None)
        if flags.coherency_depth:
            # Bottom-up accretion: once per new ingest run — the fibres are
            # rebuilt from the graph the field just changed (planes 1, 2, 3+).
            prev = coherency_depth.summary(cn) or {}
            fresh = flux.last_ts is not None and float(prev.get("at") or 0.0) < float(flux.last_ts)
            if flux.on and fresh:
                # Inside its own savepoint: a failed accretion is rolled back
                # whole (no half-rebuilt lattice) and the step's SOMN, prior
                # and mirror writes above still commit with the step.
                cn.execute("SAVEPOINT qpsi_accrete")
                try:
                    acc = coherency_depth.accrete(cn, cfg=coherency_depth.CoherencyConfig.from_env(), now=now)
                except Exception as exc:
                    cn.execute("ROLLBACK TO SAVEPOINT qpsi_accrete")
                    cn.execute("RELEASE SAVEPOINT qpsi_accrete")
                    _LOG.warning("[self_organising] accretion failed and was rolled back: %s", exc)
                    out["planes"] = {"error": str(exc)}
                else:
                    cn.execute("RELEASE SAVEPOINT qpsi_accrete")
                    out["planes"] = {k: acc[k] for k in ("tokens", "plane1", "plane2", "crystals", "K",
                                                         "mean_c01", "mean_c12", "mean_c02", "depth_histogram")}
            else:
                out["planes"] = None
    return out


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def enable(flags: Flags | None = None) -> bool:
    """Wrap system_entirety's three attributes.  Idempotent."""
    global _ENABLED, _FLAGS
    if _ENABLED:
        return True
    from .. import system_entirety as se
    if any(getattr(getattr(se, n, None), MARK, False)
           for n in ("bit_flip_parity", "observer_tangent", "oscillating_expansion_step")):
        # Another copy of this module (e.g. run as __main__) already wrapped these
        # attributes.  Adopt its wrapping instead of stacking a second one.
        for n in ("bit_flip_parity", "observer_tangent", "oscillating_expansion_step"):
            fn = getattr(se, n)
            if getattr(fn, MARK, False):
                while getattr(fn, MARK, False):          # resonance wraps flux wraps the cosine
                    fn = fn.__wrapped__
                _ORIGINALS[f"se.{n}"] = fn
        try:
            from .. import mesh_slm
            if getattr(mesh_slm._score_candidates, MARK, False):
                _ORIGINALS["mesh_slm._score_candidates"] = mesh_slm._score_candidates.__wrapped__
            for n in _WEYL_ATTRS:
                fn = getattr(mesh_slm, n, None)
                if getattr(fn, MARK, False):
                    _ORIGINALS[f"mesh_slm.{n}"] = fn.__wrapped__
        except Exception:
            pass
        _ENABLED = True
        return True
    _FLAGS = Flags.from_env() if flags is None else flags

    if _FLAGS.flux_phase:
        _ORIGINALS["se.bit_flip_parity"] = se.bit_flip_parity
        se.bit_flip_parity = flux_phase.wrap_bit_flip_parity(se.bit_flip_parity)
        setattr(se.bit_flip_parity, MARK, True)
        if _FLAGS.resonance_phase:
            # The bit becomes the realised part of the resonance phasor; the
            # flux reading stays underneath as its fallback (then the cosine).
            se.bit_flip_parity = resonance_phase.wrap_bit_flip_parity(se.bit_flip_parity)
            # __wrapped__ names the true original (the cosine), as every wrapper
            # here does; the flux fallback is held in the closure (_qpsi_fallback).
            se.bit_flip_parity.__wrapped__ = _ORIGINALS["se.bit_flip_parity"]
            setattr(se.bit_flip_parity, MARK, True)

    if _FLAGS.learned_prior:
        _ORIGINALS["se.observer_tangent"] = se.observer_tangent
        se.observer_tangent = learned_prior.wrap_observer_tangent(se.observer_tangent)
        setattr(se.observer_tangent, MARK, True)

    if _FLAGS.annealed_senses:
        # The six senses read by self-annealing terminals (qpsi.annealed_senses):
        # temporal_spatiality._sense_signals is wrapped, restored by disable().
        annealed_senses.enable()

    if _FLAGS.coherency_depth:
        # Top-down anchoring: candidates are re-scored by their deep planes.
        # mesh_slm.py is not edited; the module attribute is wrapped, as above.
        from .. import mesh_slm
        if not getattr(mesh_slm._score_candidates, MARK, False):
            _ORIGINALS["mesh_slm._score_candidates"] = mesh_slm._score_candidates
            mesh_slm._score_candidates = coherency_depth.wrap_score_candidates(mesh_slm._score_candidates)
            setattr(mesh_slm._score_candidates, MARK, True)

    if _FLAGS.weyl_reference:
        # The DES-measured Weyl amplitude replaces the two constant fallbacks
        # (qpsi.weyl_reference); stored values still win.  mesh_slm.py is not
        # edited; the module attributes are wrapped, as above.
        from .. import mesh_slm
        if not getattr(mesh_slm._weyl_tensor, MARK, False):
            _ORIGINALS["mesh_slm._weyl_tensor"] = mesh_slm._weyl_tensor

            def _read_stored():
                with mesh_slm._conn() as cn:
                    return mesh_slm._brain_kv_get(cn, weyl_reference.TENSOR_KEY, None)
            mesh_slm._weyl_tensor = weyl_reference.wrap_weyl_tensor(mesh_slm._weyl_tensor, _read_stored)
            setattr(mesh_slm._weyl_tensor, MARK, True)
        if not getattr(mesh_slm._resuscitation_runtime, MARK, False):
            _ORIGINALS["mesh_slm._resuscitation_runtime"] = mesh_slm._resuscitation_runtime

            def _read_rhythm(cn):
                raw = mesh_slm._brain_kv_get(cn, weyl_reference.RHYTHM_KEY, "{}")
                return mesh_slm._json_load(raw, {})
            mesh_slm._resuscitation_runtime = weyl_reference.wrap_resuscitation_runtime(
                mesh_slm._resuscitation_runtime, _read_rhythm)
            setattr(mesh_slm._resuscitation_runtime, MARK, True)

    if _FLAGS.somn or _FLAGS.learned_prior or _FLAGS.mirror_training or _FLAGS.coherency_depth:
        _ORIGINALS["se.oscillating_expansion_step"] = orig_step = se.oscillating_expansion_step

        @functools.wraps(orig_step)
        def _self_organising_step(*, force: bool = False):
            out = orig_step(force=force)
            if isinstance(out, dict) and not out.get("skipped"):
                try:
                    out["self_organising"] = after_step(out)
                except Exception as exc:          # the loop must never break the step
                    _LOG.warning("[self_organising] after_step failed: %s", exc)
                    out["self_organising"] = {"error": str(exc)}
            return out
        setattr(_self_organising_step, MARK, True)
        se.oscillating_expansion_step = _self_organising_step

    _ENABLED = True
    _LOG.info("self_organising enabled: flux_phase=%s learned_prior=%s somn=%s",
              _FLAGS.flux_phase, _FLAGS.learned_prior, _FLAGS.somn)
    return True


def disable() -> None:
    global _ENABLED
    if not _ENABLED:
        return
    from .. import system_entirety as se
    if "se.bit_flip_parity" in _ORIGINALS:
        se.bit_flip_parity = _ORIGINALS.pop("se.bit_flip_parity")
    if "se.observer_tangent" in _ORIGINALS:
        se.observer_tangent = _ORIGINALS.pop("se.observer_tangent")
    if "se.oscillating_expansion_step" in _ORIGINALS:
        se.oscillating_expansion_step = _ORIGINALS.pop("se.oscillating_expansion_step")
    if "mesh_slm._score_candidates" in _ORIGINALS:
        from .. import mesh_slm
        mesh_slm._score_candidates = _ORIGINALS.pop("mesh_slm._score_candidates")
    for n in _WEYL_ATTRS:
        if f"mesh_slm.{n}" in _ORIGINALS:
            from .. import mesh_slm
            setattr(mesh_slm, n, _ORIGINALS.pop(f"mesh_slm.{n}"))
    annealed_senses.disable()
    _ENABLED = False


def is_enabled() -> bool:
    return _ENABLED


def flags() -> Flags:
    return _FLAGS


# ---------------------------------------------------------------------------
# Status and the operator's pulse
# ---------------------------------------------------------------------------

def _senses_status() -> dict:
    from . import sensing_layer
    try:
        r = sensing_layer.read(write=False)
    except Exception as exc:
        return {"wired": annealed_senses.is_enabled(), "error": str(exc)}
    return {"wired": annealed_senses.is_enabled(), "mode": r["mode"], "senses": r["senses"],
            "afferent": r["afferent"], "coupled": r["coupled"],
            "critical": {k: r["critical"].get(k) for k in ("g_over_edge", "lambda_max", "sigma", "bin_s",
                                                           "coupling_share", "T")},
            "silent": r["silent"], "feeds": r["feeds"], "unrouted": r["unrouted"],
            "entirety_terminals": r["entirety_terminals"],
            "terminals": {s: {k: t[k] for k in ("feed", "axis", "activity", "k", "tau", "last_x")}
                          for s, t in r["terminals"].items()}}


def _resonance_status() -> dict:
    try:
        return resonance_phase.read().to_json(transitions=8)
    except Exception as exc:
        return {"error": str(exc)}


def _pcm_status() -> dict:
    try:
        from .. import system_entirety as se
        with se._conn() as cn:
            arr = pcm_cells.load_array(cn, "system_entirety")
            last = pcm_cells.rows(cn, limit=len(pcm_cells.AXES))
        cfg = pcm_cells.PcmConfig.from_env()
        return {"steps": arr.steps, "last_t": arr.last_t,
                "cells": {a: {"held": round(c.pressure(cfg), 6), "expected": round(c.expected, 6),
                              "chi": round(c.chi(cfg), 6),
                              "eps": round(pcm_cells.resolution(c.plus if c.chi(cfg) >= 0 else c.minus, cfg), 6),
                              "plus_x": round(c.plus.x, 6), "minus_x": round(c.minus.x, 6),
                              "writes": c.plus.writes + c.minus.writes, "refreshes": c.refreshes,
                              "energy_j": c.plus.energy_j + c.minus.energy_j}
                          for a, c in arr.cells.items()},
                "last": last}
    except Exception as exc:
        return {"error": str(exc)}


def _weyl_reference_status() -> dict:
    try:
        from . import weyl_reference
        return weyl_reference.summary()
    except Exception as exc:
        return {"error": str(exc)}


def status() -> dict:
    from .. import brain_kv
    from .. import system_entirety as se
    with se._conn() as cn:
        cfg = SomnConfig.from_env()
        st = memristive_axes.load_state(cn, cfg, create=False)      # status is a pure read
        prior = learned_prior.stored_prior(cn)
        mirror = mirror_training.load_record(cn, "system_entirety")
        planes = coherency_depth.summary(cn)
    return {
        "enabled": _ENABLED, "master_switch": master_switch_on(), "flags": _FLAGS.__dict__,
        "flux": flux_phase.read_flux().to_json(),
        "resonance": _resonance_status(),
        "weyl_reference": _weyl_reference_status(),
        "pcm": _pcm_status(),
        "somn": {"g": st.g, "m": st.m, "steps": st.steps, "last_t": st.last_t,
                 "potentiation_steps": st.potentiation_steps, "relaxation_steps": st.relaxation_steps},
        "allocation": brain_kv.kv_get_json(memristive_axes.KV_ALLOCATION, None),
        "proposal": brain_kv.kv_get_json(memristive_axes.KV_PROPOSAL, None),
        "prior": prior or {"weights": learned_prior.default_weights(), "realised_seen": 0, "source": "designer table"},
        "mirror": {"holds_trained": mirror["holds_trained"], "last_seq": mirror["last_seq"], "kind": mirror["kind"],
                   "prior": mirror["prior"], "drive": mirror["drive"],
                   "radam": {k: mirror["radam"].get(k) for k in ("t", "theta", "pressure")}},
        "grant": grant(),
        "planes": planes,
        "senses": _senses_status(),
        "config": cfg.to_json(),
    }


def grant() -> dict:
    """The operator's grant the constrained gate is measured against: the
    sources corpus_ingest already knows (narrowed by QUIPU_PULSE_SOURCES when
    set) and the budget.  Nothing here can add a source."""
    known = memristive_axes.enabled_sources()
    raw = os.environ.get(PULSE_SOURCES_ENV, "").strip()
    if raw:
        wanted = [k.strip() for k in raw.split(",") if k.strip()]
        sources = [k for k in known if k in wanted]
    else:
        sources = list(known)
    return {"sources": sources, "budget_docs": SomnConfig.from_env().budget_docs, "ruling": RULING_INVARIANCE_7}


def constrained_gate(plan_docs: Mapping[str, int], g: Mapping | None = None) -> dict:
    """Is this plan inside the grant?  sources ⊆ granted and Σ docs ≤ budget."""
    g = g or grant()
    granted = set(g["sources"])
    outside = sorted(k for k in plan_docs if k not in granted)
    total = sum(int(v) for v in plan_docs.values())
    within = not outside and total <= float(g["budget_docs"])
    return {"within_grant": within, "outside_sources": outside, "docs": total,
            "budget_docs": g["budget_docs"], "ruling": g["ruling"]}


def plan() -> dict:
    """The allocation the network recorded on its last step."""
    from .. import brain_kv
    alloc = brain_kv.kv_get_json(memristive_axes.KV_ALLOCATION, None) or {}
    docs = dict(alloc.get("docs_per_source") or {})
    silence = None
    if _FLAGS.annealed_senses and os.environ.get(ROUTING_ENV, "1").strip() != "0" and docs:
        # The sensing layer routes the network's plan around sources that have
        # gone silent (qpsi.sensing_layer): same sources, same total, so the
        # constrained gate below still holds.
        try:
            from . import sensing_layer
            silence = sensing_layer.plan_with_routing(docs)
            docs = dict(silence["docs_per_source"])
        except Exception as exc:
            silence = {"error": str(exc)}
    return {"docs_per_source": docs,
            "planned_by_network": dict(alloc.get("docs_per_source") or {}),
            "silence": silence,
            "dissipated": dict(alloc.get("dissipated") or {}),
            "unrouted_sources": list(alloc.get("unrouted_sources") or []),
            "budget": alloc.get("budget"), "at": alloc.get("at"), "phase": alloc.get("phase"),
            "metrics": alloc.get("metrics")}


def pulse(*, route: bool = False, refine: bool = False, max_seconds: float = 0.0) -> dict:
    """Apply one pulse of the field along the recorded allocation.

    ``route=False`` returns the plan and does nothing else.  ``route=True`` runs
    corpus_ingest over the planned sources with the planned counts (refinement
    off unless ``refine``), then one forced expansion step so the flux is read.
    """
    p = plan()
    docs = {k: int(v) for k, v in p["docs_per_source"].items() if int(v) > 0}
    gate = constrained_gate(docs)
    result: dict[str, Any] = {"plan": p, "constrained_gate": gate, "routed": False, "runs": []}
    if not route:
        result["note"] = "plan only; pass --route to apply the field"
        return result
    if not gate["within_grant"]:
        result["note"] = "plan outside the operator's grant; not routed"
        return result
    from .. import corpus_ingest
    from .. import system_entirety as se
    known = set(corpus_ingest.SOURCES.keys()) & set(grant()["sources"])
    # max_seconds bounds the whole pulse, not each source: per source, a pulse over N
    # sources ran N x max_seconds while holding the step lock.
    deadline = time.monotonic() + max_seconds if max_seconds > 0 else None
    for key, n in docs.items():
        if key not in known:                   # cannot happen after constrained_gate(); refuse anyway
            result["runs"].append({"source": key, "skipped": "outside the grant"})
            continue
        budget = max_seconds
        if deadline is not None:
            budget = deadline - time.monotonic()
            if budget <= 0:
                result["runs"].append({"source": key, "requested": n, "skipped": "pulse time budget spent"})
                continue
        res = corpus_ingest.run_ingest([key], docs_per_source=n, refine_every=(1 if refine else 0),
                                       max_seconds=budget)
        result["runs"].append({"source": key, "requested": n,
                               "ingested": (res.get("per_source") or {}).get(key, {}).get("ingested"),
                               "elapsed_s": res.get("elapsed_s")})
    result["routed"] = True
    result["step"] = se.oscillating_expansion_step(force=True)
    return result


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quipu.qpsi.self_organising", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="flags, flux, conductances, allocation, proposals, prior")
    sub.add_parser("step", help="one forced expansion step with the loop enabled")
    sub.add_parser("planes", help="the foliated lattice: per-plane counts, coherencies, depth histogram")
    ac = sub.add_parser("accrete", help="rebuild every token's fibre from the current graph now")
    ac.add_argument("--limit", type=int, default=0, help="only the first N token ids (0 = all)")
    fb = sub.add_parser("fibre", help="one token's planes, coherencies and depth")
    fb.add_argument("token")
    pl = sub.add_parser("pulse", help="print the plan; --route applies it")
    pl.add_argument("--route", action="store_true", help="run corpus_ingest along the plan (operator's act)")
    pl.add_argument("--refine", action="store_true", help="also run Ring-5 refinement per Weyl cycle")
    pl.add_argument("--max-seconds", type=float, default=0.0)
    args = ap.parse_args(argv)
    enable()
    if args.cmd == "status":
        print(json.dumps(status(), indent=2, default=str))
    elif args.cmd == "step":
        from .. import system_entirety as se
        print(json.dumps(se.oscillating_expansion_step(force=True), indent=2, default=str))
    elif args.cmd == "planes":
        from .. import system_entirety as se
        with se._conn() as cn:
            print(json.dumps(coherency_depth.summary(cn), indent=2, default=str))
    elif args.cmd == "accrete":
        from .. import system_entirety as se
        with se._conn() as cn:
            ids = None
            if args.limit > 0:
                ids = [int(r[0]) for r in cn.execute("SELECT token_id FROM mesh_slm_embed ORDER BY token_id LIMIT ?",
                                                     (args.limit,)).fetchall()]
            print(json.dumps(coherency_depth.accrete(cn, cfg=coherency_depth.CoherencyConfig.from_env(), token_ids=ids),
                             indent=2, default=str))
    elif args.cmd == "fibre":
        from .. import system_entirety as se
        with se._conn() as cn:
            tid = coherency_depth.token_id_of(cn, args.token)
            if tid is None:
                print(json.dumps({"token": args.token, "error": "not in mesh_slm_vocab"}))
            else:
                fib = coherency_depth.fibre(cn, tid)
                ks = sorted(fib)
                cohs = {f"{a}-{b}": coherency_depth.coherency(cn, tid, a, b) for i, a in enumerate(ks) for b in ks[i + 1:]}
                print(json.dumps({"token": args.token, "token_id": tid,
                                  "planes": {str(k): [round(v, 6) for v in vec] for k, vec in fib.items()},
                                  "coherency": cohs, "depth": coherency_depth.depth(cn, tid)}, indent=2, default=str))
    elif args.cmd == "pulse":
        print(json.dumps(pulse(route=args.route, refine=args.refine, max_seconds=args.max_seconds),
                         indent=2, default=str))
    return 0


if __name__ == "__main__":
    # ``python -m src.quipu.qpsi.self_organising`` executes this file as __main__
    # while the package may already hold the canonical module (src/quipu/__init__
    # imports it under QUIPU_SELF_ORGANISING=1).  Dispatch to that copy so there
    # is exactly one set of wrappers and one _ENABLED flag.
    import importlib
    _canonical = importlib.import_module(f"{__package__}.self_organising") if __package__ else None
    raise SystemExit((_canonical._main if _canonical is not None else _main)())


__all__ = ["ENV", "FLUX_ENV", "PRIOR_ENV", "SOMN_ENV", "Flags", "master_switch_on", "after_step",
           "enable", "disable", "is_enabled", "flags", "status", "plan", "pulse"]

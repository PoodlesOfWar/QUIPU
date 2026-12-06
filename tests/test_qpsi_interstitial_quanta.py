"""qpsi.interstitial_quanta — the interstitial space quantised, its step read from the shadow pathways."""
from __future__ import annotations

import cmath
import math
import random

import pytest

from src.quipu import brain_kv
from src.quipu.qpsi import interstitial as arc
from src.quipu.qpsi import interstitial_quanta as iq


@pytest.fixture(autouse=True)
def _own_brain(tmp_path, monkeypatch):
    monkeypatch.setenv("SCB_DB_PATH", str(tmp_path / "brain.sqlite"))


def _measure(z: complex, rows: int = 64) -> dict:
    """An arc measure whose interstitial point is z: both edges silent, so z = C_pt / (1 + |C_pt|)."""
    w = z / (1.0 - abs(z))
    pair = lambda c: {"re": c.real, "im": c.imag}                       # noqa: E731
    return {"rows": rows, "measured": True, "interstitial": abs(z),
            "pairs": {"pv": pair(0j), "vt": pair(0j), "pt": pair(w)}}


def _run(session: str, tokens: list[tuple[str, str, str]], axis: str | None = None) -> dict:
    return {"session": session, "shadow_tokens": [{"token": t, "plane": p, "kind": k, "weight": 0.5}
                                                  for t, p, k in tokens],
            "outlier": {"axis": axis, "energy": 1.0} if axis else None}


def test_the_point_is_the_recorded_interstitial_with_its_phase():
    rng = random.Random(7)
    rows = [{"held": {s: complex(rng.gauss(0, 1), rng.gauss(0, 1)) for s in arc.ARC}} for _ in range(32)]
    m = arc.arc_measure(rows)
    z = iq.residual(m.to_json())
    assert z is not None and abs(z) == pytest.approx(m.interstitial, abs=1e-12)
    assert iq.residual({"measure": m.to_json()}) == z                     # the persisted record works too
    assert iq.residual({**m.to_json(), "measured": False}) is None
    assert iq.residual({"measured": True, "pairs": {}}) is None


def test_lattice_cell_is_the_nearest_hexagonal_point():
    rng = random.Random(3)
    q = 0.07
    for _ in range(2000):
        z = complex(rng.uniform(-1, 1), rng.uniform(-1, 1))
        a, b = iq.lattice_cell(z, q)
        got = abs(z - iq.cell_point((a, b), q))
        best = min(abs(z - iq.cell_point((a + i, b + j), q)) for i in range(-3, 4) for j in range(-3, 4))
        assert got == pytest.approx(best, abs=1e-12)
        assert got <= q / math.sqrt(3) + 1e-12                            # the hexagon's circumradius
    ring = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
    assert all(iq.hex_distance(c) == 1 for c in ring)
    assert all(abs(iq.cell_point(c, 1.0)) == pytest.approx(1.0) for c in ring)
    assert iq.hex_distance((1, 1)) == 2 and iq.hex_distance((3, -1), (1, 0)) == 2


def test_transitions_count_nodes_and_mark_the_multi_planar_sheared_ones():
    prev = _run("s0", [("x", "I", "held_back"), ("y", "II", "held_back"), ("z", "IV", "held_back"),
                       ("w", "V", "pulled_in")])
    cur = _run("s1", [("x", "III", "held_back"), ("z", "IV", "pulled_in"), ("w", "V", "pulled_in")], axis="touch")
    tr = iq.transitions(prev, cur)
    assert tr["transitions"] == 5                                         # x: 2, y: 1, z: 2, w: 0
    assert tr["multi_planar"] == 2 and tr["sheared"] == 2 and tr["axis"] == "touch"   # only x moved between planes
    assert tr["tokens"][0] == {"token": "x", "nodes": 2, "planes": ["I", "III"], "multi_planar": True}
    assert {t["token"] for t in tr["tokens"]} == {"x", "y", "z"}
    calm = iq.transitions(prev, {**cur, "outlier": None})
    assert calm["multi_planar"] == 2 and calm["sheared"] == 0             # no shear source: not attributed


def _alternating(n: int, rows: int = 64, axis: str | None = "touch") -> list[dict]:
    """z alternates 0.1 ↔ 0.4 while token "x" moves between planes 1 and 3: |Δz| = 0.3 per 2 node transitions."""
    out = []
    for i in range(n):
        z = 0.1 if i % 2 == 0 else 0.4
        out.append({"session": f"s{i}", "arc": _measure(z, rows),
                    "shadow": _run(f"s{i}", [("x", "I" if i % 2 == 0 else "III", "held_back")], axis if i else None)})
    return out


def test_the_quantum_is_the_interstitial_step_per_sheared_transition():
    out = iq.quantise(_alternating(6))
    qu = out["quantum"]
    assert qu["basis"] == "shear" and qu["pairs"] == 5
    assert qu["derivative"] == pytest.approx(0.15) and qu["q"] == pytest.approx(0.15)
    assert qu["epsilon"] == pytest.approx(1 / 8) and not qu["floored"]
    assert [c["cell"] for c in out["cells"][:2]] == [[1, 0], [3, 0]]
    assert [c["level"] for c in out["cells"]] == [1, 3, 1, 3, 1, 3]
    assert all(h["distance"] == 2 and h["sheared"] == 2 for h in out["hops"])
    assert out["by_axis"] == {"touch": {"hops": 5, "transitions": 10, "quanta": 10, "quanta_per_transition": 1.0}}
    assert out["occupancy_entropy_bits"] == pytest.approx(1.0)
    coincident = [r for r in out["relations"] if r["relation"] == "coincident"]
    assert len(coincident) == out["relations_total"] == 6                 # 3 + 3 sessions share each cell


def test_unsheared_transitions_fall_back_to_the_shadow_basis_and_then_the_floor():
    out = iq.quantise(_alternating(6, axis=None))
    assert out["quantum"]["basis"] == "shadow" and out["quantum"]["q"] == pytest.approx(0.15)
    assert out["by_axis"] == {}
    still = [{"session": f"s{i}", "arc": _measure(0.1 + 0.01 * i, rows=100), "shadow": {}} for i in range(5)]
    out = iq.quantise(still)
    assert out["quantum"]["basis"] == "floor" and out["quantum"]["q"] == pytest.approx(0.1)   # 1/√100
    assert out["quantum"]["pairs"] == 0


def test_a_derivative_below_the_window_resolution_is_floored():
    out = iq.quantise(_alternating(6, rows=16))                           # ε = 1/4 > 0.15
    assert out["quantum"]["basis"] == "shear" and out["quantum"]["floored"]
    assert out["quantum"]["q"] == pytest.approx(0.25)
    assert out["quantum"]["rows_to_resolve"] == 45                       # ⌈1 / 0.15²⌉
    assert iq.quantise(_alternating(6))["quantum"]["rows_to_resolve"] is None


def test_unmeasured_contexts_are_skipped_and_adjacent_ones_related():
    q = 0.2
    ctx = [{"session": "a", "arc": _measure(0.0), "shadow": {}},
           {"session": "b", "arc": _measure(complex(0.05, 0.0)), "shadow": {}},
           {"session": "c", "arc": _measure(q * cmath.exp(1j * math.pi / 3)), "shadow": {}},
           {"session": "d", "arc": {"measured": False}, "shadow": {}}]
    out = iq.quantise(ctx, min_pairs=99)
    assert out["skipped"] == [{"session": "d", "reason": "arc not measured"}]
    assert out["quantum"]["basis"] == "floor"
    rel = {(r["a"], r["b"]): r["relation"] for r in iq.quantise(
        [{**c, "arc": _measure(iq.residual(c["arc"]), rows=25)} for c in ctx[:3]], min_pairs=99)["relations"]}
    assert rel == {("a", "b"): "coincident", ("a", "c"): "adjacent", ("b", "c"): "adjacent"}   # ε = 1/5 = q
    assert iq.quantise([])["ok"] is False


def test_record_keeps_one_key_and_contexts_join_on_the_session():
    arcs = [{"instance": "s1", "measure": _measure(0.3)}, {"instance": "s0", "measure": _measure(0.1)},
            {"instance": "lonely", "measure": _measure(0.2)}]
    runs = [_run("s0", []), _run("s1", [("x", "II", "pulled_in")]), _run("no-arc", [])]
    ctx = iq.contexts_from(arcs, runs)
    assert [c["session"] for c in ctx] == ["s0", "s1"]
    rec = iq.record(ctx, now=1_800_000_000.0)
    assert rec["ok"] and rec["persisted"] and rec["at"] == 1_800_000_000.0
    assert iq.latest() == {k: v for k, v in rec.items() if k != "persisted"}
    cn = brain_kv.open_conn()
    try:
        keys = [r[0] for r in cn.execute("SELECT key FROM brain_kv")]
    finally:
        cn.close()
    assert keys == [iq.KV_LATEST]                                          # nothing else written
    assert iq.record(ctx, persist=False).get("persisted") is None


def test_load_arcs_reads_what_the_interstitial_record_persisted():
    cn = brain_kv.open_conn()
    try:
        rows = [{"held": {s: complex(i % 3, (i * 7) % 5) for s in arc.ARC}} for i in range(12)]
        arc.record(cn, "sess-1", rows, now=1.0)
        cn.commit()
    finally:
        cn.close()
    (got,) = iq.load_arcs(["sess-1", "missing"])
    assert got["instance"] == "sess-1" and iq.residual(got) is not None


def test_real_fed_shadow_runs_quantise(tmp_path):
    """The shapes fed_run actually produces: plane labels are the Essay's numerals."""
    import importlib.util
    from pathlib import Path

    from src.quipu.qpsi import pcm_cells as pc
    from src.quipu.qpsi import relational_shear as rs

    spec = importlib.util.spec_from_file_location("_rs_fixtures",
                                                  Path(__file__).with_name("test_qpsi_relational_shear.py"))
    fx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fx)
    essay = tmp_path / "essay.md"
    essay.write_text(fx._fx.ESSAY, encoding="utf-8")
    cells, clock, mesh = pc.CellArray(), rs.RelationalClock(), fx._fx._mesh(sigma=0.02)
    clusters = [{"id": "hydraulic", "commodity": "steel", "size": 40}, {"id": "bearing", "commodity": "steel", "size": 25}]
    rng, runs, arcs, gain, snr = random.Random(5), [], [], 1.0, None
    for s in range(5):
        step = fx._deepen_step(cells)
        un = {"vision": 0.30, "touch": 0.22, "smell": 0.21, "body": 0.20, "brain": 0.2 + 0.1 * s, "perception": 0.24}
        out = rs.fed_run(mesh=mesh, step_out=step, clock=clock, unclamped=un, clamped={a: 0.20 for a in un},
                         gain=gain, snr_min=snr, session=f"s{s}", scenarios=24, k=3, seed=11 + s,
                         clusters=clusters, essay=str(essay), contrast=False)
        assert out["ok"]
        gain, snr = out["gain_next"], out["snr_min"]
        runs.append(out)
        rows = [{"held": {a: complex(rng.gauss(0, 1), rng.gauss(0, 1)) for a in arc.ARC}} for _ in range(48)]
        arcs.append({"instance": f"s{s}", "measure": arc.arc_measure(rows).to_json()})
    rec = iq.quantise(iq.contexts_from(arcs, runs))
    assert rec["ok"] and rec["contexts"] == 5 and len(rec["hops"]) == 4
    assert all(isinstance(p, str) for t in runs[0]["shadow_tokens"] for p in [t["plane"]])
    assert sum(h["transitions"] for h in rec["hops"]) > 0                 # the nodes were read, not dropped
    assert rec["quantum"]["basis"] in ("shadow", "shear")
    assert rec["quantum"]["q"] >= rec["quantum"]["epsilon"] == pytest.approx(1 / math.sqrt(48), abs=1e-6)

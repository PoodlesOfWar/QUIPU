"""ueqgm_proofs: the 2026 proofs and claims as UEQGM information-theory relations, gated by status."""
from __future__ import annotations

import json
import math
import sqlite3

import pytest

from src.quipu import ueqgm_engine as E
from src.quipu import ueqgm_proofs as U


def _primes_upto(n):
    sieve = bytearray([1]) * (n + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, int(n ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = bytearray(len(sieve[p * p::p]))
    return [i for i, v in enumerate(sieve) if v]


def test_only_certified_results_are_counted():
    assert {r for r in U.RESULTS if U.counted(r)} == {"riemann_hypothesis", "grh_dirichlet"}
    for rid in ("navier_stokes_forced", "navier_stokes_unforced", "eth_refutation", "vp_neq_vnp",
                "omega_nine_fourths"):
        assert U.RESULTS[rid]["status"] in (U.POSTED, U.CLAIMED) and not U.counted(rid)


def test_logarithmic_integral_matches_known_values():
    assert U.logarithmic_integral(1e6) == pytest.approx(78627.549159, rel=1e-9)
    assert U.logarithmic_integral(1e9) == pytest.approx(50849234.957, rel=1e-9)
    with pytest.raises(ValueError):
        U.logarithmic_integral(1.0)


def test_rh_bound_holds_on_real_primes_and_leaves_about_half_the_bits():
    primes = _primes_upto(200_000)
    for x in (2657, 4096, 10_000, 100_000, 200_000):
        pi_x = sum(1 for p in primes if p <= x)
        r = U.prime_residual_bits(x)
        assert abs(pi_x - r["li"]) < r["error_bound"]                       # Schoenfeld under RH
        assert 0.4 < r["residual_share"] < 0.6
    with pytest.raises(ValueError):
        U.prime_residual_bits(100)


def test_grh_progressions_bound_holds_on_real_primes_mod_7():
    primes = _primes_upto(200_000)
    x = 200_000
    r = U.progression_residual_bits(x, 7)
    assert r["phi_q"] == 6
    for a in range(1, 7):
        theta = sum(math.log(p) for p in primes if p % 7 == a)              # Chebyshev theta, ≈ psi
        assert abs(theta - x / 6) < r["error_bound"]
    assert U.euler_phi(12) == 4 and U.euler_phi(7) == 6 and U.euler_phi(1) == 1


def test_kolmogorov_bits_grow_without_bound_with_enstrophy():
    lo = U.kolmogorov_resolution_bits(0.03, 1.0, grid=8)
    hi = U.kolmogorov_resolution_bits(0.03, 1e6, grid=8)
    assert hi["needed_bits"] > lo["needed_bits"] and hi["deficit_bits"] > 0 and hi["resolved"] is False
    assert U.kolmogorov_resolution_bits(0.03, 0.0)["needed_bits"] == 0.0
    # each 16x in enstrophy is one more bit per axis (eta ~ Omega^-1/4)
    a = U.kolmogorov_resolution_bits(0.03, 100.0, dims=2)["needed_bits"]
    b = U.kolmogorov_resolution_bits(0.03, 1600.0, dims=2)["needed_bits"]
    assert b - a == pytest.approx(2.0)


def test_complexity_relations():
    m = U.matmul_work_bits(1024)
    assert m["work_bits"] == pytest.approx(22.5) and m["saving_bits"] == pytest.approx((2.371339 - 2.25) * 10)
    pd = U.permanent_determinant_bits(7)
    assert pd["permanent_bits"] == pytest.approx(7 + math.log2(7)) and pd["gap_bits"] > 0
    assert U.search_bits(12)["brute_force_bits"] == 12.0
    with pytest.raises(ValueError):
        U.matmul_work_bits(8, omega=1.5)


def test_relations_are_registered_in_the_ueqgm_math_map_with_status():
    for name, entry in U.MATH_MAP_ENTRIES.items():
        assert E.UEQGM_MATH_MAP[name] == entry
    assert "COUNTED" in E.UEQGM_MATH_MAP["prime_residual_bits"]["note"]
    assert "NOT COUNTED" in E.UEQGM_MATH_MAP["matmul_work_bits"]["note"]


def test_evaluate_marks_counted_informative_and_sums_only_certified_bits():
    ev = U.evaluate({"vocab": 100_000, "nodes": 128, "enstrophy": 5.0, "candidates": 12})
    rel = ev["relations"]
    assert ev["counted"] == ["grh_dirichlet", "riemann_hypothesis"]
    assert rel["riemann_hypothesis"]["informative"] is True
    assert ev["counted_residual_bits"] == pytest.approx(
        rel["riemann_hypothesis"]["value"]["residual_bits"] + rel["grh_dirichlet"]["value"]["residual_bits"])
    assert rel["omega_nine_fourths"]["counted"] is False and rel["omega_nine_fourths"]["value"]["n"] == 128
    small = U.evaluate({"vocab": 4096})["relations"]["grh_dirichlet"]
    assert small["informative"] is False                                    # bound exceeds the class mass


def test_publish_reads_live_scales_and_writes_only_its_key():
    c = sqlite3.connect(":memory:")
    c.executescript("""
        CREATE TABLE brain_kv(key TEXT PRIMARY KEY, value TEXT, updated_at TEXT);
        CREATE TABLE mesh_slm_vocab(token_id INTEGER PRIMARY KEY, token TEXT, i INT, j INT, freq INT);
    """)
    c.executemany("INSERT INTO mesh_slm_vocab VALUES(?,?,0,0,1)", [(i, f"t{i}") for i in range(5000)])
    c.execute("INSERT INTO brain_kv VALUES('entirety:vnn:latest', ?, '')", (json.dumps(
        {"semantic": {"n_nodes": 64}, "physical": {"enstrophy": 3.0}, "effective_nu_phys": 0.03}),))
    rec = U.publish(c, now=1.0)
    assert rec["readings"]["vocab"] == 5000 and rec["readings"]["nodes"] == 64
    keys = {k for (k,) in c.execute("SELECT key FROM brain_kv")}
    assert keys == {"entirety:vnn:latest", U.KV_LATEST}
    with pytest.raises(PermissionError):
        U._kv_set(c, "entirety:deepmap:latest", {})
    bare = U.publish(sqlite3.connect(":memory:"), now=1.0)                 # no mesh: the 4096-cell default
    assert bare["scales"]["vocab"] == 4096

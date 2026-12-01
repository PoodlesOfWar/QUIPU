"""ueqgm_proofs: the two relations kept from the 2026 results, and what was removed."""
from __future__ import annotations

import math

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
        assert abs(pi_x - r["li"]) < r["error_bound"]
        assert 0.4 < r["residual_share"] < 0.6
    with pytest.raises(ValueError):
        U.prime_residual_bits(100)


def test_kolmogorov_bits_grow_with_enstrophy_one_bit_per_axis_per_16x():
    lo = U.kolmogorov_resolution_bits(0.03, 1.0, grid=8)
    hi = U.kolmogorov_resolution_bits(0.03, 1e6, grid=8)
    assert hi["needed_bits"] > lo["needed_bits"] and hi["deficit_bits"] > 0 and hi["resolved"] is False
    assert U.kolmogorov_resolution_bits(0.03, 0.0)["needed_bits"] == 0.0
    a = U.kolmogorov_resolution_bits(0.03, 100.0, dims=2)["needed_bits"]
    b = U.kolmogorov_resolution_bits(0.03, 1600.0, dims=2)["needed_bits"]
    assert b - a == pytest.approx(2.0)
    with pytest.raises(ValueError):
        U.kolmogorov_resolution_bits(0.0, 1.0)


def test_only_the_two_kept_relations_are_registered_and_the_removed_ones_are_gone():
    assert set(U.MATH_MAP_ENTRIES) == {"prime_residual_bits", "kolmogorov_resolution_bits"}
    for name, entry in U.MATH_MAP_ENTRIES.items():
        assert E.UEQGM_MATH_MAP[name] == entry
    for gone in ("progression_residual_bits", "matmul_work_bits", "search_bits",
                 "permanent_determinant_bits"):
        assert gone not in E.UEQGM_MATH_MAP and not hasattr(U, gone)
    assert not hasattr(U, "publish") and not hasattr(U, "evaluate")


def test_statuses_are_kept_for_all_seven_results():
    assert len(U.RESULTS) == 7
    assert {r for r, m in U.RESULTS.items() if m["status"] == U.LEAN_CERTIFIED} == {
        "riemann_hypothesis", "grh_dirichlet"}
    assert {m["relation"] for m in U.RESULTS.values()} == {
        "prime_residual_bits", "kolmogorov_resolution_bits", None}

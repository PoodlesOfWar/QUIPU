"""qpsi.interaction_spectra: spectra, spectrograms and coherence, stdlib and numpy alike."""
from __future__ import annotations

import math
import random

import pytest

from src.quipu.qpsi import interaction_spectra as sp


def _tone(f: float, fs: float, n: int, phase: float = 0.0) -> list[float]:
    return [math.sin(2 * math.pi * f * i / fs + phase) for i in range(n)]


@pytest.mark.parametrize("use_numpy", ["1", "0"])
def test_a_tone_peaks_at_its_frequency(monkeypatch, use_numpy):
    monkeypatch.setenv(sp.NUMPY_ENV, use_numpy)
    s = sp.spectrum(_tone(12.5, 100.0, 128), 100.0)
    f = sp.features(s["freqs"], s["power"])
    assert abs(f["dominant_hz"] - 12.5) <= 100.0 / 128
    assert f["flatness"] < 0.1                                       # a tone, not noise
    assert f["band_fraction"][1] > 0.9                               # 12.5 Hz of a 50 Hz Nyquist is the mid band


def test_stdlib_and_numpy_agree(monkeypatch):
    if sp._np is None:
        pytest.skip("numpy not installed")
    rng = random.Random(7)
    x = [rng.gauss(0, 1) for _ in range(96)]
    monkeypatch.setenv(sp.NUMPY_ENV, "1")
    a = sp.spectrogram(x, 50.0, nperseg=32)
    monkeypatch.setenv(sp.NUMPY_ENV, "0")
    b = sp.spectrogram(x, 50.0, nperseg=32)
    assert a["freqs"] == b["freqs"] and len(a["power"]) == len(b["power"])
    for ra, rb in zip(a["power"], b["power"]):
        assert max(abs(u - v) for u, v in zip(ra, rb)) < 1e-9


def test_spectrogram_tracks_a_rising_high_band():
    fs, n = 200.0, 512
    x = [math.sin(2 * math.pi * 5 * i / fs) + (i / n) * math.sin(2 * math.pi * 80 * i / fs) for i in range(n)]
    sg = sp.spectrogram(x, fs, nperseg=64)
    highs = [sp.features(sg["freqs"], row)["band_fraction"][-1] for row in sg["power"]]
    assert highs[-1] > highs[0] and len(sg["times"]) == len(sg["power"])


def test_too_few_points_is_insufficient_data():
    assert sp.spectrum([1.0] * 5, 10.0)["insufficient_data"]
    assert sp.spectrogram([1.0] * 5, 10.0)["insufficient_data"]
    assert sp.coherence([1.0] * 10, [1.0] * 10, 10.0)["insufficient_data"]
    assert sp.features([], [])["insufficient_data"]


def test_coherence_of_a_shared_tone_is_high_and_of_noise_low():
    rng = random.Random(3)
    fs, n = 50.0, 256
    tone = _tone(5.0, fs, n)
    x = [t + 0.1 * rng.gauss(0, 1) for t in tone]
    y = [0.5 * t + 0.1 * rng.gauss(0, 1) for t in _tone(5.0, fs, n, phase=0.7)]
    c = sp.coherence(x, y, fs, nperseg=32)
    k = min(range(len(c["freqs"])), key=lambda i: abs(c["freqs"][i] - 5.0))
    assert c["coherence"][k] > 0.9 and c["peak"] > 0.9
    z = sp.coherence([rng.gauss(0, 1) for _ in range(n)], [rng.gauss(0, 1) for _ in range(n)], fs, nperseg=32)
    assert z["mean"] < 0.5


def test_resample_puts_irregular_events_on_a_uniform_grid():
    vals, step = sp.resample([(0.0, 0.0), (1.0, 1.0), (3.0, 3.0), (4.0, 4.0)], step=1.0)
    assert step == pytest.approx(1.0) and vals == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])
    assert sp.resample([(0.0, 1.0)]) == ([], 0.0)
    assert sp.resample([(1.0, 1.0), (1.0, 2.0)]) == ([], 0.0)


def test_robust_z():
    assert sp.robust_z([1.0, 1.0], 5.0) is None
    assert sp.robust_z([1.0, 2.0, 3.0, 4.0, 5.0], 3.0) == pytest.approx(0.0)
    assert sp.robust_z([1.0, 2.0, 3.0, 4.0, 5.0], 13.0) == pytest.approx(0.6745 * 10.0)
    assert sp.robust_z([2.0, 2.0, 2.0], 9.0) == sp.Z_CAP               # flat history: capped, still JSON
    assert sp.robust_z([2.0, 2.0, 2.0], 2.0) == 0.0

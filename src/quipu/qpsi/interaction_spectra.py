"""interaction_spectra — spectrograms of the fleet's interactions.

QUIPU's analog-cognition coupling runs on one central Weyl rhythm
(docs/ANALOG_COGNITION_QUIPU.md §4); nothing in it looks at a band.  Faults in
robots and AGVs show up as bands: a bearing as rising high-frequency vibration
energy, a drive as motor-current harmonics, a localisation or throughput
problem as a periodic mismatch in the interaction series.  This module is the
band view, and nothing more: pure functions over number lists, no state.

    resample(events, step)       irregular (t, v) -> uniform grid (linear)
    spectrum(values, fs)         one-sided Hann-windowed power spectrum
    spectrogram(values, fs, ..)  short-time spectra (STFT) over hops
    coherence(x, y, fs, ..)      Welch magnitude-squared coherence, per bin
    features(freqs, power)       dominant frequency, centroid, flatness, bands
    robust_z(history, x)         modified z = 0.6745 (x - median) / MAD

Pure stdlib (a direct DFT; windows here are at most a few hundred points).
numpy's FFT is used when it imports and ``QUIPU_SPECTRA_NUMPY`` is not "0";
both paths are tested to agree.  Every function answers ``insufficient_data``
rather than inventing a spectrum from too few points (the *_trend() rule).
"""
from __future__ import annotations

import cmath
import math
import os
from statistics import median
from typing import Any, Optional, Sequence

try:                                    # optional speed-up only
    import numpy as _np
except Exception:                       # pragma: no cover - numpy is installed with the repo
    _np = None

NUMPY_ENV = "QUIPU_SPECTRA_NUMPY"
MIN_POINTS = 16
Z_CAP = 1e6
BANDS = ((0.0, 0.1), (0.1, 0.3), (0.3, 1.0))   # fractions of Nyquist: low, mid, high


def _use_numpy() -> bool:
    return _np is not None and os.environ.get(NUMPY_ENV, "1").strip() != "0"


def _hann(n: int) -> list[float]:
    if n <= 1:
        return [1.0] * n
    return [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (n - 1)) for i in range(n)]


def _dft(seg: Sequence[float]) -> list[complex]:
    """One-sided DFT X[0..n//2]."""
    n = len(seg)
    if _use_numpy():
        return [complex(c) for c in _np.fft.rfft(_np.asarray(seg, dtype=float))]
    out = []
    for k in range(n // 2 + 1):
        w = -2j * math.pi * k / n
        out.append(sum(x * cmath.exp(w * i) for i, x in enumerate(seg)))
    return out


def _windowed(seg: Sequence[float], win: Sequence[float]) -> list[float]:
    m = sum(seg) / len(seg)
    return [(x - m) * w for x, w in zip(seg, win)]


def resample(events: Sequence[tuple[float, float]], step: float | None = None,
             max_points: int = 512) -> tuple[list[float], float]:
    """Linear interpolation of irregular ``(t, v)`` events onto a uniform grid.
    ``step`` defaults to the median gap.  Returns ``(values, step)``; ``([], 0.0)`` if too few."""
    ev = sorted((float(t), float(v)) for t, v in events)
    if len(ev) < 2:
        return [], 0.0
    gaps = [b[0] - a[0] for a, b in zip(ev, ev[1:]) if b[0] > a[0]]
    if not gaps:
        return [], 0.0
    step = float(step) if step and step > 0 else median(gaps)
    span = ev[-1][0] - ev[0][0]
    n = min(max_points, int(span / step) + 1)
    if n < 2:
        return [], 0.0
    step = span / (n - 1)
    out, j = [], 0
    for i in range(n):
        t = ev[0][0] + i * step
        while j < len(ev) - 2 and ev[j + 1][0] < t:
            j += 1
        (t0, v0), (t1, v1) = ev[j], ev[j + 1]
        out.append(v0 if t1 <= t0 else v0 + (v1 - v0) * (min(max(t, t0), t1) - t0) / (t1 - t0))
    return out, step


def spectrum(values: Sequence[float], fs: float) -> dict[str, Any]:
    """One-sided power spectrum of the whole series (mean removed, Hann window)."""
    n = len(values)
    if n < MIN_POINTS or fs <= 0:
        return {"insufficient_data": True, "n": n}
    X = _dft(_windowed(values, _hann(n)))
    return {"freqs": [k * fs / n for k in range(len(X))], "power": [abs(c) ** 2 / n for c in X], "n": n}


def spectrogram(values: Sequence[float], fs: float, nperseg: int = 64,
                hop: int | None = None) -> dict[str, Any]:
    """Short-time power spectra: one row per hop, each row a Hann-windowed segment's spectrum."""
    n = len(values)
    nperseg = max(8, min(int(nperseg), n))
    hop = max(1, int(hop or nperseg // 2))
    if n < MIN_POINTS or fs <= 0:
        return {"insufficient_data": True, "n": n}
    win = _hann(nperseg)
    times, rows = [], []
    for start in range(0, n - nperseg + 1, hop):
        X = _dft(_windowed(values[start:start + nperseg], win))
        rows.append([abs(c) ** 2 / nperseg for c in X])
        times.append((start + nperseg / 2) / fs)
    return {"freqs": [k * fs / nperseg for k in range(nperseg // 2 + 1)], "times": times, "power": rows,
            "nperseg": nperseg, "hop": hop, "n": n}


def coherence(x: Sequence[float], y: Sequence[float], fs: float, nperseg: int = 32) -> dict[str, Any]:
    """Welch magnitude-squared coherence |Sxy|^2 / (Sxx Syy) per bin, averaged over half-overlapping
    segments.  1 where the two series move together at that frequency, 0 where they do not."""
    n = min(len(x), len(y))
    nperseg = max(8, min(int(nperseg), n // 2 if n >= 16 else n))
    if n < MIN_POINTS or fs <= 0 or n < 2 * nperseg:
        return {"insufficient_data": True, "n": n}
    win, hop = _hann(nperseg), nperseg // 2
    m = nperseg // 2 + 1
    sxx, syy, sxy = [0.0] * m, [0.0] * m, [0j] * m
    for start in range(0, n - nperseg + 1, hop):
        X = _dft(_windowed(x[start:start + nperseg], win))
        Y = _dft(_windowed(y[start:start + nperseg], win))
        for k in range(m):
            sxx[k] += abs(X[k]) ** 2
            syy[k] += abs(Y[k]) ** 2
            sxy[k] += X[k] * Y[k].conjugate()
    coh = [(abs(sxy[k]) ** 2 / (sxx[k] * syy[k])) if sxx[k] > 1e-18 and syy[k] > 1e-18 else 0.0
           for k in range(m)]
    freqs = [k * fs / nperseg for k in range(m)]
    inner = coh[1:] or coh                             # the mean is removed per segment: skip DC
    return {"freqs": freqs, "coherence": coh, "mean": sum(inner) / len(inner), "peak": max(inner), "n": n}


def features(freqs: Sequence[float], power: Sequence[float]) -> dict[str, Any]:
    """Dominant frequency, spectral centroid, flatness (1 = noise, ~0 = a pure tone), the energy in
    each of BANDS (fractions of Nyquist), and peak-to-mean ratio (how periodic the series is)."""
    if not power or len(freqs) != len(power) or len(power) < 3:
        return {"insufficient_data": True}
    f, p = list(freqs[1:]), [max(0.0, v) for v in power[1:]]     # DC carries no shape after mean removal
    total = sum(p)
    if total <= 1e-18:
        return {"dominant_hz": 0.0, "centroid_hz": 0.0, "flatness": 1.0, "bands": [0.0] * len(BANDS),
                "band_fraction": [0.0] * len(BANDS), "peak_to_mean": 0.0, "total": 0.0}
    k = max(range(len(p)), key=lambda i: p[i])
    nyq = freqs[-1] or 1.0
    bands = [sum(v for fr, v in zip(f, p) if lo * nyq <= fr < hi * nyq or (hi == 1.0 and fr == nyq))
             for lo, hi in BANDS]
    geo = math.exp(sum(math.log(v + 1e-18) for v in p) / len(p))
    return {"dominant_hz": f[k], "centroid_hz": sum(fr * v for fr, v in zip(f, p)) / total,
            "flatness": geo / (total / len(p)), "bands": bands, "band_fraction": [b / total for b in bands],
            "peak_to_mean": p[k] / (total / len(p)), "total": total}


def robust_z(history: Sequence[float], x: float) -> Optional[float]:
    """Modified z-score of ``x`` against ``history`` (0.6745 (x - median) / MAD), the outlier rule of
    qpsi.relational_shear.clamp_outlier, clipped to ±Z_CAP so it stays valid JSON.  None with fewer than
    3 points; against a flat history any departure is ±Z_CAP."""
    h = [float(v) for v in history]
    if len(h) < 3:
        return None
    med = median(h)
    mad = median(abs(v - med) for v in h)
    if mad <= 1e-12:
        return 0.0 if abs(x - med) <= 1e-12 else math.copysign(Z_CAP, x - med)
    return max(-Z_CAP, min(Z_CAP, 0.6745 * (x - med) / mad))

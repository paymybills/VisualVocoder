"""
Schroeder reverb, scipy.lfilter form.

A feedback-comb is a sparse IIR:  y[n] = x[n] + g * y[n-L]
                                  -> b = [1], a = [1, 0,..,0,-g]  (length L+1)

An allpass is:   y[n] = -x[n] + d[n-L] ;  d[n] = x[n] + g*d[n-L]
                                  -> b = [-1, 0,..,0, 1-g^2]
                                  -> a = [1,  0,..,0, -g]

scipy.signal.lfilter handles these efficiently with persistent zi state,
so the whole block runs in one C call instead of a Python loop.

A simple per-comb damping LP would change `g` into a frequency-dependent
feedback, which scipy can't express as a single linear filter. We get a
similar warm character by post-filtering the wet output with a one-pole
LP, which is good enough for a "darkened plate" sound.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.signal import lfilter

# Lengths in samples at 44.1 kHz - scaled at construction.
_COMB_LENS_44K = [1116, 1188, 1277, 1356]
_ALLPASS_LENS_44K = [556, 441]


class _CombSparse:
    def __init__(self, length: int, feedback: float):
        self.b = np.array([1.0], dtype=np.float64)
        a = np.zeros(length + 1, dtype=np.float64)
        a[0] = 1.0
        a[length] = -feedback
        self.a = a
        self.zi = np.zeros(length, dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = lfilter(self.b, self.a, x.astype(np.float64), zi=self.zi)
        return y


class _AllpassSparse:
    def __init__(self, length: int, feedback: float = 0.5):
        # y = -x + g*x[n-L] would not be allpass; the standard form is:
        #   y[n] = -g*x[n] + x[n-L] + g*y[n-L]
        b = np.zeros(length + 1, dtype=np.float64)
        b[0] = -feedback
        b[length] = 1.0
        a = np.zeros(length + 1, dtype=np.float64)
        a[0] = 1.0
        a[length] = -feedback
        self.b = b
        self.a = a
        self.zi = np.zeros(length, dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = lfilter(self.b, self.a, x.astype(np.float64), zi=self.zi)
        return y


class SchroederReverb:
    def __init__(self, sample_rate: int, room: float = 0.84, damp: float = 0.4):
        scale = sample_rate / 44100.0
        comb_lens = [max(2, int(round(L * scale))) for L in _COMB_LENS_44K]
        ap_lens = [max(2, int(round(L * scale))) for L in _ALLPASS_LENS_44K]
        self._combs = [_CombSparse(L, room) for L in comb_lens]
        self._aps = [_AllpassSparse(L, 0.5) for L in ap_lens]

        # One-pole LP for the "damping" characteristic, since we can't fold
        # damping into the sparse comb without losing the lfilter shortcut.
        # damp in [0,1] mapped to a smoothing coefficient.
        damp = max(0.0, min(0.99, damp))
        # Higher damp -> darker tail.
        cutoff = 8000.0 * (1.0 - damp) + 800.0
        rc = 1.0 / (2.0 * math.pi * cutoff)
        dt = 1.0 / sample_rate
        a = dt / (rc + dt)
        self._lp_b = np.array([a], dtype=np.float64)
        self._lp_a = np.array([1.0, -(1.0 - a)], dtype=np.float64)
        self._lp_zi = np.zeros(1, dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        # Sum of combs.
        y = np.zeros_like(x, dtype=np.float64)
        for c in self._combs:
            y = y + c.process(x)
        y *= 0.25
        # Allpasses in series.
        for ap in self._aps:
            y = ap.process(y)
        # Damping LP at the end.
        y, self._lp_zi = lfilter(self._lp_b, self._lp_a, y, zi=self._lp_zi)
        return y.astype(np.float32, copy=False)

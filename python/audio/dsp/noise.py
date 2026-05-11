"""
High-passed white noise for the vocoder carrier.

Pure sawtooth carriers can't reproduce consonants like S, T, F because
they have no high-frequency stochastic content. Mixing a small amount
(~5-15%) of HP-filtered noise into the carrier makes vocoded speech
intelligible without changing the pitched character.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.signal import lfilter


class HPNoise:
    def __init__(self, sample_rate: int, cutoff_hz: float = 3000.0):
        self.sr = sample_rate
        # Simple one-pole highpass: y[n] = a*(y[n-1] + x[n] - x[n-1])
        # converted to biquad form for use with lfilter.
        rc = 1.0 / (2.0 * math.pi * cutoff_hz)
        dt = 1.0 / sample_rate
        a = rc / (rc + dt)
        # y[n] - a*y[n-1] = a*x[n] - a*x[n-1]
        self._b = np.array([a, -a], dtype=np.float64)
        self._a = np.array([1.0, -a], dtype=np.float64)
        self._zi = np.zeros(1, dtype=np.float64)

    def render(self, n_frames: int) -> np.ndarray:
        x = np.random.randn(n_frames).astype(np.float64) * 0.5
        y, self._zi = lfilter(self._b, self._a, x, zi=self._zi)
        return y.astype(np.float32, copy=False)

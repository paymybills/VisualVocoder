"""
Per-sample parameter smoothing.

Gesture/UI parameters arrive at ~30-60 Hz. Audio runs at 48 kHz. Without
smoothing across the audio block, every parameter change produces a step
discontinuity which is audible as a "zip" or click.

A one-pole lowpass with a configurable time constant (in seconds) gives
smooth, perceptually neutral parameter motion.

    y[n] = y[n-1] + a * (target - y[n-1])

where a = 1 - exp(-1 / (tau * sample_rate)).
"""

from __future__ import annotations

import math
import numpy as np


class SmoothedParam:
    __slots__ = ("_value", "_target", "_a", "sr")

    def __init__(self, initial: float, time_constant: float, sample_rate: int):
        self.sr = sample_rate
        self._value = float(initial)
        self._target = float(initial)
        self.set_time_constant(time_constant)

    def set_time_constant(self, tau_seconds: float) -> None:
        tau = max(tau_seconds, 1.0 / self.sr)
        self._a = 1.0 - math.exp(-1.0 / (tau * self.sr))

    def set_target(self, target: float) -> None:
        self._target = float(target)

    def snap(self, value: float) -> None:
        self._value = float(value)
        self._target = float(value)

    def render(self, n_frames: int, out: np.ndarray | None = None) -> np.ndarray:
        """Generate n_frames samples ramping toward target. Returns a (n,) array."""
        if out is None:
            out = np.empty(n_frames, dtype=np.float32)
        v = self._value
        t = self._target
        a = self._a
        # Closed-form for a one-pole exponential approach is faster than a Python
        # loop. After n steps the value is t - (t - v) * (1 - a)**n. We need
        # the per-sample sequence, so build it via cumulative product.
        # decay[k] = (1-a)**k
        if n_frames == 0:
            return out
        one_minus_a = 1.0 - a
        # Avoid overflow for tiny tau - one_minus_a is in [0, 1).
        ks = np.arange(1, n_frames + 1, dtype=np.float64)
        decay = np.power(one_minus_a, ks)
        out[:] = (t - (t - v) * decay).astype(np.float32)
        self._value = float(out[-1])
        return out


def map_exp(value01: float, lo_hz: float, hi_hz: float) -> float:
    """Map a normalized [0,1] control to an exponential frequency range.
    Ear-natural for filter cutoffs, oscillator pitch, etc."""
    value01 = max(0.0, min(1.0, value01))
    return lo_hz * ((hi_hz / lo_hz) ** value01)

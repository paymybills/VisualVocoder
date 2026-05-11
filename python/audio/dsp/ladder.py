"""
Stilson/Smith Moog ladder filter (zero-delay-feedback simplified form).

Four cascaded one-pole lowpasses with negative feedback around the chain
to provide resonance. This is the classic warm Moog sound. For per-sample
modulation of cutoff/resonance we run the inner loop in Python; for a
block of 512 samples that's still well under 1 ms on a modern CPU thanks
to numpy float ops on scalars being cheap when the loop is tight enough.

If this becomes a bottleneck we can move it to numba or a C ext.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _ladder_inner(
    x: np.ndarray, g: np.ndarray, k: np.ndarray, s: np.ndarray
) -> np.ndarray:
    n = x.shape[0]
    out = np.empty(n, dtype=np.float64)
    s0 = s[0]; s1 = s[1]; s2 = s[2]; s3 = s[3]
    for i in range(n):
        gi = g[i]; ki = k[i]
        u = x[i] - ki * s3
        # tanh saturation in feedback path
        u = math.tanh(u)
        s0 += gi * (u - s0)
        s1 += gi * (s0 - s1)
        s2 += gi * (s1 - s2)
        s3 += gi * (s2 - s3)
        out[i] = s3
    s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3
    return out


class MoogLadder:
    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        self._s = np.zeros(4, dtype=np.float64)  # 4 lowpass states

    def reset(self) -> None:
        self._s[:] = 0.0

    def process(
        self,
        x: np.ndarray,
        cutoff_hz: np.ndarray | float,
        resonance: np.ndarray | float,
    ) -> np.ndarray:
        """
        x : (n,) float32 input
        cutoff_hz : scalar or (n,) Hz
        resonance : scalar or (n,) in [0, 1] - 1.0 is on the edge of self-osc
        """
        n = x.shape[0]

        if np.isscalar(cutoff_hz):
            cutoff_arr = np.full(n, float(cutoff_hz), dtype=np.float64)
        else:
            cutoff_arr = cutoff_hz.astype(np.float64, copy=False)

        if np.isscalar(resonance):
            res_arr = np.full(n, float(resonance), dtype=np.float64)
        else:
            res_arr = resonance.astype(np.float64, copy=False)

        # Clamp to safe ranges.
        np.clip(cutoff_arr, 20.0, self.sr * 0.45, out=cutoff_arr)
        np.clip(res_arr, 0.0, 0.98, out=res_arr)

        # Pre-compute g coefficients (one-pole tuning per sample).
        # g = tan(pi * fc / sr) approximated via the bilinear-style
        # 1 - exp(-2*pi*fc/sr) for stability at high fc.
        g = 1.0 - np.exp(-2.0 * math.pi * cutoff_arr / self.sr)

        # Resonance feedback amount (k in [0, 4]).
        k = 4.0 * res_arr

        x_in = np.ascontiguousarray(x, dtype=np.float64)
        out = _ladder_inner(x_in, g, k, self._s)
        return out.astype(np.float32, copy=False)

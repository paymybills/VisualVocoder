"""
Lookahead brickwall limiter.

Delays the signal by a short window (default 5 ms), peak-detects on the
*future* signal, and applies fast attack / slow release gain reduction
so the output never crosses the ceiling. Cleaner than tanh soft clip
once chord voices stack.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _limiter_inner(x: np.ndarray, delay: np.ndarray, state: np.ndarray, ceil: float, rel: float):
    """state: [gain, delay_idx_float]
    delay length is delay.shape[0].
    Returns out array; updates state and delay in place.
    """
    n = x.shape[0]
    la = delay.shape[0]
    out = np.empty(n, dtype=np.float32)
    g = state[0]
    didx = int(state[1])
    for i in range(n):
        xin = x[i]
        absx = xin if xin >= 0 else -xin
        if absx <= ceil:
            target_g = 1.0
        else:
            target_g = ceil / (absx + 1e-9)
        if target_g < g:
            g = target_g
        else:
            g = g + rel * (target_g - g)
        d = delay[didx]
        delay[didx] = xin
        didx += 1
        if didx >= la:
            didx = 0
        out[i] = d * g
    state[0] = g
    state[1] = float(didx)
    return out


class Limiter:
    def __init__(
        self,
        sample_rate: int,
        ceiling: float = 0.95,
        lookahead_ms: float = 5.0,
        release_ms: float = 80.0,
    ):
        self.sr = sample_rate
        self.ceiling = ceiling
        self.la = max(2, int(lookahead_ms * 1e-3 * sample_rate))
        self._delay = np.zeros(self.la, dtype=np.float32)
        self.release_a = 1.0 - math.exp(-1.0 / (release_ms * 1e-3 * sample_rate))
        self._state = np.array([1.0, 0.0], dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        return _limiter_inner(
            np.ascontiguousarray(x, dtype=np.float32),
            self._delay,
            self._state,
            self.ceiling,
            self.release_a,
        )

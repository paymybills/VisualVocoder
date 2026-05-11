"""
Channel vocoder (16-band).

Classic analysis/synthesis vocoder:
    1. Split modulator (voice) into N bandpass channels.
    2. Envelope-follow each modulator band (rectify + lowpass).
    3. Split carrier (synth) into N matching bandpass channels.
    4. Multiply each carrier band by its modulator envelope.
    5. Sum carrier bands.

Implementation:
    - Bands log-spaced from f_lo..f_hi.
    - Each band is an RBJ biquad bandpass run via scipy.signal.lfilter,
      which keeps state across blocks via zi/zf and processes a whole
      block in one C call. ~10x faster than a Python per-sample loop.
    - The envelope follower is the only true per-sample loop; it's a
      tight numpy ufunc loop and runs comfortably inside our budget.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.signal import lfilter
from numba import njit


@njit(cache=True, fastmath=True)
def _env_follower(rectified: np.ndarray, env: np.ndarray, att: float, rel: float) -> np.ndarray:
    """Asymmetric per-sample envelope follower, vectorized across bands.

    rectified : (n_bands, frames) float64
    env       : (n_bands,) float64 - state, updated in place semantics via return
    Returns envs (n_bands, frames) float64.
    """
    n_bands, frames = rectified.shape
    out = np.empty_like(rectified)
    for i in range(frames):
        for b in range(n_bands):
            r = rectified[b, i]
            if r > env[b]:
                env[b] = env[b] + att * (r - env[b])
            else:
                env[b] = env[b] + rel * (r - env[b])
            out[b, i] = env[b]
    return out


def _biquad_bp_coeffs(fc: float, q: float, sr: int):
    """RBJ cookbook bandpass (constant 0 dB peak gain). Returns (b, a)."""
    w0 = 2.0 * math.pi * fc / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b = np.array([alpha, 0.0, -alpha], dtype=np.float64)
    a = np.array([1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha], dtype=np.float64)
    b /= a[0]
    a /= a[0]
    return b, a


class _BiquadBank:
    """N parallel biquads driven by the same input. Returns (N, n_frames)."""

    def __init__(self, freqs_hz: np.ndarray, q: float, sample_rate: int):
        self.n = len(freqs_hz)
        self.b = np.empty((self.n, 3), dtype=np.float64)
        self.a = np.empty((self.n, 3), dtype=np.float64)
        # Filter state per band - shape (n_bands, 2) for an order-2 filter.
        self.zi = np.zeros((self.n, 2), dtype=np.float64)
        for i, f in enumerate(freqs_hz):
            b, a = _biquad_bp_coeffs(float(f), q, sample_rate)
            self.b[i] = b
            self.a[i] = a

    def process(self, x: np.ndarray) -> np.ndarray:
        x64 = x.astype(np.float64, copy=False)
        out = np.empty((self.n, x64.shape[0]), dtype=np.float64)
        for i in range(self.n):
            y, self.zi[i] = lfilter(self.b[i], self.a[i], x64, zi=self.zi[i])
            out[i] = y
        return out


class Vocoder:
    """16-band channel vocoder. Mono in, mono out."""

    def __init__(
        self,
        sample_rate: int,
        n_bands: int = 16,
        f_lo: float = 120.0,
        f_hi: float = 7500.0,
        q: float = 8.0,
        env_attack_ms: float = 5.0,
        env_release_ms: float = 25.0,
    ):
        self.sr = sample_rate
        self.n_bands = n_bands
        self.freqs = np.geomspace(f_lo, f_hi, n_bands)

        self.analysis = _BiquadBank(self.freqs, q, sample_rate)
        self.synthesis = _BiquadBank(self.freqs, q, sample_rate)

        self.attack_a = 1.0 - math.exp(-1.0 / (env_attack_ms * 1e-3 * sample_rate))
        self.release_a = 1.0 - math.exp(-1.0 / (env_release_ms * 1e-3 * sample_rate))
        self._env = np.zeros(n_bands, dtype=np.float64)

    def process(
        self,
        modulator: np.ndarray,
        carrier: np.ndarray,
        wet: float = 1.0,
    ) -> np.ndarray:
        frames = modulator.shape[0]
        if carrier.shape[0] != frames:
            raise ValueError("modulator and carrier must be same length")

        mod_bands = self.analysis.process(modulator)   # (n_bands, frames)
        car_bands = self.synthesis.process(carrier)    # (n_bands, frames)

        rectified = np.ascontiguousarray(np.abs(mod_bands))
        envs = _env_follower(rectified, self._env, self.attack_a, self.release_a)

        # Multiply and sum.
        out = np.sum(car_bands * envs, axis=0)

        # Makeup gain - vocoded output sits well below carrier level.
        out *= 4.0

        wet = max(0.0, min(1.0, wet))
        if wet >= 1.0:
            mixed = out
        else:
            mixed = (1.0 - wet) * carrier.astype(np.float64) + wet * out

        return mixed.astype(np.float32, copy=False)

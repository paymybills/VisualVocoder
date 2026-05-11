"""
Supersaw oscillator.

7 detuned saw oscillators (1 center + 6 spread) summed with mild gain
falloff on the outer voices. The "fat" sound comes from the chorus-like
beating between detuned oscillators.

Saws are generated as naive ramp [-1, 1] from a phase accumulator. This
aliases above ~6 kHz at 48 kHz sample rate - good enough for now; we can
swap in PolyBLEP later if it's bothersome.
"""

from __future__ import annotations

import numpy as np


# Detune ratios (in semitones) for the 6 outer voices, symmetric around center.
# Roughly the JP-8000 supersaw spread.
_DETUNE_SEMIS = np.array([-0.18, -0.11, -0.04, 0.04, 0.11, 0.18], dtype=np.float64)
_OUTER_GAIN = 0.7  # outer voices quieter than center


class Supersaw:
    """
    A single-note supersaw. For polyphony, instantiate multiple.

    Parameters of interest:
      freq_hz   - base pitch
      detune    - 0..1, scales the detune spread
      mix       - 0..1, blend between pure center voice (0) and full 7-voice (1)
    """

    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        # 7 phases in [0, 1)
        self._phases = np.zeros(7, dtype=np.float64)
        # Stagger initial phases so we don't get a single-cycle transient at start.
        self._phases[:] = np.linspace(0.0, 1.0, 7, endpoint=False)

    def render(
        self,
        n_frames: int,
        freq_hz: float,
        detune: float,
        mix: float,
    ) -> np.ndarray:
        detune = max(0.0, min(1.0, detune))
        mix = max(0.0, min(1.0, mix))

        # Detune spread: at detune=1.0, outer voices land on _DETUNE_SEMIS.
        semis = _DETUNE_SEMIS * detune
        ratios = np.power(2.0, semis / 12.0)  # (6,)
        # 7 frequencies: outer voices then center
        freqs = np.empty(7, dtype=np.float64)
        freqs[:6] = freq_hz * ratios
        freqs[6] = freq_hz

        increments = freqs / self.sr  # (7,)

        # Build phase ramps per voice, vectorized.
        # phases shape: (7, n_frames)
        steps = np.arange(1, n_frames + 1, dtype=np.float64)
        ramps = self._phases[:, None] + increments[:, None] * steps[None, :]
        # Wrap to [0, 1)
        ramps = ramps - np.floor(ramps)
        # Save next phase
        self._phases = ramps[:, -1].copy()

        # Saw in [-1, 1]
        saws = (ramps * 2.0 - 1.0).astype(np.float32)  # (7, n_frames)

        center = saws[6]
        outers = saws[:6].sum(axis=0) * (_OUTER_GAIN / 6.0)

        # mix=0 -> pure center, mix=1 -> center + outers, normalized to keep loudness comparable
        full = center * 0.5 + outers
        out = (1.0 - mix) * center + mix * full
        # Light overall trim so peak levels stay under ~0.9 with full mix.
        out *= 0.6
        return out.astype(np.float32, copy=False)

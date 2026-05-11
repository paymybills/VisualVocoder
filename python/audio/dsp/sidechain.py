"""
Sidechain ducker.

trigger() at a sample offset within the next block forces gain to
`floor` instantly, then releases back to 1.0 over `release_ms`. Apply
to the bus you want to duck (typically bass + pads) using the kick's
trigger times.

This is *not* a real compressor reading the kick signal; it's a fast
envelope retrigger keyed by the kick's sequencer hits. Cleaner and
cheaper. Default settings give the classic "house pump" feel.
"""

from __future__ import annotations

import math
import numpy as np


class SidechainDucker:
    def __init__(
        self,
        sample_rate: int,
        amount: float = 0.55,    # 0=no duck, 1=duck to silence
        attack_ms: float = 5.0,
        release_ms: float = 180.0,
    ):
        self.sr = sample_rate
        self.amount = max(0.0, min(1.0, amount))
        self.attack_a = 1.0 - math.exp(-1.0 / (attack_ms * 1e-3 * sample_rate))
        self.release_a = 1.0 - math.exp(-1.0 / (release_ms * 1e-3 * sample_rate))
        self._gain = 1.0
        self._target = 1.0
        self._pending_offsets: list[int] = []

    def trigger(self, sample_offset: int) -> None:
        self._pending_offsets.append(max(0, int(sample_offset)))

    def process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        pending = sorted({max(0, min(n - 1, p)) for p in self._pending_offsets})
        self._pending_offsets = []
        floor = 1.0 - self.amount

        # Build the gain envelope in segments between trigger points.
        gain_env = np.empty(n, dtype=np.float32)
        # Boundaries (start sample of each segment).
        bounds = [0] + pending + [n]
        # Dedup so we don't have zero-length segments.
        bounds = sorted(set(bounds))
        g = self._gain
        target = self._target

        for i in range(len(bounds) - 1):
            s = bounds[i]
            e = bounds[i + 1]
            if i > 0:
                # A trigger occurs at boundary s: snap gain to floor.
                g = floor
                target = 1.0
            length = e - s
            if length == 0:
                continue
            # Toward target: pick coefficient based on direction.
            a = self.attack_a if target < g else self.release_a
            ks = np.arange(1, length + 1, dtype=np.float64)
            decay = np.power(1.0 - a, ks)
            seg = (target - (target - g) * decay).astype(np.float32, copy=False)
            gain_env[s:e] = seg
            g = float(seg[-1])

        self._gain = g
        self._target = target
        return x * gain_env

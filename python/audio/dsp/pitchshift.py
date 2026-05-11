"""
Granular pitch shifter (vectorized).

Two overlapping playback heads read from a circular delay buffer at
ratio = 2^(semis/12). Heads are staggered by half a grain and windowed
with a hann; when one fades out the other has just faded in, hiding the
splice.

Vectorized: per block we precompute each head's read indices and window
weights as arrays, do one fancy-indexed lookup with linear interpolation,
then sum. ~10x faster than the per-sample loop and well inside the
realtime budget.
"""

from __future__ import annotations

import math
import numpy as np


class GrainPitchShifter:
    def __init__(self, sample_rate: int, grain_ms: float = 80.0):
        self.sr = sample_rate
        self.grain_size = int(sample_rate * grain_ms * 1e-3)
        # Buffer big enough for up to an octave-down shift plus a grain of slack.
        self.buf_size = max(self.grain_size * 4, sample_rate)
        self._buf = np.zeros(self.buf_size, dtype=np.float32)
        self._w = 0  # write index

        gs = self.grain_size
        # Two heads, staggered.
        self._read = np.array([0.0, gs * 0.5], dtype=np.float64)
        self._gpos = np.array([0.0, gs * 0.5], dtype=np.float64)

        n = gs
        self._window = (0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(n) / max(1, n - 1))).astype(np.float64)

    def reset(self) -> None:
        self._buf.fill(0)
        self._w = 0
        gs = self.grain_size
        self._read[:] = [0.0, gs * 0.5]
        self._gpos[:] = [0.0, gs * 0.5]

    def process(self, x: np.ndarray, semis: float) -> np.ndarray:
        n = x.shape[0]
        ratio = 2.0 ** (semis / 12.0)
        bs = self.buf_size
        gs = self.grain_size
        win = self._window
        buf = self._buf

        # 1) Write all incoming samples in a single contiguous (or two-segment)
        #    slice. Faster than a per-sample loop.
        end = self._w + n
        if end <= bs:
            buf[self._w:end] = x
        else:
            first = bs - self._w
            buf[self._w:] = x[:first]
            buf[: end - bs] = x[first:]
        self._w = end % bs

        # 2) Process two heads block-wise, handling per-head grain wraparound
        #    by splitting at the wrap point into at most two sub-blocks.
        out = np.zeros(n, dtype=np.float64)
        for h in range(2):
            r = self._read[h]
            gp = self._gpos[h]
            i = 0
            while i < n:
                # Samples until this grain wraps to a new start.
                remain_grain = max(1, int(math.ceil(gs - gp)))
                k = min(n - i, remain_grain)

                # Read indices for this sub-block.
                ks = np.arange(k, dtype=np.float64)
                read_pos = r + ks * ratio
                idx = np.mod(read_pos, bs)
                i0 = idx.astype(np.int64)
                i1 = (i0 + 1) % bs
                frac = idx - i0
                samples = buf[i0] * (1.0 - frac) + buf[i1] * frac

                gpos = gp + ks
                # Clamp to safe window range; the wraparound is handled
                # by the loop boundary k.
                np.clip(gpos, 0.0, gs - 1, out=gpos)
                w = win[gpos.astype(np.int64)]

                out[i:i + k] += samples * w

                r = (read_pos[-1] + ratio) % bs
                gp = gp + k
                if gp >= gs:
                    # New grain starts gs samples behind the writer (recent audio).
                    r = (self._w - gs) % bs
                    gp = 0.0
                i += k

            self._read[h] = r
            self._gpos[h] = gp

        return out.astype(np.float32, copy=False)

"""
Feedback delay line, vectorized per-block.

Trick: when delay_samples >= block_size the read indices for the whole
block point into already-written history. We can do one fancy-indexed
read, then write the input + delayed*feedback in one slice copy. Falls
back to a per-sample loop only when delay_samples < block_size (which
isn't useful for an FX echo anyway).
"""

from __future__ import annotations

import numpy as np


class FeedbackDelay:
    def __init__(self, sample_rate: int, max_seconds: float = 2.0):
        self.sr = sample_rate
        self.size = int(sample_rate * max_seconds)
        self._buf = np.zeros(self.size, dtype=np.float32)
        self._w = 0

    def process(self, x: np.ndarray, delay_samples: int, feedback: float) -> np.ndarray:
        n = x.shape[0]
        size = self.size
        delay_samples = max(1, min(size - 1, int(delay_samples)))
        buf = self._buf
        w = self._w

        if delay_samples >= n:
            # Block-vectorized path.
            idx = (np.arange(n, dtype=np.int64) + w - delay_samples) % size
            out = buf[idx].copy()
            new_vals = (x + out * feedback).astype(np.float32, copy=False)
            end = w + n
            if end <= size:
                buf[w:end] = new_vals
            else:
                first = size - w
                buf[w:] = new_vals[:first]
                buf[: end - size] = new_vals[first:]
            self._w = end % size
            return out

        # Short delays: fall back to scalar loop.
        out = np.empty(n, dtype=np.float32)
        for i in range(n):
            r = (w - delay_samples) % size
            d = buf[r]
            buf[w] = x[i] + d * feedback
            out[i] = d
            w += 1
            if w >= size:
                w = 0
        self._w = w
        return out

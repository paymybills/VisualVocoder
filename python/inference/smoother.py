"""
One-Euro Filter Bank for landmark smoothing.

The One-Euro filter is an adaptive low-pass filter that provides
low jitter at rest and low lag during fast movements. We maintain
one filter per landmark coordinate per hand.

Reference: Casiez, Roussel, Vogel (CHI 2012)
"""

import math
import time


class OneEuroFilter:
    """Single channel One-Euro adaptive low-pass filter."""

    def __init__(self, freq: float = 60.0, min_cutoff: float = 1.0,
                 beta: float = 0.007, d_cutoff: float = 1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _smoothing_factor(t_e: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * t_e
        return r / (r + 1.0)

    def __call__(self, x: float, t: float = None) -> float:
        if t is None:
            t = time.monotonic()

        if self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        t_e = t - self._t_prev
        if t_e <= 0.0:
            t_e = 1.0 / self.freq
        self._t_prev = t

        # derivative estimation
        a_d = self._smoothing_factor(t_e, self.d_cutoff)
        dx = (x - self._x_prev) / t_e
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # adaptive cutoff
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._smoothing_factor(t_e, cutoff)

        # filtered value
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat

        return x_hat

    def reset(self):
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


class FilterBank:
    """
    Filter bank for smoothing all MediaPipe hand landmarks.
    
    21 landmarks × 3 coordinates (x, y, z) = 63 filters per hand.
    Two hands = 126 filters total.
    """

    def __init__(self, num_landmarks: int = 21, num_coords: int = 3,
                 freq: float = 60.0, min_cutoff: float = 1.5,
                 beta: float = 0.01, d_cutoff: float = 1.0):
        self.num_landmarks = num_landmarks
        self.num_coords = num_coords

        # filters[hand_label][landmark_idx][coord_idx]
        self.filters = {}
        for label in ("Left", "Right"):
            self.filters[label] = [
                [OneEuroFilter(freq, min_cutoff, beta, d_cutoff)
                 for _ in range(num_coords)]
                for _ in range(num_landmarks)
            ]

    def smooth(self, hand_label: str, landmarks, t: float = None):
        """
        Smooth a list of landmarks for one hand.
        
        Args:
            hand_label: "Left" or "Right"
            landmarks: list of (x, y, z) tuples or mediapipe landmark objects
            t: timestamp (monotonic seconds)
            
        Returns:
            list of smoothed (x, y, z) tuples
        """
        if t is None:
            t = time.monotonic()

        if hand_label not in self.filters:
            return landmarks

        bank = self.filters[hand_label]
        smoothed = []

        for i, lm in enumerate(landmarks):
            if hasattr(lm, 'x'):
                coords = (lm.x, lm.y, lm.z)
            else:
                coords = lm

            sx = bank[i][0](coords[0], t)
            sy = bank[i][1](coords[1], t)
            sz = bank[i][2](coords[2], t)
            smoothed.append((sx, sy, sz))

        return smoothed

    def reset(self, hand_label: str = None):
        """Reset filters for a specific hand or all hands."""
        labels = [hand_label] if hand_label else list(self.filters.keys())
        for label in labels:
            if label in self.filters:
                for lm_filters in self.filters[label]:
                    for f in lm_filters:
                        f.reset()

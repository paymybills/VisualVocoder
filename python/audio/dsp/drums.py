"""
Synth drum voices.

Each voice is one-shot: trigger() arms it, then process(n) renders the
next n samples of whatever is currently playing (or silence). Multiple
hits can overlap because each voice keeps a small ring of "active" hits
with independent envelopes.

The voices:
    Kick  - sine that sweeps from ~120 Hz -> 50 Hz over 100ms, plus a
            tiny click transient. Punchy 808-ish.
    Snare - white noise * fast decay envelope, plus a 200 Hz body tone.
    HiHat - HP-filtered noise * short decay.
    Clap  - 3 short noise bursts staggered by ~10ms, then a tiny tail.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.signal import lfilter


def _hp_noise(n: int, sr: int, cutoff: float = 6000.0) -> np.ndarray:
    x = np.random.randn(n).astype(np.float64)
    rc = 1.0 / (2.0 * math.pi * cutoff)
    dt = 1.0 / sr
    a = rc / (rc + dt)
    b = np.array([a, -a]); a_ = np.array([1.0, -a])
    y, _ = lfilter(b, a_, x, zi=np.zeros(1))
    return y.astype(np.float32)


class _OneShot:
    """A pre-rendered one-shot. trigger() resets play position."""

    def __init__(self):
        self.buf: np.ndarray = np.zeros(1, dtype=np.float32)
        self.pos = -1  # -1 = inactive

    def trigger(self, velocity: float = 1.0) -> None:
        self.pos = 0
        self._vel = float(velocity)

    def render_into(self, out: np.ndarray, offset: int) -> None:
        if self.pos < 0:
            return
        n = out.shape[0] - offset
        if n <= 0:
            return
        remain = self.buf.shape[0] - self.pos
        if remain <= 0:
            self.pos = -1
            return
        k = min(n, remain)
        out[offset:offset + k] += self.buf[self.pos:self.pos + k] * self._vel
        self.pos += k
        if self.pos >= self.buf.shape[0]:
            self.pos = -1


def _make_kick(sr: int) -> np.ndarray:
    dur = 0.35
    n = int(sr * dur)
    t = np.arange(n) / sr
    # Pitch sweep 110 Hz -> 45 Hz exponential.
    f = 45.0 + (110.0 - 45.0) * np.exp(-t / 0.04)
    phase = 2.0 * math.pi * np.cumsum(f) / sr
    body = np.sin(phase).astype(np.float32)
    env = np.exp(-t / 0.16).astype(np.float32)
    # Click transient.
    click_n = int(sr * 0.003)
    click = (np.random.randn(click_n) * np.exp(-np.arange(click_n) / (click_n * 0.6))).astype(np.float32)
    out = (body * env * 0.95).astype(np.float32)
    out[:click_n] += click * 0.4
    return out


def _make_snare(sr: int) -> np.ndarray:
    dur = 0.22
    n = int(sr * dur)
    t = np.arange(n) / sr
    noise = np.random.randn(n).astype(np.float32)
    # HP a bit.
    hp = _hp_noise(n, sr, cutoff=1200.0)
    env_n = np.exp(-t / 0.07).astype(np.float32)
    # Body tone around 200 Hz with fast decay.
    body = (np.sin(2.0 * math.pi * 200.0 * t) * np.exp(-t / 0.04)).astype(np.float32)
    out = (hp * env_n * 0.7 + body * 0.35).astype(np.float32)
    return out


def _make_hat(sr: int, open: bool = False) -> np.ndarray:
    dur = 0.25 if open else 0.06
    n = int(sr * dur)
    t = np.arange(n) / sr
    hp = _hp_noise(n, sr, cutoff=8000.0)
    decay = 0.18 if open else 0.025
    env = np.exp(-t / decay).astype(np.float32)
    return (hp * env * 0.55).astype(np.float32)


def _make_clap(sr: int) -> np.ndarray:
    dur = 0.30
    n = int(sr * dur)
    t = np.arange(n) / sr
    hp = _hp_noise(n, sr, cutoff=1500.0)
    out = np.zeros(n, dtype=np.float32)
    # Three short bursts.
    burst_times = [0.000, 0.010, 0.020]
    for bt in burst_times:
        idx = int(bt * sr)
        end = min(n, idx + int(0.03 * sr))
        seg_t = (np.arange(end - idx) / sr).astype(np.float32)
        env = np.exp(-seg_t / 0.012).astype(np.float32)
        out[idx:end] += hp[idx:end] * env * 0.8
    # Tail.
    tail_env = np.exp(-(t - 0.020) / 0.12) * (t > 0.020)
    out += hp * tail_env.astype(np.float32) * 0.25
    return out


class DrumKit:
    """4 synth drum voices. Each can be triggered independently per sample
    offset within a block."""

    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        # Pre-render shapes.
        self._samples = {
            "kick":  _make_kick(sample_rate),
            "snare": _make_snare(sample_rate),
            "hat":   _make_hat(sample_rate, open=False),
            "ohat":  _make_hat(sample_rate, open=True),
            "clap":  _make_clap(sample_rate),
        }
        # Per voice: small pool of overlapping playheads.
        self._voices: dict[str, list[_OneShot]] = {
            name: [self._mk(name) for _ in range(4)] for name in self._samples
        }

    def _mk(self, name: str) -> _OneShot:
        o = _OneShot()
        o.buf = self._samples[name]
        return o

    def trigger(self, name: str, sample_offset_in_block: int, velocity: float = 1.0) -> None:
        """Schedule a hit to start at sample_offset within the next render()."""
        if name not in self._voices:
            return
        # Find a free playhead, else steal the oldest (lowest pos).
        pool = self._voices[name]
        free = next((v for v in pool if v.pos < 0), None)
        target = free if free is not None else max(pool, key=lambda v: v.pos)
        target.trigger(velocity)
        target._pending_offset = sample_offset_in_block  # type: ignore[attr-defined]

    def render(self, n_frames: int) -> np.ndarray:
        out = np.zeros(n_frames, dtype=np.float32)
        for pool in self._voices.values():
            for v in pool:
                if v.pos < 0:
                    continue
                offset = getattr(v, "_pending_offset", 0)
                # Consume the pending offset only once.
                v._pending_offset = 0  # type: ignore[attr-defined]
                offset = max(0, min(n_frames - 1, int(offset)))
                v.render_into(out, offset)
        return out

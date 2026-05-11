"""
Mono bass synth voice.

Saw oscillator + sub-sine an octave down, sent through a moog ladder,
gated by a fast AR envelope. Each trigger() retriggers the envelope and
re-pitches to the requested frequency.

For per-block rendering we generate phase ramps for both oscillators,
sum, filter, multiply by the envelope ramp.
"""

from __future__ import annotations

import math
import numpy as np

from audio.dsp.ladder import MoogLadder


class BassSynth:
    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        self._phase_saw = 0.0
        self._phase_sub = 0.0
        self._ladder = MoogLadder(sample_rate)

        # Envelope state.
        self._env = 0.0
        self._env_target = 0.0
        self._att_a = self._coef(0.005)   # 5 ms attack
        self._dec_a = self._coef(0.18)    # 180 ms decay-to-sustain
        self._rel_a = self._coef(0.10)    # 100 ms release
        self._sustain = 0.55
        self._stage = "off"  # off | a | d | s | r

        # Pitch (per block).
        self.freq_hz = 55.0  # A1
        self.cutoff_hz = 800.0
        self.resonance = 0.25
        self.sub_amount = 0.5
        self.gain = 0.6

    def _coef(self, tau_seconds: float) -> float:
        return 1.0 - math.exp(-1.0 / (max(1.0 / self.sr, tau_seconds) * self.sr))

    def set_pitch_hz(self, hz: float) -> None:
        self.freq_hz = max(20.0, min(self.sr * 0.45, float(hz)))

    def trigger(self, sample_offset: int, freq_hz: float | None = None) -> None:
        if freq_hz is not None:
            self.set_pitch_hz(freq_hz)
        # Hard restart of the envelope so each step has the same punch.
        self._stage = "a"
        self._env = 0.0
        self._env_target = 1.0
        self._pending_offset = max(0, int(sample_offset))

    def release(self) -> None:
        if self._stage != "off":
            self._stage = "r"
            self._env_target = 0.0

    def _advance_stage(self, n: int) -> np.ndarray:
        """Generate n samples of envelope, walking through stages as needed.
        Returns float32 length n. Updates self._env / self._stage."""
        out = np.empty(n, dtype=np.float32)
        pos = 0
        while pos < n:
            remain = n - pos
            stage = self._stage
            if stage == "off":
                out[pos:] = 0.0
                return out
            elif stage == "a":
                target = 1.0
                a = self._att_a
                # How many samples to reach ~0.99?
                seg = self._segment(remain, self._env, target, a)
                # Find first index where seg >= 0.99 to flip stages.
                hit = np.searchsorted(seg, 0.99, side="left")
                k = int(hit) + 1 if hit < remain else remain
                out[pos:pos + k] = seg[:k]
                self._env = float(seg[k - 1])
                pos += k
                if hit < remain:
                    self._stage = "d"
            elif stage == "d":
                target = self._sustain
                a = self._dec_a
                seg = self._segment(remain, self._env, target, a)
                # Sustain reached when |seg - target| < 0.005
                diffs = np.abs(seg - target)
                hit = np.searchsorted(-diffs, -0.005, side="left") if False else None
                # Simpler: find first index where diff < 0.005.
                hits = np.nonzero(diffs < 0.005)[0]
                if hits.size > 0:
                    k = int(hits[0]) + 1
                    out[pos:pos + k] = seg[:k]
                    self._env = float(seg[k - 1])
                    pos += k
                    self._stage = "s"
                else:
                    out[pos:pos + remain] = seg
                    self._env = float(seg[-1])
                    pos += remain
            elif stage == "s":
                out[pos:] = self._env
                return out
            elif stage == "r":
                target = 0.0
                a = self._rel_a
                seg = self._segment(remain, self._env, target, a)
                hits = np.nonzero(seg < 0.001)[0]
                if hits.size > 0:
                    k = int(hits[0]) + 1
                    out[pos:pos + k] = seg[:k]
                    self._env = 0.0
                    pos += k
                    self._stage = "off"
                else:
                    out[pos:pos + remain] = seg
                    self._env = float(seg[-1])
                    pos += remain
        return out

    def _segment(self, n: int, start_val: float, target: float, a: float) -> np.ndarray:
        """Closed-form exponential approach: n samples from start_val toward target."""
        if n <= 0:
            return np.empty(0, dtype=np.float32)
        ks = np.arange(1, n + 1, dtype=np.float64)
        decay = np.power(1.0 - a, ks)
        return (target - (target - start_val) * decay).astype(np.float32, copy=False)

    def render(self, n_frames: int) -> np.ndarray:
        # Build envelope ramp for this block, segment by segment.
        env_arr = np.empty(n_frames, dtype=np.float32)
        offset = getattr(self, "_pending_offset", -1)
        if offset >= 0:
            self._pending_offset = -1

        pos = 0
        # Pre-trigger fill (if any): continue whatever stage we were in.
        pre_n = offset if offset > 0 else (n_frames if offset < 0 else 0)
        if pre_n > 0:
            seg = self._advance_stage(pre_n)
            env_arr[pos:pos + pre_n] = seg
            pos += pre_n

        # Post-trigger: restart envelope at offset.
        if offset >= 0:
            self._env = 0.0
            self._stage = "a"
            self._env_target = 1.0
            rem = n_frames - pos
            if rem > 0:
                seg = self._advance_stage(rem)
                env_arr[pos:pos + rem] = seg
                pos += rem

        if self._stage == "off" and env_arr.max() == 0.0:
            return np.zeros(n_frames, dtype=np.float32)

        # Oscillators.
        inc_saw = self.freq_hz / self.sr
        inc_sub = (self.freq_hz * 0.5) / self.sr
        ks = np.arange(1, n_frames + 1, dtype=np.float64)
        ramps_saw = (self._phase_saw + ks * inc_saw) % 1.0
        ramps_sub = (self._phase_sub + ks * inc_sub) % 1.0
        self._phase_saw = ramps_saw[-1]
        self._phase_sub = ramps_sub[-1]
        saw = (ramps_saw * 2.0 - 1.0).astype(np.float32)
        sub = np.sin(2.0 * math.pi * ramps_sub).astype(np.float32)

        mix = saw * (1.0 - 0.5 * self.sub_amount) + sub * self.sub_amount

        filtered = self._ladder.process(mix, self.cutoff_hz, self.resonance)
        return (filtered * env_arr * self.gain).astype(np.float32, copy=False)

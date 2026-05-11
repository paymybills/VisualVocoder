"""
Mode B - Daft Punk synth (now polyphonic) -> moog ladder -> vocoder -> output.

The carrier is a chord of supersaws plus a touch of HP noise so the
vocoder can voice consonants. The vocoder modulator comes from the
engine, which may have already split it into a vocoder tap and an FX
tap (see audio/mic_fx.py).

Parameters (all 0..1 unless noted):
    freq_norm     - root pitch in normalized [0,1] mapped to ~40..880 Hz
    detune        - supersaw spread per voice
    cutoff        - moog cutoff (exponential 200..12000 Hz)
    resonance     - moog resonance
    vocoder_wet   - 0=raw synth, 1=full vocoder
    noise_amount  - 0..1 HP noise mixed into carrier (0.05..0.15 typical)
    amp           - master output amp
    chord_idx     - integer chord preset (set via set_chord)
    root_offset   - integer semitone transpose (set via set_root_offset)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from audio.dsp.smoothing import SmoothedParam, map_exp
from audio.dsp.chord import ChordVoice, CHORDS
from audio.dsp.noise import HPNoise
from audio.dsp.ladder import MoogLadder
from audio.dsp.vocoder import Vocoder


@dataclass
class ModeBTargets:
    freq_norm: float = 0.5
    detune: float = 0.6
    cutoff: float = 0.6
    resonance: float = 0.3
    vocoder_wet: float = 1.0
    noise_amount: float = 0.10
    amp: float = 0.7


class ModeB:
    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        self.chord = ChordVoice(sample_rate, max_voices=6)
        self.noise = HPNoise(sample_rate, cutoff_hz=3000.0)
        self.ladder = MoogLadder(sample_rate)
        self.vocoder = Vocoder(sample_rate)

        self.s_freq = SmoothedParam(0.5, 0.030, sample_rate)
        self.s_detune = SmoothedParam(0.6, 0.030, sample_rate)
        self.s_cutoff = SmoothedParam(0.6, 0.015, sample_rate)
        self.s_res = SmoothedParam(0.3, 0.020, sample_rate)
        self.s_voc_wet = SmoothedParam(1.0, 0.050, sample_rate)
        self.s_noise = SmoothedParam(0.10, 0.040, sample_rate)
        self.s_amp = SmoothedParam(0.7, 0.010, sample_rate)

        self.chord_idx = 0
        self.root_offset = 0  # semitones

    def set_targets(self, t: ModeBTargets) -> None:
        self.s_freq.set_target(t.freq_norm)
        self.s_detune.set_target(t.detune)
        self.s_cutoff.set_target(t.cutoff)
        self.s_res.set_target(t.resonance)
        self.s_voc_wet.set_target(t.vocoder_wet)
        self.s_noise.set_target(t.noise_amount)
        self.s_amp.set_target(t.amp)

    def set_chord(self, idx: int) -> None:
        self.chord_idx = max(0, min(len(CHORDS) - 1, int(idx)))

    def cycle_chord(self, step: int = 1) -> None:
        self.set_chord((self.chord_idx + step) % len(CHORDS))

    def set_root_offset(self, semis: int) -> None:
        self.root_offset = int(semis)

    def chord_name(self) -> str:
        return self.chord.chord_name(self.chord_idx)

    def render(self, n_frames: int, modulator: np.ndarray | None = None) -> np.ndarray:
        freq_n = self.s_freq.render(n_frames)
        det_n = self.s_detune.render(n_frames)
        cut_n = self.s_cutoff.render(n_frames)
        res_n = self.s_res.render(n_frames)
        wet_n = self.s_voc_wet.render(n_frames)
        noise_n = self.s_noise.render(n_frames)
        amp_n = self.s_amp.render(n_frames)

        mid = n_frames // 2
        root_hz = map_exp(float(freq_n[mid]), 40.0, 880.0)

        cutoff_hz = 200.0 * np.power(60.0, cut_n.astype(np.float64))  # 200..12000

        # Polyphonic carrier from the chord engine.
        carrier = self.chord.render(
            n_frames,
            root_hz=root_hz,
            chord_idx=self.chord_idx,
            root_offset_semis=self.root_offset,
            detune=float(det_n[mid]),
            mix=0.85,
        )

        # Mix in HP noise so the vocoder has high-frequency stochastic content
        # to modulate (consonants).
        n_block = self.noise.render(n_frames)
        carrier = carrier * (1.0 - 0.5 * noise_n) + n_block * noise_n

        # Filter.
        filtered = self.ladder.process(carrier, cutoff_hz, res_n)

        # Vocode if a modulator was provided this block.
        if modulator is not None:
            voc_wet_scalar = float(wet_n[mid])
            shaped = self.vocoder.process(modulator, filtered, wet=voc_wet_scalar)
        else:
            shaped = filtered

        return shaped * amp_n

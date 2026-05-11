"""
Chord engine - turns a root pitch into multiple supersaw voices at
chord-tone intervals.

The vocoder still receives the *summed* carrier, so a single voice
modulates a polyphonic chord (Imogen Heap "Hide and Seek" style).

Chord presets are stored as semitone offsets from the root. Add more
freely - the vocoder doesn't care how many voices, it sums whatever it
gets.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from audio.dsp.supersaw import Supersaw


# (display name, [semitone offsets from root])
CHORDS: list[tuple[str, list[int]]] = [
    ("min7",      [0, 3, 7, 10]),       # i7
    ("maj7",      [0, 4, 7, 11]),       # I maj7
    ("sus2add9",  [0, 2, 7, 14]),       # open, airy
    ("min9",      [0, 3, 7, 10, 14]),   # 5-voice lush
    ("oct+5",     [-12, 0, 7]),         # power chord with sub
    ("unison",    [0]),                 # single voice (back to mono)
]


@dataclass
class ChordState:
    chord_idx: int = 0
    root_offset: int = 0  # semitones from base


class ChordVoice:
    """
    Polyphonic supersaw bank. Each chord tone is a full supersaw.
    """

    def __init__(self, sample_rate: int, max_voices: int = 6):
        self.sr = sample_rate
        self._voices = [Supersaw(sample_rate) for _ in range(max_voices)]
        self._max = max_voices

    def render(
        self,
        n_frames: int,
        root_hz: float,
        chord_idx: int,
        root_offset_semis: int,
        detune: float,
        mix: float,
    ) -> np.ndarray:
        chord_idx = max(0, min(len(CHORDS) - 1, chord_idx))
        intervals = CHORDS[chord_idx][1]

        # Effective root after the user's transpose (semis).
        root_eff = root_hz * (2.0 ** (root_offset_semis / 12.0))

        out = np.zeros(n_frames, dtype=np.float32)
        n = min(len(intervals), self._max)
        for i in range(n):
            f = root_eff * (2.0 ** (intervals[i] / 12.0))
            # Clamp to safe audio range so an extreme transpose doesn't blow up.
            f = max(20.0, min(self.sr * 0.45, f))
            out += self._voices[i].render(n_frames, freq_hz=f, detune=detune, mix=mix)

        # Voice-count normalize so loudness stays roughly constant across chords.
        out *= 1.0 / max(1, n) ** 0.5
        return out

    def chord_name(self, chord_idx: int) -> str:
        chord_idx = max(0, min(len(CHORDS) - 1, chord_idx))
        return CHORDS[chord_idx][0]

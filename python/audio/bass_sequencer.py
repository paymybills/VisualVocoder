"""
Bass step sequencer.

16 steps. Each step is either None (rest) or an integer semitone offset
from the current chord root. On each clock tick, if a step is active,
retrigger the BassSynth with the new pitch.

The chord engine's effective root is supplied by the engine. Pattern
notes are relative semitones so the bassline transposes when you change
the song key.
"""

from __future__ import annotations

from typing import List, Optional

from audio.dsp.bass import BassSynth
from audio.transport.clock import TickEvent


# Each pattern is 16 steps. None = rest, int = semitones from root.
def _root_pump() -> List[Optional[int]]:
    p: List[Optional[int]] = [None] * 16
    for i in (0, 2, 4, 6, 8, 10, 12, 14):  # 8th notes
        p[i] = 0
    return p


def _walking() -> List[Optional[int]]:
    p: List[Optional[int]] = [None] * 16
    p[0]  = 0
    p[4]  = -5  # fifth below
    p[8]  = -7  # octave low fifth-ish, or just nice low note
    p[10] = -3
    p[12] = 0
    p[14] = 2
    return p


def _offbeat() -> List[Optional[int]]:
    p: List[Optional[int]] = [None] * 16
    for i in (2, 6, 10, 14):
        p[i] = 0
    return p


def _empty() -> List[Optional[int]]:
    return [None] * 16


PATTERNS: dict[str, List[Optional[int]]] = {
    "pump":     _root_pump(),
    "walking":  _walking(),
    "offbeat":  _offbeat(),
    "empty":    _empty(),
}


class BassSequencer:
    def __init__(self, sample_rate: int):
        self.synth = BassSynth(sample_rate)
        self._pattern_name = "pump"
        self._pattern: List[Optional[int]] = list(PATTERNS["pump"])
        self.enabled = True
        # Root pitch in Hz; engine updates this each block from chord state.
        self.root_hz = 55.0  # A1
        self.octave = -1  # render this many octaves down from chord root

    @property
    def pattern_name(self) -> str:
        return self._pattern_name

    def set_pattern(self, name: str) -> None:
        if name in PATTERNS:
            self._pattern_name = name
            self._pattern = list(PATTERNS[name])

    def cycle_pattern(self, step: int = 1) -> None:
        names = list(PATTERNS.keys())
        i = (names.index(self._pattern_name) + step) % len(names)
        self.set_pattern(names[i])

    def set_root_hz(self, hz: float) -> None:
        self.root_hz = float(hz)

    def on_ticks(self, ticks: list[TickEvent]) -> None:
        if not self.enabled:
            return
        for ev in ticks:
            step = (ev.beat * 4 + ev.sixteenth) % 16
            offset = self._pattern[step]
            if offset is None:
                continue
            f = self.root_hz * (2.0 ** ((offset + 12 * self.octave) / 12.0))
            self.synth.trigger(ev.sample_offset, freq_hz=f)

    def render(self, n_frames: int):
        return self.synth.render(n_frames)

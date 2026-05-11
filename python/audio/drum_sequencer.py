"""
16-step drum sequencer.

Each track is a list of 16 booleans (one per 16th note of a bar). On
each TickEvent from the Clock, fire all enabled tracks for that step.

Patterns are stored as bool arrays. A couple of starter patterns are
included; switch with set_pattern().
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from audio.dsp.drums import DrumKit
from audio.transport.clock import TickEvent


TRACK_NAMES = ["kick", "snare", "hat", "ohat", "clap"]


def _pattern_from_string(s: str) -> np.ndarray:
    """'x...x...x...x...' -> 16-bool array."""
    s = s.strip()
    arr = np.zeros(16, dtype=bool)
    for i, c in enumerate(s[:16]):
        arr[i] = c not in (".", " ", "_", "-")
    return arr


PATTERNS: dict[str, dict[str, np.ndarray]] = {
    "fourfloor": {
        "kick":  _pattern_from_string("x...x...x...x..."),
        "snare": _pattern_from_string("....x.......x..."),
        "hat":   _pattern_from_string("..x...x...x...x."),
        "ohat":  _pattern_from_string("................"),
        "clap":  _pattern_from_string("................"),
    },
    "halftime": {
        "kick":  _pattern_from_string("x.......x..x...."),
        "snare": _pattern_from_string("........x......."),
        "hat":   _pattern_from_string("x.x.x.x.x.x.x.x."),
        "ohat":  _pattern_from_string("..............x."),
        "clap":  _pattern_from_string("........x......."),
    },
    "breakbeat": {
        "kick":  _pattern_from_string("x......xx.......x"),
        "snare": _pattern_from_string("....x.x.....x..."),
        "hat":   _pattern_from_string("xxxxxxxxxxxxxxxx"),
        "ohat":  _pattern_from_string("................"),
        "clap":  _pattern_from_string("................"),
    },
    "empty": {name: np.zeros(16, dtype=bool) for name in TRACK_NAMES},
}


@dataclass
class DrumSequencerState:
    pattern_name: str = "fourfloor"
    enabled: bool = True
    velocity: Dict[str, float] = None  # type: ignore[assignment]


class DrumSequencer:
    def __init__(self, sample_rate: int):
        self.kit = DrumKit(sample_rate)
        self._tracks: dict[str, np.ndarray] = {}
        self._pattern_name = "fourfloor"
        self.set_pattern("fourfloor")
        self.enabled = True
        self.velocity = {n: 1.0 for n in TRACK_NAMES}

    def set_pattern(self, name: str) -> None:
        if name not in PATTERNS:
            return
        self._pattern_name = name
        for n in TRACK_NAMES:
            self._tracks[n] = PATTERNS[name][n].copy()

    def pattern_name(self) -> str:
        return self._pattern_name

    def cycle_pattern(self, step: int = 1) -> None:
        names = list(PATTERNS.keys())
        i = (names.index(self._pattern_name) + step) % len(names)
        self.set_pattern(names[i])

    def toggle_step(self, track: str, step: int) -> None:
        if track in self._tracks:
            self._tracks[track][step % 16] = not self._tracks[track][step % 16]

    def tracks_snapshot(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._tracks.items()}

    def on_ticks(self, ticks: list[TickEvent]) -> None:
        if not self.enabled:
            return
        for ev in ticks:
            step = (ev.beat * 4 + ev.sixteenth) % 16
            for track, pat in self._tracks.items():
                if pat[step]:
                    self.kit.trigger(track, ev.sample_offset, velocity=self.velocity[track])

    def render(self, n_frames: int) -> np.ndarray:
        return self.kit.render(n_frames)

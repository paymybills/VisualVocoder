"""
Sample-accurate global clock.

The audio callback advances the clock by `frames` per block. Everything
that needs to fire on-beat (drum sequencer, bass, looper) queries the
clock to find out which 16th-note ticks were crossed during this block,
and at what offset (in samples) within the block they happened.

This lets us schedule note onsets to within one sample of the correct
time even though MediaPipe/keyboard/UI events arrive at much lower rates.

    bar    = 4 beats
    beat   = 1 quarter note  (e.g. 60/bpm seconds)
    tick   = 16th note (4 per beat, 16 per bar)

The clock is monotonic; reset to 0 on transport_start().
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TickEvent:
    """A 16th-note tick that fired inside the current block."""
    sample_offset: int   # offset within the current audio block
    abs_tick: int        # tick index since transport start
    bar: int             # which bar
    beat: int            # 0..3 within bar
    sixteenth: int       # 0..3 within beat (so 0..15 within bar)


class Clock:
    def __init__(self, sample_rate: int, bpm: float = 110.0):
        self.sr = sample_rate
        self._bpm = float(bpm)
        self._samples_per_tick = self._compute_samples_per_tick()
        self.sample_pos = 0   # absolute audio samples since transport_start
        self.playing = False

    def _compute_samples_per_tick(self) -> float:
        return (60.0 / self._bpm) * self.sr / 4.0  # 16ths

    @property
    def bpm(self) -> float:
        return self._bpm

    def set_bpm(self, bpm: float) -> None:
        self._bpm = max(20.0, min(300.0, float(bpm)))
        self._samples_per_tick = self._compute_samples_per_tick()

    def transport_start(self) -> None:
        self.sample_pos = 0
        self.playing = True

    def transport_stop(self) -> None:
        self.playing = False

    def toggle(self) -> bool:
        if self.playing:
            self.transport_stop()
        else:
            self.transport_start()
        return self.playing

    def advance(self, frames: int) -> list[TickEvent]:
        """Advance the clock by `frames` samples and return all 16th-note
        ticks that occurred during this block."""
        if not self.playing:
            self.sample_pos += frames
            return []

        spt = self._samples_per_tick
        start = self.sample_pos
        end = start + frames

        # First tick index at or after `start`.
        first_tick = int(math.ceil(start / spt))
        last_tick = int(math.floor((end - 1) / spt))
        events: list[TickEvent] = []
        for t in range(first_tick, last_tick + 1):
            tick_sample = int(round(t * spt))
            offset = tick_sample - start
            if 0 <= offset < frames:
                bar = t // 16
                beat = (t // 4) % 4
                sixteenth = t % 4
                events.append(TickEvent(offset, t, bar, beat, sixteenth))
        self.sample_pos = end
        return events

    def position(self) -> tuple[int, int, int]:
        """(bar, beat, sixteenth) at current sample position."""
        if self._samples_per_tick <= 0:
            return (0, 0, 0)
        t = int(self.sample_pos // self._samples_per_tick)
        return (t // 16, (t // 4) % 4, t % 4)

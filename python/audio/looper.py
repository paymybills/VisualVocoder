"""
Bar-quantized looper.

Multiple independent slots. Each slot records audio from a chosen source
(input bus) into its own buffer, then plays it back in sync with the
global clock. Overdubbing sums new input into the existing loop.

State machine per slot:
    EMPTY     -> arm_record() -> ARMED_REC
    ARMED_REC -> next bar     -> RECORDING
    RECORDING -> arm_record() -> ARMED_PLAY  (capture stops at next bar)
    ARMED_PLAY-> next bar     -> PLAYING
    PLAYING   -> arm_record() -> OVERDUB
    OVERDUB   -> arm_record() -> PLAYING
    PLAYING / OVERDUB -> arm_clear() -> EMPTY
    PLAYING -> mute() -> MUTED -> unmute() -> PLAYING

Calls to advance_block() process one audio block: it consumes pending
state transitions at any TickEvent that lands on a bar boundary, records
or overdubs input samples into the buffer, and writes the playback into
the returned mix.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

import numpy as np

from audio.transport.clock import TickEvent


class LoopState(Enum):
    EMPTY = "empty"
    ARMED_REC = "armed_rec"
    RECORDING = "recording"
    ARMED_PLAY = "armed_play"
    PLAYING = "playing"
    OVERDUB = "overdub"
    MUTED = "muted"


class LoopSlot:
    def __init__(self, sample_rate: int, max_seconds: float = 32.0):
        self.sr = sample_rate
        self.state = LoopState.EMPTY
        self._buf = np.zeros(int(sample_rate * max_seconds), dtype=np.float32)
        self._length = 0   # actual loop length in samples (after first record finishes)
        self._record_pos = 0
        self._play_pos = 0
        self._record_bar_count = 0

    # ---- transitions

    def arm_record(self) -> None:
        if self.state == LoopState.EMPTY:
            self.state = LoopState.ARMED_REC
        elif self.state == LoopState.ARMED_REC:
            self.state = LoopState.EMPTY  # cancel arm
        elif self.state == LoopState.RECORDING:
            self.state = LoopState.ARMED_PLAY
        elif self.state == LoopState.PLAYING:
            self.state = LoopState.OVERDUB
            self._play_pos = 0  # will be re-synced on next bar
        elif self.state == LoopState.OVERDUB:
            self.state = LoopState.PLAYING

    def arm_clear(self) -> None:
        self.state = LoopState.EMPTY
        self._length = 0
        self._record_pos = 0
        self._play_pos = 0
        self._record_bar_count = 0
        self._buf.fill(0)

    def toggle_mute(self) -> None:
        if self.state == LoopState.PLAYING:
            self.state = LoopState.MUTED
        elif self.state == LoopState.MUTED:
            self.state = LoopState.PLAYING

    # ---- helpers

    def has_content(self) -> bool:
        return self._length > 0

    def length_seconds(self) -> float:
        return self._length / self.sr if self._length > 0 else 0.0

    # ---- processing

    def _on_bar(self) -> None:
        """Called when a bar boundary lands at sample offset within block."""
        if self.state == LoopState.ARMED_REC:
            self.state = LoopState.RECORDING
            self._record_pos = 0
            self._record_bar_count = 0
            self._length = 0
            self._buf.fill(0)
        elif self.state == LoopState.RECORDING:
            # Bar tick during recording: just count bars.
            self._record_bar_count += 1
        elif self.state == LoopState.ARMED_PLAY:
            # Finalize loop length to the recorded portion.
            self._length = self._record_pos
            if self._length > 0:
                self.state = LoopState.PLAYING
                self._play_pos = 0
            else:
                self.state = LoopState.EMPTY

    def process_block(
        self,
        input_block: np.ndarray,
        ticks: list[TickEvent],
        block_size: int,
    ) -> np.ndarray:
        out = np.zeros(block_size, dtype=np.float32)

        # Split block into sub-ranges at each bar tick.
        boundaries = [0]
        for ev in ticks:
            if ev.sixteenth == 0 and ev.beat == 0:  # bar boundary (start of bar)
                boundaries.append(ev.sample_offset)
        boundaries.append(block_size)

        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            if i > 0:
                self._on_bar()
            sub_len = end - start
            if sub_len <= 0:
                continue
            sub_in = input_block[start:end]

            if self.state in (LoopState.RECORDING,):
                rem = self._buf.shape[0] - self._record_pos
                k = min(sub_len, rem)
                if k > 0:
                    self._buf[self._record_pos:self._record_pos + k] = sub_in[:k]
                    self._record_pos += k
            elif self.state == LoopState.OVERDUB and self._length > 0:
                # Wrapped indices into the loop buffer.
                idx = (np.arange(sub_len, dtype=np.int64) + self._play_pos) % self._length
                # Decay-old + add-new overdub.
                self._buf[idx] = self._buf[idx] * 0.97 + sub_in
                out[start:end] = self._buf[idx]
                self._play_pos = int((self._play_pos + sub_len) % self._length)
            elif self.state == LoopState.PLAYING and self._length > 0:
                idx = (np.arange(sub_len, dtype=np.int64) + self._play_pos) % self._length
                out[start:end] = self._buf[idx]
                self._play_pos = int((self._play_pos + sub_len) % self._length)
            # ARMED_REC / ARMED_PLAY / EMPTY / MUTED: silent until bar
            else:
                pass
        return out


class Looper:
    def __init__(self, sample_rate: int, n_slots: int = 4):
        self.sr = sample_rate
        self.slots = [LoopSlot(sample_rate) for _ in range(n_slots)]
        self.input_gain = 1.0

    def slot(self, i: int) -> LoopSlot:
        return self.slots[i % len(self.slots)]

    def process(
        self,
        input_block: np.ndarray,
        ticks: list[TickEvent],
        block_size: int,
    ) -> np.ndarray:
        scaled = input_block * self.input_gain if self.input_gain != 1.0 else input_block
        mix = np.zeros(block_size, dtype=np.float32)
        for s in self.slots:
            mix += s.process_block(scaled, ticks, block_size)
        return mix

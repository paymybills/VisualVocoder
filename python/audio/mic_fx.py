"""
Mic FX bus.

Splits the live mic into:
    - the dry tap (returned to caller for use as vocoder modulator)
    - several pitched delay taps mixed through a shared reverb

The taps are: dry vocal harmony layer, and three pitch-shifted echoes at
different delay times and pitches (e.g. -12, +7, +12 semitones). Mix them
into the master output alongside the vocoded synth for an Imogen Heap
"voice cloud" texture.

This bus pulls mic audio from a ModulatorSource (see audio/modulator.py).
The same ModulatorSource is shared with the vocoder via tee(): when
MicFX is active, the engine reads one block from the mic per audio
callback and tee's it to both the vocoder and the FX bus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from audio.dsp.delay import FeedbackDelay
from audio.dsp.pitchshift import GrainPitchShifter
from audio.dsp.reverb import SchroederReverb


@dataclass
class PitchTap:
    semis: float
    delay_ms: float
    feedback: float
    gain: float


@dataclass
class MicFXTargets:
    dry_gain: float = 0.0       # raw mic into output
    fx_gain: float = 0.6        # the pitched-delay+reverb cloud
    reverb_wet: float = 0.5
    taps: List[PitchTap] = field(default_factory=lambda: [
        PitchTap(semis=-12.0, delay_ms=380.0, feedback=0.30, gain=0.7),
        PitchTap(semis=+7.0,  delay_ms=520.0, feedback=0.35, gain=0.5),
        PitchTap(semis=+12.0, delay_ms=270.0, feedback=0.25, gain=0.4),
    ])


class MicFXBus:
    def __init__(self, sample_rate: int, n_taps: int = 3):
        self.sr = sample_rate
        self._shifters = [GrainPitchShifter(sample_rate) for _ in range(n_taps)]
        self._delays = [FeedbackDelay(sample_rate, max_seconds=2.5) for _ in range(n_taps)]
        self._reverb = SchroederReverb(sample_rate)
        self._targets = MicFXTargets()
        self._enabled = True

    def set_enabled(self, on: bool) -> None:
        self._enabled = bool(on)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_targets(self, t: MicFXTargets) -> None:
        self._targets = t

    def render(self, mic: np.ndarray) -> np.ndarray:
        """Take a block of mic audio, return the FX-bus contribution to master.
        Same length as input. Mono.
        """
        if not self._enabled:
            return np.zeros_like(mic)

        t = self._targets
        n_taps = min(len(t.taps), len(self._shifters))
        cloud = np.zeros_like(mic, dtype=np.float32)

        for i in range(n_taps):
            tap = t.taps[i]
            shifted = self._shifters[i].process(mic, tap.semis)
            d_samps = int(tap.delay_ms * 1e-3 * self.sr)
            echoed = self._delays[i].process(shifted, d_samps, tap.feedback)
            cloud += echoed * tap.gain

        # Optional reverb on the cloud only.
        wet = max(0.0, min(1.0, t.reverb_wet))
        if wet > 0.0:
            verb = self._reverb.process(cloud)
            cloud = (1.0 - wet) * cloud + wet * verb

        # Apply bus gains.
        out = (mic.astype(np.float32) * t.dry_gain) + (cloud * t.fx_gain)
        return out

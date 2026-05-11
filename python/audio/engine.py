"""
Audio engine for HANDWAVE.

Per audio callback:
    1. Read mic block if present.
    2. Advance clock; collect TickEvents.
    3. Drum sequencer fires kit voices for active ticks.
    4. Bass sequencer fires bass synth for active ticks (with kick offsets
       captured for sidechain).
    5. ModeB renders synth (chord supersaw -> ladder -> vocoder).
    6. MicFX bus renders pitched delay/reverb cloud from mic.
    7. Bass + pad (synth+FX) buses pass through sidechain ducker keyed by
       kick hits.
    8. Loops contribute their playback (recording from a chosen pre-master tap).
    9. Sum buses; brickwall limiter; output.

Looper input source: a pre-master tap of (synth + drums + bass + fx).
The loop output is added back into the post-limiter mix so it doesn't
re-enter the looper. (Looper output ALSO goes pre-limiter so master
limiting still happens once; we just sum it before the limiter.)
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import sounddevice as sd

from audio.mode_b import ModeB, ModeBTargets
from audio.mic_fx import MicFXBus, MicFXTargets
from audio.dsp.limiter import Limiter
from audio.dsp.sidechain import SidechainDucker
from audio.dsp.smoothing import map_exp
from audio.transport.clock import Clock, TickEvent
from audio.drum_sequencer import DrumSequencer
from audio.bass_sequencer import BassSequencer
from audio.looper import Looper
from audio.modulator import ModulatorSource, FileModulator, MicModulator


class AudioEngine:
    def __init__(
        self,
        sample_rate: int = 48000,
        block_size: int = 256,
        modulator: Optional[ModulatorSource] = None,
        bpm: float = 110.0,
    ):
        self.sample_rate = sample_rate
        self.block_size = block_size

        self._modulator = modulator

        # Transport.
        self.clock = Clock(sample_rate, bpm=bpm)

        # Instruments.
        self._mode_b = ModeB(sample_rate)
        self._mic_fx = MicFXBus(sample_rate)
        self._drums = DrumSequencer(sample_rate)
        self._bass = BassSequencer(sample_rate)

        # Output processing.
        self._sidechain = SidechainDucker(sample_rate)
        self._limiter = Limiter(sample_rate, ceiling=0.9, lookahead_ms=5.0, release_ms=80.0)

        # Looper records the *pre-limiter* mix and adds back pre-limiter.
        self._looper = Looper(sample_rate, n_slots=4)

        # State.
        self._targets_b = ModeBTargets()
        self._targets_fx = MicFXTargets()
        self._mic_fx.set_targets(self._targets_fx)
        self._mute = False
        self._stream: sd.OutputStream | None = None

        # Master mix gains.
        self.gain_synth = 0.7
        self.gain_drums = 0.9
        self.gain_bass = 0.8
        self.gain_loops = 0.9

        # Last block peak (for visualization).
        self.last_peak_master = 0.0
        self.last_peak_synth = 0.0
        self.last_peak_drums = 0.0
        self.last_peak_bass = 0.0

    # --- modulator management
    def set_modulator(self, modulator: Optional[ModulatorSource]) -> None:
        if self._modulator is not None:
            self._modulator.stop()
        self._modulator = modulator
        if modulator is not None:
            modulator.start()

    def use_file_modulator(self, path: str) -> None:
        self.set_modulator(FileModulator(path, self.sample_rate))

    def use_mic_modulator(self, device: Optional[int] = None) -> None:
        self.set_modulator(MicModulator(self.sample_rate, block_size=self.block_size, device=device))

    def has_modulator(self) -> bool:
        return self._modulator is not None

    # --- transport
    def transport_toggle(self) -> bool:
        return self.clock.toggle()

    def transport_playing(self) -> bool:
        return self.clock.playing

    def set_bpm(self, bpm: float) -> None:
        self.clock.set_bpm(bpm)

    def bpm(self) -> float:
        return self.clock.bpm

    def bar_beat(self) -> tuple[int, int, int]:
        return self.clock.position()

    # --- mode B
    def set_targets_b(self, t: ModeBTargets) -> None:
        self._targets_b = t
        self._mode_b.set_targets(t)

    def targets_b(self) -> ModeBTargets:
        return self._targets_b

    def cycle_chord(self, step: int = 1) -> None:
        self._mode_b.cycle_chord(step)

    def chord_name(self) -> str:
        return self._mode_b.chord_name()

    def shift_root(self, semis: int) -> None:
        self._mode_b.set_root_offset(self._mode_b.root_offset + semis)

    def root_offset(self) -> int:
        return self._mode_b.root_offset

    # --- mic fx
    def set_targets_fx(self, t: MicFXTargets) -> None:
        self._targets_fx = t
        self._mic_fx.set_targets(t)

    def targets_fx(self) -> MicFXTargets:
        return self._targets_fx

    def toggle_mic_fx(self) -> bool:
        self._mic_fx.set_enabled(not self._mic_fx.enabled)
        return self._mic_fx.enabled

    def mic_fx_enabled(self) -> bool:
        return self._mic_fx.enabled

    # --- drums + bass
    def drums(self) -> DrumSequencer: return self._drums
    def bass(self) -> BassSequencer:  return self._bass

    # --- looper
    def looper(self) -> Looper: return self._looper

    # --- lifecycle
    def start(self) -> None:
        if self._stream is not None:
            return
        if self._modulator is not None:
            self._modulator.start()
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=2,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()
        print(f"[audio] output started ({self.sample_rate} Hz, {self.block_size} frames, {self.bpm():.0f} BPM)")

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._modulator is not None:
            self._modulator.stop()
        print("[audio] stopped")

    def update(self, params: Any) -> None:
        self._mute = bool(getattr(params, "mute", 0))
        if int(getattr(params, "mode", 1)) == 1:
            t = ModeBTargets(
                freq_norm=float(np.clip(getattr(params, "synth_pitch", 0.5), 0.0, 1.0))
                    if hasattr(params, "synth_pitch") else self._targets_b.freq_norm,
                detune=float(np.clip(getattr(params, "synth_detune", 0.6), 0.0, 1.0)),
                cutoff=float(np.clip(getattr(params, "synth_cutoff", 0.6), 0.0, 1.0)),
                resonance=float(np.clip(getattr(params, "synth_resonance", 0.3), 0.0, 1.0)),
                vocoder_wet=float(np.clip(getattr(params, "vocoder_wet", 1.0), 0.0, 1.0)),
                amp=float(np.clip(getattr(params, "crossfade", 0.7), 0.0, 1.0)),
            )
            self.set_targets_b(t)

    # --- audio callback
    def _callback(self, outdata, frames, time_info, status):
        if self._mute:
            outdata.fill(0)
            return
        try:
            mic_block: Optional[np.ndarray] = None
            if self._modulator is not None:
                mic_block = self._modulator.read_block(frames)

            # Advance clock + dispatch ticks.
            ticks = self.clock.advance(frames)

            # Tell the bass sequencer about the current chord root in Hz
            # so step notes follow the chord. We approximate the current
            # root from the smoothed pitch param (ModeB's mapping).
            root_hz_now = map_exp(
                float(self._targets_b.freq_norm), 40.0, 880.0
            ) * (2.0 ** (self._mode_b.root_offset / 12.0))
            self._bass.set_root_hz(root_hz_now)

            # Fire sequencer events for this block.
            self._drums.on_ticks(ticks)
            self._bass.on_ticks(ticks)

            # Sidechain: trigger ducker on every kick step.
            kick_pat = self._drums.tracks_snapshot()["kick"]
            for ev in ticks:
                step = (ev.beat * 4 + ev.sixteenth) % 16
                if kick_pat[step]:
                    self._sidechain.trigger(ev.sample_offset)

            # Render instruments.
            synth = self._mode_b.render(frames, modulator=mic_block) * self.gain_synth
            drums = self._drums.render(frames) * self.gain_drums
            bass = self._bass.render(frames) * self.gain_bass
            fx = (
                self._mic_fx.render(mic_block)
                if mic_block is not None and self._mic_fx.enabled
                else np.zeros(frames, dtype=np.float32)
            )

            # Sidechain the bass+pad bus.
            ducked = self._sidechain.process(synth + bass + fx)

            pre_master = ducked + drums

            # Looper: input = pre_master, then sum its output back in.
            loop_out = self._looper.process(pre_master, ticks, frames) * self.gain_loops
            pre_master = pre_master + loop_out

            mono = self._limiter.process(pre_master)

            # Track peaks for the visualization.
            self.last_peak_master = float(np.max(np.abs(mono))) if frames > 0 else 0.0
            self.last_peak_synth = float(np.max(np.abs(synth))) if frames > 0 else 0.0
            self.last_peak_drums = float(np.max(np.abs(drums))) if frames > 0 else 0.0
            self.last_peak_bass = float(np.max(np.abs(bass))) if frames > 0 else 0.0
        except Exception as e:
            print(f"[audio] render error: {e!r}")
            outdata.fill(0)
            return

        outdata[:, 0] = mono
        outdata[:, 1] = mono

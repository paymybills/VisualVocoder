"""
Modulator source for the vocoder.

Either streams from the live mic (sounddevice InputStream) or loops a
pre-recorded WAV/FLAC file. The audio callback pulls a block by calling
read_block(n_frames).

For mic input we use a small ring buffer to decouple the mic callback
from the output callback. If the mic underruns we fill with zeros (the
vocoder will simply output silence for that block, which is correct).
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf


class ModulatorSource:
    def read_block(self, n_frames: int) -> np.ndarray:
        raise NotImplementedError

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class FileModulator(ModulatorSource):
    """Loops a vocal file forever. Mono; downmixes if stereo."""

    def __init__(self, path: str, sample_rate: int):
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if sr != sample_rate:
            # Cheap linear resample; for vocoder testing it's fine.
            ratio = sample_rate / sr
            new_len = int(round(data.shape[0] * ratio))
            xs_old = np.linspace(0, 1, data.shape[0], dtype=np.float64)
            xs_new = np.linspace(0, 1, new_len, dtype=np.float64)
            resampled = np.empty((new_len, data.shape[1]), dtype=np.float32)
            for ch in range(data.shape[1]):
                resampled[:, ch] = np.interp(xs_new, xs_old, data[:, ch]).astype(np.float32)
            data = resampled
        self._data = data.mean(axis=1).astype(np.float32)  # mono
        self._pos = 0

    def read_block(self, n_frames: int) -> np.ndarray:
        out = np.empty(n_frames, dtype=np.float32)
        i = 0
        while i < n_frames:
            remaining = n_frames - i
            avail = self._data.shape[0] - self._pos
            take = min(remaining, avail)
            out[i : i + take] = self._data[self._pos : self._pos + take]
            self._pos += take
            i += take
            if self._pos >= self._data.shape[0]:
                self._pos = 0
        return out


class MicModulator(ModulatorSource):
    """Live mic. Pushes blocks to a ring buffer; read_block pops."""

    def __init__(self, sample_rate: int, block_size: int = 256, device: Optional[int] = None):
        self.sr = sample_rate
        self.block_size = block_size
        self.device = device
        # Ring buffer sized for ~250ms of latency tolerance.
        self._capacity = block_size * 32
        self._buf = np.zeros(self._capacity, dtype=np.float32)
        self._w = 0
        self._r = 0
        self._lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None

    def _input_callback(self, indata, frames, time_info, status):
        # indata: (frames, channels) float32
        mono = indata[:, 0] if indata.ndim == 2 else indata
        with self._lock:
            for i in range(frames):
                self._buf[self._w] = mono[i]
                self._w = (self._w + 1) % self._capacity
                # If we collide with read pointer, advance read (drop oldest).
                if self._w == self._r:
                    self._r = (self._r + 1) % self._capacity

    def start(self) -> None:
        if self._stream is not None:
            return
        self._stream = sd.InputStream(
            samplerate=self.sr,
            blocksize=self.block_size,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=self._input_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is None:
            return
        self._stream.stop()
        self._stream.close()
        self._stream = None

    def read_block(self, n_frames: int) -> np.ndarray:
        out = np.zeros(n_frames, dtype=np.float32)
        with self._lock:
            avail = (self._w - self._r) % self._capacity
            take = min(avail, n_frames)
            for i in range(take):
                out[i] = self._buf[self._r]
                self._r = (self._r + 1) % self._capacity
        return out

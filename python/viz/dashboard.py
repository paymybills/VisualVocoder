"""
HANDWAVE dashboard - the "what's playing" window.

Pure cv2 (already a dependency). Updates at ~30 Hz off the main thread.
Reads engine state by querying public getters; no shared state with the
audio thread.

Layout:

    +----------------------------------------------------------------+
    |  HANDWAVE      [ bar.beat ]  BPM=110  PLAYING / STOPPED        |
    |                                                                |
    |   CHORD: min9         ROOT: +0      VOCODER WET: ##########.   |
    |                                                                |
    |  drums   kick   X . . . X . . . X . . . X . . .                |
    |          snare  . . . . X . . . . . . . X . . .                |
    |          hat    . . X . . . X . . . X . . . X .                |
    |  pattern: fourfloor                                            |
    |                                                                |
    |  bass    pattern: pump  octave: -1  root: 220 Hz               |
    |          0 . 0 . 0 . 0 . 0 . 0 . 0 . 0 .                       |
    |                                                                |
    |  LOOPS:   [1 empty]  [2 PLAY 4.36s]  [3 REC]  [4 empty]        |
    |                                                                |
    |  master ============>                                          |
    |  synth  ====>                                                  |
    |  drums  ========>                                              |
    |  bass   ====>                                                  |
    +----------------------------------------------------------------+
"""

from __future__ import annotations

import numpy as np
import cv2

from audio.engine import AudioEngine
from audio.looper import LoopState


PALETTE = {
    "bg":     (15, 15, 18),
    "panel":  (25, 25, 30),
    "fg":     (220, 220, 220),
    "dim":    (140, 140, 140),
    "accent": (220, 130, 250),   # purple-pink
    "ok":     (130, 230, 160),
    "warn":   (90, 130, 250),
    "rec":    (80, 80, 240),
}


def _put(img, text, org, scale=0.6, color=PALETTE["fg"], thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


class Dashboard:
    def __init__(self, engine: AudioEngine, width: int = 980, height: int = 600):
        self.engine = engine
        self.w = width
        self.h = height
        self.window = "HANDWAVE"
        self._created = False

    def _ensure_window(self):
        if not self._created:
            cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)
            self._created = True

    def draw(self) -> np.ndarray:
        img = np.full((self.h, self.w, 3), PALETTE["bg"], dtype=np.uint8)

        eng = self.engine
        bar, beat, sixteenth = eng.bar_beat()
        playing = eng.transport_playing()

        # ---- header ----
        _put(img, "H A N D W A V E", (16, 38), 0.9, PALETTE["accent"], 2)
        status = "PLAYING" if playing else "STOPPED"
        status_color = PALETTE["ok"] if playing else PALETTE["dim"]
        _put(img, f"{status}", (self.w - 130, 38), 0.7, status_color, 2)
        _put(img, f"bar {bar+1}.{beat+1}.{sixteenth+1}   BPM {eng.bpm():.0f}",
             (16, 66), 0.55, PALETTE["dim"])

        # ---- chord row ----
        t = eng.targets_b()
        _put(img, f"CHORD  {eng.chord_name()}", (16, 110), 0.7, PALETTE["fg"], 2)
        _put(img, f"root {eng.root_offset():+d}", (240, 110), 0.6, PALETTE["dim"])
        # Vocoder wet bar.
        _put(img, "voc", (380, 110), 0.55, PALETTE["dim"])
        _bar_xy(img, 420, 96, 200, 18, t.vocoder_wet, PALETTE["accent"])
        _put(img, "cut", (640, 110), 0.55, PALETTE["dim"])
        _bar_xy(img, 680, 96, 200, 18, t.cutoff, PALETTE["warn"])

        # ---- drum grid ----
        drums = eng.drums()
        _put(img, f"DRUMS   pattern: {drums.pattern_name()}", (16, 158), 0.6, PALETTE["fg"])
        snap = drums.tracks_snapshot()
        row_y = 180
        cur_step = (beat * 4 + sixteenth) % 16
        for ti, name in enumerate(["kick", "snare", "hat", "ohat", "clap"]):
            y = row_y + ti * 28
            _put(img, name, (24, y + 18), 0.5, PALETTE["dim"])
            for s in range(16):
                cx = 100 + s * 26
                on = bool(snap[name][s])
                is_cur = (s == cur_step and playing)
                color = PALETTE["accent"] if on else PALETTE["panel"]
                if is_cur and not on:
                    color = (60, 60, 75)
                cv2.rectangle(img, (cx, y + 4), (cx + 22, y + 22), color, -1)
                if is_cur:
                    cv2.rectangle(img, (cx, y + 4), (cx + 22, y + 22), PALETTE["fg"], 1)

        # ---- bass row ----
        bass = eng.bass()
        y0 = row_y + 5 * 28 + 12
        _put(img, f"BASS    pattern: {bass.pattern_name}   oct: {bass.octave}", (16, y0 + 18), 0.6, PALETTE["fg"])
        for s in range(16):
            cx = 100 + s * 26
            offset = bass._pattern[s]  # type: ignore[attr-defined]
            on = offset is not None
            is_cur = (s == cur_step and playing)
            color = PALETTE["ok"] if on else PALETTE["panel"]
            if is_cur and not on:
                color = (60, 60, 75)
            cv2.rectangle(img, (cx, y0 + 32), (cx + 22, y0 + 50), color, -1)
            if on:
                _put(img, f"{offset:+d}", (cx + 2, y0 + 47), 0.4, PALETTE["bg"], 1)
            if is_cur:
                cv2.rectangle(img, (cx, y0 + 32), (cx + 22, y0 + 50), PALETTE["fg"], 1)

        # ---- looper ----
        y_loop = y0 + 80
        _put(img, "LOOPS", (16, y_loop), 0.6, PALETTE["fg"])
        slot_w = 200
        slot_h = 56
        for i, slot in enumerate(eng.looper().slots):
            x = 100 + i * (slot_w + 12)
            y = y_loop - 16
            cv2.rectangle(img, (x, y), (x + slot_w, y + slot_h), PALETTE["panel"], -1)
            label = f"{i+1}  {slot.state.value.upper()}"
            color = PALETTE["dim"]
            if slot.state == LoopState.PLAYING: color = PALETTE["ok"]
            elif slot.state in (LoopState.RECORDING, LoopState.OVERDUB): color = PALETTE["rec"]
            elif slot.state in (LoopState.ARMED_REC, LoopState.ARMED_PLAY): color = PALETTE["warn"]
            _put(img, label, (x + 10, y + 22), 0.55, color, 2)
            if slot.has_content():
                _put(img, f"{slot.length_seconds():.2f}s", (x + 10, y + 44), 0.45, PALETTE["dim"])

        # ---- meters ----
        y_m = self.h - 92
        for i, (name, val) in enumerate([
            ("master", eng.last_peak_master),
            ("synth",  eng.last_peak_synth),
            ("drums",  eng.last_peak_drums),
            ("bass",   eng.last_peak_bass),
        ]):
            yy = y_m + i * 18
            _put(img, name, (16, yy + 12), 0.45, PALETTE["dim"])
            _bar_xy(img, 90, yy, 360, 12, min(1.0, val), PALETTE["accent" if name == "master" else "ok"])

        # ---- footer hint ----
        _put(img,
             "space=play  []=chord  ;'=root  d=drumpat  b=basspat  1-4=loop arm  shift+1-4 clear  q=quit",
             (16, self.h - 12), 0.42, PALETTE["dim"])
        return img

    def show(self) -> int:
        self._ensure_window()
        img = self.draw()
        cv2.imshow(self.window, img)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        cv2.destroyWindow(self.window)


def _bar_xy(img, x, y, w, h, value01: float, color):
    cv2.rectangle(img, (x, y), (x + w, y + h), PALETTE["panel"], -1)
    fill = int(max(0.0, min(1.0, value01)) * w)
    if fill > 0:
        cv2.rectangle(img, (x, y), (x + fill, y + h), color, -1)

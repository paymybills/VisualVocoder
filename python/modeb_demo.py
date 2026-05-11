"""
HANDWAVE Mode B - full band demo.

Synth chord + vocoder + mic FX + drums + bass + sidechain + looper, with
a live dashboard window.

Keys (focus the dashboard window):
    space     play/stop transport
    z / x     BPM down/up by 1
    Z / X     BPM down/up by 5
    a / s     pitch down/up
    , / .     filter cut down/up
    j / k     resonance down/up
    n / m     vocoder wet down/up
    -  / =    master synth amp
    [ / ]     cycle chord preset
    ; / '     transpose root +/- semitone
    d / D     cycle drum pattern (D = reverse)
    b / B     cycle bass pattern (B = reverse)
    o / O     bass octave -/+
    r         toggle mic FX bus
    t / y     mic FX gain
    1 2 3 4   arm/advance loop slot (rec -> play -> overdub cycle)
    !  @  #  $  clear loop slot 1/2/3/4
    p         toggle mute slot under last arm
    f         use the --file modulator (if given)
    l         use the live mic
    g         no modulator (silence the vocoder source)
    q         quit

Usage:
    python modeb_demo.py
    python modeb_demo.py --mic           # vocoder = live mic (use headphones)
    python modeb_demo.py --file vox.wav
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2

from audio.engine import AudioEngine
from audio.mode_b import ModeBTargets
from audio.mic_fx import MicFXTargets
from viz.dashboard import Dashboard


def _clamp(v, lo, hi): return max(lo, min(hi, v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=str, default=None)
    ap.add_argument("--mic", action="store_true")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--bpm", type=float, default=110.0)
    args = ap.parse_args()

    engine = AudioEngine(sample_rate=args.sr, block_size=args.block, bpm=args.bpm)
    if args.mic:
        engine.use_mic_modulator()
    elif args.file:
        if not os.path.exists(args.file):
            print(f"file not found: {args.file}")
            sys.exit(1)
        engine.use_file_modulator(args.file)

    targets = ModeBTargets()
    fx = MicFXTargets()
    engine.set_targets_b(targets)
    engine.set_targets_fx(fx)
    engine.start()

    dashboard = Dashboard(engine)
    step = 0.04
    last_armed_slot = -1

    print("\nHANDWAVE - focus the dashboard window, press space to start.")

    try:
        while True:
            key = dashboard.show()
            if key == 255:
                time.sleep(0.012)
                continue

            ch = chr(key) if 32 <= key < 128 else None

            if ch == "q":
                break
            elif key == 32:  # space
                engine.transport_toggle()
            elif ch == "z":
                engine.set_bpm(engine.bpm() - 1)
            elif ch == "x":
                engine.set_bpm(engine.bpm() + 1)
            elif ch == "Z":
                engine.set_bpm(engine.bpm() - 5)
            elif ch == "X":
                engine.set_bpm(engine.bpm() + 5)
            elif ch == "a":
                targets.freq_norm = _clamp(targets.freq_norm - step, 0.0, 1.0)
            elif ch == "s":
                targets.freq_norm = _clamp(targets.freq_norm + step, 0.0, 1.0)
            elif ch == ",":
                targets.cutoff = _clamp(targets.cutoff - step, 0.0, 1.0)
            elif ch == ".":
                targets.cutoff = _clamp(targets.cutoff + step, 0.0, 1.0)
            elif ch == "j":
                targets.resonance = _clamp(targets.resonance - step, 0.0, 1.0)
            elif ch == "k":
                targets.resonance = _clamp(targets.resonance + step, 0.0, 1.0)
            elif ch == "n":
                targets.vocoder_wet = _clamp(targets.vocoder_wet - step, 0.0, 1.0)
            elif ch == "m":
                targets.vocoder_wet = _clamp(targets.vocoder_wet + step, 0.0, 1.0)
            elif ch == "-":
                targets.amp = _clamp(targets.amp - step, 0.0, 1.0)
            elif ch == "=":
                targets.amp = _clamp(targets.amp + step, 0.0, 1.0)
            elif ch == "[":
                engine.cycle_chord(-1)
            elif ch == "]":
                engine.cycle_chord(+1)
            elif ch == ";":
                engine.shift_root(-1)
            elif ch == "'":
                engine.shift_root(+1)
            elif ch == "d":
                engine.drums().cycle_pattern(+1)
            elif ch == "D":
                engine.drums().cycle_pattern(-1)
            elif ch == "b":
                engine.bass().cycle_pattern(+1)
            elif ch == "B":
                engine.bass().cycle_pattern(-1)
            elif ch == "o":
                engine.bass().octave = max(-2, engine.bass().octave - 1)
            elif ch == "O":
                engine.bass().octave = min(1, engine.bass().octave + 1)
            elif ch == "r":
                engine.toggle_mic_fx()
            elif ch == "t":
                fx.fx_gain = _clamp(fx.fx_gain - step, 0.0, 1.5)
            elif ch == "y":
                fx.fx_gain = _clamp(fx.fx_gain + step, 0.0, 1.5)
            elif ch in ("1", "2", "3", "4"):
                idx = int(ch) - 1
                engine.looper().slot(idx).arm_record()
                last_armed_slot = idx
            elif ch in ("!", "@", "#", "$"):
                idx = {"!": 0, "@": 1, "#": 2, "$": 3}[ch]
                engine.looper().slot(idx).arm_clear()
            elif ch == "p" and last_armed_slot >= 0:
                engine.looper().slot(last_armed_slot).toggle_mute()
            elif ch == "f" and args.file:
                engine.use_file_modulator(args.file)
            elif ch == "l":
                engine.use_mic_modulator()
            elif ch == "g":
                engine.set_modulator(None)

            engine.set_targets_b(targets)
            engine.set_targets_fx(fx)
    finally:
        engine.stop()
        dashboard.close()
        print("bye")


if __name__ == "__main__":
    main()

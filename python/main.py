"""
HANDWAVE — main.py

Step 1: Gesture Engine

Runs the full gesture recognition pipeline:
  Camera → MediaPipe → Smoother → Gesture Engine → Debug Output + Overlay

Press 'q' to quit.
Press 'm' to toggle debug terminal output.
"""

import cv2
import sys
import time
import numpy as np

from audio.engine import AudioEngine
from camera.capture import CameraCapture
from camera.overlay import OverlayRenderer
from inference.mediapipe_runner import MediaPipeRunner
from inference.smoother import FilterBank
from gesture.engine import GestureEngine, MODE_NAMES


def draw_hud(frame, params, fps):
    """Draw a minimal HUD on the main frame."""
    h, w = frame.shape[:2]
    mode_name = MODE_NAMES.get(params.mode, "???")

    # mode colors
    mode_colors = {
        0: (255, 180, 80),   # blue
        1: (200, 100, 255),  # purple
        2: (60, 200, 255),   # amber
    }
    color = mode_colors.get(params.mode, (255, 255, 255))

    # --- Top bar background ---
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Mode indicator
    cv2.putText(frame, f"MODE {chr(65 + params.mode)}: {mode_name}",
               (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    # FPS
    cv2.putText(frame, f"{fps:.0f} FPS",
               (w - 100, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
               (180, 180, 180), 1, cv2.LINE_AA)

    # Title
    title = "H A N D W A V E"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(frame, title, ((w - tw) // 2, 28),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1, cv2.LINE_AA)

    # --- Bottom bar ---
    bar_y = h - 30
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, bar_y - 5), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)

    # Left hand info
    cv2.putText(frame, f"L: {params.left_chord}",
               (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
               (180, 180, 180), 1, cv2.LINE_AA)

    # Right hand info
    r_text = f"R: {params.right_chord}"
    cv2.putText(frame, r_text,
               (w - 200, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
               color, 1, cv2.LINE_AA)

    # Crossfade bar (center bottom)
    bar_w = 200
    bar_h = 6
    bar_x = (w - bar_w) // 2
    bar_bg_y = h - 18

    cv2.rectangle(frame, (bar_x, bar_bg_y), (bar_x + bar_w, bar_bg_y + bar_h),
                 (60, 60, 60), -1)
    fill = int(params.crossfade * bar_w)
    cv2.rectangle(frame, (bar_x, bar_bg_y), (bar_x + fill, bar_bg_y + bar_h),
                 color, -1)

    return frame


def main():
    print("=" * 60)
    print("  H A N D W A V E  —  gesture engine v0.1")
    print("  press 'q' to quit | 'm' to toggle debug")
    print("=" * 60)

    # Initialize components
    camera = CameraCapture(device=0, width=640, height=480, fps=30)
    mp_runner = MediaPipeRunner(max_hands=2)
    smoother = FilterBank(freq=30.0, min_cutoff=1.5, beta=0.01)
    engine = GestureEngine()
    audio_engine = AudioEngine()

    overlay_left = OverlayRenderer()
    overlay_right = OverlayRenderer()

    show_debug = True
    fps = 0.0
    fps_alpha = 0.9
    last_time = time.monotonic()

    try:
        camera.start()
        audio_engine.start()
        print("[main] pipeline running...")

        while True:
            result = camera.get_frame(timeout=0.5)
            if result is None:
                continue

            frame_id, timestamp, frame = result

            # FPS computation
            now = time.monotonic()
            dt = now - last_time
            if dt > 0:
                instant_fps = 1.0 / dt
                fps = fps * fps_alpha + instant_fps * (1.0 - fps_alpha)
            last_time = now

            # --- MediaPipe inference ---
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands_data = mp_runner.process(frame_rgb, timestamp)

            # --- Smooth landmarks ---
            smoothed = {}
            for label, lms in hands_data.items():
                smoothed[label] = smoother.smooth(label, lms, timestamp)

            # --- Gesture engine ---
            params = engine.update(
                left_landmarks=smoothed.get("Left"),
                right_landmarks=smoothed.get("Right"),
            )
            audio_engine.update(params)

            # --- Draw overlays ---
            if "Left" in smoothed:
                frame = overlay_left.draw(
                    frame,
                    landmarks=smoothed["Left"],
                    finger_states=params.left_fingers,
                    mode=params.mode,
                    chord_name=params.left_chord,
                    flick_event=params.left_flick,
                    handedness="Left",
                )

            if "Right" in smoothed:
                frame = overlay_right.draw(
                    frame,
                    landmarks=smoothed["Right"],
                    finger_states=params.right_fingers,
                    mode=params.mode,
                    chord_name=params.right_chord,
                    flick_event=params.right_flick,
                    handedness="Right",
                )

            # --- HUD ---
            frame = draw_hud(frame, params, fps)

            # --- Debug terminal output ---
            if show_debug:
                print(engine.format_debug(), end='', flush=True)

            # --- Display ---
            cv2.imshow("HANDWAVE", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                show_debug = not show_debug
                if not show_debug:
                    print("\033[2J\033[H[debug output hidden]")

    except KeyboardInterrupt:
        print("\n[main] interrupted")
    finally:
        camera.stop()
        mp_runner.close()
        audio_engine.stop()
        cv2.destroyAllWindows()
        print("[main] shutdown complete")


if __name__ == "__main__":
    main()

"""
Webcam overlay rendering.

Draws gesture visualization overlays on the camera feed:
  - wrist ring (pulses with output RMS, colored by mode)
  - fingertip dots (glow for extended, dim for curled)
  - pinch arc (curved line between thumb and index)
  - flick ripple (expanding ring on flick detection)
  - chord label (current chord name)
"""

import cv2
import numpy as np
import math
from collections import deque
from typing import Optional, Tuple

# Mode colors (BGR format for OpenCV)
MODE_COLORS = {
    0: (255, 180, 80),   # MODE A filter: cool blue
    1: (200, 100, 255),  # MODE B synth: purple
    2: (60, 200, 255),   # MODE C granular: amber
}

# Finger tip landmark indices
FINGERTIP_IDS = [4, 8, 12, 16, 20]
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8

# Flick ripple state
MAX_RIPPLES = 5
RIPPLE_FRAMES = 12


class FlickRipple:
    """A single expanding ripple effect."""
    def __init__(self, center: Tuple[int, int], color: Tuple[int, int, int]):
        self.center = center
        self.color = color
        self.frame = 0
        self.max_frames = RIPPLE_FRAMES

    @property
    def alive(self) -> bool:
        return self.frame < self.max_frames

    def draw(self, img):
        if not self.alive:
            return

        t = self.frame / self.max_frames
        radius = int(20 + 60 * t)
        alpha = 1.0 - t
        thickness = max(1, int(3 * (1.0 - t)))

        color = tuple(int(c * alpha) for c in self.color)
        cv2.circle(img, self.center, radius, color, thickness, cv2.LINE_AA)

        self.frame += 1


class OverlayRenderer:
    """
    Renders gesture visualization overlays on camera frames.
    """

    def __init__(self):
        self.ripples: list = []
        self.output_rms = 0.0  # will be set from C++ writeback later

    def set_rms(self, rms: float):
        """Set the current output RMS for wrist ring pulsing."""
        self.output_rms = rms

    def spawn_ripple(self, center: Tuple[int, int], mode: int):
        """Spawn a new flick ripple effect."""
        color = MODE_COLORS.get(mode, (255, 255, 255))
        self.ripples.append(FlickRipple(center, color))
        # limit active ripples
        if len(self.ripples) > MAX_RIPPLES:
            self.ripples = self.ripples[-MAX_RIPPLES:]

    def draw(self, frame: np.ndarray, landmarks=None,
             finger_states: tuple = None, mode: int = 0,
             chord_name: str = "", flick_event=None,
             handedness: str = "Right") -> np.ndarray:
        """
        Draw all overlay elements for one hand.
        
        Args:
            frame: BGR image (modified in-place)
            landmarks: list of 21 (x,y,z) tuples (normalized 0-1)
            finger_states: tuple of 5 ints (T,I,M,R,P)
            mode: current mode (0,1,2)
            chord_name: string name of current chord
            flick_event: FlickEvent if just detected
            handedness: "Left" or "Right"
            
        Returns:
            Modified frame
        """
        if landmarks is None:
            # still draw active ripples even without landmarks
            for ripple in self.ripples:
                ripple.draw(frame)
            self.ripples = [r for r in self.ripples if r.alive]
            return frame

        h, w, _ = frame.shape

        def to_px(lm):
            return (int(lm[0] * w), int(lm[1] * h))

        mode_color = MODE_COLORS.get(mode, (255, 255, 255))

        # --- Wrist ring ---
        wrist_px = to_px(landmarks[WRIST])
        base_radius = 18
        pulse = 1.0 + 0.4 * self.output_rms
        radius = int(base_radius * pulse)

        # outer glow
        cv2.circle(frame, wrist_px, radius + 4, mode_color, 1, cv2.LINE_AA)
        # inner ring
        cv2.circle(frame, wrist_px, radius, mode_color, 2, cv2.LINE_AA)

        # --- Fingertip dots ---
        if finger_states is not None:
            for i, tip_id in enumerate(FINGERTIP_IDS):
                tip_px = to_px(landmarks[tip_id])
                extended = finger_states[i]

                if extended:
                    # bright glowing dot
                    cv2.circle(frame, tip_px, 7, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, tip_px, 10, mode_color, 1, cv2.LINE_AA)
                else:
                    # dim dot
                    dim_color = tuple(c // 3 for c in mode_color)
                    cv2.circle(frame, tip_px, 4, dim_color, -1, cv2.LINE_AA)

        # --- Pinch arc (thumb ↔ index) ---
        thumb_px = to_px(landmarks[THUMB_TIP])
        index_px = to_px(landmarks[INDEX_TIP])

        gap = math.sqrt((thumb_px[0] - index_px[0])**2 +
                       (thumb_px[1] - index_px[1])**2)
        max_gap = 150.0

        if gap < max_gap:
            # intensity based on proximity
            intensity = 1.0 - (gap / max_gap)
            arc_color = tuple(int(c * intensity) for c in mode_color)
            thickness = max(1, int(3 * intensity))

            # draw arc as a curved line through midpoint
            mid_x = (thumb_px[0] + index_px[0]) // 2
            mid_y = (thumb_px[1] + index_px[1]) // 2

            # offset midpoint perpendicular to the line for curve effect
            dx = index_px[0] - thumb_px[0]
            dy = index_px[1] - thumb_px[1]
            length = max(1, math.sqrt(dx*dx + dy*dy))
            nx, ny = -dy / length, dx / length
            curve_offset = int(gap * 0.3)

            ctrl_x = mid_x + int(nx * curve_offset)
            ctrl_y = mid_y + int(ny * curve_offset)

            # approximate bezier with polyline
            points = []
            for t in np.linspace(0, 1, 20):
                bx = (1-t)**2 * thumb_px[0] + 2*(1-t)*t * ctrl_x + t**2 * index_px[0]
                by = (1-t)**2 * thumb_px[1] + 2*(1-t)*t * ctrl_y + t**2 * index_px[1]
                points.append([int(bx), int(by)])

            points = np.array(points, dtype=np.int32)
            cv2.polylines(frame, [points], False, arc_color, thickness, cv2.LINE_AA)

        # --- Flick ripple ---
        if flick_event:
            self.spawn_ripple(wrist_px, mode)

        # Draw active ripples
        for ripple in self.ripples:
            ripple.draw(frame)
        self.ripples = [r for r in self.ripples if r.alive]

        # --- Chord label ---
        if chord_name:
            label_pos = (10, h - 15) if handedness == "Left" else (w - 200, h - 15)
            # background rectangle
            (tw, th), _ = cv2.getTextSize(chord_name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame,
                         (label_pos[0] - 4, label_pos[1] - th - 4),
                         (label_pos[0] + tw + 4, label_pos[1] + 4),
                         (0, 0, 0), -1)
            cv2.putText(frame, chord_name, label_pos,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 1, cv2.LINE_AA)

        # --- Hand skeleton (subtle) ---
        self._draw_skeleton(frame, landmarks, mode_color, w, h)

        return frame

    def _draw_skeleton(self, frame, landmarks, color, w, h):
        """Draw subtle hand skeleton connections."""
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),      # thumb
            (0, 5), (5, 6), (6, 7), (7, 8),       # index
            (0, 9), (9, 10), (10, 11), (11, 12),   # middle
            (0, 13), (13, 14), (14, 15), (15, 16),  # ring
            (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
            (5, 9), (9, 13), (13, 17),              # palm
        ]

        dim_color = tuple(c // 4 for c in color)

        for start, end in connections:
            p1 = (int(landmarks[start][0] * w), int(landmarks[start][1] * h))
            p2 = (int(landmarks[end][0] * w), int(landmarks[end][1] * h))
            cv2.line(frame, p1, p2, dim_color, 1, cv2.LINE_AA)

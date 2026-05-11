"""
Flick detector for wrist-based gesture triggers.

Detects rapid upward or downward wrist movements using angular velocity
computed over a sliding window. Implements a refractory period to prevent
retriggering.

Thresholds (from arch doc):
  trigger: 4.0 deg/frame angular velocity
  refractory reset: velocity < 1.2 deg/frame
"""

import math
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# Constants
WINDOW_SIZE = 8          # frames for velocity computation
TRIGGER_THRESHOLD = 4.0  # degrees per frame
REFRACTORY_THRESHOLD = 1.2  # degrees per frame to exit refractory

WRIST = 0
MIDDLE_MCP = 9


@dataclass
class FlickEvent:
    """Represents a detected flick."""
    direction: str  # "up" or "down"
    magnitude: float  # angular velocity in deg/frame
    frame: int


class FlickDetector:
    """
    Detects wrist flick gestures (up and down).
    
    Uses the angle of the wrist-to-middle-MCP vector relative to horizontal,
    tracked over a sliding window to compute angular velocity.
    """

    def __init__(self):
        self.angle_history = deque(maxlen=WINDOW_SIZE)
        self.in_refractory = False
        self.frame_count = 0
        self.last_event: Optional[FlickEvent] = None

    def _compute_wrist_angle(self, landmarks) -> float:
        """
        Compute the angle of the forehand direction vector.
        
        Uses wrist (landmark 0) to middle finger MCP (landmark 9)
        to get a stable representation of hand orientation.
        
        Returns angle in degrees from horizontal.
        """
        wrist = landmarks[WRIST]
        mid_mcp = landmarks[MIDDLE_MCP]

        dx = mid_mcp[0] - wrist[0]
        dy = mid_mcp[1] - wrist[1]

        # angle from horizontal, in degrees
        # Y is flipped in screen coords (down is positive)
        angle = math.degrees(math.atan2(-dy, dx))
        return angle

    def update(self, landmarks) -> Optional[FlickEvent]:
        """
        Process new landmarks and check for flick.
        
        Args:
            landmarks: list of 21 (x, y, z) tuples
            
        Returns:
            FlickEvent if detected, None otherwise
        """
        self.frame_count += 1
        self.last_event = None

        angle = self._compute_wrist_angle(landmarks)
        self.angle_history.append(angle)

        if len(self.angle_history) < WINDOW_SIZE:
            return None

        # angular velocity: change over the window
        angles = list(self.angle_history)
        # average velocity over window (degrees per frame)
        velocity = (angles[-1] - angles[0]) / (WINDOW_SIZE - 1)

        abs_vel = abs(velocity)

        if self.in_refractory:
            if abs_vel < REFRACTORY_THRESHOLD:
                self.in_refractory = False
            return None

        if abs_vel >= TRIGGER_THRESHOLD:
            # positive velocity = upward flick (in screen coords, angle increases)
            # negative velocity = downward flick
            direction = "up" if velocity > 0 else "down"
            event = FlickEvent(
                direction=direction,
                magnitude=abs_vel,
                frame=self.frame_count
            )
            self.last_event = event
            self.in_refractory = True
            return event

        return None

    def reset(self):
        self.angle_history.clear()
        self.in_refractory = False
        self.last_event = None

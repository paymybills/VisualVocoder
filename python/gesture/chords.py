"""
Chord detection engine for both hands.

Detects finger extension states (extended vs curled) and matches
against predefined chord patterns. Requires HOLD_FRAMES consecutive
frames to activate a chord (debouncing).

Finger state: (Thumb, Index, Middle, Ring, Pinky)
  1 = extended, 0 = curled
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple


# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# How many consecutive frames a chord must be held to activate
HOLD_FRAMES = 4

# Chord definitions: name → (T, I, M, R, P) pattern
LEFT_CHORDS = {
    "NEUTRAL":      (1, 1, 1, 1, 1),  # flat open
    "MUTE":         (0, 0, 0, 0, 0),  # fist
    "MERGE_READY":  (0, 0, 1, 0, 0),  # middle only
    "NUDGE_UP":     (0, 1, 0, 0, 0),  # index only
}

RIGHT_CHORDS = {
    "FILTER":       (1, 1, 1, 1, 1),  # flat open — MODE A default
    "FILTER_SWEEP": (1, 1, 0, 0, 0),  # thumb+index — filter submode
    "REVERB":       (1, 0, 1, 0, 0),  # thumb+middle — reverb submode
    "SYNTH":        (0, 1, 1, 0, 0),  # peace sign — MODE B
    "GRANULAR":     (0, 1, 0, 0, 0),  # index point — MODE C
}


@dataclass
class ChordState:
    """Tracks chord detection state for one hand."""
    current_chord: Optional[str] = None
    current_fingers: Tuple[int, ...] = (0, 0, 0, 0, 0)
    candidate_chord: Optional[str] = None
    candidate_count: int = 0
    raw_fingers: Tuple[int, ...] = (0, 0, 0, 0, 0)


def _finger_is_extended(landmarks, tip_idx: int, pip_idx: int,
                         mcp_idx: int, is_thumb: bool = False,
                         handedness: str = "Right") -> bool:
    """
    Determine if a finger is extended based on landmark positions.
    
    For thumb: compare tip to IP joint in the X-axis (accounts for handedness).
    For other fingers: compare tip Y to PIP Y (screen coordinates, Y increases downward).
    """
    tip = landmarks[tip_idx]
    pip = landmarks[pip_idx]
    mcp = landmarks[mcp_idx]

    if is_thumb:
        # Thumb uses X-axis comparison
        # For right hand: extended if tip.x > ip.x (thumb points right)
        # For left hand: extended if tip.x < ip.x (thumb points left)
        ip = landmarks[THUMB_IP]
        if handedness == "Right":
            return tip[0] > ip[0]
        else:
            return tip[0] < ip[0]
    else:
        # Other fingers: extended if tip is above (lower Y) PIP joint
        # Also check the angle at PIP to handle edge cases
        return tip[1] < pip[1]


def detect_finger_states(landmarks, handedness: str = "Right") -> Tuple[int, ...]:
    """
    Detect which fingers are extended.
    
    Args:
        landmarks: list of 21 (x, y, z) tuples (smoothed)
        handedness: "Left" or "Right"
        
    Returns:
        Tuple of 5 ints (T, I, M, R, P), each 0 or 1
    """
    thumb = int(_finger_is_extended(
        landmarks, THUMB_TIP, THUMB_IP, THUMB_MCP,
        is_thumb=True, handedness=handedness
    ))
    index = int(_finger_is_extended(
        landmarks, INDEX_TIP, INDEX_PIP, INDEX_MCP
    ))
    middle = int(_finger_is_extended(
        landmarks, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP
    ))
    ring = int(_finger_is_extended(
        landmarks, RING_TIP, RING_PIP, RING_MCP
    ))
    pinky = int(_finger_is_extended(
        landmarks, PINKY_TIP, PINKY_PIP, PINKY_MCP
    ))

    return (thumb, index, middle, ring, pinky)


class ChordEngine:
    """
    Chord recognition engine for a single hand.
    
    Matches finger states against known chord patterns with
    temporal debouncing (HOLD_FRAMES consecutive matches required).
    """

    def __init__(self, chord_table: dict, handedness: str = "Right"):
        self.chord_table = chord_table
        self.handedness = handedness
        self.state = ChordState()

    def update(self, landmarks) -> ChordState:
        """
        Process new landmarks and update chord state.
        
        Args:
            landmarks: list of 21 (x, y, z) tuples
            
        Returns:
            Updated ChordState
        """
        fingers = detect_finger_states(landmarks, self.handedness)
        self.state.raw_fingers = fingers

        # find matching chord
        matched = None
        for name, pattern in self.chord_table.items():
            if fingers == pattern:
                matched = name
                break

        # debounce logic
        if matched == self.state.candidate_chord:
            self.state.candidate_count += 1
        else:
            self.state.candidate_chord = matched
            self.state.candidate_count = 1

        if self.state.candidate_count >= HOLD_FRAMES:
            self.state.current_chord = matched
            self.state.current_fingers = fingers

        return self.state

    def reset(self):
        self.state = ChordState()

"""
Continuous gesture feature extraction.

Extracts all continuous parameters from hand landmarks:
  - wrist height
  - hand openness
  - pinch gaps (index-thumb, middle-thumb)
  - palm rotation
  - per-finger curl values
"""

import math
import numpy as np
from dataclasses import dataclass
from .rotation import extract_rotation


# Landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIP_INDICES = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

# Finger joint triplets for curl computation (MCP, PIP, DIP)
FINGER_JOINTS = [
    (INDEX_MCP, INDEX_PIP, INDEX_DIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP),
    (RING_MCP, RING_PIP, RING_DIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP),
]


@dataclass
class HandFeatures:
    """All continuous features extracted from one hand."""
    wrist_height: float = 0.5       # 0=top, 1=bottom (Y-flipped)
    hand_openness: float = 0.5      # 0=closed, 1=fully open
    pinch_index_thumb: float = 1.0  # distance, 0=pinching
    pinch_middle_thumb: float = 1.0
    palm_rotation: float = 0.5      # 0=left, 1=right
    finger_curls: tuple = (0.0, 0.0, 0.0, 0.0)  # I, M, R, P
    mean_curl: float = 0.0          # average of all finger curls


def _distance(p1, p2) -> float:
    """Euclidean distance between two (x, y, z) points."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))


def _palm_center(landmarks) -> tuple:
    """Approximate palm center as centroid of MCP joints."""
    mcps = [landmarks[i] for i in [INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]]
    cx = sum(p[0] for p in mcps) / 4.0
    cy = sum(p[1] for p in mcps) / 4.0
    cz = sum(p[2] for p in mcps) / 4.0
    return (cx, cy, cz)


def _joint_angle(p1, p2, p3) -> float:
    """
    Compute angle at p2 formed by p1-p2-p3.
    Returns angle in degrees [0, 180].
    """
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)

    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-7 or n2 < 1e-7:
        return 0.0

    cos_angle = np.dot(v1, v2) / (n1 * n2)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return math.degrees(math.acos(cos_angle))


def extract_features(landmarks, image_height: int = 480) -> HandFeatures:
    """
    Extract all continuous features from smoothed landmarks.
    
    Args:
        landmarks: list of 21 (x, y, z) tuples (normalized 0-1 coords)
        image_height: for aspect correction (not needed for normalized)
        
    Returns:
        HandFeatures dataclass with all parameters
    """
    features = HandFeatures()

    # --- wrist height ---
    # landmark[0].y, already in 0-1 range (0=top, 1=bottom)
    # flip so 0=bottom, 1=top for more intuitive mapping
    features.wrist_height = 1.0 - landmarks[WRIST][1]

    # --- hand openness ---
    # mean distance of fingertips from palm center
    palm = _palm_center(landmarks)
    distances = [_distance(landmarks[i], palm) for i in FINGERTIP_INDICES]
    mean_dist = sum(distances) / len(distances)
    # normalize: typical range 0.05-0.25 in normalized coords
    features.hand_openness = max(0.0, min(1.0, (mean_dist - 0.05) / 0.20))

    # --- pinch gaps ---
    thumb_tip = landmarks[THUMB_TIP]
    index_tip = landmarks[INDEX_TIP]
    middle_tip = landmarks[MIDDLE_TIP]

    pinch_it = _distance(thumb_tip, index_tip)
    pinch_mt = _distance(thumb_tip, middle_tip)

    # normalize: typical range 0.01-0.20
    features.pinch_index_thumb = max(0.0, min(1.0, pinch_it / 0.20))
    features.pinch_middle_thumb = max(0.0, min(1.0, pinch_mt / 0.20))

    # --- palm rotation ---
    features.palm_rotation = extract_rotation(landmarks)

    # --- finger curls ---
    curls = []
    for mcp, pip, dip in FINGER_JOINTS:
        angle = _joint_angle(
            landmarks[mcp], landmarks[pip], landmarks[dip]
        )
        # 180° = straight/extended (curl=0), ~60° = fully curled (curl=1)
        curl = max(0.0, min(1.0, (180.0 - angle) / 120.0))
        curls.append(curl)

    features.finger_curls = tuple(curls)
    features.mean_curl = sum(curls) / len(curls)

    return features

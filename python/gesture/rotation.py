"""
Palm rotation extraction.

Computes the palm normal vector from hand landmarks and extracts
the X-component as a rotation parameter (0-1, center = 0.5).

Method from arch doc:
  knuckle_vec = landmark[17] - landmark[5]
  depth_vec   = landmark[9]  - landmark[0]
  normal      = cross(knuckle_vec, depth_vec)
  rotation    = normal.x (mapped to 0-1)
"""

import numpy as np


# Landmark indices
WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
PINKY_MCP = 17


def compute_palm_normal(landmarks) -> np.ndarray:
    """
    Compute the palm normal vector from hand landmarks.
    
    Uses cross product of two palm vectors:
      - knuckle vector: pinky MCP → index MCP (across palm)
      - depth vector: middle MCP → wrist (along palm)
    
    Returns:
        Normalized 3D normal vector.
    """
    p5 = np.array(landmarks[INDEX_MCP])
    p9 = np.array(landmarks[MIDDLE_MCP])
    p17 = np.array(landmarks[PINKY_MCP])
    p0 = np.array(landmarks[WRIST])

    knuckle_vec = p17 - p5   # across the palm
    depth_vec = p9 - p0      # along the palm

    normal = np.cross(knuckle_vec, depth_vec)

    magnitude = np.linalg.norm(normal)
    if magnitude < 1e-7:
        return np.array([0.0, 0.0, 1.0])

    return normal / magnitude


def extract_rotation(landmarks) -> float:
    """
    Extract palm rotation as a 0-1 parameter.
    
    Maps the X-component of the palm normal to [0, 1] range.
    Center (palm facing camera) ≈ 0.5
    Rotated left ≈ 0.0
    Rotated right ≈ 1.0
    
    Args:
        landmarks: list of 21 (x, y, z) tuples
        
    Returns:
        Rotation value in [0, 1] range
    """
    normal = compute_palm_normal(landmarks)

    # normal.x ranges roughly from -1 to 1
    # map to 0-1, clamp
    rotation = (normal[0] + 1.0) * 0.5
    rotation = max(0.0, min(1.0, rotation))

    return rotation

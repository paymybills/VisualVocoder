"""
MediaPipe inference runner.

Runs MediaPipe Hands model on camera frames, extracting
landmarks for both hands simultaneously.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import mediapipe as mp
from mediapipe.tasks.python.core import base_options as base_options_module
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.vision.core import vision_task_running_mode

_BaseOptions = base_options_module.BaseOptions
_HandLandmarker = hand_landmarker.HandLandmarker
_HandLandmarkerOptions = hand_landmarker.HandLandmarkerOptions
_RunningMode = vision_task_running_mode.VisionTaskRunningMode


class MediaPipeRunner:
    """
    Runs MediaPipe hand tracking on camera frames.
    Returns smoothed landmarks for both hands.
    """

    def __init__(self, max_hands=2, min_detection=0.7, min_tracking=0.6):
        model_path = Path(__file__).resolve().parents[2] / "assets" / "hand_landmarker.task"
        if not model_path.exists():
            raise FileNotFoundError(
                "MediaPipe hand landmarker model not found at "
                f"{model_path}. Download the model to continue."
            )

        options = _HandLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=str(model_path)),
            running_mode=_RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_detection,
            min_tracking_confidence=min_tracking,
        )
        self.landmarker = _HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def process(
        self,
        frame_rgb,
        timestamp,
    ) -> Dict[str, List[Tuple[float, float, float]]]:
        """
        Process an RGB frame and return landmarks per hand.

        Args:
            frame_rgb: RGB image (numpy array)
            timestamp: Monotonic timestamp in seconds

        Returns:
            Dict mapping "Left"/"Right" to list of 21 (x,y,z) tuples.
            MediaPipe reports handedness from camera's perspective,
            but since we mirror the feed, we swap labels.
        """
        timestamp_ms = int(timestamp * 1000.0)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        hands_data = {}

        if results.hand_landmarks:
            for idx, hand_lms in enumerate(results.hand_landmarks):
                label = None
                if results.handedness and idx < len(results.handedness):
                    if results.handedness[idx]:
                        label = results.handedness[idx][0].category_name
                if not label:
                    label = "Left" if idx == 0 else "Right"

                # MediaPipe label (from camera perspective)
                if label == "Left":
                    user_label = "Right"
                elif label == "Right":
                    user_label = "Left"
                else:
                    user_label = label

                landmarks = [(lm.x, lm.y, lm.z) for lm in hand_lms]
                hands_data[user_label] = landmarks

        return hands_data

    def close(self):
        if self.landmarker:
            self.landmarker.close()

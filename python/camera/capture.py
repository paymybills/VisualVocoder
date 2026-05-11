"""
Camera capture thread.

Manages webcam capture via OpenCV in a separate thread,
pushing frames to a queue for the inference thread.
"""

import cv2
import time
import threading
from queue import Queue
from typing import Optional


class CameraCapture:
    """Threaded camera capture with queue-based frame delivery."""

    def __init__(self, device=0, width=640, height=480, fps=30, queue_size=2):
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_queue = Queue(maxsize=queue_size)
        self._cap = None
        self._thread = None
        self._running = False
        self._frame_count = 0

    def start(self):
        self._cap = cv2.VideoCapture(self.device)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera device {self.device}")
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"[camera] started: {self.width}x{self.height}")

    def _loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.001)
                continue
            self._frame_count += 1
            frame = cv2.flip(frame, 1)
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except Exception:
                    pass
            self.frame_queue.put((self._frame_count, time.monotonic(), frame))

    def get_frame(self, timeout=0.1):
        try:
            return self.frame_queue.get(timeout=timeout)
        except Exception:
            return None

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
        print("[camera] stopped")

"""
Module 1 — Video Acquisition
Wraps OpenCV VideoCapture for webcam or video-file input.
Outputs Frame objects with timestamp and FPS metadata.
"""
import time
import cv2
import numpy as np
from .data_types import Frame

class VideoSource:
    """
    Thin wrapper over cv2.VideoCapture.

    Parameters
    ----------
    source : int or str
        0 (or any int) for webcam index; path string for video file.
    width, height : int, optional
        Request a capture resolution from the webcam.  Ignored for files.
    """

    def __init__(self, source: int | str = 0,
                 width: int | None = None,
                 height: int | None = None):
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source!r}")

        if isinstance(source, int):
            if width is not None:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height is not None:
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self._source = source
        self._start_time = time.perf_counter()
        self._frame_idx = 0

    # ------------------------------------------------------------------
    # Properties

    @property
    def fps(self) -> float:
        # Nominal frame rate reported by the source; falls back to 30 
        v = self._cap.get(cv2.CAP_PROP_FPS)
        return float(v) if v > 0 else 30.0

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def total_frames(self) -> int | None:
        # Total frame count for video files. None for live webcam
        n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return n if n > 0 else None

    @property
    def is_file(self) -> bool:
        return isinstance(self._source, str)

    # ------------------------------------------------------------------
    # Read

    def read(self) -> Frame | None:
        """
        Read the next frame.

        Returns None when the source is exhausted (end of file or camera
        disconnected).
        """
        ok, image = self._cap.read()
        if not ok or image is None:
            return None

        ts = time.perf_counter() - self._start_time
        frame = Frame(
            image=image,
            timestamp=ts,
            frame_idx=self._frame_idx,
            fps=self.fps,
        )
        self._frame_idx += 1
        return frame

    def reset(self) -> None:
        # Seek back to frame 0 (video files only; no-op for webcam) 
        if self.is_file:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._start_time = time.perf_counter()
            self._frame_idx = 0

    # ------------------------------------------------------------------
    # Resource management

    def release(self) -> None:
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()

    def __repr__(self) -> str:
        return (f"VideoSource(source={self._source!r}, "
                f"{self.width}x{self.height} @ {self.fps:.1f} fps)")
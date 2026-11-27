# Module 2 — Face Detection
# Two back-ends selectable at run time:
from __future__ import annotations
import abc
from typing import List
import cv2
import numpy as np
from .data_types import Detection, Frame

# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class FaceDetector(abc.ABC):
    # Common interface for all face-detection back-ends 

    @abc.abstractmethod
    def detect(self, frame: Frame) -> List[Detection]: ...  # abstract

# ---------------------------------------------------------------------------
# Back-end 1 — InsightFace SCRFD  (PDF primary recommendation)
# ---------------------------------------------------------------------------

# Face detector backed by InsightFace SCRFD.
class SCRFDDetector(FaceDetector):

    def __init__(
        self,
        model_name: str = "buffalo_sc",
        det_size: tuple[int, int] = (640, 640),
        conf_threshold: float = 0.5,
        gpu: bool = True,
    ):
        try:
            from insightface.app import FaceAnalysis  # type: ignore
        except ImportError as e:
            raise ImportError(
                "insightface is required for SCRFDDetector.  "
                "Install it with: pip install insightface onnxruntime"
            ) from e

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if gpu
            else ["CPUExecutionProvider"]
        )
        self._app = FaceAnalysis(
            name=model_name,
            allowed_modules=["detection"],
            providers=providers,
        )
        self._app.prepare(ctx_id=0 if gpu else -1, det_size=det_size)
        self._conf_threshold = conf_threshold

    def detect(self, frame: Frame) -> List[Detection]:
        faces = self._app.get(frame.image)
        detections = []
        for f in faces:
            conf = float(f.det_score)
            if conf < self._conf_threshold:
                continue
            bbox = np.array(f.bbox, dtype=np.float32)        # (4,)
            kps = (
                np.array(f.kps, dtype=np.float32)             # (5, 2)
                if f.kps is not None
                else None
            )
            detections.append(Detection(bbox=bbox, confidence=conf, landmarks=kps))
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

# ---------------------------------------------------------------------------
# Back-end 2 — Google MediaPipe  (lightweight alternative)
# ---------------------------------------------------------------------------

# Face detector backed by Google MediaPipe Face Detection (Tasks API, v0.10+).
class MediaPipeFaceDetector(FaceDetector):

    # MediaPipe Tasks keypoint order → InsightFace 5-point order
    # InsightFace: [right_eye, left_eye, nose, right_mouth, left_mouth]
    # MP Tasks:    [left_eye(0), right_eye(1), nose(2), mouth(3), left_ear(4), right_ear(5)]
    _KP_MAP = [1, 0, 2, 3, 3]  # mouth centre duplicated for right/left corners

    _MODEL_URLS = {
        0: "https://storage.googleapis.com/mediapipe-models/face_detector/"
           "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        1: "https://storage.googleapis.com/mediapipe-models/face_detector/"
           "blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
    }
    _MODEL_NAMES = {
        0: "blaze_face_short_range.tflite",
        1: "blaze_face_full_range_sparse.tflite",
    }

    def __init__(self, model_selection: int = 0, conf_threshold: float = 0.5,
                 model_dir: str | None = None):
        try:
            import mediapipe as mp  # type: ignore
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as e:
            raise ImportError(
                "mediapipe>=0.10 is required for MediaPipeFaceDetector.  "
                "Install it with: pip install mediapipe"
            ) from e

        import os, urllib.request, pathlib

        # Resolve model path, download if needed
        cache = pathlib.Path(model_dir or pathlib.Path.home() / ".cache" / "mediapipe")
        cache.mkdir(parents=True, exist_ok=True)
        model_path = cache / self._MODEL_NAMES[model_selection]
        if not model_path.exists():
            url = self._MODEL_URLS[model_selection]
            print(f"[MediaPipeFaceDetector] Downloading model from {url} ...")
            urllib.request.urlretrieve(url, model_path)
            print(f"[MediaPipeFaceDetector] Saved to {model_path}")

        base_opts = mp_python.BaseOptions(model_asset_path=str(model_path))
        opts = mp_vision.FaceDetectorOptions(
            base_options=base_opts,
            min_detection_confidence=conf_threshold,
        )
        self._detector = mp_vision.FaceDetector.create_from_options(opts)
        self._mp = mp
        self._conf_threshold = conf_threshold

    def detect(self, frame: Frame) -> List[Detection]:
        h, w = frame.image.shape[:2]
        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb
        )
        result = self._detector.detect(mp_image)

        detections: List[Detection] = []
        for d in result.detections:
            conf = float(d.categories[0].score) if d.categories else 0.0
            if conf < self._conf_threshold:
                continue

            bb = d.bounding_box
            x1 = max(0.0, float(bb.origin_x))
            y1 = max(0.0, float(bb.origin_y))
            x2 = min(float(w), float(bb.origin_x + bb.width))
            y2 = min(float(h), float(bb.origin_y + bb.height))
            bbox = np.array([x1, y1, x2, y2], dtype=np.float32)

            if d.keypoints:
                kps = np.array(
                    [[d.keypoints[i].x * w, d.keypoints[i].y * h]
                     for i in self._KP_MAP],
                    dtype=np.float32,
                )  # (5, 2)
            else:
                kps = None

            detections.append(Detection(bbox=bbox, confidence=conf, landmarks=kps))

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def __del__(self):
        if hasattr(self, "_detector"):
            self._detector.close()

# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

_BACKENDS = {
    "scrfd": SCRFDDetector,
    "mediapipe": MediaPipeFaceDetector,
}

# Convenience factory.
def build_detector(backend: str = "scrfd", **kwargs) -> FaceDetector:
    key = backend.lower()
    if key not in _BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}. Choose from {list(_BACKENDS)}")
    return _BACKENDS[key](**kwargs)

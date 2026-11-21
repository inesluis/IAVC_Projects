# Shared data structures passed between pipeline modules
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class Frame:
    # Output of Module 1 (video acquisition)
    image: np.ndarray    # BGR, shape (H, W, 3)
    timestamp: float     # seconds since source open
    frame_idx: int
    fps: float           # source nominal FPS


@dataclass
class Detection:
    # Output of Module 2 (face detection) — one entry per detected face
    bbox: np.ndarray        # [x1, y1, x2, y2] float32
    confidence: float
    landmarks: np.ndarray   # (5, 2) float32 (x, y): right-eye, left-eye,
                            # nose-tip, right-mouth, left-mouth; None when
                            # the detector does not provide landmarks


@dataclass
class FaceCrop:
    # Output of Module 3 (face alignment) — one aligned crop per detection
    image: np.ndarray       # BGR, shape (size, size, 3) — normalised face crop
    size: int               # crop side length in pixels (e.g. 112 or 224)
    detection: Detection    # originating detection (bbox + landmarks)
    aligned: bool           # True = similarity-transform alignment used
                            # False = fallback plain bbox crop (no landmarks)
    laplacian_var: float    # blur proxy: Laplacian variance of the crop
                            # low value (~< 50) = blurry / low quality


@dataclass
class Embedding:
    # Output of Module 5 (identity recognition) — one per FaceCrop
    vector: np.ndarray      # (512,) float32, L2-normalised ArcFace embedding
    face_crop: FaceCrop     # source crop


@dataclass
class AttributePrediction:
    # Output of Module 4 (attribute estimation, implemented by B)
    # A consumes this for the UI overlay; B fills it via src/attributes.py
    age: float                              # apparent age point estimate
    age_range: tuple[int, int]              # e.g. (25, 34)
    gender: str                             # dataset-defined: "Male" / "Female"
    gender_conf: float                      # [0.0, 1.0]
    expression: str                         # top-1 visible expression label
    expression_probs: dict[str, float]      # all class probabilities
    uncertain: bool                         # True if any output below confidence threshold

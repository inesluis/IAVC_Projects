# Crop for attributes (M4) — AffectNet template
from __future__ import annotations
import cv2
import numpy as np

# AffectNet 112×112 template (median of SCRFD landmarks, 400 images).
# Order: right eye, left eye, nose, right mouth, left mouth (same as ArcFace).
# Source: results/affectnet_alignment/template.json
AFFECTNET_DST_112 = np.array([
    [33.7021, 41.9262],
    [79.2250, 41.4845],
    [56.6689, 69.4242],
    [39.1293, 90.2299],
    [74.2176, 89.6464],
], dtype=np.float32)

# ArcFace 112 → AffectNet 112 similarity (ArcFace coords → AffectNet coords).
# Scale 1.212, rotation -0.1°, translation (-11.5; -20.5).
_ARCFACE_TO_AFFECTNET_112 = np.array([
    [1.212392, 0.002457, -11.513708],
    [-0.002457, 1.212392, -20.492036],
], dtype=np.float64)

# ArcFace crop (any side, e.g. 112 or 224) → crop in AffectNet geometry, out_size × out_size.
def to_attr_crop(arcface_crop: np.ndarray, out_size: int = 112) -> np.ndarray:
    s_in = arcface_crop.shape[0] / 112.0
    s_out = out_size / 112.0
    # input coords → ArcFace 112 → AffectNet 112 → output coords
    M = _ARCFACE_TO_AFFECTNET_112.copy()
    M[:, :2] *= s_out / s_in
    M[:, 2] *= s_out
    return cv2.warpAffine(arcface_crop, M, (out_size, out_size),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
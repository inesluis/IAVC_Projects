"""
Module 3 — Face Alignment
Warps each detected face to a canonical frontal-face template using the
5-point facial landmarks produced by Module 2.

Standard approach (PDF §4.1 / InsightFace convention):
  - Similarity transform estimated between the 5 detected landmarks and the
    ArcFace 112×112 canonical template (Deng et al., CVPR 2019).
  - The transform maps landmarks → template and cv2.warpAffine applies it
    forward; identical to insightface.utils.face_align.norm_crop.

Deviation from PDF / extras documented here
-------------------------------------------
1. Fallback bbox crop: when landmarks are None (MediaPipe failure, low
   confidence) the face is cropped from the bounding box and resized.
   The FaceCrop.aligned flag distinguishes the two cases so downstream
   modules can filter or weight accordingly.

2. Scalable output size: `out_size` defaults to 112 (ArcFace / recognition),
   but can be set to 224 for ViT-based attribute models.  The canonical
   template is scaled proportionally so alignment geometry is preserved.

3. Laplacian blur score: each FaceCrop carries `laplacian_var`, the variance
   of the Laplacian on the grayscale crop.  Blurry crops (< ~50) can be
   flagged as uncertain in downstream modules without discarding detections.

Usage
-----
    from src.face_alignment import FaceAligner
    aligner = FaceAligner(out_size=112)
    crops = aligner.align_all(frame, detections)
    # crops[i].image  → (112, 112, 3) BGR aligned face
    # crops[i].aligned → True if landmark-based, False if bbox fallback
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage import transform as trans  # skimage already in requirements

from .data_types import Detection, FaceCrop, Frame

# ---------------------------------------------------------------------------
# ArcFace canonical 5-point template at 112 × 112
# Source: InsightFace / Deng et al. ArcFace (CVPR 2019)
# Order: right-eye, left-eye, nose-tip, right-mouth, left-mouth
# ---------------------------------------------------------------------------
_ARCFACE_DST_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


class FaceAligner:
    """
    Align detected faces to a canonical frontal template.

    Parameters
    ----------
    out_size : int
        Side length (pixels) of the square output crop.
        112  — ArcFace / face recognition models (default)
        224  — ViT-based age-gender / expression models
    blur_threshold : float
        Laplacian variance below this value is considered blurry.
        Stored in FaceCrop; nothing is discarded — caller decides.
    """

    def __init__(self, out_size: int = 112, blur_threshold: float = 50.0):
        self._out_size = out_size
        self._blur_threshold = blur_threshold
        # Scale canonical template to requested output size
        scale = out_size / 112.0
        self._dst = _ARCFACE_DST_112 * scale

    # ------------------------------------------------------------------
    # Public API

    def align(self, frame: Frame, detection: Detection) -> FaceCrop:
        """Align one face. Returns a FaceCrop with the warped image."""
        if detection.landmarks is not None:
            crop, aligned = self._warp_affine(frame.image, detection.landmarks)
        else:
            crop, aligned = self._bbox_crop(frame.image, detection.bbox)

        lv = self._laplacian_var(crop)
        return FaceCrop(
            image=crop,
            size=self._out_size,
            detection=detection,
            aligned=aligned,
            laplacian_var=lv,
        )

    def align_all(self, frame: Frame,
                  detections: list[Detection]) -> list[FaceCrop]:
        """Align every detection in a frame. Order preserved."""
        return [self.align(frame, d) for d in detections]

    @property
    def out_size(self) -> int:
        return self._out_size

    @property
    def blur_threshold(self) -> float:
        return self._blur_threshold

    # ------------------------------------------------------------------
    # Internal helpers

    def _warp_affine(
        self, image: np.ndarray, landmarks: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """
        Estimate similarity transform: canonical template → detected landmarks,
        then warp the image so the face lands on the canonical grid.

        Same convention as InsightFace `norm_crop` (the preprocessing ArcFace
        was trained with): M is the least-squares similarity landmarks →
        template, and cv2.warpAffine applies it forward (image → crop).
        Note: the least-squares fit is not symmetric, so estimating
        template → landmarks and warping with WARP_INVERSE_MAP gives a
        slightly different crop (up to ~3 px at the corners).
        Fix 2026-11-26: previously M was template → landmarks without
        WARP_INVERSE_MAP, so the crop sampled the wrong region (black).
        """
        try:
            # skimage>=0.26: from_estimate replaces the deprecated estimate()
            tform = trans.SimilarityTransform.from_estimate(landmarks, self._dst)
        except AttributeError:
            # skimage<0.26 fallback
            tform = trans.SimilarityTransform()
            if not tform.estimate(landmarks, self._dst):
                return self._bbox_crop_from_landmarks(image, landmarks)
        if tform is None or not np.all(np.isfinite(tform.params)):
            return self._bbox_crop_from_landmarks(image, landmarks)

        M = tform.params[:2]   # (2, 3) affine matrix, image → crop
        s = self._out_size
        crop = cv2.warpAffine(
            image, M, (s, s),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return crop, True

    def _bbox_crop(
        self, image: np.ndarray, bbox: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """Plain bbox crop + resize — fallback when landmarks unavailable."""
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return np.zeros((self._out_size, self._out_size, 3), dtype=np.uint8), False
        crop = image[y1:y2, x1:x2]
        s = self._out_size
        crop = cv2.resize(crop, (s, s), interpolation=cv2.INTER_LINEAR)
        return crop, False

    def _bbox_crop_from_landmarks(
        self, image: np.ndarray, landmarks: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """Derive a rough bbox from landmarks when transform estimation fails."""
        x1, y1 = landmarks.min(axis=0).astype(int)
        x2, y2 = landmarks.max(axis=0).astype(int)
        pad = max(10, (x2 - x1) // 4)
        fake_bbox = np.array([x1 - pad, y1 - pad, x2 + pad, y2 + pad], dtype=np.float32)
        return self._bbox_crop(image, fake_bbox)

    @staticmethod
    def _laplacian_var(crop: np.ndarray) -> float:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

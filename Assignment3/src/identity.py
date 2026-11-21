"""
Module 5 — Identity Recognition
ArcFace embeddings (InsightFace buffalo_sc) + small gallery (<20 identities).

Pipeline:
  FaceCrop (112×112) → ArcFaceEmbedder → Embedding (512-d L2-norm)
                                        → IdentityGallery.identify()
                                        → (name, cosine_similarity)

Gallery persistence: <path>.npz (vectors) + <path>.json (metadata/threshold).
Deletion: gallery.remove(name) or gallery.clear(); save() overwrites files.

Usage
-----
    from src.identity import ArcFaceEmbedder, IdentityGallery

    embedder = ArcFaceEmbedder()
    gallery  = IdentityGallery(threshold=0.4)

    # enrol
    embs = embedder.embed_all(crops)
    gallery.enrol("Alice", embs)
    gallery.save("gallery/gallery")

    # identify
    emb = embedder.embed(crop)
    name, sim = gallery.identify(emb)   # ("Alice", 0.72) or ("Unknown", 0.31)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .data_types import Embedding, FaceCrop


# ---------------------------------------------------------------------------
# ArcFace embedder
# ---------------------------------------------------------------------------

class ArcFaceEmbedder:
    """
    Wraps InsightFace buffalo_sc recognition model.
    Downloads model weights on first use (~100 MB to ~/.insightface/).

    Parameters
    ----------
    gpu : bool
        Use CUDA if available; falls back to CPU automatically.
    """

    def __init__(self, gpu: bool = False):
        providers = (
            ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if gpu else ['CPUExecutionProvider']
        )
        from insightface.app import FaceAnalysis  # lazy import — heavy
        # allowed_modules cannot exclude 'detection': FaceAnalysis asserts it exists.
        # Load full buffalo_sc pack; we only use the recognition model.
        app = FaceAnalysis(name='buffalo_sc', providers=providers)
        app.prepare(ctx_id=0 if gpu else -1, det_size=(640, 640))
        # find the recognition model — key varies by version
        self._rec = next(
            (m for m in app.models.values() if hasattr(m, 'get_feat')),
            None,
        )
        if self._rec is None:
            raise RuntimeError(
                "ArcFace recognition model not found in buffalo_sc pack. "
                "Try: pip install insightface --upgrade"
            )

    def embed(self, crop: FaceCrop) -> Embedding:
        """Extract L2-normalised 512-d embedding from one FaceCrop."""
        img = crop.image
        if img.shape[:2] != (112, 112):
            img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_LINEAR)
        feat = self._rec.get_feat(img)          # (1, 512) or (512,)
        vec = np.asarray(feat, dtype=np.float32).ravel()
        norm = np.linalg.norm(vec)
        if norm > 1e-6:
            vec = vec / norm
        return Embedding(vector=vec, face_crop=crop)

    def embed_all(self, crops: list[FaceCrop]) -> list[Embedding]:
        return [self.embed(c) for c in crops]


# ---------------------------------------------------------------------------
# Identity gallery
# ---------------------------------------------------------------------------

class IdentityGallery:
    """
    Small-gallery (<20 identities) cosine-similarity identity store.

    Each identity is represented by a single mean template: the average of all
    enrolment embeddings, re-normalised to unit length.

    Identification: dot-product of L2-normalised query vs templates equals
    cosine similarity.  Returns "Unknown" when best similarity < threshold.

    Parameters
    ----------
    threshold : float
        Cosine similarity cutoff.  Below this → "Unknown".
        Calibrate on a held-out validation set (not on test results).
        Typical range: 0.3–0.5 for in-the-wild conditions.
    """

    _MAX_IDENTITIES = 20

    def __init__(self, threshold: float = 0.4):
        self._threshold = float(threshold)
        self._names: list[str] = []
        self._templates: np.ndarray = np.empty((0, 512), dtype=np.float32)
        self._enrol_counts: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Properties

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        self._threshold = float(value)

    @property
    def identities(self) -> list[str]:
        return list(self._names)

    @property
    def size(self) -> int:
        return len(self._names)

    # ------------------------------------------------------------------
    # Enrolment

    def enrol(self, name: str, embeddings: list[Embedding]) -> None:
        """
        Add or update an identity.  If the name already exists, the template is
        recomputed from the new embeddings only (not merged with old ones).
        Call enrol() again with more images to update/refine.
        """
        if not embeddings:
            raise ValueError("Need at least one embedding to enrol.")
        if self.size >= self._MAX_IDENTITIES and name not in self._names:
            raise RuntimeError(
                f"Gallery full: max {self._MAX_IDENTITIES} identities."
            )
        vecs = np.stack([e.vector for e in embeddings], axis=0)  # (K, 512)
        template = vecs.mean(axis=0)
        norm = np.linalg.norm(template)
        if norm > 1e-6:
            template = template / norm

        if name in self._names:
            idx = self._names.index(name)
            self._templates[idx] = template
            self._enrol_counts[name] = self._enrol_counts.get(name, 0) + len(embeddings)
        else:
            self._names.append(name)
            self._templates = np.vstack([self._templates, template[np.newaxis]])
            self._enrol_counts[name] = len(embeddings)

    def remove(self, name: str) -> bool:
        """Remove an identity. Returns True if it existed."""
        if name not in self._names:
            return False
        idx = self._names.index(name)
        self._names.pop(idx)
        self._templates = np.delete(self._templates, idx, axis=0)
        self._enrol_counts.pop(name, None)
        return True

    def clear(self) -> None:
        """Remove all identities."""
        self._names.clear()
        self._templates = np.empty((0, 512), dtype=np.float32)
        self._enrol_counts.clear()

    # ------------------------------------------------------------------
    # Identification

    def identify(self, embedding: Embedding) -> tuple[str, float]:
        """
        Match one embedding against gallery templates.

        Returns
        -------
        (name, similarity)   if best cosine similarity ≥ threshold
        ("Unknown", sim)     otherwise
        """
        if self.size == 0:
            return "Unknown", 0.0
        # dot product of unit vectors = cosine similarity
        sims = self._templates @ embedding.vector   # (N,)
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim >= self._threshold:
            return self._names[best_idx], best_sim
        return "Unknown", best_sim

    def identify_all(
        self, embeddings: list[Embedding]
    ) -> list[tuple[str, float]]:
        return [self.identify(e) for e in embeddings]

    # ------------------------------------------------------------------
    # Persistence (deletion mechanism required by §13)

    def save(self, path: str | Path) -> None:
        """
        Save gallery to <path>.npz + <path>.json.
        Overwrite any existing files — no raw images, vectors only.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path.with_suffix('.npz'),
            templates=self._templates,
            names=np.array(self._names, dtype=object),
        )
        meta = {
            'threshold': self._threshold,
            'enrol_counts': self._enrol_counts,
        }
        path.with_suffix('.json').write_text(
            json.dumps(meta, indent=2), encoding='utf-8'
        )

    def load(self, path: str | Path) -> None:
        """Load gallery from <path>.npz + <path>.json. Replaces current state."""
        path = Path(path)
        npz_path = path.with_suffix('.npz')
        if not npz_path.exists():
            raise FileNotFoundError(f"Gallery not found: {npz_path}")
        data = np.load(npz_path, allow_pickle=True)
        self._templates = data['templates'].astype(np.float32)
        self._names = [str(n) for n in data['names']]
        json_path = path.with_suffix('.json')
        if json_path.exists():
            meta = json.loads(json_path.read_text(encoding='utf-8'))
            self._threshold = float(meta.get('threshold', self._threshold))
            self._enrol_counts = meta.get('enrol_counts', {})

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"IdentityGallery(size={self.size}, threshold={self._threshold:.2f}, "
            f"identities={self._names})"
        )

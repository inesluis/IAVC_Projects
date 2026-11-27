# Module 5 — Identity Recognition
# ArcFace embeddings (InsightFace buffalo_sc) + small gallery (<20 identities).
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .data_types import Embedding, FaceCrop


# ---------------------------------------------------------------------------
# ArcFace embedder
# ---------------------------------------------------------------------------

# Wraps InsightFace buffalo_sc recognition model.
# Downloads model weights on first use (~100 MB to ~/.insightface/).
class ArcFaceEmbedder:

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

    # Extract L2-normalised 512-d embedding from one FaceCrop.
    def embed(self, crop: FaceCrop) -> Embedding:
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

# Small-gallery (<20 identities) cosine-similarity identity store.
class IdentityGallery:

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

    # Add or update an identity.  If the name already exists, the template is
    # recomputed from the new embeddings only (not merged with old ones).
    # Call enrol() again with more images to update/refine.
    def enrol(self, name: str, embeddings: list[Embedding]) -> None:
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

    # Remove an identity. Returns True if it existed.
    def remove(self, name: str) -> bool:
        if name not in self._names:
            return False
        idx = self._names.index(name)
        self._names.pop(idx)
        self._templates = np.delete(self._templates, idx, axis=0)
        self._enrol_counts.pop(name, None)
        return True

    # Remove all identities.
    def clear(self) -> None:
        self._names.clear()
        self._templates = np.empty((0, 512), dtype=np.float32)
        self._enrol_counts.clear()

    # ------------------------------------------------------------------
    # Identification

    # Match one embedding against gallery templates.
    def identify(self, embedding: Embedding) -> tuple[str, float]:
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

    # Save gallery to <path>.npz + <path>.json.
    # Overwrite any existing files — no raw images, vectors only.
    def save(self, path: str | Path) -> None:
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

    # Load gallery from <path>.npz + <path>.json. Replaces current state.
    def load(self, path: str | Path) -> None:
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

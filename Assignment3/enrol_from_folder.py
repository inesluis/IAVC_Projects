# enrol_from_folder.py — Build gallery from data/identity_eval/*/enrol/ photos.
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _load_image(path: Path) -> np.ndarray | None:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/identity_eval",
                   help="Root folder with one sub-folder per person.")
    p.add_argument("--gallery", default="gallery/gallery",
                   help="Gallery save path prefix (default: gallery/gallery).")
    p.add_argument("--cpu", action="store_true", help="Force CPU for SCRFD/ArcFace.")
    p.add_argument("--conf", type=float, default=0.3,
                   help="Detection confidence threshold (lower = more lenient).")
    args = p.parse_args()

    data_root = Path(args.data)
    if not data_root.exists():
        raise SystemExit(f"Data folder not found: {data_root}")

    from src import build_detector, FaceAligner
    from src.identity import ArcFaceEmbedder, IdentityGallery

    detector = build_detector("scrfd", conf_threshold=args.conf, gpu=not args.cpu)
    aligner  = FaceAligner(out_size=112)
    embedder = ArcFaceEmbedder(gpu=not args.cpu)
    gallery  = IdentityGallery()

    persons = sorted(d for d in data_root.iterdir() if d.is_dir())
    if not persons:
        raise SystemExit(f"No person folders found in {data_root}")

    for person_dir in persons:
        name = person_dir.name
        enrol_dir = person_dir / "enrol"
        if not enrol_dir.exists():
            print(f"  [{name}] no enrol/ folder — skipping")
            continue

        images = sorted(f for f in enrol_dir.iterdir()
                        if f.suffix.lower() in _IMG_EXTS)
        if not images:
            print(f"  [{name}] enrol/ is empty — skipping")
            continue

        crops_all = []
        for img_path in images:
            img = _load_image(img_path)
            if img is None:
                continue
            from src.data_types import Frame
            frame = Frame(image=img, timestamp=0.0, frame_idx=0, fps=0.0)
            detections = detector.detect(frame)
            if not detections:
                print(f"    no face in {img_path.name}")
                continue
            # take highest-confidence detection
            det = max(detections, key=lambda d: d.confidence)
            crops = aligner.align_all(frame, [det])
            crops_all.extend(crops)

        if not crops_all:
            print(f"  [{name}] no faces detected — skipping")
            continue

        embeddings = embedder.embed_all(crops_all)
        gallery.enrol(name, embeddings)
        print(f"  [{name}] enrolled with {len(embeddings)} image(s)")

    Path(args.gallery).parent.mkdir(parents=True, exist_ok=True)
    gallery.save(args.gallery)
    print(f"\nGallery saved: {args.gallery}.npz  |  {gallery}")


if __name__ == "__main__":
    main()

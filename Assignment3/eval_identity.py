"""
eval_identity.py — Identity recognition evaluation
Evaluates Rank-1, FAR, FRR and threshold sensitivity on a small gallery.

REQUIRES (physical setup):
  - For each person: enrolment images (used to build gallery templates)
                   + test images (separate, NOT used in enrolment)
  - Minimum: 2 people, 3+ enrolment images + 3+ test images each
  - Recommended: 3-5 people, 5-10 images each, varied pose/light/expression

Folder structure expected:
  data/identity_eval/
    Alice/
      enrol/   ← photos used to build the gallery template
        001.jpg
        002.jpg
        ...
      test/    ← photos used only for evaluation (never seen during enrol)
        001.jpg
        ...
    Bob/
      enrol/
      test/

Usage
-----
    python eval_identity.py                        # uses data/identity_eval/
    python eval_identity.py --data path/to/folder
    python eval_identity.py --threshold 0.35 0.40 0.45  # sweep thresholds
    python eval_identity.py --plot results/identity_eval.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


_DEFAULT_DATA = Path(__file__).parent / "data" / "identity_eval"
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_image(path: Path) -> np.ndarray | None:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return img


def _crops_from_folder(folder: Path, aligner, detector) -> list:
    """Detect + align all images in folder. Returns list[FaceCrop]."""
    from src.data_types import Frame
    crops = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in _IMG_EXTS:
            continue
        img = _load_image(p)
        if img is None:
            continue
        frame = Frame(image=img, timestamp=0.0, frame_idx=0, fps=0.0)
        dets = detector.detect(frame)
        if not dets:
            print(f"  [warn] no face detected in {p.name}")
            continue
        # take highest-confidence detection
        det = max(dets, key=lambda d: d.confidence)
        crop = aligner.align(frame, det)
        crops.append(crop)
    return crops


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_threshold(
    gallery,
    embedder,
    test_embeddings: dict[str, list],  # name → list[Embedding]
    threshold: float,
) -> dict:
    """
    Returns dict with tp, fp, fn, tn, rank1, far, frr for given threshold.
    """
    gallery.threshold = threshold
    tp = fp = fn = tn = 0
    rank1_correct = rank1_total = 0

    for true_name, embs in test_embeddings.items():
        for emb in embs:
            pred_name, sim = gallery.identify(emb)
            rank1_total += 1

            if true_name in gallery.identities:
                # enrolled person — should be recognised
                if pred_name == true_name:
                    tp += 1
                    rank1_correct += 1
                elif pred_name == "Unknown":
                    fn += 1   # false rejection
                else:
                    fp += 1   # wrong person matched
            else:
                # unenrolled person — should be "Unknown"
                if pred_name == "Unknown":
                    tn += 1
                else:
                    fp += 1   # false acceptance

    total_enrolled_tests   = sum(len(v) for k, v in test_embeddings.items()
                                 if k in gallery.identities)
    total_unenrolled_tests = sum(len(v) for k, v in test_embeddings.items()
                                 if k not in gallery.identities)

    far = fp / total_unenrolled_tests if total_unenrolled_tests > 0 else 0.0
    frr = fn / total_enrolled_tests   if total_enrolled_tests   > 0 else 0.0
    rank1 = rank1_correct / rank1_total if rank1_total > 0 else 0.0

    return {
        "threshold": threshold,
        "rank1":     round(rank1, 4),
        "far":       round(far, 4),
        "frr":       round(frr, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_enrolled_tests":   total_enrolled_tests,
        "n_unenrolled_tests": total_unenrolled_tests,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Identity recognition evaluation")
    p.add_argument("--data", default=str(_DEFAULT_DATA),
                   help="Root folder with per-person enrol/ and test/ subfolders")
    p.add_argument("--gallery", default="gallery/gallery",
                   help="Gallery save path prefix (default: gallery/gallery)")
    p.add_argument("--threshold", type=float, nargs="+", default=[0.30, 0.35, 0.40, 0.45, 0.50],
                   help="Threshold(s) to evaluate (default: 0.30 0.35 0.40 0.45 0.50)")
    p.add_argument("--det-size", type=int, default=640)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--plot", default=None,
                   help="Save FAR/FRR vs threshold plot (e.g. results/identity_eval.png)")
    return p.parse_args()


def main() -> None:
    args = _parse()
    data_root = Path(args.data)

    if not data_root.exists():
        print(f"Data folder not found: {data_root}")
        print("\nCreate this structure:")
        print("  data/identity_eval/")
        print("    YourName/enrol/*.jpg   <- photos for gallery")
        print("    YourName/test/*.jpg    <- separate test photos")
        print("    OtherPerson/enrol/...")
        print("    OtherPerson/test/...")
        print("\nThen re-run this script.")
        return

    from src import build_detector, FaceAligner
    from src.identity import ArcFaceEmbedder, IdentityGallery

    print("Loading models...")
    detector = build_detector("scrfd", det_size=(args.det_size, args.det_size),
                              gpu=not args.cpu, conf_threshold=0.3)
    aligner  = FaceAligner(out_size=112)
    embedder = ArcFaceEmbedder(gpu=not args.cpu)
    gallery  = IdentityGallery()

    people = sorted([p for p in data_root.iterdir() if p.is_dir()])
    if not people:
        print(f"No person folders found in {data_root}")
        return

    print(f"\nFound {len(people)} people: {[p.name for p in people]}")

    # Build gallery from enrol/
    print("\n--- Enrolment ---")
    for person_dir in people:
        enrol_dir = person_dir / "enrol"
        if not enrol_dir.exists():
            print(f"  {person_dir.name}: no enrol/ folder, skipping")
            continue
        crops = _crops_from_folder(enrol_dir, aligner, detector)
        if not crops:
            print(f"  {person_dir.name}: no faces detected in enrol/")
            continue
        embs = embedder.embed_all(crops)
        gallery.enrol(person_dir.name, embs)
        print(f"  {person_dir.name}: {len(embs)} enrolment image(s)")

    gallery.save(args.gallery)
    print(f"\nGallery: {gallery}")

    # Collect test embeddings
    print("\n--- Test set ---")
    test_embeddings: dict[str, list] = {}
    for person_dir in people:
        test_dir = person_dir / "test"
        if not test_dir.exists():
            print(f"  {person_dir.name}: no test/ folder")
            continue
        crops = _crops_from_folder(test_dir, aligner, detector)
        if not crops:
            print(f"  {person_dir.name}: no faces detected in test/")
            continue
        test_embeddings[person_dir.name] = embedder.embed_all(crops)
        print(f"  {person_dir.name}: {len(crops)} test image(s)")

    if not test_embeddings:
        print("No test embeddings — cannot evaluate.")
        return

    # Sweep thresholds
    print("\n--- Threshold sweep ---")
    print(f"  {'Threshold':>10}  {'Rank-1':>7}  {'FAR':>7}  {'FRR':>7}  {'TP':>5}  {'FP':>5}  {'FN':>5}")
    print(f"  {'-'*55}")
    results = []
    for thr in sorted(args.threshold):
        r = evaluate_threshold(gallery, embedder, test_embeddings, thr)
        results.append(r)
        print(f"  {thr:>10.2f}  {r['rank1']:>7.3f}  {r['far']:>7.3f}  "
              f"{r['frr']:>7.3f}  {r['tp']:>5}  {r['fp']:>5}  {r['fn']:>5}")

    # Save results
    import json
    out_path = Path("results/identity_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved: {out_path}")

    # Plot
    if args.plot:
        try:
            import matplotlib.pyplot as plt
            thrs  = [r["threshold"] for r in results]
            fars  = [r["far"]       for r in results]
            frrs  = [r["frr"]       for r in results]
            r1s   = [r["rank1"]     for r in results]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(thrs, fars,  "o-", label="FAR (false accept)", color="tab:red")
            ax.plot(thrs, frrs,  "s-", label="FRR (false reject)", color="tab:blue")
            ax.plot(thrs, r1s,   "^-", label="Rank-1",             color="tab:green")
            ax.set_xlabel("Cosine similarity threshold")
            ax.set_ylabel("Rate")
            ax.set_title("Identity evaluation — FAR / FRR / Rank-1 vs threshold")
            ax.legend(); ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 1)
            plt.tight_layout()
            Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(args.plot, dpi=150)
            print(f"Plot saved: {args.plot}")
        except ImportError:
            print("matplotlib not installed — skipping plot")


if __name__ == "__main__":
    main()

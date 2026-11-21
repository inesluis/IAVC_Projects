"""
eval_detection.py — WIDER FACE validation evaluation
Evaluates SCRFD (and optionally MediaPipe) on WIDER FACE val split.

Metrics: Precision / Recall / AP  (IoU ≥ 0.5, VOC 11-point interpolation)
Subsets: All | Small (h<32) | Medium (32≤h<96) | Large (h≥96)
         Occluded (occlusion>0) | Atypical pose | Clear (blur=0)

Usage
-----
    # Quick test (100 images)
    python eval_detection.py --max-images 100

    # Full val set, SCRFD
    python eval_detection.py

    # Compare SCRFD vs MediaPipe (slow)
    python eval_detection.py --detector both

    # Different det window size
    python eval_detection.py --det-size 320

    # Save PR curve plot
    python eval_detection.py --plot pr_curve.png
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Data root (adjust if structure differs)
# ---------------------------------------------------------------------------
_DATA_ROOT = Path(__file__).parent / "data" / "wider_face"
_ANN_FILE  = _DATA_ROOT / "wider_face_split" / "wider_face_val_bbx_gt.txt"
_IMG_ROOT  = _DATA_ROOT / "WIDER_val" / "images"


# ---------------------------------------------------------------------------
# Annotation parser
# ---------------------------------------------------------------------------

class FaceAnnotation(NamedTuple):
    x1: float; y1: float; x2: float; y2: float
    blur: int; expression: int; illumination: int
    invalid: int; occlusion: int; pose: int

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


def parse_annotations(ann_file: Path) -> dict[str, list[FaceAnnotation]]:
    """
    Returns {relative_img_path: [FaceAnnotation, ...]}
    Boxes with w=0 or h=0 (degenerate) are skipped.
    """
    annotations: dict[str, list[FaceAnnotation]] = {}
    with open(ann_file, encoding='utf-8') as f:
        lines = [l.rstrip() for l in f]
    i = 0
    while i < len(lines):
        rel_path = lines[i].strip()
        i += 1
        n_faces = int(lines[i])
        i += 1
        faces = []
        for _ in range(max(n_faces, 1)):  # always at least 1 line after count
            if i >= len(lines):
                break
            parts = lines[i].split()
            i += 1
            if len(parts) < 4:
                continue
            x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            if w <= 0 or h <= 0:
                continue
            flags = [int(p) for p in parts[4:10]] if len(parts) >= 10 else [0]*6
            faces.append(FaceAnnotation(
                x1=x, y1=y, x2=x+w, y2=y+h,
                blur=flags[0], expression=flags[1], illumination=flags[2],
                invalid=flags[3], occlusion=flags[4], pose=flags[5],
            ))
        if n_faces > 0:  # skip images where n_faces==0 (placeholder line already consumed)
            annotations[rel_path] = faces
    return annotations


# ---------------------------------------------------------------------------
# IoU
# ---------------------------------------------------------------------------

def iou(box: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """
    box : (4,)   [x1,y1,x2,y2]
    gts : (N,4)
    returns (N,) IoU values
    """
    ix1 = np.maximum(box[0], gts[:, 0])
    iy1 = np.maximum(box[1], gts[:, 1])
    ix2 = np.minimum(box[2], gts[:, 2])
    iy2 = np.minimum(box[3], gts[:, 3])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_box = (box[2]-box[0]) * (box[3]-box[1])
    area_gts = (gts[:, 2]-gts[:, 0]) * (gts[:, 3]-gts[:, 1])
    union = area_box + area_gts - inter
    return np.where(union > 0, inter / union, 0.0)


# ---------------------------------------------------------------------------
# AP computation (VOC 11-point interpolation)
# ---------------------------------------------------------------------------

def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """11-point interpolated AP (VOC 2007 style)."""
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 11):
        p = precisions[recalls >= t]
        ap += (p.max() if p.size > 0 else 0.0)
    return ap / 11.0


# ---------------------------------------------------------------------------
# Subset definitions
# ---------------------------------------------------------------------------

def _subset_mask(faces: list[FaceAnnotation], subset: str) -> list[bool]:
    """True = this annotation counts for the subset evaluation."""
    if subset == "all":
        return [not f.invalid for f in faces]
    if subset == "small":
        return [not f.invalid and f.h < 32 for f in faces]
    if subset == "medium":
        return [not f.invalid and 32 <= f.h < 96 for f in faces]
    if subset == "large":
        return [not f.invalid and f.h >= 96 for f in faces]
    if subset == "occluded":
        return [not f.invalid and f.occlusion > 0 for f in faces]
    if subset == "clear":
        return [not f.invalid and f.blur == 0 for f in faces]
    if subset == "pose":
        return [not f.invalid and f.pose == 1 for f in faces]
    return [not f.invalid for f in faces]


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def evaluate(
    annotations: dict[str, list[FaceAnnotation]],
    img_root: Path,
    detector_name: str,
    det_kwargs: dict,
    subset: str = "all",
    iou_threshold: float = 0.5,
    max_images: int | None = None,
) -> dict:
    """
    Returns dict with keys: ap, precision_curve, recall_curve, timing_ms, n_images, n_gt, n_det
    """
    from src import build_detector
    from src.data_types import Frame

    detector = build_detector(detector_name, **det_kwargs)

    # Collect: (score, tp_flag) across all images, plus total GT count
    all_scores: list[float] = []
    all_tp: list[int] = []       # 1=TP, 0=FP
    n_gt_total = 0
    n_images = 0
    timing_ms: list[float] = []

    items = list(annotations.items())
    if max_images:
        items = items[:max_images]

    for idx, (rel_path, face_anns) in enumerate(items):
        img_path = img_root / rel_path
        if not img_path.exists():
            continue

        # cv2.imread fails on paths with non-ASCII chars on Windows
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue

        # Build Frame for detector
        frame = Frame(image=img, timestamp=0.0, frame_idx=idx, fps=0.0)

        t0 = time.perf_counter()
        detections = detector.detect(frame)
        timing_ms.append((time.perf_counter() - t0) * 1000)

        # Filter GT by subset
        mask = _subset_mask(face_anns, subset)
        valid_gts = [f for f, m in zip(face_anns, mask) if m]
        n_gt_total += len(valid_gts)

        if not valid_gts:
            # All detections on this image are FP for this subset
            for det in detections:
                all_scores.append(det.confidence)
                all_tp.append(0)
            n_images += 1
            continue

        gt_boxes = np.array([[f.x1, f.y1, f.x2, f.y2] for f in valid_gts])
        matched_gt = [False] * len(valid_gts)

        # Sort detections by confidence for per-image greedy matching
        sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
        for det in sorted_dets:
            ious = iou(det.bbox, gt_boxes)
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_threshold and not matched_gt[best_j]:
                matched_gt[best_j] = True
                all_scores.append(det.confidence)
                all_tp.append(1)
            else:
                all_scores.append(det.confidence)
                all_tp.append(0)

        n_images += 1
        if (idx + 1) % 100 == 0 or (idx + 1) == len(items):
            print(f"  [{detector_name}/{subset}] {idx+1}/{len(items)} images  "
                  f"avg {np.mean(timing_ms):.1f}ms/img", end="\r")

    print()  # newline after progress

    if not all_scores or n_gt_total == 0:
        return {"ap": 0.0, "precision_curve": np.array([]), "recall_curve": np.array([]),
                "timing_ms": timing_ms, "n_images": n_images, "n_gt": n_gt_total, "n_det": 0}

    # Sort by score descending
    order = np.argsort(-np.array(all_scores))
    tp_sorted = np.array(all_tp)[order]

    cum_tp = np.cumsum(tp_sorted)
    cum_fp = np.cumsum(1 - tp_sorted)
    precisions = cum_tp / (cum_tp + cum_fp)
    recalls    = cum_tp / n_gt_total

    ap = compute_ap(recalls, precisions)

    return {
        "ap": ap,
        "precision_curve": precisions,
        "recall_curve": recalls,
        "timing_ms": timing_ms,
        "n_images": n_images,
        "n_gt": n_gt_total,
        "n_det": len(all_scores),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(name: str, results: dict[str, dict]) -> None:
    print(f"\n{'='*55}")
    print(f"  Detector: {name}")
    print(f"{'='*55}")
    print(f"  {'Subset':<12}  {'AP':>6}  {'GT':>7}  {'Det':>7}  {'ms/img':>7}")
    print(f"  {'-'*48}")
    for subset, r in results.items():
        t = r['timing_ms']
        avg_ms = np.mean(t) if t else 0
        print(f"  {subset:<12}  {r['ap']:>6.3f}  {r['n_gt']:>7d}  "
              f"{r['n_det']:>7d}  {avg_ms:>7.1f}")
    print(f"{'='*55}")

    # Overall timing from "all" subset
    t = results.get("all", {}).get("timing_ms", [])
    if t:
        print(f"\n  Timing ({name}):  "
              f"mean={np.mean(t):.1f}ms  "
              f"p50={np.percentile(t,50):.1f}ms  "
              f"p95={np.percentile(t,95):.1f}ms  "
              f"fps~{1000/np.mean(t):.1f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WIDER FACE val evaluation")
    p.add_argument("--data", default=str(_DATA_ROOT),
                   help="Path to wider_face root (contains WIDER_val/ and wider_face_split/)")
    p.add_argument("--detector", default="scrfd", choices=["scrfd", "mediapipe", "both"])
    p.add_argument("--det-size", type=int, default=640,
                   help="SCRFD detection input size (default 640)")
    p.add_argument("--conf", type=float, default=0.3,
                   help="Detection confidence threshold (lower=higher recall, default 0.3)")
    p.add_argument("--iou-thr", type=float, default=0.5,
                   help="IoU threshold for TP matching (default 0.5)")
    p.add_argument("--max-images", type=int, default=None,
                   help="Limit number of images (default: all 3226)")
    p.add_argument("--subsets", nargs="+",
                   default=["all", "small", "medium", "large", "occluded", "pose"],
                   help="Subsets to evaluate")
    p.add_argument("--plot", default=None,
                   help="Save PR curve plot to this path (e.g. pr_curve.png)")
    p.add_argument("--save-data", default=None,
                   help="Save raw PR curve data to JSON (e.g. results/pr_data.json)")
    p.add_argument("--from-data", default=None,
                   help="Skip evaluation — load JSON saved by --save-data and plot only")
    p.add_argument("--xlim", type=float, nargs=2, default=None, metavar=("XMIN", "XMAX"),
                   help="X-axis (recall) limits for plot, e.g. --xlim 0 0.6")
    p.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("YMIN", "YMAX"),
                   help="Y-axis (precision) limits for plot, e.g. --ylim 0.6 1")
    p.add_argument("--cpu", action="store_true", help="Force CPU for SCRFD")
    return p.parse_args()


def _make_plot(all_results: dict, args: argparse.Namespace) -> None:
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = {"scrfd": "tab:blue", "mediapipe": "tab:orange"}
        for det_name, results in all_results.items():
            r = results.get("all", {})
            if r.get("recall_curve") is not None and len(r["recall_curve"]) > 0:
                ax.plot(r["recall_curve"], r["precision_curve"],
                        label=f"{det_name.upper()} AP={r['ap']:.3f}",
                        color=colors.get(det_name, "tab:green"), linewidth=2)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("WIDER FACE Val — Precision/Recall (all faces, IoU≥0.5)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(*(args.xlim or (0, 1)))
        ax.set_ylim(*(args.ylim or (0, 1)))
        plt.tight_layout()
        plt.savefig(args.plot, dpi=150)
        print(f"\nPR curve saved: {args.plot}")
    except ImportError:
        print("matplotlib not installed — skipping plot")


def main() -> None:
    args = _parse()

    # --from-data: skip evaluation, just plot from saved JSON
    if args.from_data:
        import json as _json
        all_results = _json.loads(Path(args.from_data).read_text(encoding="utf-8"))
        if args.plot:
            _make_plot(all_results, args)
        else:
            print("--from-data requires --plot to do anything useful.")
        return

    data_root = Path(args.data)
    ann_file  = data_root / "wider_face_split" / "wider_face_val_bbx_gt.txt"
    img_root  = data_root / "WIDER_val" / "images"

    if not ann_file.exists():
        raise FileNotFoundError(f"Annotations not found: {ann_file}")
    if not img_root.exists():
        raise FileNotFoundError(f"Images not found: {img_root}")

    print(f"Parsing annotations: {ann_file}")
    annotations = parse_annotations(ann_file)
    total = len(annotations)
    limit = args.max_images or total
    print(f"Images: {total} total, evaluating {min(limit, total)}")

    detectors_to_run = (
        ["scrfd", "mediapipe"] if args.detector == "both" else [args.detector]
    )

    all_results: dict[str, dict[str, dict]] = {}

    for det_name in detectors_to_run:
        print(f"\nRunning {det_name.upper()} (conf>={args.conf})...")
        det_kwargs: dict = {"conf_threshold": args.conf}
        if det_name == "scrfd":
            det_kwargs["det_size"] = (args.det_size, args.det_size)
            det_kwargs["gpu"] = not args.cpu
        else:
            det_kwargs["model_selection"] = 0 if args.det_size <= 320 else 1

        results: dict[str, dict] = {}
        for subset in args.subsets:
            results[subset] = evaluate(
                annotations, img_root, det_name, det_kwargs,
                subset=subset, iou_threshold=args.iou_thr,
                max_images=args.max_images,
            )
        all_results[det_name] = results
        print_report(det_name, results)

    # Optional: save raw PR data for later re-plotting
    if args.save_data:
        import json as _json
        save_path = Path(args.save_data)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        # Convert numpy arrays to lists for JSON serialisation
        serialisable = {}
        for det_name, results in all_results.items():
            serialisable[det_name] = {}
            for subset, r in results.items():
                entry = {k: (v.tolist() if hasattr(v, "tolist") else v)
                         for k, v in r.items()}
                serialisable[det_name][subset] = entry
        save_path.write_text(_json.dumps(serialisable, indent=2), encoding="utf-8")
        print(f"PR data saved: {save_path}")

    # Optional PR curve plot
    if args.plot:
        _make_plot(all_results, args)


if __name__ == "__main__":
    main()

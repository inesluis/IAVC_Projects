"""Detection quality against the corrected ground truth, with rotated-box IoU.

Run from the project root:
    python src/eval_perception.py video_005 [more videos]

Evaluates detections (score >= --conf) and tracker output on the frames of configs/gt_clips.yaml.
Writes results/detection.csv
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml

IOUS = np.arange(0.5, 1.0, 0.05).round(2)


def iou_matrix(a, b):
    """Rotated IoU between rows of cx, cy, w, h, angle (radians)."""
    out = np.zeros((len(a), len(b)))
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            if np.hypot(p[0] - q[0], p[1] - q[1]) < (max(p[2:4]) + max(q[2:4])) / 1.4:
                _, poly = cv2.rotatedRectangleIntersection(*(((float(r[0]), float(r[1])), (float(r[2]), float(r[3])),
                                                              float(np.degrees(r[4]))) for r in (p, q)))
                if poly is not None:
                    inter = cv2.contourArea(cv2.convexHull(poly))
                    out[i, j] = inter / (p[2] * p[3] + q[2] * q[3] - inter)
    return out


def match(gt, pred, iou_thr, ious):
    """Greedy by score. pred rows: frame, 5 box values, score. Returns a true-positive flag per prediction."""
    tp = np.zeros(len(pred), bool)
    used = {f: np.zeros(m.shape[1], bool) for f, (_, m) in ious.items()}
    row_of = {k: (f, r) for f, (idx, _) in ious.items() for r, k in enumerate(idx)}
    for k in np.argsort(-pred[:, 6], kind="stable"):
        f, r = row_of[k]
        cand = np.where(used[f], 0, ious[f][1][r])
        if len(cand) and cand.max() >= iou_thr:
            used[f][cand.argmax()] = tp[k] = True
    return tp


def average_precision(tp, scores, n_gt):
    tp = tp[np.argsort(-scores, kind="stable")]
    hits = np.cumsum(tp)
    recall, precision = hits / n_gt, hits / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall, prepend=0) * precision))


def evaluate(gt, pred, conf):
    """gt rows: frame, 5 box values. pred rows: the same plus score."""
    ious = {}
    for f in np.unique(pred[:, 0]):
        idx = np.flatnonzero(pred[:, 0] == f)
        ious[f] = idx, iou_matrix(pred[idx, 1:6], gt[gt[:, 0] == f, 1:6])
    tps = [match(gt, pred, t, ious) for t in IOUS]
    aps = [average_precision(tp, pred[:, 6], len(gt)) for tp in tps]
    kept = pred[:, 6] >= conf
    tp = int(tps[0][kept].sum())  # greedy by score: weaker boxes never change stronger matches
    fp, fn = int(kept.sum()) - tp, len(gt) - tp
    return {"gt": len(gt), "TP": tp, "FP": fp, "FN": fn, "precision": tp / max(1, tp + fp), "recall": tp / len(gt),
            "AP50": aps[0], "AP50_95": float(np.mean(aps))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    clips = yaml.safe_load(Path("configs/gt_clips.yaml").read_text(encoding="utf-8"))
    results = []
    for name in args.videos:
        first, last = clips[name]["start"], clips[name]["start"] + clips[name]["frames"] - 1
        gt = np.loadtxt(f"gt/{name}/gt_obb.csv", delimiter=",", skiprows=1)[:, [0, 2, 3, 4, 5, 6]]
        for source, cols, conf in (("detections", [0, 1, 2, 3, 4, 5, 6], args.conf), ("tracks", [0, 2, 3, 4, 5, 6, 7], 0)):
            pred = np.loadtxt(f"outputs/{name}/{source}_obb.csv", delimiter=",", skiprows=1)[:, cols]
            pred = pred[(pred[:, 0] >= first) & (pred[:, 0] <= last)]
            r = {"video": name, "source": source, "conf": conf, **evaluate(gt, pred, conf)}
            results.append({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
            print(results[-1])
    with open("results/detection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, results[0])
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()

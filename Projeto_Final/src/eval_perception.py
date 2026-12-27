"""Detection and tracking quality against the corrected ground truth, with rotated-box IoU.

Run from the project root:
    python src/eval_perception.py video_005 [more videos]

Evaluates detections (score >= --conf) and tracker output on the frames of configs/gt_clips.yaml and train_clips.yaml.
Writes results/detection.csv and results/tracking.csv (TrackEval metrics, IoU >= 0.5 except HOTA, which averages 0.05-0.95)
"""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
import yaml
from trackeval.metrics import CLEAR, HOTA, Identity

IOUS = np.arange(0.5, 1.0, 0.05).round(2)

def iou_matrix(a, b):
    # Rotated IoU between rows of cx, cy, w, h, angle (radians) 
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
    # Greedy by score. pred rows: frame, 5 box values, score. Returns a true-positive flag per prediction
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
    # gt rows: frame, 5 box values. pred rows: the same plus score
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


def tracking_metrics(gt, pred):
    # gt and pred rows: frame, id, 5 box values 
    frames = np.unique(np.r_[gt[:, 0], pred[:, 0]])
    gt_ids, pred_ids = (np.unique(x[:, 1], return_inverse=True)[1] for x in (gt, pred))
    data = {"num_timesteps": len(frames), "num_gt_dets": len(gt), "num_tracker_dets": len(pred),
            "num_gt_ids": len(set(gt_ids)), "num_tracker_ids": len(set(pred_ids)),
            "gt_ids": [gt_ids[gt[:, 0] == f] for f in frames],
            "tracker_ids": [pred_ids[pred[:, 0] == f] for f in frames],
            "similarity_scores": [iou_matrix(pred[pred[:, 0] == f, 2:7], gt[gt[:, 0] == f, 2:7]).T for f in frames]}
    quiet = {"PRINT_CONFIG": False}
    hota, clear, ident = HOTA().eval_sequence(data), CLEAR(quiet).eval_sequence(data), Identity(quiet).eval_sequence(data)
    return {**{k: float(np.mean(hota[k])) for k in ("HOTA", "DetA", "AssA")},
            "MOTA": float(clear["MOTA"]), "IDF1": float(ident["IDF1"]),
            **{k: int(clear[k]) for k in ("IDSW", "Frag", "MT", "PT", "ML")},
            "gt_ids": data["num_gt_ids"], "pred_ids": data["num_tracker_ids"]}

def write_csv(path, rows):
    rows = [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    print(*rows, sep="\n")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="outputs", help="folder with the detections and tracks")
    ap.add_argument("--suffix", default="", help="added to the names of the result files")
    args = ap.parse_args()
    clips = {k: v for f in ("gt_clips", "train_clips")
             for k, v in yaml.safe_load(Path(f"configs/{f}.yaml").read_text(encoding="utf-8")).items()}
    detection, tracking = [], []
    for name in args.videos:
        first, last = clips[name]["start"], clips[name]["start"] + clips[name]["frames"] - 1
        outputs = Path(args.out) / Path(clips[name]["file"]).stem
        gt = np.loadtxt(f"gt/{name}/gt_obb.csv", delimiter=",", skiprows=1)
        for source, cols, conf in (("detections", [0, 1, 2, 3, 4, 5, 6], args.conf), ("tracks", [0, 2, 3, 4, 5, 6, 7], 0)):
            pred = np.loadtxt(outputs / f"{source}_obb.csv", delimiter=",", skiprows=1)[:, cols]
            pred = pred[(pred[:, 0] >= first) & (pred[:, 0] <= last)]
            detection.append({"video": name, "source": source, "conf": conf, **evaluate(gt[:, [0, 2, 3, 4, 5, 6]], pred, conf)})
        tracks = np.loadtxt(outputs / "tracks_obb.csv", delimiter=",", skiprows=1)[:, :7]
        tracks = tracks[(tracks[:, 0] >= first) & (tracks[:, 0] <= last)]
        tracking.append({"video": name, **tracking_metrics(gt, tracks)})
    write_csv(f"results/detection{args.suffix}.csv", detection)
    write_csv(f"results/tracking{args.suffix}.csv", tracking)

if __name__ == "__main__":
    main()

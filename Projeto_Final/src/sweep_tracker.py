"""Sensitivity study of the tracker settings against the ground-truth clips (cached detections, no GPU).

Run from the project root:
    python src/sweep_tracker.py
Writes results/tracker_sweep.csv
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

from eval_perception import tracking_metrics, write_csv
from track import run_tracker

# Starting point of the study (the settings before tuning), then what each run changes
BASE = {"track_high_thresh": 0.25, "track_low_thresh": 0.1, "new_track_thresh": 0.4, "match_thresh": 0.9,
        "fuse_score": True, "lost_seconds": 1.5, "box_scale": 1.6}
RUNS = [{}, *({"new_track_thresh": x} for x in (0.15, 0.25, 0.6)), *({"box_scale": x} for x in (1, 1.3, 2, 3)),
        *({"lost_seconds": x} for x in (0.5, 3)), {"match_thresh": 0.8}, {"track_low_thresh": 0.05},
        *({"track_high_thresh": 0.15, "new_track_thresh": x} for x in (0.15, 0.25, 0.4)),
        *({"track_low_thresh": 0.05, "box_scale": x} for x in (2, 3)),
        {"track_high_thresh": 0.15, "track_low_thresh": 0.05, "new_track_thresh": 0.25, "box_scale": 2},
        {"track_high_thresh": 0.15, "track_low_thresh": 0.05, "new_track_thresh": 0.15, "box_scale": 3}]
WARMUP = 300  # frames tracked before the clip, so vehicles already have an ID when it starts


def run(job):
    name, clip, change = job
    start, warmup = clip["start"], min(WARMUP, clip["start"] - 1)
    dets = np.loadtxt(f"outputs/{name}/detections_obb.csv", delimiter=",", skiprows=1)
    dets[:, 0] -= start - warmup - 1
    n = warmup + clip["frames"]
    dets = dets[(dets[:, 0] >= 1) & (dets[:, 0] <= n)]
    with open(f"outputs/{name}/detections.json") as f:
        fps = json.load(f)["fps"]
    tracks = np.array(run_tracker(dets, n, fps, {**BASE, **change}))[:, :7]
    tracks[:, 0] += start - warmup - 1
    gt = np.loadtxt(f"gt/{name}/gt_obb.csv", delimiter=",", skiprows=1)
    return {"video": name, **BASE, **change, **tracking_metrics(gt, tracks[tracks[:, 0] >= start])}


if __name__ == "__main__":
    with open("configs/gt_clips.yaml", encoding="utf-8") as f:
        clips = yaml.safe_load(f)
    with ProcessPoolExecutor(4) as pool:
        write_csv("results/tracker_sweep.csv", list(pool.map(run, [(v, c, r) for r in RUNS for v, c in clips.items()])))

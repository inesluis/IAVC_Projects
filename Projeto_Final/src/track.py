"""ByteTrack over the cached rotated detections. Run src/detect.py first.

Run from the project root:
    python src/track.py video_005 [more video names]

Writes to outputs/<video>/ (formats in docs/interfaces.md):
    tracks.txt      MOTChallenge, upright boxes
    tracks_obb.csv  the same rows as rotated boxes
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
from ultralytics.engine.results import OBB
from ultralytics.trackers.byte_tracker import BYTETracker

def run_tracker(dets, n_frames, fps, cfg, detection_boxes=False):
    """detection_boxes: return the matched detection's own box; the smoothed one lags behind very fast vehicles.
    dets: rows of frame, cx, cy, w, h, angle, score, class. Returns rows of frame, id, cx, cy, w, h, angle, score, class."""
    params = dict(cfg)
    params["track_buffer"] = round(params.pop("lost_seconds") * fps)
    scale = params.pop("box_scale")
    raw, dets = dets, dets.copy()
    dets[:, 3:5] *= scale
    tracker = BYTETracker(SimpleNamespace(**params))
    starts = np.searchsorted(dets[:, 0], np.arange(1, n_frames + 2))
    rows = []
    for frame in range(1, n_frames + 1):  # empty frames too: the tracker must age its lost tracks
        original = raw[starts[frame - 1]:starts[frame], 1:6]
        boxes = dets[starts[frame - 1]:starts[frame], 1:].astype(np.float32)
        for cx, cy, w, h, angle, track_id, score, cls, i in tracker.update(OBB(boxes, (0, 0))):
            box = original[int(i)] if detection_boxes else (cx, cy, w / scale, h / scale, angle)
            rows.append([frame, int(track_id), *box, score, int(cls)])
    return rows

def upright(cx, cy, w, h, angle):
    c, s = abs(np.cos(angle)), abs(np.sin(angle))
    bw, bh = w * c + h * s, w * s + h * c
    return cx - bw / 2, cy - bh / 2, bw, bh

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", help="video names, e.g. video_005")
    ap.add_argument("--config", default="configs/tracker.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--detection-boxes", action="store_true", help="for very fast vehicles, see run_tracker")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for name in args.videos:
        folder = Path(args.out) / name
        meta = json.loads((folder / "detections.json").read_text())
        dets = np.loadtxt(folder / "detections_obb.csv", delimiter=",", skiprows=1, ndmin=2)
        rows = run_tracker(dets, meta["frames"], meta["fps"], cfg, args.detection_boxes)
        with open(folder / "tracks.txt", "w", newline="") as f_mot, \
             open(folder / "tracks_obb.csv", "w", newline="") as f_obb:
            mot, obb = csv.writer(f_mot), csv.writer(f_obb)
            obb.writerow(["frame", "id", "cx", "cy", "w", "h", "angle", "score", "class"])
            for frame, tid, cx, cy, w, h, a, score, cls in rows:
                box = [f"{v:.2f}" for v in upright(cx, cy, w, h, a)]
                mot.writerow([frame, tid, *box, f"{score:.4f}", cls, -1, -1])
                obb.writerow([frame, tid, *(f"{v:.2f}" for v in (cx, cy, w, h)), f"{a:.4f}", f"{score:.4f}", cls])
        print(f"{name}: {len({r[1] for r in rows})} tracks, {len(rows)} boxes", flush=True)

if __name__ == "__main__":
    main()

"""Oriented vehicle detection, cached per video.

Run from the project root:
    python src/detect.py videos/video_005.mp4 [more videos] [--max-frames N] [--force]

Writes to outputs/<video>/ (formats in docs/interfaces.md):
    detections.csv      upright boxes
    detections_obb.csv  the same detections, same row order, as rotated boxes
    detections.json     settings used, frame count, fps and speed
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

CLASS_IDS = {"small vehicle": 0, "large vehicle": 1}


def detect(video, model, cfg, out_dir, max_frames=None):
    video = Path(video)
    imgsz = cfg["imgsz_per_video"].get(video.stem, cfg["imgsz"])
    to_ours = {i: CLASS_IDS[n] for i, n in model.names.items() if n in CLASS_IDS}
    if not to_ours:
        raise SystemExit(f"{cfg['model']} has none of the classes {list(CLASS_IDS)}")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    fps, expected = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "detections.json"
    meta_path.unlink(missing_ok=True)  # its presence marks a finished run
    frame, count, start = 0, 0, time.time()
    with open(out_dir / "detections.csv", "w", newline="") as f_box, \
         open(out_dir / "detections_obb.csv", "w", newline="") as f_obb:
        box_csv, obb_csv = csv.writer(f_box), csv.writer(f_obb)
        box_csv.writerow(["frame", "x1", "y1", "x2", "y2", "score", "class"])
        obb_csv.writerow(["frame", "cx", "cy", "w", "h", "angle", "score", "class"])
        while max_frames is None or frame < max_frames:
            ok, image = cap.read()
            if not ok:
                break
            frame += 1
            obb = model.predict(image, imgsz=imgsz, conf=cfg["conf"], iou=cfg["iou"],
                                classes=list(to_ours), agnostic_nms=True, nms=None,
                                quantize=16, verbose=False)[0].obb.cpu().numpy()
            for (cx, cy, w, h, a), corners, score, cls in zip(obb.xywhr, obb.xyxyxyxy, obb.conf, obb.cls):
                (x1, y1), (x2, y2) = corners.min(0), corners.max(0)
                tail = [f"{score:.4f}", to_ours[int(cls)]]
                box_csv.writerow([frame, *(f"{v:.2f}" for v in (x1, y1, x2, y2)), *tail])
                obb_csv.writerow([frame, *(f"{v:.2f}" for v in (cx, cy, w, h)), f"{a:.4f}", *tail])
                count += 1
    cap.release()
    if max_frames is None and frame < expected:
        print(f"WARNING {video.name}: read {frame} of {expected} frames")
    meta = {"video": video.name, "fps": fps, "frames": frame, "frames_expected": expected,
            "complete": max_frames is None, "detections": count, "model": cfg["model"], "imgsz": imgsz,
            "conf": cfg["conf"], "iou": cfg["iou"], "frames_per_second": round(frame / (time.time() - start), 1)}
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--config", default="configs/detector.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--force", action="store_true", help="ignore cached detections")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model = YOLO(cfg["model"])
    for video in args.videos:
        out_dir = Path(args.out) / Path(video).stem
        meta = out_dir / "detections.json"
        if meta.exists() and json.loads(meta.read_text())["complete"] and not args.force:
            print(f"{video}: cached", flush=True)
            continue
        print(detect(video, model, cfg, out_dir, args.max_frames), flush=True)


if __name__ == "__main__":
    main()

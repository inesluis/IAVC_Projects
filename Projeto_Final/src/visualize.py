"""Render rotated boxes, IDs and trails over a video.

Run from the project root:
    python src/visualize.py videos/video_005.mp4 [--start 1 --frames 300]

Writes outputs/<video>/tracking.mp4
"""
import argparse
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

TRAIL_SECONDS = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=int, default=1, help="first frame (1-based)")
    ap.add_argument("--frames", type=int, help="how many frames to render")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    folder = Path(args.out) / Path(args.video).stem
    by_frame = defaultdict(list)
    for row in np.loadtxt(folder / "tracks_obb.csv", delimiter=",", skiprows=1, ndmin=2):
        by_frame[int(row[0])].append(row)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start - 1)
    writer = cv2.VideoWriter(str(folder / "tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    trails = defaultdict(lambda: deque(maxlen=round(TRAIL_SECONDS * fps)))
    palette = np.random.default_rng(0).integers(80, 256, (64, 3)).tolist()
    thick = max(2, min(size) // 500)
    frame = args.start
    while args.frames is None or frame < args.start + args.frames:
        ok, image = cap.read()
        if not ok:
            break
        for _, tid, cx, cy, w, h, a, *_ in by_frame[frame]:
            tid, color = int(tid), palette[int(tid) % 64]
            trails[tid].append((cx, cy))
            corners = cv2.boxPoints(((cx, cy), (w, h), np.degrees(a)))
            cv2.polylines(image, [corners.astype(int)], True, color, thick)
            cv2.polylines(image, [np.array(trails[tid], int)], False, color, thick)
            cv2.putText(image, str(tid), (int(cx), int(corners[:, 1].min()) - 4), 0, thick * 0.35, color, thick)
        writer.write(image)
        frame += 1
    writer.release()
    print(f"{folder / 'tracking.mp4'}: {frame - args.start} frames")


if __name__ == "__main__":
    main()

"""Pre-annotations for CVAT and conversion of the corrected file to ground truth.

Run from the project root:
    python src/cvat_tool.py export [video_005 ...]      clip + pre-annotation in outputs/cvat/
    python src/cvat_tool.py import video_005 file.zip   corrected CVAT export (.zip or .xml) to gt/video_005/

CVAT format: "CVAT for video 1.1". Its frames start at 0 in the clip; ours at 1 in the original video.
"""
import argparse
import csv
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
import cv2
import numpy as np
import yaml
from track import run_tracker, upright

CLIPS = ("configs/gt_clips.yaml", "configs/train_clips.yaml")
LABEL = "vehicle"
MIN_FRAMES = 10  # shorter tracks are mostly noise: quicker to add a missed car than to delete many

def interpolate(a, b, t):
    # Box between a and b (cx, cy, w, h, degrees), turning the short way as CVAT does
    d = b - a
    d[4] = (d[4] + 180) % 360 - 180
    return a + t * d

def corners(b):
    return cv2.boxPoints(((float(b[0]), float(b[1])), (float(b[2]), float(b[3])), float(b[4])))

def keyframes(frames, boxes):
    # Fewest frames (greedy split) whose interpolation stays close to every tracked box 
    keep, stack = {0, len(frames) - 1}, [(0, len(frames) - 1)]
    while stack:
        i, j = stack.pop()
        errors = [np.linalg.norm(corners(interpolate(boxes[i], boxes[j], (frames[k] - frames[i]) / (frames[j] - frames[i])))
                                 - corners(boxes[k]), axis=1).max() for k in range(i + 1, j)]
        if errors and max(errors) > max(2, 0.12 * boxes[i:j + 1, 2:4].min(1).mean()):
            k = i + 1 + int(np.argmax(errors))
            keep.add(k)
            stack += [(i, k), (k, j)]
    return sorted(keep)

def tracks_to_xml(rows, start, n_frames):
    # rows: frame, id, cx, cy, w, h, angle (radians), in original frame numbers 
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    rows = rows[(rows[:, 0] >= start) & (rows[:, 0] < start + n_frames)]
    n_keys = 0
    for new_id, tid in enumerate(np.unique(rows[:, 1])):
        t = rows[rows[:, 1] == tid]
        if len(t) < MIN_FRAMES:
            continue
        frames, boxes = t[:, 0].astype(int) - start, t[:, 2:7].copy()
        boxes[:, 4] = np.degrees(boxes[:, 4])
        track = ET.SubElement(root, "track", id=str(new_id), label=LABEL, source="auto")
        keys = keyframes(frames, boxes)
        n_keys += len(keys)
        shapes = [(frames[k], boxes[k], "0") for k in keys]
        if frames[-1] + 1 < n_frames:
            shapes.append((frames[-1] + 1, boxes[-1], "1"))
        for f, (cx, cy, w, h, deg), outside in shapes:
            ET.SubElement(track, "box", frame=str(f), outside=outside, occluded="0", keyframe="1",
                          xtl=f"{cx - w / 2:.2f}", ytl=f"{cy - h / 2:.2f}", xbr=f"{cx + w / 2:.2f}",
                          ybr=f"{cy + h / 2:.2f}", rotation=f"{deg % 360:.2f}", z_order="0")
    return ET.ElementTree(root), n_keys

def xml_to_tracks(path, start, n_frames):
    # Rows of original frame, id, cx, cy, w, h, angle (radians), one per frame while visible 
    rows = []
    xml = zipfile.ZipFile(path).read("annotations.xml") if zipfile.is_zipfile(path) else Path(path).read_bytes()
    for tid, track in enumerate(ET.fromstring(xml).iter("track"), 1):
        shapes = []
        for b in track.iter("box"):
            x1, y1, x2, y2 = (float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
            box = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, float(b.get("rotation", 0))])
            shapes.append((int(b.get("frame")), box, b.get("outside") == "1"))
        shapes.sort(key=lambda s: s[0])
        for i, (f, box, outside) in enumerate(shapes):
            if outside:
                continue
            end = shapes[i + 1][0] if i + 1 < len(shapes) else n_frames  # CVAT holds the last box to the end
            for g in range(f, end):
                b = box
                if i + 1 < len(shapes) and not shapes[i + 1][2]:
                    b = interpolate(box, shapes[i + 1][1], (g - f) / (end - f))
                rows.append([g + start, tid, *b[:4], np.radians(b[4])])
    return sorted(rows, key=lambda r: (r[0], r[1]))

def export(clips):
    out = Path("outputs/cvat")
    out.mkdir(parents=True, exist_ok=True)
    for name, clip in clips.items():
        cap = cv2.VideoCapture(clip["file"])
        if "tracker" in clip:
            cfg = {**yaml.safe_load(Path("configs/tracker.yaml").read_text(encoding="utf-8")), **clip["tracker"]}
            dets = np.loadtxt(f"outputs/{name}/detections_obb.csv", delimiter=",", skiprows=1)
            rows = np.array(run_tracker(dets, clip["start"] + clip["frames"] - 1, cap.get(cv2.CAP_PROP_FPS), cfg))
        else:
            rows = np.loadtxt(f"outputs/{name}/tracks_obb.csv", delimiter=",", skiprows=1)
        tree, n_keys = tracks_to_xml(rows, clip["start"], clip["frames"])
        tree.write(out / f"{name}.xml", encoding="utf-8", xml_declaration=True)
        for _ in range(clip["start"] - 1):  # sequential: seeking can land on the wrong frame
            cap.grab()
        writer = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS),
                                 (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        for i in range(clip["frames"]):
            ok, image = cap.read()
            if not ok:
                raise SystemExit(f"{name}: video ended at clip frame {i}")
            writer.write(image)
        writer.release()
        print(f"{name}: {clip['frames']} frames, {len(tree.getroot().findall('track'))} vehicles, {n_keys} keyframes", flush=True)

def import_gt(name, path, clip):
    rows = xml_to_tracks(path, clip["start"], clip["frames"])
    if not rows:
        raise SystemExit(f"{path} has no tracks. Export from CVAT as 'CVAT for video 1.1'.")
    folder = Path("gt") / name
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "gt.txt", "w", newline="") as f_mot, open(folder / "gt_obb.csv", "w", newline="") as f_obb:
        mot, obb = csv.writer(f_mot), csv.writer(f_obb)
        obb.writerow(["frame", "id", "cx", "cy", "w", "h", "angle"])
        for frame, tid, cx, cy, w, h, a in rows:
            mot.writerow([frame, tid, *(f"{v:.2f}" for v in upright(cx, cy, w, h, a)), 1, 1, 1])
            obb.writerow([frame, tid, *(f"{v:.2f}" for v in (cx, cy, w, h)), f"{a:.4f}"])
    print(f"{folder}: {len({r[1] for r in rows})} vehicles, {len(rows)} boxes")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export").add_argument("names", nargs="*", help="default: all clips")
    imp = sub.add_parser("import")
    imp.add_argument("name")
    imp.add_argument("export_file")
    args = ap.parse_args()
    clips = {k: v for p in CLIPS for k, v in yaml.safe_load(Path(p).read_text(encoding="utf-8")).items()}
    if args.cmd == "export":
        export({n: clips[n] for n in args.names or clips})
    elif args.name not in clips:
        raise SystemExit(f"{args.name} is not in {' or '.join(CLIPS)}")
    else:
        import_gt(args.name, args.export_file, clips[args.name])


if __name__ == "__main__":
    main()

"""Build the fine-tuning set (YOLO-OBB format) from the training clips of configs/train_clips.yaml. Test clips are never used.

Run from the project root:
    python src/prepare_finetune.py

Writes data/finetune/ and data/finetune.zip, the file to upload to Colab (notebooks/finetune_colab.ipynb)
"""
import shutil
from pathlib import Path
import cv2
import numpy as np
import yaml
from ultralytics import YOLO

OUT = Path("data/finetune")
WEIGHTS = Path("weights/yolo26m-obb.pt")
SIZE = 1024       # network input, see configs/train.yaml
VAL_SHARE = 0.2   # last part of each clip, only to choose the epoch
STEP = {"videos/video_007.mp4": 4}  # 50 fps with slow vehicles: neighbouring frames are nearly identical

def visible_polygon(box, width, height):
    # Corners (0-1) of the part of a box (cx, cy, w, h, radians) inside the image. Ultralytics drops the whole image if one is outside 
    corners = cv2.boxPoints(((box[0], box[1]), (box[2], box[3]), float(np.degrees(box[4])))).astype(np.float32)
    frame = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    area, polygon = cv2.intersectConvexConvex(corners, frame)
    return np.clip(polygon.reshape(-1, 2) / (width, height), 0, 1) if area > 0 else None

def main():
    clips = yaml.safe_load(Path("configs/train_clips.yaml").read_text(encoding="utf-8"))
    names = YOLO(WEIGHTS).names  # all DOTA classes: the pre-trained classification layer is kept
    vehicle = next(i for i, n in names.items() if n == "small vehicle")
    shutil.rmtree(OUT, ignore_errors=True)
    for part in ("train", "val"):
        (OUT / "images" / part).mkdir(parents=True)
        (OUT / "labels" / part).mkdir(parents=True)
    for name, clip in clips.items():
        if clip["split"] != "train":
            continue
        gt = np.loadtxt(f"gt/{name}/gt_obb.csv", delimiter=",", skiprows=1)
        cap = cv2.VideoCapture(clip["file"])
        for _ in range(clip["start"] - 1):  # sequential: seeking can land on the wrong frame
            cap.grab()
        count = {"train": [0, 0], "val": [0, 0]}
        for i in range(clip["frames"]):
            ok, image = cap.read()
            if not ok:
                raise SystemExit(f"{clip['file']} ended at frame {clip['start'] + i}")
            if i % STEP.get(clip["file"], 1):
                continue
            frame, (height, width) = clip["start"] + i, image.shape[:2]
            part = "val" if i >= clip["frames"] * (1 - VAL_SHARE) else "train"
            polygons = [visible_polygon(r[2:7], width, height) for r in gt[gt[:, 0] == frame]]
            lines = [" ".join([str(vehicle), *(f"{v:.6f}" for v in p.ravel())]) for p in polygons if p is not None]
            scale = SIZE / max(height, width)
            cv2.imwrite(str(OUT / "images" / part / f"{name}_{frame:05d}.jpg"),
                        cv2.resize(image, (round(width * scale), round(height * scale))), [cv2.IMWRITE_JPEG_QUALITY, 95])
            (OUT / "labels" / part / f"{name}_{frame:05d}.txt").write_text("\n".join(lines))  # empty file: no vehicles
            count[part][0] += 1
            count[part][1] += len(lines)
        print(name, "images, boxes:", count)
    (OUT / "data.yaml").write_text(yaml.safe_dump({"train": "images/train", "val": "images/val", "names": names}))
    shutil.copy("configs/train.yaml", OUT)
    shutil.copy(WEIGHTS, OUT)
    print(shutil.make_archive(str(OUT), "zip", OUT))

if __name__ == "__main__":
    main()

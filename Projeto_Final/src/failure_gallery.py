"""Report figures. Typical errors: ground truth in green, detections (score >= 0.25) in red, tracker boxes and IDs in blue.

Run from the project root:
    python src/failure_gallery.py

Writes report/figuras/falha_<name>.jpg for CASES and tracking_<video>.jpg (tracker output only) for SCENES
"""
from pathlib import Path

import cv2
import numpy as np

# name: ground-truth clip, frame of the original video, crop centre x, y, crop width
CASES = {
    "asfalto": ("video_005", 234, 1056, 600, 420),       # dark asphalt at the image border tracked as a vehicle
    "carga": ("video_006", 5645, 573, 450, 420),       # pickup carrying ladders, missed
    "escuro": ("video_013", 125, 290, 661, 420),       # two ordinary cars missed
    "noite": ("video_007b", 2314, 960, 540, 1920),
    "perto": ("video_012c", 6240, 960, 540, 1920),
    "noite_depois": ("video_007b", 2314, 960, 540, 1920),  # same frames, fine-tuned detector
    "perto_depois": ("video_012c", 6240, 960, 540, 1920),
}

SCENES = {"video_005": 300, "video_006": 5300, "video_013": 250}

def draw(image, rows, color, thick, ids=False):
    for r in rows:
        corners = cv2.boxPoints(((r[-5], r[-4]), (r[-3], r[-2]), np.degrees(r[-1])))
        cv2.polylines(image, [corners.astype(int)], True, color, thick)
        if ids:
            cv2.putText(image, str(int(r[1])), (int(r[-5]), int(r[-4])), 0, thick * 0.35, color, thick)

def main():
    out = Path("report/figuras")
    out.mkdir(parents=True, exist_ok=True)
    for name, (clip, frame, x, y, width) in CASES.items():
        folder = Path("outputs/finetuned" if name.endswith("_depois") else "outputs") / clip[:9]
        gt, det, trk = (np.loadtxt(p, delimiter=",", skiprows=1) for p in
                        (Path("gt") / clip / "gt_obb.csv", folder / "detections_obb.csv", folder / "tracks_obb.csv"))
        cap = cv2.VideoCapture(f"videos/{clip[:9]}.mp4")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
        image = cap.read()[1]
        thick = max(2, width // 300)
        draw(image, gt[gt[:, 0] == frame][:, :7], (0, 200, 0), 2 * thick)
        draw(image, det[(det[:, 0] == frame) & (det[:, 6] >= 0.25)][:, :6], (0, 0, 255), thick)
        draw(image, trk[trk[:, 0] == frame][:, :7], (255, 120, 0), thick, ids=True)
        height = width * 9 // 16 if width > 1000 else width
        x0 = int(np.clip(x - width // 2, 0, image.shape[1] - width))
        y0 = int(np.clip(y - height // 2, 0, image.shape[0] - height))
        cv2.imwrite(str(out / f"falha_{name}.jpg"), image[y0:y0 + height, x0:x0 + width])
    for video, frame in SCENES.items():
        trk = np.loadtxt(f"outputs/{video}/tracks_obb.csv", delimiter=",", skiprows=1)
        cap = cv2.VideoCapture(f"videos/{video}.mp4")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
        image = cap.read()[1]
        draw(image, trk[trk[:, 0] == frame][:, :7], (255, 120, 0), 3, ids=True)
        cv2.imwrite(f"report/figuras/tracking_{video}.jpg", image)

if __name__ == "__main__":
    main()

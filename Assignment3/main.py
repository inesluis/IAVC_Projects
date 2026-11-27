# Stages 1–3 entry point — Modules 1, 2, 3, 4, 5
# Captures frames from webcam (or video file), detects faces, aligns crops,
# and optionally runs identity recognition against a small gallery.
from __future__ import annotations

import argparse
import time
from collections import deque

import cv2
import numpy as np

from src import VideoSource, build_detector, FaceAligner, RuntimeMonitor
from src.data_types import AttributePrediction, Detection, FaceCrop


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _draw_detections(
    image: np.ndarray,
    detections: list[Detection],
    crops: list[FaceCrop],
    identities: list[tuple[str, float]] | None = None,
    attributes: list[AttributePrediction] | None = None,
) -> np.ndarray:
    out = image.copy()
    for i, (det, crop) in enumerate(zip(detections, crops)):
        x1, y1, x2, y2 = det.bbox.astype(int)

        # Uncertainty flags
        is_blurry   = crop.laplacian_var < 50
        is_unaligned = not crop.aligned
        is_uncertain = is_blurry or is_unaligned

        # Box colour: green=ok, yellow=uncertain, red-blue=unknown identity
        name, sim = "", 0.0
        if identities and i < len(identities):
            name, sim = identities[i]

        if name == "Unknown":
            color = (60, 60, 220)       # red-ish = unknown person
        elif is_uncertain:
            color = (0, 200, 220)       # yellow = uncertain quality
        elif name:
            color = (0, 220, 0)         # green = recognised
        else:
            color = (0, 220, 0)         # green = detected, no ID module

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        # Build label with uncertainty markers
        flags = ""
        if is_blurry:    flags += " [blur]"
        if is_unaligned: flags += " [bbox]"
        if name:
            label = f"{name} {sim:.2f}{flags}"
        else:
            label = f"{det.confidence:.2f}{flags}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        if det.landmarks is not None:
            for px, py in det.landmarks.astype(int):
                cv2.circle(out, (px, py), 3, (0, 100, 255), -1)

        # M4 attribute overlay below bbox
        if attributes and i < len(attributes):
            attr = attributes[i]
            lo, hi = attr.age_range
            conf_flag = " ?" if attr.uncertain else ""
            line1 = f"{attr.gender[0]} {attr.age:.0f}y ({lo}-{hi}){conf_flag}"
            line2 = f"{attr.expression} {attr.expression_probs[attr.expression]:.0%}"
            attr_col = (200, 200, 200) if not attr.uncertain else (100, 180, 255)
            cv2.putText(out, line1, (x1, y2 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, attr_col, 1, cv2.LINE_AA)
            cv2.putText(out, line2, (x1, y2 + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, attr_col, 1, cv2.LINE_AA)
    return out


def _build_crop_panel(crops: list[FaceCrop], panel_w: int) -> np.ndarray | None:
    if not crops:
        return None
    n = len(crops)
    cell = max(32, panel_w // n)
    cells = []
    for fc in crops:
        thumb = cv2.resize(fc.image, (cell, cell), interpolation=cv2.INTER_LINEAR)
        if not fc.aligned:
            border_col = (0, 200, 220)
        elif fc.laplacian_var < 50:
            border_col = (0, 0, 200)
        else:
            border_col = (0, 180, 0)
        cv2.rectangle(thumb, (0, 0), (cell - 1, cell - 1), border_col, 2)
        cells.append(thumb)
    return np.hstack(cells)


def _draw_stats(
    image: np.ndarray,
    fps: float,
    n_faces: int,
    det_ms: float,
    align_ms: float,
    id_ms: float,
    attr_ms: float,
    backend: str,
    gallery_size: int,
    collecting: bool,
    paused: bool = False,
    identity_enabled: bool = False,
    attributes_enabled: bool = False,
) -> None:
    lines = [
        f"FPS: {fps:.1f}{'  [PAUSED]' if paused else ''}",
        f"Faces: {n_faces}",
        f"Det: {det_ms:.1f}ms  Align: {align_ms:.1f}ms",
    ]
    if identity_enabled:
        id_state = "ON" if id_ms > 0 or gallery_size >= 0 else "OFF"
        lines.append(f"ID [{id_state}]: {id_ms:.1f}ms  Gallery: {gallery_size}")
    if attributes_enabled:
        lines.append(f"Attr: {attr_ms:.1f}ms")
    if collecting:
        lines.append("*** COLLECTING ENROLMENT ***")

    y = 24
    for line in lines:
        col = (0, 100, 255) if "COLLECTING" in line else (255, 255, 100)
        cv2.putText(image, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        y += 20


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    det_size = (args.det_size, args.det_size)

    # Module 1 — Video acquisition
    source = args.source
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass
    cap = VideoSource(source)
    print(f"[Module 1] {cap}")

    # Module 2 — Face detection
    detector_kwargs: dict = {"conf_threshold": args.conf}
    if args.detector == "scrfd":
        detector_kwargs["det_size"] = det_size
        detector_kwargs["gpu"] = not args.cpu
    else:
        detector_kwargs["model_selection"] = 0 if args.det_size <= 320 else 1
    detector = build_detector(args.detector, **detector_kwargs)
    print(f"[Module 2] {args.detector.upper()} ready (conf>={args.conf}, det={det_size})")

    # Module 3 — Face alignment
    aligner = FaceAligner(out_size=args.crop_size)
    print(f"[Module 3] FaceAligner ready (out_size={args.crop_size})")

    # Module 4 — Attribute estimation (optional)
    estimator = None
    if args.attributes:
        from src.attributes import AttributeEstimator
        print("[Module 4] Loading AttributeEstimator (multitask ONNX)...")
        estimator = AttributeEstimator()
        print("[Module 4] Ready  (age / gender / expression)")

    # Module 5 — Identity (optional)
    embedder = None
    gallery = None
    if args.identity:
        from src.identity import ArcFaceEmbedder, IdentityGallery
        print("[Module 5] Loading ArcFace embedder (downloads model on first run)...")
        embedder = ArcFaceEmbedder(gpu=not args.cpu)
        gallery = IdentityGallery(threshold=args.threshold)
        from pathlib import Path
        gpath = Path(args.gallery)
        if gpath.with_suffix('.npz').exists():
            gallery.load(gpath)
            print(f"[Module 5] Gallery loaded: {gallery}")
        else:
            print(f"[Module 5] New gallery (will save to {args.gallery}.npz)")
        print("[Module 5] Ready  |  E=enrol  R=remove  L=list  threshold={:.2f}".format(
            gallery.threshold))

    monitor = RuntimeMonitor(window=60)
    attributes_enabled = estimator is not None
    fps_display = 30.0
    frame_times: deque[float] = deque(maxlen=15)
    saved_count = 0
    show_crops = True
    print_timing = False
    show_monitor = False
    paused = False
    attr_ms = 0.0
    frozen_vis: np.ndarray | None = None   # last rendered frame shown while paused
    identity_enabled = embedder is not None

    # Enrolment state
    collecting = False
    collect_crops: list[FaceCrop] = []
    collect_frames_left = 0
    _COLLECT_FRAMES = 5     # collect across this many frames

    with cap:
        while True:
            # Pause: redisplay frozen frame, only handle keys
            if paused:
                if frozen_vis is not None:
                    cv2.imshow("Assignment 3 — Stages 1–3 (M1+M2+M3+M5)", frozen_vis)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = False
                    print("Resumed.")
                continue

            monitor.frame_start()
            t0 = time.perf_counter()
            frame = cap.read()
            if frame is None:
                print("Stream ended.")
                break

            # Module 2 — detect
            with monitor.measure("detection"):
                detections = detector.detect(frame)
            det_ms = monitor._modules["detection"][-1] if "detection" in monitor._modules else 0.0

            # Module 3 — align
            with monitor.measure("alignment"):
                crops = aligner.align_all(frame, detections)
            aln_ms = monitor._modules["alignment"][-1] if "alignment" in monitor._modules else 0.0

            # Module 4 — attribute estimation
            attr_ms = 0.0
            attr_preds: list[AttributePrediction] | None = None
            if estimator and attributes_enabled and crops:
                with monitor.measure("attributes"):
                    attr_preds = estimator.predict(crops)
                attr_ms = monitor._modules["attributes"][-1] if "attributes" in monitor._modules else 0.0

            # Module 5 — embed + identify
            id_ms = 0.0
            identities: list[tuple[str, float]] | None = None
            if embedder and gallery and identity_enabled:
                with monitor.measure("identity"):
                    embeddings = embedder.embed_all(crops)
                    identities = gallery.identify_all(embeddings)
                id_ms = monitor._modules["identity"][-1] if "identity" in monitor._modules else 0.0

                # Accumulate enrolment crops
                if collecting and crops:
                    collect_crops.extend(crops)
                    collect_frames_left -= 1
                    if collect_frames_left <= 0:
                        collecting = False
                        # Prompt for name (blocks briefly — expected for enrolment)
                        name = input(
                            f"\nEnrolment: {len(collect_crops)} crop(s) collected. "
                            "Enter name (blank to cancel): "
                        ).strip()
                        if name:
                            embs = embedder.embed_all(collect_crops)
                            gallery.enrol(name, embs)
                            gallery.save(args.gallery)
                            print(f"  Enrolled '{name}' ({len(embs)} image(s)). "
                                  f"Gallery: {gallery}")
                        else:
                            print("  Enrolment cancelled.")
                        collect_crops.clear()

            monitor.frame_end()

            if args.benchmark:
                total_ms = (time.perf_counter() - t0) * 1000
                aligned_n = sum(1 for c in crops if c.aligned)
                print(f"frame={frame.frame_idx:05d}  faces={len(detections):2d}  "
                      f"aligned={aligned_n}  det={det_ms:.1f}ms  "
                      f"aln={aln_ms:.1f}ms  attr={attr_ms:.1f}ms  "
                      f"id={id_ms:.1f}ms  total={total_ms:.1f}ms")
                continue

            # Visualise
            vis = _draw_detections(frame.image, detections, crops, identities, attr_preds)
            frame_times.append(time.perf_counter() - t0)
            fps_display = 1.0 / (sum(frame_times) / len(frame_times))
            _draw_stats(
                vis, fps_display, len(detections), det_ms, aln_ms, id_ms, attr_ms,
                args.detector, gallery.size if gallery else 0, collecting,
                paused=paused, identity_enabled=identity_enabled,
                attributes_enabled=attributes_enabled,
            )
            frozen_vis = vis.copy()

            if show_crops and crops:
                panel = _build_crop_panel(crops, vis.shape[1])
                if panel is not None:
                    ph = panel.shape[0]
                    panel_padded = np.zeros((ph, vis.shape[1], 3), dtype=np.uint8)
                    panel_padded[:, :panel.shape[1]] = panel
                    vis = np.vstack([vis, panel_padded])

            if show_monitor:
                for i, line in enumerate(monitor.overlay_lines()):
                    cv2.putText(vis, line, (vis.shape[1] - 280, 24 + i * 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 50), 1, cv2.LINE_AA)

            cv2.imshow("Assignment 3 — Stages 1–3 (M1+M2+M3+M5)", vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            elif key == ord("c"):
                show_crops = not show_crops

            elif key == ord("s"):
                cv2.imwrite(f"frame_{saved_count:04d}.png", frame.image)
                for i, fc in enumerate(crops):
                    cv2.imwrite(f"crop_{saved_count:04d}_{i}.png", fc.image)
                print(f"Saved frame_{saved_count:04d}.png + {len(crops)} crop(s)")
                saved_count += 1

            elif key == ord(" "):
                paused = True
                print("Paused. Press SPACE to resume.")

            elif key == ord("i") and embedder is not None:
                identity_enabled = not identity_enabled
                print(f"Identity module {'ON' if identity_enabled else 'OFF'}")

            elif key == ord("a") and estimator is not None:
                attributes_enabled = not attributes_enabled
                print(f"Attributes module {'ON' if attributes_enabled else 'OFF'}")

            elif key == ord("t"):
                print_timing = not print_timing

            elif key == ord("m"):
                show_monitor = not show_monitor
                if not show_monitor:
                    monitor.print_summary()

            elif key == ord("e") and gallery is not None:
                if not collecting:
                    collecting = True
                    collect_frames_left = _COLLECT_FRAMES
                    collect_crops.clear()
                    print(f"\nEnrolment: collecting {_COLLECT_FRAMES} frames... "
                          "face the camera")
                else:
                    collecting = False
                    collect_crops.clear()
                    print("  Enrolment cancelled.")

            elif key == ord("r") and gallery is not None:
                name = input("\nRemove identity — enter name (blank to cancel): ").strip()
                if name:
                    if gallery.remove(name):
                        gallery.save(args.gallery)
                        print(f"  Removed '{name}'. Gallery: {gallery}")
                    else:
                        print(f"  '{name}' not found. Gallery: {gallery.identities}")

            elif key == ord("l") and gallery is not None:
                print(f"\nGallery ({gallery.size}): {gallery.identities}")
                for n in gallery.identities:
                    cnt = gallery._enrol_counts.get(n, '?')
                    print(f"  {n}: {cnt} enrolment image(s)")

            if print_timing:
                print(f"frame={frame.frame_idx:05d}  "
                      f"det={det_ms:.1f}ms  aln={aln_ms:.1f}ms  id={id_ms:.1f}ms  "
                      f"fps={fps_display:.1f}")

    cv2.destroyAllWindows()
    monitor.print_summary()
    monitor.save("results/runtime_stats.json")
    print("Runtime stats saved: results/runtime_stats.json")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stages 1–3: video acquisition + face detection + alignment + identity"
    )
    p.add_argument("--source", default="0",
                   help="Webcam index (default 0) or video file path.")
    p.add_argument("--detector", default="scrfd", choices=["scrfd", "mediapipe"],
                   help="Detection back-end (default: scrfd).")
    p.add_argument("--det-size", type=int, default=640,
                   help="Detection input size, pixels (default 640).")
    p.add_argument("--conf", type=float, default=0.5,
                   help="Detection confidence threshold (default 0.5).")
    p.add_argument("--crop-size", type=int, default=112,
                   help="Aligned crop side length: 112 (ArcFace) or 224 (ViT).")
    p.add_argument("--cpu", action="store_true",
                   help="Force CPU for SCRFD and ArcFace.")
    p.add_argument("--benchmark", action="store_true",
                   help="Print per-frame timing, no window.")
    # Module 4 flags
    p.add_argument("--attributes", action="store_true",
                   help="Enable attribute estimation (Module 4): age, gender, expression.")
    # Module 5 flags
    p.add_argument("--identity", action="store_true",
                   help="Enable identity recognition (Module 5).")
    p.add_argument("--gallery", default="gallery/gallery",
                   help="Gallery file path prefix (default: gallery/gallery). "
                        "Files: <path>.npz + <path>.json")
    p.add_argument("--threshold", type=float, default=0.4,
                   help="Cosine similarity threshold for identity match (default 0.4).")
    return p.parse_args()


if __name__ == "__main__":
    run(_parse())

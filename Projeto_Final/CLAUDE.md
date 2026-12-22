# CLAUDE.md

## Project

Traffic analytics from bird-view drone footage of a roundabout (Assign#4, Advanced CV & AI for CV, 2026/27). Deadline: **2027-01-10 23:59** (target ready: 2027-01-03).
Pipeline: Detection → Tracking (MOT) → ROI/gate-based trajectories & analytics (counts, OD matrix T/B/L/R/C, travel time, waiting time).
Full plan, specs, and milestones: `Guia_Projeto_Final.md` and `docs/interfaces.md`.

### My Role: Member A ("Perceção")

- **Owned tasks:**
  1. **T1 (Papers):** Read VisDrone (Zhu et al., MOT section — shared) + ByteTrack, DeepSORT, YOLO11-JDE → `docs/fichas_artigos.md`
  2. **T3 (Baseline detection):** Pre-trained detector (e.g., YOLO) filtered by ROI & vehicle classes; test `imgsz` / conf threshold → `outputs/<video>/detections.csv`
  3. **T4 (Conditional fine-tuning):** Only if baseline Recall < ~0.85 on annotated GT (VisDrone-DET / RAIVD / B3D); otherwise focus on robustness (SAHI, thresholds, TTA) → `weights/best.pt`, `configs/train.yaml`
  4. **T5 (MOT tracking):** ByteTrack (tune `track_buffer`, thresholds) → `outputs/<video>/tracks.txt` (MOTChallenge format)
  5. **T6a (GT perception):** Annotate 2–3 representative clips (30–60 s, CVAT) → `gt/<seq>/gt.txt`
  6. **T9 (Perception eval):** Detection (P, R, mAP@0.5, mAP@[0.5:0.95]) & MOT (HOTA, MOTA, IDF1, IDSW, frags, MT/ML via TrackEval) + short sensitivity study + failure gallery → `results/`
  7. **T11 (Integration - my part):** Demo video rendering with overlays (ROI, boxes, IDs, trails, counters, OD matrix)
  8. **T12 / T13:** Report sections (related work, detection, tracking, train/test, perception results), `requirements.txt`, and smoke test of Member B's final ZIP.
- **Do NOT touch (Member B's domain):** `src/scene_tool.py`, `src/gates.py`, `src/analytics.py`, `src/eval_analytics.py`, `configs/scene_*.yaml` (read-only for me; interface changes require joint agreement in `docs/interfaces.md`).

### Phases & Checkpoints (Member A)

1. **M1 (Dec 10):** T0 setup + T1 paper notes + T3 baseline detections on all videos + detector/tracker choice locked
2. **M2 (Dec 17):** T5 tracks with persistent IDs + T4 go/no-go decision (Recall < ~0.85?) + T6a started
3. **M3 (Dec 23 — feature freeze):** T4 done (if triggered) + T6a complete + T11 demo overlay rendering + report skeleton
4. **M4 (Dec 30):** T9 perception metrics & failure gallery + report detection/tracking drafts
5. **M5 (Jan 03):** Final report polish + `requirements.txt` + smoke test of `LastNames_Assign#4.zip`

### Interface Contracts (strict — see `docs/interfaces.md`)

- `detections.csv`: `frame, x1, y1, x2, y2, score, class`
- `tracks.txt`: `frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, -1, -1`
- Frame numbering starts at **1** (MOTChallenge convention); cache all intermediate outputs to avoid re-running detection.

---

## Model workflow

| Role | Model | Used for |
| --- | --- | --- |
| Builder | Opus 5.6 (main session) | Reads scouted files, edits `src/detect.py`, `src/track.py`, `src/eval_perception.py`, `src/visualize.py`, runs tests/inference |
| Scouts | Haiku 5.5 subagents | Read-only searches, scoped to the current phase |

Start with `claude --model opus`.

### Scouts (Haiku 5.5)

Use `caveman:cavecrew-investigator` or the built-in `Explore` agent (both Haiku) for:

- Mapping a part of the repo, or finding all call sites of a symbol
- Checking interface contract compliance (`detections.csv`, `tracks.txt`) or hardcoded paths/params
- Repo-wide audits against a rule (e.g., 1-indexed frames, ROI filtering)
- Reading large files, training logs, or TrackEval/YOLO outputs to extract a few facts

Rules:

- Read-only. Scouts never edit.
- Return a short summary, not file contents.
- Run independent searches in parallel.
- Single known file? Just read it, no scout.
- `caveman:cavecrew-reviewer` (Haiku) is for first-pass checks only. Opus does the final review.
- Do not use `caveman:cavecrew-builder` (inherits the main model). All edits stay in the main session.

### Builder (Opus 5.6)

- All edits and test runs happen in the main session.
- Scout first, then read only the scouted files.
- Small, targeted edits. Run the phase smoke test (e.g., run on a short clip, inspect output format & stats) before starting the next phase.
- Diffs: caveman + ponytail (compress commits, skip speculative features, stdlib first).

---

## Context hygiene

- `/clear` after a phase's smoke test passes.
- `/compact` if the transcript passes ~50 turns mid-phase.
- At each phase end, record in memory: phase done, key metrics (FPS, Recall, IDF1), and what blocks the next one.
- Keep this file short. It loads every session.
```[cite: 1, 2, 19]
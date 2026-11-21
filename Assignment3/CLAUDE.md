# CLAUDE.md — Assignment 3

## Project

IACV Assignment #3 — Real-Time Facial Analysis and Identity Recognition.
Due **2026-11-29**.
Brief: `Assignment_3_Real_Time_Facial_Analysis.pdf`.

Goal: local laptop application — webcam input → face detection → age/gender estimation
→ facial expression classification → optional closed-set identity recognition.

No large model training. Pre-trained models + fine-tuning small heads only.

## Architecture (modular pipeline)

| # | Module | Method | Output |
|---|--------|--------|--------|
| 1 | Video acquisition | `src/video_acquisition.py` — OpenCV VideoCapture | Frame (image, timestamp, fps) |
| 2 | Face detection | `src/face_detection.py` — SCRFD (primary) + MediaPipe (lightweight alt) | list[Detection] (bbox, landmarks, conf) |
| 3 | Face alignment | TBD — geometric transform from 5-pt landmarks | normalised face crop |
| 4 | Attribute estimation | TBD — age/gender multitask + expression model | age, gender, expression |
| 5 | Identity recognition | TBD — ArcFace embedding + cosine similarity | identity or Unknown |
| 6 | UI | TBD — OpenCV overlay or desktop GUI | annotated live stream |
| 7 | Runtime monitoring | TBD — timing + psutil | FPS, latency, memory |

## Development stages (PDF §9)

1. **Stage 1** — M1+M2+M3: video capture + face detection + alignment ✅ DONE
2. **Stage 2** — M4: age/gender/expression (B's work) + data_types contract ✅ contract done
3. **Stage 3** — M5: identity gallery ✅ DONE
4. Stage 4 — optimisation + evaluation ← **current** (A: WIDER eval + identity eval + M7)
5. Stage 5 — final app (M6 UI) + README + report

## Current state

- `src/data_types.py` — `Frame`, `Detection`, `FaceCrop`, `Embedding`, `AttributePrediction`
- `src/video_acquisition.py` — Module 1 (`VideoSource`)
- `src/face_detection.py` — Module 2 (`SCRFDDetector`, `MediaPipeFaceDetector`, `build_detector`)
- `src/face_alignment.py` — Module 3 (`FaceAligner`)
- `src/identity.py` — Module 5 (`ArcFaceEmbedder`, `IdentityGallery`)
- `main.py` — Stages 1–3 (M1+M2+M3+M5); E=enrol, R=remove, L=list
- `requirements.txt` — pinned dependencies (added scikit-image, psutil)

## Running

```bash
# Webcam default (SCRFD, 640px, conf=0.5, 112×112 crops)
python main.py

# Video file
python main.py --source video.mp4

# 224×224 crops for ViT-based attribute models
python main.py --crop-size 224

# Lightweight alternative (MediaPipe)
python main.py --detector mediapipe

# Smaller det window (faster)
python main.py --det-size 320

# Timing benchmark (no window)
python main.py --benchmark
```

## Key design decisions

- **SCRFD** chosen as primary over RetinaFace: same lab (InsightFace), more efficient,
  ships 5-pt landmarks needed for alignment, explicitly named in PDF.
- **MediaPipe** as lightweight alternative: zero-weight-download, runs on CPU,
  returns 6 keypoints (mouth corners approximated by mouth-centre duplication —
  acceptable for display, not for high-accuracy alignment).
- Both detectors share the `FaceDetector` ABC so future modules can swap back-end
  without changing downstream code.
- `Frame` and `Detection` are plain dataclasses — no serialisation overhead.
- **FaceAligner** uses skimage `SimilarityTransform.from_estimate` (skimage≥0.26) with
  fallback to the deprecated `estimate()` for older installs — no FutureWarning.
- **ArcFace 112×112 canonical template** used for alignment (Deng et al. CVPR 2019,
  same template as InsightFace). `--crop-size 224` scales the template proportionally
  for ViT-based models — no geometry change.
- **Bbox fallback**: when landmarks are None (MediaPipe failure, degenerate detections)
  the face is plain-cropped from the bbox. `FaceCrop.aligned=False` flags this case.
- **Laplacian blur score** (`FaceCrop.laplacian_var`): <50 = blurry. Stored per crop
  so downstream modules can flag uncertain predictions without discarding detections.

## Datasets (PDF §12)

| Dataset | Task | URL |
|---------|------|-----|
| WIDER FACE | face detection eval | http://shuoyang1213.me/WIDERFACE/ |
| UTKFace | age + gender | https://susanqq.github.io/UTKFace/ |
| IMDB-WIKI | age + gender | https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/ |
| AffectNet | expression | https://www.kaggle.com/datasets/yakhyokhuja/affectnetaligned |
| BTFER | expression cross-eval | https://www.kaggle.com/datasets/gipinze/btfer7 |
| FG-NET | age estimation | https://www.kaggle.com/datasets/aiolapo/fgnet-dataset |

## Evaluation plan (PDF §6)

| Component | Metrics |
|-----------|---------|
| Face detection | Precision/Recall/AP (WIDER FACE); inference time |
| Age estimation | MAE, RMSE, per-age-group |
| Gender | Precision, Recall, F1, confusion matrix |
| Expression | Macro-F1, per-class recall, confusion matrix |
| Identity | Rank-1 rate, FAR/FRR, threshold sensitivity |
| System | FPS, end-to-end latency, CPU/GPU memory |

## Model workflow

| Role | Model | Used for |
| --- | --- | --- |
| Builder | Sonnet (main session) | Reads scouted files, edits, runs smoke tests |
| Scouts | Haiku subagents | Read-only searches, scoped to the current phase |
| Advisor | Opus (`/advisor`) | Decision points only; never writes code |

Start with `claude --model sonnet`, then enable the advisor once with `/advisor`.

### Scouts (Haiku)

Use `caveman:cavecrew-investigator` or the built-in `Explore` agent (both Haiku) for:

- Mapping a part of the repo, or finding all call sites of a symbol
- Delta inventory items: return paths, line numbers, and ARM-specific flags only
- Repo-wide audits against a rule
- Reading large files or logs to extract a few facts

Rules:

- Read-only. Scouts never edit.
- Return a short summary, not file contents.
- Run independent searches in parallel.
- Single known file? Just read it, no scout.
- `caveman:cavecrew-reviewer` (Haiku) is for first-pass checks only. Sonnet does the final review.
- Do not use `caveman:cavecrew-builder` (inherits the main model). All edits stay in the main session.

### Builder (Sonnet)

- All edits and test runs happen in the main session.
- Scout first, then read only the scouted files.
- Small, targeted edits. Run the phase smoke test before starting the next phase.
- Diffs: caveman + ponytail (compress commits, skip speculative features, stdlib first).

### Advisor (Opus)

Call `/advisor` only:

- Between major groups of phases, not between every phase
- When stuck: same error twice, or a fix that changed nothing
- Before declaring the whole port done

Never mid-phase for routine work. Each call reads the full transcript, so it is expensive. Sonnet applies the advice itself.

---

## Context hygiene

- `/clear` after a phase's smoke test passes.
- `/compact` if the transcript passes ~50 turns mid-phase.
- At each phase end, record in memory: phase done, and what blocks the next one.
- Keep this file short. It loads every session.
- If the advisor costs more than it saves: `/advisor off`.


## Ethical constraints (PDF §13)

- Local inference only. No cloud transmission of frames/embeddings.
- Identity gallery: <20 consenting volunteers; provide deletion mechanism.
- Expression labels = visible facial configuration, NOT internal emotional state.
- Gender labels = dataset-defined categories, NOT person's gender identity.
- No use for surveillance, access control, or attendance decisions.

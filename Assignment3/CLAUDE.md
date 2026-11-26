# CLAUDE.md — Assignment 3

## Project

IACV Assignment #3 — Real-Time Facial Analysis and Identity Recognition (group of 2).
Due **2026-11-29** (internal code freeze 2026-11-27).
Brief: `docs/Assignment_3_Real_Time_Facial_Analysis.pdf`. Full guide (requirements, theory, open questions §2, checklist §10): `docs/GUIA_Assignment3.md`. Check the PDF before assuming a requirement.
**Source of truth for status, plan and decisions:** `docs/Ponto de Situação 26-11-2026.md` (results §3.5–3.7, plan §6, decisions §1.3 + §8). Session handover: `docs/handover_B5.md` (the old `docs/handover.md` was for B3).

Goal: local laptop app — webcam/video → face detection → alignment → age + gender label + expression → identity (gallery < 20) or "Unknown" → overlay + FPS/latency/CPU/memory.

No large model training. Pre-trained models + fine-tuning of small models/heads only; the app must not depend on training (it loads an exported ONNX).
Face tracking and temporal identity association are **excluded** (PDF §1).

### Team

- **A (colleague):** M1, M2, M3, M5, M6, M7, WIDER FACE eval, identity eval, README.
- **B (Inês):** M4 — one multi-task model for age + gender (UTKFace) and expression (AffectNet → BTFER), demographic analysis, ethics discussion of attributes. Report: single M4 section (multi-task) + expression results.

## Architecture (modular pipeline)

| # | Module | Implementation | Output |
|---|--------|----------------|--------|
| 1 | Video acquisition | `src/video_acquisition.py` — `VideoSource` (OpenCV) | `Frame` |
| 2 | Face detection | `src/face_detection.py` — `SCRFDDetector` (primary, InsightFace `buffalo_sc`), `MediaPipeFaceDetector` (light alt), `build_detector` | `list[Detection]` |
| 3 | Face alignment | `src/face_alignment.py` — `FaceAligner` (ArcFace 5-pt template, skimage similarity transform; fixed 2026-11-26, identical to `insightface` `norm_crop`) | `FaceCrop` |
| 4 | Attribute estimation | `models/attributes/multitask.onnx` ✅ (ResNet-18 multi-task, `train_multitask.py`); `src/attr_alignment.py` — `to_attr_crop` ✅; `src/attributes.py` — `AttributeEstimator` ✅ (`predict`, `predict_with_reasons`); not yet wired into `main.py` (A2) | age + interval, gender label, expression |
| 5 | Identity recognition | `src/identity.py` — `ArcFaceEmbedder`, `IdentityGallery` (cosine, threshold 0.4 default) | `Embedding`, name or "Unknown" |
| 6 | UI | `main.py` — OpenCV overlay + keyboard controls | annotated stream |
| 7 | Runtime monitoring | `src/monitor.py` — `RuntimeMonitor` (per-module ms, FPS, latency, CPU, RAM) | stats / `results/runtime_stats.json` |

### Data contract (`src/data_types.py`)

`Frame(image, timestamp, frame_idx, fps)` · `Detection(bbox[x1,y1,x2,y2], confidence, landmarks (5,2)|None)` · `FaceCrop(image, size, detection, aligned, laplacian_var)` · `Embedding(vector (512,) L2-norm, face_crop)` · `AttributePrediction(age, age_range, gender, gender_conf, expression, expression_probs, uncertain)`.

- Images BGR uint8. Coordinates in original-frame pixels.
- Don't change these dataclasses without telling the other member. M4 must return `AttributePrediction` exactly as defined, and set `uncertain=True` when any output falls below its confidence threshold.
- Crops: 112×112 ArcFace template. M4 takes the **same** 112 ArcFace crop and converts it internally with `to_attr_crop` (fixed similarity → AffectNet template, scale 1.21). No 224 aligner needed; the contract does not change.
- `AttributePrediction.age_range` = uncertainty interval μ ± k·σ (k calibrated on UTKFace `val`). Tell A.
- `FaceCrop.aligned=False` means a plain bbox crop (no landmarks). `laplacian_var < 50` means a blurry crop. M4 can use both to mark predictions as uncertain.

## Development stages (PDF §9)

1. Stage 1 — M1+M2+M3 ✅
2. Stage 2 — M4 attributes ← **current (B): B6 hand-off to A**; model trained + exported ✅; `src/attributes.py` ✅ (2026-11-27); data contract ✅
3. Stage 3 — M5 identity gallery ✅ (enrol/remove/list in app)
4. Stage 4 — optimisation + evaluation: WIDER ✅, runtime ✅, baseline age/gender ✅, M4 evals ✅, identity eval pending data
5. Stage 5 — final UI polish, README, report, demo video

## Current state (2026-11-26, end of day)

- **WIDER FACE val** (3 226 images, IoU ≥ 0.5, VOC 11-pt AP, CPU): SCRFD AP 0.363 (10.9 ms/img) vs MediaPipe 0.171 (7.5 ms/img). Raw data in `results/pr_data*.json` and `pr_curve_*.png`.
- **Runtime** (`results/runtime_stats.json`, without M4): ~20.7 FPS, 34.7 ms latency, ~291 MB.
- **Identity eval:** scripts ready; needs `data/identity_eval/<Person>/{enrol,val,test}/` (not collected).
- **`FaceAligner` bug fixed by B (2026-11-26):** `warpAffine` was applied in the wrong direction (black crops). Git has no commits yet → the fixed file must be sent to A.
- **M4 plan (professor feedback, 2026-11-26):** one multi-task model trained by us. ResNet-18 ImageNet; shared stem + layer1–3; 3 copies of `layer4` + GAP + FC → age 10 (8 decades + μ + log σ²), gender 2, expression 8. Phase 1 UTKFace (age + gender); phase 2 AffectNet (expression; shared + other heads frozen and in `.eval()`). `genderage` (buffalo_l) is only the **baseline**.
- **M4 done:**
  - B1 baseline `genderage` (pad 0.1, chosen on val): UTKFace `test` MAE 9.55, gender macro-F1 0.853; FG-NET MAE 16.66 → `results/age_gender*/`.
  - B2 data: AffectNet (Kaggle) is **not** in the ArcFace template → attributes use the AffectNet template (`to_attr_crop`). 26 800 crops in `data/crops112/{utkface,btfer/<Class>,fgnet}/` + `manifest.csv` (10 failures, none in `test`). Train filter `det_score ≥ 0.5`. Random black borders as augmentation.
  - AffectNet folders: 0 anger · 1 disgust · 2 fear · 3 happy · 4 sad · 5 surprise · 6 neutral · 7 contempt. BTFER folders are alphabetical → map **by name** (→ 0, 1, 2, 3, 6, 4, 5).
  - D8: cross-dataset (BTFER) argmax over `logits[:, :7]` + report % that would fall in contempt.
  - B3 (`train_multitask.py`): `models/attributes/multitask.onnx` (112 MB, not in git). Input float32 (N,3,112,112) **BGR 0–255**, normalisation inside the graph (D10). Outputs `age` [N,10] (8 decades + μ + log σ², age/100), `gender` [N,2] (0 = Male), `expression` [N,8]. k = 1.621. ~4 ms/face CPU. Config: `results/multitask/config.json`.
  - B4 (test run once): UTKFace `test` MAE 4.81 (baseline 9.55), gender macro-F1 0.929 (0.853), interval coverage 80.2 %; FG-NET MAE 7.73 (16.66), coverage 51.5 %; expression macro-F1 intra 0.492 (AffectNet `test`, 8 cl.), cross 0.626 (BTFER, 7 cl.). Scripts: `eval_age_gender.py --model multitask`, `eval_expression.py`.
  - D11 uncertainty thresholds (chosen on val): expression conf < 0.50, gender conf < 0.80, interval width 2kσ > 25 years, plus `laplacian_var < 50` / `aligned=False`.
- B5 (2026-11-27): `src/attributes.py` reproduces `predictions.csv` exactly (Δ = 0); 4.2 ms/1 face, ~2.7 ms/face batched. k + D11 thresholds are module constants (D12). `eval_expression.py` now merges all `<set>/metrics.json` into `summary.json` (`--summary-only` rebuilds without running; done, all 4 sets restored).
- **M4 next:** B6 hand-off to A (send `attributes.py`, `multitask.onnx`, fixed `face_alignment.py`) → B7 report text. Details in `docs/handover_B5.md`.
- **Datasets in `data/`:** `UTKFace/` (23 708, labels `age_gender_race_datetime`, gender 0 = Male), `AffectNet/{train,val,test}/0..7` (112 px), `BTFER/<7 classes>`, `FGNET/`. WIDER FACE not local. Split: `splits/utkface_split.csv` (70/15/15, seed 42).
- **Environment:** always use `.venv` (Python 3.11, torch + CUDA, `timm`, RTX 5060 Ti). onnxruntime is CPU only. No `onnxscript`: ONNX export uses `dynamo=False`.
- **Report:** `report/relatorio.tex` (PT). Missing: M4 section (now single, multi-task; numbers ready in Ponto de Situação §3.5–3.7), identity results, intro, conclusion.

## Running

**Do not run project scripts (training, evaluation, data prep, the app, smoke tests) unless the user explicitly says to.** Write or edit the code, then tell the user the exact command and wait. Reading files and quick read-only checks (listing folders, counting files) are fine.

```bash
python main.py                         # webcam, SCRFD 640px, conf 0.5, 112 crops
python main.py --identity              # + identity (gallery/gallery.npz/.json)
python main.py --source video.mp4      # video file
python main.py --detector mediapipe    # light alternative
python main.py --det-size 320 --cpu    # faster / force CPU
python main.py --benchmark             # timing, no window

python eval_detection.py --cpu --plot results/pr_curve_scrfd.png   # needs data/wider_face/
python eval_identity.py --cpu --plot results/identity_eval.png     # needs data/identity_eval/
python calibrate_threshold.py --results results/identity_eval.json
```

Keys: Q/ESC quit · SPACE pause · C crops · S save · M monitor · I identity on/off · E enrol (5 frames, name in terminal) · R remove · L list · T timing.

SCRFD + ArcFace weights are downloaded automatically by `insightface` to `~/.insightface/models/buffalo_sc/`. They are non-commercial: never copy them into the repo.

## PDF rules (do not violate)

- Inference 100% local. Never send frames, crops or embeddings to the cloud or to APIs.
- **Identity threshold:** must be calibrated on a **separate validation** split, never on the test results (§4.6).
- **Expression eval (§4.5):**
  - Intra-dataset: AffectNet official split, no shared images.
  - Cross-dataset: BTFER, with no retraining, on the shared classes only. AffectNet has 8 classes (incl. contempt), so drop contempt to get 7.
  - Report accuracy, **balanced accuracy**, macro P/R/F1, per-class recall and confusion matrix for **both** evaluations.
- **Age:** MAE (+RMSE), by age group. Show a rounded value or an interval.
- **Gender:** per-class P/R/F1 + confusion matrix, not accuracy alone.
- **Attributes:** discuss annotation limits, uncertainty and demographic differences (UTKFace race labels allow this). Low-confidence outputs must be hidden or marked uncertain.
- **Wording (UI, code, report):** "apparent age", "dataset-defined gender label", "visible expression". Never "emotion" or "the person's gender".
- **Required system tests (§6.2):**
  - 1 person and several people in the scene.
  - People entering and leaving the field of view.
  - Changes in pose, distance and lighting.
  - 2+ enrolled people at the same time.
  - An unenrolled person shown as "Unknown".
- **Deliverables (§10):** runnable app; README; model refs + licences; report; demo video showing multiple faces, overlays, ID matches and Unknown rejection.

## Known issues / to fix

- `.gitignore` (updated 2026-11-27) covers `data/`, `docs/`, model weights (`models/*`, `*.onnx`, `*.pt`), `gallery/`, `recordings/`, `*.npz`, saved frames/crops, videos (`*.mp4` …), all of `results/`, `.venv*/`, `__pycache__/`, `.env`, LaTeX aux files. Embeddings are biometric data and must never be committed (§13). A custom `--gallery` path outside `gallery/` leaves its `.json` (names) unignored.
- `calibrate_threshold.py` picks the threshold from the same `test/` images it reports on. Add a `val/` folder per person (or split `test/`) before reporting identity numbers.
- `requirements.txt` is unpinned. Pin versions before submission and add the M4 deps (e.g. torch/timm or onnx models).
- Default Python on this machine is 3.14 (Anaconda). Use a 3.10–3.12 venv for `insightface`/`mediapipe` compatibility.
- **Non-ASCII path ("2º Ano"):** `cv2.imread`/`imwrite` fail on absolute paths. Use relative paths, or `cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)` / `cv2.imencode(...)[1].tofile(p)`.

## Evaluation outputs

Every number in the report must come from a script that writes JSON/CSV/PNG to `results/`. Use fixed seeds and saved splits. State the hardware for every timing (CPU only so far).

## Model workflow

| Role | Model | Used for |
| --- | --- | --- |
| Builder | Sonnet (main session) | Reads scouted files, edits; runs smoke tests only when the user says so |
| Scouts | Haiku subagents | Read-only searches, scoped to the current phase |
| Advisor | Opus (`/advisor`) | Decision points only; never writes code |

Start with `claude --model sonnet`, then enable the advisor once with `/advisor`.

- **Scouts (`Explore` / `caveman:cavecrew-investigator`):** read-only. They return short summaries and run in parallel. For a single known file, just read it.
- **Builder:** all edits happen in the main session. Make small, targeted edits and propose a smoke test (command only) before moving to the next stage; run it only when the user says so. Diffs: caveman + ponytail.
- **Advisor:** call it only between major stages, when stuck (same error twice), or before declaring done. Never mid-stage for routine work.

## Context hygiene

- `/clear` after a stage's smoke test passes. `/compact` past ~50 turns.
- At each stage end, record in memory: stage done, and what blocks the next one.
- Keep this file short. It loads every session.

## Report

- Don't edit `report/relatorio.tex` unless explicitly asked. Draft the text in the session instead.
- Keep the report concise and results-first. Every number comes with its context (dataset, split, n, hardware).

## Ethical constraints (PDF §13)

- Gallery of < 20 consenting volunteers; no bystanders or public photos. Deletion with `R`, or by deleting `gallery/`.
- Don't keep raw video or enrolment images longer than needed.
- Expression = visible facial configuration, NOT internal emotional state.
- Gender label = dataset-defined category, NOT gender identity.
- Not for surveillance, access control, attendance or disciplinary decisions.

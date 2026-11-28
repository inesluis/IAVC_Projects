# Assignment 3 — Real-Time Facial Analysis and Identity Recognition

Local laptop application: webcam or video → face detection → alignment → apparent age,
dataset-defined gender label and visible expression → identity (small gallery) or "Unknown"
→ overlay with FPS, latency, CPU and memory. All inference runs locally; nothing is sent to
external services.

## 1. Installation

Tested with **Python 3.11** on Windows 11 (CPU inference: AMD Ryzen 7 8700F; training: NVIDIA RTX 5060 Ti).
Use **Python 3.10–3.12**: `insightface` and `mediapipe` do not install on 3.13+.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

- On Windows, `insightface` may need the Microsoft C++ Build Tools to compile.
- `requirements.txt` lists the tested versions in comments. `torch`, `torchvision`, `timm` and `onnx`
  are only needed to train/export the attribute model; the app itself runs with `onnxruntime` (CPU).
  The torch index is CUDA 12.8 (needed for RTX 50-series GPUs); the same wheels run on CPU.

## 2. Model acquisition

Model weights are **not** in the repository or the submission (licence terms, see §8). Details for every
file are in [`models/README.md`](models/README.md).

| Model | Used by | How to obtain |
|-------|---------|---------------|
| SCRFD-500MF + ArcFace MobileFaceNet (`buffalo_sc`, ~16 MB) | App: detection (M2) + identity (M5) | Downloaded automatically by `insightface` on first run to `~/.insightface/models/buffalo_sc/` |
| MediaPipe BlazeFace (`.tflite`) | App: `--detector mediapipe` | Downloaded automatically on first use |
| Multi-task ResNet-18 → `models/attributes/multitask.onnx` (112 MB) | App: attributes (M4) | Trained by us. Copy the file into `models/attributes/`, or re-train it (§5) |
| `buffalo_l` (`det_10g.onnx`, `genderage.onnx`) → `models/buffalo_l/` | Crop preparation, age/gender **baseline**, `python -m src.attributes` test | Download `buffalo_l.zip` from [InsightFace v0.7 releases](https://github.com/deepinsight/insightface/releases/tag/v0.7) and unzip into `models/buffalo_l/` |

## 3. Running the application

```bash
python main.py                              # webcam 0, detection + alignment only
python main.py --attributes                 # + apparent age, gender label, visible expression
python main.py --identity                   # + identity recognition
python main.py --attributes --identity      # full pipeline
python main.py --source video.mp4           # video file instead of webcam
python main.py --detector mediapipe         # lighter detector
python main.py --det-size 320 --cpu         # faster detection / force CPU
python main.py --benchmark                  # per-frame timing, no window
```

### Configuration (command-line options and defaults)

| Option | Default | Meaning |
|--------|---------|---------|
| `--source` | `0` | Webcam index or video file path |
| `--detector` | `scrfd` | `scrfd` or `mediapipe` |
| `--det-size` | `640` | Detector input size (px) |
| `--conf` | `0.5` | Detection confidence threshold |
| `--crop-size` | `112` | Aligned crop size (ArcFace template) |
| `--gallery` | `gallery/gallery` | Gallery path prefix (`.npz` + `.json`) |
| `--threshold` | `0.4` | Cosine similarity threshold for an identity match |
| `--cpu` | off | Force CPU for SCRFD/ArcFace |

Attribute uncertainty settings are constants in [`src/attributes.py`](src/attributes.py), chosen on the
UTKFace / AffectNet validation splits. A prediction is marked uncertain (`?`, different colour) when:
expression confidence < 0.50, gender-label confidence < 0.80, age interval width > 25 years
(interval = μ ± k·σ, k = 1.621 for 80 % coverage on UTKFace val), the crop is blurry
(Laplacian variance < 50), or the face could not be aligned.

### Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `SPACE` | Pause / Resume |
| `C` | Toggle aligned crop panel |
| `S` | Save current frame + crops as PNG |
| `M` | Toggle runtime monitor overlay |
| `A` | Toggle attribute module on/off (requires `--attributes`) |
| `I` | Toggle identity module on/off (requires `--identity`) |
| `E` | Enrol identity — collects 5 frames, name typed in the terminal |
| `R` | Remove one identity from the gallery (name typed in the terminal) |
| `L` | List gallery identities in the terminal |
| `T` | Print per-frame timing to the terminal |

There is no key to clear the whole gallery: delete the `gallery/` folder (§7).

## 4. Datasets

Datasets are not redistributed. Download them from the sources below (links from the assignment brief, §12)
and place them as shown.

| Dataset | Use | Source | Expected location |
|---------|-----|--------|-------------------|
| WIDER FACE (val + annotations) | Detection evaluation | http://shuoyang1213.me/WIDERFACE/ | `data/wider_face/WIDER_val/images/`, `data/wider_face/wider_face_split/wider_face_val_bbx_gt.txt` |
| UTKFace, aligned & cropped (`*.jpg.chip.jpg`) | Age + gender label: training and evaluation | https://www.kaggle.com/datasets/moritzm00/utkface-cropped | `data/UTKFace/` |
| AffectNet (Kaggle, aligned, 8 classes) | Expression: training + intra-dataset evaluation | https://www.kaggle.com/datasets/yakhyokhuja/affectnetaligned | `data/AffectNet/{train,val,test}/0..7/` |
| BTFER | Expression: cross-dataset evaluation (no retraining) | https://www.kaggle.com/datasets/gipinze/btfer7 | `data/BTFER/<Class>/` |
| FG-NET | Age: external test set | https://www.kaggle.com/datasets/aiolapo/fgnet-dataset | `data/FGNET/images/` |
| Identity photos (volunteers) | Identity evaluation | Collected by the team with consent (§7) | `data/identity_eval/<Person>/{enrol,test}/` |

- AffectNet class folders: 0 anger · 1 disgust · 2 fear · 3 happy · 4 sad · 5 surprise · 6 neutral · 7 contempt.
  BTFER folders are mapped **by name** onto these classes; BTFER has no contempt, so the cross-dataset
  evaluation uses the 7 shared classes.
- The UTKFace train/val/test split (70/15/15, seed 42) is fixed in [`splits/utkface_split.csv`](splits/utkface_split.csv).

## 5. Reproducing the attribute model and evaluations

All scripts write their outputs (CSV/JSON/PNG) to `results/`. Seeds are fixed.

```bash
# --- Face detection (WIDER FACE val, ~15 min on CPU) ---
python eval_detection.py --detector both --cpu --plot results/pr_curve_comparison.png

# --- Attribute model (M4) ---
python check_affectnet_alignment.py              # checks AffectNet crop template -> results/affectnet_alignment/
python prepare_crops.py                          # aligned 112 crops of UTKFace, BTFER, FG-NET -> data/crops112/
python train_multitask.py                        # phase 1 UTKFace + phase 2 AffectNet -> models/attributes/multitask.onnx
                                                 # (~3 min on an RTX 5060 Ti; also writes results/multitask/config.json)

# --- Age + gender label: baseline (InsightFace genderage) vs our multi-task model ---
python eval_age_gender.py --model genderage --dataset utkface    # UTKFace test
python eval_age_gender.py --model genderage --dataset fgnet
python eval_age_gender.py --model multitask --dataset utkface
python eval_age_gender.py --model multitask --dataset fgnet

# --- Visible expression: AffectNet val/test (intra) and BTFER (cross-dataset) ---
python eval_expression.py --sets val test btfer

# --- Quick check of the attribute module on random UTKFace test images or one photo ---
python -m src.attributes --n 8
python -m src.attributes --image photo.jpg
```

`eval_expression.py` reads `results/multitask/config.json`, which `train_multitask.py` writes.

## 6. Identity evaluation

```bash
# 1) Choose the threshold on a separate validation set (same folder layout as data/identity_eval/)
python eval_identity.py --data data/identity_val --gallery results/tmp/gallery_val --threshold 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 --cpu
python calibrate_threshold.py                    # -> results/threshold_calibration.json

# 2) Report Rank-1 / FAR / FRR on the test photos with that fixed threshold
python eval_identity.py --data data/identity_eval --gallery results/tmp/gallery_test --threshold <t> --cpu --plot results/identity_eval.png
```

- People with an `enrol/` folder are enrolled; people with only `test/` act as impostors (they should be "Unknown").
- The threshold must never be chosen on the test photos (brief §4.6). `calibrate_threshold.py --sweep`
  re-runs the evaluation on `--data`, so only use it with the validation folder.
- Always pass `--gallery`: the default (`gallery/gallery`) overwrites the app's gallery.
- Both runs write `results/identity_eval.json`; the second run replaces the first.

Batch enrolment for the app (reads `data/identity_eval/*/enrol/`):

```bash
python enrol_from_folder.py [--data data/identity_eval] [--gallery gallery/gallery] [--cpu]
```

## 7. Identity gallery — consent and deletion

**Who can be enrolled.** Only consenting volunteers (fewer than 20). No bystanders,
and no photos taken from the internet or social media. Each volunteer reads and signs
the consent form in [`consent/consent_form.md`](consent/consent_form.md) before any
capture. Signed forms are kept by the team, outside the repository.

**What is stored.** One 512-d ArcFace embedding per person (mean template) and a
name or pseudonym, in `gallery/gallery.npz` + `gallery/gallery.json`. The app stores
no images. The photos in `data/identity_eval/` are used only for the evaluation and are
deleted after the assignment is graded. Everything stays on the local laptop and is
excluded from git (`.gitignore`). Nothing is sent to cloud services. No gallery data,
photos or names are included in the submission; the report uses pseudonyms.

**Enrolment.** In the app, press `E` (5 frames, name typed in the terminal), or
batch-enrol from folders with `python enrol_from_folder.py`.

**Deletion.**
- One person: press `R` in the app and type the name.
- Whole gallery: delete the `gallery/` folder.
- Evaluation photos: delete `data/identity_eval/<Person>/`.

A volunteer can withdraw at any time, without giving a reason, and their data is
deleted on request.

**Use.** Classroom demonstration only. Not for surveillance, access control,
attendance or disciplinary decisions.

## 8. Model references and licences

| Model / data | Source | Licence / terms |
|--------------|--------|-----------------|
| SCRFD (`buffalo_sc`, `buffalo_l` detectors) | [InsightFace](https://github.com/deepinsight/insightface) — Guo et al., ICLR 2022 | Non-commercial research only; do not redistribute |
| ArcFace MobileFaceNet embedder (`buffalo_sc`) | [InsightFace](https://github.com/deepinsight/insightface) — Deng et al., CVPR 2019 | Non-commercial research only; do not redistribute |
| `genderage` (`buffalo_l`) — baseline only, not used in the app | [InsightFace](https://github.com/deepinsight/insightface) | Non-commercial research only; do not redistribute |
| MediaPipe Face Detector (BlazeFace) | [Google MediaPipe](https://github.com/google/mediapipe) | Apache 2.0 |
| ResNet-18 ImageNet weights (backbone of our model) | `torchvision` (`ResNet18_Weights.IMAGENET1K_V1`) — He et al., CVPR 2016 | Code BSD-3; weights under ImageNet terms (non-commercial research) |
| Multi-task ResNet-18 (apparent age, gender label, visible expression) | Trained by the team on UTKFace + AffectNet (`train_multitask.py`) | Academic, non-commercial use only (inherits ImageNet, UTKFace and AffectNet terms); not redistributed |
| UTKFace · AffectNet · BTFER · FG-NET · WIDER FACE | See §4 | Research / academic use; not redistributed |

## 9. Known limitations

- **Small faces:** SCRFD at 640 px misses many small faces (height < 32 px, 67 % of WIDER FACE val faces).
  `--det-size 1280` improves small-face recall at the cost of speed.
- **MediaPipe:** mouth corners are approximated, so alignment is worse than with SCRFD, which affects identity matching.
- **Identity threshold:** the default 0.4 is not yet calibrated on our volunteers. Re-calibrate on a
  validation set (§6) for any new gallery.
- **Blur check:** the Laplacian variance threshold (50) is a rough proxy and can flag valid low-light crops as uncertain.
- **Speed:** inference is CPU-only (`onnxruntime`). Each enabled module adds per-face cost, so FPS drops
  with the number of faces; measured values are in `results/runtime_stats.json` (`--benchmark`).
- **Apparent age:** trained on UTKFace, whose labels are noisy and whose age groups are imbalanced. On UTKFace
  test the MAE is 1.8–4.1 years below 30 and 5.2–7.5 years from 30 on, and faces aged 70+ are
  underestimated. The uncertainty interval does not transfer well to another dataset: it covers 80 % of
  UTKFace test faces but only 52 % on FG-NET (MAE 7.7 years). Results by ethnicity are in
  `results/age_gender_multitask/by_ethnicity.csv`.
- **Gender label:** binary dataset-defined categories (UTKFace). It does not represent gender identity.
  Macro-F1 is 0.90 for the Asian and "Others" groups and 0.93–0.94 for the White, Black and Indian groups (UTKFace test).
- **Visible expression:** AffectNet labels are ambiguous. The most frequent confusions are fear → surprise,
  contempt → happy and anger/sad → neutral (AffectNet test, macro-F1 0.49 over 8 classes; BTFER 0.63 over 7).
  Webcam conditions were only tested qualitatively. The output is a visible facial configuration, not an
  emotional state.
- **Not implemented:** face tracking and temporal identity association (excluded by the brief, §1), so
  predictions can flicker from frame to frame.

## 10. Project structure

```
main.py                    # Pipeline entry point + UI (M6)
src/
  data_types.py            # Frame, Detection, FaceCrop, Embedding, AttributePrediction
  video_acquisition.py     # M1 — VideoSource
  face_detection.py        # M2 — SCRFDDetector, MediaPipeFaceDetector
  face_alignment.py        # M3 — FaceAligner (ArcFace 5-point template, 112×112)
  attr_alignment.py        # ArcFace → AffectNet crop template (used by M4)
  attributes.py            # M4 — AttributeEstimator (apparent age, gender label, visible expression)
  identity.py              # M5 — ArcFaceEmbedder, IdentityGallery
  monitor.py               # M7 — RuntimeMonitor
check_affectnet_alignment.py  # AffectNet crop template check
prepare_crops.py           # Aligned 112 crops for UTKFace / BTFER / FG-NET
train_multitask.py         # Training + ONNX export of the multi-task attribute model
eval_detection.py          # WIDER FACE evaluation (SCRFD + MediaPipe)
eval_age_gender.py         # Age / gender label evaluation (UTKFace, FG-NET; baseline vs multi-task)
eval_expression.py         # Expression evaluation (AffectNet intra, BTFER cross-dataset)
eval_identity.py           # Identity Rank-1 / FAR / FRR evaluation
calibrate_threshold.py     # Identity threshold calibration
enrol_from_folder.py       # Batch enrolment from data/identity_eval/*/enrol/
splits/utkface_split.csv   # Fixed UTKFace train/val/test split
consent/consent_form.md    # Consent form for identity volunteers
models/                    # Model weights (local only, see models/README.md)
data/                      # Datasets (local only, see §4)
gallery/                   # Saved gallery (created on first enrolment; local only)
results/                   # Evaluation outputs (plots, CSV, JSON)
```

## 11. Ethical constraints (brief §13)

- Local inference only. No frames, crops or embeddings are sent to external services.
- Identity gallery: consenting volunteers only (fewer than 20); deletion with `R` or by deleting `gallery/`.
- Expression = visible facial configuration, not internal emotional state.
- Gender label = dataset-defined category, not gender identity.
- Age = apparent age, shown as an interval.
- Not for surveillance, access control, attendance or disciplinary decisions.

# Assignment 3 — Real-Time Facial Analysis and Identity Recognition

Laptop-based application: webcam → face detection → alignment → identity recognition.  
Age/gender/expression (Module 4) integrated when available from partner.

## Requirements

Python 3.10+. Install dependencies:

```bash
pip install -r requirements.txt
```

Models download automatically on first run:
- **SCRFD** (face detection) → `~/.insightface/models/buffalo_sc/`
- **ArcFace** (identity) → same location, ~20 MB total

## Running

```bash
# Basic — webcam, detection + alignment only
python main.py

# With identity recognition
python main.py --identity

# Video file input
python main.py --source video.mp4

# Lightweight detector (no download needed)
python main.py --detector mediapipe

# Faster (smaller detection window)
python main.py --det-size 320

# Force CPU (no CUDA warning)
python main.py --cpu

# Per-frame timing benchmark (no window)
python main.py --benchmark
```

## Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `SPACE` | Pause / Resume |
| `C` | Toggle aligned crop panel |
| `S` | Save current frame + crops as PNG |
| `M` | Toggle runtime monitor overlay |
| `I` | Toggle identity module on/off (runtime) |
| `E` | Enrol identity — collects 5 frames, prompts name in terminal |
| `R` | Remove identity from gallery (prompts name) |
| `L` | List gallery identities in terminal |
| `T` | Print per-frame timing to terminal |

## Evaluation scripts

```bash
# Face detection on WIDER FACE val set (~15 min on CPU)
python eval_detection.py --cpu --plot results/pr_curve_scrfd.png

# Identity evaluation (requires data/identity_eval/ — see below)
python eval_identity.py --cpu --plot results/identity_eval.png

# Threshold calibration from identity eval results
python calibrate_threshold.py --results results/identity_eval.json
```

## Identity gallery setup

```
data/identity_eval/
  PersonA/
    enrol/   ← 5-10 photos for gallery template (varied pose, light)
    test/    ← 5-10 separate test photos (never used in enrolment)
  PersonB/
    enrol/
    test/
```

Gallery is saved to `gallery/gallery.npz` + `gallery/gallery.json`.  
Delete both files to clear the gallery (deletion mechanism per §13).

## Project structure

```
src/
  data_types.py       # Frame, Detection, FaceCrop, Embedding, AttributePrediction
  video_acquisition.py  # Module 1 — VideoSource
  face_detection.py     # Module 2 — SCRFDDetector, MediaPipeFaceDetector
  face_alignment.py     # Module 3 — FaceAligner
  identity.py           # Module 5 — ArcFaceEmbedder, IdentityGallery
  monitor.py            # Module 7 — RuntimeMonitor
main.py                 # Pipeline entry point (Stages 1–3)
eval_detection.py       # WIDER FACE evaluation
eval_identity.py        # Identity Rank-1 / FAR / FRR evaluation
calibrate_threshold.py  # Threshold calibration from eval results
data/
  wider_face/           # WIDER FACE val split (download separately)
  identity_eval/        # Per-person enrol/ and test/ photos (create manually)
gallery/                # Saved gallery (auto-created on first enrolment)
results/                # Evaluation outputs (plots, JSON stats)
```

## Known limitations

- **Small faces**: SCRFD@640px recall drops sharply for faces with height < 32 px (67% of WIDER FACE val). Increase `--det-size 1280` for better small-face recall at the cost of speed.
- **MediaPipe landmarks**: mouth corners are approximated; alignment quality lower than SCRFD for downstream identity matching.
- **Identity threshold**: default 0.4 calibrated on a small gallery. Re-calibrate with `calibrate_threshold.py` for different gallery compositions.
- **Blur detection**: Laplacian variance threshold (50) is a rough proxy; may flag valid crops in low-light as uncertain.
- **CPU-only**: no GPU available; identity module adds ~15–30 ms per face per frame.

## Ethical constraints (PDF §13)

- Local inference only. No frames, crops or embeddings transmitted to external services.
- Identity gallery: consent-based, fewer than 20 volunteers, deletion via `R` key or deleting `gallery/` folder.
- Expression labels = visible facial configuration, not internal emotional state.
- Gender labels = dataset-defined categories, not gender identity.
- Not for use in surveillance, access control, attendance or disciplinary decisions.

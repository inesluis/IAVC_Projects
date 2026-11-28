# M4 — Attribute estimation (own multitask model)
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .attr_alignment import to_attr_crop
from .data_types import AttributePrediction

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "attributes" / "multitask.onnx"

ATTR_SIZE = 112
GENDER_LABELS = ["Male", "Female"]                       # UTKFace labels
EXPRESSION_LABELS = ["anger", "disgust", "fear", "happy",
                     "sad", "surprise", "neutral", "contempt"]
N_DECADES = 8

# Age decoding — same as train_multitask.py / eval_age_gender.py
AGE_SCALE = 100.0
AGE_MIN, AGE_MAX = 0.0, 120.0
LOGVAR_MIN, LOGVAR_MAX = -10.0, 5.0

# k for interval μ ± k·σ: 80th percentile on UTKFace val
# (results/multitask/config.json → age_interval.k)
AGE_K = 1.6211273097945247

# "Uncertain" thresholds (D11, chosen on validation set).
EXPR_MIN_CONF = 0.50
GENDER_MIN_CONF = 0.80
AGE_MAX_WIDTH = 25.0       # years, width 2kσ
BLUR_MIN_LAPVAR = 50.0

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

# M4: apparent age (+ interval), dataset gender label and
# visible expression, in a single ONNX *batch* per frame (CPU).
class AttributeEstimator:

    def __init__(self, model_path=DEFAULT_MODEL, k=AGE_K,
                 expr_min_conf=EXPR_MIN_CONF, gender_min_conf=GENDER_MIN_CONF,
                 age_max_width=AGE_MAX_WIDTH, blur_min_lapvar=BLUR_MIN_LAPVAR):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Falta o modelo de atributos {self.model_path}. O multitask.onnx "
                "(112 MB) não vai pelo git: copiar para models/attributes/.")
        self.k = k
        self.expr_min_conf = expr_min_conf
        self.gender_min_conf = gender_min_conf
        self.age_max_width = age_max_width
        self.blur_min_lapvar = blur_min_lapvar

        # via bytes: project path contains "º" (non-ASCII)
        self.session = ort.InferenceSession(self.model_path.read_bytes(),
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    # ------------------------------------------------------------------
    # Public API

    # One AttributePrediction per crop, in the same order.
    def predict(self, face_crops):
        preds = []
        for pred, reasons in self.predict_with_reasons(face_crops):
            preds.append(pred)
        return preds

    # Like predict, but also returns "uncertain" reasons
    # ("expression", "gender", "age", "blur", "unaligned"); empty list =
    # all attributes above thresholds.
    def predict_with_reasons(self, face_crops):
        if len(face_crops) == 0:
            return []
        x = self.to_batch(face_crops)
        raw = self.infer(x)
        results = []
        for i in range(len(face_crops)):
            results.append(self.make_prediction(raw, i, face_crops[i]))
        return results

    # ------------------------------------------------------------------
    # Internal steps

    # ArcFace crops → AffectNet template → float32 (N, 3, 112, 112)
    # BGR 0–255 (unnormalised: normalisation is inside ONNX).
    def to_batch(self, face_crops):
        imgs = []
        for fc in face_crops:
            imgs.append(to_attr_crop(fc.image, ATTR_SIZE))
        x = np.stack(imgs)              # (N, 112, 112, 3)
        x = x.transpose(0, 3, 1, 2)     # (N, 3, 112, 112)
        return x.astype(np.float32)

    # Run ONNX and decode, vectorised.
    def infer(self, x):
        age, gender, expr = self.session.run(["age", "gender", "expression"],
                                             {self.input_name: x})
        mu = np.clip(age[:, N_DECADES] * AGE_SCALE, AGE_MIN, AGE_MAX)
        logvar = np.clip(age[:, N_DECADES + 1], LOGVAR_MIN, LOGVAR_MAX)
        sigma = np.exp(0.5 * logvar) * AGE_SCALE
        return {"mu": mu, "sigma": sigma,
                "gender_prob": softmax(gender), "expr_prob": softmax(expr)}

    # List of "uncertain" reasons for one face (D11).
    def uncertain_reasons(self, expr_conf, gender_conf, width, face_crop):
        reasons = []
        if expr_conf < self.expr_min_conf:
            reasons.append("expression")
        if gender_conf < self.gender_min_conf:
            reasons.append("gender")
        if width > self.age_max_width:
            reasons.append("age")
        if face_crop.laplacian_var < self.blur_min_lapvar:
            reasons.append("blur")
        if not face_crop.aligned:
            reasons.append("unaligned")
        return reasons

    # AttributePrediction for face i + "uncertain" reasons.
    def make_prediction(self, raw, i, face_crop):
        mu = float(raw["mu"][i])
        half = self.k * float(raw["sigma"][i])

        g_prob = raw["gender_prob"][i]
        g = int(g_prob.argmax())
        g_conf = float(g_prob[g])

        e_prob = raw["expr_prob"][i]
        e = int(e_prob.argmax())
        e_conf = float(e_prob[e])

        expr_probs = {}
        for j in range(len(EXPRESSION_LABELS)):
            expr_probs[EXPRESSION_LABELS[j]] = float(e_prob[j])

        reasons = self.uncertain_reasons(e_conf, g_conf, 2 * half, face_crop)

        # floor/ceil: integer interval is never narrower than μ ± kσ
        lo = max(0, math.floor(mu - half))
        hi = math.ceil(mu + half)

        pred = AttributePrediction(
            age=float(round(mu)),
            age_range=(lo, hi),
            gender=GENDER_LABELS[g],
            gender_conf=g_conf,
            expression=EXPRESSION_LABELS[e],
            expression_probs=expr_probs,
            uncertain=len(reasons) > 0,
        )
        return pred, reasons

    def __repr__(self):
        return (f"AttributeEstimator({self.model_path.name}: idade aparente "
                f"μ ± {self.k:.3f}σ, rótulo de género do dataset, expressão visível "
                f"(8 cl.); incerto se expr < {self.expr_min_conf}, género < "
                f"{self.gender_min_conf}, 2kσ > {self.age_max_width} anos, "
                f"laplacian_var < {self.blur_min_lapvar} ou sem alinhamento)")

# ---------------------------------------------------------------------------
# Quick test:  python -m src.attributes [--n 8] [--image photo.jpg]
# ---------------------------------------------------------------------------

def _imread(path):
    import cv2
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img

def _load_detector():
    from insightface.model_zoo.scrfd import SCRFD
    det = SCRFD(model_file=str(ROOT / "models" / "buffalo_l" / "det_10g.onnx"))
    det.prepare(-1, input_size=(320, 320), det_thresh=0.3)    # = prepare_crops.py
    return det

# All faces in the image, as Detection.
def _detect_all(det, img):
    from .data_types import Detection
    boxes, kpss = det.detect(img, input_size=(320, 320))
    dets = []
    if boxes is None or kpss is None:
        return dets
    for i in range(len(boxes)):
        dets.append(Detection(bbox=boxes[i, :4].astype(np.float32),
                              confidence=float(boxes[i, 4]),
                              landmarks=kpss[i].astype(np.float32)))
    return dets

def _best_detection(dets):
    best = dets[0]
    for d in dets:
        if d.confidence > best.confidence:
            best = d
    return best

# N images from UTKFace test, same pipeline as prepare_crops.py
# (padding → SCRFD-10GF → FaceAligner(112)). Returns crops and
# matching rows from predictions.csv.
def _utkface_crops(det, aligner, n):
    import cv2
    import pandas as pd
    from .data_types import Frame

    pred_csv = pd.read_csv(ROOT / "results" / "age_gender_multitask" / "predictions.csv")
    man = pd.read_csv(ROOT / "data" / "crops112" / "manifest.csv")
    pad_of = dict(zip(man["dst"], man["pad_used"]))
    rows = pred_csv[(pred_csv["split"] == "test") & pred_csv["detected"]]
    rows = rows.sample(n=n, random_state=42)

    crops, keep = [], []
    for _, r in rows.iterrows():
        img = _imread(ROOT / "data" / "UTKFace" / r["file"])
        h, w = img.shape[:2]
        pad = pad_of.get("utkface/" + r["file"], 0.1)
        p = int(round(pad * max(h, w)))
        padded = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT)
        dets = _detect_all(det, padded)
        if len(dets) == 0:
            print(f"  sem deteção: {r['file']}")
            continue
        crops.append(aligner.align(Frame(padded, 0.0, 0, 0.0), _best_detection(dets)))
        keep.append(r)
    return crops, pd.DataFrame(keep)


def _jpeg(img):
    import cv2
    buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

# (a) AffectNet crop via same JPEG q95 as saved in
# data/crops112 → should match CSV to ~1e-4.
def _check_reproduction(est, crops, ref):
    imgs = []
    for fc in crops:
        imgs.append(_jpeg(to_attr_crop(fc.image, ATTR_SIZE)))
    x = np.stack(imgs).transpose(0, 3, 1, 2).astype(np.float32)
    raw = est.infer(x)

    genders = []
    for i in raw["gender_prob"].argmax(1):
        genders.append(GENDER_LABELS[i])
    d_mu = np.abs(raw["mu"] - ref["age_pred"].to_numpy()).max()
    d_sig = np.abs(raw["sigma"] - ref["age_sigma"].to_numpy()).max()
    d_gc = np.abs(raw["gender_prob"].max(1) - ref["gender_conf"].to_numpy()).max()
    same_g = np.mean(np.array(genders) == ref["gender_pred"].to_numpy())

    print(f"\n1a) reprodução com JPEG (n={len(crops)}): máx |Δμ| = {d_mu:.2e} anos, "
          f"máx |Δσ| = {d_sig:.2e}, máx |Δconf género| = {d_gc:.2e}, "
          f"género igual em {same_g:.0%}")
    if d_mu < 1e-2 and same_g == 1:
        print("    → OK")
    else:
        print("    → ATENÇÃO: não reproduz o CSV")

# (b) direct predict() (no JPEG) → differs only by JPEG artefact.
def _show_predictions(est, crops, ref):
    print("\n1b) predict() direto (sem JPEG) vs. CSV:")
    print(f"    {'ficheiro':<40} {'real':>4} {'CSV μ':>6} {'idade':>5} "
          f"{'intervalo':>10} {'género':>14} {'expressão':>16}  motivos")
    results = est.predict_with_reasons(crops)
    for i in range(len(results)):
        pred, reasons = results[i]
        r = ref.iloc[i]
        motivos = ",".join(reasons) if reasons else "-"
        e_conf = pred.expression_probs[pred.expression]
        print(f"    {r['file'][:40]:<40} {r['age']:>4} {r['age_pred']:>6.1f} "
              f"{pred.age:>5.0f} {str(pred.age_range):>10} "
              f"{pred.gender:>6} {pred.gender_conf:.2f}/{r['gender_pred'][0]} "
              f"{pred.expression:>9} {e_conf:.2f}  {motivos}")

# Empty list and batch timing (CPU).
def _check_timing(est, crops, reps):
    import platform
    import time

    assert est.predict([]) == [], "lista vazia deve dar lista vazia"
    cpu = platform.processor() or platform.machine()
    print(f"\n2) lista vazia → [] OK. Tempo em CPU ({cpu}), {reps} repetições, "
          f"inclui to_attr_crop + ONNX + descodificação:")
    for n in [1, 2, 4, 8]:
        batch = []
        for i in range(n):
            batch.append(crops[i % len(crops)])
        est.predict(batch)                                  # warmup
        t0 = time.perf_counter()
        for _ in range(reps):
            est.predict(batch)
        ms = (time.perf_counter() - t0) * 1000 / reps
        print(f"    {n} cara(s): {ms:6.2f} ms/batch  ({ms / n:.2f} ms/cara)")

# Optional --image: all faces in one image.
def _check_image(est, det, aligner, path):
    from .data_types import Frame

    img = _imread(path)
    dets = _detect_all(det, img)
    fcs = aligner.align_all(Frame(img, 0.0, 0, 0.0), dets)
    print(f"\n3) {path.name}: {len(fcs)} cara(s)")
    results = est.predict_with_reasons(fcs)
    for j in range(len(results)):
        pred, reasons = results[j]
        top = sorted(pred.expression_probs.items(), key=_second, reverse=True)[:2]
        if reasons:
            estado = "INCERTO: " + ",".join(reasons)
        else:
            estado = "ok"
        print(f"    cara {j}: idade aparente {pred.age:.0f} {pred.age_range} · "
              f"rótulo de género (dataset) {pred.gender} {pred.gender_conf:.2f} · "
              f"expressão visível {top} · lap {fcs[j].laplacian_var:.0f} · {estado}")

def _second(pair):
    return pair[1]

# 1) Reproduce results/age_gender_multitask/predictions.csv on N
# UTKFace test images, same pipeline as prepare_crops.py
# (padding → SCRFD-10GF → FaceAligner(112)):
# (a) AffectNet crop via same JPEG q95 as saved in data/crops112 → should match CSV to ~1e-4;
# (b) direct predict() (no JPEG) → differs only by JPEG artefact.
# 2) Empty list and batch timing (CPU).
# 3) Optional --image: all faces in one image.
def _selftest():
    import argparse
    import sys
    from .face_alignment import FaceAligner

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Teste rápido do M4 (src/attributes.py)")
    ap.add_argument("--n", type=int, default=8, help="imagens do UTKFace test")
    ap.add_argument("--image", type=Path, default=None,
                    help="imagem extra com uma ou mais caras")
    ap.add_argument("--reps", type=int, default=50, help="repetições do tempo")
    args = ap.parse_args()

    est = AttributeEstimator()
    print(est)
    det = _load_detector()
    aligner = FaceAligner(out_size=112)

    crops, ref = _utkface_crops(det, aligner, args.n)
    _check_reproduction(est, crops, ref)
    _show_predictions(est, crops, ref)
    _check_timing(est, crops, args.reps)
    if args.image is not None:
        _check_image(est, det, aligner, args.image)

if __name__ == "__main__":
    _selftest()
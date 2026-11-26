"""
M4 — Estimação de atributos (modelo multi-tarefa próprio)
=========================================================

Uma passagem por frame dá, para cada cara:
  - **idade aparente**: valor (μ) e intervalo de incerteza μ ± k·σ;
  - **rótulo de género do dataset** (UTKFace: "Male" / "Female") + confiança;
  - **expressão visível** (8 classes do AffectNet) + probabilidades.

Não estima a identidade de género da pessoa nem o seu estado emocional: o
género é a categoria atribuída pelos anotadores do UTKFace e a expressão é a
configuração facial visível, com rótulos do AffectNet.

Modelo
------
`models/attributes/multitask.onnx` (`train_multitask.py`): ResNet-18 ImageNet,
parte partilhada (stem + layer1–3) e uma cópia do layer4 + GAP + FC por tarefa.
  - entrada  `input`      float32 (N, 3, 112, 112), **BGR 0–255**; a conversão
                          BGR→RGB e a normalização ImageNet estão dentro do
                          grafo (D10), por isso aqui não se normaliza;
  - saída    `age`        (N, 10) = 8 logits de década + μ + log σ² (idade/100);
             `gender`     (N, 2)  logits, 0 = Male, 1 = Female;
             `expression` (N, 8)  logits, ordem das pastas do AffectNet.

Entrada do módulo
-----------------
Os MESMOS `FaceCrop` de 112 (template ArcFace) que vão para o M5. Cada recorte
passa pela `to_attr_crop` (semelhança fixa → template do AffectNet, D3), que é
exatamente o que o treino viu. Recortes de 224 também funcionam.

Incerteza (D11, limiares escolhidos na validação — Ponto de Situação §3.7)
--------------------------------------------------------------------------
`uncertain = True` se houver pelo menos um motivo:
  "expression"  confiança da expressão < 0,50        (AffectNet val)
  "gender"      confiança do rótulo de género < 0,80 (UTKFace val)
  "age"         largura do intervalo 2kσ > 25 anos   (UTKFace val)
  "blur"        FaceCrop.laplacian_var < 50
  "unaligned"   FaceCrop.aligned == False (a to_attr_crop assume o template ArcFace)
O contrato só tem um booleano; `predict_with_reasons` devolve também os
motivos, para a UI poder esconder só o atributo duvidoso.

k = 1,621 é o percentil 80 de |idade − μ| / σ em UTKFace val: o intervalo
cobre ~80 % das idades no UTKFace test (80,2 %), mas só 51,5 % no FG-NET —
fora do domínio de treino a cobertura é menor.

Uso
---
    from src.attributes import AttributeEstimator
    estimator = AttributeEstimator()                 # carrega o ONNX uma vez
    preds = estimator.predict(face_crops)            # list[AttributePrediction]
    pairs = estimator.predict_with_reasons(face_crops)   # [(pred, ["gender"]), ...]

Teste rápido: `python -m src.attributes` (ver `_selftest`).
"""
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
GENDER_LABELS = ["Male", "Female"]                       # rótulos do UTKFace
EXPRESSION_LABELS = ["anger", "disgust", "fear", "happy",
                     "sad", "surprise", "neutral", "contempt"]
N_DECADES = 8

# Descodificação da idade — igual ao train_multitask.py / eval_age_gender.py
AGE_SCALE = 100.0
AGE_MIN, AGE_MAX = 0.0, 120.0
LOGVAR_MIN, LOGVAR_MAX = -10.0, 5.0

# k do intervalo μ ± k·σ: percentil 80 em UTKFace val
# (results/multitask/config.json → age_interval.k)
AGE_K = 1.6211273097945247

# Limiares de "incerto" (D11, escolhidos na validação).
EXPR_MIN_CONF = 0.50
GENDER_MIN_CONF = 0.80
AGE_MAX_WIDTH = 25.0       # anos, largura 2kσ
BLUR_MIN_LAPVAR = 50.0


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class AttributeEstimator:
    """M4: idade aparente (+ intervalo), rótulo de género do dataset e
    expressão visível, num só *batch* ONNX por frame (CPU)."""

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

        # a partir de bytes: o caminho do projeto tem "º" (não-ASCII)
        self.session = ort.InferenceSession(self.model_path.read_bytes(),
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    # ------------------------------------------------------------------
    # API pública

    def predict(self, face_crops):
        """Uma `AttributePrediction` por recorte, pela mesma ordem."""
        preds = []
        for pred, reasons in self.predict_with_reasons(face_crops):
            preds.append(pred)
        return preds

    def predict_with_reasons(self, face_crops):
        """Como `predict`, mas devolve também os motivos de "incerto"
        ("expression", "gender", "age", "blur", "unaligned"); lista vazia =
        todos os atributos acima dos limiares."""
        if len(face_crops) == 0:
            return []
        x = self.to_batch(face_crops)
        raw = self.infer(x)
        results = []
        for i in range(len(face_crops)):
            results.append(self.make_prediction(raw, i, face_crops[i]))
        return results

    # ------------------------------------------------------------------
    # Passos internos

    def to_batch(self, face_crops):
        """Recortes ArcFace → template do AffectNet → float32 (N, 3, 112, 112)
        BGR 0–255 (sem normalizar: está dentro do ONNX)."""
        imgs = []
        for fc in face_crops:
            imgs.append(to_attr_crop(fc.image, ATTR_SIZE))
        x = np.stack(imgs)              # (N, 112, 112, 3)
        x = x.transpose(0, 3, 1, 2)     # (N, 3, 112, 112)
        return x.astype(np.float32)

    def infer(self, x):
        """Corre o ONNX e descodifica, vetorizado."""
        age, gender, expr = self.session.run(["age", "gender", "expression"],
                                             {self.input_name: x})
        mu = np.clip(age[:, N_DECADES] * AGE_SCALE, AGE_MIN, AGE_MAX)
        logvar = np.clip(age[:, N_DECADES + 1], LOGVAR_MIN, LOGVAR_MAX)
        sigma = np.exp(0.5 * logvar) * AGE_SCALE
        return {"mu": mu, "sigma": sigma,
                "gender_prob": softmax(gender), "expr_prob": softmax(expr)}

    def uncertain_reasons(self, expr_conf, gender_conf, width, face_crop):
        """Lista dos motivos de "incerto" de uma cara (D11)."""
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

    def make_prediction(self, raw, i, face_crop):
        """`AttributePrediction` da cara i + motivos de "incerto"."""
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

        # floor/ceil: o intervalo inteiro nunca fica mais estreito que μ ± kσ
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
# Teste rápido:  python -m src.attributes [--n 8] [--image foto.jpg]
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


def _detect_all(det, img):
    """Todas as caras da imagem, como `Detection`."""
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


def _utkface_crops(det, aligner, n):
    """N imagens do UTKFace test pelo mesmo caminho do prepare_crops.py
    (margem → SCRFD-10GF → FaceAligner(112)). Devolve os recortes e as
    linhas correspondentes do predictions.csv."""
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


def _check_reproduction(est, crops, ref):
    """(a) recorte AffectNet passado pelo mesmo JPEG q95 gravado em
    data/crops112 → deve bater com o CSV a ~1e-4."""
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


def _show_predictions(est, crops, ref):
    """(b) `predict()` direto (sem JPEG) → difere só pelo efeito do JPEG."""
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


def _check_timing(est, crops, reps):
    """Lista vazia e tempo por batch (CPU)."""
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
        est.predict(batch)                                  # aquecimento
        t0 = time.perf_counter()
        for _ in range(reps):
            est.predict(batch)
        ms = (time.perf_counter() - t0) * 1000 / reps
        print(f"    {n} cara(s): {ms:6.2f} ms/batch  ({ms / n:.2f} ms/cara)")


def _check_image(est, det, aligner, path):
    """Opcional --image: todas as caras de uma imagem."""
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


def _selftest():
    """1) Reprodução do results/age_gender_multitask/predictions.csv em N
          imagens do UTKFace test, pelo mesmo caminho do prepare_crops.py
          (margem → SCRFD-10GF → FaceAligner(112)):
          (a) recorte AffectNet passado pelo mesmo JPEG q95 gravado em
              data/crops112 → deve bater com o CSV a ~1e-4;
          (b) `predict()` direto (sem JPEG) → difere só pelo efeito do JPEG.
       2) Lista vazia e tempo por batch (CPU).
       3) Opcional --image: todas as caras de uma imagem."""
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

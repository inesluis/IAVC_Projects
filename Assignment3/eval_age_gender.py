"""
Avaliação do Módulo 4a — idade aparente + rótulo de género definido pelo dataset
==============================================================================

Avalia o modelo pré-treinado `genderage.onnx` (InsightFace, pack `buffalo_l`)
no UTKFace (principal) ou no FG-NET (teste externo de idade), e escreve todas
as métricas pedidas no enunciado [PDF §4.2, §6.1] em `results/age_gender/`
(ou `results/age_gender_fgnet/`).

Pipeline por imagem (igual ao que a app vai usar)
-------------------------------------------------
1. Ler a imagem (cv2.imdecode: o caminho "2º Ano" não é ASCII).
2. Acrescentar uma margem preta (10 % do lado; escolhida na validação do
   UTKFace pelo menor MAE entre 0,1 / 0,25 / 0,5). As imagens `.chip.jpg` do
   UTKFace são recortes muito justos à cara e, sem margem, o detetor falha
   ou devolve caixas cortadas.
3. Detetar a cara com o SCRFD-10GF (`det_10g.onnx`) e ficar com a de maior
   confiança (as imagens do UTKFace/FG-NET têm uma cara anotada).
4. Recorte 96×96 centrado na bbox com escala 1,5× — é o pré-processamento do
   próprio InsightFace para o `genderage` (NÃO usa o alinhamento de 5 pontos
   do ArcFace; ver insightface/model_zoo/attribute.py).
5. O modelo devolve 3 valores: [logit_F, logit_M, idade/100].
   - rótulo de género = argmax dos logits (índice 1 = "Male", confirmado
     empiricamente no UTKFace e igual a `Face.sex` do InsightFace);
   - confiança do género = softmax dos dois logits;
   - idade aparente = 100 × terceira saída (valor contínuo).

Métricas produzidas (só sobre as imagens com cara detetada)
-----------------------------------------------------------
- Idade: MAE, RMSE, erro médio com sinal (viés), % com erro ≤ 5 e ≤ 10 anos,
  % em que a década prevista coincide com a real (a UI mostra intervalos);
  tudo também por grupo etário.
- Género: precision / recall / F1 por classe, accuracy, balanced accuracy,
  matriz de confusão (contagens e normalizada) [PDF §4.2: não só accuracy].
- Demografia: MAE e métricas de género por etnia (rótulos do UTKFace) e MAE
  por grupo etário × género [PDF §4.2, §13].
- Confiança: cobertura vs. accuracy do género ao subir o limiar de confiança;
  serve para escolher o limiar a partir do qual a UI marca "incerto"
  [PDF §4.2: saídas de baixa confiança omitidas ou marcadas].
- Falhas: imagens sem deteção e piores erros de idade (CSV + grelha).
- Tempo: ms por imagem (deteção e genderage) e hardware usado.

Ficheiros de saída (em --out)
-----------------------------
  predictions.csv        uma linha por imagem avaliada (previsões e rótulos)
  age_metrics.csv        métricas globais de idade
  age_by_group.csv       idade por grupo etário (+ age_mae_by_group.png)
  age_scatter.png        idade prevista vs. real
  gender_report.csv      P/R/F1 por classe + médias
  gender_confusion.png   matriz de confusão (contagens e normalizada)
  by_ethnicity.csv       idade e género por etnia (+ by_ethnicity.png) [UTKFace]
  age_by_group_gender.csv  MAE por grupo etário × rótulo de género
  gender_coverage.csv    cobertura/accuracy vs. limiar (+ gender_coverage.png)
  failures.csv           sem deteção + 50 piores erros de idade
  worst_examples.png     16 piores erros de idade
  timing.json            tempos e hardware
  summary.json           números principais, para o relatório

Utilização
----------
    # UTKFace, partição de teste do split fixo (cria splits/utkface_split.csv
    # na primeira execução e reutiliza-o depois)
    python eval_age_gender.py

    # UTKFace completo (23 7xx imagens; demora mais)
    python eval_age_gender.py --split all

    # FG-NET como teste externo de idade (não tem rótulo de género)
    python eval_age_gender.py --dataset fgnet

    # Teste rápido com poucas imagens (verificar que tudo corre)
    python eval_age_gender.py --limit 200 --out results/tmp/age_gender_smoke

Modelo multi-tarefa próprio (--model multitask, B4)
--------------------------------------------------
Avalia o `models/attributes/multitask.onnx` (train_multitask.py) sobre os
recortes de 112 já preparados em `data/crops112/{utkface,fgnet}/` (SCRFD →
FaceAligner(112) → to_attr_crop, feitos pelo prepare_crops.py; aqui não há
deteção). Lê o k do intervalo em `results/multitask/config.json`.
Acrescenta: σ e intervalo μ ± k·σ por cara, cobertura e largura do intervalo
(global, por grupo etário e por etnia), curva da largura máxima (para o
limiar de "incerto" da idade), métricas com --gender-threshold/--max-width e
`comparison_vs_baseline.csv` quando existe o summary.json do baseline para o
mesmo dataset e partição. Saídas em results/age_gender_multitask[_fgnet|_val].

    python eval_age_gender.py --model multitask --split val     # limiares
    python eval_age_gender.py --model multitask --gender-threshold 0.8 --max-width 25
    python eval_age_gender.py --model multitask --dataset fgnet --max-width 25

Limitações (a discutir no relatório)
------------------------------------
- Dados de treino do `genderage` desconhecidos: pode haver sobreposição com o
  UTKFace, o que tornaria os números otimistas. O FG-NET ajuda a mitigar.
- Idade "aparente": os rótulos do UTKFace são idades reais estimadas/declaradas
  e contêm ruído; o modelo estima aparência, não idade cronológica [PDF §4.2].
- O modelo dá só um valor de idade, sem incerteza. O intervalo mostrado na UI
  e a marca de "incerto" para a idade têm de vir de fora do modelo (qualidade
  do recorte, tamanho da cara) e do MAE por grupo medido aqui.
- Género binário (Male/Female) definido pelos anotadores do dataset: é uma
  classificação visual, NÃO a identidade de género da pessoa [PDF §4.2, §13].
- Etnia: 5 categorias atribuídas por terceiros (a 5.ª, "Others", é heterogénea).
  As diferenças entre grupos são indicativas, não conclusões causais.
- Imagens sem deteção são excluídas das métricas (a cobertura é reportada);
  como a app também só analisa caras detetadas, isto reflete o pipeline real.
- As métricas condicionadas a confiança alta são otimistas para o subconjunto
  retido; a cobertura tem de ser reportada ao lado.
- Os tempos são de CPU (o onnxruntime instalado é a versão CPU) e dependem do
  hardware; o valor relevante para a app é o do genderage por cara.
"""
import argparse
import json
import platform
import re
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # sem janela: só gravar figuras
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models" / "buffalo_l"
CROPS = ROOT / "data" / "crops112"
MT_MODEL = ROOT / "models" / "attributes" / "multitask.onnx"
MT_CONFIG = ROOT / "results" / "multitask" / "config.json"
# Descodificação da saída da idade do multitask (igual ao train_multitask.py).
MT_N_DEC = 8
MT_AGE_SCALE = 100.0
MT_AGE_MIN, MT_AGE_MAX = 0.0, 120.0
MT_LOGVAR_MIN, MT_LOGVAR_MAX = -10.0, 5.0

GENDER_NAMES = ["Male", "Female"]          # UTKFace: 0 = Male, 1 = Female
ETHNICITY_NAMES = ["White", "Black", "Asian", "Indian", "Others"]
AGE_BINS = [0, 10, 20, 30, 40, 50, 60, 70, 200]
AGE_LABELS = ["0-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]

UTK_RE = re.compile(r"^(\d+)_([01])_([0-4])_\d+\.jpg\.chip\.jpg$")
FGNET_RE = re.compile(r"^(\d{3})[Aa](\d{2})[a-zA-Z]?\.jpg$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Leitura dos datasets
# ---------------------------------------------------------------------------

def read_image(path):
    """Lê BGR uint8 de um caminho com caracteres não-ASCII."""
    data = np.fromfile(str(path), np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_utkface(folder):
    """Rótulos a partir do nome: [idade]_[género]_[etnia]_[data].jpg.chip.jpg.
    Devolve (tabela válida, lista de ficheiros com nome malformado)."""
    rows, bad = [], []
    for p in sorted(folder.iterdir()):
        m = UTK_RE.match(p.name)
        if not m:
            bad.append(p.name)          # ex.: falta a etnia ou espaço no nome
            continue
        rows.append({"file": p.name, "age": int(m[1]),
                     "gender_true": GENDER_NAMES[int(m[2])],
                     "ethnicity": ETHNICITY_NAMES[int(m[3])]})
    return pd.DataFrame(rows), bad


def load_fgnet(folder):
    """FG-NET: nome [pessoa]A[idade][sufixo opcional].JPG. Sem género/etnia."""
    rows, bad = [], []
    for p in sorted((folder / "images").iterdir()):
        m = FGNET_RE.match(p.name)
        if not m:
            bad.append(p.name)
            continue
        rows.append({"file": "images/" + p.name, "age": int(m[2]), "subject": m[1]})
    return pd.DataFrame(rows), bad


def age_group(ages):
    return pd.cut(pd.Series(ages), bins=AGE_BINS, labels=AGE_LABELS, right=False)


def make_split(df, split_file, seed):
    strat = age_group(df["age"]).astype(str) + "_" + df["gender_true"]
    train, rest = train_test_split(df["file"], test_size=0.30,
                                   stratify=strat, random_state=seed)
    strat_rest = strat.loc[rest.index]
    val, test = train_test_split(rest, test_size=0.50,
                                 stratify=strat_rest, random_state=seed)
    parts = [pd.DataFrame({"file": train, "split": "train"}),
             pd.DataFrame({"file": val, "split": "val"}),
             pd.DataFrame({"file": test, "split": "test"})]
    split = pd.concat(parts)
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(split_file, index=False)
    print(f"[split] criado (seed={seed}): {split_file.relative_to(ROOT)}")
    return split


def get_split(df, split_file, seed):
    """Split fixo 70/15/15 estratificado por grupo etário × género.
    Criado uma vez e guardado; execuções seguintes reutilizam-no, para que um
    eventual fine-tuning use exatamente as mesmas partições (sem fuga)."""
    if split_file.exists():
        split = pd.read_csv(split_file)
        print(f"[split] reutilizado: {split_file.relative_to(ROOT)}")
    else:
        split = make_split(df, split_file, seed)
    return df.merge(split, on="file", how="left")


def softmax_row(z):
    z = z - z.max()
    return np.exp(z) / np.exp(z).sum()


# ---------------------------------------------------------------------------
# Modelo: SCRFD (deteção) + genderage (idade/género)
# ---------------------------------------------------------------------------

class GenderAgePipeline:
    """Deteção + recorte 96×96 + genderage, como no InsightFace.

    Os modelos são lidos de models/buffalo_l/ (ver models/README.md; pesos não
    comerciais, não redistribuir). Só CPU: é o onnxruntime instalado."""

    def __init__(self, det_size=320, det_thresh=0.3, pad_frac=0.10):
        from insightface.model_zoo.attribute import Attribute
        from insightface.model_zoo.scrfd import SCRFD
        for f in ["det_10g.onnx", "genderage.onnx"]:
            if not (MODELS / f).exists():
                raise FileNotFoundError(
                    f"Falta {MODELS / f}. Ver models/README.md para obter o "
                    "pack buffalo_l do InsightFace.")
        self.det = SCRFD(model_file=str(MODELS / "det_10g.onnx"))
        self.det.prepare(-1, input_size=(det_size, det_size), det_thresh=det_thresh)
        self.ga = Attribute(model_file=str(MODELS / "genderage.onnx"))
        self.ga.prepare(-1)
        self.session = self.ga.session
        self.det_size = det_size
        self.pad_frac = pad_frac
        self.in_size = self.ga.input_size[0]     # 96

    def crop(self, img, bbox):
        """Recorte centrado na bbox, lado = 1,5 × max(w, h) (InsightFace)."""
        from insightface.utils import face_align
        x1, y1, x2, y2 = bbox[:4]
        scale = self.in_size / (max(x2 - x1, y2 - y1) * 1.5)
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        out, _ = face_align.transform(img, center, self.in_size, scale, 0)
        return out

    def predict(self, img):
        h, w = img.shape[:2]
        p = int(round(self.pad_frac * max(h, w)))
        img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT)

        t0 = time.perf_counter()
        boxes, _ = self.det.detect(img, input_size=(self.det_size, self.det_size))
        t_det = (time.perf_counter() - t0) * 1000
        if boxes is None or len(boxes) == 0:
            return {"detected": False, "t_det_ms": t_det}
        best = boxes[np.argmax(boxes[:, 4])]

        face = self.crop(img, best)
        t0 = time.perf_counter()
        blob = cv2.dnn.blobFromImage(
            face, 1.0 / self.ga.input_std, (self.in_size, self.in_size),
            (self.ga.input_mean, self.ga.input_mean, self.ga.input_mean), swapRB=True)
        out = self.ga.session.run(self.ga.output_names,
                                  {self.ga.input_name: blob})[0][0]
        t_ga = (time.perf_counter() - t0) * 1000

        prob = softmax_row(out[:2])   # [P(F), P(M)]
        g = int(np.argmax(prob))
        if g == 1:
            gender = "Male"
        else:
            gender = "Female"
        return {"detected": True, "det_score": float(best[4]),
                "face_px": float(max(best[2] - best[0], best[3] - best[1])),
                "age_pred": float(out[2] * 100),
                "gender_pred": gender,
                "gender_conf": float(prob[g]),
                "t_det_ms": t_det, "t_ga_ms": t_ga}


class MultiTaskPipeline:
    """Modelo multi-tarefa próprio (models/attributes/multitask.onnx) sobre um
    recorte 112 no template do AffectNet (já feito pelo prepare_crops.py).

    Entrada do ONNX: float32 (1, 3, 112, 112) BGR 0–255 (normalização dentro
    do grafo). Saída `age`: 8 logits de década + μ + log σ² (idade/100);
    `gender`: 2 logits (0 = Male, 1 = Female). Só CPU."""

    def __init__(self, model_path=MT_MODEL, config_path=MT_CONFIG):
        for f in [model_path, config_path]:
            if not f.exists():
                raise FileNotFoundError(f"Falta {f}: corre primeiro o train_multitask.py.")
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        if cfg["labels"]["gender"] != GENDER_NAMES:
            raise ValueError("ordem do género no config.json diferente da esperada")
        self.k = float(cfg["age_interval"]["k"])
        self.target_coverage = float(cfg["age_interval"]["target_coverage"])
        self.session = ort.InferenceSession(model_path.read_bytes(),
                                            providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def predict(self, img):
        if img.shape[:2] != (112, 112):
            img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA)
        x = img.transpose(2, 0, 1)[None].astype(np.float32)
        t0 = time.perf_counter()
        age, gender = self.session.run(["age", "gender"], {self.input: x})
        t_model = (time.perf_counter() - t0) * 1000

        a = age[0]
        mu = float(np.clip(a[MT_N_DEC] * MT_AGE_SCALE, MT_AGE_MIN, MT_AGE_MAX))
        logvar = np.clip(a[MT_N_DEC + 1], MT_LOGVAR_MIN, MT_LOGVAR_MAX)
        sigma = float(np.exp(0.5 * logvar) * MT_AGE_SCALE)
        prob = softmax_row(gender[0])
        g = int(np.argmax(prob))
        return {"detected": True, "age_pred": mu, "age_sigma": sigma,
                "age_lo": max(0.0, mu - self.k * sigma), "age_hi": mu + self.k * sigma,
                "age_width": 2 * self.k * sigma,           # 2kσ (o que se calibrou)
                "decade_pred": AGE_LABELS[int(np.argmax(a[:MT_N_DEC]))],
                "gender_pred": GENDER_NAMES[g], "gender_conf": float(prob[g]),
                "t_model_ms": t_model}


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def age_metrics(true, pred):
    err = pred - true
    same_decade = np.minimum(true // 10, 7) == np.minimum(np.round(pred) // 10, 7)
    return {"n": int(len(true)),
            "MAE": float(np.abs(err).mean()),
            "RMSE": float(np.sqrt((err ** 2).mean())),
            "bias": float(err.mean()),          # > 0: o modelo sobrestima
            "within_5y": float((np.abs(err) <= 5).mean()),
            "within_10y": float((np.abs(err) <= 10).mean()),
            "decade_acc": float(same_decade.mean())}


def age_by_group(d, extra=None):
    keys = ["age_group"]
    if extra is not None:
        keys = extra + keys
    rows = []
    for k, g in d.groupby(keys, observed=True):
        if not isinstance(k, tuple):
            k = (k,)
        row = {}
        for i in range(len(keys)):
            row[keys[i]] = k[i]
        row.update(age_metrics(g["age"].to_numpy(), g["age_pred"].to_numpy()))
        rows.append(row)
    return pd.DataFrame(rows)


def gender_metrics(d):
    y = d["gender_true"]
    p = d["gender_pred"]
    rep = classification_report(y, p, labels=GENDER_NAMES, output_dict=True,
                                zero_division=0)
    result = {"n": int(len(d)), "accuracy": float((y == p).mean()),
              "balanced_accuracy": float(balanced_accuracy_score(y, p)),
              "macro_f1": float(rep["macro avg"]["f1-score"])}
    for c in GENDER_NAMES:
        result[c + "_precision"] = float(rep[c]["precision"])
        result[c + "_recall"] = float(rep[c]["recall"])
        result[c + "_f1"] = float(rep[c]["f1-score"])
        result[c + "_support"] = float(rep[c]["support"])
    return result


def coverage_curve(d):
    """Para cada limiar t: fração de caras com confiança ≥ t (cobertura) e
    métricas de género nesse subconjunto. As restantes seriam 'incertas'."""
    rows = []
    for t in np.round(np.arange(0.50, 1.0, 0.025), 3):
        keep = d[d["gender_conf"] >= t]
        if len(keep) == 0 or keep["gender_true"].nunique() < 2:
            break
        rows.append({"threshold": float(t), "coverage": len(keep) / len(d),
                     "accuracy": float((keep["gender_true"] == keep["gender_pred"]).mean()),
                     "balanced_accuracy": float(balanced_accuracy_score(
                         keep["gender_true"], keep["gender_pred"]))})
    return pd.DataFrame(rows)


# --- Só multitask: intervalo de incerteza da idade, limiares, comparação ----

def interval_metrics(d):
    inside = (d["age"] >= d["age_lo"]) & (d["age"] <= d["age_hi"])
    return {"n": int(len(d)), "coverage": float(inside.mean()),
            "mean_width": float(d["age_width"].mean()),
            "median_width": float(d["age_width"].median()),
            "sigma_mean": float(d["age_sigma"].mean())}


def interval_by(d, key):
    rows = []
    for k, g in d.groupby(key, observed=True):
        row = {key: k}
        row.update(interval_metrics(g))
        rows.append(row)
    return pd.DataFrame(rows)


def age_mae(d):
    return float((d["age_pred"] - d["age"]).abs().mean())


def width_curve(d):
    """Para cada largura máxima W: fração de caras com intervalo ≤ W (a idade
    é mostrada; as restantes ficam "incertas") e métricas nesse subconjunto."""
    rows = []
    for w in np.arange(5.0, 45.01, 2.5):
        keep = d[d["age_width"] <= w]
        if len(keep) < 20:
            continue
        rows.append({"max_width": float(w), "coverage": len(keep) / len(d),
                     "n_kept": int(len(keep)),
                     "MAE_kept": age_mae(keep),
                     "interval_coverage_kept": interval_metrics(keep)["coverage"]})
    return pd.DataFrame(rows)


def at_thresholds(d, gender_t, max_w, has_gender):
    out = {}
    unc = pd.Series(False, index=d.index)
    if gender_t is not None and has_gender:
        low = d["gender_conf"] < gender_t
        keep = d[~low]
        gm = gender_metrics(keep)
        out["gender"] = {"threshold": gender_t, "coverage": float((~low).mean()),
                         "n_kept": int(len(keep)),
                         "accuracy_kept": gm["accuracy"],
                         "balanced_accuracy_kept": gm["balanced_accuracy"],
                         "macro_f1_kept": gm["macro_f1"]}
        unc = unc | low
    if max_w is not None:
        wide = d["age_width"] > max_w
        keep = d[~wide]
        out["age"] = {"max_width": max_w, "coverage": float((~wide).mean()),
                      "n_kept": int(len(keep)),
                      "MAE_kept": age_mae(keep),
                      "interval_coverage_kept": interval_metrics(keep)["coverage"]}
        unc = unc | wide
    if out:
        out["fraction_uncertain_any"] = float(unc.mean())
        out["note"] = ("fração marcada 'incerto' só por estes atributos; a app junta "
                       "a expressão, laplacian_var < 50 e aligned=False")
    return out


def comparison_row(rows, name, b, m):
    if b is not None and m is not None:
        rows.append({"metric": name, "genderage_baseline": b, "multitask": m,
                     "diff_multitask_minus_baseline": m - b})


def comparison_vs_baseline(base, mt):
    rows = []
    for k in ["MAE", "RMSE", "bias", "within_5y", "within_10y", "decade_acc"]:
        comparison_row(rows, "age_" + k, base["age"].get(k), mt["age"].get(k))
    if "gender" in base and "gender" in mt:
        for k in ["accuracy", "balanced_accuracy", "macro_f1", "Male_f1", "Female_f1"]:
            comparison_row(rows, "gender_" + k, base["gender"].get(k), mt["gender"].get(k))
    base_eth = base.get("by_ethnicity", {})
    mt_eth = mt.get("by_ethnicity", {})
    for e in base_eth:
        be = base_eth[e]
        me = mt_eth.get(e)
        if me:
            comparison_row(rows, e + "_age_MAE", be["age_MAE"], me["age_MAE"])
            comparison_row(rows, e + "_gender_balanced_accuracy",
                           be["gender_balanced_accuracy"], me["gender_balanced_accuracy"])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bar_labels(ax, values, counts, fmt):
    """Escreve 'valor\\nn=…' por cima de cada barra."""
    values = list(values)
    counts = list(counts)
    for i in range(len(values)):
        ax.text(i, values[i], format(values[i], fmt) + f"\nn={counts[i]}",
                ha="center", va="bottom", fontsize=7)


def plot_age_groups(g, path, title):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(g["age_group"].astype(str), g["MAE"], color="#4C72B0")
    bar_labels(ax, g["MAE"], g["n"], ".1f")
    ax.set(xlabel="Grupo etário (anos)", ylabel="MAE (anos)", title=title)
    ax.set_ylim(0, g["MAE"].max() * 1.3)
    save_fig(fig, path)


def plot_scatter(d, path, title):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(d["age"], d["age_pred"], s=4, alpha=0.3)
    lim = max(d["age"].max(), d["age_pred"].max()) + 2
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Idade anotada",
           ylabel="Idade aparente prevista", title=title)
    save_fig(fig, path)


def draw_matrix_2x2(ax, m, fmt, title):
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            if m[i, j] > m.max() / 2:
                color = "white"
            else:
                color = "black"
            ax.text(j, i, format(m[i, j], fmt), ha="center", va="center", color=color)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=GENDER_NAMES,
           yticklabels=GENDER_NAMES, xlabel="Previsto", ylabel="Anotado", title=title)


def plot_confusion(d, path):
    cm = confusion_matrix(d["gender_true"], d["gender_pred"], labels=GENDER_NAMES)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    draw_matrix_2x2(axes[0], cm, "d", "Contagens")
    draw_matrix_2x2(axes[1], cmn, ".2f", "Normalizada por linha")
    fig.suptitle("Rótulo de género definido pelo dataset (UTKFace)")
    save_fig(fig, path)


def plot_ethnicity(e, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].bar(e["ethnicity"], e["age_MAE"], color="#4C72B0")
    axes[0].set(ylabel="MAE idade (anos)", title="Idade aparente por etnia")
    axes[1].bar(e["ethnicity"], e["gender_balanced_accuracy"], color="#55A868")
    axes[1].set(ylabel="Balanced accuracy", ylim=(0.5, 1.0),
                title="Rótulo de género por etnia")
    bar_labels(axes[0], e["age_MAE"], e["n"], ".2f")
    bar_labels(axes[1], e["gender_balanced_accuracy"], e["n"], ".2f")
    save_fig(fig, path)


def plot_coverage(c, path):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(c["threshold"], c["accuracy"], "o-", ms=3, label="Accuracy (retidas)")
    ax.plot(c["threshold"], c["balanced_accuracy"], "s-", ms=3,
            label="Balanced acc. (retidas)")
    ax.plot(c["threshold"], c["coverage"], "^-", ms=3, label="Cobertura")
    ax.set(xlabel="Limiar de confiança do género", ylabel="Fração",
           title="Rejeição por baixa confiança")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save_fig(fig, path)


def plot_interval(g, target, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    x = g["age_group"].astype(str)
    axes[0].bar(x, g["coverage"], color="#4C72B0")
    axes[0].axhline(target, color="k", ls="--", lw=1, label=f"alvo {target:.0%}")
    bar_labels(axes[0], g["coverage"], g["n"], ".0%")
    axes[0].set(ylim=(0, 1.1), xlabel="Grupo etário (anos)",
                ylabel="Cobertura do intervalo", title="Cobertura de μ ± k·σ")
    axes[0].legend(fontsize=8)
    axes[1].bar(x, g["mean_width"], color="#DD8452")
    axes[1].set(xlabel="Grupo etário (anos)", ylabel="Largura média (anos)",
                title="Largura do intervalo")
    fig.suptitle(title)
    save_fig(fig, path)


def plot_width_curve(c, path):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(c["max_width"], c["coverage"], "^-", ms=3, label="Caras com idade mostrada")
    ax.plot(c["max_width"], c["interval_coverage_kept"], "s-", ms=3,
            label="Cobertura do intervalo (mostradas)")
    ax2 = ax.twinx()
    ax2.plot(c["max_width"], c["MAE_kept"], "o-", ms=3, color="#C44E52",
             label="MAE (mostradas)")
    ax2.set_ylabel("MAE (anos)")
    ax.set(xlabel="Largura máxima do intervalo (anos)", ylabel="Fração",
           title="Rejeição da idade por intervalo largo")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    save_fig(fig, path)


def worst_errors(d, k):
    d = d.copy()
    d["abs_err"] = (d["age_pred"] - d["age"]).abs()
    return d.nlargest(k, "abs_err")


def plot_worst(d, args, path, k=16):
    """image_path(file) → caminho da imagem que o modelo viu."""
    worst = worst_errors(d, k)
    cols = 8
    rows = int(np.ceil(len(worst) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 2.0))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    i = 0
    for _, r in worst.iterrows():
        img = read_image(image_path(r["file"], args))
        axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[i].set_title(f"real {r['age']}\nprev {r['age_pred']:.0f}", fontsize=7)
        i += 1
    fig.suptitle("Piores erros de idade aparente", fontsize=9)
    save_fig(fig, path)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["utkface", "fgnet"], default="utkface")
    ap.add_argument("--split", choices=["test", "val", "train", "all"],
                    default="test", help="partição do UTKFace a avaliar")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-file", default="splits/utkface_split.csv")
    ap.add_argument("--det-size", type=int, default=320,
                    help="resolução de entrada do SCRFD (imagens pequenas)")
    ap.add_argument("--det-thresh", type=float, default=0.3)
    ap.add_argument("--pad", type=float, default=0.10,
                    help="margem acrescentada à volta da imagem (fração do lado)")
    ap.add_argument("--limit", type=int, default=0,
                    help="avaliar só N imagens (teste rápido)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", choices=["genderage", "multitask"], default="genderage",
                    help="genderage = baseline pré-treinado; multitask = modelo próprio")
    ap.add_argument("--gender-threshold", type=float, default=None,
                    help="[multitask] limiar de confiança do género (escolhido no val)")
    ap.add_argument("--max-width", type=float, default=None,
                    help="[multitask] largura máxima do intervalo da idade, em anos")
    args = ap.parse_args()
    args.is_utk = args.dataset == "utkface"
    args.is_mt = args.model == "multitask"
    return args


def data_dir(args):
    if args.is_utk:
        return ROOT / "data" / "UTKFace"
    return ROOT / "data" / "FGNET"


def image_path(f, args):
    """Caminho da imagem que o modelo vê: o recorte 112 (multitask) ou a
    imagem original (genderage)."""
    if args.is_mt:
        # Recortes 112 (template AffectNet) do prepare_crops.py; sem deteção aqui.
        if args.is_utk:
            return CROPS / "utkface" / Path(f).name
        return CROPS / "fgnet" / Path(f).name
    return data_dir(args) / f


def output_dir(args):
    if args.out:
        return ROOT / args.out
    if args.is_mt:
        if args.is_utk:
            suffix = ""
            if args.split != "test":
                suffix = "_" + args.split
        else:
            suffix = "_fgnet"
        return ROOT / ("results/age_gender_multitask" + suffix)
    if args.is_utk:
        return ROOT / "results/age_gender"
    return ROOT / "results/age_gender_fgnet"


def split_name(args):
    if args.is_utk:
        return args.split
    return "all"


def load_data(args):
    # 1. Dados ---------------------------------------------------------------
    if args.is_utk:
        df, bad = load_utkface(data_dir(args))
        df = get_split(df, ROOT / args.split_file, args.seed)
        if args.split != "all":
            df = df[df["split"] == args.split]
    else:
        df, bad = load_fgnet(data_dir(args))
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=args.seed)
    df = df.reset_index(drop=True)
    print(f"[dados] {args.dataset}/{split_name(args)}: "
          f"{len(df)} imagens ({len(bad)} nomes malformados ignorados)")
    return df, bad


def manifest_det_scores(args):
    """det_score de cada recorte (manifest do prepare_crops.py)."""
    if args.is_utk:
        name = "utkface"
    else:
        name = "fgnet"
    man = pd.read_csv(CROPS / "manifest.csv")
    man = man[man["dataset"] == name]
    scores = {}
    for dst, score in zip(man["dst"], man["det_score"]):
        scores[dst.split("/")[-1]] = score
    return scores


def run_inference(df, pipe, args):
    # 2. Inferência ----------------------------------------------------------
    det_scores = {}
    if args.is_mt:
        det_scores = manifest_det_scores(args)
    preds = []
    for f in tqdm(df["file"], desc=args.model):
        p = image_path(f, args)
        img = None
        if p.exists():
            img = read_image(p)
        if img is None:
            preds.append({"detected": False, "t_det_ms": np.nan})
            continue
        r = pipe.predict(img)
        if args.is_mt:
            r["det_score"] = float(det_scores.get(Path(f).name, np.nan))
        preds.append(r)
    res = pd.concat([df, pd.DataFrame(preds)], axis=1)
    res["age_group"] = age_group(res["age"]).values
    return res


def age_section(d, out, ds_name):
    # 3. Idade ---------------------------------------------------------------
    age_all = age_metrics(d["age"].to_numpy(), d["age_pred"].to_numpy())
    pd.DataFrame([age_all]).to_csv(out / "age_metrics.csv", index=False)
    g = age_by_group(d)
    g.to_csv(out / "age_by_group.csv", index=False)
    plot_age_groups(g, out / "age_mae_by_group.png",
                    f"MAE da idade aparente por grupo ({ds_name})")
    plot_scatter(d, out / "age_scatter.png", f"Idade aparente ({ds_name})")
    return age_all


def ethnicity_table(d):
    rows = []
    for e in ETHNICITY_NAMES:
        ge = d[d["ethnicity"] == e]
        if len(ge) == 0:
            continue
        a = age_metrics(ge["age"].to_numpy(), ge["age_pred"].to_numpy())
        m = gender_metrics(ge)
        row = {"ethnicity": e, "n": len(ge)}
        for k in a:
            if k != "n":
                row["age_" + k] = a[k]
        for k in m:
            if k != "n":
                row["gender_" + k] = m[k]
        rows.append(row)
    return pd.DataFrame(rows)


def table_to_dict(table, key, columns):
    """{valor da coluna key: {coluna: valor}} para as colunas pedidas."""
    small = table.set_index(key)[columns]
    return small.to_dict(orient="index")


def gender_section(d, out, summary):
    # 4. Género, demografia e confiança (só UTKFace) --------------------------
    summary["gender"] = gender_metrics(d)
    rep = classification_report(d["gender_true"], d["gender_pred"],
                                labels=GENDER_NAMES, output_dict=True,
                                zero_division=0)
    pd.DataFrame(rep).T.to_csv(out / "gender_report.csv")
    plot_confusion(d, out / "gender_confusion.png")

    eth = ethnicity_table(d)
    eth.to_csv(out / "by_ethnicity.csv", index=False)
    plot_ethnicity(eth, out / "by_ethnicity.png")
    summary["by_ethnicity"] = table_to_dict(
        eth, "ethnicity", ["n", "age_MAE", "gender_balanced_accuracy", "gender_macro_f1"])

    age_by_group(d, ["gender_true"]).to_csv(out / "age_by_group_gender.csv", index=False)

    cov = coverage_curve(d)
    cov.to_csv(out / "gender_coverage.csv", index=False)
    plot_coverage(cov, out / "gender_coverage.png")


def interval_section(d, out, pipe, args, ds_name, summary):
    # 4b. Intervalo de incerteza da idade e limiares (só multitask) -----------
    iv = interval_metrics(d)
    ivg = interval_by(d, "age_group")
    first = {"age_group": "all"}
    first.update(iv)
    pd.concat([pd.DataFrame([first]), ivg]).to_csv(out / "age_interval.csv", index=False)
    plot_interval(ivg, pipe.target_coverage, out / "age_interval_by_group.png",
                  f"Intervalo da idade aparente μ ± {pipe.k:.2f}·σ ({ds_name})")

    s = {"k": pipe.k, "target_coverage": pipe.target_coverage}
    s.update(iv)
    s["by_age_group"] = table_to_dict(ivg, "age_group", ["n", "coverage", "mean_width"])
    if args.is_utk:
        ive = interval_by(d, "ethnicity")
        ive.to_csv(out / "age_interval_by_ethnicity.csv", index=False)
        s["by_ethnicity"] = table_to_dict(ive, "ethnicity", ["n", "coverage", "mean_width"])
    summary["age_interval"] = s

    wc = width_curve(d)
    wc.to_csv(out / "age_width_curve.csv", index=False)
    plot_width_curve(wc, out / "age_width_curve.png")
    thr = at_thresholds(d, args.gender_threshold, args.max_width, args.is_utk)
    if thr:
        summary["at_thresholds"] = thr


def baseline_section(d, out, args, summary):
    # Comparação com o baseline (mesmo dataset e partição).
    if args.is_utk:
        base_file = ROOT / "results/age_gender/summary.json"
    else:
        base_file = ROOT / "results/age_gender_fgnet/summary.json"
    if not base_file.exists():
        return
    base = json.loads(base_file.read_text(encoding="utf-8"))
    if base.get("split") != summary["split"]:
        print(f"[comparação] baseline em {base_file.relative_to(ROOT)} é da "
              f"partição {base.get('split')}: sem comparação")
        return
    comp = comparison_vs_baseline(base, summary)
    comp.to_csv(out / "comparison_vs_baseline.csv", index=False)
    summary["comparison_vs_baseline"] = {
        "baseline_summary": str(base_file.relative_to(ROOT)),
        "n_baseline": base.get("n_detected"), "n_multitask": len(d)}


def failures_section(res, d, out, args):
    # 5. Falhas ---------------------------------------------------------------
    missed = res[~res["detected"]].copy()
    missed["reason"] = "sem deteção"
    worst = worst_errors(d, 50)
    worst["reason"] = "pior erro de idade"
    fails = pd.concat([missed, worst])
    cols = []
    for c in ["file", "reason", "age", "age_pred", "age_lo", "age_hi",
              "gender_true", "gender_pred", "gender_conf", "ethnicity", "det_score"]:
        if c in fails:
            cols.append(c)
    fails[cols].to_csv(out / "failures.csv", index=False)
    plot_worst(d, args, out / "worst_examples.png")


def timing_section(res, d, pipe, args, out, summary):
    # 6. Tempos e hardware ----------------------------------------------------
    hardware = {"cpu": platform.processor(),
                "cores_logical": psutil.cpu_count(),
                "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
                "os": platform.platform(),
                "onnxruntime": ort.__version__,
                "providers": pipe.session.get_providers()}
    if args.is_mt:
        timing = {
            "model_ms_mean": float(d["t_model_ms"].mean()),
            "model_ms_median": float(d["t_model_ms"].median()),
            "note": "multitask.onnx por cara (batch 1), sobre o recorte 112 já "
                    "preparado; a deteção/alinhamento é do pipeline da app",
            "hardware": hardware}
        summary["timing"] = {"model_ms_mean": timing["model_ms_mean"]}
    else:
        timing = {
            "det_ms_mean": float(res["t_det_ms"].mean()),
            "det_ms_median": float(res["t_det_ms"].median()),
            "genderage_ms_mean": float(d["t_ga_ms"].mean()),
            "genderage_ms_median": float(d["t_ga_ms"].median()),
            "det_input_size": args.det_size,
            "note": "deteção sobre imagem pequena com margem; na app o custo de "
                    "deteção é por frame e o do genderage é por cara",
            "hardware": hardware}
        summary["timing"] = {"det_ms_mean": timing["det_ms_mean"],
                             "genderage_ms_mean": timing["genderage_ms_mean"]}
    (out / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    return timing


def print_summary(summary, timing, args, out):
    # 7. Resumo no terminal ---------------------------------------------------
    a = summary["age"]
    print(f"\nIdade aparente  MAE {a['MAE']:.2f}  RMSE {a['RMSE']:.2f}"
          f"  viés {a['bias']:+.2f}  década certa {a['decade_acc']:.1%}")
    if args.is_utk:
        gm = summary["gender"]
        print(f"Rótulo género   acc {gm['accuracy']:.3f}  bal.acc "
              f"{gm['balanced_accuracy']:.3f}  macro-F1 {gm['macro_f1']:.3f}")
    if args.is_mt:
        iv = summary["age_interval"]
        print(f"Intervalo idade k {iv['k']:.3f}  cobertura {iv['coverage']:.1%}  "
              f"largura média {iv['mean_width']:.1f} anos")
        thr = summary.get("at_thresholds", {})
        for name in ["gender", "age"]:
            if name in thr:
                print(f"Limiar {name:<6} {thr[name]}")
        if "fraction_uncertain_any" in thr:
            print(f"Incertas (género ou idade): {thr['fraction_uncertain_any']:.1%}")
        if "comparison_vs_baseline" in summary:
            print(f"Comparação com o baseline: "
                  f"{(out / 'comparison_vs_baseline.csv').relative_to(ROOT)}")
        print(f"Tempo multitask {timing['model_ms_mean']:.2f} ms/cara (CPU)")
    else:
        print(f"Tempo genderage {timing['genderage_ms_mean']:.2f} ms/cara (CPU)")
    print(f"Resultados em {out.relative_to(ROOT)}")


def main():
    args = parse_args()
    # σ, → na consola do Windows
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    out = output_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    if args.is_mt and args.is_utk and args.split in ["train", "all"]:
        print("⚠️  o multitask foi treinado no UTKFace train: estes números são otimistas.")

    df, bad = load_data(args)
    if args.is_mt:
        pipe = MultiTaskPipeline()
    else:
        pipe = GenderAgePipeline(args.det_size, args.det_thresh, args.pad)
    res = run_inference(df, pipe, args)
    res.to_csv(out / "predictions.csv", index=False)

    d = res[res["detected"]].copy()
    n_miss = int((~res["detected"]).sum())
    print(f"[deteção] {len(d)}/{len(res)} com cara ({n_miss} sem deteção)")

    if args.is_utk:
        ds_name = "UTKFace"
    else:
        ds_name = "FG-NET"
    age_all = age_section(d, out, ds_name)

    summary = {"model": args.model, "dataset": args.dataset,
               "split": split_name(args),
               "n_images": int(len(res)), "n_detected": int(len(d)),
               "detection_coverage": len(d) / len(res),
               "n_bad_filenames": len(bad), "age": age_all}

    if args.is_utk:
        gender_section(d, out, summary)
    if args.is_mt:
        interval_section(d, out, pipe, args, ds_name, summary)
        baseline_section(d, out, args, summary)

    failures_section(res, d, out, args)
    timing = timing_section(res, d, pipe, args, out, summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print_summary(summary, timing, args, out)


if __name__ == "__main__":
    main()

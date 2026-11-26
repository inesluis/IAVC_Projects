"""
eval_expression.py — Avaliação da expressão visível do modelo multi-tarefa (B4).

Corre o models/attributes/multitask.onnx (saída `expression`, 8 classes do
AffectNet Kaggle: 0 anger · 1 disgust · 2 fear · 3 happy · 4 sad · 5 surprise ·
6 neutral · 7 contempt) em CPU (onnxruntime) e calcula, por conjunto:
accuracy, balanced accuracy, P/R/F1 macro, P/R/F1 por classe, matriz de
confusão e curva cobertura/accuracy da confiança (probabilidade máxima).

Conjuntos (--sets):
    val    AffectNet `val` (8 classes) — para escolher o limiar de "incerto".
    test   AffectNet `test` oficial (8 classes) — INTRA-dataset. Correr uma vez.
           Gera também `affectnet_test_7cls` (sem contempt, argmax sobre [:7]),
           linha complementar comparável com o cross.
    btfer  BTFER, recortes data/crops112/btfer/<Classe> (to_attr_crop) —
           CROSS-dataset, sem retreino, 7 classes comuns. Regra D8: argmax sobre
           logits[:, :7]; mapeamento PELO NOME (Angry, Disgust, Fear, Happy,
           Neutral, Sad, Surprise → 0, 1, 2, 3, 6, 4, 5); diagnóstico da % de
           imagens que cairiam em "contempt" no argmax de 8 classes.

"Expressão visível" = configuração facial observável, não o estado emocional.

Uso (com o .venv ativo):
    python eval_expression.py                       # val + test + btfer
    python eval_expression.py --sets val            # só a validação (limiares)
    python eval_expression.py --conf-threshold 0.5  # + métricas com esse limiar
    python eval_expression.py --summary-only        # só refaz summary + tabela

Saídas: results/expression/<conjunto>/{predictions.csv, metrics.json,
confusion.csv, confusion.png, coverage.csv, coverage.png},
results/expression/summary.json e intra_vs_cross.csv.

O summary.json e o intra_vs_cross.csv juntam TODOS os conjuntos com
<conjunto>/metrics.json em disco (não só os corridos agora), e os tempos
juntam-se aos do summary.json anterior. Assim, correr só `--sets val` não
apaga o test nem o BTFER, e o test não precisa de voltar a correr.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
AFFECTNET = ROOT / "data" / "AffectNet"
BTFER_CROPS = ROOT / "data" / "crops112" / "btfer"
DEFAULT_MODEL = ROOT / "models" / "attributes" / "multitask.onnx"
DEFAULT_CONFIG = ROOT / "results" / "multitask" / "config.json"
OUT = ROOT / "results" / "expression"

IMG_SIZE = 112
EXPR_NAMES = ["anger", "disgust", "fear", "happy", "sad", "surprise",
              "neutral", "contempt"]
CONTEMPT = 7
# BTFER: pastas por ordem alfabética → mapear PELO NOME, nunca pela posição.
BTFER_TO_AFFECTNET = {"Angry": 0, "Disgust": 1, "Fear": 2, "Happy": 3,
                      "Sad": 4, "Surprise": 5, "Neutral": 6}
IMG_EXT = [".jpg", ".jpeg", ".png"]
SET_ORDER = ["affectnet_val", "affectnet_test", "affectnet_test_7cls", "btfer"]


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

def read_image(path):
    """Lê BGR uint8 de um caminho com caracteres não-ASCII ("2º Ano")."""
    data = np.fromfile(str(path), np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor() or "desconhecido"


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------

def list_affectnet(split):
    rows = []
    for c in range(len(EXPR_NAMES)):
        for p in sorted((AFFECTNET / split / str(c)).iterdir()):
            if p.suffix.lower() in IMG_EXT:
                rows.append({"path": p, "file": f"{split}/{c}/{p.name}", "y": c})
    return pd.DataFrame(rows)


def list_btfer():
    rows = []
    for folder in sorted(BTFER_CROPS.iterdir()):
        if not folder.is_dir():
            continue
        name = folder.name
        if name not in BTFER_TO_AFFECTNET:
            raise ValueError(f"pasta do BTFER sem mapeamento: {name}")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXT:
                rows.append({"path": p, "file": f"{name}/{p.name}",
                             "btfer_class": name, "y": BTFER_TO_AFFECTNET[name]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Inferência
# ---------------------------------------------------------------------------

def load_batch(paths):
    imgs = []
    for p in paths:
        img = read_image(p)
        if img is None:
            raise RuntimeError(f"não consegui ler {p}")
        if img.shape[:2] != (IMG_SIZE, IMG_SIZE):
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        imgs.append(img)
    return np.stack(imgs).transpose(0, 3, 1, 2).astype(np.float32)


def run_model(sess, paths, batch, desc):
    """multitask.onnx em CPU; entrada float32 (N, 3, 112, 112) BGR 0–255.
    → (logits (N, 8), ms por imagem só na inferência)."""
    input_name = sess.get_inputs()[0].name
    out = []
    t_inf = 0.0
    for i in tqdm(range(0, len(paths), batch), desc=desc, leave=False):
        x = load_batch(paths[i:i + batch])
        t = time.perf_counter()
        out.append(sess.run(["expression"], {input_name: x})[0])
        t_inf += time.perf_counter() - t
    return np.concatenate(out), t_inf / len(paths) * 1000


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def top_confusions(cm, names, k=5):
    # Pares mais confundidos (anotado → previsto), em % da classe anotada.
    rown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    pairs = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                pairs.append((rown[i, j], cm[i, j], names[i], names[j]))
    pairs.sort(reverse=True)
    top = []
    for rate, count, t, p in pairs[:k]:
        top.append({"true": t, "pred": p, "rate": float(rate), "count": int(count)})
    return top


def metrics(y, pred, labels):
    names = []
    for c in labels:
        names.append(EXPR_NAMES[c])
    rep = classification_report(y, pred, labels=labels, target_names=names,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=labels)

    per_class = {}
    for nm in names:
        per_class[nm] = {"precision": float(rep[nm]["precision"]),
                         "recall": float(rep[nm]["recall"]),
                         "f1": float(rep[nm]["f1-score"]),
                         "support": int(rep[nm]["support"])}
    return {
        "n": int(len(y)),
        "n_classes": len(labels),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_precision": float(rep["macro avg"]["precision"]),
        "macro_recall": float(rep["macro avg"]["recall"]),
        "macro_f1": float(rep["macro avg"]["f1-score"]),
        "per_class": per_class,
        "top_confusions": top_confusions(cm, names),
        "confusion_matrix": cm.tolist(),
        "labels": names,
    }


def coverage_curve(y, pred, conf):
    """Para cada limiar t: cobertura (fração com confiança ≥ t) e métricas
    nesse subconjunto. As restantes seriam marcadas "incerto"."""
    rows = []
    for t in np.round(np.arange(0.0, 1.0, 0.05), 2):
        keep = conf >= t
        if keep.sum() < 20:
            break
        rows.append({"threshold": float(t), "coverage": float(keep.mean()),
                     "n_kept": int(keep.sum()),
                     "accuracy": float(accuracy_score(y[keep], pred[keep])),
                     "balanced_accuracy": float(balanced_accuracy_score(y[keep], pred[keep])),
                     "macro_f1": float(f1_score(y[keep], pred[keep], average="macro"))})
    return pd.DataFrame(rows)


def at_threshold(y, pred, conf, t):
    keep = conf >= t
    result = {"threshold": t, "coverage": float(keep.mean()), "n_kept": int(keep.sum()),
              "accuracy_kept": None, "macro_f1_kept": None}
    if keep.any():
        result["accuracy_kept"] = float(accuracy_score(y[keep], pred[keep]))
        result["macro_f1_kept"] = float(f1_score(y[keep], pred[keep], average="macro"))
    return result


def contempt_diagnostic(df, logits, y):
    """D8: % de imagens do BTFER em que o argmax de 8 classes seria "contempt"."""
    pred8 = logits.argmax(1)
    is_c = pred8 == CONTEMPT
    by_class = {}
    # por ordem do índice do AffectNet (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
    for name in BTFER_TO_AFFECTNET:
        m = (df["btfer_class"] == name).to_numpy()
        by_class[name] = {"n": int(m.sum()), "pct_contempt": float(is_c[m].mean() * 100)}
    return {"pct_contempt_total": float(is_c.mean() * 100),
            "by_true_class": by_class,
            "accuracy_if_contempt_counted_as_error": float((pred8 == y).mean()),
            "rule": "métrica principal = argmax sobre logits[:, :7]; isto é só diagnóstico"}


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def draw_matrix(ax, m, fmt, title, names):
    k = len(names)
    ax.imshow(m, cmap="Blues", vmin=0)
    for i in range(k):
        for j in range(k):
            if m[i, j] > m.max() / 2:
                color = "white"
            else:
                color = "black"
            ax.text(j, i, format(m[i, j], fmt), ha="center", va="center",
                    fontsize=7, color=color)
    ax.set(xticks=range(k), yticks=range(k), xlabel="Previsto",
           ylabel="Anotado", title=title)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)


def plot_confusion(cm, names, title, path):
    cm = np.asarray(cm)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(5.2 * 2, 4.6))
    draw_matrix(axes[0], cm, "d", "Contagens", names)
    draw_matrix(axes[1], cmn, ".2f", "Normalizada por linha (recall)", names)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coverage(c, title, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(c["coverage"], c["accuracy"], marker="o", label="accuracy")
    ax.plot(c["coverage"], c["macro_f1"], marker="s", label="F1 macro")
    for _, r in c.iloc[::2].iterrows():
        ax.annotate(f"{r['threshold']:.2f}", (r["coverage"], r["accuracy"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set(xlabel="Cobertura (fração de caras com confiança ≥ limiar)",
           ylabel="Métrica nas caras mantidas", title=title)
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Avaliação de um conjunto
# ---------------------------------------------------------------------------

def save_predictions(df, y, pred, conf, logits, path):
    probs8 = softmax(logits)
    y_true, y_pred = [], []
    for i in range(len(y)):
        y_true.append(EXPR_NAMES[y[i]])
        y_pred.append(EXPR_NAMES[pred[i]])
    pred_df = pd.DataFrame({"file": df["file"], "y_true": y_true,
                            "y_pred": y_pred, "conf": conf})
    for i in range(len(EXPR_NAMES)):
        pred_df["p_" + EXPR_NAMES[i]] = probs8[:, i]
    pred_df.to_csv(path, index=False)


def save_json(data, path):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate(name, title, df, logits, labels, args):
    """labels = classes avaliadas; a previsão é o argmax só sobre essas."""
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    y = df["y"].to_numpy()
    sub = logits[:, labels]
    pred = np.array(labels)[sub.argmax(1)]
    conf = softmax(sub).max(1)

    m = metrics(y, pred, labels)
    cov = coverage_curve(y, pred, conf)
    cov.to_csv(out / "coverage.csv", index=False)
    plot_coverage(cov, f"Expressão visível — {title}", out / "coverage.png")
    plot_confusion(m["confusion_matrix"], m["labels"],
                   f"Expressão visível — {title} (n = {m['n']})", out / "confusion.png")
    pd.DataFrame(m["confusion_matrix"], index=m["labels"],
                 columns=m["labels"]).to_csv(out / "confusion.csv")
    save_predictions(df, y, pred, conf, logits, out / "predictions.csv")

    m["confidence"] = "probabilidade máxima do softmax sobre as classes avaliadas"
    if args.conf_threshold is not None:
        m["at_conf_threshold"] = at_threshold(y, pred, conf, args.conf_threshold)
    save_json(m, out / "metrics.json")
    print(f"[{name}] n {m['n']} · acc {m['accuracy']:.3f} · bal.acc "
          f"{m['balanced_accuracy']:.3f} · F1 macro {m['macro_f1']:.3f}")
    worst = m["top_confusions"][0]
    print(f"    mais confundido: {worst['true']} → {worst['pred']} "
          f"({worst['rate'] * 100:.1f} %)")
    return m


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Avaliação da expressão visível (B4).")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--sets", nargs="+", choices=["val", "test", "btfer"],
                    default=["val", "test", "btfer"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--conf-threshold", type=float, default=None,
                    help="limiar de 'incerto' (escolhido no val) aplicado a todos")
    ap.add_argument("--summary-only", action="store_true",
                    help="não corre o modelo: só refaz summary.json e "
                         "intra_vs_cross.csv a partir dos metrics.json em disco")
    return ap.parse_args()


def check_class_order(config_path):
    if not config_path.exists():
        return
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg["labels"]["expression"] != EXPR_NAMES:
        raise ValueError("ordem das classes no config.json diferente da esperada")


def eval_val(sess, args, timing):
    df = list_affectnet("val")
    lg, timing["affectnet_val"] = run_model(sess, list(df["path"]), args.batch, "val")
    evaluate("affectnet_val", "AffectNet val (8 classes)", df, lg,
             list(range(8)), args)


def eval_test(sess, args, timing):
    print("⚠️  AffectNet test: avaliação intra final — correr uma só vez.")
    df = list_affectnet("test")
    lg, timing["affectnet_test"] = run_model(sess, list(df["path"]), args.batch, "test")
    evaluate("affectnet_test", "AffectNet test, intra (8 classes)", df, lg,
             list(range(8)), args)
    keep = (df["y"] != CONTEMPT).to_numpy()
    evaluate("affectnet_test_7cls", "AffectNet test sem contempt (7 classes)",
             df[keep].reset_index(drop=True), lg[keep], list(range(CONTEMPT)), args)


def eval_btfer(sess, args, timing):
    df = list_btfer()
    lg, timing["btfer"] = run_model(sess, list(df["path"]), args.batch, "btfer")
    m = evaluate("btfer", "BTFER, cross (7 classes comuns)", df, lg,
                 list(range(CONTEMPT)), args)
    diag = contempt_diagnostic(df, lg, df["y"].to_numpy())
    m["contempt_diagnostic"] = diag
    save_json(m, OUT / "btfer" / "metrics.json")
    print(f"    D8: {diag['pct_contempt_total']:.1f} % cairiam em contempt "
          f"(argmax de 8); acc se contasse como erro "
          f"{diag['accuracy_if_contempt_counted_as_error']:.3f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()

    if args.summary_only:
        write_summary({}, args)
        return

    check_class_order(args.config)
    OUT.mkdir(parents=True, exist_ok=True)
    sess = ort.InferenceSession(args.model.read_bytes(), providers=["CPUExecutionProvider"])
    print(f"[modelo] {args.model.relative_to(ROOT)} · CPU: {cpu_name()}")

    timing = {}
    if "val" in args.sets:
        eval_val(sess, args, timing)
    if "test" in args.sets:
        eval_test(sess, args, timing)
    if "btfer" in args.sets:
        eval_btfer(sess, args, timing)

    write_summary(timing, args)


def load_all_metrics():
    sets = {}
    for name in SET_ORDER:
        f = OUT / name / "metrics.json"
        if f.exists():
            sets[name] = json.loads(f.read_text(encoding="utf-8"))
    if len(sets) == 0:
        raise FileNotFoundError(f"nenhum metrics.json em {OUT}: corre primeiro a avaliação")
    return sets


def write_table(sets):
    # Tabela intra vs. cross.
    rows = []
    for name in sets:
        m = sets[name]
        r = {"set": name}
        for k in ["n", "n_classes", "accuracy", "balanced_accuracy",
                  "macro_precision", "macro_recall", "macro_f1"]:
            r[k] = m[k]
        for nm in EXPR_NAMES:
            if nm in m["per_class"]:
                r["recall_" + nm] = m["per_class"][nm]["recall"]
            else:
                r["recall_" + nm] = np.nan
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "intra_vs_cross.csv", index=False)


def write_summary(new_timing, args):
    """summary.json + intra_vs_cross.csv com TODOS os conjuntos que têm
    <conjunto>/metrics.json em disco (os corridos agora já lá estão, porque o
    `evaluate` os grava antes). Os tempos juntam-se aos do summary.json
    anterior, para não perder os de conjuntos que não voltaram a correr."""
    sets = load_all_metrics()
    write_table(sets)

    timing = {}
    old_f = OUT / "summary.json"
    if old_f.exists():
        old = json.loads(old_f.read_text(encoding="utf-8"))
        timing.update(old.get("timing_ms_per_image_inference_only", {}))
    timing.update(new_timing)

    sets_no_cm = {}
    for name in sets:
        m = dict(sets[name])
        del m["confusion_matrix"]
        sets_no_cm[name] = m

    summary = {
        "model": str(args.model.relative_to(ROOT)),
        "sets": sets_no_cm,
        "btfer_mapping_by_name": BTFER_TO_AFFECTNET,
        "contempt_rule": "D8: cross-dataset com argmax sobre logits[:, :7]",
        "timing_ms_per_image_inference_only": timing,
        "batch": args.batch,
        "hardware": {"cpu": cpu_name(), "os": f"{platform.system()} {platform.release()}",
                     "onnxruntime": ort.__version__,
                     "providers": ["CPUExecutionProvider"]},
    }
    save_json(summary, OUT / "summary.json")
    print(f"\n[ok] {(OUT / 'summary.json').relative_to(ROOT)} · "
          f"{(OUT / 'intra_vs_cross.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""
train_multitask.py — Treino do modelo multi-tarefa do M4 (B3).

Um backbone ResNet-18 (ImageNet) partilhado (stem + layer1–3) e um bloco
convolucional por tarefa (3 cópias do layer4, cada uma com GAP + FC):

    idade      10 saídas = 8 logits de década (0–9 … 70+) + μ + log σ²  (idade/100)
    género      2 saídas (rótulo de género do dataset: 0 = Male, 1 = Female)
    expressão   8 saídas (expressão visível, ordem do AffectNet Kaggle:
                0 anger · 1 disgust · 2 fear · 3 happy · 4 sad · 5 surprise ·
                6 neutral · 7 contempt)

Treino em duas fases (Ponto de Situação §1.4, D4):
    Fase 1 — UTKFace `train` (recortes data/crops112/utkface/): parte partilhada
             + idade + género. Melhor época em `val` por MAE/10 + (1 − F1 macro).
    Fase 2 — AffectNet `train`: só o bloco da expressão. A parte partilhada e os
             blocos da idade e do género ficam congelados E em .eval() (BatchNorm).
             Melhor época pelo macro-F1 em AffectNet `val`.

No fim da fase 1 calibra-se o intervalo da idade (k = percentil 80 de
|idade − μ|/σ em UTKFace `val`). No fim da fase 2 exporta-se para ONNX
(models/attributes/multitask.onnx), valida-se contra o PyTorch e mede-se o
tempo por cara em CPU (onnxruntime).

Entrada do modelo (e do ONNX): float32 (N, 3, 112, 112), **BGR, 0–255**, recorte
no template do AffectNet (to_attr_crop). A conversão BGR→RGB e a normalização
ImageNet estão DENTRO do modelo, para o src/attributes.py não poder divergir.

O UTKFace `test` e o AffectNet `test` NUNCA são lidos neste script.

Uso (sempre com o .venv ativo):
    python train_multitask.py --smoke          # teste rápido (results/tmp/multitask_smoke/)
    python train_multitask.py --phase 1        # fase 1 + calibração do k
    python train_multitask.py --phase 2        # fase 2 + exportação ONNX + benchmark
    python train_multitask.py                  # tudo seguido (--phase all)

Saídas:
    models/attributes/phase1_best.pt, phase2_best.pt, multitask.onnx  (não vão para o git)
    results/multitask/config.json, history_phase{1,2}.csv, curves_phase{1,2}.png
"""

import argparse
import copy
import io
import json
import math
import os
import platform
import random
import re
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
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
CROPS = ROOT / "data" / "crops112"
AFFECTNET = ROOT / "data" / "AffectNet"
SPLIT_FILE = ROOT / "splits" / "utkface_split.csv"

IMG_SIZE = 112
IMAGENET_MEAN = (0.485, 0.456, 0.406)          # RGB
IMAGENET_STD = (0.229, 0.224, 0.225)

N_DECADES = 8
DECADE_LABELS = ["0-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
GENDER_NAMES = ["Male", "Female"]                # UTKFace: 0 = Male, 1 = Female
EXPR_NAMES = ["anger", "disgust", "fear", "happy", "sad", "surprise",
              "neutral", "contempt"]
AGE_SCALE = 100.0                                # idade alvo = idade / 100
AGE_MIN, AGE_MAX = 0.0, 120.0                    # idade prevista (anos)
LOGVAR_MIN, LOGVAR_MAX = -10.0, 5.0              # limite de log σ² (escala /100)

UTK_RE = re.compile(r"^(\d+)_([01])_([0-4])_\d+\.jpg\.chip\.jpg$")
IMG_EXT = [".jpg", ".jpeg", ".png"]


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

def read_image(path):
    """Lê BGR uint8 de um caminho com caracteres não-ASCII ("2º Ano")."""
    data = np.fromfile(str(path), np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor() or "desconhecido"


def env_info(dev):
    gpu = None
    if dev.type == "cuda":
        gpu = torch.cuda.get_device_name(0)
    return {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnxruntime": ort.__version__,
        "device_train": str(dev),
        "gpu": gpu,
        "cpu": cpu_name(),
        "cpu_threads": os.cpu_count(),
    }


def update_config(out_dir, updates):
    """Junta `updates` (chaves de topo) ao config.json existente."""
    path = out_dir / "config.json"
    cfg = {}
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg.update(updates)
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg


def read_crop(p):
    img = read_image(p)
    if img is None:
        raise RuntimeError(f"não consegui ler {p}")
    if img.shape[:2] != (IMG_SIZE, IMG_SIZE):
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return img


def load_images(paths, desc):
    """Lê as imagens para um array uint8 (N, 112, 112, 3) BGR (cache em RAM)."""
    out = np.empty((len(paths), IMG_SIZE, IMG_SIZE, 3), np.uint8)
    for i in tqdm(range(len(paths)), desc=desc, leave=False):
        out[i] = read_crop(paths[i])
    return out


def crop_paths(df):
    """Caminhos dos recortes do UTKFace (coluna dst do manifest)."""
    paths = []
    for p in df["dst"]:
        paths.append(CROPS / p)
    return paths


def to_gpu(images, dev):
    return torch.from_numpy(images).to(dev)


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------

def load_utkface_split(min_det_score=0.5):
    """UTKFace `train` e `val` (recortes 112, template AffectNet).

    Exclui as imagens sem recorte (falhas do prepare_crops.py) e, só no `train`,
    os recortes com det_score < min_det_score. O `test` não é devolvido."""
    man = pd.read_csv(CROPS / "manifest.csv")
    man = man[man["dataset"] == "utkface"].copy()
    man["file"] = man["dst"].str.split("/").str[-1]
    split = pd.read_csv(SPLIT_FILE)
    df = split.merge(man[["file", "dst", "det_score"]], on="file", how="left")

    lab = df["file"].str.extract(UTK_RE)
    if lab.isna().any().any():
        raise ValueError("nomes do UTKFace fora do formato esperado no split")
    df["age"] = lab[0].astype(int)
    df["gender"] = lab[1].astype(int)
    df["decade"] = np.minimum(df["age"] // 10, N_DECADES - 1)

    stats = {}
    for s in ["train", "val", "test"]:
        d = df[df["split"] == s]
        stats[s] = {"n_split": int(len(d)), "n_no_crop": int(d["dst"].isna().sum())}
    df = df[df["dst"].notna()]
    low = (df["split"] == "train") & (df["det_score"] < min_det_score)
    stats["train"]["n_low_det_score"] = int(low.sum())
    df = df[~low]

    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    stats["train"]["n_used"] = int(len(train))
    stats["val"]["n_used"] = int(len(val))
    stats["min_det_score_train"] = min_det_score
    return train, val, stats


def load_affectnet(split):
    rows = []
    for c in range(len(EXPR_NAMES)):
        for p in sorted((AFFECTNET / split / str(c)).iterdir()):
            if p.suffix.lower() in IMG_EXT:
                rows.append({"path": p, "label": c})
    return pd.DataFrame(rows)


def subsample(df, n, seed):
    if n is None or n >= len(df):
        return df
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Aumentos de dados (no batch, em tensores; só no treino)
# ---------------------------------------------------------------------------

def random_factor(n, dev):
    """Fator aleatório 0,8–1,2 por imagem, com forma (N, 1, 1, 1)."""
    return torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)


def flip_and_scale(x):
    n, _, h, w = x.shape
    dev = x.device

    # Flip horizontal (p = 0,5).
    flip = torch.rand(n, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)

    # Escala 0,9–1,1 e translação ±4 px (zoom-out deixa bordas pretas).
    s = torch.empty(n, device=dev).uniform_(0.9, 1.1)
    t = torch.empty(n, 2, device=dev).uniform_(-4, 4) * 2.0 / w
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = 1.0 / s
    theta[:, 1, 1] = 1.0 / s
    theta[:, :, 2] = t
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                      align_corners=False)
    return x


def color_jitter(x):
    # Brilho, contraste e saturação (±0,2).
    n = x.shape[0]
    dev = x.device
    x = x * random_factor(n, dev)                                        # brilho
    gray = 0.114 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.299 * x[:, 2:3]   # BGR
    m = gray.mean(dim=(2, 3), keepdim=True)
    c = random_factor(n, dev)
    x = (x - m) * c + m                                                  # contraste
    gray = (gray - m) * c + m
    x = gray + (x - gray) * random_factor(n, dev)                        # saturação
    return x.clamp(0, 255)


def black_borders(x, border_p, border_max):
    # Bordas pretas aleatórias: com p = border_p, 1–3 lados ao acaso,
    # faixa de 0–border_max px em cada lado escolhido.
    n, _, h, w = x.shape
    dev = x.device
    apply = torch.rand(n, device=dev) < border_p
    k = torch.randint(1, 4, (n,), device=dev)              # nº de lados (1–3)
    order = torch.rand(n, 4, device=dev).argsort(1)        # ordem aleatória dos 4 lados
    rank = order.argsort(1)                                # posição de cada lado nessa ordem
    sides = (rank < k[:, None]) & apply[:, None]           # topo, baixo, esq., dir.
    widths = torch.randint(0, border_max + 1, (n, 4), device=dev) * sides

    rows = torch.arange(h, device=dev)[None, :]
    cols = torch.arange(w, device=dev)[None, :]
    mask_r = (rows < widths[:, 0:1]) | (rows >= h - widths[:, 1:2])  # (N, H)
    mask_c = (cols < widths[:, 2:3]) | (cols >= w - widths[:, 3:4])  # (N, W)
    mask = mask_r[:, :, None] | mask_c[:, None, :]                   # (N, H, W)
    return x.masked_fill(mask[:, None], 0.0)


def augment(x, border_p, border_max):
    """x: float (N, 3, H, W) BGR 0–255. Flip, escala/translação, cor, bordas pretas."""
    x = flip_and_scale(x)
    x = color_jitter(x)
    x = black_borders(x, border_p, border_max)
    return x


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------

class MultiTaskNet(nn.Module):
    """ResNet-18: stem + layer1–3 partilhados; 3 cópias do layer4 + GAP + FC.

    forward(x) com x float (N, 3, H, W) BGR 0–255 → (age[N,10], gender[N,2],
    expression[N,8]). Pré-processamento (BGR→RGB + normalização ImageNet) incluído."""

    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        else:
            weights = None
        r = torchvision.models.resnet18(weights=weights)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255.0)
        self.shared = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool,
                                    r.layer1, r.layer2, r.layer3)
        self.age_block = copy.deepcopy(r.layer4)
        self.gender_block = copy.deepcopy(r.layer4)
        self.expr_block = copy.deepcopy(r.layer4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.age_fc = nn.Linear(512, N_DECADES + 2)
        self.gender_fc = nn.Linear(512, len(GENDER_NAMES))
        self.expr_fc = nn.Linear(512, len(EXPR_NAMES))

    def trunk(self, x):
        x = x[:, [2, 1, 0]]                       # BGR → RGB
        x = (x - self.mean) / self.std
        return self.shared(x)

    def head(self, task, f):
        if task == "age":
            block, fc = self.age_block, self.age_fc
        elif task == "gender":
            block, fc = self.gender_block, self.gender_fc
        else:
            block, fc = self.expr_block, self.expr_fc
        z = self.pool(block(f)).flatten(1)
        return fc(z)

    def forward(self, x):
        f = self.trunk(x)
        return self.head("age", f), self.head("gender", f), self.head("expr", f)

    def set_phase(self, phase):
        """Fase 1: treinam partilhado + idade + género (expressão congelada).
        Fase 2: só a expressão treina; o resto fica congelado e em .eval().
        Chamar no início de cada época (model.train() repõe tudo em treino)."""
        self.train()
        if phase == 1:
            frozen = [self.expr_block, self.expr_fc]
        else:
            frozen = [self.shared, self.age_block, self.age_fc,
                      self.gender_block, self.gender_fc]
        for p in self.parameters():
            p.requires_grad_(True)
        for m in frozen:
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)

    def init_age_bias(self, ages01):
        """Começa μ na média e log σ² na variância das idades de treino."""
        with torch.no_grad():
            self.age_fc.bias[N_DECADES] = float(ages01.mean())
            self.age_fc.bias[N_DECADES + 1] = float(np.log(ages01.var()))


# ---------------------------------------------------------------------------
# Perdas e previsões
# ---------------------------------------------------------------------------

def age_losses(out, decade, age01):
    """Saída da idade → (logits de década, μ (/100), log σ² limitado)."""
    out = out.float()
    logits = out[:, :N_DECADES]
    mu = out[:, N_DECADES]
    logvar = out[:, N_DECADES + 1].clamp(LOGVAR_MIN, LOGVAR_MAX)
    ce = F.cross_entropy(logits, decade)
    nll = F.gaussian_nll_loss(mu, age01, logvar.exp(), full=False, eps=1e-6)
    return ce, nll


@torch.inference_mode()
def predict(model, X, tasks, batch=512):
    """Saídas em float32 (sem autocast) para os índices todos de X (uint8 NHWC)."""
    model.eval()
    outs = {}
    for t in tasks:
        outs[t] = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch].permute(0, 3, 1, 2).float()
        f = model.trunk(xb)
        for t in tasks:
            outs[t].append(model.head(t, f).float().cpu())
    result = {}
    for t in tasks:
        result[t] = torch.cat(outs[t]).numpy()
    return result


def age_from_output(out):
    """→ (idade prevista em anos, σ em anos)."""
    mu = np.clip(out[:, N_DECADES] * AGE_SCALE, AGE_MIN, AGE_MAX)
    logvar = np.clip(out[:, N_DECADES + 1], LOGVAR_MIN, LOGVAR_MAX)
    sigma = np.exp(0.5 * logvar) * AGE_SCALE
    return mu, sigma


def phase1_metrics(out, df):
    age_pred, sigma = age_from_output(out["age"])
    err = age_pred - df["age"].to_numpy()
    g_pred = out["gender"].argmax(1)
    d_pred = out["age"][:, :N_DECADES].argmax(1)
    mae = float(np.abs(err).mean())
    f1 = float(f1_score(df["gender"], g_pred, average="macro"))
    return {
        "mae": mae,
        "rmse": float(np.sqrt((err ** 2).mean())),
        "gender_macro_f1": f1,
        "gender_acc": float(accuracy_score(df["gender"], g_pred)),
        "decade_acc": float(accuracy_score(df["decade"], d_pred)),
        "sigma_mean": float(sigma.mean()),
        "score": mae / 10.0 + (1.0 - f1),            # menor é melhor
    }


def phase2_metrics(out, df):
    pred = out["expr"].argmax(1)
    y = df["label"].to_numpy()
    return {
        "acc": float(accuracy_score(y, pred)),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
    }


# ---------------------------------------------------------------------------
# Treino
# ---------------------------------------------------------------------------

def make_optim(params, lr, wd, total_steps):
    """AdamW + aquecimento linear (10 % dos passos, máx. 500) + cosseno até 1 %."""
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    warm = max(1, min(total_steps // 10, 500))

    def lr_factor(step):
        if step < warm:
            return (step + 1) / warm
        prog = min(1.0, (step - warm) / max(1, total_steps - warm))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    return opt, sched


def batch_indices(n, batch, gen, max_batches):
    """Lista de batches de índices, por ordem aleatória (drop_last, por causa da BatchNorm)."""
    perm = torch.randperm(n, generator=gen)
    nb = n // batch                                   # drop_last (BatchNorm)
    if max_batches is not None:
        nb = min(nb, max_batches)
    batches = []
    for b in range(nb):
        batches.append(perm[b * batch:(b + 1) * batch])
    return batches


def autocast_ctx(dev):
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def save_ckpt(path, model, meta):
    # via bytes: o caminho tem "º"
    buf = io.BytesIO()
    torch.save({"state_dict": model.state_dict(), "meta": meta}, buf)
    path.write_bytes(buf.getvalue())


def load_ckpt(path, model, dev):
    ck = torch.load(io.BytesIO(path.read_bytes()), map_location=dev, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    return ck["meta"]


def trainable_params(model):
    params = []
    for p in model.parameters():
        if p.requires_grad:
            params.append(p)
    return params


def steps_per_epoch(n, args):
    steps = n // args.batch
    if args.smoke:
        steps = min(steps, args.smoke_batches)
    return steps


def max_batches(args):
    if args.smoke:
        return args.smoke_batches
    return None


def optimizer_step(loss, opt, sched, params):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 5.0)
    opt.step()
    sched.step()


def free_gpu(dev):
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def add_val_metrics(row, val):
    for k in val:
        row["val_" + k] = val[k]


def star(improved):
    if improved:
        return "  *"
    return ""


# --- Fase 1 ------------------------------------------------------------------

def epoch_phase1(model, Xtr, y_dec, y_age, y_gen, opt, sched, params, gen, args, dev):
    """Uma época da fase 1. Devolve as perdas médias [total, CE década, NLL, CE género]."""
    model.set_phase(1)
    sums = torch.zeros(4, device=dev)
    nb = 0
    for idx in batch_indices(len(Xtr), args.batch, gen, max_batches(args)):
        idx = idx.to(dev)
        xb = augment(Xtr[idx].permute(0, 3, 1, 2).float(), args.border_p, args.border_max)
        with autocast_ctx(dev):
            f = model.trunk(xb)
            out_age = model.head("age", f)
            out_gen = model.head("gender", f)
        ce_dec, nll = age_losses(out_age, y_dec[idx], y_age[idx])
        ce_gen = F.cross_entropy(out_gen.float(), y_gen[idx])
        loss = args.w_dec * ce_dec + args.w_nll * nll + args.w_gender * ce_gen
        optimizer_step(loss, opt, sched, params)
        sums += torch.stack([loss.detach(), ce_dec.detach(), nll.detach(), ce_gen.detach()])
        nb += 1
        if args.smoke:
            print(f"  batch {nb:3d}  loss {loss.item():.4f}  ce_dec {ce_dec.item():.4f}"
                  f"  nll {nll.item():.4f}  ce_gen {ce_gen.item():.4f}")
    return (sums / max(nb, 1)).tolist()


def train_phase1(model, dev, args, out_dir, models_dir):
    print("\n=== Fase 1: UTKFace (idade + género) ===")
    train_df, val_df, stats = load_utkface_split(args.min_det_score)
    if args.smoke:
        train_df = subsample(train_df, args.batch * args.smoke_batches, args.seed)
        val_df = subsample(val_df, args.smoke_val, args.seed)
    print(f"[dados] train {len(train_df)} · val {len(val_df)}")

    Xtr = to_gpu(load_images(crop_paths(train_df), "UTK train"), dev)
    Xva = to_gpu(load_images(crop_paths(val_df), "UTK val"), dev)
    y_dec = torch.tensor(train_df["decade"].to_numpy(), device=dev, dtype=torch.long)
    y_age = torch.tensor(train_df["age"].to_numpy() / AGE_SCALE, device=dev,
                         dtype=torch.float32)
    y_gen = torch.tensor(train_df["gender"].to_numpy(), device=dev, dtype=torch.long)

    model.init_age_bias(train_df["age"].to_numpy() / AGE_SCALE)
    model.set_phase(1)
    params = trainable_params(model)
    if args.smoke:
        epochs = 1
    else:
        epochs = args.epochs1
    opt, sched = make_optim(params, args.lr, args.wd, epochs * steps_per_epoch(len(train_df), args))
    gen = torch.Generator().manual_seed(args.seed)

    history = []
    best = None
    best_ep = -1
    t0 = time.time()
    for ep in range(1, epochs + 1):
        te = time.time()
        tr = epoch_phase1(model, Xtr, y_dec, y_age, y_gen, opt, sched, params, gen, args, dev)
        val = phase1_metrics(predict(model, Xva, ["age", "gender"]), val_df)
        row = {"epoch": ep, "lr": sched.get_last_lr()[0], "train_loss": tr[0],
               "train_ce_decade": tr[1], "train_nll_age": tr[2], "train_ce_gender": tr[3]}
        add_val_metrics(row, val)
        row["time_s"] = time.time() - te
        history.append(row)

        improved = best is None or val["score"] < best["score"]
        if improved:
            best = val
            best_ep = ep
            save_ckpt(models_dir / "phase1_best.pt", model,
                      {"phase": 1, "epoch": ep, "val": val})
        print(f"[ep {ep:2d}/{epochs}] loss {tr[0]:.4f} | val MAE {val['mae']:.2f} "
              f"RMSE {val['rmse']:.2f} F1 {val['gender_macro_f1']:.4f} "
              f"dec.acc {val['decade_acc']:.3f} σ̄ {val['sigma_mean']:.1f} "
              f"score {val['score']:.4f}{star(improved)} ({row['time_s']:.0f}s)")
    train_time = time.time() - t0

    pd.DataFrame(history).to_csv(out_dir / "history_phase1.csv", index=False)
    plot_phase1(history, out_dir / "curves_phase1.png")

    # Calibração do intervalo da idade com o melhor modelo da fase 1.
    load_ckpt(models_dir / "phase1_best.pt", model, dev)
    out = predict(model, Xva, ["age", "gender"])
    calib = calibrate_k(out["age"], val_df, args.coverage)
    print(f"[calib] k = {calib['k']:.3f} → cobertura {calib['coverage_val']:.3f}, "
          f"largura média {calib['mean_width_years']:.1f} anos")

    update_config(out_dir, {
        "data_utkface": stats,
        "phase1": {"best_epoch": best_ep, "epochs": epochs, "best_val": best,
                   "train_time_s": round(train_time, 1),
                   "selection": "min MAE/10 + (1 - gender macro-F1) em UTKFace val",
                   "loss": "w_dec*CE(década) + w_nll*GaussianNLL(μ, σ², idade/100) "
                           "+ w_gender*CE(género)",
                   "loss_weights": {"decade": args.w_dec, "nll": args.w_nll,
                                    "gender": args.w_gender}},
        "age_interval": calib,
    })
    del Xtr, Xva
    free_gpu(dev)
    return best


def calibrate_k(age_out, df, coverage):
    """k = percentil `coverage` de |idade − μ|/σ em UTKFace val."""
    age_pred, sigma = age_from_output(age_out)
    err = np.abs(age_pred - df["age"].to_numpy())
    k = float(np.percentile(err / sigma, coverage * 100))
    inside = err <= k * sigma
    width = 2 * k * sigma
    decades = df["decade"].to_numpy()

    by_group = {}
    for d in range(N_DECADES):
        m = decades == d
        if m.any():
            by_group[DECADE_LABELS[d]] = {"n": int(m.sum()),
                                          "coverage": float(inside[m].mean()),
                                          "mean_width_years": float(width[m].mean())}
    return {"k": k, "target_coverage": coverage,
            "coverage_val": float(inside.mean()),
            "mean_width_years": float(width.mean()),
            "median_width_years": float(np.median(width)),
            "by_age_group_val": by_group,
            "interval": "μ ± k·σ (anos), calibrado em UTKFace val"}


# --- Fase 2 ------------------------------------------------------------------

def epoch_phase2(model, Xtr, y, class_w, opt, sched, params, gen, args, dev):
    """Uma época da fase 2. Devolve a perda média."""
    model.set_phase(2)
    loss_sum = torch.zeros((), device=dev)
    nb = 0
    for idx in batch_indices(len(Xtr), args.batch, gen, max_batches(args)):
        idx = idx.to(dev)
        xb = augment(Xtr[idx].permute(0, 3, 1, 2).float(), args.border_p, args.border_max)
        with autocast_ctx(dev):
            with torch.no_grad():
                f = model.trunk(xb)              # congelado e em .eval()
            out = model.head("expr", f)
        loss = F.cross_entropy(out.float(), y[idx], weight=class_w)
        optimizer_step(loss, opt, sched, params)
        loss_sum += loss.detach()
        nb += 1
        if args.smoke:
            print(f"  batch {nb:3d}  loss {loss.item():.4f}")
    return (loss_sum / max(nb, 1)).item()


def per_class_dict(values, as_int):
    d = {}
    for i in range(len(EXPR_NAMES)):
        if as_int:
            d[EXPR_NAMES[i]] = int(values[i])
        else:
            d[EXPR_NAMES[i]] = float(values[i])
    return d


def train_phase2(model, dev, args, out_dir, models_dir):
    print("\n=== Fase 2: AffectNet (expressão) ===")
    ck1 = models_dir / "phase1_best.pt"
    if not ck1.exists():
        raise FileNotFoundError(f"falta {ck1}: corre primeiro a fase 1")
    meta1 = load_ckpt(ck1, model, dev)
    print(f"[ckpt] fase 1, época {meta1['epoch']}")

    train_df = load_affectnet("train")
    val_df = load_affectnet("val")
    counts = np.bincount(train_df["label"], minlength=len(EXPR_NAMES))
    if args.smoke:
        train_df = subsample(train_df, args.batch * args.smoke_batches, args.seed)
        val_df = subsample(val_df, args.smoke_val, args.seed)
    print(f"[dados] train {len(train_df)} · val {len(val_df)}")

    # Pesos por classe: inverso da frequência (no train completo), média 1.
    w = 1.0 / counts
    w = w / w.mean()
    class_w = torch.tensor(w, dtype=torch.float32, device=dev)

    Xtr = to_gpu(load_images(list(train_df["path"]), "AffectNet train"), dev)
    Xva = to_gpu(load_images(list(val_df["path"]), "AffectNet val"), dev)
    y = torch.tensor(train_df["label"].to_numpy(), device=dev, dtype=torch.long)

    model.set_phase(2)
    params = trainable_params(model)
    n_trainable = 0
    for p in params:
        n_trainable += p.numel()
    if args.smoke:
        epochs = 1
    else:
        epochs = args.epochs2
    opt, sched = make_optim(params, args.lr, args.wd, epochs * steps_per_epoch(len(train_df), args))
    gen = torch.Generator().manual_seed(args.seed + 1)

    history = []
    best = None
    best_ep = -1
    t0 = time.time()
    for ep in range(1, epochs + 1):
        te = time.time()
        tr_loss = epoch_phase2(model, Xtr, y, class_w, opt, sched, params, gen, args, dev)
        val = phase2_metrics(predict(model, Xva, ["expr"]), val_df)
        row = {"epoch": ep, "lr": sched.get_last_lr()[0], "train_loss": tr_loss}
        add_val_metrics(row, val)
        row["time_s"] = time.time() - te
        history.append(row)

        improved = best is None or val["macro_f1"] > best["macro_f1"]
        if improved:
            best = val
            best_ep = ep
            save_ckpt(models_dir / "phase2_best.pt", model,
                      {"phase": 2, "epoch": ep, "val": val, "phase1": meta1})
        print(f"[ep {ep:2d}/{epochs}] loss {tr_loss:.4f} | val acc {val['acc']:.3f} "
              f"bal.acc {val['balanced_acc']:.3f} F1 {val['macro_f1']:.4f}"
              f"{star(improved)} ({row['time_s']:.0f}s)")
    train_time = time.time() - t0

    pd.DataFrame(history).to_csv(out_dir / "history_phase2.csv", index=False)
    plot_phase2(history, out_dir / "curves_phase2.png")
    del Xtr, Xva
    free_gpu(dev)

    # Controlo: a idade e o género não podem ter mudado na fase 2.
    load_ckpt(models_dir / "phase2_best.pt", model, dev)
    control = control_phase1_unchanged(model, dev, args, meta1["val"])

    update_config(out_dir, {
        "data_affectnet": {
            "train_per_class": per_class_dict(counts, as_int=True),
            "n_train_used": int(len(train_df)), "n_val_used": int(len(val_df))},
        "phase2": {"best_epoch": best_ep, "epochs": epochs, "best_val": best,
                   "train_time_s": round(train_time, 1),
                   "trainable_params": int(n_trainable),
                   "selection": "max macro-F1 em AffectNet val (8 classes)",
                   "loss": "CE com pesos por classe (inverso da frequência, média 1)",
                   "class_weights": per_class_dict(w, as_int=False),
                   "control_phase1_unchanged": control},
    })
    return best


def control_phase1_unchanged(model, dev, args, ref):
    _, val_df, _ = load_utkface_split(args.min_det_score)
    if args.smoke:
        val_df = subsample(val_df, args.smoke_val, args.seed)
    Xva = to_gpu(load_images(crop_paths(val_df), "UTK val"), dev)
    now = phase1_metrics(predict(model, Xva, ["age", "gender"]), val_df)
    d_mae = abs(now["mae"] - ref["mae"])
    d_f1 = abs(now["gender_macro_f1"] - ref["gender_macro_f1"])
    ok = d_mae < 1e-3 and d_f1 < 1e-3
    if ok:
        verdict = "OK"
    else:
        verdict = "ATENÇÃO: mudou!"
    print(f"[controlo] UTK val MAE {now['mae']:.4f} (fase 1: {ref['mae']:.4f}), "
          f"F1 {now['gender_macro_f1']:.4f} (fase 1: {ref['gender_macro_f1']:.4f}) "
          f"→ {verdict}")
    return {"mae": now["mae"], "gender_macro_f1": now["gender_macro_f1"],
            "delta_mae": d_mae, "delta_f1": d_f1, "ok": bool(ok)}


# ---------------------------------------------------------------------------
# Exportação ONNX, validação e tempo em CPU
# ---------------------------------------------------------------------------

def export_onnx(model, onnx_path):
    import onnx
    m = copy.deepcopy(model).cpu().eval()
    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
    buf = io.BytesIO()                                  # caminho com "º": via bytes
    torch.onnx.export(
        m, (dummy,), buf, dynamo=False, opset_version=17,
        input_names=["input"], output_names=["age", "gender", "expression"],
        dynamic_axes={"input": {0: "batch"}, "age": {0: "batch"},
                      "gender": {0: "batch"}, "expression": {0: "batch"}})
    data = buf.getvalue()
    onnx.checker.check_model(onnx.load_from_string(data))
    onnx_path.write_bytes(data)
    print(f"[onnx] {onnx_path.relative_to(ROOT)} ({len(data) / 1e6:.1f} MB)")
    return data


def validation_images(args):
    # 64 imagens reais: 32 do UTKFace val + 32 do AffectNet val.
    _, utk_val, _ = load_utkface_split(args.min_det_score)
    aff_val = load_affectnet("val")
    paths = crop_paths(utk_val.sample(32, random_state=args.seed))
    paths = paths + list(aff_val.sample(32, random_state=args.seed)["path"])
    x = load_images(paths, "validação ONNX")
    return x.transpose(0, 3, 1, 2).astype(np.float32)


def compare_onnx_torch(model, sess, x):
    """Diferença máxima entre o ONNX e o PyTorch, por saída."""
    m = copy.deepcopy(model).cpu().eval()
    with torch.inference_mode():
        ref = m(torch.from_numpy(x))
    names = ["age", "gender", "expression"]
    got = sess.run(names, {"input": x})
    diffs = {}
    for i in range(3):
        diffs[names[i]] = float(np.abs(ref[i].numpy() - got[i]).max())
    return diffs


def benchmark_cpu(sess, x, args):
    if args.smoke:
        reps, warmup = 20, 10
    else:
        reps, warmup = 200, 20
    timing = {}
    for bs in [1, 4]:
        xb = x[:bs]
        for _ in range(warmup):
            sess.run(None, {"input": xb})
        t = time.perf_counter()
        for _ in range(reps):
            sess.run(None, {"input": xb})
        ms = (time.perf_counter() - t) / reps * 1000
        timing[f"batch{bs}"] = {"ms_per_batch": ms, "ms_per_face": ms / bs}
        print(f"[cpu] batch {bs}: {ms:.2f} ms/batch · {ms / bs:.2f} ms/cara")
    return timing, reps


def validate_and_benchmark(model, onnx_bytes, args):
    x = validation_images(args)
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    diffs = compare_onnx_torch(model, sess, x)
    max_diff = max(diffs.values())
    ok = max_diff < 1e-4
    if ok:
        verdict = "OK"
    else:
        verdict = "FALHOU"
    print(f"[onnx] diferença máx. vs PyTorch: {max_diff:.2e} → {verdict}")

    timing, reps = benchmark_cpu(sess, x, args)
    return {"max_abs_diff_vs_torch": max_diff, "per_output_diff": diffs,
            "valid": bool(ok), "n_images_checked": len(x),
            "cpu_timing": timing, "cpu_timing_reps": reps,
            "cpu": cpu_name(), "providers": ["CPUExecutionProvider"]}


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def finish_axes(fig, ax, path):
    for a in ax:
        a.set_xlabel("época")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_phase1(history, path):
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(h["epoch"], h["train_loss"], marker="o", label="total")
    ax[0].plot(h["epoch"], h["train_ce_decade"], marker="o", label="CE década")
    ax[0].plot(h["epoch"], h["train_nll_age"], marker="o", label="NLL idade")
    ax[0].plot(h["epoch"], h["train_ce_gender"], marker="o", label="CE género")
    ax[0].set_title("Perdas de treino (UTKFace train)")
    ax[0].legend()
    ax[1].plot(h["epoch"], h["val_mae"], marker="o", label="MAE")
    ax[1].plot(h["epoch"], h["val_rmse"], marker="o", label="RMSE")
    ax[1].set_title("Idade aparente — UTKFace val (anos)")
    ax[1].legend()
    ax[2].plot(h["epoch"], h["val_gender_macro_f1"], marker="o", label="F1 macro género")
    ax[2].plot(h["epoch"], h["val_decade_acc"], marker="o", label="acc. década")
    ax[2].set_title("UTKFace val")
    ax[2].legend()
    finish_axes(fig, ax, path)


def plot_phase2(history, path):
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h["epoch"], h["train_loss"], marker="o")
    ax[0].set_title("Perda de treino (AffectNet train)")
    ax[1].plot(h["epoch"], h["val_acc"], marker="o", label="accuracy")
    ax[1].plot(h["epoch"], h["val_balanced_acc"], marker="o", label="balanced acc.")
    ax[1].plot(h["epoch"], h["val_macro_f1"], marker="o", label="F1 macro")
    ax[1].set_title("Expressão visível — AffectNet val")
    ax[1].legend()
    finish_axes(fig, ax, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Treino do modelo multi-tarefa do M4 (B3).")
    ap.add_argument("--phase", choices=["1", "2", "all"], default="all")
    ap.add_argument("--smoke", action="store_true",
                    help="teste rápido: 1 época, poucos batches, saídas em results/tmp/")
    ap.add_argument("--smoke-batches", type=int, default=10)
    ap.add_argument("--smoke-val", type=int, default=512)
    ap.add_argument("--epochs1", type=int, default=20)
    ap.add_argument("--epochs2", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--w-dec", type=float, default=1.0)
    ap.add_argument("--w-nll", type=float, default=1.0)
    ap.add_argument("--w-gender", type=float, default=1.0)
    ap.add_argument("--border-p", type=float, default=0.5)
    ap.add_argument("--border-max", type=int, default=15)
    ap.add_argument("--min-det-score", type=float, default=0.5)
    ap.add_argument("--coverage", type=float, default=0.80,
                    help="cobertura-alvo do intervalo da idade (k = percentil)")
    ap.add_argument("--cpu", action="store_true", help="forçar CPU no treino")
    return ap.parse_args()


def base_config(args, dev):
    """Partes do config.json que não dependem do treino."""
    age_decoding = (f"idade = clip(μ·{AGE_SCALE:.0f}, {AGE_MIN:.0f}, {AGE_MAX:.0f}); "
                    f"σ = exp(0.5·clip(log σ², {LOGVAR_MIN}, {LOGVAR_MAX}))·{AGE_SCALE:.0f}")
    return {
        "model": {"backbone": "ResNet-18 (torchvision, ImageNet IMAGENET1K_V1)",
                  "shared": "conv1+bn1+relu+maxpool+layer1-3",
                  "task_blocks": "3 cópias do layer4 + GAP + FC",
                  "outputs": {"age": "10 = 8 logits de década + μ + log σ² (idade/100)",
                              "gender": 2, "expression": 8}},
        "preprocessing": {
            "input": "float32 (N, 3, 112, 112), BGR, 0-255",
            "crop": "recorte ArcFace 112 → to_attr_crop (template AffectNet, 112)",
            "inside_model": "BGR→RGB, (x - mean*255) / (std*255)",
            "mean_rgb": IMAGENET_MEAN, "std_rgb": IMAGENET_STD},
        "labels": {"decades": DECADE_LABELS, "gender": GENDER_NAMES,
                   "expression": EXPR_NAMES, "age_decoding": age_decoding},
        "augmentation": {"hflip": 0.5, "scale": [0.9, 1.1], "translate_px": 4,
                         "brightness_contrast_saturation": 0.2,
                         "black_borders": {"p": args.border_p, "max_px": args.border_max,
                                           "sides": "1-3 ao acaso"},
                         "only_train": True},
        "args": vars(args),
        "seed": args.seed,
        "env": env_info(dev),
        "smoke": args.smoke,
    }


def export_and_check(model, args, out_dir, models_dir):
    onnx_path = models_dir / "multitask.onnx"
    data = export_onnx(model, onnx_path)
    onnx_info = validate_and_benchmark(model, data, args)
    onnx_info["path"] = str(onnx_path.relative_to(ROOT))
    onnx_info["opset"] = 17
    onnx_info["inputs"] = {"input": "float32 [batch,3,112,112] BGR 0-255"}
    onnx_info["outputs"] = {"age": "[batch,10]", "gender": "[batch,2]",
                            "expression": "[batch,8]"}
    update_config(out_dir, {"onnx": onnx_info})


def main():
    # σ, → na consola do Windows
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    set_seed(args.seed)
    if torch.cuda.is_available() and not args.cpu:
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")
    torch.backends.cudnn.benchmark = True

    if args.smoke:
        out_dir = ROOT / "results" / "tmp" / "multitask_smoke"
        models_dir = out_dir
    else:
        out_dir = ROOT / "results" / "multitask"
        models_dir = ROOT / "models" / "attributes"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        print(f"[dispositivo] {dev} ({torch.cuda.get_device_name(0)})")
    else:
        print(f"[dispositivo] {dev}")
    print(f"[saídas] {out_dir.relative_to(ROOT)} · {models_dir.relative_to(ROOT)}")

    update_config(out_dir, base_config(args, dev))

    model = MultiTaskNet(pretrained=True).to(dev)
    if args.phase in ["1", "all"]:
        train_phase1(model, dev, args, out_dir, models_dir)
    if args.phase in ["2", "all"]:
        train_phase2(model, dev, args, out_dir, models_dir)
        export_and_check(model, args, out_dir, models_dir)
    print(f"\n[ok] config: {(out_dir / 'config.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()

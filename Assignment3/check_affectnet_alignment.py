"""
B2 §2.2 — Template de alinhamento do AffectNet (Kaggle "aligned") vs. ArcFace
=============================================================================

Pergunta: as imagens 112×112 do AffectNet estão no template ArcFace de 5
pontos (o do `FaceAligner`)? Resultado (D3, opção 2): NÃO — estão alinhadas
com um template ~1,23× mais apertado. Em vez de realinhar o AffectNet (o que
metia bordas pretas), os atributos usam o template do AffectNet, obtido a
partir do recorte ArcFace por uma semelhança FIXA (`src/attr_alignment.py`).
Este script estima esse template e verifica que é consistente.

Procedimento
------------
1. Amostra de `--n-per-class` imagens por classe (seed fixa) de `--split`.
2. Margem preta de `--pad` × lado (a cara ocupa a imagem quase toda e o SCRFD
   precisa de contexto).
3. SCRFD-10GF (`det_10g.onnx`), cara de maior confiança, 5 landmarks, de volta
   às coordenadas da imagem original.
4. Template do AffectNet = MEDIANA dos landmarks por ponto (robusta a erros
   do detetor). Dispersão = distância de cada landmark ao template.
5. Comparação com o template ArcFace: erro por ponto e semelhança
   imagem → ArcFace (escala, rotação, translação).
6. Semelhança fixa ArcFace → AffectNet (a usar em `to_attr_crop`) e
   verificação de ida e volta: original → recorte ArcFace → `to_attr_crop`
   deve devolver uma imagem ≈ original (erro de reconstrução em px).

Nota: o recorte ArcFace é feito aqui com `warp_to` (landmarks → template,
aplicado diretamente). Desde a correção de 26/11, o `FaceAligner` dá
exatamente o mesmo recorte (e o mesmo que o `norm_crop` do InsightFace).

Saídas (em --out, por omissão results/affectnet_alignment/)
-----------------------------------------------------------
  landmarks.csv   uma linha por imagem (landmarks, erros, transformação)
  template.json   template do AffectNet + semelhança ArcFace → AffectNet
  summary.json    números agregados (dispersão, comparação com ArcFace)
  check.png       original | recorte ArcFace | to_attr_crop(recorte ArcFace)

Utilização
----------
    python check_affectnet_alignment.py --n-per-class 50
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage import transform as trans

from src.face_alignment import _ARCFACE_DST_112

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models" / "buffalo_l"
CLASSES = ["anger", "disgust", "fear", "happy", "sad", "surprise",
           "neutral", "contempt"]
POINTS = ["eye_r", "eye_l", "nose", "mouth_r", "mouth_l"]
ARC = _ARCFACE_DST_112.astype(np.float64)


def imread(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(p.suffix, img)[1].tofile(str(p))


def similarity(src, dst):
    """Matriz 3×3 da semelhança que leva src → dst (mínimos quadrados)."""
    try:
        t = trans.SimilarityTransform.from_estimate(src, dst)   # skimage>=0.26
    except AttributeError:
        t = trans.SimilarityTransform()
        t.estimate(src, dst)
    return t.params


def decompose(M):
    return {"scale": float(np.sqrt(abs(np.linalg.det(M[:2, :2])))),
            "rot_deg": float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))),
            "tx": float(M[0, 2]),
            "ty": float(M[1, 2])}


def warp_to(img, src_pts, dst_pts, size=112):
    """Recorte size×size em que src_pts (na imagem) caem em dst_pts."""
    M = similarity(src_pts, dst_pts)[:2]      # imagem → recorte (direto)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def sample(root, n_per_class, seed):
    rng = random.Random(seed)
    out = []
    for c in range(len(CLASSES)):
        files = sorted((root / str(c)).iterdir())
        for f in rng.sample(files, n_per_class):
            out.append((f, c))
    return out


def draw_points(img, pts, color, scale, r=3):
    for x, y in pts:
        center = (int(round(x * scale)), int(round(y * scale)))
        cv2.circle(img, center, r, color, -1, cv2.LINE_AA)


def label(img, txt):
    cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2,
                cv2.LINE_AA)
    cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
                cv2.LINE_AA)


def r2(x):
    return round(float(x), 2)


def points_dict(values):
    """{ponto: valor arredondado} para os 5 pontos."""
    d = {}
    for i in range(len(POINTS)):
        v = values[i]
        if np.ndim(v) == 0:
            d[POINTS[i]] = r2(v)
        else:
            d[POINTS[i]] = [r2(v[0]), r2(v[1])]
    return d


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--n-per-class", type=int, default=50)
    ap.add_argument("--pad", type=float, default=0.5,
                    help="margem preta, fração do lado (0,5 → 112 passa a 224)")
    ap.add_argument("--det-size", type=int, default=320)
    ap.add_argument("--det-thresh", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-fig", type=int, default=6)
    ap.add_argument("--out", default="results/affectnet_alignment")
    return ap.parse_args()


def detect_landmarks(det, items, args):
    """1) Landmarks de todas as imagens."""
    rows, kps_all, imgs = [], [], []
    size = (args.det_size, args.det_size)
    for path, c in items:
        img = imread(path)
        h, w = img.shape[:2]
        p = int(round(args.pad * max(h, w)))
        padded = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT)
        boxes, kpss = det.detect(padded, input_size=size)
        row = {"file": path.name, "class_idx": c, "class": CLASSES[c], "h": h, "w": w}
        if boxes is None or len(boxes) == 0:
            row["detected"] = False
            rows.append(row)
            continue
        i = int(np.argmax(boxes[:, 4]))
        # coords. na imagem original, normalizadas para a escala 112
        kps = (kpss[i] - p) * np.array([112.0 / w, 112.0 / h])
        row["detected"] = True
        row["det_score"] = float(boxes[i, 4])
        row.update(decompose(similarity(kps, ARC)))
        for j in range(len(POINTS)):
            row[f"{POINTS[j]}_x"] = float(kps[j, 0])
            row[f"{POINTS[j]}_y"] = float(kps[j, 1])
        rows.append(row)
        kps_all.append(kps)
        imgs.append((img, kps, c))
    return pd.DataFrame(rows), np.stack(kps_all), imgs


def affectnet_region(M_fix):
    # região do AffectNet vista no recorte ArcFace (deve caber em [0, 112])
    inv = np.linalg.inv(M_fix)
    corners = np.array([[0, 0, 1], [112, 0, 1], [0, 112, 1], [112, 112, 1]], float)
    corners = corners @ inv.T
    xy = corners[:, :2]
    inside = bool((xy >= -0.5).all() and (xy <= 112.5).all())
    return xy, inside


def roundtrip(imgs, M_fix, n_fig):
    """4) Ida e volta: original → ArcFace → to_attr_crop ≈ original."""
    rec_err = []
    fig = []
    classes_in_fig = []
    for img, kps, c in imgs:
        if img.shape[:2] != (112, 112):
            img112 = cv2.resize(img, (112, 112))
        else:
            img112 = img
        arc = warp_to(img112, kps, ARC)
        back = cv2.warpAffine(arc, M_fix[:2], (112, 112), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = 8                                               # ignora a orla
        diff = back[m:-m, m:-m].astype(float) - img112[m:-m, m:-m].astype(float)
        rec_err.append(float(np.abs(diff).mean()))
        if len(fig) < n_fig and c not in classes_in_fig:
            fig.append((img112, kps, arc, c, back))
            classes_in_fig.append(c)
    return rec_err, fig


def make_summary(args, df, K, T_aff, d_aff, d_arc, fix, corners, inside, rec_err):
    ok = df["detected"].astype(bool)
    fix_rounded = {}
    for k in fix:
        fix_rounded[k] = round(fix[k], 3)
    return {
        "split": args.split, "n_images": len(df), "n_detected": len(K),
        "pad": args.pad, "det_size": args.det_size,
        "det_thresh": args.det_thresh, "seed": args.seed,
        "template_affectnet": points_dict(T_aff),
        "template_arcface": points_dict(ARC),
        "dispersion_px": {
            "mean": r2(d_aff.mean()), "median": r2(np.median(d_aff)),
            "p90": r2(np.percentile(d_aff, 90)),
            "by_point_mean": points_dict(d_aff.mean(0)),
            "by_point_std_xy": points_dict(K.std(axis=0)),
            "pct_images_mean_err_le_3px": r2(100 * (d_aff.mean(1) <= 3).mean()),
        },
        "vs_arcface_px": {
            "mean": r2(d_arc.mean()),
            "by_point_mean": points_dict(d_arc.mean(0)),
            "image_to_arcface_median": {
                "scale": round(float(df.loc[ok, "scale"].median()), 3),
                "rot_deg_abs": r2(df.loc[ok, "rot_deg"].abs().median()),
                "tx": r2(df.loc[ok, "tx"].median()),
                "ty": r2(df.loc[ok, "ty"].median())},
        },
        "arcface_to_affectnet": fix_rounded,
        "affectnet_region_inside_arcface_crop": inside,
        "affectnet_corners_in_arcface_crop": corners.round(1).tolist(),
        "roundtrip_abs_err_gray_levels": {"mean": r2(np.mean(rec_err)),
                                          "median": r2(np.median(rec_err))},
    }


def make_figure(fig, T_aff, path):
    # 5) Figura -----------------------------------------------------------
    # verde = SCRFD | azul = template AffectNet | vermelho = template ArcFace
    S = 3
    big = (112 * S, 112 * S)
    tiles = []
    for img, kps, arc, c, back in fig:
        a = cv2.resize(img, big, interpolation=cv2.INTER_CUBIC)
        draw_points(a, ARC, (0, 0, 255), S)
        draw_points(a, T_aff, (255, 0, 0), S)
        draw_points(a, kps, (0, 255, 0), S, r=2)
        label(a, f"{CLASSES[c]} (original)")
        b = cv2.resize(arc, big, interpolation=cv2.INTER_CUBIC)
        draw_points(b, ARC, (0, 0, 255), S)
        label(b, "recorte ArcFace 112")
        d = cv2.resize(back, big, interpolation=cv2.INTER_CUBIC)
        draw_points(d, T_aff, (255, 0, 0), S)
        label(d, "to_attr_crop(ArcFace)")
        sep = np.full((112 * S, 6, 3), 255, np.uint8)
        tiles.append(np.hstack([a, sep, b, sep, d]))

    gap = np.full((8, tiles[0].shape[1], 3), 255, np.uint8)
    parts = []
    for t in tiles:
        parts.append(t)
        parts.append(gap)
    imwrite(path, np.vstack(parts[:-1]))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()

    from insightface.model_zoo.scrfd import SCRFD
    det = SCRFD(model_file=str(MODELS / "det_10g.onnx"))
    det.prepare(-1, input_size=(args.det_size, args.det_size), det_thresh=args.det_thresh)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    items = sample(ROOT / "data" / "AffectNet" / args.split, args.n_per_class, args.seed)

    df, K, imgs = detect_landmarks(det, items, args)        # K: (n, 5, 2)

    # 2) Template do AffectNet e dispersão --------------------------------
    T_aff = np.median(K, axis=0)                            # (5, 2)
    d_aff = np.linalg.norm(K - T_aff, axis=2)               # (n, 5)
    d_arc = np.linalg.norm(K - ARC, axis=2)
    ok = df["detected"].astype(bool)
    df.loc[ok, "err_affectnet_px"] = d_aff.mean(axis=1)
    df.loc[ok, "err_arcface_px"] = d_arc.mean(axis=1)

    # 3) Semelhança fixa ArcFace → AffectNet ------------------------------
    M_fix = similarity(ARC, T_aff)
    fix = decompose(M_fix)
    corners, inside = affectnet_region(M_fix)

    rec_err, fig = roundtrip(imgs, M_fix, args.n_fig)

    df.to_csv(out / "landmarks.csv", index=False)

    template = {
        "description": "Template de 5 pontos do AffectNet (Kaggle aligned), "
                       "112x112. Mediana dos landmarks SCRFD. Ordem: " +
                       ", ".join(POINTS),
        "points_112": T_aff.round(4).tolist(),
        "arcface_to_affectnet_2x3": M_fix[:2].round(6).tolist(),
        "n_images": len(K), "split": args.split, "seed": args.seed,
    }
    (out / "template.json").write_text(json.dumps(template, indent=2), encoding="utf-8")

    summary = make_summary(args, df, K, T_aff, d_aff, d_arc, fix, corners, inside, rec_err)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    make_figure(fig, T_aff, out / "check.png")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaídas em {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

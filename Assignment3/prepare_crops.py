"""
B2 §2.3 — Recortes de 112 para os atributos (template do AffectNet, D3)
=======================================================================

Gera, uma só vez, os recortes que o modelo multi-tarefa vê no treino e na
avaliação, com EXATAMENTE o mesmo pré-processamento que a app:

    imagem → margem preta → SCRFD-10GF (cara de maior confiança, 5 landmarks)
           → FaceAligner(112) (template ArcFace) → to_attr_crop (template AffectNet)

O AffectNet NÃO passa por aqui: já vem no template do AffectNet
(`check_affectnet_alignment.py`, D3).

Margem preta
------------
As imagens do UTKFace (200×200) e do BTFER (256×256) estão cortadas rente à
cara e, sem contexto, o detetor falha ou devolve caixas cortadas. Por omissão
usa-se 0,1 do lado (a margem do baseline, D7, com 100 % de deteções no UTKFace
`test`). Se não houver deteção, tenta-se UMA vez com `--retry-pad` (0,5); a
margem usada fica registada no manifest. A margem só serve para o detetor:
o recorte final é sempre o alinhado.

Saídas
------
  data/crops112/utkface/<mesmo nome>
  data/crops112/btfer/<Classe>/<mesmo nome>
  data/crops112/fgnet/<mesmo nome>
  data/crops112/manifest.csv       uma linha por imagem com recorte (score,
                                   margem usada, tamanho da cara, nitidez,
                                   fração de borda preta no recorte)
  results/crops112_failures.csv    imagens sem deteção (nem com a 2.ª margem)
  results/crops112_summary.json    contagens por dataset, parâmetros e tempo

Utilização
----------
    python prepare_crops.py                       # os três datasets
    python prepare_crops.py --datasets btfer --limit 20   # teste rápido
    python prepare_crops.py --overwrite           # refaz os que já existem
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.attr_alignment import to_attr_crop
from src.data_types import Detection, Frame
from src.face_alignment import FaceAligner

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models" / "buffalo_l"
DATA = ROOT / "data"
OUT = DATA / "crops112"
IMG_EXT = [".jpg", ".jpeg", ".png", ".bmp"]


def imread(p):
    buf = np.fromfile(str(p), np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(p))


def images_in(folder):
    files = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            files.append(p)
    return files


def list_images(name):
    """(origem, destino relativo a data/crops112) para cada imagem."""
    items = []
    if name == "utkface":
        for p in images_in(DATA / "UTKFace"):
            items.append((p, Path("utkface") / p.name))
    elif name == "btfer":
        for cls in sorted((DATA / "BTFER").iterdir()):
            if not cls.is_dir():
                continue
            for p in images_in(cls):
                items.append((p, Path("btfer") / cls.name / p.name))
    elif name == "fgnet":
        for p in images_in(DATA / "FGNET" / "images"):
            items.append((p, Path("fgnet") / p.name))
    else:
        raise ValueError(name)
    return items


class Cropper:
    """Margem → SCRFD → FaceAligner(112) → to_attr_crop."""

    def __init__(self, det_size, det_thresh, pad, retry_pad):
        from insightface.model_zoo.scrfd import SCRFD
        f = MODELS / "det_10g.onnx"
        if not f.exists():
            raise FileNotFoundError(f"Falta {f}. Ver models/README.md.")
        self.det = SCRFD(model_file=str(f))
        self.det.prepare(-1, input_size=(det_size, det_size), det_thresh=det_thresh)
        self.det_size = det_size
        self.pads = [pad]
        if retry_pad:
            self.pads.append(retry_pad)
        self.aligner = FaceAligner(out_size=112)

    def detect_best(self, img):
        """Cara de maior confiança, ou None."""
        boxes, kpss = self.det.detect(img, input_size=(self.det_size, self.det_size))
        if boxes is None or len(boxes) == 0 or kpss is None:
            return None, 0
        i = int(np.argmax(boxes[:, 4]))
        d = Detection(bbox=boxes[i, :4].astype(np.float32),
                      confidence=float(boxes[i, 4]),
                      landmarks=kpss[i].astype(np.float32))
        return d, len(boxes)

    def border_fraction(self, padded_shape, p, h, w, d):
        # fração do recorte que cai fora da imagem original (borda preta):
        # passa uma máscara de 1s pelo mesmo pipeline
        mask = np.zeros(padded_shape, np.uint8)
        mask[p:p + h, p:p + w] = 255
        m = to_attr_crop(self.aligner.align(Frame(mask, 0.0, 0, 0.0), d).image, 112)
        return float((m[:, :, 0] < 128).mean())

    def __call__(self, img):
        h, w = img.shape[:2]
        for pad in self.pads:
            p = int(round(pad * max(h, w)))
            padded = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT)
            d, n_faces = self.detect_best(padded)
            if d is None:
                continue
            fc = self.aligner.align(Frame(padded, 0.0, 0, 0.0), d)
            crop = to_attr_crop(fc.image, 112)
            x1, y1, x2, y2 = d.bbox
            info = {"det_score": round(d.confidence, 4),
                    "pad_used": pad,
                    "n_faces": int(n_faces),
                    "face_px": round(float(max(x2 - x1, y2 - y1)), 1),
                    "laplacian_var": round(fc.laplacian_var, 1),
                    "border_frac": round(self.border_fraction(padded.shape, p, h, w, d), 4)}
            return crop, info
        return None, {}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--datasets", nargs="+", default=["utkface", "btfer", "fgnet"],
                    choices=["utkface", "btfer", "fgnet"])
    ap.add_argument("--pad", type=float, default=0.10,
                    help="margem preta, fração do lado (D7)")
    ap.add_argument("--retry-pad", type=float, default=0.50,
                    help="2.ª tentativa se não houver deteção (0 = desliga)")
    ap.add_argument("--det-size", type=int, default=320)
    ap.add_argument("--det-thresh", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0,
                    help="só as N primeiras imagens por dataset (teste)")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def load_old_manifest(manifest_f, overwrite):
    if manifest_f.exists() and not overwrite:
        return pd.read_csv(manifest_f)
    return pd.DataFrame(columns=["dataset", "src", "dst"])


def dataset_summary(name, rows, n_items, counts, seconds):
    border = []
    for r in rows:
        if r["dataset"] == name:
            border.append(r["border_frac"])
    border = np.array(border)
    n_new = counts["ok"] + counts["fail"]

    s = {"n_images": n_items, "n_cropped": counts["ok"]}
    if len(border) > 0:
        s["border_frac_mean"] = round(float(border.mean()), 4)
        s["pct_border_gt_5pct"] = round(100 * float((border > 0.05).mean()), 1)
    else:
        s["border_frac_mean"] = None
        s["pct_border_gt_5pct"] = None
    s["n_skipped_existing"] = counts["skip"]
    s["n_failed"] = counts["fail"]
    s["n_needed_retry_pad"] = counts["retry"]
    s["seconds"] = round(seconds, 1)
    if n_new > 0:
        s["ms_per_image"] = round(1000 * seconds / n_new, 1)
    else:
        s["ms_per_image"] = None
    return s


def process_dataset(name, crop, args, done, rows, fails):
    """Recorta um dataset; acrescenta a `rows` e `fails`. Devolve o resumo."""
    items = list_images(name)
    if args.limit:
        items = items[:args.limit]
    counts = {"skip": 0, "ok": 0, "fail": 0, "retry": 0}
    t0 = time.perf_counter()

    for k in range(1, len(items) + 1):
        src, rel = items[k - 1]
        dst = OUT / rel
        src_txt = src.relative_to(ROOT).as_posix()
        if rel.as_posix() in done and dst.exists():
            counts["skip"] += 1
            continue
        img = imread(src)
        if img is None:
            fails.append({"dataset": name, "src": src_txt, "reason": "leitura falhou"})
            counts["fail"] += 1
            continue
        out, info = crop(img)
        if out is None:
            fails.append({"dataset": name, "src": src_txt, "reason": "sem deteção"})
            counts["fail"] += 1
            continue
        imwrite(dst, out)
        row = {"dataset": name, "src": src_txt, "dst": rel.as_posix()}
        row.update(info)
        rows.append(row)
        counts["ok"] += 1
        if info["pad_used"] != args.pad:
            counts["retry"] += 1
        if k % 1000 == 0 or k == len(items):
            el = time.perf_counter() - t0
            print(f"[{name}] {k}/{len(items)}  ok={counts['ok']} falhas={counts['fail']} "
                  f"já feitos={counts['skip']}  {el:.0f}s", flush=True)

    return dataset_summary(name, rows, len(items), counts, time.perf_counter() - t0)


def save_manifest(old, rows, manifest_f):
    # manifest: junta as linhas novas às já existentes (retoma)
    new = pd.DataFrame(rows)
    if len(old) == 0:
        man = new
    elif len(new) == 0:
        man = old
    else:
        old_kept = old[~old["dst"].isin(new["dst"])]
        man = pd.concat([old_kept, new], ignore_index=True)
    if len(man) > 0:
        OUT.mkdir(parents=True, exist_ok=True)
        man.sort_values("dst").to_csv(manifest_f, index=False)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()

    crop = Cropper(args.det_size, args.det_thresh, args.pad, args.retry_pad or None)
    manifest_f = OUT / "manifest.csv"
    old = load_old_manifest(manifest_f, args.overwrite)
    done = set(old["dst"])

    rows, fails, summary = [], [], {}
    t_start = time.perf_counter()
    for name in args.datasets:
        summary[name] = process_dataset(name, crop, args, done, rows, fails)
        print(f"[{name}] feito: {summary[name]}")

    save_manifest(old, rows, manifest_f)

    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    pd.DataFrame(fails, columns=["dataset", "src", "reason"]).to_csv(
        res / "crops112_failures.csv", index=False)
    summary["params"] = {"pad": args.pad, "retry_pad": args.retry_pad,
                         "det_model": "SCRFD-10GF (buffalo_l/det_10g.onnx)",
                         "det_size": args.det_size, "det_thresh": args.det_thresh,
                         "pipeline": "pad -> SCRFD -> FaceAligner(112) -> "
                                     "to_attr_crop (template AffectNet)",
                         "limit": args.limit}
    summary["hardware"] = {"cpu": platform.processor(), "machine": platform.machine(),
                           "onnxruntime": "CPU"}
    summary["total_seconds"] = round(time.perf_counter() - t_start, 1)
    (res / "crops112_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRecortes em {OUT.relative_to(ROOT)}/ · falhas em "
          f"results/crops112_failures.csv · resumo em results/crops112_summary.json")


if __name__ == "__main__":
    main()

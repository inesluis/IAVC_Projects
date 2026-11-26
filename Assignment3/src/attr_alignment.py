"""
Recorte para os atributos (M4) — template do AffectNet
======================================================

As imagens do AffectNet (Kaggle "aligned", 112×112) NÃO estão no template
ArcFace: a cara é ~1,21× maior e os olhos ficam ~10 px mais acima
(`check_affectnet_alignment.py`, 400 imagens do train, dispersão mediana 3 px).

Decisão D3 (opção 2): o modelo de atributos usa o template do AffectNet. O
recorte obtém-se do recorte ArcFace (`FaceCrop` do M3) por uma semelhança
FIXA, sem voltar ao frame: a região do AffectNet cabe inteira dentro do
recorte ArcFace (cantos em ≈ (9, 17) e (102, 110)). Assim:
  - o AffectNet usa-se tal como está (sem bordas pretas, sem perder imagens);
  - o UTKFace, o BTFER e o FG-NET passam por SCRFD → FaceAligner(112) →
    `to_attr_crop`, a mesma função que a app usa (treino = app);
  - o contrato `predict(list[FaceCrop])` não muda.

Uso
---
    from src.attr_alignment import to_attr_crop
    x = to_attr_crop(face_crop.image)     # (112, 112, 3) BGR, geometria AffectNet
"""
from __future__ import annotations

import cv2
import numpy as np

# Template do AffectNet a 112×112 (mediana dos landmarks SCRFD, 400 imagens).
# Ordem: olho dir., olho esq., nariz, boca dir., boca esq. (como o ArcFace).
# Fonte: results/affectnet_alignment/template.json
AFFECTNET_DST_112 = np.array([
    [33.7021, 41.9262],
    [79.2250, 41.4845],
    [56.6689, 69.4242],
    [39.1293, 90.2299],
    [74.2176, 89.6464],
], dtype=np.float32)

# Semelhança ArcFace 112 → AffectNet 112 (coords. ArcFace → coords. AffectNet).
# Escala 1,212, rotação -0,1°, translação (-11,5; -20,5).
_ARCFACE_TO_AFFECTNET_112 = np.array([
    [1.212392, 0.002457, -11.513708],
    [-0.002457, 1.212392, -20.492036],
], dtype=np.float64)


def to_attr_crop(arcface_crop: np.ndarray, out_size: int = 112) -> np.ndarray:
    """Recorte ArcFace (qualquer lado, ex. 112 ou 224) → recorte na geometria
    do AffectNet, out_size × out_size."""
    s_in = arcface_crop.shape[0] / 112.0
    s_out = out_size / 112.0
    # coords. de entrada → ArcFace 112 → AffectNet 112 → coords. de saída
    M = _ARCFACE_TO_AFFECTNET_112.copy()
    M[:, :2] *= s_out / s_in
    M[:, 2] *= s_out
    return cv2.warpAffine(arcface_crop, M, (out_size, out_size),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)

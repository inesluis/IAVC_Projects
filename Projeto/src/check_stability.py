"""
check_stability.py: verificação da estabilidade da câmara e do fps (T2).

Para cada vídeo, numa só passagem por todos os frames:
  1. FPS: lê o instante (timestamp) de cada frame e verifica se o intervalo entre frames
     é constante (CFR) ou variável (VFR), e se há saltos (frames em falta).
  2. ESTABILIDADE: compara ~20 frames espalhados pelo vídeo com o 1.º frame (referência),
     usando pontos-chave ORB + RANSAC, e mede quantos píxeis a imagem se deslocou.
     Se o drone derivar, as linhas das portas (fixas em píxeis) deixam de bater com a estrada.

Saídas:
  - tabela no terminal;
  - results/stability_fps.csv (uma linha por vídeo);
  - figs/stability/<video>.png: 1.º e último frame amostrado sobrepostos a 50%.
    Se a câmara estiver parada, o fundo fica nítido; se se mexeu, aparece "duplicado".

Uso (ambiente cvc-proj; pode ser corrido de qualquer pasta):
    python src/check_stability.py                                   # todos os vídeos (alguns minutos)
    python src/check_stability.py --videos video_000.mp4 video_011.mp4
    python src/check_stability.py --amostras 40                     # mais frames comparados
"""

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# Reutiliza as constantes e a listagem de vídeos do hello.py (mesma pasta src/).
from hello import PROJECT_ROOT, VIDEOS_DIR, listar_videos


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

OUTPUT_CSV = Path("results/stability_fps.csv")   # tabela de resultados
FIGS_DIR = Path("figs/stability")                # imagens de verificação visual

LADO_MAX = 960              # os frames são reduzidos até o lado maior ter 960 px (ORB mais rápido)
N_FEATURES = 3000           # nº máximo de pontos-chave ORB por frame
RATIO_LOWE = 0.75           # teste de Lowe: aceita um par se for claramente melhor que o 2.º melhor
MIN_CORRESPONDENCIAS = 15   # abaixo disto não se confia na estimativa do movimento
RANSAC_LIMIAR_PX = 3.0      # erro máximo (px, imagem reduzida) para um par contar como "inlier"

# Classificação da estabilidade pela deriva máxima (px na resolução ORIGINAL).
# Heurística: um carro visto de cima tem dezenas de píxeis; 20 px já desalinha uma linha de porta.
LIMIAR_ESTAVEL_PX = 5
LIMIAR_INSTAVEL_PX = 20

# Classificação do fps.
LIMIAR_DT_STD_MS = 1.0      # desvio-padrão do intervalo entre frames acima disto → VFR
FATOR_SALTO = 1.5           # intervalo > 1,5 × o esperado conta como "salto" (frame em falta)


# ---------------------------------------------------------------------------
# Funções
# ---------------------------------------------------------------------------

def preparar_frame(frame):
    """
    Converte um frame para a forma usada pelo ORB: tons de cinzento e tamanho reduzido.

    frame: imagem BGR (altura x largura x 3).
    Devolve: (cinzento, escala), onde escala = fator de redução (1.0 se não foi reduzido).
             Para voltar a píxeis originais: valor_original = valor_reduzido / escala.
    """
    altura, largura = frame.shape[:2]
    escala = min(1.0, LADO_MAX / max(altura, largura))
    if escala < 1.0:
        frame = cv2.resize(frame, (round(largura * escala), round(altura * escala)),
                           interpolation=cv2.INTER_AREA)
    cinzento = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cinzento, escala


def estimar_movimento(orb, matcher, ref_kp, ref_des, cinzento, escala):
    """
    Estima quanto um frame se moveu em relação ao frame de referência.

    orb, matcher:      detetor ORB e emparelhador de descritores (criados uma vez por vídeo).
    ref_kp, ref_des:   pontos-chave e descritores do frame de referência.
    cinzento, escala:  frame a comparar, já preparado por preparar_frame().
    Devolve: dicionário com deriva (px originais), rotação (graus), escala (1.0 = igual)
             e nº de inliers; ou None se não houver correspondências suficientes.

    Método: ORB encontra pontos-chave nos dois frames; emparelham-se os descritores;
    RANSAC estima uma transformação de semelhança (translação + rotação + escala),
    ignorando os pares errados (incluindo os pontos em carros, que se movem).
    """
    kp, des = orb.detectAndCompute(cinzento, None)        # kp = pontos-chave; des = descritores
    if des is None or ref_des is None or len(kp) < MIN_CORRESPONDENCIAS:
        return None

    pares = matcher.knnMatch(des, ref_des, k=2)           # os 2 melhores candidatos de cada ponto
    bons = [m for par in pares if len(par) == 2
            for m, n in [par] if m.distance < RATIO_LOWE * n.distance]
    if len(bons) < MIN_CORRESPONDENCIAS:
        return None

    pts_frame = np.float32([kp[m.queryIdx].pt for m in bons])     # posições no frame atual
    pts_ref = np.float32([ref_kp[m.trainIdx].pt for m in bons])   # posições na referência

    # M = matriz 2x3 que leva pontos do frame atual para a referência.
    M, inliers = cv2.estimateAffinePartial2D(pts_frame, pts_ref, method=cv2.RANSAC,
                                             ransacReprojThreshold=RANSAC_LIMIAR_PX)
    if M is None:
        return None

    # Deriva = maior deslocamento de um dos 4 cantos da imagem (capta translação, rotação e zoom).
    altura, largura = cinzento.shape[:2]
    cantos = np.float32([[0, 0], [largura, 0], [0, altura], [largura, altura]])
    cantos_transformados = cantos @ M[:, :2].T + M[:, 2]
    deriva_px = float(np.linalg.norm(cantos_transformados - cantos, axis=1).max()) / escala

    return {
        "deriva_px": deriva_px,
        "rotacao_graus": math.degrees(math.atan2(M[1, 0], M[0, 0])),
        "escala": math.hypot(M[0, 0], M[1, 0]),
        "inliers": int(inliers.sum()),
    }


def analisar_fps(timestamps_ms, fps_nominal):
    """
    Verifica se o intervalo entre frames é constante.

    timestamps_ms: lista com o instante (ms) de cada frame, lida do vídeo.
    fps_nominal:   fps declarado no ficheiro.
    Devolve: dicionário com fps medido, intervalo esperado/mín./máx./desvio-padrão (ms),
             nº de saltos e o tipo ("CFR", "VFR" ou "desconhecido").
    """
    dts = np.diff(np.asarray(timestamps_ms, dtype=float))   # dts = intervalos entre frames seguidos
    dt_esperado = 1000.0 / fps_nominal if fps_nominal > 0 else float("nan")

    # Se todos os instantes forem iguais, o OpenCV não deu timestamps reais.
    if len(dts) == 0 or np.allclose(dts, 0):
        return {"fps_medido": float("nan"), "dt_esperado_ms": dt_esperado, "dt_min_ms": float("nan"),
                "dt_max_ms": float("nan"), "dt_std_ms": float("nan"), "n_saltos": 0,
                "tipo_fps": "desconhecido"}

    n_saltos = int((dts > FATOR_SALTO * dt_esperado).sum())
    dt_std = float(dts.std())
    tipo = "CFR" if dt_std < LIMIAR_DT_STD_MS and n_saltos == 0 else "VFR"
    return {
        "fps_medido": 1000.0 / float(dts.mean()),
        "dt_esperado_ms": dt_esperado,
        "dt_min_ms": float(dts.min()),
        "dt_max_ms": float(dts.max()),
        "dt_std_ms": dt_std,
        "n_saltos": n_saltos,
        "tipo_fps": tipo,
    }


def classificar_estabilidade(deriva_max_px):
    """Converte a deriva máxima (px) numa etiqueta: estavel / ligeira / instavel / indeterminado."""
    if deriva_max_px is None or math.isnan(deriva_max_px):
        return "indeterminado"
    if deriva_max_px < LIMIAR_ESTAVEL_PX:
        return "estavel"
    if deriva_max_px < LIMIAR_INSTAVEL_PX:
        return "ligeira"
    return "instavel"


def gravar_sobreposicao(primeiro, ultimo, caminho, texto):
    """
    Grava o 1.º e o último frame amostrado sobrepostos a 50% (verificação a olho).

    primeiro, ultimo: frames BGR do mesmo vídeo.
    caminho:          Path do PNG de saída.
    texto:            legenda escrita no canto da imagem.
    """
    mistura = cv2.addWeighted(primeiro, 0.5, ultimo, 0.5, 0)
    altura, largura = mistura.shape[:2]
    escala = min(1.0, LADO_MAX / max(altura, largura))
    if escala < 1.0:
        mistura = cv2.resize(mistura, (round(largura * escala), round(altura * escala)),
                             interpolation=cv2.INTER_AREA)
    cv2.putText(mistura, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(mistura, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(caminho), mistura)


def analisar_video(caminho, n_amostras):
    """
    Analisa um vídeo: fps (todos os frames) e estabilidade (n_amostras frames).

    caminho:    Path (relativo) do vídeo.
    n_amostras: nº de frames, espalhados pelo vídeo, comparados com o 1.º frame.
    Devolve: dicionário com uma linha da tabela final.
    """
    linha = {"video": caminho.name, "ok": False}
    cap = cv2.VideoCapture(str(caminho))
    if not cap.isOpened():
        return linha

    fps_nominal = cap.get(cv2.CAP_PROP_FPS)
    n_frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # indices_amostra = frames a comparar com a referência, igualmente espaçados do início ao fim.
    indices_amostra = set(np.linspace(0, max(n_frames_meta - 1, 0), n_amostras + 1)
                          .round().astype(int).tolist())

    orb = cv2.ORB_create(nfeatures=N_FEATURES)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)   # distância de Hamming: própria para descritores ORB

    timestamps_ms = []      # instante de cada frame
    movimentos = []         # resultado de estimar_movimento() para cada amostra (ou None)
    ref_kp = ref_des = None # pontos-chave e descritores do frame de referência (1.º frame)
    primeiro = ultimo = None
    indice = 0              # índice do frame atual (0 = primeiro, como no OpenCV)

    while cap.grab():                                    # avança 1 frame sem o descodificar em imagem
        timestamps_ms.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        if indice in indices_amostra:
            ok, frame = cap.retrieve()                   # só converte em imagem os frames amostrados
            if ok:
                cinzento, escala = preparar_frame(frame)
                if ref_des is None:                      # o 1.º frame lido é a referência
                    ref_kp, ref_des = orb.detectAndCompute(cinzento, None)
                    primeiro = frame
                else:
                    movimentos.append(estimar_movimento(orb, matcher, ref_kp, ref_des, cinzento, escala))
                ultimo = frame
        indice += 1
    cap.release()

    validos = [m for m in movimentos if m is not None]   # amostras com estimativa fiável
    deriva_max = max((m["deriva_px"] for m in validos), default=float("nan"))
    deriva_final = validos[-1]["deriva_px"] if validos else float("nan")
    rot_max = max((abs(m["rotacao_graus"]) for m in validos), default=float("nan"))
    escala_max_pct = max((abs(m["escala"] - 1) * 100 for m in validos), default=float("nan"))

    fps_info = analisar_fps(timestamps_ms, fps_nominal)
    estabilidade = classificar_estabilidade(deriva_max)

    if primeiro is not None and ultimo is not None:
        gravar_sobreposicao(primeiro, ultimo, FIGS_DIR / f"{caminho.stem}.png",
                            f"{caminho.name}: deriva max {deriva_max:.1f}px ({estabilidade})")

    linha.update({
        "ok": True,
        "n_frames": indice,
        "fps_nominal": round(fps_nominal, 3),
        "fps_medido": round(fps_info["fps_medido"], 3),
        "dt_esperado_ms": round(fps_info["dt_esperado_ms"], 2),
        "dt_min_ms": round(fps_info["dt_min_ms"], 2),
        "dt_max_ms": round(fps_info["dt_max_ms"], 2),
        "dt_std_ms": round(fps_info["dt_std_ms"], 2),
        "n_saltos": fps_info["n_saltos"],
        "tipo_fps": fps_info["tipo_fps"],
        "deriva_max_px": round(deriva_max, 1),
        "deriva_final_px": round(deriva_final, 1),
        "rotacao_max_graus": round(rot_max, 2),
        "escala_max_pct": round(escala_max_pct, 2),
        "amostras_falhadas": len(movimentos) - len(validos),
        "estabilidade": estabilidade,
    })
    return linha


def imprimir_tabela(linhas):
    """Mostra os resultados no terminal, em colunas alinhadas."""
    cab = (f"{'video':<22}{'fps nom.':>9}{'fps med.':>9}{'dt std':>8}{'saltos':>7}{'fps':>6}"
           f"{'deriva max':>12}{'final':>8}{'rot°':>7}{'zoom%':>7}{'falhas':>7}  estabilidade")
    print(cab)
    print("-" * len(cab))
    for l in linhas:
        if not l["ok"]:
            print(f"{l['video']:<22}  FALHOU a abrir")
            continue
        print(f"{l['video']:<22}{l['fps_nominal']:>9}{l['fps_medido']:>9}{l['dt_std_ms']:>8}"
              f"{l['n_saltos']:>7}{l['tipo_fps']:>6}{l['deriva_max_px']:>12}{l['deriva_final_px']:>8}"
              f"{l['rotacao_max_graus']:>7}{l['escala_max_pct']:>7}{l['amostras_falhadas']:>7}"
              f"  {l['estabilidade']}")


def gravar_csv(linhas, caminho):
    """Grava a tabela em CSV (colunas = todas as chaves que aparecem nas linhas)."""
    colunas = []
    for l in linhas:
        colunas += [k for k in l if k not in colunas]
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=colunas)
        escritor.writeheader()
        escritor.writerows(linhas)


def main():
    """Ponto de entrada: lê as opções, analisa os vídeos, mostra e grava os resultados."""
    parser = argparse.ArgumentParser(description="Estabilidade da câmara e fps dos vídeos (T2).")
    parser.add_argument("--videos", nargs="*", help="nomes dos ficheiros a analisar (omissão: todos)")
    parser.add_argument("--amostras", type=int, default=20,
                        help="nº de frames comparados com o 1.º frame (omissão: 20)")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)   # caminhos relativos (o OpenCV falha com "2º Ano" em caminhos absolutos)

    videos = listar_videos(VIDEOS_DIR)
    if args.videos:
        pedidos = set(args.videos)
        videos = [v for v in videos if v.name in pedidos]
    if not videos:
        print("Nenhum vídeo para analisar.")
        sys.exit(1)

    linhas = []
    for k, v in enumerate(videos, start=1):
        print(f"[{k}/{len(videos)}] {v.name} ...", flush=True)
        linhas.append(analisar_video(v, args.amostras))

    print()
    imprimir_tabela(linhas)
    gravar_csv(linhas, OUTPUT_CSV)
    print(f"\nTabela: {OUTPUT_CSV}  |  imagens: {FIGS_DIR}/")
    sys.exit(0 if all(l["ok"] for l in linhas) else 1)


if __name__ == "__main__":
    main()

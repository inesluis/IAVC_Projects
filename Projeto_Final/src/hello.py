"""
hello.py: teste "hello pipeline" da T0.

Abre cada vídeo de data/videos/, lê o primeiro frame e mostra:
resolução, orientação, fps, número de frames e duração.
Grava também a tabela em results/videos_metadata.csv (1.ª versão do inventário da T2).

Critério de conclusão da T0: este script corre sem erros nos computadores de A e de B.

Uso (com o ambiente cvc-proj ativo; pode ser corrido de qualquer pasta):
    python src/hello.py            # rápido: nº de frames lido dos metadados do ficheiro
    python src/hello.py --contar   # lento: conta também os frames um a um (valor exato)
"""

import argparse          # ler opções da linha de comandos (--contar)
import csv               # escrever a tabela em CSV
import os                # mudar a pasta de trabalho (os.chdir)
import sys               # código de saída do programa (0 = tudo bem, 1 = houve falhas)
from pathlib import Path # manipular caminhos de ficheiros de forma portável

import cv2               # OpenCV: abrir e ler vídeos


# ---------------------------------------------------------------------------
# Constantes (valores fixos usados em todo o script)
# ---------------------------------------------------------------------------

# Pasta raiz do projeto (Projetos/Projeto/).
# __file__ = caminho deste script (src/hello.py); .parent = src/; .parent.parent = Projeto/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Caminhos RELATIVOS à raiz do projeto. Usamos relativos de propósito:
# o OpenCV falha com caminhos absolutos que contêm "2º Ano" (carácter não-ASCII).
VIDEOS_DIR = Path("data/videos")                   # onde estão os vídeos
OUTPUT_CSV = Path("results/videos_metadata.csv")   # onde se grava a tabela

# Extensões de ficheiro aceites como vídeo (em minúsculas).
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov"}


# ---------------------------------------------------------------------------
# Funções
# ---------------------------------------------------------------------------

def listar_videos(pasta):
    """
    Devolve a lista ordenada dos ficheiros de vídeo dentro de `pasta`.

    pasta: Path da pasta a procurar (ex.: data/videos).
    Devolve: lista de Path, por ordem alfabética (video_000, video_001, ...).
    """
    # p percorre cada ficheiro da pasta; fica só se a extensão for de vídeo.
    return sorted(p for p in pasta.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)


def contar_frames(cap):
    """
    Conta os frames que ainda faltam ler num vídeo já aberto, avançando um a um.

    cap: objeto cv2.VideoCapture já aberto.
    Devolve: número de frames lidos a partir da posição atual.

    Porquê: CAP_PROP_FRAME_COUNT vem dos metadados do ficheiro e pode estar errado
    (sobretudo em .mkv ou vídeos recortados). Contar é lento, mas exato.
    """
    n = 0                    # n = contador de frames lidos
    while cap.grab():        # grab() avança 1 frame sem o converter em imagem; False no fim
        n += 1
    return n


def classificar_orientacao(largura, altura):
    """
    Diz se o vídeo é horizontal, vertical ou quadrado.

    largura, altura: dimensões do frame em píxeis.
    Devolve: "horizontal", "vertical" ou "quadrado".
    """
    if largura > altura:
        return "horizontal"
    if altura > largura:
        return "vertical"
    return "quadrado"


def ler_metadados(caminho, contar):
    """
    Abre um vídeo e recolhe as suas características.

    caminho: Path (relativo) do vídeo.
    contar:  True para contar os frames um a um (exato, lento); False para usar os metadados.
    Devolve: dicionário com os campos da tabela; o campo "ok" diz se o vídeo foi lido.
    """
    # cap = "captura": objeto do OpenCV que dá acesso aos frames do vídeo.
    cap = cv2.VideoCapture(str(caminho))

    # info = dicionário com uma linha da tabela final. Começa com valores vazios.
    info = {
        "video": caminho.name,        # nome do ficheiro (ex.: video_000.mp4)
        "largura": None,              # largura do frame, em píxeis
        "altura": None,               # altura do frame, em píxeis
        "orientacao": None,           # horizontal / vertical / quadrado
        "fps": None,                  # frames por segundo, segundo o ficheiro
        "n_frames_meta": None,        # nº de frames segundo os metadados
        "n_frames_contados": None,    # nº de frames contados um a um (só com --contar)
        "duracao_s": None,            # duração em segundos = n_frames / fps
        "ok": False,                  # True se o vídeo abriu e o 1.º frame foi lido
    }

    if not cap.isOpened():            # o ficheiro não abriu (corrompido, codec em falta, caminho errado)
        return info

    fps = cap.get(cv2.CAP_PROP_FPS)                          # fps declarado no ficheiro
    n_frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))   # nº de frames declarado no ficheiro

    # Ler o 1.º frame prova que o vídeo descodifica, e dá as dimensões REAIS da imagem.
    # (Vídeos de telemóvel/drone podem ter uma "rotação" nos metadados; o OpenCV aplica-a
    #  ao frame, por isso as dimensões do frame são mais fiáveis do que CAP_PROP_FRAME_WIDTH.)
    ok, primeiro_frame = cap.read()   # ok = True se leu; primeiro_frame = imagem (altura x largura x 3)
    if not ok:
        cap.release()
        return info

    altura, largura = primeiro_frame.shape[:2]   # shape = (altura, largura, canais)

    # Se pedido, conta os restantes frames (+1 pelo frame que já lemos).
    n_frames_contados = 1 + contar_frames(cap) if contar else None

    cap.release()                     # fechar o vídeo (liberta o ficheiro e a memória)

    # n_frames = valor usado para a duração: o contado, se existir; senão, o dos metadados.
    n_frames = n_frames_contados if n_frames_contados is not None else n_frames_meta
    duracao_s = n_frames / fps if fps > 0 else float("nan")   # nan = "não é um número" (fps inválido)

    info.update({
        "largura": largura,
        "altura": altura,
        "orientacao": classificar_orientacao(largura, altura),
        "fps": round(fps, 3),
        "n_frames_meta": n_frames_meta,
        "n_frames_contados": n_frames_contados,
        "duracao_s": round(duracao_s, 1),
        "ok": True,
    })
    return info


def imprimir_tabela(linhas):
    """
    Mostra os resultados no terminal, em colunas alinhadas.

    linhas: lista de dicionários devolvidos por ler_metadados().
    """
    cabecalho = (f"{'video':<22}{'resolucao':>12}{'orient.':>12}{'fps':>9}"
                 f"{'frames(meta)':>14}{'frames(cont.)':>15}{'duracao(s)':>12}  estado")
    print(cabecalho)
    print("-" * len(cabecalho))
    for info in linhas:               # info = uma linha da tabela (um vídeo)
        if not info["ok"]:
            print(f"{info['video']:<22}{'':>74}  FALHOU a abrir/ler")
            continue
        resolucao = f"{info['largura']}x{info['altura']}"
        contados = "-" if info["n_frames_contados"] is None else info["n_frames_contados"]
        print(f"{info['video']:<22}{resolucao:>12}{info['orientacao']:>12}{info['fps']:>9}"
              f"{info['n_frames_meta']:>14}{contados:>15}{info['duracao_s']:>12}  ok")


def gravar_csv(linhas, caminho):
    """
    Grava a tabela num ficheiro CSV (uma linha por vídeo, com cabeçalho).

    linhas:  lista de dicionários devolvidos por ler_metadados().
    caminho: Path do ficheiro de saída (a pasta é criada se não existir).
    """
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8") as f:   # f = ficheiro aberto para escrita
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        escritor.writeheader()
        escritor.writerows(linhas)


def main():
    """Ponto de entrada: lê as opções, processa todos os vídeos, mostra e grava os resultados."""
    # parser = interpreta as opções escritas na linha de comandos.
    parser = argparse.ArgumentParser(description="Teste 'hello pipeline' (T0): metadados dos vídeos.")
    parser.add_argument("--contar", action="store_true",
                        help="contar os frames um a um (exato, mas lento)")
    args = parser.parse_args()        # args.contar = True se se escreveu --contar

    # Trabalhar a partir da raiz do projeto, para os caminhos relativos funcionarem
    # independentemente da pasta onde o script é chamado.
    os.chdir(PROJECT_ROOT)

    print(f"OpenCV {cv2.__version__}  |  pasta: {VIDEOS_DIR}  |  contar frames: {args.contar}\n")

    videos = listar_videos(VIDEOS_DIR)   # videos = lista de caminhos dos ficheiros de vídeo
    if not videos:
        print(f"Nenhum vídeo encontrado em {VIDEOS_DIR}/")
        sys.exit(1)

    # linhas = resultados de todos os vídeos (um dicionário por vídeo).
    linhas = [ler_metadados(v, args.contar) for v in videos]

    imprimir_tabela(linhas)
    gravar_csv(linhas, OUTPUT_CSV)

    n_falhas = sum(not info["ok"] for info in linhas)   # quantos vídeos não abriram
    print(f"\n{len(linhas)} vídeos, {n_falhas} falhas. Tabela gravada em {OUTPUT_CSV}")
    sys.exit(1 if n_falhas else 0)    # código de saída 1 assinala que algo falhou


if __name__ == "__main__":
    main()

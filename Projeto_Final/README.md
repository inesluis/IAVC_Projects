# Projeto Final: análise de tráfego em rotundas a partir de vídeo de drone

Vídeo → deteção de veículos (YOLO26-OBB) → *tracking* (ByteTrack) → contagens e tempos por acesso.

## Instalação

Testado com Python 3.11 em Windows. Todos os comandos correm na raiz do projeto.

```bash
# Só com GPU NVIDIA (recomendado); sem GPU, saltar este passo
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
```

**Vídeos:** colocar os originais fornecidos na pasta `videos/` (`video_000.mp4` a `video_013.mp4`; o 010 é `.mkv`). As versões `_crop` e `_flip` não são usadas.

**Pesos**, na pasta `weights/`:

| Ficheiro | Uso | Origem |
|---|---|---|
| `yolo26m-obb.pt` | todos os vídeos, exceto 007 e 012 | descarregado automaticamente na primeira execução |
| `yolo26m-obb-finetuned.pt` | vídeos 007 e 012 | fornecido com o projeto |

## Execução

```bash
# 1. Deteção (o passo mais lento; o resultado fica guardado e não se repete)
python src/detect.py videos/video_005.mp4

# 2. Tracking
python src/track.py video_005

# 3. Vídeo com caixas, identificadores e trajetórias
python src/visualize.py videos/video_005.mp4
```

Os resultados ficam em `outputs/video_005/`: `detections.csv`, `tracks.txt` (formato MOTChallenge), os mesmos dados com caixas orientadas (`*_obb.csv`) e `tracking.mp4`. Os formatos estão descritos em `docs/interfaces.md`.

No nosso portátil, a deteção processa cerca de 30 *frames* por segundo com GPU (RTX 3050) e 2 sem GPU. Para um ensaio rápido, `--max-frames 100` no passo 1 processa só o início do vídeo; a avaliação exige o vídeo completo.

### Vídeos 007 (noite) e 012 (plano muito próximo)

Usam o detetor ajustado, com os resultados em `outputs/finetuned/`:

```bash
python src/detect.py videos/video_007.mp4 videos/video_012.mp4 --config configs/detector_finetuned.yaml --out outputs/finetuned
python src/track.py video_007 video_012 --out outputs/finetuned --detection-boxes
```

### Contagens, trajetórias e tempos

*Por preencher (Inês): configuração da cena, comando e ficheiros de saída.*

## Avaliação

Sequências anotadas, em `gt/` (*frames* numerados a partir de 1 no vídeo original):

| Sequência | Vídeo | *Frames* | Uso |
|---|---|---|---|
| `video_005` | 005 | 1–519 (completo) | avaliação |
| `video_006` | 006 | 5000–5899 | avaliação |
| `video_013` | 013 | 1–450 | avaliação |
| `video_007a` | 007 | 101–1300 | *fine-tuning* |
| `video_012a` | 012 | 121–312 | *fine-tuning* |
| `video_012b` | 012 | 2206–2397 | *fine-tuning* |
| `video_007b` | 007 | 1801–2500 | teste do *fine-tuning* |
| `video_012c` | 012 | 6139–6378 | teste do *fine-tuning* |

Depois de correr a deteção e o *tracking* nos vídeos respetivos:

```bash
# Detetor pré-treinado nas cenas diurnas
python src/eval_perception.py video_005 video_006 video_013

# Detetor ajustado nos excertos de teste
python src/eval_perception.py video_007b video_012c --out outputs/finetuned --suffix _finetuned

# Comparação das configurações do tracker
python src/sweep_tracker.py
```

As métricas são escritas em `results/`. Cada execução substitui os ficheiros anteriores.

## *Fine-tuning* (opcional)

`python src/prepare_finetune.py` cria `data/finetune.zip`. O treino corre no Google Colab com `notebooks/finetune_colab.ipynb` e a configuração `configs/train.yaml`.

## Testes

```bash
python -m pytest tests
```

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/` | código |
| `configs/` | parâmetros do detetor, do *tracker*, do treino e dos excertos anotados |
| `gt/` | anotações de referência |
| `results/` | métricas |
| `docs/` | formatos dos ficheiros |
| `report/` | relatório |

## Limitações conhecidas

- Os vídeos 001, 008, 010 e 012 estão acelerados: os tempos em segundos não são válidos.
- A classe (veículo pequeno ou grande) é pouco fiável e não deve ser usada nas estatísticas.

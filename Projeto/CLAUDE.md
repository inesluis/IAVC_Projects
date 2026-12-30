# CLAUDE.md: Projeto Final IAVC (Assign#4)

## Projeto

- Análise de tráfego numa rotunda a partir de vídeo de drone: deteção → *tracking* → portas e estatísticas (contagens, matriz OD, tempo de percurso, tempo de espera).
- Prazo: **10/01/2027, 23h59** (objetivo interno: submeter até 09/01).
- Documentos:
  - `docs/MiniProj.pdf`: enunciado.
  - `docs/Vehicle Counting in Drone-Captured Roundabout Videos.pdf`: diapositivos.
  - `docs/Guia_Projeto_Final.md`: plano, tarefas T0–T14, marcos M1–M5, Anexos A (estrutura), B (formatos) e C (checklist).
  - `docs/analise_artigos/`: fichas dos artigos.
- Grupo de 2. A utilizadora é o **membro B, "Cena e análise"**:
  - responsável por T2 (cena), T6b (GT de eventos), T7 (portas e trajetórias), T8 (estatísticas, incluindo o critério de espera), T10 (avaliação das estatísticas), T11 (`run.py` e integração), README e montagem do ZIP;
  - o membro A trata da deteção, do *tracking*, da avaliação de perceção e do `requirements.txt`.

## Regras obrigatórias

1. **Nunca correr comandos `git` ou `python` sem autorização explícita** da utilizadora para esse comando. Inclui `pip`, `conda`, scripts, notebooks, testes e `python -c`, e também os comandos só de leitura (`git status`, `git log`). Dar o comando e esperar.
2. **Não implementar** código, ficheiros ou ambiente sem ela pedir. Quando pergunta "como faço X" ou "o que é preciso fazer", explicar em passos curtos e simples, oferecer a implementação e esperar pelo "sim".
3. **Trabalhar apenas dentro de `Projetos/Projeto/`.** Não tocar em `Assignment1`–`3`, `Entregas`, `Defesas` nem nos ficheiros da raiz do repositório.
4. **Não apagar nem sobrescrever** ficheiros existentes sem confirmação. O `.gitignore` é gerido por ela.
5. **Não escrever no relatório** (`report/`) sem pedido: o texto do relatório é proposto na conversa.
6. **Os formatos de interface** (Anexo B / `interfaces.md`) só mudam com o acordo de A e B. Assinalar sempre que uma alteração os afete.
7. **Responder em português de Portugal.**

## Ambiente

- Ambiente conda `cvc-proj`: clone de `cvc-a2`, Python 3.11, torch 2.14 + CUDA 13.0, mais `ultralytics`.
- GPU: RTX 5060 Ti, 16 GB.
- O `conda` não está no PATH do PowerShell: usar o Anaconda Prompt.
- O `.venv` da raiz (`Projetos/.venv`, Python 3.14) **não** é o ambiente deste projeto.
- `requirements.txt` com versões fixas: atualizá-lo sempre que se instala um pacote.

## Repositório

- Repositório `IAVC_Projects`, com raiz em `Projetos/`, ramo `Ines`. O membro A tem acesso.
- `data/videos/` e `docs/` estão no `.gitignore`:
  - os vídeos não entram no Git;
  - o que tiver de ser partilhado com A não pode ficar em `docs/`. Os formatos acordados estão em `INTERFACES.md`, na raiz do projeto.

## Convenções de dados

- **Vídeos:** `data/videos/video_000` … `video_013`. As versões `_crop` e `_flip` foram **fornecidas pelo professor**; a escolha da versão que entra no pipeline fica por fechar com A. Os crops `002_crop` e `003_crop` também foram cortados no tempo (têm menos frames do que o original). A configuração da cena só é válida para o ficheiro exato onde foi desenhada.
- **Frames:** numerados a partir de **1** (convenção MOTChallenge). O OpenCV conta a partir de 0.
- **Coordenadas:** em píxeis, com origem no canto superior esquerdo. O ponto de referência do veículo é o **centro da caixa**.
- **Portas:** T/B/L/R. **C** = Centro (rotunda): origem ou destino não observado (definição em `INTERFACES.md`).
- **Tempos:** segundos = frames / fps (o fps vem de `scene_<video>.yaml`).
- **Formatos dos ficheiros:** ver o Anexo B do guia (`detections.csv`, `tracks.txt`, `scene_<video>.yaml`, `journeys.csv`, `summary.json`).

## Armadilhas conhecidas

- **Caminhos com "2º Ano":** o `cv2.imread` falha com caminhos absolutos que contêm "2º Ano" (visto no Assignment 2), e deve assumir-se o mesmo para o `cv2.VideoCapture`. Usar caminhos relativos à pasta do projeto.
- **Dois OpenCV em conflito:** o `ultralytics` instala o `opencv-python`, que entra em conflito com o `opencv-contrib-python`. Manter só o `opencv-contrib-python`.

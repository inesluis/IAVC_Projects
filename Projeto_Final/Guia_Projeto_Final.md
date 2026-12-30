# Guia de Pesquisa e Implementação — Projeto Final (Assign#4)

## Análise de tráfego numa rotunda a partir de vídeo de drone: deteção, *tracking* e estatísticas

> **Fontes analisadas** (lidas na íntegra):
> - **[E]** `docs/MiniProj.pdf`: enunciado oficial, 4 páginas ("Final Assignment", edição 2026/27).
> - **[D]** `docs/Vehicle Counting in Drone-Captured Roundabout Videos.pdf`: diapositivos de apresentação do mini projeto (12 diapositivos).
>
> **Convenção de etiquetas** usada ao longo do guia:
> - **[R]**: requisito explícito nos documentos.
> - **[I]**: requisito implícito (decorre logicamente do que é pedido).
> - **[S]**: sugestão/recomendação deste guia (não é requisito).

---

## Estado do projeto em 30/12/2026

> **Base desta secção**: ficheiros em `docs/para_ines/`, ramo `carolina` (pasta `Projeto_Final/`), `report/main.tex`, `results/`, `src/` e os próprios vídeos.

**Resumo**: a perceção (A) está feita e avaliada. A parte de B está por fazer a partir de T2 e é o caminho crítico até à entrega. Faltam 10 dias para o objetivo de 09/01.

### E.1 Ponto de situação por tarefa

| Tarefa | Resp. | Estado | Feito | Falta |
|---|---|---|---|---|
| T0 Arranque | A+B | Quase feita | Repositório, ambiente, `requirements.txt`, vídeos, teste de GPU, `hello.py` | Fechar os pontos em aberto de `INTERFACES.md` (E.4) |
| T1 Artigos | A+B | Feita | 7 fichas em `docs/analise_artigos/`; escolha do ByteTrack justificada no relatório (§2) | — |
| **T2 Cena** | **B** | **Iniciada** | Inventário (`results/videos_metadata.csv`); `check_stability.py` escrito | Correção da deriva, ferramenta de anotação, YAML e imagens de verificação |
| T3 Deteção | A | Feita | YOLO26m-OBB (DOTA), 14 vídeos processados por inteiro | — |
| T4 *Fine-tuning* | A | Feita | Modelo ajustado para 007 e 012; pesos entregues | — |
| T5 *Tracking* | A | Feita | `tracks.txt` e `tracks_obb.csv` dos 14 vídeos | — |
| T6a GT de perceção | A | Feita | 005 completo, 30 s do 006, 15 s do 013; excertos de 007 e 012 | — |
| **T6b GT de eventos** | **B** | **Por fazer** | — | Tudo |
| **T7 Portas e trajetórias** | **B** | **Por fazer** | — | Tudo |
| **T8 Estatísticas** | **B** | **Por fazer** | Proposta de critério de espera (§2.15) | Tudo |
| T9 Avaliação da perceção | A | Feita | Métricas, sensibilidade e análise de falhas, com *scripts* e tabelas | — |
| **T10 Avaliação das estatísticas** | **B** | **Por fazer** | — | Tudo |
| T11 Integração | A+B | Por fazer | `visualize.py` (caixas, IDs e rastos); `detect()` e `run_tracker()` reutilizáveis | `run.py` (B); ROI, linhas, contadores e matriz OD no vídeo (A) |
| T12 Relatório | A+B | Parte de A escrita | Esqueleto e secções de perceção | 5 caixas "[Por preencher]" e 1 linha da Tabela 1 (B); logótipo (A) |
| T13 / T14 Entrega | A+B | Por fazer | — | README, ZIP, teste de fumo, submissão |

**Marcos**: M1 e M2 só estão cumpridos do lado de A. M3 (23/12) falhou, porque não há pipeline completo. M4 (hoje) só está cumprido na perceção.

### E.2 O que A entregou

- ***Tracks* dos 14 vídeos originais**, sem linhas repetidas. Os centros de `tracks.txt` e `tracks_obb.csv` coincidem (diferença máxima de 0,01 px), por isso B pode usar só o `tracks.txt`.
- **007 e 012** estão em `outputs/finetuned/`, com o modelo ajustado. Os restantes usam o modelo pré-treinado.
- **Resultados** (relatório, §8–9):

| Excerto | Cenário | *Recall* após *tracking* | IDF1 | Trocas de ID | IDs / veículos |
|---|---|---:|---:|---:|---:|
| 005 | dia, tráfego normal | 0,891 | 0,908 | 0 | 26 / 23 |
| 006 (30 s) | dia, filas | 0,982 | 0,990 | 1 | 61 / 59 |
| 013 (15 s) | dia, denso, veículos pequenos | 0,936 | 0,955 | 7 | 103 / 96 |
| 007b | noite, modelo ajustado | 0,991 (detetor) | 0,975 | 0 | 22 / 21 |
| 012c | plano próximo, modelo ajustado | 0,992 (detetor) | 0,962 | 0 | 16 / 16 |

**Já no ramo `carolina`** (pasta `Projeto_Final/`, lido a 30/12; o código não foi executado por B):
- [x] Código: `detect.py`, `track.py`, `visualize.py`, `cvat_tool.py`, `eval_perception.py`, `sweep_tracker.py`, `prepare_finetune.py`, `failure_gallery.py`, com testes e configurações.
- [x] GT de perceção (`gt/`), numerado pelos frames do vídeo original: **005, frames 1–519; 006, frames 5000–5899; 013, frames 1–450**. No 006, só 22 dos 59 veículos aparecem do princípio ao fim dentro do excerto.
- [x] As 10 figuras do relatório, as tabelas de `results/`, o README e o `requirements.txt`.

**Ainda por receber ou esclarecer:**
- [ ] `uc_logo.png` da capa.
- [ ] `detections_obb.csv` (só para repetir o *tracking* sem voltar a correr a deteção; não bloqueia T2 nem T7).
- [ ] Como foi usado o SAM 2 nas anotações: o relatório refere-o, mas não há código no ramo.
- [ ] Porque é que o 013 tem 97 fragmentações em `tracking.csv` e 93 em `tracker_sweep.csv`, com a mesma configuração.

### E.3 O que os dados mostram e que afeta o trabalho de B

1. **O drone mexe-se em vários vídeos.** Linhas fixas em píxeis não servem para o vídeo inteiro.

| Vídeo | Deriva observada | Evidência |
|---|---|---|
| 005 | Estável | Sobreposição do início e do fim nítida |
| 004 | Ligeira | Carros estacionados movem-se até 19 px |
| 000 | Visível | Sobreposição de frames |
| 002 | Até ~64 px, e volta quase ao início | Carro estacionado (ID 8) |
| 003 | Até ~46 px | Carro estacionado (ID 3) |
| 006, 007, 013 | Grande | Sobreposição do início e do fim |
| 001, 008–012 | Por medir | — |

2. **Os vídeos 002 e 003 começam com um ecrã de título** (primeiras deteções nos frames 151 e 167). O `check_stability.py` usa o 1.º frame como referência, por isso **tem de ser corrigido antes de correr** nestes dois.
3. **Há veículos parados e falsos veículos nas *tracks***, porque não houve filtro por ROI. Exemplos: carros estacionados no 004 (IDs 1, 2 e 7) e no 002 (ID 8); no 005, a mancha no pavimento são os **IDs 14 e 31** (326 caixas, o mesmo número do relatório).
4. **As *tracks* têm falhas** de até 45 frames (1,5 s). Um cruzamento pode acontecer dentro de uma falha, por isso é preciso interpolar antes de o testar.
5. ***Tracks* que nascem longe das bordas** podem gerar entradas "C". Contagem aproximada, que inclui veículos parados e falsos: 006, 73 de 1466; 002, 97 de 615; 003, 137 de 428; 000, 36 de 100.
6. **Vídeos acelerados** (001, 008, 010 e 012, segundo A): os tempos só são válidos em frames. Não servem para avaliar tempos.
7. **Bordas**: no 005, o *recall* do detetor é 0,65 junto à borda e 0,86 no resto. As linhas devem ficar afastadas das bordas.
8. **Nem todas as rotundas têm 4 braços em cruz.** O 011 mostra 3 braços e o 012 parece ter 2; em 000, 003, 005 e 009 os braços estão na diagonal; o 013 parece ter mais de 4. É preciso fixar uma regra para atribuir T/B/L/R.

### E.4 Decisões a fechar com A

Há dois contratos: `INTERFACES.md` (B) e `docs/interfaces.md` (A). Nenhum foi alterado; devem passar a um só.

| Ponto | Situação | Proposta |
|---|---|---|
| Versão dos vídeos | **Fechado**: A já fixou os originais | — |
| `class` em `tracks.txt` | **Fechado**: número (0 = pequeno, 1 = grande). A avisa que é pouco fiável | Não usar nas estatísticas |
| Pasta do projeto | A usa `Projeto_Final/` e `videos/`; B usa `Projeto/` e `data/videos/` | Pasta única `Projeto_Final/`, com os caminhos de A |
| Filtro por ROI | A não o faz | Feito por **B**, na análise |
| Sentido "para dentro" | A: um `inward_sign` por porta; B: um por linha | Um por linha (`entry_inward_sign`, `exit_inward_sign`) |
| 007 e 012 | Em `outputs/finetuned/` | Manter: os *scripts* de A contam com essa pasta |
| Braços na diagonal | Por definir | Rodar todos no sentido horário: NO → T, NE → R, SE → B, SO → L |
| Braços inexistentes | Por definir | Omitir a porta no YAML |
| OpenCV | A: `opencv-python` 5.0; B: `opencv-contrib-python` 4.13 | Escolher um só e testar os *scripts* dos dois com ele |
| PyTorch | O README de A indica CUDA 12.6, que não serve para a RTX 5060 Ti de B | Indicar no README a versão CUDA 13.0 para essa GPU |

As *tracks* ocupam cerca de 130 MB. O `.gitignore` de `Projeto_Final/` já exclui `outputs/`, `videos/` e `weights/`; o de `Projeto/` não exclui `outputs/`.

### E.5 Próximas 2 tarefas de B

**Vídeos por ordem**: **005** (estável, completo, 23 veículos no GT de A), **006** (filas, necessário para o tempo de espera) e **002** (a rotunda dos diapositivos). Os restantes só depois de o pipeline funcionar nestes três.

#### Próxima tarefa 1: T2, configurar a cena e corrigir a deriva (30/12 – 31/12)

- [ ] Corrigir o `check_stability.py`: a referência passa a ser o primeiro frame com imagem útil, e não o frame 1.
- [ ] Correr o *script* nos 14 originais e preencher a tabela de deriva de E.3.
- [ ] Estimar a transformação de cada instante para o **frame de referência** do vídeo (reutilizar `estimar_movimento`) e guardá-la em ficheiro. As linhas desenham-se uma só vez e são os centros dos veículos que se transformam, por isso o formato do YAML não muda.
- [ ] Criar `src/scene_tool.py`: clicar a ROI, as linhas de entrada e de saída e as zonas de fila; gravar `configs/scene_<video>.yaml`.
- [ ] Configurar 005, 006 e 002. Linhas de entrada na marcação de cedência de passagem, afastadas das bordas.
- [ ] Gerar `figs/scene_<video>.png` com a cena desenhada no início, no meio e no fim do vídeo.

**Concluída quando**: nos três vídeos, as linhas coincidem com a estrada nos três instantes. **Se a deriva do 006 for difícil de corrigir**, usar só o excerto anotado por A (frames 5000–5899).

#### Próxima tarefa 2: T7, portas e trajetórias (02/01 – 03/01)

- [ ] Ler `tracks.txt`, passar os centros para o frame de referência, interpolar as falhas até 1,5 s e suavizar.
- [ ] Filtrar pela ROI e marcar como `noise` as *tracks* curtas e os veículos parados. Um carro parado numa **fila** não é ruído: só o é se nunca cruzar uma linha e quase não se mover durante toda a *track*.
- [ ] Implementar em `src/gates.py` o cruzamento de linhas com sentido e histerese, e a máquina de estados com memória anti-duplicação (§2.14).
- [ ] Gravar `outputs/<video>/journeys.csv` com o `status` definido em `INTERFACES.md`.
- [ ] Testes com trajetórias sintéticas: cruzamento simples, oscilação na linha, inversão de marcha, *track* que nasce dentro, cruzamento durante uma falha.
- [ ] Verificar à mão todos os veículos do 005 (23) e pelo menos 20 do 006.

**Concluída quando**: os testes passam e as portas do 005 foram confirmadas uma a uma. Depende da tarefa 1, mas os testes sintéticos podem ser feitos antes.

### E.6 Replaneamento até à entrega

Substitui as datas de §4.2 e §4.3 que já passaram.

| Datas | B | A (proposta, a combinar) |
|---|---|---|
| 30/12 – 31/12 | **T2** | Esclarecer o que falta (E.2); fechar E.4; juntar os ramos |
| 01/01 | *pausa* | *pausa* |
| 02/01 – 03/01 | **T7**; início de T8 | Vídeo com *overlay* (T11) |
| 04/01 – 05/01 | T8 (com critério de espera); T6b no 005 e no excerto do 006 | Reanotar 10–20 % do T6b |
| 06/01 | T10 | Rever os resultados de B |
| 07/01 | T11 `run.py`; restantes vídeos, se houver tempo | Correr o pipeline no seu computador |
| 08/01 | T12 (secções de B); T13 README e ZIP | Teste de fumo; revisão do relatório |
| 09/01 | Submissão | Submissão |

**Cortes, se houver atraso**, por esta ordem: vídeos além de 005, 006 e 002; vídeo 006 completo (fica o excerto); *tracklet stitching*. As três estatísticas obrigatórias, o critério de espera e a avaliação não se cortam.

---

## 0. Avisos prévios: informação em falta e ambiguidades

O prazo **está definido**: **10 de janeiro de 2027, 23h59**, via INFORESTUDANTE [E, p.1 e p.4]. Faltam, no entanto, as seguintes informações, ou há pontos ambíguos:

| # | Questão | Onde surge | Interpretação proposta | Ação recomendada |
|---|---|---|---|---|
| A1 | **Não há critérios de avaliação nem ponderações** (peso do relatório, do código, da demonstração). | [E] e [D] (ausência) | Tratar as 7 *Tasks* com peso semelhante; o relatório é o principal veículo de avaliação. | Perguntar ao docente. |
| A2 | **Formato do relatório não definido** (extensão, *template*, língua). | [E, p.4] | Formato de artigo curto (ex.: IEEE, 6–10 páginas). Os documentos estão em **inglês**, por isso o relatório pode ser escrito em inglês ou em português. | Confirmar com o docente; manter a língua dos trabalhos anteriores. |
| A3 | **Dimensão do grupo não indicada** ("*LastNames … of the members in your group*"). | [E, p.4] | Grupo de 2 elementos (pressuposto deste guia). | — |
| A4 | **Defesa/apresentação oral não mencionada.** "*Demonstrate the system*" [E, Task 7] pode significar uma demonstração ao vivo ou apenas vídeos e visualizações entregues. Os trabalhos anteriores da cadeira tiveram defesas. | [E, p.2] | Entregar um vídeo de demonstração com *overlays* e preparar-se para uma eventual defesa. | Confirmar com o docente. |
| A5 | **Vídeos fornecidos com características desconhecidas** (quantos, duração, resolução, fps, altitude). O link "*Test Videos [LINK]*" do diapositivo 11 não é legível no PDF; o único link visível é o do SharePoint [E, p.3]. | [E, p.3], [D, diap. 11] | Os vídeos do SharePoint são "*the supplied drone footage*". | **Resolvido (30/12)**: 14 vídeos originais e 7 versões `_crop`/`_flip`, todos descarregados e inventariados. |
| A6 | **Significado das linhas e colunas "T, B, L, R, C"** da matriz sobreposta nas figuras [E, p.3], [D, diap. 11–12]. | Figuras | **T**op, **B**ottom, **L**eft, **R**ight = os 4 braços da rotunda. **C** não é explicado. Nas figuras, a linha C tem contagens (ex.: C→R = 1) e a coluna C também, o que é compatível com "**C**irculating": veículo já dentro da rotunda no início do vídeo, ou ainda dentro no fim, cuja porta não é determinável. | Adotar uma linha/coluna "**C** = desconhecido/em circulação" na matriz origem-destino (OD) e documentar a escolha no relatório. Também responde ao requisito "*cases in which a gate cannot be reliably determined*" [E, Task 4]. |
| A7 | **Critério de tempo de espera** deixado ao grupo ("*Define an operational criterion…, such as…*"). | [E, Task 5] | É um requisito de **definição**: o grupo tem de propor um critério, justificá-lo e avaliá-lo (ver §2.15). | Decidir até ao Marco M2. |
| A8 | **Treino de modelos não é obrigatório** ("*Implement or integrate*", "*training/testing procedures (where applicable)*"). | [E, Tasks 2–3, p.4] | Pode usar-se um detetor pré-treinado. Afinar (*fine-tuning*) é opcional, mas tem de ser justificado se a deteção for fraca. | **Resolvido (30/12)**: modelo pré-treinado nas cenas gerais, *fine-tuning* só em 007 e 012. |
| A9 | **Sistema de coordenadas**: não se exige que seja métrico. | [E, Task 1] | Coordenadas em píxeis da imagem e tempo em segundos (frames/fps) cumprem o pedido. A conversão para metros é opcional. | — |
| A10 | **Avaliação "sob diferentes cenários"**: os cenários não são definidos. | [E, Task 2] | Cada vídeo, ou cada condição (densidade, altitude, iluminação), conta como um cenário. | Caracterizar os vídeos em T2. |
| A11 | **Limite de tamanho da submissão** desconhecido. "*A ZIP file containing the implemented source code*" fica **dentro** do ZIP principal. | [E, p.4] | Não incluir vídeos nem pesos grandes; indicar links ou instruções para os obter. | Confirmar o limite do INFORESTUDANTE. |
| A12 | **Contagem por direção e estimativa de fluxo** aparecem como **opcionais**. | [D, diap. 6] | Extras: só depois de cumprido o essencial. | — |
| A13 | O **nome do ficheiro** contém `#` (`LastNames_Assign#4.zip`). | [E, p.4] | Usar o nome literal, como nos trabalhos anteriores (`…_Assign#1..#3`). | Testar o *upload* com antecedência. |

---

## 1. Resumo do enunciado

### 1.1 Objetivo geral
Conceber e implementar um **protótipo** que extraia **estatísticas de tráfego** de vídeos de drone, em vista aérea vertical, de uma rotunda [E, p.1; D, diap. 2]. O pipeline tem três estágios: **deteção → *tracking* → contagem baseada em ROI** [D, diap. 3]. O sistema tem de ser **avaliado** com vídeos de teste [D, diap. 2].

O enunciado pretende também que o trabalho **consolide o estudo de artigos de VOT/MOT** e dê experiência no ciclo "estudar artigos → identificar estratégias → implementar → validar" [E, p.1 e p.4] **[I]**.

### 1.2 Estatísticas obrigatórias [R] [E, p.1]
1. **Contagens** de veículos que **entram e saem** em cada porta (braço) da rotunda.
2. **Trajetórias** dentro da rotunda, com **tempo de percurso** e **portas de entrada e saída**.
3. **Tempo médio de espera** dos veículos que tentam entrar, **por porta**.

### 1.3 Tarefas do enunciado

| Task | O que é pedido [R] | Resultado esperado | Fonte |
|---|---|---|---|
| 1. Análise de vídeo e configuração da cena | Caracterizar o cenário; definir a ROI da rotunda; identificar portas de entrada/saída e definir linhas ou regiões virtuais; estabelecer o sistema de coordenadas e o fps | Representação da cena configurada | [E, p.1] |
| 2. Deteção de veículos | Implementar ou integrar um detetor adequado a drone; obter *bounding boxes* por frame; **avaliar e analisar o desempenho em diferentes cenários**; visualizar | Deteções por frame | [E, p.1; D, diap. 4] |
| 3. *Tracking* multiobjeto | Implementar ou integrar MOT; IDs persistentes; trajetórias; **tratar falhas de deteção, oclusões e trocas de ID**; visualizar caixas, IDs e histórico | *Tracks* (ID + sequência de posições) | [E, p.2; D, diap. 5] |
| 4. Análise de trajetórias e portas | Determinar a entrada e a saída da rotunda; associar portas a cada veículo; tempo de percurso (frames ou s); **identificar trajetórias incompletas e portas indetermináveis** | Representação estruturada das "viagens" | [E, p.2; D, diap. 6] |
| 5. Estatísticas de tráfego | Contagens por porta; trajetórias com portas; tempo de percurso por veículo; tempo médio de espera por porta; **definir um critério operacional de espera** | Estatísticas de §1.2 | [E, p.2] |
| 6. Avaliação de desempenho | Definir um procedimento de avaliação; selecionar sequências representativas e **anotar/inspecionar manualmente**; métricas quantitativas para deteção e *tracking*; **avaliar a exatidão das estatísticas** (contagens, portas, tempos); discutir falhas e limitações | Avaliação quantitativa e qualitativa | [E, p.2; D, diap. 11] |
| 7. Integração e demonstração | Pipeline coerente; demonstração com os vídeos fornecidos; visualizações de deteções, trajetórias e estatísticas | Protótipo funcional | [E, p.2; D, diap. 11] |

### 1.4 Requisitos implícitos [I]
- **Lógica de contagem por ROI com direção** e **memória anti-duplicação** ("*crosses the ROI in the correct direction… A memory system prevents double-counting*") [D, diap. 6].
- As **saídas visuais** esperadas são caixas, IDs de *track* e contagens sobrepostas ao vídeo [D, diap. 11]. As figuras mostram também a ROI (retângulo amarelo), os rastos das trajetórias e uma **matriz origem-destino** sobreposta [E, p.3; D, diap. 11–12].
- **Discussão de falhas e limitações** ("*Insights from system performance and failure cases*") [D, diap. 11; E, Task 6].
- **Reprodutibilidade**: instruções, dependências e lista dos vídeos/sequências usados na avaliação [E, p.4].
- **Ligação à literatura**: o relatório deve mostrar que os artigos foram estudados, porque esse é o propósito declarado [E, p.1, p.4].

### 1.5 Recursos indicados
- **Vídeos**: pasta SharePoint do laboratório [E, p.3]; "*Test Videos*" [D, diap. 11].
- **Artigo de referência (MOT em drones)**: Zhu et al., "*Detection and tracking meet drones challenge*", TPAMI 2021 (arXiv 2001.06303), com "*particular attention to the MOT tracking problem*" [E, p.3].
- **Artigos sugeridos** [E, p.4]: FairMOT, MOTR, ByteTrack, CenterTrack, DeepSORT, YOLO11-JDE.
- **Detetores sugeridos**: YOLO, Faster R-CNN, SSD [D, diap. 4]. **Trackers sugeridos**: SORT, DeepSORT, ByteTrack [D, diap. 5].
- **Datasets** [D, diap. 7–10]: **VisDrone** (DET e MOT; 10 classes, das quais os veículos são *car, bus, truck, van, other-vehicle*), **RAIVD** (rotundas; Zenodo 6407460; `data.csv`, `roundabouts.csv`, `original.tar.xz` com 12 GB), **B3D** (pré-treino e adaptação de domínio). Podem ser usados outros datasets públicos [E, p.3].

### 1.6 Entregáveis e prazo [R] [E, p.4]
**Até 10/01/2027, 23h59**, no INFORESTUDANTE, uma pasta zipada `LastNames_Assign#4.zip` com:
1. **Relatório**: arquitetura do sistema, métodos adotados, detalhes de implementação, procedimentos de treino/teste (quando aplicável), avaliação de desempenho, limitações.
2. **ZIP com o código-fonte** e os ficheiros de configuração necessários.
3. **Instruções de execução**: dependências e vídeos/sequências usados na avaliação.

---

## 2. Fundamentos teóricos

Os conceitos estão ordenados do mais básico (vídeo e geometria) ao mais específico (estatísticas e avaliação). Para cada um indica-se **porque é relevante**, uma **explicação** e, quando útil, um **exemplo**.

### 2.1 Vídeo digital: frames, fps e tempo
- **Relevância**: todos os tempos pedidos (percurso e espera) derivam de índices de frame [E, Tasks 1, 4, 5].
- **Explicação**: um vídeo é uma sequência de imagens (*frames*) com uma taxa constante (*fps*) ou, por vezes, variável (VFR). O tempo de um evento é `t = n_frame / fps`. Lê-se o fps com `cv2.CAP_PROP_FPS` e confirma-se com `ffprobe`. Num vídeo VFR, o fps nominal engana: deve-se usar o *timestamp* de cada frame (`CAP_PROP_POS_MSEC`) ou converter para fps constante.
- **Exemplo**: a 30 fps, um veículo que entra no frame 450 e sai no frame 720 demora (720 − 450)/30 = **9,0 s**.
- **Nota prática**: se o vídeo for processado com *frame skipping* (ex.: 1 frame em cada 2, por velocidade), o fps efetivo baixa para metade. Isto tem de ser contabilizado e reportado.

### 2.2 Geometria da cena: coordenadas, ROI, linhas e polígonos virtuais
- **Relevância**: é o núcleo da Task 1 e a base da lógica de contagem (Tasks 4–5).
- **Sistema de coordenadas**: píxeis da imagem, com origem no canto superior esquerdo, `x` para a direita e `y` para baixo. Na vista vertical (nadir), o **centro da *bounding box*** é um bom ponto de referência do veículo. Em vistas oblíquas usa-se o **centro da base**, por ser o ponto de contacto com a estrada.
- **ROI**: região que delimita a rotunda e as aproximações. Serve para ignorar deteções irrelevantes, como carros estacionados fora da via ou estradas vizinhas. É o retângulo amarelo das figuras [E, p.3].
- **Linha virtual** (segmento AB): um veículo cruza-a quando o segmento entre a posição anterior `P_{t-1}` e a atual `P_t` interseta AB. O **sentido** do cruzamento é dado pelo sinal do produto vetorial 2D:
  `s(P) = (B.x − A.x)(P.y − A.y) − (B.y − A.y)(P.x − A.x)`.
  Se `s(P_{t-1}) < 0` e `s(P_t) > 0`, o veículo cruzou "de um lado para o outro" num sentido convencionado (ex.: de fora para dentro).
- **Polígono virtual**: o teste ponto-em-polígono (*ray casting*, ou `cv2.pointPolygonTest`) diz se um ponto está dentro de uma zona. As zonas são úteis para filas de espera e para "braços" inteiros.
- **Linhas ou polígonos?** As linhas dão eventos instantâneos e precisos. As zonas são mais robustas a ruído e a falhas de frames. É comum combiná-las: uma linha de entrada na marcação de cedência de passagem e uma zona de fila a montante.
- **Homografia (opcional)**: uma matriz 3×3 que mapeia píxeis para um plano métrico, a partir de ≥4 pontos com distância conhecida. Só é necessária se se quiserem velocidades ou distâncias em metros. Numa vista nadir aproxima-se por uma escala (m/píxel, ou GSD), estimável a partir de uma dimensão conhecida na imagem.
- **Estabilidade da câmara [I]**: se o drone derivar ou rodar, linhas fixas em píxeis deixam de coincidir com a estrada. Nesse caso é preciso **registo de imagem**: pontos-chave ORB/SIFT, homografia de cada frame para um frame de referência e transformação das deteções (ou das linhas) para esse referencial.

### 2.3 Deteção de objetos
- **Relevância**: é a Task 2 e a entrada de todo o pipeline. Erros de deteção propagam-se ao *tracking* e às contagens.
- ***Bounding box***: retângulo `(x1, y1, x2, y2)` ou `(x, y, w, h)`, com **classe** e **pontuação de confiança** [D, diap. 4].
- **IoU (*Intersection over Union*)**: `IoU(A,B) = |A∩B| / |A∪B|`. Mede a sobreposição entre duas caixas e é usado na avaliação, no NMS e na associação do *tracking*.
- **NMS (*Non-Maximum Suppression*)**: elimina caixas redundantes sobre o mesmo objeto, mantendo a de maior confiança quando `IoU > limiar`.
- **Famílias de detetores** [D, diap. 4]:
  - **Duas fases** (Faster R-CNN): uma RPN propõe regiões e uma segunda fase classifica-as e refina-as. É precisa, mas mais lenta.
  - **Uma fase** (YOLO, SSD): prevê classe e caixa diretamente numa grelha ou a partir de *anchors*. É rápida. As versões recentes de YOLO (ex.: YOLOv8/YOLO11) são *anchor-free*.
- **Exemplo**: um YOLO pré-treinado em COCO já tem as classes `car`, `bus`, `truck` e `motorcycle`, e serve como linha de base imediata.

### 2.4 Deteção em imagens aéreas: especificidades
- **Relevância**: "*detector suitable for drone-based traffic surveillance*" [E, Task 2].
- ***Domain gap***: modelos treinados em COCO veem carros de lado ou de frente. Vistos de cima, a aparência muda (tejadilho), o que reduz a recuperação (*recall*).
- **Objetos pequenos**: em altitude elevada, um carro pode ter poucas dezenas de píxeis. Aumentar a resolução de entrada (`imgsz`) ou usar **inferência por fatias** (*slicing*, ex.: biblioteca SAHI) melhora a recuperação, à custa de tempo de processamento.
- **Afinação (*fine-tuning*)**: partir de pesos pré-treinados e treinar com imagens aéreas (VisDrone-DET, RAIVD, B3D [D, diap. 7–10]). É preciso **mapear as classes** (ex.: VisDrone `car`/`van` → `car`, `truck`, `bus`), separar treino e validação e fixar as sementes aleatórias.
- **Oclusões típicas**: árvores, sinalização e veículos grandes. Os autocarros podem ser detetados como dois objetos ou com a classe errada.
- **Desafios listados nos diapositivos** [D, diap. 8]: oclusão, objetos pequenos, tráfego denso, desfocagem de movimento, mudanças de altitude e ângulo, movimento da câmara.

### 2.5 Avaliação da deteção
- **Relevância**: "*Evaluate detection… using suitable quantitative measures*" [E, Tasks 2, 6].
- **TP/FP/FN**: uma deteção é TP se houver correspondência com uma caixa *ground truth* (GT) com `IoU ≥ τ` (tipicamente 0,5). Cada GT só pode ser correspondida uma vez.
- **Precisão** `P = TP/(TP+FP)` e **Recuperação** `R = TP/(TP+FN)`. A **curva P-R** obtém-se variando o limiar de confiança.
- **AP**: área sob a curva P-R. **mAP@0,5**: média das AP das classes com IoU 0,5. **mAP@[0,5:0,95]**: média para IoU de 0,5 a 0,95 (critério COCO).
- **Exemplo**: num conjunto de 100 frames anotados com 1200 veículos, 1100 TP, 60 FP e 100 FN dão P = 0,948 e R = 0,917.
- **Nota**: para as estatísticas, a **recuperação** costuma pesar mais do que a precisão, porque um veículo nunca detetado nunca é contado. Os FP são, em parte, filtrados pelo *tracking* (*tracks* curtas são descartadas).

### 2.6 VOT vs. MOT e paradigmas de MOT
- **Relevância**: o enunciado refere-os explicitamente [E, p.1] e as Tasks 3 e 6 dependem deles.
- **VOT (*Visual Object Tracking*)**: segue **um** objeto inicializado no primeiro frame, sem detetor de classe. **MOT**: segue **todos** os objetos de uma classe, mantendo uma **identidade** por objeto.
- **Paradigmas de MOT**:
  1. ***Tracking-by-detection*** (SORT, DeepSORT, ByteTrack): um detetor independente produz caixas por frame e um módulo de **associação** liga-as ao longo do tempo. É modular e o mais fácil de integrar.
  2. ***Joint Detection and Embedding* (JDE)** (FairMOT, YOLO11-JDE): uma única rede produz deteções e vetores de aparência (Re-ID) ao mesmo tempo.
  3. **Deteção e *tracking* conjuntos por pontos/deslocamentos** (CenterTrack): a rede recebe dois frames e prevê o deslocamento de cada objeto.
  4. ***End-to-end* com Transformers** (MOTR): *track queries* que transportam a identidade entre frames, sem associação explícita.
- **Exemplo de escolha [S]**: para um protótipo em 4 semanas, *tracking-by-detection* (YOLO + ByteTrack) é o caminho de menor risco. Os restantes paradigmas devem ser discutidos no relatório como alternativas.

### 2.7 Modelo de movimento: filtro de Kalman
- **Relevância**: permite prever onde o veículo estará no frame seguinte, o que suporta oclusões e falhas de deteção [E, Task 3].
- **Explicação**: estimador recursivo para sistemas lineares com ruído gaussiano. Em cada frame faz duas fases:
  1. **Predição**: `x̂ = F x`, `P = F P Fᵀ + Q`.
  2. **Atualização** com a medição `z` (a deteção associada): ganho `K = P Hᵀ (H P Hᵀ + R)⁻¹`; `x = x̂ + K (z − H x̂)`.
- **Estado típico**: no SORT, `[u, v, s, r, u̇, v̇, ṡ]` (centro, área, razão de aspeto e velocidades). No DeepSORT/ByteTrack, `[x, y, a, h, ẋ, ẏ, ȧ, ḣ]`. O modelo é de **velocidade constante**.
- **Exemplo no projeto**: um carro tapado durante 10 frames por uma árvore continua a ser previsto pelo Kalman. Se for redetetado perto da posição prevista, mantém o ID.
- **Limitação**: numa rotunda, as trajetórias são **curvas**. A velocidade constante erra mais nas curvas, o que pode exigir limiares de associação mais tolerantes.

### 2.8 Associação de dados
- **Relevância**: é o que atribui "*persistent identifiers*" [E, Task 3].
- **Matriz de custo** `C[i,j]` entre a *track* `i` (prevista) e a deteção `j`. Custos comuns:
  - `1 − IoU`, o custo de movimento/forma usado no SORT e no ByteTrack;
  - distância de **Mahalanobis** à predição do Kalman, usada como *gating* no DeepSORT;
  - distância de **cosseno** entre *embeddings* de aparência (DeepSORT, FairMOT).
- **Algoritmo Húngaro**: resolve a atribuição 1-para-1 de custo mínimo em `O(n³)` (ex.: `scipy.optimize.linear_sum_assignment`). Os pares com custo acima de um limiar são rejeitados.
- ***Gating***: proíbe associações fisicamente implausíveis (custo = ∞ fora de uma região de confiança).

### 2.9 Gestão do ciclo de vida das *tracks*
- **Relevância**: falhas de deteção, oclusões e trocas de ID [E, Task 3].
- **Estados**: *tentative* (nova, ainda por confirmar) → *confirmed* (após `n_init`/`min_hits` associações) → *lost* (sem associação) → *deleted* (ao fim de `max_age`/`track_buffer` frames).
- **Erros típicos**:
  - **ID switch**: um veículo passa a ter outro ID, ou dois veículos trocam de ID.
  - **Fragmentação**: a *track* é interrompida e reaparece com um ID novo.
- **Impacto direto nas estatísticas**: uma fragmentação dentro da rotunda gera uma "viagem" com saída desconhecida e outra com entrada desconhecida (as células **C** da matriz). Daí a importância de um `track_buffer` adequado ao fps.

### 2.10 Aparência e Re-ID (DeepSORT, FairMOT, YOLO11-JDE)
- **Relevância**: ajuda a recuperar a identidade após oclusões longas. São três dos seis artigos sugeridos [E, p.4].
- **DeepSORT**: acrescenta ao SORT um descritor de aparência (CNN de Re-ID) por deteção e uma galeria de descritores por *track*. O custo combina Mahalanobis (com *gating*) e distância de cosseno, e a associação é feita em **cascata** por idade da *track*.
- **FairMOT**: uma rede *anchor-free* (estilo CenterNet) com dois ramos "justos": deteção e *embedding* Re-ID. O artigo argumenta que *anchors* e *features* de alta dimensão prejudicam o Re-ID em abordagens *one-shot*.
- **YOLO11-JDE**: integra um ramo de Re-ID no YOLO11, treinado de forma **autossupervisionada**, o que dispensa anotações de identidade.
- **Relevância prática**: em vista aérea, muitos carros brancos ou cinzentos são quase idênticos de cima, por isso o Re-ID ajuda menos do que em peões. É um bom ponto de discussão no relatório.

### 2.11 ByteTrack
- **Relevância**: é um dos trackers sugeridos [D, diap. 5; E, p.4] e está disponível em bibliotecas como a Ultralytics (`tracker="bytetrack.yaml"`).
- **Ideia central**: "*associating every detection box*". Em vez de descartar as deteções de baixa confiança, faz a associação em **duas fases**:
  1. Deteções de **alta** confiança ↔ todas as *tracks* (via IoU com a predição do Kalman).
  2. Deteções de **baixa** confiança ↔ *tracks* que ficaram por associar. Recupera assim objetos parcialmente ocluídos ou desfocados, cuja confiança desceu.
  As deteções de alta confiança que ficam sem associação iniciam *tracks* novas. As *tracks* sem associação são mantidas como "*lost*" durante `track_buffer` frames.
- **Parâmetros a afinar** (nomes na Ultralytics): `track_high_thresh`, `track_low_thresh`, `new_track_thresh`, `track_buffer`, `match_thresh`.

### 2.12 CenterTrack e MOTR (paradigmas alternativos)
- **CenterTrack**: representa os objetos como **pontos** (centros). A rede recebe o frame atual, o anterior e um mapa de calor das deteções anteriores, e prevê um **deslocamento** para cada centro. A associação reduz-se a um emparelhamento guloso por distância.
- **MOTR**: estende o DETR com ***track queries***, que transportam a identidade de frame para frame. A associação fica implícita na rede (*end-to-end*). Exige treino pesado e muitos dados com IDs.
- **Relevância**: servem sobretudo para o **enquadramento teórico** e a justificação da escolha no relatório. Implementá-los é arriscado no prazo disponível **[S]**.

### 2.13 Avaliação de MOT
- **Relevância**: "*Evaluate… tracking using suitable quantitative measures*" [E, Task 6]. O artigo da VisDrone discute avaliação de MOT em drones [E, p.3].
- **CLEAR-MOT**:
  - `MOTA = 1 − (FN + FP + IDSW) / GT`, onde GT é o total de objetos anotados em todos os frames. É dominada pela qualidade da deteção.
  - `MOTP`: precisão média de localização dos pares associados.
- **Métricas de identidade**:
  - `IDF1 = 2·IDTP / (2·IDTP + IDFP + IDFN)`. Mede quanto tempo cada objeto mantém o ID correto, o que é crucial para atribuir portas.
- **HOTA** `= √(DetA · AssA)`: equilibra a deteção (DetA) e a associação (AssA). É a métrica atual de referência.
- **Contagens complementares**: número de **ID switches**, **fragmentações**, **MT/ML** (*mostly tracked/lost*: ≥80% / ≤20% da vida do objeto seguido).
- **Ferramentas [S]**: `TrackEval` (HOTA, CLEAR, Identity) ou `py-motmetrics`, com o formato MOTChallenge `frame,id,x,y,w,h,conf,-1,-1,-1`.

### 2.14 Análise de trajetórias e eventos de porta
- **Relevância**: Tasks 4–5 e a lógica de contagem com direção e memória [D, diap. 6].
- **Trajetória**: sequência `[(frame, x, y)]` por ID. Convém **suavizá-la** (média móvel ou mediana em janela curta) para reduzir o *jitter* das caixas antes de testar cruzamentos.
- **Máquina de estados por veículo [S]**:
  `FORA → (cruza a linha de entrada da porta g, sentido "para dentro") → NA_ROTUNDA(entrada=g, t_in) → (cruza a linha de saída da porta h, sentido "para fora") → SAIU(saída=h, t_out)`.
- **Anti-duplicação**: um conjunto de `(id, porta, tipo_evento)` já contabilizados. Junta-se **histerese**: só se confirma o cruzamento se o ponto permanecer `k` frames do outro lado, o que evita contagens repetidas por oscilação junto à linha.
- **Matriz origem-destino (OD)**: `M[g_in, g_out]` = número de veículos que entraram por `g_in` e saíram por `g_out`. A soma de cada linha dá as entradas por porta e a soma de cada coluna dá as saídas. É a matriz T/B/L/R/C das figuras [D, diap. 11–12].
- **Trajetórias incompletas** (requisito [E, Task 4]), a classificar explicitamente:
  - **entrada desconhecida**: a *track* nasce já dentro da rotunda (início do vídeo ou fragmentação);
  - **saída desconhecida**: a *track* termina dentro da rotunda (fim do vídeo, oclusão ou ID perdido);
  - **ruído**: *track* demasiado curta, ou veículo **estático** (estacionado);
  - **inversão de marcha**: entrada = saída. É uma viagem válida e não deve ser descartada.
- **Pós-processamento opcional [S]** (*tracklet stitching*): se uma *track* termina dentro da rotunda e outra nasce perto, pouco depois e com direção compatível, fundem-se. Reduz as células C.

### 2.15 Métricas temporais: tempo de percurso e tempo de espera
- **Tempo de percurso** [E, Tasks 4–5]: `T_percurso = (f_saída − f_entrada) / fps`, onde os frames são os dos eventos de cruzamento das linhas de entrada e saída. Reporta-se por veículo e agrega-se por par OD (média, mediana, desvio-padrão).
- **Tempo de espera**: o enunciado exige um **critério operacional** [E, Task 5] e sugere "*the interval between joining an entry queue and beginning to enter the roundabout*". **Proposta [S]**:
  - Define-se, para cada porta, uma **zona de fila**: um polígono na via de aproximação, a montante da linha de cedência de passagem, com comprimento suficiente para conter uma fila típica (a observar nos vídeos).
  - `f_fila` = primeiro frame em que o veículo está dentro da zona de fila **e** a sua velocidade é inferior a `v_lim` (ex.: alguns px/frame, a calibrar). Exige-se esta condição durante `k` frames consecutivos para evitar falsos inícios.
  - `f_início` = frame em que cruza a linha de entrada.
  - `T_espera = (f_início − f_fila) / fps`. Se o veículo nunca abrandar abaixo de `v_lim`, `T_espera = 0`.
  - **Decisão a documentar**: a média por porta inclui os veículos com espera 0 (média sobre **todos** os que entram) ou só os que pararam (média **condicional**)? Recomenda-se reportar ambas.
- **Alternativa mais simples**: o tempo total dentro da zona de fila, independentemente da velocidade. É mais fácil, mas mistura tempo de deslocação com tempo de espera.
- **Exemplo**: um carro entra na zona da porta L no frame 300 a andar, abranda abaixo de `v_lim` no frame 330 e cruza a linha no frame 420. A 30 fps, `T_espera = (420 − 330)/30 = 3,0 s`.

### 2.16 Avaliação das estatísticas de tráfego
- **Relevância**: "*Assess the accuracy of traffic analytics, including counts, gate assignment, travel time, and waiting time*" [E, Task 6].
- **GT de eventos**: para cada veículo nas sequências escolhidas, anota-se manualmente a porta de entrada, a porta de saída, o frame de entrada, o frame de saída e, se aplicável, o frame de início de fila. Para isto basta uma folha de cálculo e um leitor de vídeo com contador de frames.
- **Métricas**:
  - **Contagens**: erro absoluto por porta `|N̂_g − N_g|`, erro percentual e MAE sobre as portas, para entradas e saídas.
  - **Matriz OD**: erro por célula e erro total `Σ|M̂ − M|`.
  - **Atribuição de portas**: emparelham-se os veículos previstos com os de GT por proximidade temporal do evento de entrada (ex.: |Δt| < 1 s na mesma porta). Calcula-se a **exatidão** do par (entrada, saída) correto.
  - **Tempos**: MAE e erro mediano em segundos entre os tempos de percurso e de espera previstos e os de GT, apenas nos veículos emparelhados.
- **Nota**: contagens certas podem esconder erros que se compensam (um FP e um FN na mesma porta). Por isso a avaliação ao nível do veículo é mais informativa do que a avaliação por totais.

### 2.17 Mapa dos artigos sugeridos

| Artigo | Paradigma | Ideia-chave | Utilidade direta no projeto |
|---|---|---|---|
| Zhu et al., *Detection and tracking meet drones* (TPAMI 2021) [E, p.3] | Benchmark | Dataset VisDrone; desafios de deteção e MOT em drones; protocolos de avaliação | Enquadramento, desafios e métricas (**leitura obrigatória da parte de MOT**) |
| SORT/DeepSORT (ICIP 2017) | *Tracking-by-detection* | Kalman + Húngaro + Re-ID em cascata | Base conceptual; tracker candidato |
| ByteTrack (arXiv 2110.06864) | *Tracking-by-detection* | Associação em duas fases com deteções de baixa confiança | **Tracker recomendado [S]** |
| FairMOT (IJCV 2021) | JDE | Deteção e Re-ID equilibrados numa rede *anchor-free* | Discussão e alternativa |
| YOLO11-JDE (WACVW 2025) | JDE | YOLO11 + Re-ID autossupervisionado | Alternativa moderna e compatível com YOLO |
| CenterTrack (ECCV 2020) | Pontos + deslocamento | Associação pelo deslocamento previsto | Discussão |
| MOTR (ECCV 2022) | *End-to-end* (Transformer) | *Track queries* | Discussão (estado da arte conceptual) |

---

## 3. Decomposição de tarefas

Cada tarefa tem **objetivo**, **passos** (checklist), **dependências**, **entregável** e **critérios de conclusão**. A correspondência com as *Tasks* do enunciado está entre parênteses.

### T0. Arranque e organização
- **Objetivo**: ter o ambiente, o repositório, os contratos de dados e o plano prontos.
- **Estado (30/12)**: quase feita.
- **Passos**:
  - [ ] Ler este guia e o enunciado; esclarecer com o docente os pontos A1, A2, A4, A5 e A11 de §0.
  - [x] Criar um repositório Git privado partilhado, com a estrutura da secção Anexo A.
  - [x] Criar o ambiente Python (`venv`/`conda`) e o `requirements.txt` com versões fixas.
  - [x] Verificar o acesso a GPU (local, Colab ou Kaggle) e medir a velocidade de inferência.
  - [x] **Descarregar todos os vídeos** do SharePoint e guardar uma cópia de segurança.
  - [ ] Acordar os **contratos de interface** (Anexo B): formatos de deteções, *tracks*, configuração da cena e viagens. *Parcial: `INTERFACES.md` escrito, pontos em aberto em E.4.*
- **Dependências**: nenhuma.
- **Entregável**: repositório inicial, `requirements.txt`, vídeos locais, `docs/interfaces.md`.
- **Critério de conclusão**: ambos os membros correm um *script* "hello pipeline" (lê o vídeo e mostra o fps e o n.º de frames) no seu ambiente.

### T1. Estudo dos artigos e do estado da arte (Tasks 2–3, [E, p.1, p.3–4])
- **Objetivo**: perceber os métodos e preparar a secção de trabalho relacionado do relatório.
- **Estado (30/12)**: feita. As fichas estão em `docs/analise_artigos/`. A sessão de apresentação e as leituras individuais ficam por confirmar.
- **Passos**:
  - [ ] Ambos leem a secção de MOT de Zhu et al. (VisDrone).
  - [x] Cada membro lê os seus artigos (ver §5) e escreve uma ficha de meia página: problema, método, resultados, limitações, relevância para drones e rotundas.
  - [ ] Sessão de 30–45 min em que cada um apresenta os seus artigos ao outro.
  - [x] Decidir o detetor e o tracker de base, com justificação escrita.
- **Dependências**: T0.
- **Entregável**: `docs/fichas_artigos.md` e uma decisão técnica registada.
- **Critério de conclusão**: 7 fichas escritas e a escolha detetor/tracker justificada em ≤10 linhas.

### T2. Inspeção dos vídeos e configuração da cena (Task 1)
- **Objetivo**: ter uma representação da cena configurada.
- **Estado (30/12)**: **iniciada. É a próxima tarefa 1 de B** (passos em E.5).
- **Passos**:
  - [ ] Inventário dos vídeos: nome, duração, resolução, fps (CFR ou VFR), altitude aparente, densidade de tráfego, iluminação, movimento da câmara. Este inventário define os "cenários" para a Task 2 (ponto A10). *Parcial: resolução, fps, frames e duração em `results/videos_metadata.csv`; falta o resto e confirmar CFR/VFR.*
  - [ ] Verificar a estabilidade do drone (diferença entre o primeiro e o último frame, ou deriva de pontos-chave). Se houver deriva, planear o registo de imagem (§2.2). *Parcial: há deriva em vários vídeos (E.3); falta medi-la com o `check_stability.py` corrigido.*
  - [ ] Ferramenta de anotação da cena: clicar sobre um frame de referência (OpenCV `setMouseCallback`) e gravar em YAML/JSON.
  - [ ] Definir, por vídeo: **ROI**; para cada porta (T/B/L/R), a **linha de entrada**, a **linha de saída** e o **polígono da zona de fila**; o sentido "para dentro" de cada linha.
  - [ ] Registar o fps e a convenção de coordenadas (píxeis; ponto de referência = centro da caixa).
  - [ ] Gerar uma imagem de verificação com a ROI, as linhas e as zonas desenhadas e etiquetadas.
- **Dependências**: T0.
- **Entregável**: `configs/scene_<video>.yaml` e `figs/scene_<video>.png`.
- **Critério de conclusão**: todas as portas de todos os vídeos usados estão configuradas e as imagens foram validadas visualmente por ambos.

### T3. Deteção de base (Task 2)
- **Objetivo**: obter deteções por frame com um detetor pré-treinado.
- **Estado (30/12)**: feita por A, com YOLO26m-OBB pré-treinado no DOTA (caixas orientadas), em vez de um modelo COCO.
- **Passos**:
  - [x] Integrar o detetor (ex.: YOLO pré-treinado em COCO, classes `car, bus, truck, motorcycle`).
  - [ ] Filtrar pela ROI e pelas classes de veículo. *Parcial: filtrado por classe; o filtro pela ROI passa para B (E.4).*
  - [x] Testar `imgsz` (ex.: 640 vs. 1280) e o limiar de confiança; medir o FPS de processamento.
  - [x] Exportar as deteções no formato acordado (Anexo B) e gerar um vídeo ou amostras com as caixas. *Feito por A; o `detections.csv` não está no Git, por ser grande.*
  - [x] Inspeção qualitativa: listar os falhanços típicos (carros escuros, autocarros, veículos parcialmente na imagem).
- **Dependências**: T0, T2 (ROI).
- **Entregável**: `outputs/<video>/detections.csv` e um vídeo de amostra com as deteções.
- **Critério de conclusão**: deteções disponíveis para todos os vídeos e uma lista de problemas observados.

### T4. Melhoria do detetor: afinação ou adaptação (Task 2, condicional)
- **Objetivo**: garantir uma recuperação suficiente em vista aérea.
- **Estado (30/12)**: feita por A, só para 007 (noite) e 012 (plano próximo), com excertos anotados dos próprios vídeos em vez de VisDrone ou RAIVD.
- **Ponto de decisão (no fim de T3 e T6a)**: se a recuperação da linha de base nos frames anotados for **inferior a ~0,85** [S], fazer afinação. Caso contrário, investir estas horas em robustez: SAHI, limiares e TTA.
- **Passos** (se houver afinação):
  - [x] Preparar o dataset (VisDrone-DET ou RAIVD) no formato do detetor; mapear as classes; separar treino e validação.
  - [x] Treinar a partir dos pesos pré-treinados (nº de épocas limitado pelo orçamento de GPU). Registar os hiperparâmetros, a semente, o hardware e o tempo de treino.
  - [x] Comparar a linha de base com o modelo afinado na validação do dataset **e** nos frames anotados dos vídeos fornecidos.
- **Dependências**: T3, T6a (GT de deteção).
- **Entregável**: pesos (`weights/best.pt`, fora do ZIP se forem grandes), `configs/train.yaml` e uma tabela comparativa.
- **Critério de conclusão**: escolha final do detetor justificada por números.

### T5. *Tracking* multiobjeto (Task 3)
- **Objetivo**: *tracks* com IDs persistentes e trajetórias.
- **Estado (30/12)**: feita por A, com ByteTrack, IoU orientado, caixas ampliadas (fator 2) e memória de 1,5 s.
- **Passos**:
  - [x] Integrar o ByteTrack (e, opcionalmente, um segundo tracker para comparar: SORT, BoT-SORT ou DeepSORT).
  - [x] Afinar `track_buffer` em função do fps (ex.: tolerar 1–2 s de oclusão) e os limiares de confiança e de associação.
  - [x] Guardar as *tracks* em formato MOTChallenge + classe.
  - [x] Visualizar: caixas, IDs e rasto das últimas N posições (como nas figuras de [D, diap. 11–12]).
  - [x] Identificar casos de oclusão, falha de deteção e troca de ID, com exemplos em imagem para o relatório.
- **Dependências**: T3 (ou T4).
- **Entregável**: `outputs/<video>/tracks.txt` e um vídeo de *tracking*.
- **Critério de conclusão**: *tracks* para todos os vídeos e pelo menos 3 exemplos documentados de casos difíceis.

### T6. Construção do *ground truth* (Task 6)
- **Objetivo**: ter dados de referência para avaliar a deteção, o *tracking* e as estatísticas.
- **Estado (30/12)**: T6a feita; T6b por fazer. Usar os excertos de A: 005 completo e 006, frames 5000–5899.
- **T6a: GT de deteção e *tracking* (vídeo)**:
  - [x] Escolher 2–3 **sequências representativas** de 30–60 s, de cenários diferentes.
  - [x] Anotar caixas e IDs (ex.: CVAT, com interpolação entre *keyframes*). Partir das previsões do sistema e corrigi-las acelera o trabalho, mas cria **viés de ancoragem**, o que deve ser referido no relatório.
  - [x] Exportar no formato MOTChallenge.
- **T6b: GT de eventos (estatísticas)**:
  - [ ] Para as mesmas sequências (ou mais longas), registar numa folha, por veículo: porta de entrada, porta de saída, frame de entrada, frame de saída e frame de início de fila (segundo o critério de §2.15).
  - [ ] Validação cruzada: o outro membro reanota 10–20% dos veículos para medir a concordância (especialmente no início de fila, que é subjetivo).
- **Dependências**: T2 (portas e critério de espera).
- **Entregável**: `gt/<seq>/gt.txt` (MOT) e `gt/<seq>/events.csv`.
- **Critério de conclusão**: GT completo nas sequências escolhidas e concordância entre anotadores registada.

### T7. Análise de trajetórias e portas (Task 4)
- **Objetivo**: representar de forma estruturada a "viagem" de cada veículo.
- **Estado (30/12)**: **por fazer. É a próxima tarefa 2 de B** (passos em E.5).
- **Passos**:
  - [ ] Ler as *tracks* e a configuração da cena; suavizar as trajetórias.
  - [ ] Implementar a deteção de cruzamento de linhas com sentido e histerese (§2.2, §2.14).
  - [ ] Implementar a máquina de estados por ID, com memória anti-duplicação.
  - [ ] Classificar cada viagem: `completa`, `entrada_desconhecida`, `saída_desconhecida`, `ruído`, `estacionado`.
  - [ ] Calcular o tempo de percurso em frames e em segundos.
  - [ ] (Opcional) Juntar *tracklets* fragmentadas.
  - [ ] Testes unitários com trajetórias sintéticas: cruzamento simples, oscilação na linha, inversão de marcha, *track* que nasce dentro da rotunda.
- **Dependências**: T2; T5 (ou *tracks* provisórias do tracker por omissão da biblioteca, logo na 2.ª semana).
- **Entregável**: `src/gates.py`, `outputs/<video>/journeys.csv` e testes.
- **Critério de conclusão**: os testes unitários passam e as viagens de 1 vídeo foram verificadas manualmente em pelo menos 20 veículos.

### T8. Estatísticas de tráfego (Task 5)
- **Objetivo**: produzir as três estatísticas obrigatórias.
- **Estado (30/12)**: por fazer; depende de T7.
- **Passos**:
  - [ ] Contagens de entrada e saída por porta, e matriz OD com a linha/coluna C (§0 A6).
  - [ ] Trajetórias com portas (tabela, figura de trajetórias coloridas por par OD e mapa de calor opcional).
  - [ ] Tempo de percurso por veículo e agregado por par OD.
  - [ ] Implementar o **critério de espera** (§2.15) e calcular o tempo médio de espera por porta (média sobre todos e média condicional).
  - [ ] Exportar `summary.json` ou `summary.csv` por vídeo.
- **Dependências**: T7.
- **Entregável**: `src/analytics.py`, `outputs/<video>/summary.*` e figuras.
- **Critério de conclusão**: estatísticas geradas automaticamente para todos os vídeos, sem passos manuais.

### T9. Avaliação da deteção e do *tracking* (Tasks 2, 6)
- **Objetivo**: avaliação quantitativa e qualitativa da perceção.
- **Estado (30/12)**: feita por A, com *scripts* e tabelas no ramo `carolina`.
- **Passos**:
  - [x] Deteção: P, R, mAP@0,5 (e mAP@[0,5:0,95]) por sequência/cenário, comparando a linha de base com o modelo afinado, se existir.
  - [x] *Tracking*: HOTA, MOTA, IDF1, ID switches, fragmentações e MT/ML (TrackEval).
  - [x] Estudo de sensibilidade curto: efeito de 1–2 parâmetros (ex.: `track_buffer` ou limiar de confiança) no IDF1.
  - [x] Galeria de falhas: 4–6 imagens comentadas.
- **Dependências**: T5, T6a.
- **Entregável**: tabelas e figuras em `results/` e o texto de resultados de perceção.
- **Critério de conclusão**: todas as métricas calculadas e reprodutíveis por *script*.

### T10. Avaliação das estatísticas (Task 6)
- **Objetivo**: medir a exatidão das contagens, das portas e dos tempos.
- **Estado (30/12)**: por fazer; depende de T8 e T6b. Correr as portas também sobre o `gt.txt` de A (mesmas 6 primeiras colunas do `tracks.txt`) separa os erros das portas dos erros do *tracking*.
- **Passos**:
  - [ ] Emparelhar as viagens previstas com as de GT (§2.16).
  - [ ] Calcular os erros de contagem, o erro da matriz OD, a exatidão de portas e o MAE dos tempos de percurso e de espera.
  - [ ] Rastrear a origem dos erros: deteção, ID switch, configuração da linha ou critério de espera.
- **Dependências**: T8, T6b.
- **Entregável**: `src/eval_analytics.py` e as tabelas em `results/`.
- **Critério de conclusão**: há uma tabela de erros por porta e uma análise de causas com pelo menos 3 casos.

### T11. Integração, visualização e demonstração (Task 7)
- **Objetivo**: um pipeline único, executável e com saídas visuais.
- **Estado (30/12)**: por fazer. Reutilizar `detect()` e `run_tracker()`; 007 e 012 usam `detector_finetuned.yaml` e `--detection-boxes`.
- **Passos**:
  - [ ] Ponto de entrada único (ex.: `python run.py --video X --scene configs/scene_X.yaml`) que corre deteção → *tracking* → portas → estatísticas.
  - [ ] Vídeo final com *overlay*: ROI, linhas, caixas, IDs, rastos, contadores por porta e matriz OD sobreposta (semelhante a [E, p.3; D, diap. 11]).
  - [ ] Guardar os resultados intermédios em *cache*, para não repetir a deteção.
  - [ ] Correr o pipeline completo em todos os vídeos fornecidos.
- **Dependências**: T3/T4, T5, T7, T8.
- **Entregável**: `run.py`, vídeos de demonstração (curtos, para o relatório ou a defesa) e `outputs/` completos.
- **Critério de conclusão**: um membro corre o pipeline do zero, num ambiente limpo, só a seguir o README.

### T12. Relatório (entregável 1)
- **Objetivo**: um relatório que cubra todos os pontos exigidos em [E, p.4].
- **Estado (30/12)**: parte de A escrita em `report/main.tex`. Faltam a B: resultados na introdução, linha da Tabela 1, cena (§4), trajetórias e estatísticas (§7), avaliação das estatísticas (§9.7) e conclusões.
- **Estrutura sugerida [S]**:
  1. Introdução e objetivos.
  2. Trabalho relacionado (síntese dos artigos, §2.17).
  3. Arquitetura do sistema (diagrama do pipeline).
  4. Métodos: cena, deteção, *tracking*, portas, estatísticas, **critério de espera**.
  5. Implementação (bibliotecas, parâmetros, hardware).
  6. Treino/teste (se houve afinação).
  7. Avaliação: procedimento, GT, métricas e resultados de deteção, *tracking* e estatísticas.
  8. Discussão de falhas e limitações.
  9. Conclusão e trabalho futuro.
- **Passos**:
  - [x] Esqueleto com secções e responsáveis (fim da semana 3).
  - [ ] Cada membro escreve as secções dos seus módulos à medida que os termina. *Parcial: secções de A escritas; faltam as de B.*
  - [ ] Figuras finais: pipeline, cena configurada, deteções, *tracking*, matriz OD, histogramas de tempos.
  - [ ] Revisão cruzada completa (cada um revê as secções do outro).
- **Dependências**: todas as anteriores (em paralelo, de forma incremental).
- **Entregável**: `report/relatorio.pdf`.
- **Critério de conclusão**: todos os 6 pontos de [E, p.4] estão cobertos e verificados com a checklist do Anexo C.

### T13. Instruções de execução e empacotamento (entregáveis 2–3)
- **Objetivo**: ter a submissão pronta e testada.
- **Estado (30/12)**: por fazer.
- **Passos**:
  - [ ] `README.md`: requisitos, instalação, como obter os vídeos e os pesos, comandos, saídas e **lista de vídeos/sequências usados na avaliação** (nomes, intervalos de frames).
  - [ ] `code.zip`: `src/`, `configs/`, `run.py`, `requirements.txt`, *scripts* de avaliação, GT (pequeno). Sem vídeos.
  - [ ] Montar `LastNames_Assign#4.zip` = relatório + `code.zip` + instruções.
  - [ ] **Teste de fumo**: descompactar numa pasta nova, instalar e correr num vídeo curto.
- **Dependências**: T11, T12.
- **Entregável**: o ZIP final.
- **Critério de conclusão**: o teste de fumo passa no computador do membro que **não** montou o ZIP.

### T14. Revisão final e submissão
- **Estado (30/12)**: por fazer.
- **Passos**:
  - [ ] Releitura final do relatório (gralhas, números coerentes entre texto e tabelas, figuras legíveis).
  - [ ] Confirmar o nome do ficheiro e o conteúdo do ZIP.
  - [ ] Submeter no INFORESTUDANTE **até 09/01** (um dia antes do prazo) e guardar o comprovativo.
  - [ ] (Se houver defesa) preparar as perguntas prováveis sobre cada módulo.
- **Dependências**: T13.
- **Critério de conclusão**: submissão confirmada.

### Grafo de dependências (resumo)
```
T0 → T1, T2
T2 → T3 → T4 (condicional) → T5
T2 → T6a, T6b            (T6a também alimenta a decisão de T4)
T2 + T5 → T7 → T8
T5 + T6a → T9            T8 + T6b → T10
T3/T4 + T5 + T7 + T8 → T11
T1 … T11 → T12 (escrita incremental) → T13 → T14
```

---

## 4. Plano de esforço e cronograma

**Pressupostos**: início a **qui., 03/12/2026**; prazo **dom., 10/01/2027, 23h59**; objetivo de ter tudo **praticamente pronto a 03/01/2027** (uma semana antes). As pausas de **24–25/12** e **01/01** não têm trabalho planeado. A carga média é de ~17 h/semana por membro.

### 4.1 Estimativa de horas por tarefa

| Tarefa | Horas A | Horas B | Total |
|---|---:|---:|---:|
| T0 Arranque | 2 | 2 | 4 |
| T1 Estudo de artigos | 8 | 8 | 16 |
| T2 Inspeção e configuração da cena | — | 8 | 8 |
| T3 Deteção de base | 8 | — | 8 |
| T4 Melhoria do detetor (condicional) | 12 | — | 12 |
| T5 *Tracking* | 12 | — | 12 |
| T6 *Ground truth* (a: A; b: B) | 8 | 8 | 16 |
| T7 Trajetórias e portas | — | 12 | 12 |
| T8 Estatísticas | — | 12 | 12 |
| T9 Avaliação de deteção e *tracking* | 8 | — | 8 |
| T10 Avaliação das estatísticas | — | 6 | 6 |
| T11 Integração e demonstração | 4 | 6 | 10 |
| T12 Relatório | 12 | 12 | 24 |
| T13 README e empacotamento | 2 | 2 | 4 |
| T14 Revisão final e submissão | 2 | 2 | 4 |
| **Total planeado** | **78** | **78** | **156** |
| **Margem de segurança** (semana de 04–09/01) | ~12 | ~12 | ~24 (≈15%) |

### 4.2 Cronograma semanal

> **Atualização (30/12)**: o plano abaixo é o original. As datas em vigor estão em E.6.

| Semana | Datas | Membro A (perceção) | Membro B (cena e análise) | h A / h B | Marco |
|---|---|---|---|---|---|
| S1 | 03/12 (qui) – 10/12 (qui) | T0; T1; T3 deteção de base | T0; T1; T2 inspeção e configuração da cena | 18 / 18 | **M1 (10/12)** |
| S2 | 11/12 (sex) – 17/12 (qui) | T5 *tracking*; T4 (início, se necessário); T6a (início) | T7 portas e trajetórias (com *tracks* provisórias); T8 (início); T6b (início) | 22 / 20 | **M2 (17/12)** |
| S3 | 18/12 (sex) – 23/12 (qua) | T4 (fim); T6a (fim); T11 vídeo com *overlay*; T12 esqueleto | T8 (fim); T6b (fim); T11 `run.py` e integração; T12 esqueleto | 16 / 20 | **M3 (23/12)** |
| — | 24/12 – 25/12 | *pausa* | *pausa* | 0 / 0 | — |
| S4 | 26/12 (sáb) – 30/12 (qua) | T9 avaliação de perceção; T12 secções de deteção e *tracking* | T10 avaliação das estatísticas; T12 secções de cena, portas e estatísticas | 14 / 12 | **M4 (30/12)** |
| S5 | 31/12 (qui) – 03/01 (dom), sem 01/01 | T12 resultados e discussão; T13 | T12 introdução, conclusão e revisão; T13 README | 6 / 6 | **M5 (03/01)** |
| Margem | 04/01 (seg) – 09/01 (sáb) | Imprevistos; T14 | Imprevistos; T14 | 2 (+~12) / 2 (+~12) | **Submissão (09/01)** |
| Reserva | 10/01 (dom) | Só em emergência | Só em emergência | — | Prazo oficial 23h59 |

### 4.3 Marcos intermédios

| Marco | Data | Critério de verificação (verificável por ambos) |
|---|---|---|
| **M1: Cena e deteção de base** | 10/12 | Configurações YAML de todas as portas com imagem de verificação; deteções de base em todos os vídeos; contratos de interface fechados; detetor e tracker escolhidos. |
| **M2: *Tracks* e eventos** | 17/12 | *Tracks* com IDs persistentes em todos os vídeos; eventos de entrada/saída detetados em pelo menos 1 vídeo; **critério de espera definido por escrito**; decisão sobre a afinação tomada. |
| **M3: Pipeline completo v1 (*feature freeze*)** | 23/12 | `run.py` corre do vídeo às estatísticas em todos os vídeos; GT completo; esqueleto do relatório. A partir daqui **não se acrescentam funcionalidades**, só se corrigem erros. |
| **M4: Avaliação concluída** | 30/12 | Todas as métricas (deteção, *tracking*, estatísticas) em tabelas; figuras finais; rascunho de todas as secções do relatório. |
| **M5: Versão candidata** | 03/01 | Relatório completo e revisto; README; ZIP montado e com o teste de fumo aprovado. **Projeto "praticamente pronto".** |

### 4.4 Margem para imprevistos
- **Margem explícita**: a semana de 04–09/01 (~24 h da equipa, ≈15% do esforço), além do dia 10/01 como reserva de emergência.
- **Margem implícita**: T4 é condicional (12 h). Se a deteção de base for suficiente, essas horas ficam livres.
- **Regra de escalonamento**: se um marco falhar por mais de 2 dias, cortam-se os extras pela ordem seguinte: *tracklet stitching* → segundo tracker de comparação → afinação → homografia/métricas em metros. O núcleo (§1.2 + avaliação) nunca é cortado.

---

## 5. Divisão de tarefas para 2 membros

### 5.1 Proposta

| Área | Membro A: "Perceção" | Membro B: "Cena e análise" |
|---|---|---|
| Artigos (T1) | ByteTrack, DeepSORT, YOLO11-JDE | FairMOT, CenterTrack, MOTR |
| Artigo partilhado | VisDrone (Zhu et al.), secção de MOT | VisDrone (Zhu et al.), secção de MOT |
| Configuração | — | T2 inspeção dos vídeos e configuração da cena |
| Deteção | T3 linha de base; T4 afinação | — |
| *Tracking* | T5 | — |
| Portas e trajetórias | — | T7 |
| Estatísticas | — | T8 (incl. critério de espera) |
| *Ground truth* | T6a: caixas e IDs (CVAT) | T6b: eventos (portas, tempos, filas) |
| Avaliação | T9: P/R/mAP; HOTA/MOTA/IDF1 | T10: contagens, OD, portas, tempos |
| Integração | T11: renderização do vídeo de demonstração | T11: `run.py`, configuração, *cache* |
| Relatório | Trabalho relacionado (parte), deteção, *tracking*, treino/teste, resultados de perceção | Trabalho relacionado (parte), cena, portas, estatísticas, resultados das estatísticas, limitações |
| Entrega | `requirements.txt`, teste de fumo do ZIP montado por B | README e montagem do ZIP |
| **Horas** | **78 h** | **78 h** |

### 5.2 Justificação do equilíbrio
- **Carga**: as horas são iguais (78 h + ~12 h de margem cada) e a distribuição semanal é semelhante (§4.2): A tem mais carga na S2, B na S3.
- **Complexidade**: cada membro tem uma componente técnica difícil, mas de natureza diferente.
  - **A** lida com o **risco de *machine learning* e computação**: afinação, GPU, parametrização do tracker e métricas MOT, que exigem conversão de formatos.
  - **B** lida com o **risco de conceção algorítmica**: geometria, máquina de estados, casos-limite das trajetórias incompletas e definição e validação do critério de espera. São as decisões mais "visíveis" na avaliação das estatísticas.
- **Responsabilidade**: cada membro é **dono** de um conjunto de métricas (A: perceção; B: estatísticas) e **revisor** do código do outro. Os dois têm de dominar o sistema inteiro, o que importa numa eventual defesa.
- **Anotação**: dividida em partes iguais (8 h + 8 h), porque é tediosa e não deve ficar só com um membro.
- **Desacoplamento**: B não fica bloqueado à espera de A. Desde a S2 usa *tracks* provisórias do tracker por omissão da biblioteca, desde que respeitem o formato acordado.

### 5.3 Contratos de interface (fechar em T0/M1)
Ver o Anexo B. Qualquer alteração a um formato exige o acordo dos dois e a atualização de `docs/interfaces.md`.

### 5.4 Pontos de sincronização

| Quando | Formato | Objetivo |
|---|---|---|
| 03/12 ou 04/12 | Reunião de arranque (1 h) | T0, contratos de interface, divisão de tarefas |
| 2× por semana (ex.: seg. e qui.) | *Stand-up* de 15–30 min | O que fiz, o que vou fazer, bloqueios |
| 09/12 | Sessão de artigos (45 min) | Apresentação cruzada (T1) e escolha de detetor e tracker |
| 10/12, 17/12, 23/12, 30/12, 03/01 | Revisão de marco (30–60 min) | Verificar os critérios de §4.3 em conjunto e decidir cortes, se necessário |
| 17/12 | Decisão conjunta | Critério de espera e decisão sobre a afinação |
| 23/12 | *Feature freeze* | Congelar funcionalidades e validar o pipeline completo em conjunto |
| 04/01–09/01 | Revisão cruzada | Cada um relê todo o relatório e corre o ZIP do outro |

### 5.5 Responsabilidades partilhadas
- [ ] Leitura do artigo VisDrone (MOT) e decisões de arquitetura.
- [ ] Inspeção visual dos resultados de todos os vídeos (cada um vê também os do outro).
- [ ] Concordância entre anotadores (cada um reanota uma amostra do GT do outro).
- [ ] Introdução, conclusão e coerência global do relatório.
- [ ] Revisão de código (*pull requests* ou revisão mútua antes de juntar à `main`).
- [ ] Preparação de uma eventual defesa: ambos têm de saber explicar todos os módulos.

---

## 6. Riscos e recomendações

### 6.1 Matriz de riscos

| # | Risco | Prob. | Impacto | Mitigação |
|---|---|---|---|---|
| R1 | **Recuperação baixa do detetor COCO** em vista aérea | Média | Alto | Medir cedo (M1); ponto de decisão em T4 (afinação com VisDrone/RAIVD); `imgsz` maior; SAHI. |
| R2 | **Falta ou lentidão de GPU** (treino e inferência) | Média | Alto | Verificar em T0; usar Colab/Kaggle; guardar as deteções em *cache*; afinar com poucas épocas; usar um modelo pequeno (n/s). |
| R3 | **ID switches e fragmentação** dentro da rotunda | Alta | Alto (portas erradas e células C) | Afinar `track_buffer`; usar ByteTrack (deteções de baixa confiança); *tracklet stitching*; histerese nas linhas; reportar a fração de viagens incompletas. |
| R4 | **Movimento ou deriva do drone** | **Confirmado** | Alto (linhas desalinhadas) | Verificar em T2; registo de imagem por homografia para um frame de referência; ou linhas por vídeo e por segmento. |
| R5 | **Ambiguidade do critério de espera** | Alta | Médio | Definição escrita até M2 (§2.15), justificada e avaliada contra o GT; reportar as variantes (média total e condicional). |
| R6 | **Anotação de GT mais demorada do que previsto** | Alta | Médio | Sequências curtas (30–60 s); interpolação no CVAT; pré-anotação com o modelo, assumindo o viés; dividir a anotação a meias. |
| R7 | **Integração tardia** (módulos que não "encaixam") | Média | Alto | Contratos de interface no dia 1; B trabalha com *tracks* provisórias desde a S2; pipeline completo v1 em M3. |
| R8 | **Época festiva e outras avaliações** reduzem a disponibilidade | Alta | Médio | Plano sem trabalho a 24–25/12 e 01/01; *feature freeze* a 23/12; margem de 04–09/01. |
| R9 | **Link dos vídeos expira ou falha** | Baixa | Alto | Descarregar tudo em T0 e guardar uma cópia na nuvem do grupo. |
| R10 | **Inferno de dependências** (versões de torch, CUDA, bibliotecas) | Média | Médio | `requirements.txt` com versões fixas; teste de fumo num ambiente limpo (T13). |
| R11 | **Veículos parcialmente fora da imagem, estacionados ou outras classes** (peões, bicicletas) | Média | Baixo/Médio | Filtro por ROI e classe; filtro de veículos estáticos; documentar nas limitações. |
| R12 | **Submissão falha** (nome com `#`, tamanho, plataforma em baixo) | Baixa | Muito alto | Submeter até 09/01; ZIP sem vídeos nem pesos grandes; guardar o comprovativo. |
| R13 | **Relatório escrito à pressa no fim** | Média | Alto | Escrita incremental a partir de S3; esqueleto até M3; rascunho completo até M4. |
| R14 | **Uso de código e modelos de terceiros sem atribuição** | Baixa | Alto (integridade académica) | Citar bibliotecas, modelos, datasets e artigos; distinguir no relatório o que foi **integrado** do que foi **implementado**. |
| R15 | **Desequilíbrio de esforço na equipa** | Baixa | Médio | Horas registadas semanalmente; revisão nos marcos; redistribuir a margem quando necessário. |

### 6.2 Recomendações gerais
1. **Primeiro o pipeline completo, depois as melhorias.** Ter, ainda que rudimentar, o fluxo vídeo → contagens a funcionar até M2/M3 vale mais do que um detetor perfeito sem estatísticas.
2. **Decidir com números.** Cada escolha (detetor, tracker, parâmetros, critério de espera) deve ter uma métrica ou uma evidência visual que a justifique no relatório.
3. **Separar "integrado" de "implementado".** O enunciado permite integrar métodos existentes ("*implement or integrate*"). A contribuição própria está na configuração da cena, na lógica de portas e estatísticas, na avaliação e na análise, e deve ser destacada.
4. **Guardar tudo o que é intermédio** (deteções, *tracks*, viagens) em ficheiros. Isto torna a avaliação reprodutível e evita recalcular a deteção.
5. **Documentar as ambiguidades de §0** no relatório: o docente valoriza interpretações explícitas e justificadas.
6. **Ver os vídeos com os próprios olhos.** As estatísticas são pequenas o suficiente para serem verificadas manualmente em algumas sequências, o que é a melhor defesa contra erros silenciosos.
7. **Não deixar os extras opcionais** ([D, diap. 6]: classificação de direção e estimativa de fluxo) competir com o núcleo. Só depois de M4.

---

## Anexos

### Anexo A: Estrutura de repositório sugerida [S]
```
projeto/
├── run.py                  # ponto de entrada: vídeo → estatísticas
├── requirements.txt
├── README.md               # instruções de execução (entregável 3)
├── configs/
│   ├── scene_<video>.yaml  # ROI, portas, linhas, zonas de fila, fps
│   ├── detector.yaml
│   └── tracker.yaml
├── src/
│   ├── scene_tool.py       # anotação interativa da cena
│   ├── detect.py
│   ├── track.py
│   ├── gates.py            # cruzamentos, máquina de estados
│   ├── analytics.py        # contagens, OD, tempos
│   ├── visualize.py
│   ├── eval_perception.py  # P/R/mAP, TrackEval
│   └── eval_analytics.py
├── tests/                  # trajetórias sintéticas
├── gt/                     # ground truth (MOT + eventos)
├── outputs/                # resultados por vídeo (não entra no ZIP, exceto amostras)
├── results/                # tabelas e figuras finais
├── docs/                   # interfaces.md, fichas_artigos.md
└── report/
```

### Anexo B: Contratos de interface [S]
| Ficheiro | Formato (CSV, uma linha por registo) |
|---|---|
| `detections.csv` | `frame, x1, y1, x2, y2, score, class` |
| `tracks.txt` (MOTChallenge) | `frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, -1, -1` |
| `scene_<video>.yaml` | `fps`, `roi: [[x,y],…]`, `gates: {T: {entry_line: [[x,y],[x,y]], exit_line: […], inward_sign: +1, queue_zone: [[x,y],…]}, B: …, L: …, R: …}` |
| `journeys.csv` | `id, entry_gate, exit_gate, f_queue, f_entry, f_exit, travel_s, wait_s, status` |
| `summary.json` | `counts_in{gate}, counts_out{gate}, od_matrix[5×5 T,B,L,R,C], mean_travel_s{od}, mean_wait_s{gate}, mean_wait_cond_s{gate}, n_incomplete` |

Os frames são numerados a partir de 1 (convenção MOTChallenge) e os tempos estão em segundos com base no `fps` da configuração.

**Diferenças na entrega de A (30/12)**: `class` numérica em `tracks.txt` e ficheiro adicional `tracks_obb.csv` (`frame, id, cx, cy, w, h, angle, score, class`). Ver E.4.

### Anexo C: Checklist final da submissão
- [ ] O relatório cobre **arquitetura, métodos, implementação, treino/teste (se aplicável), avaliação e limitações** [E, p.4].
- [ ] O relatório apresenta as **três estatísticas** (§1.2), com o **critério de espera definido** [E, Task 5].
- [ ] O relatório identifica as **trajetórias incompletas e as portas indetermináveis** [E, Task 4].
- [ ] O relatório avalia a deteção "**sob diferentes cenários**" [E, Task 2].
- [ ] O relatório avalia o *tracking* e as **estatísticas** (contagens, portas, tempo de percurso, tempo de espera) [E, Task 6].
- [ ] O relatório inclui **visualizações**: deteções, IDs, rastos, contagens e matriz OD [E, Task 7; D, diap. 11].
- [ ] O relatório discute **falhas e limitações** [E, Task 6; D, diap. 11].
- [ ] O `code.zip` contém o código-fonte e as configurações [E, p.4].
- [ ] O README tem dependências, comandos e a **lista de vídeos/sequências avaliados** [E, p.4].
- [ ] O ZIP principal chama-se `<Apelidos>_Assign#4.zip` e o teste de fumo foi feito pelo outro membro.
- [ ] A submissão no INFORESTUDANTE foi feita **até 09/01/2027** e o comprovativo está guardado.

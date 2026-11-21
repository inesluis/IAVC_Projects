# Divisão do Assignment 3 — Real-Time Facial Analysis

Prazo: **2026-11-29**.

**Já feito (A):** M1 aquisição, M2 deteção (SCRFD + MediaPipe), M3 alinhamento (`FaceCrop` 112/224). Stage 1 completo.

## A — deteção, identidade, integração

| Tarefa | Stage | Peso PDF |
|---|---|---|
| ✅ M1 + M2 + M3 | 1 | — |
| Avaliação deteção em WIDER FACE (P/R/AP, SCRFD vs MediaPipe, tempo, caras pequenas/pose/oclusão) | 4 | 20% |
| M5 identidade: ArcFace embeddings, enrol/remove, templates médios, cosine, threshold "Unknown" calibrado em validação | 3 | 20% |
| Avaliação identidade: Rank-1, FAR/FRR, efeito nº imagens/pose/luz/oclusão | 4 | 20% |
| M6 UI + `main.py` final: enrol/remove, start/stop, escolha de fonte, toggle de módulos, overlay (identidade, idade, expressão, género, incerteza) | 2-5 | 15% |
| M7 monitorização: FPS, latência, psutil, otimização (frequência por módulo, resolução) | 4 | 10% |
| README, requirements, galeria com consentimento + apagar | 5 | 5% |

## B — atributos (modelos + treino/avaliação)

| Tarefa | Stage | Peso PDF |
|---|---|---|
| M4a idade+género multitask: fine-tune de backbone compacto em UTKFace (ou IMDB-WIKI) | 2 | 20% (partilhado) |
| Avaliação idade/género: MAE, RMSE, por faixa etária; género P/R/F1 + matriz confusão; limiar de incerteza | 4 | 10% |
| M4b expressão: treino em AffectNet (ou BTFER), intra-dataset | 2 | |
| Cross-dataset (BTFER, só classes comuns, sem fine-tune): acc, balanced acc, macro P/R/F1, matriz confusão | 4 | |
| Classe `AttributePredictor` (entrada `FaceCrop` → idade/range, género, top-k expressão + confiança), batch + inferência rápida | 2 | |
| Discussão: limitações de anotação, viés demográfico, expressão ≠ emoção | 5 | |

## Contrato entre A e B (fixar já)

- A acrescenta a `data_types.py`: `Embedding`, `AttributePrediction`. B implementa `src/attributes.py` com `predict(list[FaceCrop]) -> list[AttributePrediction]`.
- Tamanho de crop: acordar 112 vs 224 (modelos ViT de B pedem 224; ArcFace de A pede 112). Sugestão: A gera ambos, ou B reescala.
- B pode testar sem UI, a partir de `--source` e crops guardados (tecla S).

## Em conjunto

- Relatório: A escreve arquitetura, deteção, identidade, runtime, ética de galeria. B escreve atributos, protocolo, limitações de expressão/género. Introdução e conclusão em conjunto.
- Testes de sistema (§6.2) e vídeo demo: feitos juntos no fim, A conduz.

## Notas

- B tem mais treino (GPU/tempo), A tem mais integração e avaliação. Se B ficar apertado, passa a avaliação de deteção em WIDER para B (independente, não depende de treino).
- Pesos baseados na tabela de critérios do PDF; não são exatos por tarefa.

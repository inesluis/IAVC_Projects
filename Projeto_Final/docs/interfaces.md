# Contratos de interface

Qualquer alteração a um formato exige o acordo dos dois membros.

## Regras gerais
- **Vídeos**: usam-se sempre os **originais** (`video_XXX`), nunca os `_crop` nem o `_flip`. As linhas e zonas da cena têm de ser marcadas sobre o original.
- **Coordenadas**: píxeis do vídeo original, origem no canto superior esquerdo, `x` para a direita, `y` para baixo.
- **Ponto de referência do veículo**: centro da caixa. É o mesmo na caixa direita e na rodada.
- **Frames**: numerados a partir de **1**. Tempo em segundos = frames / fps.
- **Pastas**: `outputs/<video>/`, com `<video>` sem extensão (ex.: `outputs/video_005/`).
- **Classes**: `0` = veículo pequeno (carro, carrinha), `1` = veículo grande (camião, autocarro). **Pouco fiável com o modelo atual**: muitos carros ligeiros saem como `1`, por isso não usar a classe nas estatísticas.

## Membro A (perceção) → Membro B
| Ficheiro | Cabeçalho | Colunas |
|---|---|---|
| `detections.csv` | sim | `frame, x1, y1, x2, y2, score, class` |
| `tracks.txt` (MOTChallenge) | não | `frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, -1, -1` |

`detections.csv` inclui deteções fracas (score ≥ 0,05), necessárias ao ByteTrack. Para as estatísticas, usar `tracks.txt`.

### Ficheiros extra com a caixa rodada (OBB)
O Membro B pode ignorá-los. Têm as mesmas linhas, pela mesma ordem, que o ficheiro correspondente.

| Ficheiro | Cabeçalho | Colunas |
|---|---|---|
| `detections_obb.csv` | sim | `frame, cx, cy, w, h, angle, score, class` |
| `tracks_obb.csv` | sim | `frame, id, cx, cy, w, h, angle, score, class` |

`angle` em radianos, no sentido dos ponteiros do relógio, do eixo x para o lado `w`. Indica a orientação do veículo, não o sentido da marcha.

### Ground truth de perceção
Excertos definidos em `configs/gt_clips.yaml`. O `frame` é sempre o do **vídeo original**, não o do excerto.

| Ficheiro | Cabeçalho | Colunas |
|---|---|---|
| `gt/<video>/gt.txt` (MOTChallenge) | não | `frame, id, bb_left, bb_top, bb_width, bb_height, 1, 1, 1` |
| `gt/<video>/gt_obb.csv` | sim | `frame, id, cx, cy, w, h, angle` |

## Membro B (cena e análise)
| Ficheiro | Conteúdo |
|---|---|
| `configs/scene_<video>.yaml` | `fps`, `roi: [[x,y],…]`, `gates: {T: {entry_line: [[x,y],[x,y]], exit_line: […], inward_sign: +1, queue_zone: [[x,y],…]}, B: …, L: …, R: …}` |
| `journeys.csv` | `id, entry_gate, exit_gate, f_queue, f_entry, f_exit, travel_s, wait_s, status` |
| `summary.json` | `counts_in{gate}, counts_out{gate}, od_matrix[5×5 T,B,L,R,C], mean_travel_s{od}, mean_wait_s{gate}, mean_wait_cond_s{gate}, n_incomplete` |

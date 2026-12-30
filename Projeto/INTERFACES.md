# Contratos de interface (A ↔ B)

Formatos dos ficheiros trocados entre os módulos. **Qualquer alteração exige o acordo de A e B** e a atualização deste ficheiro.
Base: Anexo B de `docs/Guia_Projeto_Final.md`.

Estado: **proposta de B, por validar com A** (ver "Pontos em aberto" no fim).

---

## Convenções comuns

| Convenção | Valor |
|---|---|
| Identificador do vídeo `<video>` | Nome do ficheiro sem extensão (ex.: `video_000`) |
| Numeração dos frames | A partir de **1** (MOTChallenge). O OpenCV conta a partir de 0: gravar `frame = índice_opencv + 1` |
| Coordenadas | Píxeis do **vídeo usado no pipeline**, origem no canto superior esquerdo, x → direita, y → baixo |
| Ponto de referência do veículo | **Centro da caixa**: `((x1+x2)/2, (y1+y2)/2)` |
| Portas | `T`, `B`, `L`, `R` (braços da rotunda); `C` = **Centro (rotunda)**: origem ou destino não observado, ou seja, veículo visto dentro da rotunda sem ter cruzado uma linha de porta no início ou no fim da sua trajetória (vídeo começou/acabou com ele lá dentro, ou *track* perdida a meio) |
| Tempo | Segundos = frames / `fps` de `scene_<video>.yaml` |
| Ficheiros CSV | Separador `,`, ponto decimal `.`, UTF-8 |
| Localização | `configs/scene_<video>.yaml`; resto em `outputs/<video>/` |

---

## 1. `outputs/<video>/detections.csv` (produz: A · consome: A)

Uma linha por deteção, **com** cabeçalho.

```
frame,x1,y1,x2,y2,score,class
1,512.3,240.8,548.1,290.2,0.87,car
```

- `x1,y1` = canto superior esquerdo; `x2,y2` = canto inferior direito.
- `class`: nome em texto (`car`, `bus`, `truck`, `motorcycle`).
- Já filtradas pela ROI (de `scene_<video>.yaml`) e pelas classes de veículo.

## 2. `outputs/<video>/tracks.txt` (produz: A · consome: B)

Formato MOTChallenge, **sem** cabeçalho, uma linha por caixa seguida.

```
frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,-1,-1
1,7,512.3,240.8,35.8,49.4,0.87,car,-1,-1
```

- `id`: inteiro ≥ 1, único dentro do vídeo; o mesmo veículo mantém o mesmo `id`.
- Só *tracks* confirmadas (sem as *tentative*).

## 3. `configs/scene_<video>.yaml` (produz: B · consome: A e B)

```yaml
video: video_000.mp4
frame_size: [1920, 1080]        # [largura, altura]
fps: 29.97
reference_frame: 1              # frame onde a cena foi desenhada
roi: [[x,y], [x,y], ...]        # polígono
gates:
  T:
    entry_line: [[x,y], [x,y]]  # faixa de entrada no braço
    entry_inward_sign: +1       # sinal de s(P) do lado da rotunda
    exit_line: [[x,y], [x,y]]   # faixa de saída no braço
    exit_inward_sign: -1
    queue_zone: [[x,y], ...]    # polígono a montante da linha de entrada
  B: {...}
  L: {...}
  R: {...}
```

- `s(P) = (Bx−Ax)(Py−Ay) − (By−Ay)(Px−Ax)` para a linha `[A, B]`.
- **Entrada** na rotunda: o centro passa de `s` com sinal `−inward` para `+inward` na `entry_line`.
- **Saída**: passa de `+inward` para `−inward` na `exit_line`.

## 4. `outputs/<video>/journeys.csv` (produz: B · consome: B)

Uma linha por veículo (`id` da *track*), **com** cabeçalho.

```
id,entry_gate,exit_gate,f_queue,f_entry,f_exit,travel_s,wait_s,status
7,L,R,300,420,690,9.01,3.00,complete
```

- Campos desconhecidos ficam **vazios** (ex.: `f_queue` se não houve fila; `f_exit` se não saiu).
- `travel_s = (f_exit − f_entry)/fps`; `wait_s = (f_entry − f_queue)/fps` (0 se não parou).
- `status`:
  - `complete`: entrada e saída conhecidas (inclui inversão de marcha, entrada = saída);
  - `unknown_entry`: nasceu dentro da rotunda (`entry_gate = C`);
  - `unknown_exit`: terminou dentro da rotunda (`exit_gate = C`);
  - `unknown_both`: só foi visto dentro da rotunda;
  - `noise`: *track* demasiado curta ou veículo estático (fica fora das estatísticas).

## 5. `outputs/<video>/summary.json` (produz: B · consome: A, para o vídeo de demonstração)

```json
{
  "video": "video_000",
  "fps": 29.97,
  "counts_in":  {"T": 0, "B": 0, "L": 0, "R": 0},
  "counts_out": {"T": 0, "B": 0, "L": 0, "R": 0},
  "od_order": ["T", "B", "L", "R", "C"],
  "od_matrix": [[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0]],
  "mean_travel_s": {"L->R": 9.0},
  "mean_wait_s": {"T": 0.0, "B": 0.0, "L": 0.0, "R": 0.0},
  "mean_wait_cond_s": {"T": 0.0, "B": 0.0, "L": 0.0, "R": 0.0},
  "n_incomplete": 0
}
```

- `od_matrix[i][j]` = veículos que entraram por `od_order[i]` e saíram por `od_order[j]`.
- `mean_wait_s`: média sobre todos os que entraram pela porta; `mean_wait_cond_s`: só os que pararam.

---

## Pontos em aberto (fechar com A até M1)

1. **Versão dos vídeos**: original, `_crop` ou `_flip`? As coordenadas de `scene_<video>.yaml` só valem para o ficheiro onde foram desenhadas.
2. **Sinal "para dentro" por linha** (`entry_inward_sign` / `exit_inward_sign`) em vez de um único `inward_sign` por porta, como está no Anexo B: as duas linhas podem ser desenhadas em sentidos diferentes.
3. **`class` em texto ou em número** em `detections.csv` e `tracks.txt`.
4. **Filtro pela ROI**: feito por A na deteção (proposta) ou por B na análise.
5. **Cabeçalhos**: `tracks.txt` sem cabeçalho (padrão MOTChallenge, para o TrackEval); os restantes CSV com cabeçalho.

# T0: Velocidade de inferência (máquina de B)

- GPU: NVIDIA RTX 5060 Ti, 16 GB · torch 2.14.0+cu130 · ultralytics 8.4.253
- Modelo: `yolo11n.pt` (COCO, pré-treinado) · vídeo: `video_000.mp4` · `device=0`
- Comando: `yolo predict model=yolo11n.pt source=data/videos/video_000.mp4 imgsz=<N> device=0 save=False`

| imgsz | Tensor de entrada (1,3,H,W) | Pré-proc. (ms) | Inferência (ms) | Pós-proc. (ms) | Total (ms/frame) | ≈ FPS |
|---:|---|---:|---:|---:|---:|---:|
| 640 | (1, 3, 640, 384) | 1.1 | 8.9 | 1.1 | 11.1 | ~90 |
| 1280 | (1, 3, 1280, 736) | 1.8 | 8.6 | 1.0 | 11.4 | ~88 |

Notas:
- Não inclui a descodificação do vídeo nem o *tracking*: o débito real do pipeline será menor.
- Com o modelo `n`, a resolução quase não altera o tempo (a GPU não está saturada). A velocidade não é uma restrição: pode usar-se `imgsz=1280` e testar modelos maiores (`s`/`m`).
- O tensor de entrada é mais alto do que largo: `video_000` parece estar em **orientação vertical** (confirmar no inventário da T2).

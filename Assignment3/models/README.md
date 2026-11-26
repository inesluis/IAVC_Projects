# models/

Pasta local para os pesos dos modelos pré-treinados (`.onnx`). **Os pesos não são versionados nem submetidos** (ver `.gitignore`): cada modelo é obtido a partir da fonte original, respeitando a respetiva licença [PDF §10].

| Ficheiro esperado | Modelo | Origem | Licença |
|---|---|---|---|
| `buffalo_l/det_10g.onnx` | SCRFD-10GF (detetor principal) | [InsightFace v0.7 `buffalo_l`](https://github.com/deepinsight/insightface/releases/tag/v0.7) | Investigação académica não comercial; não redistribuir |
| `buffalo_sc/det_500m.onnx` | SCRFD-500MF (variante leve) | [InsightFace v0.7 `buffalo_sc`](https://github.com/deepinsight/insightface/releases/tag/v0.7) | Idem |
| `yunet/face_detection_yunet_2023mar.onnx` | YuNet (alternativa leve) | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| `buffalo_l/w600k_r50.onnx` | ArcFace R50 (embeddings) | InsightFace `buffalo_l` | Não comercial |
| `buffalo_sc/w600k_mbf.onnx` | ArcFace MobileFaceNet (embeddings, leve) | InsightFace `buffalo_sc` | Não comercial |
| `buffalo_l/genderage.onnx` | Idade + rótulo de género — **só baseline** de comparação no relatório, não é usado na app | InsightFace `buffalo_l` | Não comercial |
| `attributes/multitask.onnx` | **M4 da app:** idade aparente (+ intervalo de incerteza), rótulo de género do dataset e expressão visível, num só modelo | **Treinado por nós** com o [`train_multitask.py`](../train_multitask.py) (ver abaixo) | Uso académico, não comercial (herda os termos do ImageNet, do UTKFace e do AffectNet) |

`buffalo_l` inclui também `2d106det.onnx` e `1k3d68.onnx` (landmarks densos), que não são usados.

## Modelo multi-tarefa (`attributes/multitask.onnx`)

- **Arquitetura:** ResNet-18 com parte partilhada (stem + `layer1`–`layer3`) e três cópias do `layer4` + GAP + FC, uma por tarefa. Saídas:
  - `age` [N, 10]: 8 logits de década + μ + log σ², com a idade/100;
  - `gender` [N, 2]: 0 = Male, 1 = Female (rótulos do UTKFace);
  - `expression` [N, 8]: anger, disgust, fear, happy, sad, surprise, neutral, contempt (ordem do AffectNet).
- **Pré-treino:** ImageNet (`torchvision`, `ResNet18_Weights.IMAGENET1K_V1`). O código do `torchvision` é BSD-3; os pesos ImageNet seguem os termos de uso do ImageNet (investigação, não comercial).
- **Treino em duas fases:**
  1. UTKFace (`splits/utkface_split.csv`, `train`): parte partilhada + blocos da idade e do género.
  2. AffectNet (Kaggle, 8 classes, `train`): só o bloco da expressão; o resto fica congelado.
- **Entrada:** float32 (N, 3, 112, 112), BGR 0–255. O recorte é o de 112 do ArcFace convertido para o template do AffectNet por [`src/attr_alignment.py`](../src/attr_alignment.py). A normalização ImageNet está dentro do grafo.
- **Inferência na app:** [`src/attributes.py`](../src/attributes.py) (`AttributeEstimator`), em CPU, com cerca de 4 ms por cara (Ryzen 7 8700F).
- **Como obter:** o ficheiro tem 112 MB e não vai pelo git. Ou se copia do colega, ou se treina de novo com `python train_multitask.py` (precisa do UTKFace, do AffectNet e de `data/crops112/` gerado pelo `prepare_crops.py`; cerca de 3 min numa RTX 5060 Ti). A configuração e o k do intervalo ficam em `results/multitask/config.json`.
- **Licenças dos dados de treino:** o UTKFace é para investigação não comercial e o AffectNet é para investigação académica. Por isso o modelo treinado só pode ser usado nesses termos.

Todos os modelos são carregados a partir de bytes (`Path.read_bytes()`) porque o OpenCV falha com caminhos não-ASCII no Windows.

# O que EU (A) tenho de fazer

## Datasets — para que serve cada um

| Dataset | Quem usa | Para quê |
|---|---|---|
| **WIDER FACE** (já tens em `data/`) | **Tu (A)** | Avaliar se o detector (SCRFD) deteta bem faces — métricas AP, recall. Só corres um script, não fazes nada manualmente. |
| UTKFace | Inês (B) | Treinar modelo de idade/género — não é contigo |
| AffectNet / BTFER | Inês (B) | Treinar modelo de expressões — não é contigo |
| FG-NET | Inês (B) | Avaliação de idade — não é contigo |

---

## Acções que TU tens de fazer (humanas, não código)

### AGORA — testa se funciona

```bash
python main.py --identity --cpu
```
- Deves ver a câmara abrir com deteção de faces
- Se funcionar: fecha (Q)

---

### AGORA — avaliação WIDER FACE (deixa a correr, ~15min)

```bash
python eval_detection.py --cpu --plot results/pr_curve_scrfd.png
```
- Não precisas de fazer nada, só esperar
- No fim tens os números AP/recall para o relatório

---

### MAIS TARDE (quando tiveres 1 pessoa — podes ser só tu por agora)

**Enrolar a tua face na galeria:**

```bash
python main.py --identity --cpu
```
1. Fica em frente à câmara
2. Prima **E** → escreve o teu nome → Enter
3. Repete com ângulos diferentes (esquerda, direita, afastada, luz diferente) — cada **E** actualiza o teu template
4. Prima **Q** para sair

A galeria fica guardada em `gallery/gallery.npz` automaticamente.

---

### MAIS TARDE (quando tiveres 2-3 pessoas — colegas voluntários)

Para a **avaliação de identidade** (Rank-1, FAR/FRR) cria esta estrutura de pastas:

```
data/identity_eval/
  Carolina/
    enrol/   ← 5-10 fotos tuas variadas (pose, luz, expressão)
    test/    ← 5-10 fotos tuas SEPARADAS (não usadas no enrol)
  Ines/
    enrol/
    test/
  (pessoa não inscrita — para testar "Unknown")
    enrol/   ← deixar vazio ou não criar
    test/    ← fotos dela para ver se diz "Unknown"
```

Como tirar as fotos:
1. Corre `python main.py --cpu` → tecla **S** para guardar frames
2. Guarda metade em `enrol/` e metade em `test/` para cada pessoa

Depois corre:
```bash
python eval_identity.py --cpu --plot results/identity_eval.png
```

---

### MAIS TARDE (Stage 5 — final)

- Gravar vídeo demo (~1-2min) mostrando:
  - Múltiplas faces detetadas
  - Identidade conhecida reconhecida (nome aparece)
  - Pessoa desconhecida → "Unknown"
  - Atributos (quando a Inês acabar M4)

---

## Resumo de stages

| Stage | O que é | Estado | Precisas de fazer |
|---|---|---|---|
| 1 | Webcam + deteção + alinhamento | FEITO | — |
| 2 | Idade/género/expressão | Inês faz | Esperar Inês |
| 3 | Galeria identidade | FEITO (código) | Enrolar faces (tu) |
| 4 | Avaliação | Em curso | Correr eval_detection.py; depois eval identidade |
| 5 | UI final + relatório | Por fazer | Integrar M4 da Inês; README; relatório |

---

## Checklist rápida

- [ ] `python main.py --identity --cpu` corre sem erros
- [ ] `python eval_detection.py --cpu` corre e dá números (deixa a correr)
- [ ] Galeria com pelo menos a tua face enrolada
- [ ] (mais tarde) Galeria com 2+ pessoas para avaliação
- [ ] (mais tarde) Vídeo demo

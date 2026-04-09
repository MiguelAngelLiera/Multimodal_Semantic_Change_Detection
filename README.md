# MSCD-Net Pipeline: DFC2020 Pretrain → SECOND Fine-tuning

Implementación del pipeline de transferencia para **Semantic Change Detection**
basado en el paper:

> Wang et al., *"MSCD-Net: From Unimodal to Multimodal Semantic Change Detection"*,
> IEEE TGRS 2025.

---

## Estructura del proyecto

```
mscd_pipeline/
├── train_pipeline.py            ← Script principal (entry point)
│
├── datasets/
│   ├── dfc2020_dataset.py       ← DFC2020: SAR + óptico, 10 clases (pretrain)
│   └── second_dataset.py        ← SECOND:  RGB bi-temporal, 6 clases (finetune)
│
├── models/
│   └── mscd_net.py              ← Arquitectura MSCD-Net (modos pretrain / finetune)
│
├── losses/
│   └── losses.py                ← PretrainLoss (L_SS) y FinetuneLoss (L_SS+L_BC+L_SC+L_SCD)
│
└── utils/
    └── metrics.py               ← mIoU, Kappa, cIoU, bmIoU, KC, F1, SeK, Fscd
```

---

## Clases semánticas

### DFC2020 (10 clases válidas + No Data)
| Valor original | Índice interno | Clase          |
|:--------------:|:--------------:|----------------|
| 0              | 255 (ignorar)  | No Data        |
| 1              | 0              | Forest         |
| 2              | 1              | Shrubland      |
| 3              | 2              | Savanna        |
| 4              | 3              | Grassland      |
| 5              | 4              | Wetlands       |
| 6              | 5              | Croplands      |
| 7              | 6              | Urban/Built-up |
| 8              | 7              | Snow/Ice       |
| 9              | 8              | Barren         |
| 10             | 9              | Water          |

### SECOND (6 clases válidas + sin etiqueta)
| Valor original | Índice interno | Clase           |
|:--------------:|:--------------:|-----------------|
| 0              | 255 (ignorar)  | No label        |
| 1              | 0              | Ground          |
| 2              | 1              | Trees           |
| 3              | 2              | Low vegetation  |
| 4              | 3              | Water           |
| 5              | 4              | Buildings       |
| 6              | 5              | Playgrounds     |

---

## Por qué DFC2020 como pretrain

DFC2020 no tiene pares bi-temporales → no sirve para SCD directamente.
Pero sí sirve para **preentrenar los encoders multimodales**:

```
DFC2020 (SAR + Óptico, 10 clases)
  Encoder SAR  → aprende texturas radar, estructuras urbanas, vegetación
  Encoder RGB  → aprende patrones espectrales de cobertura terrestre
  MFB          → aprende a fusionar SAR y óptico eficientemente
  MSD + LSS    → aprende semántica de cobertura del suelo

      ↓  TRANSFERENCIA DE PESOS  ↓

SECOND (RGB bi-temporal, 6 clases)
  Encoders     → ajuste fino para detectar cambios temporales
  SDM + SCD    → aprendidos desde cero, sobre features ya ricos
```

---

## Estructura de datos requerida

```
/data/DFC2020/
  train/
    SAR/    *.tif   (Sentinel-1, float32, 2 canales: VV y VH)
    RGB/    *.tif   (Sentinel-2, uint16, >= 3 bandas ópticas)
    gt/     *.tif   (etiquetas uint8, valores 0–10)
  val/
    SAR/  RGB/  gt/

/data/SECOND/
  train/
    im1/    *.png   (imagen aérea RGB, T1)
    im2/    *.png   (imagen aérea RGB, T2)
    label1/ *.png   (etiqueta semántica T1, valores 0–6)
    label2/ *.png   (etiqueta semántica T2, valores 0–6)
  val/
    im1/  im2/  label1/  label2/
  test/
    im1/  im2/  label1/  label2/
```

> **Nota**: los archivos de cada split deben tener el **mismo nombre** en
> SAR/, RGB/ y gt/ (DFC2020), y en im1/, im2/, label1/, label2/ (SECOND).

---

## Instalación

```bash
pip install torch torchvision rasterio pillow numpy
```

---

## Uso

### Pipeline completo (pretrain + finetune)

```bash
python train_pipeline.py  --dfc2020_root /data/DFC2020 --second_root  /data/SECOND  --output_dir   ./checkpoints --batch_size  2  --pretrain_epochs  20 --finetune_epochs 40  --pretrain_lr     0.1 --finetune_lr     0.01
```

### Solo fine-tuning (con checkpoint existente)

```bash
python train_pipeline.py \
    --dfc2020_root /data/DFC2020 \
    --second_root  /data/SECOND  \
    --output_dir   ./checkpoints \
    --skip_pretrain \
    --pretrain_ckpt ./checkpoints/pretrain_best.pth \
    --finetune_epochs 40
```

---

## Estrategia de fine-tuning

```
Epochs 1 … N/5     (Sub-fase A — warm-up)
  ├─ Encoders:      CONGELADOS
  ├─ MFB + MSD:     CONGELADOS
  ├─ LSS:           ACTIVO  (nuevas cabezas para 6 clases)
  └─ SDM + SCD:     ACTIVO  (módulos nuevos)

Epochs N/5+1 … N   (Sub-fase B — full fine-tuning)
  └─ Todo:          ACTIVO  (LR = finetune_lr × 0.1)
```

---

## Métricas reportadas

| Fase     | Métricas                          |
|----------|-----------------------------------|
| Pretrain | mIoU, Kappa                       |
| Finetune | mIoU, Kappa, cIoU, bmIoU, KC, F1, SeK, Fscd |

Las métricas **SeK** y **Fscd** son las principales del paper para evaluar SCD.

---

## Contribución para la tesis

Este pipeline permite los siguientes experimentos de ablación:

1. **Con vs. sin pretrain**: comparar MSCD-Net entrenado desde cero vs. con
   pesos de DFC2020 → cuantifica el valor del preentrenamiento multimodal.

2. **Transferencia parcial**: congelar solo MFB vs. solo encoders → identifica
   qué módulos se benefician más.

3. **Benchmark directo**: al usar SECOND puedes comparar resultados con la
   Tabla VI del paper original (MSCD-Net reporta SeK=22.49, Fscd=61.94).

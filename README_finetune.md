# Fine-tune de MSCD-Net en SECOND y comparación con el pretrain en DFC2020

## Flujo de trabajo

| Fase | Script | Partición | Métrica para elegir `best.pth` |
|---|---|---|---|
| 1. Pretrain DFC2020 (SAR + RGB) | `train_pipeline.py` | fija por escena (train 5 / val 1 / test 1) | `val_mIoU` |
| 2. Fine-tune SECOND (SCD) | `finetune_pipeline.py` | fija 7:1:2, semilla 42 -> `splits/second_split.json` | `val_SeK` |
| 3. Comparación A vs. B | `compare_experiments.py` | la misma de la fase 2 | — |

Para correr de principio a fin está el notebook `experimentos_finetune.ipynb`.

### Datos de SECOND

```
second_dataset/
  train/ im1/ im2/ label1/ label2/   (2968 pares)
  test/  im1/ im2/ label1/ label2/   (1694 pares)
```

La partición mezcla los dos conjuntos y los divide 7:1:2 (train/val/test), igual que el paper de MSCD-Net. Se guarda **una sola vez** en `splits/second_split.json` y después todos los experimentos la reutilizan.


## Arquitectura en modo `finetune`

SECOND sólo tiene la modalidad óptica, así que para cada instante t ambos encoders reciben la misma imagen RGB. Los pesos se comparten entre T1 y T2 (Siamese):

```
F_t        = MFB( E_X(I_t), E_Y(I_t) )             t = 1, 2
f0_t, f1_t = MSD(F_t)          ->  M_S^t = LSS(f0_t)
D          = SDM( (F_1,F_2), (f1_1,f1_2), (f0_1,f0_2) )   -> M_BC = BC(D)
M_SCA^t    = (argmax M_S^t + 1) · M_BC  ,  M_SC = transición c1·6 + c2 + 1
```

- **Transferencia desde DFC2020** (`load_dfc2020_pretrain`): se copian `encoder_y`, `mfb` y `msd`. `encoder_x` (que veía SAR) se inicializa con ImageNet. Las cabezas LSS, el SDM y el predictor BC empiezan desde cero.
- **Dos sub-fases** (sólo con `init="dfc2020"`):
  1. Durante `freeze_epochs` épocas se congelan los módulos transferidos, incluidas las estadísticas de BatchNorm.
  2. Después se descongela todo. Los encoders y los módulos transferidos usan `lr · backbone_lr_mult`.
- **SDM**: combina las características de T1 y T2 con diferencia absoluta y concatenación a escalas 1/8, 1/4 y 1/2. Luego aplica bloques SDD: embedding convolucional, self-attention en ventanas normales y desplazadas (solapadas), un shortcut con proyección lineal y un ConvBlock.
- **Pérdida**: `L = L_SS + L_BC + L_SC + γ·L_SCD`.
  - `L_SS` se calcula sólo en los píxeles con cambio.
  - `L_SC` es la consistencia por similitud coseno entre las predicciones de T1 y T2.
  - En el PDF del paper no se lee bien la forma exacta de `L_SCD`. Aquí se implementa como una CE sobre los mapas M_SCA (7 clases), usando la probabilidad conjunta de cambio × clase.
- **Métricas**: OA, mIoU, SeK y Fscd con el protocolo estándar de SECOND, más BC_F1 / BC_IoU y LSS_mIoU como auxiliares.

## Métricas de entrenamiento y validación por época

`utils/engine.py` (`Trainer`) registra exactamente las mismas métricas con los prefijos `train_` y `val_` en cada época:

- tabla en consola (`train | val | train(eval)`)
- `history.csv` (una fila por época)
- `curves.png` (train vs. val para cada métrica, con línea en la mejor época)
- MLflow (`step = época`, por defecto `sqlite:///mlflow.db`, si se pone `mlflow_uri=None` se desactiva)

Con `train_eval_subset=N` se evalúan además N muestras fijas de train en modo eval, sin augmentation. Así la métrica de train se mide igual que la de val: la columna `train_X` normal se acumula mientras el modelo se entrena, con augmentation y BatchNorm en modo train.

También se guarda `last.pth`, con el que se puede reanudar usando `resume=".../last.pth"`, y opcionalmente se aplica early stopping con `patience`.

## Comparación

```python
from finetune_pipeline import FinetuneConfig
from compare_experiments import run_comparison

base = FinetuneConfig(second_root="../second_dataset", epochs=50)
run_comparison(
    base,
    pretrain_ckpt="checkpoints/.../pretrain_best.pth",
    approaches=("pretrain_dfc2020", "solo_second"),
)
```


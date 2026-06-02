"""
Pipeline principal: DFC2020 Pretrain → SECOND Fine-tuning
==========================================================

Fase 1 — PRETRAIN en DFC2020 (10 clases, SAR + óptico)
    Objetivo: entrenar los encoders multimodales + MFB + MSD + LSS Predictor
    para segmentación semántica, explotando la riqueza de DFC2020.

Fase 2 — FINE-TUNING en SECOND (6 clases, SCD bi-temporal)
    Sub-fase A (warm-up):    encoders congelados, entrenar SDM + SCD Predictor
    Sub-fase B (full):       descongelar todo, afinar con LR reducido

Uso:
    # Pipeline completo
    python train_pipeline.py \\
        --dfc2020_root /data/DFC2020 \\
        --second_root  /data/SECOND  \\
        --output_dir   ./checkpoints

    # Saltar pretrain (checkpoint ya existe)
    python train_pipeline.py \\
        --dfc2020_root /data/DFC2020 \\
        --second_root  /data/SECOND  \\
        --output_dir   ./checkpoints \\
        --skip_pretrain \\
        --pretrain_ckpt ./checkpoints/pretrain_best.pth
"""

import argparse
import os
import sys
import time
from collections import Counter
from datetime import datetime as dt

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from _datasets.dfc2020_dataset import NUM_CLASSES_DFC2020, SCENES, DFC2020Dataset
from _datasets.second_dataset import NUM_CLASSES_SECOND, SECONDDataset
from losses.losses import FinetuneLoss, PretrainLoss
from models.mscd_net import MSCDNet
from utils.metrics import (
    BinaryChangeMetrics,
    SCDMetrics,
    SegmentationMetrics,
    print_metrics_summary,
)
from utils.utils import delete_old

# Añadir raíz del proyecto al path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# CHECKPOINTS


def save_checkpoint(model, optimizer, epoch, metric, path, tag=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "tag": tag,
            "epoch": epoch,
            "metric": metric,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
        },
        path,
    )
    print(f" Checkpoint {path}  (epoch={epoch}, metric={metric:.4f})")
    print(f" Checkpoint {path}  (epoch={epoch}, metric={metric:.4f})")


def load_pretrained_weights(model, path):
    """
    Carga pesos de pretrain en el modelo de finetune.
    Usa strict=False para ignorar claves que no coinciden
    (ej. cabezas LSS con num_classes diferente).
    """
    ckpt = torch.load(path, map_location="cpu")
    model_state = model.state_dict()
    pretrained = {
        k: v
        for k, v in ckpt["model_state"].items()
        if k in model_state and model_state[k].shape == v.shape
    }
    model_state.update(pretrained)
    model.load_state_dict(model_state)
    loaded = len(pretrained)
    total = len(model_state)
    print(
        f"  [✓] Pesos cargados: {loaded}/{total} capas "
        f"({100*loaded/total:.1f}%) desde {path}"
    )
    return ckpt.get("epoch", 0)


def inverse_class_frecuency(distr):
    N = sum(distr.values())
    C = NUM_CLASSES_DFC2020
    w = []
    for c in range(C):
        d = C * distr.get(c, 0)
        if d:
            w.append(N / (d))
        else:
            w.append(0)
    return torch.tensor(w, dtype=float, requires_grad=False)


mlflow.set_tracking_uri("file:./checkpoints/mlflow_runs")


def cross_validation(**kwargs):
    args = parse_args(**kwargs)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"-----> DEVICE: {device}")
    checkpoints = "./checkpoints"

    if args._delete_old:
        delete_old(checkpoints)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*64}")
    print("  MSCD-Net Pipeline")
    print("  Cross-validation")
    print(f"  Dispositivo  : {device}")
    print(f"  DFC2020 root : {args.dfc2020_root}")
    # print(f"  SECOND root  : {args.second_root}")
    print(f"  Output dir   : {args.output_dir}")
    print(f"{'='*64}")

    mlflow.set_experiment(f"MSCD-Net_SAR_RGB_7Scenes_{str(dt.now())[:10]}")

    with mlflow.start_run(run_name="CrossVal_Atencion") as parent_run:

        h_parameters = {
            k: kwargs[k] for k in ("pretrain_lr", "pretrain_epochs", "batch_size")
        }

        mlflow.log_params(h_parameters)

        miou_por_fold = []

        fold = 1

        start_time = time.time()
        times = []
        scenes_ = SCENES if args.cv_complete else SCENES[0:1]
        for i, scene in enumerate(scenes_):
            for remain_s in SCENES[i + 1 : i + 2]:

                ini_fold_time = time.time()

                val_ds = [scene, remain_s]
                train_ds = [s for s in SCENES if s not in val_ds]

                with mlflow.start_run(
                    run_name=f"Fold_{fold}_Test-{val_ds[0]}_{val_ds[1]}", nested=True
                ):
                    print(f"--- Iniciando Fold {fold} (Validando en {val_ds}) ---")

                    mlflow.log_param("val_scene", val_ds)

                    pretrain_path, model, losses = pretrain(
                        args, device, args.pretrain_classes, train_ds
                    )

                    total_val_loss, val_miou = pretrain_validation(
                        args, model, device, val_ds
                    )

                    mlflow.log_metrics(
                        {
                            "train_miou": np.array(losses["miou"]).mean().item(),
                            "train_batches_loss": np.array(losses["batches"])
                            .mean()
                            .item(),
                            "train_epoch_loss": np.array(losses["epoch"]).mean().item(),
                            "val_loss": total_val_loss,
                            "val_miou": val_miou,
                        },
                        step=fold,
                    )

                    mlflow.log_artifact(pretrain_path, artifact_path="model_weights")

                    miou_por_fold.append(val_miou)

                times.append(time.time() - ini_fold_time)

                fold += 1

        elapsed_time = time.time() - start_time
        promedio_cv = sum(miou_por_fold) / len(miou_por_fold)
        mlflow.log_metric("mIoU_Promedio_CrossVal", promedio_cv)
        print(f"\n{'='*64}")
        print("  Pipeline completo.")
        print(
            f"Validación Cruzada Terminada. mIoU Promedio: {promedio_cv:.4f}, tiempo: {elapsed_time}, tiempo promedio: {np.array(times).mean().item()}"
        )
        print(f"{'='*64}\n")

    return model


# FASE 1: PRETRAIN — DFC2020


def pretrain(args, device, pretrain_classes, train_list) -> tuple:
    """
    Entrena encoders SAR + óptico + MFB + MSD + LSS sobre DFC2020.
    Retorna la ruta al mejor checkpoint.
    """
    NUM_CLASSES_DFC2020 = pretrain_classes

    print("\n" + "=" * 64)
    print("  FASE 1: PRETRAIN en DFC2020")
    print(
        f"  Clases: {NUM_CLASSES_DFC2020} | LR: {args.pretrain_lr} | "
        f"Epochs: {args.pretrain_epochs}"
    )
    print("=" * 64)

    # Datasets
    # Datasets
    train_ds = DFC2020Dataset(
        args.dfc2020_root,
        split="val",
        patch_size=256,
        augment=True,
        re_mapping_labels={0: 0, 1: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 6, 9: 7},
        train_list=train_list,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    distr = Counter({})

    for batch in train_loader:
        label = batch["label"]
        distr += Counter(label.flatten().tolist())

    # Modelo
    # Modelo
    model = MSCDNet(
        num_classes_pretrain=NUM_CLASSES_DFC2020,
        num_classes_finetune=NUM_CLASSES_SECOND,
        sar_channels=2,
        rgb_channels=3,
        mode="pretrain",
    ).to(device)

    # Optimizador / Scheduler
    # Optimizador / Scheduler
    optimizer = SGD(
        model.parameters(), lr=args.pretrain_lr, momentum=0.9, weight_decay=5e-4
    )
    scheduler = StepLR(optimizer, step_size=2, gamma=0.9)  # paper: decay 10% / 2 epochs

    # ── Loss y Métricas ───

    criterion = PretrainLoss(
        num_classes=NUM_CLASSES_DFC2020, weight=inverse_class_frecuency(distr)
    ).to(device)
    train_seg_m = SegmentationMetrics(NUM_CLASSES_DFC2020)

    best_miou = 0.0
    best_path = os.path.join(args.output_dir, "pretrain_best.pth")

    loss_per_batches = []
    loss_per_epoch = []
    miou_per_epoch = []

    loss_per_batches = []
    loss_per_epoch = []
    miou_per_epoch = []

    # ── Loop ──────────────────────────────────────────────────────────────────
    for epoch in tqdm(range(1, args.pretrain_epochs + 1)):
        # --- Train ---
        model.train()
        train_seg_m.reset()
        epoch_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            sar = batch["sar"].to(device)
            rgb = batch["rgb"].to(device)
            label = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(sar=sar, rgb=rgb)
            loss, _ = criterion(outputs, {"label": label})
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            train_seg_m.update(outputs["seg"].argmax(1).cpu(), label.cpu())

            if (step + 1) % 100 == 0:
                loss_per_100_batches = epoch_loss / (step + 1)
                print(
                    f"  [{epoch}/{args.pretrain_epochs}] "
                    f"step {step+1}/{len(train_loader)}  "
                    f"loss={loss_per_100_batches:.4f}  "
                    f"loss={loss_per_100_batches:.4f}  "
                    f"({time.time()-t0:.0f}s)"
                )
                loss_per_batches.append(loss_per_100_batches)

        scheduler.step()
        train_miou = train_seg_m.compute_miou()
        avg_loss_epoch = epoch_loss / len(train_loader)
        miou_per_epoch.append(train_miou)
        loss_per_epoch.append(avg_loss_epoch)

        mlflow.log_metrics(
            {"train_loss_epoch": avg_loss_epoch, "train_miou_epoch": train_miou},
            step=epoch,
        )

        if train_miou > best_miou:
            best_miou = train_miou
            save_checkpoint(
                model, optimizer, epoch, train_miou, best_path, tag="pretrain"
            )
    losses = {
        "miou": miou_per_epoch,
        "batches": loss_per_batches,
        "epoch": loss_per_epoch,
    }

    print(f"\n Pretrain completo. Mejor mIoU val: {best_miou:.4f}")
    return best_path, model, losses


def pretrain_validation(args, model, device, val_list):
    val_ds = DFC2020Dataset(
        args.dfc2020_root,
        split="val",
        patch_size=256,
        augment=False,
        train_list=val_list,
        re_mapping_labels={0: 0, 1: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 6, 9: 7},
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    distr = Counter({})

    for batch in val_loader:
        label = batch["label"]
        distr += Counter(label.flatten().tolist())

    criterion = PretrainLoss(
        num_classes=NUM_CLASSES_DFC2020, weight=inverse_class_frecuency(distr)
    ).to(device)
    val_seg_m = SegmentationMetrics(NUM_CLASSES_DFC2020)
    # --- Validation ---
    model.eval()
    val_seg_m.reset()
    val_loss = 0.0

    with torch.no_grad():
        for batch in val_loader:
            sar = batch["sar"].to(device)
            rgb = batch["rgb"].to(device)
            label = batch["label"].to(device)
            outputs = model(sar=sar, rgb=rgb)
            loss, _ = criterion(outputs, {"label": label})
            val_loss += loss.item()
            val_seg_m.update(outputs["seg"].argmax(1).cpu(), label.cpu())

    val_miou = val_seg_m.compute_miou()
    total_val_loss = val_loss / len(val_loader)
    print(f"  Val loss={total_val_loss:.4f}    mIoU={val_miou:.4f}  ")

    return total_val_loss, val_miou


# FASE 2: FINE-TUNING — SECOND


def finetune(args, pretrain_ckpt: str, device) -> str:
    """
    Fine-tuning completo para SCD en SECOND.
    Retorna la ruta al mejor checkpoint.
    """
    print("\n" + "=" * 64)
    print("  FASE 2: FINE-TUNING en SECOND")
    print(
        f"  Clases: {NUM_CLASSES_SECOND} | LR: {args.finetune_lr} | "
        f"Epochs: {args.finetune_epochs}"
    )
    print("=" * 64)

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = SECONDDataset(
        args.second_root, split="train", patch_size=512, augment=True
    )
    val_ds = SECONDDataset(args.second_root, split="val", patch_size=512, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # ── Modelo: construir en modo pretrain y cargar pesos ─────────────────────
    model = MSCDNet(
        num_classes_pretrain=NUM_CLASSES_DFC2020,
        num_classes_finetune=NUM_CLASSES_SECOND,
        sar_channels=2,
        rgb_channels=3,
        mode="pretrain",
    )
    print(f"\n  Cargando pesos preentrenados: {pretrain_ckpt}")
    load_pretrained_weights(model, pretrain_ckpt)

    # Transición a modo finetune (añade SDM + SCD Predictor, adapta encoder_x a RGB)
    model.switch_to_finetune()
    model = model.to(device)

    # ── Loss ──────────────────────────────────────────────────────────────────
    criterion = FinetuneLoss(num_classes=NUM_CLASSES_SECOND).to(device)

    # ── Warm-up epochs (encoders congelados) ──────────────────────────────────
    warmup_epochs = max(1, args.finetune_epochs // 5)
    best_fscd = 0.0
    best_path = os.path.join(args.output_dir, "finetune_best.pth")

    def get_trainable_params(model, freeze_encoders=False):
        if freeze_encoders:
            frozen = set()
            frozen.update(id(p) for p in model.encoder_x.parameters())
            frozen.update(id(p) for p in model.encoder_y.parameters())
            return [
                p for p in model.parameters() if id(p) not in frozen and p.requires_grad
            ]
        return list(model.parameters())

    # ── Loop ──────────────────────────────────────────────────────────────────
    optimizer = None
    scheduler = None

    for epoch in range(1, args.finetune_epochs + 1):

        # Sub-fase A: warm-up (encoders congelados)
        if epoch == 1:
            params = get_trainable_params(model, freeze_encoders=True)
            optimizer = SGD(
                params, lr=args.finetune_lr, momentum=0.9, weight_decay=5e-4
            )
            scheduler = StepLR(optimizer, step_size=2, gamma=0.9)
            print(f"  Sub-fase A: {warmup_epochs} epochs — encoders CONGELADOS")

        # Sub-fase B: descongelar todo
        if epoch == warmup_epochs + 1:
            params = get_trainable_params(model, freeze_encoders=False)
            optimizer = SGD(
                params, lr=args.finetune_lr * 0.1, momentum=0.9, weight_decay=5e-4
            )
            scheduler = StepLR(optimizer, step_size=2, gamma=0.9)
            print(f"\n  Sub-fase B: epoch {epoch} — TODOS los parámetros activos")

        # --- Train ---
        model.train()
        train_seg = SegmentationMetrics(NUM_CLASSES_SECOND)
        train_cd = BinaryChangeMetrics()
        epoch_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            im1 = batch["im1"].to(device)
            im2 = batch["im2"].to(device)
            label1 = batch["label1"].to(device)
            label2 = batch["label2"].to(device)
            binary_change = batch["binary_change"].to(device)
            semantic_change = batch["semantic_change"].to(device)

            optimizer.zero_grad()
            outputs = model(im1=im1, im2=im2)
            loss, loss_dict = criterion(
                outputs,
                {
                    "label1": label1,
                    "label2": label2,
                    "binary_change": binary_change,
                    "semantic_change": semantic_change,
                },
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            train_seg.update(outputs["seg_t1"].argmax(1).cpu(), label1.cpu())
            train_cd.update(
                outputs["binary_change"].argmax(1).cpu(), binary_change.cpu()
            )

            if (step + 1) % 100 == 0:
                parts = " | ".join(f"{k}={v:.3f}" for k, v in loss_dict.items())
                print(
                    f"  [{epoch}/{args.finetune_epochs}] "
                    f"step {step+1}/{len(train_loader)}  {parts}  "
                    f"({time.time()-t0:.0f}s)"
                )

        scheduler.step()

        # --- Validation ---
        model.eval()
        val_seg = SegmentationMetrics(NUM_CLASSES_SECOND)
        val_cd = BinaryChangeMetrics()
        val_scd = SCDMetrics(NUM_CLASSES_SECOND)
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                im1 = batch["im1"].to(device)
                im2 = batch["im2"].to(device)
                label1 = batch["label1"].to(device)
                label2 = batch["label2"].to(device)
                binary_change = batch["binary_change"].to(device)
                semantic_change = batch["semantic_change"].to(device)

                outputs = model(im1=im1, im2=im2)
                loss, _ = criterion(
                    outputs,
                    {
                        "label1": label1,
                        "label2": label2,
                        "binary_change": binary_change,
                        "semantic_change": semantic_change,
                    },
                )
                val_loss += loss.item()

                pred_bc = outputs["binary_change"].argmax(1).cpu()
                pred_seg1 = outputs["seg_t1"].argmax(1).cpu()
                pred_seg2 = outputs["seg_t2"].argmax(1).cpu()

                val_seg.update(pred_seg1, label1.cpu())
                val_cd.update(pred_bc, binary_change.cpu())
                val_scd.update(
                    pred_seg1,
                    pred_seg2,
                    pred_bc,
                    label1.cpu(),
                    label2.cpu(),
                    binary_change.cpu(),
                )

        val_fscd = val_scd.compute_fscd()
        print(
            f"\n  Epoch {epoch}/{args.finetune_epochs}  "
            f"(LR={scheduler.get_last_lr()[0]:.5f})"
        )
        print("  Train:")
        print_metrics_summary(train_seg, train_cd, prefix="    ")
        print(f"  Val (loss={val_loss/len(val_loader):.4f}):")
        print_metrics_summary(val_seg, val_cd, val_scd, prefix="    ")
        print()

        if val_fscd > best_fscd:
            best_fscd = val_fscd
            save_checkpoint(
                model, optimizer, epoch, val_fscd, best_path, tag="finetune"
            )

    print(f"\n  [✓] Fine-tuning completo. Mejor Fscd val: {best_fscd:.4f}")
    return best_path


# ARGUMENTOS


def parse_args(**kwargs):
    if kwargs:
        return Args(**kwargs)
    else:
        p = argparse.ArgumentParser(
            description="MSCD-Net: DFC2020 pretrain -> SECOND fine-tuning"
        )
        # Rutas
        p.add_argument("--dfc2020_root", type=str, required=True)
        p.add_argument("--second_root", type=str, required=True)
        p.add_argument(
            "--output_dir",
            type=str,
            default=f"./checkpoints/entrenamiento_{str(dt.now())[0:19]}/",
        )

        # Hiperparámetros
        p.add_argument("--batch_size", type=int, default=2)
        p.add_argument("--pretrain_epochs", type=int, default=20)
        p.add_argument("--finetune_epochs", type=int, default=40)
        p.add_argument("--pretrain_lr", type=float, default=0.1)
        p.add_argument("--finetune_lr", type=float, default=0.01)
        # Hiperparámetros
        p.add_argument("--batch_size", type=int, default=2)
        p.add_argument("--pretrain_epochs", type=int, default=20)
        p.add_argument("--finetune_epochs", type=int, default=40)
        p.add_argument("--pretrain_lr", type=float, default=0.1)
        p.add_argument("--finetune_lr", type=float, default=0.01)

        # Saltar pretrain
        p.add_argument("--skip_pretrain", action="store_true")
        p.add_argument(
            "--pretrain_ckpt",
            type=str,
            default=None,
            help="Checkpoint de pretrain (obligatorio si --skip_pretrain)",
        )
        # Saltar pretrain
        p.add_argument("--skip_pretrain", action="store_true")
        p.add_argument(
            "--pretrain_ckpt",
            type=str,
            default=None,
            help="Checkpoint de pretrain (obligatorio si --skip_pretrain)",
        )

        # Hardware
        p.add_argument("--gpu", type=int, default=0)

        # carpetas
        p.add_argument("--_delete_old", type=int, default=0)
        return p.parse_args()
        # Hardware
        p.add_argument("--gpu", type=int, default=0)

        # carpetas
        p.add_argument("--_delete_old", type=int, default=0)
        return p.parse_args()


class Args:

    def __init__(
        self,
        gpu,
        _delete_old,
        output_dir,
        dfc2020_root,
        batch_size,
        pretrain_epochs,
        finetune_epochs,
        pretrain_lr,
        pretrain_classes,
        finetune_lr,
        cv_complete,
    ):
        self.gpu = gpu
        self._delete_old = _delete_old
        self.output_dir = output_dir
        self.dfc2020_root = dfc2020_root

        self.batch_size = batch_size
        self.pretrain_epochs = pretrain_epochs
        self.finetune_epochs = finetune_epochs
        self.pretrain_lr = pretrain_lr
        self.pretrain_classes = pretrain_classes
        self.finetune_lr = finetune_lr
        self.cv_complete = cv_complete


def main(**kwargs):
    args = parse_args(**kwargs)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    checkpoints = "./checkpoints"

    if args._delete_old:
        delete_old(checkpoints)

    checkpoints = "./checkpoints"

    if args._delete_old:
        delete_old(checkpoints)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*64}")
    print("  MSCD-Net Pipeline")
    print(f"  Dispositivo  : {device}")
    print(f"  DFC2020 root : {args.dfc2020_root}")
    # print(f"  SECOND root  : {args.second_root}")
    # print(f"  SECOND root  : {args.second_root}")
    print(f"  Output dir   : {args.output_dir}")
    print(f"{'='*64}")

    # Fase 1
    # Fase 1
    # if args.skip_pretrain:
    #     if not args.pretrain_ckpt:
    #         raise ValueError("Debes pasar --pretrain_ckpt si usas --skip_pretrain")
    #     pretrain_path = args.pretrain_ckpt
    #     print(f"\n  [skip] Usando checkpoint de pretrain: {pretrain_path}")
    # else:
    pretrain_path, model, losses = pretrain(
        args, device, args.pretrain_classes, ["BlackForest", "MexicoCity"]
    )

    # Fase 2
    # final_path = finetune(args, pretrain_path, device)
    # Fase 2
    # final_path = finetune(args, pretrain_path, device)

    print(f"\n{'='*64}")
    print("  Pipeline completo.")
    # print(f"  Modelo final: {final_path}")
    # print(f"  Modelo final: {final_path}")
    print(f"{'='*64}\n")

    return pretrain_path, model, losses


# if __name__ == "__main__":
#     _kwargs = {
#         "gpu": 0,
#         "_delete_old": 1,
#         "output_dir": f"./checkpoints/entrenamiento_{str(dt.now())[0:19]}/",
#         "dfc2020_root": "data/DFC2020"
#     }
#     main(**_kwargs)

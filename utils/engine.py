"""
Common training engine for the pretraining (DFC2020) and the fine-tuning (SECOND).

Each epoch:
    1. trains on train (train mode, with augmentation)
    2. evaluates on val (eval mode, no augmentation)
    3. (optional) evaluates a fixed subset of train in eval mode, to obtain a
       training metric measured exactly like the validation one
       (`train_eval_*` columns)
    4. logs EVERYTHING with the same metric names (`train_X` / `val_X`) to:
         - history.csv  (one row per epoch)
         - curves.png   (train vs val per metric, updated every epoch)
         - MLflow       (step = epoch, to overlay curves in the UI)
         - console      (train | val table)
    5. saves `best.pth` (according to the monitored validation metric) and
       `last.pth` (to resume).
"""

import csv
import json
import math
import os
import random
import time
from collections import defaultdict
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from utils.metrics import SCDMetrics, SegmentationMetrics


# Reproducibilidad / utilidades
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def get_device(gpu: int = 0) -> torch.device:
    return torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")


def make_loader(
    ds, batch_size, shuffle, num_workers=4, drop_last=False, seed=42
) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        worker_init_fn=_seed_worker,
        generator=g,
        persistent_workers=num_workers > 0,
    )



# Tareas: definen cómo se alimenta el modelo y qué métricas se calculan

class PretrainTask:
    """DFC2020 multimodal segmentation: model(sar, rgb) -> seg."""

    name = "pretrain"

    def __init__(self, num_classes: int):
        self.num_classes = num_classes

    def forward(self, model, batch, device):
        sar = batch["sar"].to(device, non_blocking=True)
        rgb = batch["rgb"].to(device, non_blocking=True)
        bd = {"label": batch["label"].to(device, non_blocking=True)}
        return model(sar=sar, rgb=rgb), bd

    def new_metrics(self):
        return SegmentationMetrics(self.num_classes)

    def update_metrics(self, metrics, outputs, bd):
        metrics.update(outputs["seg"].argmax(1), bd["label"])


class FinetuneTask:
    """SECOND bi-temporal SCD: model(img1, img2) -> seg1, seg2, bc."""

    name = "finetune"

    def __init__(self, num_classes: int, threshold: float = 0.5):
        self.num_classes = num_classes
        self.threshold = threshold

    def forward(self, model, batch, device):
        img1 = batch["img1"].to(device, non_blocking=True)
        img2 = batch["img2"].to(device, non_blocking=True)
        bd = {
            k: batch[k].to(device, non_blocking=True)
            for k in ("label1", "label2", "change")
        }
        return model(img1=img1, img2=img2), bd

    def new_metrics(self):
        return SCDMetrics(self.num_classes, self.threshold)

    def update_metrics(self, metrics, outputs, bd):
        metrics.update(outputs, bd)



# Historial y gráficas

def save_history_csv(history: list[dict], path: str):
    keys = []
    for row in history:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for row in history:
            w.writerow(row)


def load_history_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        out.append(
            {
                k: (float(v) if v not in ("", None) else float("nan"))
                for k, v in r.items()
            }
        )
    return out


def plot_history(
    history: list[dict],
    path: str,
    metrics: list[str] | None = None,
    monitor: str | None = None,
    title: str = "",
):
    """One subplot per metric with the train / val (and train_eval) curves."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if not history:
        return
    if metrics is None:
        metrics = [k[4:] for k in history[0] if k.startswith("val_")]
    metrics = [m for m in metrics if f"val_{m}" in history[0]]
    n = len(metrics)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig = Figure(figsize=(5.5 * cols, 3.8 * rows))
    FigureCanvasAgg(fig)
    epochs = [r["epoch"] for r in history]
    for i, m in enumerate(metrics):
        ax = fig.add_subplot(rows, cols, i + 1)
        for prefix, style in (("train_", "-o"), ("train_eval_", ":s"), ("val_", "-o")):
            key = prefix + m
            if key in history[0]:
                ax.plot(
                    epochs,
                    [r.get(key, np.nan) for r in history],
                    style,
                    ms=3,
                    label=prefix.rstrip("_"),
                )
        if monitor and m == monitor:
            vals = [r[f"val_{m}"] for r in history]
            b = int(np.nanargmax(vals)) if "loss" not in m else int(np.nanargmin(vals))
            ax.axvline(epochs[b], color="gray", ls="--", lw=0.8)
        ax.set_title(m)
        ax.set_xlabel("época")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)


def print_epoch_table(epoch, epochs, row, metric_order):
    lr = row.get("lr", float("nan"))
    print(
        f"\n-- Época {epoch}/{epochs} | lr={lr:.2e} | {row.get('time_s', 0):.0f}s "
        + "-" * 20
    )
    has_te = any(k.startswith("train_eval_") for k in row)
    hdr = f"  {'métrica':<14}{'train':>10}{'val':>10}" + (
        f"{'train(eval)':>13}" if has_te else ""
    )
    print(hdr)

    def f(v, w):
        return f"{v:>{w}.4f}" if abs(v) < 1e5 or math.isnan(v) else f"{v:>{w}.3e}"

    for m in metric_order:
        if f"val_{m}" not in row:
            continue
        line = f"  {m:<14}{f(row.get(f'train_{m}', float('nan')), 10)} {f(row[f'val_{m}'], 9)}"
        if has_te:
            line += f" {f(row.get(f'train_eval_{m}', float('nan')), 12)}"
        print(line)


# Trainer
class Trainer:
    """
    Args:
        model, task, criterion, optimizer, scheduler, device
        out_dir         : experiment output folder
        monitor         : validation metric used to select best.pth (no prefix)
        monitor_mode    : "max" | "min"
        grad_clip       : maximum gradient norm (None = no clipping)
        amp             : mixed precision (fp16) on CUDA
        epoch_callback  : f(epoch, trainer) at the start of each epoch (e.g.
                          freeze / unfreeze modules)
        train_mode_hook : f(model) after model.train() (e.g. keep the
                          BatchNorm of frozen modules in eval mode)
        patience        : early stopping (epochs without improvement). None = disabled
        metric_order    : order of the metrics in the table/plot
        config          : dict stored in the checkpoints
    """

    def __init__(
        self,
        model: nn.Module,
        task,
        criterion: nn.Module,
        optimizer,
        scheduler,
        device,
        out_dir: str,
        monitor: str,
        monitor_mode: str = "max",
        grad_clip: float | None = 1.0,
        amp: bool = False,
        epoch_callback: Callable | None = None,
        train_mode_hook: Callable | None = None,
        patience: int | None = None,
        metric_order: list[str] | None = None,
        config: dict | None = None,
        log_mlflow: bool = True,
    ):
        self.model, self.task, self.criterion = model, task, criterion
        self.optimizer, self.scheduler, self.device = optimizer, scheduler, device
        self.out_dir = out_dir
        self.monitor, self.monitor_mode = monitor, monitor_mode
        self.grad_clip = grad_clip
        self.amp = amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.epoch_callback = epoch_callback
        self.train_mode_hook = train_mode_hook
        self.patience = patience
        self.metric_order = metric_order or ["loss"]
        self.config = config or {}
        self.log_mlflow = log_mlflow
        self.history: list[dict] = []
        self.best = -math.inf if monitor_mode == "max" else math.inf
        self.best_epoch = 0
        self.start_epoch = 1
        os.makedirs(out_dir, exist_ok=True)
        self.best_path = os.path.join(out_dir, "best.pth")
        self.last_path = os.path.join(out_dir, "last.pth")


    def _is_better(self, v):
        return v > self.best if self.monitor_mode == "max" else v < self.best

    def run_epoch(self, loader, train: bool, desc: str = "") -> dict[str, float]:
        model = self.model
        if train:
            model.train()
            if self.train_mode_hook:
                self.train_mode_hook(model)
        else:
            model.eval()

        metrics = self.task.new_metrics()
        sums = defaultdict(float)
        n = 0
        skipped = 0
        pbar = tqdm(loader, desc=desc, leave=False)
        with torch.set_grad_enabled(train):
            for batch in pbar:
                with torch.autocast(
                    self.device.type, dtype=torch.float16, enabled=self.amp
                ):
                    outputs, bd = self.task.forward(model, batch, self.device)
                    loss, info = self.criterion(outputs, bd)
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    if self.grad_clip:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                bs = next(iter(bd.values())).shape[0]
                sums["loss"] += loss.item() * bs
                for k, v in info.items():
                    sums[k] += v * bs
                n += bs
                outputs = {k: v.detach().float() for k, v in outputs.items()}
                self.task.update_metrics(metrics, outputs, bd)
                pbar.set_postfix(loss=f"{sums['loss'] / n:.4f}")

        if skipped:
            print(f"  [aviso] {skipped} batches con pérdida no finita fueron omitidos")
        res = {k: v / max(n, 1) for k, v in sums.items()}
        res.update(metrics.compute_all())
        return res


    def save_checkpoint(self, path, epoch, metric, tag):
        torch.save(
            {
                "tag": tag,
                "epoch": epoch,
                "metric": metric,
                "monitor": self.monitor,
                "model_state": self.model.state_dict(),
                "optim_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict()
                if self.scheduler
                else None,
                "best": self.best,
                "best_epoch": self.best_epoch,
                "history": self.history,
                "config": self.config,
            },
            path,
        )

    def resume(self, path: str):
        """Resumes from a last.pth (weights, optimizer, scheduler and history)."""
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model_state"])
        self.optimizer.load_state_dict(ck["optim_state"])
        if self.scheduler and ck.get("scheduler_state"):
            self.scheduler.load_state_dict(ck["scheduler_state"])
        self.history = ck.get("history", [])
        self.best = ck.get("best", self.best)
        self.best_epoch = ck.get("best_epoch", 0)
        self.start_epoch = ck["epoch"] + 1
        print(f"[Resume] desde {path}: continúa en la época {self.start_epoch}")

    def _log(self, row, epoch):
        if not self.log_mlflow:
            return
        import mlflow

        if mlflow.active_run() is None:
            return
        clean = {
            k: float(v)
            for k, v in row.items()
            if k != "epoch" and isinstance(v, (int, float)) and math.isfinite(v)
        }
        mlflow.log_metrics(clean, step=epoch)


    def fit(self, train_loader, val_loader, epochs: int, train_eval_loader=None):
        bad_epochs = 0
        for epoch in range(self.start_epoch, epochs + 1):
            if self.epoch_callback:
                self.epoch_callback(epoch, self)
            t0 = time.time()
            lrs = [g["lr"] for g in self.optimizer.param_groups]

            tr = self.run_epoch(train_loader, True, f"[{epoch}/{epochs}] train")
            va = self.run_epoch(val_loader, False, f"[{epoch}/{epochs}] val")
            te = (
                self.run_epoch(
                    train_eval_loader, False, f"[{epoch}/{epochs}] train-eval"
                )
                if train_eval_loader is not None
                else {}
            )
            if self.scheduler is not None:
                self.scheduler.step()

            row = {"epoch": epoch, "lr": lrs[-1]}
            for i, lr in enumerate(lrs):
                row[f"lr_group{i}"] = lr
            row["time_s"] = time.time() - t0
            row.update({f"train_{k}": v for k, v in tr.items()})
            row.update({f"val_{k}": v for k, v in va.items()})
            row.update({f"train_eval_{k}": v for k, v in te.items()})
            self.history.append(row)

            print_epoch_table(epoch, epochs, row, self.metric_order)
            save_history_csv(self.history, os.path.join(self.out_dir, "history.csv"))
            plot_history(
                self.history,
                os.path.join(self.out_dir, "curves.png"),
                self.metric_order,
                self.monitor,
                title=os.path.basename(os.path.normpath(self.out_dir)),
            )
            self._log(row, epoch)

            current = va[self.monitor]
            if self._is_better(current):
                self.best, self.best_epoch = current, epoch
                bad_epochs = 0
                self.save_checkpoint(self.best_path, epoch, current, tag="best")
                print(
                    f"  [OK] nuevo mejor val_{self.monitor}={current:.4f} -> {self.best_path}"
                )
            else:
                bad_epochs += 1
            self.save_checkpoint(self.last_path, epoch, current, tag="last")

            if self.patience and bad_epochs >= self.patience:
                print(
                    f"  Early stopping: {self.patience} épocas sin mejorar val_{self.monitor}"
                )
                break

        with open(os.path.join(self.out_dir, "best.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "monitor": f"val_{self.monitor}",
                    "best": self.best,
                    "best_epoch": self.best_epoch,
                },
                fh,
                indent=2,
            )
        return self.history

    @torch.no_grad()
    def evaluate_best(self, loader, split_name: str = "test") -> dict[str, float]:
        """Loads best.pth and evaluates on `loader` (e.g. test). Saves <split>_metrics.json."""
        if os.path.isfile(self.best_path):
            ck = torch.load(
                self.best_path, map_location=self.device, weights_only=False
            )
            self.model.load_state_dict(ck["model_state"])
            print(f"[Eval] {split_name} con best.pth (época {ck['epoch']})")
        res = self.run_epoch(loader, False, f"{split_name}")
        res["best_epoch"] = self.best_epoch
        with open(
            os.path.join(self.out_dir, f"{split_name}_metrics.json"),
            "w",
            encoding="utf-8",
        ) as fh:
            json.dump(res, fh, indent=2)
        print(
            f"  {split_name}: "
            + "  ".join(f"{m}={res[m]:.4f}" for m in self.metric_order if m in res)
        )
        if self.log_mlflow:
            import mlflow

            if mlflow.active_run() is not None:
                mlflow.log_metrics(
                    {
                        f"{split_name}_{k}": float(v)
                        for k, v in res.items()
                        if isinstance(v, (int, float)) and math.isfinite(v)
                    }
                )
        return res


# MLflow (opcional)


class mlflow_run:
    """
    Context manager: opens an MLflow run if mlflow is installed and `uri` is
    not None. otherwise it does nothing (training runs the same way).
    """

    def __init__(self, uri, experiment, run_name, params: dict):
        self.uri, self.experiment, self.run_name, self.params = (
            uri,
            experiment,
            run_name,
            params,
        )
        self.active = False

    def __enter__(self):
        if not self.uri:
            return self
        try:
            import mlflow
        except ImportError:
            print("[MLflow] no instalado: sólo se guardarán history.csv / curves.png")
            return self
        mlflow.set_tracking_uri(self.uri)
        mlflow.set_experiment(self.experiment)
        mlflow.start_run(run_name=self.run_name)
        flat = {
            k: (json.dumps(v) if isinstance(v, (list, dict, tuple)) else v)
            for k, v in self.params.items()
        }
        mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})
        self.active = True
        return self

    def log_artifacts(self, paths):
        if not self.active:
            return
        import mlflow

        for p in paths:
            if p and os.path.isfile(p):
                mlflow.log_artifact(p)

    def __exit__(self, exc_type, exc, tb):
        if self.active:
            import mlflow

            mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
        return False


def config_from_cli(cfg_cls, description: str = ""):
    """Builds a configuration dataclass from command-line arguments."""
    import argparse
    from dataclasses import fields

    defaults = cfg_cls()
    ap = argparse.ArgumentParser(description=description)

    def _opt(s):
        return None if str(s).lower() in ("none", "null", "") else s

    def _bool(s):
        return str(s).lower() in ("1", "true", "yes", "si", "sí")

    for f in fields(cfg_cls):
        val = getattr(defaults, f.name)
        if isinstance(val, dict):
            continue
        if isinstance(val, (list, tuple)):
            elem = type(val[0]) if val else str
            ap.add_argument(f"--{f.name}", nargs="+", type=elem, default=val)
        elif isinstance(val, bool):
            ap.add_argument(f"--{f.name}", type=_bool, default=val)
        elif isinstance(val, (int, float)):
            caster = type(val)
            ap.add_argument(
                f"--{f.name}",
                type=lambda s, c=caster: None if str(s).lower() == "none" else c(s),
                default=val,
            )
        else:
            ap.add_argument(f"--{f.name}", type=_opt, default=val)
    args = vars(ap.parse_args())
    for k in ("patience", "crop_size"):
        if k in args and args[k] is not None:
            args[k] = int(args[k])
    return cfg_cls(**args)

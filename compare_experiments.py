"""
Comparison of approaches on SECOND (same split, seed and hyperparameters):

    A) "pretrain_dfc2020" : DFC2020 pretraining (SAR + RGB) -> SECOND fine-tuning
    B) "solo_second"      : SECOND fine-tuning only (ImageNet encoders)
    (optional) C) "desde_cero": SECOND only, random initialization

Outputs in `out_root`:
    <approach>/                history.csv, curves.png, best.pth, test_metrics.json
    comparison.csv / .md       test metrics table + A - B difference
    comparison_curves.png      overlaid validation (and train) curves
    comparison.json

Usage from a notebook:
    from compare_experiments import run_comparison
    from finetune_pipeline import FinetuneConfig
    base = FinetuneConfig(second_root="../second_dataset", epochs=50)
    res = run_comparison(base, pretrain_ckpt="checkpoints/.../best.pth")

Only summarize runs that already finished:
    from compare_experiments import summarize
    summarize({"pretrain_dfc2020": "checkpoints/comp/pretrain_dfc2020",
               "solo_second": "checkpoints/comp/solo_second"}, "checkpoints/comp")

Terminal:
    python compare_experiments.py --second_root ../second_dataset --pretrain_ckpt "checkpoints/.../best.pth" --epochs 50
"""

import argparse
import copy
import gc
import json
import math
import os
import sys
from collections.abc import Sequence
from datetime import datetime as dt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from utils.engine import load_history_csv

APPROACHES = {
    "pretrain_dfc2020": "dfc2020",
    "solo_second": "imagenet",
    "desde_cero": "random",
}

TEST_COLUMNS = ["OA", "mIoU", "SeK", "Fscd", "BC_F1", "BC_IoU", "LSS_mIoU", "loss"]
CURVES = ["val_SeK", "val_Fscd", "val_mIoU", "val_BC_F1", "val_loss", "train_loss"]


def run_comparison(
    base_cfg,
    pretrain_ckpt: str,
    out_root: str | None = None,
    approaches: Sequence[str] = ("pretrain_dfc2020", "solo_second"),
    skip_existing: bool = True,
) -> dict:
    """Trains each approach with the SAME base configuration and then compares them."""
    import torch

    from finetune_pipeline import run_finetune

    ts = str(dt.now())[:19].replace(":", ".").replace(" ", "_")
    out_root = out_root or f"./checkpoints/comparacion_{ts}"
    os.makedirs(out_root, exist_ok=True)

    dirs = {}
    for name in approaches:
        cfg = copy.deepcopy(base_cfg)
        cfg.init = APPROACHES[name]
        cfg.pretrain_ckpt = pretrain_ckpt if cfg.init == "dfc2020" else None
        cfg.output_dir = os.path.join(out_root, name)
        cfg.run_name = f"{os.path.basename(os.path.normpath(out_root))}/{name}"
        dirs[name] = cfg.output_dir
        if skip_existing and os.path.isfile(
            os.path.join(cfg.output_dir, "test_metrics.json")
        ):
            print(f"[Comparación] {name}: ya existe, se omite el entrenamiento")
            continue
        print(f"\n######## [Comparación] Enfoque: {name} (init={cfg.init}) ########")
        out = run_finetune(cfg)
        del out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summarize(dirs, out_root)


def _epoch_to_reach(history, key, target):
    for r in history:
        if r.get(key, -np.inf) >= target:
            return int(r["epoch"])
    return None


def summarize(run_dirs: dict[str, str], out_dir: str, monitor: str = "SeK") -> dict:
    """Comparison table + curves built from each approach's folder."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    os.makedirs(out_dir, exist_ok=True)
    rows, histories = {}, {}
    for name, d in run_dirs.items():
        hist_path = os.path.join(d, "history.csv")
        test_path = os.path.join(d, "test_metrics.json")
        if not os.path.isfile(hist_path):
            print(f"[aviso] {name}: no se encontró {hist_path}")
            continue
        h = load_history_csv(hist_path)
        histories[name] = h
        test = {}
        if os.path.isfile(test_path):
            with open(test_path, encoding="utf-8") as fh:
                test = json.load(fh)
        vals = [r.get(f"val_{monitor}", np.nan) for r in h]
        b = int(np.nanargmax(vals))
        rows[name] = {
            "best_epoch": int(h[b]["epoch"]),
            f"best_val_{monitor}": float(vals[b]),
            "epochs_run": len(h),
            **{f"test_{c}": float(test[c]) for c in TEST_COLUMNS if c in test},
        }

    # convergencia: época en que cada enfoque alcanza el 95% del mejor val de B
    if "solo_second" in histories:
        target = 0.95 * rows["solo_second"][f"best_val_{monitor}"]
        for name, h in histories.items():
            rows[name][f"epoch_95pct_baseline_val_{monitor}"] = _epoch_to_reach(
                h, f"val_{monitor}", target
            )

    names = list(rows)
    cols = []
    for r in rows.values():
        for k in r:
            if k not in cols:
                cols.append(k)

    # diferencia A - B
    diff = None
    if "pretrain_dfc2020" in rows and "solo_second" in rows:
        a, b = rows["pretrain_dfc2020"], rows["solo_second"]
        diff = {
            k: a[k] - b[k]
            for k in cols
            if k.startswith(("test_", "best_val_"))
            and isinstance(a.get(k), float)
            and isinstance(b.get(k), float)
        }

    # CSV
    with open(os.path.join(out_dir, "comparison.csv"), "w", encoding="utf-8") as fh:
        fh.write("enfoque," + ",".join(cols) + "\n")
        fh.writelines(
            n + "," + ",".join(str(rows[n].get(c, "")) for c in cols) + "\n"
            for n in names
        )
        if diff:
            fh.write("A-B," + ",".join(str(diff.get(c, "")) for c in cols) + "\n")

    # Markdown
    def fmt(v):
        if v is None or v == "":
            return "-"
        if isinstance(v, float):
            return "nan" if math.isnan(v) else f"{v:.4f}"
        return str(v)

    md = ["| enfoque | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for n in names:
        md.append(f"| {n} | " + " | ".join(fmt(rows[n].get(c)) for c in cols) + " |")
    if diff:
        md.append(
            "| **A - B** | "
            + " | ".join((f"{diff[c]:+.4f}" if c in diff else "-") for c in cols)
            + " |"
        )
    with open(os.path.join(out_dir, "comparison.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n" + "\n".join(md) + "\n")

    # Curvas superpuestas
    keys = [k for k in CURVES if any(k in h[0] for h in histories.values())]
    if keys:
        n = len(keys)
        c = min(3, n)
        r = math.ceil(n / c)
        fig = Figure(figsize=(5.5 * c, 3.8 * r))
        FigureCanvasAgg(fig)
        for i, k in enumerate(keys):
            ax = fig.add_subplot(r, c, i + 1)
            for name, h in histories.items():
                if k in h[0]:
                    ax.plot(
                        [x["epoch"] for x in h],
                        [x[k] for x in h],
                        "-o",
                        ms=3,
                        label=name,
                    )
            ax.set_title(k)
            ax.set_xlabel("época")
            ax.xaxis.get_major_locator().set_params(integer=True)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("Pretrain DFC2020 + fine-tune vs. sólo fine-tune (SECOND)")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(os.path.join(out_dir, "comparison_curves.png"), dpi=110)

    result = {"runs": rows, "diff_A_minus_B": diff, "dirs": run_dirs}
    with open(os.path.join(out_dir, "comparison.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


if __name__ == "__main__":
    from finetune_pipeline import FinetuneConfig

    ap = argparse.ArgumentParser(description="Compara pretrain DFC2020 vs sólo SECOND")
    ap.add_argument("--second_root", required=True)
    ap.add_argument("--pretrain_ckpt", required=True)
    ap.add_argument("--out_root", default=None)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--freeze_epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--crop_size", type=int, default=256)
    ap.add_argument("--train_eval_subset", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument(
        "--approaches", nargs="+", default=["pretrain_dfc2020", "solo_second"]
    )
    a = ap.parse_args()
    base = FinetuneConfig(
        second_root=a.second_root,
        epochs=a.epochs,
        freeze_epochs=a.freeze_epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        crop_size=a.crop_size,
        train_eval_subset=a.train_eval_subset,
        num_workers=a.num_workers,
    )
    run_comparison(base, a.pretrain_ckpt, a.out_root, a.approaches)

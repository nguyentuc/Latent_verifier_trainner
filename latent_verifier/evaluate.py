"""Step 5: evaluate a trained latent verifier on the held-out traces.

    python -m latent_verifier.evaluate --data work/dataset.npz --verifier work/verifier_mlp.pt

Reports regression metrics against the PRM scores (MSE, RMSE, MAE, R^2, Pearson, Spearman) and
binary metrics after thresholding both predictions and PRM scores at 0.5.
"""
import argparse
import json

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from .data import load_dataset, split_by_trace
from .models import load_verifier


@torch.no_grad()
def predict(model, hidden: np.ndarray, batch_size: int = 4096, device="cpu") -> np.ndarray:
    model = model.to(device).eval()
    out = [model(torch.from_numpy(hidden[i:i + batch_size]).float().to(device)).cpu()
           for i in range(0, len(hidden), batch_size)]
    return torch.cat(out).numpy()


def metrics(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> dict:
    err = pred - target
    mse = float(np.mean(err ** 2))
    var = float(np.var(target))
    p, t = pred >= threshold, target >= threshold
    tp, fp, fn = int(np.sum(p & t)), int(np.sum(p & ~t)), int(np.sum(~p & t))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": int(len(target)),
        "mse": mse, "rmse": mse ** 0.5, "mae": float(np.mean(np.abs(err))),
        "r2": 1 - mse / var if var > 0 else float("nan"),
        "pearson": float(pearsonr(pred, target)[0]),
        "spearman": float(spearmanr(pred, target)[0]),
        "accuracy@0.5": float(np.mean(p == t)), "precision@0.5": prec, "recall@0.5": rec,
        "f1@0.5": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
    }


def format_metrics(m: dict) -> str:
    keys = ["n", "mse", "rmse", "mae", "r2", "pearson", "spearman", "accuracy@0.5", "f1@0.5"]
    return "  ".join(f"{k}={m[k]}" if k == "n" else f"{k}={m[k]:.4f}" for k in keys)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--verifier", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--json", default=None, help="also write metrics to this file")
    a = ap.parse_args(argv)

    d = load_dataset(a.data)
    _, _, te = split_by_trace(d["trace_id"], a.val_frac, a.test_frac, a.split_seed)
    model = load_verifier(a.verifier)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = metrics(predict(model, d["hidden"][te], device=device), d["score"][te])
    print("test  " + format_metrics(m))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(m, f, indent=2)


if __name__ == "__main__":
    main()

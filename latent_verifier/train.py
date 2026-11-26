"""Step 4: train a latent verifier on labelled boundary states.

    python -m latent_verifier.train --data work/dataset.npz --arch mlp --out work/verifier_mlp.pt

Regresses the PRM score of the next step from the current hidden state (MSE loss, Adam). The
checkpoint with the lowest validation loss is kept and evaluated on the held-out test traces.
Defaults: hidden width 256, 100 epochs, batch 64, lr 1e-4, weight decay 1e-5, and an 80/10/10
split by trace.
"""
import argparse
import copy
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .data import load_dataset, split_by_trace
from .evaluate import format_metrics, metrics, predict
from .models import build, save_verifier


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_verifier(model, h_tr, y_tr, h_va, y_va, epochs=100, batch_size=64, lr=1e-4,
                   weight_decay=1e-5, device="cpu", log_every=10):
    """Train with MSE; return the model restored to its best-validation-loss weights."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(h_tr).float(), torch.from_numpy(y_tr).float()),
                        batch_size=batch_size, shuffle=True)
    hv = torch.from_numpy(h_va).float().to(device)
    yv = torch.from_numpy(y_va).float().to(device)
    best, best_state, history = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for h, y in loader:
            h, y = h.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(h), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(hv), yv).item()
        history.append((total / len(loader.dataset), val))
        if val < best:
            best, best_state = val, copy.deepcopy(model.state_dict())
        if log_every and (epoch % log_every == 0 or epoch == 1):
            print(f"  epoch {epoch:4d}  train {history[-1][0]:.4f}  val {val:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model.eval(), history


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="output of latent_verifier.label")
    ap.add_argument("--arch", choices=["mlp", "logistic"], default="mlp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--seed", type=int, default=2025)
    a = ap.parse_args(argv)

    set_seed(a.seed)
    d = load_dataset(a.data)
    h, y = d["hidden"].astype(np.float32), d["score"].astype(np.float32)
    tr, va, te = split_by_trace(d["trace_id"], a.val_frac, a.test_frac, a.split_seed)
    n_tr = len(np.unique(d["trace_id"][tr]))
    print(f"{len(y)} states, d={h.shape[1]}; split by trace: train {tr.sum()} states "
          f"({n_tr} traces), val {va.sum()}, test {te.sum()}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(a.arch, h.shape[1], a.hidden_dim)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Training {a.arch} verifier ({n_params:,} parameters) on {device}")
    model, _ = train_verifier(model, h[tr], y[tr], h[va], y[va], a.epochs, a.batch_size, a.lr,
                              a.weight_decay, device)

    m = metrics(predict(model, h[te], device=device), y[te])
    print("test  " + format_metrics(m))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_verifier(a.out, model.cpu(), a.arch, h.shape[1], a.hidden_dim,
                  extra={"test_metrics": {k: float(v) for k, v in m.items()},
                         "split": {"val_frac": a.val_frac, "test_frac": a.test_frac,
                                   "seed": a.split_seed}})
    print(f"Saved verifier to {a.out}")


if __name__ == "__main__":
    main()

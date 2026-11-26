"""CPU demo of training and evaluating a latent verifier, with no model download.

It builds synthetic "hidden states" whose step-quality score depends nonlinearly on the state,
writes them in the same format as latent_verifier.label, then trains a linear and an MLP verifier
with the same code used on real data. Runs in under a minute on a laptop CPU.

    python examples/synthetic_demo.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_verifier import (build, load_dataset, load_verifier, save_verifier,  # noqa: E402
                             split_by_trace)
from latent_verifier.evaluate import metrics, predict  # noqa: E402
from latent_verifier.train import train_verifier  # noqa: E402


def make_dataset(path, n_traces=400, steps=12, d=64, seed=0):
    rng = np.random.default_rng(seed)
    w1, w2 = rng.normal(size=d) / np.sqrt(d), rng.normal(size=d) / np.sqrt(d)
    h = rng.normal(size=(n_traces * steps, d)).astype(np.float32)
    # Quality is high when the state lies near either of two directions (an XOR-like pattern
    # that a single linear read-out cannot fit), plus noise.
    a, b = h @ w1, h @ w2
    logit = 2.5 * (np.abs(a) - np.abs(b)) + 0.3 * rng.normal(size=len(h))
    score = (1 / (1 + np.exp(-logit))).astype(np.float32)
    trace_id = np.repeat(np.arange(n_traces), steps)
    np.savez(path, hidden=h, score=score, trace_id=trace_id,
             step_idx=np.tile(np.arange(steps), n_traces),
             final_correct=np.repeat(rng.random(n_traces) > 0.5, steps))


def main():
    torch.manual_seed(2025)
    tmp = tempfile.mkdtemp()
    data_path = os.path.join(tmp, "synthetic_dataset.npz")
    make_dataset(data_path)
    d = load_dataset(data_path)
    tr, va, te = split_by_trace(d["trace_id"])
    print(f"{len(d['score'])} synthetic states, d={d['hidden'].shape[1]}; "
          f"train/val/test states: {tr.sum()}/{va.sum()}/{te.sum()}")
    for arch in ["logistic", "mlp"]:
        model = build(arch, d["hidden"].shape[1], hidden_dim=256)
        model, _ = train_verifier(model, d["hidden"][tr], d["score"][tr], d["hidden"][va],
                                  d["score"][va], epochs=30, lr=1e-3, log_every=0)
        path = os.path.join(tmp, f"verifier_{arch}.pt")
        save_verifier(path, model, arch, d["hidden"].shape[1], 256)
        m = metrics(predict(load_verifier(path), d["hidden"][te]), d["score"][te])
        print(f"{arch:9s} test  mse={m['mse']:.4f}  pearson={m['pearson']:.3f}  "
              f"accuracy@0.5={m['accuracy@0.5']:.3f}")


if __name__ == "__main__":
    main()

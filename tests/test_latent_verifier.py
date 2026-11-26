import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_verifier import (MLPVerifier, boundary_positions, build, load_verifier,  # noqa: E402
                             save_verifier, split_by_trace, split_steps)
from latent_verifier.evaluate import metrics, predict  # noqa: E402
from latent_verifier.label import align_targets, prm_input  # noqa: E402
from latent_verifier.train import train_verifier  # noqa: E402


def test_mlp_parameter_count():
    # Default MLP for R1-Distill-Qwen-1.5B (d = 1536).
    assert sum(p.numel() for p in MLPVerifier(1536).parameters()) == 426_497


def test_boundary_positions_and_step_split():
    tokens = ["<bos>", "Let", "ĠxĊĊ", "So", ".ĊĊ", "Done"]
    assert boundary_positions(tokens) == [2, 4]
    assert split_steps("a\n\nb\n\n\n\nc") == ["a", "b", "c"]


def test_align_targets_uses_next_step_score():
    steps = ["s0", "s1", "s2"]
    assert align_targets(2, steps, [0.1, 0.2, 0.3]) == [0.2, 0.3]
    assert align_targets(3, steps, [0.1, 0.2, 0.3]) is None      # boundary/step mismatch
    assert align_targets(2, steps, [0.1, 0.2]) is None           # missing PRM score


def test_prm_input_has_one_marker_per_step():
    text = prm_input("Q", ["s0", "s1", "s2"])
    assert text.count("ки") == 3 and text.startswith("Q  s0")


def test_split_by_trace_has_no_leakage():
    tid = np.repeat(np.arange(100), 5)
    tr, va, te = split_by_trace(tid)
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    assert (tr | va | te).all()
    assert set(tid[tr]).isdisjoint(tid[te])
    assert len(set(tid[te])) == 10 and len(set(tid[va])) == 10


def test_training_learns_and_checkpoint_roundtrips(tmp_path):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    h = rng.normal(size=(600, 16)).astype(np.float32)
    y = (1 / (1 + np.exp(-(h @ rng.normal(size=16))))).astype(np.float32)
    model, hist = train_verifier(build("mlp", 16, 32), h[:400], y[:400], h[400:500], y[400:500],
                                 epochs=40, lr=1e-2, log_every=0)
    assert min(v for _, v in hist) < hist[0][1]
    path = tmp_path / "v.pt"
    save_verifier(str(path), model, "mlp", 16, 32, extra={"note": "test"})
    m = metrics(predict(load_verifier(str(path)), h[500:]), y[500:])
    assert m["pearson"] > 0.8

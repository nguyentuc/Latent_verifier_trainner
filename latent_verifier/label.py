"""Step 3: label each boundary hidden state with a process-reward-model (PRM) score.

    python -m latent_verifier.label --traces work/traces.jsonl --hidden work/hidden.npz \
        --out work/dataset.npz

The hidden state at boundary i (the blank line after step i) is paired with the PRM's score for
the *next* step, i + 1. The latent verifier therefore learns to predict, before a step is written,
how good that step will be, so candidate states can be compared without decoding them.

Step scores come from Math-Shepherd (peiyi9979/math-shepherd-mistral-7b-prm): the probability of
the "+" token at each "ки" step marker. The PRM is used only here, offline.

Output (.npz, loadable with allow_pickle=False):
    hidden        (M, d)  hidden states that could be aligned with PRM scores
    score         (M,)    PRM score of the next step, in [0, 1]
    trace_id      (M,)    trace each row belongs to (use it to split by trace, not by row)
    step_idx      (M,)    boundary index within the trace
    final_correct (M,)    whether the trace's final answer was correct
"""
import argparse
import os
from typing import List, Optional

import numpy as np
import torch

from .common import read_jsonl, split_steps

STEP_TAG = "ки"


def prm_input(question: str, steps: List[str]) -> str:
    """Build the PRM input.

    Each step is followed by its own " ки" paragraph:
        "<question>  <step 0>\\n\\n ки\\n\\n<step 1>\\n\\n ки ... <step n-1> ки"
    so there is one marker per step.
    """
    parts = []
    for i, s in enumerate(steps):
        parts.append(s.strip())
        if i < len(steps) - 1:
            parts.append(" " + STEP_TAG)
    return f"{question}  " + "\n\n".join(parts) + " " + STEP_TAG


def align_targets(n_hidden: int, steps: List[str], scores: List[float]) -> Optional[List[float]]:
    """Targets for hidden states h[0..n_hidden-1]: target[i] = score of step i + 1.

    Returns None when the trace cannot be aligned. Alignment requires one more text step than
    boundary states (the text after the last blank line has no boundary of its own) and one PRM
    score per step.
    """
    if n_hidden == 0 or len(steps) - 1 != n_hidden or len(scores) != len(steps):
        return None
    return [scores[i + 1] for i in range(n_hidden)]


class MathShepherd:
    def __init__(self, name="peiyi9979/math-shepherd-mistral-7b-prm", cache_dir=None, device=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, cache_dir=cache_dir, torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True).to(self.device).eval()
        self.candidates = self.tok.encode("+ -")[1:]          # ids of "+" and "-"
        self.tag_id = self.tok.encode(STEP_TAG)[-1]

    @torch.no_grad()
    def step_scores(self, question: str, steps: List[str]) -> List[float]:
        ids = torch.tensor([self.tok.encode(prm_input(question, steps))], device=self.device)
        logits = self.model(ids).logits[:, :, self.candidates].float()
        p_good = logits.softmax(dim=-1)[:, :, 0]
        return p_good[ids == self.tag_id].cpu().tolist()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--hidden", required=True, help="output of latent_verifier.extract")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prm", default="peiyi9979/math-shepherd-mistral-7b-prm")
    ap.add_argument("--cache-dir", default=None)
    a = ap.parse_args(argv)

    traces = {t["id"]: t for t in read_jsonl(a.traces)}
    hz = np.load(a.hidden, allow_pickle=False)
    hidden, trace_id = hz["hidden"], hz["trace_id"]
    prm = MathShepherd(a.prm, cache_dir=a.cache_dir)

    keep, targets, finals = [], [], []
    skipped = 0
    ids = np.unique(trace_id)
    for k, t_id in enumerate(ids):
        rows = np.flatnonzero(trace_id == t_id)
        t = traces[int(t_id)]
        # Step text is the question followed by the completion.
        steps = split_steps(t["question"] + t["completion"])
        if len(steps) - 1 != len(rows):
            skipped += 1
            continue
        tgt = align_targets(len(rows), steps, prm.step_scores(t["question"], steps))
        if tgt is None:
            skipped += 1
            continue
        keep.extend(rows.tolist())
        targets.extend(tgt)
        finals.extend([bool(t["correct"])] * len(rows))
        if (k + 1) % 10 == 0 or k + 1 == len(ids):
            print(f"  {k + 1}/{len(ids)} traces scored", flush=True)

    keep = np.array(keep, dtype=np.int64)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, hidden=hidden[keep], score=np.array(targets, dtype=np.float32),
             trace_id=trace_id[keep], step_idx=hz["step_idx"][keep],
             final_correct=np.array(finals, dtype=bool))
    s = np.array(targets)
    print(f"Wrote {len(keep)} labelled states from {len(ids) - skipped} traces to {a.out} "
          f"({skipped} traces skipped: step/boundary mismatch)")
    print(f"Score mean {s.mean():.3f}, std {s.std():.3f}, share > 0.5: {(s > 0.5).mean():.1%}")


if __name__ == "__main__":
    main()

"""Step 2: extract the model's hidden states at reasoning-step boundaries.

    python -m latent_verifier.extract --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
        --traces work/traces.jsonl --layer 20 --out work/hidden.npz

For each trace (prompt + completion), runs one forward pass of the frozen model and keeps the
residual-stream output of decoder layer `--layer` (0-indexed) at every token that ends with a blank
line ("\\n\\n"). These step boundaries are the points at which the verifier is applied.

Output (.npz, loadable with allow_pickle=False):
    hidden    (N, d)  hidden states
    trace_id  (N,)    id of the trace each row comes from
    step_idx  (N,)    0-based boundary index within the trace
"""
import argparse
import os

import numpy as np
import torch

from .common import boundary_positions, read_jsonl


def decoder_layers(model):
    for path in ("model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for name in path.split("."):
                obj = getattr(obj, name)
            return obj
        except AttributeError:
            continue
    raise ValueError("Could not find the decoder layers of this model")


@torch.no_grad()
def boundary_hidden_states(model, tok, text, layer, device):
    """Return (positions, hidden[len(positions), d]) for one text."""
    enc = tok(text, return_tensors="pt")  # adds BOS, as during generation
    tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])
    pos = boundary_positions(tokens)
    if not pos:
        return pos, None
    captured = {}

    def hook(_module, _inputs, output):
        captured["h"] = output[0] if isinstance(output, tuple) else output

    handle = decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        model(**enc.to(device))
    finally:
        handle.remove()
    h = captured["h"][0, pos].float().cpu().numpy()
    return pos, h


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--traces", required=True, help="output of latent_verifier.generate")
    ap.add_argument("--layer", type=int, default=20, help="decoder layer (0-indexed); 20 works well for R1-Distill-Qwen-1.5B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["float32", "float16"], default="float32", help="storage dtype")
    ap.add_argument("--cache-dir", default=None)
    a = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, cache_dir=a.cache_dir,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True).to(device).eval()

    traces = read_jsonl(a.traces)
    hs, tid, sid = [], [], []
    for k, t in enumerate(traces):
        pos, h = boundary_hidden_states(model, tok, t["prompt"] + t["completion"], a.layer, device)
        if h is None:
            continue
        hs.append(h.astype(a.dtype))
        tid.extend([t["id"]] * len(pos))
        sid.extend(range(len(pos)))
        if (k + 1) % 10 == 0 or k + 1 == len(traces):
            print(f"  {k + 1}/{len(traces)} traces, {len(tid)} boundary states", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, hidden=np.concatenate(hs), trace_id=np.array(tid, dtype=np.int64),
             step_idx=np.array(sid, dtype=np.int64), layer=np.int64(a.layer))
    print(f"Wrote {len(tid)} hidden states (d={hs[0].shape[1]}) from {len(hs)} traces to {a.out}")


if __name__ == "__main__":
    main()

"""Step 1: generate reasoning traces with the target model and grade final answers.

    python -m latent_verifier.generate --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
        --data data/gsm8k_train.jsonl --question-field question --answer-field answer \
        --out work/traces.jsonl --limit 500

Writes one JSON line per problem: id, question, gold, prompt, completion, correct.
Decoding is greedy. vLLM is used if installed (much faster); otherwise Hugging Face generate().
"""
import argparse
import os

from .common import PROMPT, read_jsonl, write_jsonl


def gold_text(answer: str) -> str:
    """GSM8K golds end with '#### <number>'; MATH golds are full solutions with \\boxed{}."""
    return answer.split("####")[-1].strip() if "####" in answer else answer


def is_correct(completion: str, gold: str) -> bool:
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    cfg = (ExprExtractionConfig(), LatexExtractionConfig())
    try:
        return bool(verify(parse(f"${gold}$", extraction_config=cfg),
                           parse(completion, extraction_config=cfg)))
    except Exception:  # unparseable answers count as incorrect
        return False


def generate_vllm(model, prompts, max_new_tokens, download_dir):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, download_dir=download_dir)
    params = SamplingParams(temperature=0, max_tokens=max_new_tokens, skip_special_tokens=False)
    return [o.outputs[0].text for o in llm.generate(prompts, params)]


def generate_hf(model, prompts, max_new_tokens, cache_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model, cache_dir=cache_dir)
    lm = AutoModelForCausalLM.from_pretrained(
        model, cache_dir=cache_dir,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True).to(device).eval()
    outs = []
    for i, p in enumerate(prompts):
        ids = tok(p, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = lm.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
        outs.append(text.removesuffix(tok.eos_token or ""))  # match vLLM, which omits EOS
        print(f"  generated {i + 1}/{len(prompts)}", flush=True)
    return outs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face id of the reasoning model")
    ap.add_argument("--data", required=True, help="JSONL file with one problem per line")
    ap.add_argument("--question-field", default="question", help="'question' for GSM8K, 'problem' for MATH")
    ap.add_argument("--answer-field", default="answer", help="'answer' for GSM8K, 'solution' for MATH")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N problems")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--engine", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--cache-dir", default=None, help="Hugging Face download directory")
    a = ap.parse_args(argv)

    rows = read_jsonl(a.data)[: a.limit]
    prompts = [PROMPT.format(q=r[a.question_field]) for r in rows]
    engine = a.engine
    if engine == "auto":
        try:
            import vllm  # noqa: F401
            engine = "vllm"
        except ImportError:
            engine = "hf"
    print(f"Generating {len(prompts)} traces with {a.model} ({engine})")
    gen = generate_vllm if engine == "vllm" else generate_hf
    completions = gen(a.model, prompts, a.max_new_tokens, a.cache_dir)

    out = []
    for i, (r, p, c) in enumerate(zip(rows, prompts, completions)):
        g = gold_text(r[a.answer_field])
        out.append({"id": i, "question": r[a.question_field], "gold": g,
                    "prompt": p, "completion": c, "correct": is_correct(c, g)})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_jsonl(a.out, out)
    n_ok = sum(r["correct"] for r in out)
    print(f"Wrote {len(out)} traces to {a.out} ({n_ok} correct, {len(out) - n_ok} incorrect)")


if __name__ == "__main__":
    main()

# Latent verifier trainer

A latent verifier is a small network that reads a reasoning model's hidden state at the end of a
reasoning step and predicts how good the *next* step will be. Because it works on hidden states, it
can score a reasoning trajectory, or compare candidate edits to a hidden state, without decoding
text or calling a reward model.

This repository trains and evaluates such verifiers for math reasoning. The language model is never
updated. The pipeline has five steps, and each one is a command:

| Step | Command | What it does | Hardware |
|---|---|---|---|
| 1 | `latent_verifier.generate` | Generate reasoning traces with the target model and grade the final answers | GPU |
| 2 | `latent_verifier.extract` | Record the hidden state at every step boundary (`\n\n`) at one layer | GPU |
| 3 | `latent_verifier.label` | Score every step with the Math-Shepherd process reward model, then pair each boundary state with the score of the step that follows it | GPU |
| 4 | `latent_verifier.train` | Train a verifier (two-hidden-layer MLP, or a linear baseline) by regression on those scores | CPU or GPU |
| 5 | `latent_verifier.evaluate` | Measure how well the verifier agrees with the reward model on held-out traces | CPU or GPU |

The default MLP verifier for DeepSeek-R1-Distill-Qwen-1.5B (hidden size 1536) has 426,497
parameters, less than 0.03% of the model it reads.

## Installation

```bash
git clone https://github.com/nguyentuc/Latent_verifier_trainner.git
cd Latent_verifier_trainner
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[test]"
pip install vllm    # optional: much faster generation in step 1
```

## Try it on CPU (no model download)

```bash
python -m pytest -q tests
python examples/synthetic_demo.py
```

The demo builds synthetic "hidden states" whose quality score depends nonlinearly on the state. It
then trains a linear verifier and an MLP verifier with the same code used on real data, and finishes
in about 10 seconds. The linear verifier cannot fit the pattern; the MLP can:

```
logistic  test  mse=0.0972  pearson=-0.074  accuracy@0.5=0.521
mlp       test  mse=0.0049  pearson=0.974  accuracy@0.5=0.927
```

On machines with many CPU cores, set `OMP_NUM_THREADS=8` (or similar). PyTorch's default thread
count can make small CPU jobs slow.

## Run the full pipeline

`scripts/run_gsm8k.sh` runs all five steps on GSM8K with DeepSeek-R1-Distill-Qwen-1.5B, reading
hidden states at layer 20:

```bash
bash scripts/run_gsm8k.sh 500      # number of GSM8K training problems (7,473 in total)
```

To run the steps one at a time, or to use another model or dataset, call the commands below. Every
command accepts `-h`.

```bash
python -m latent_verifier.generate --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
    --data data/gsm8k_train.jsonl --question-field question --answer-field answer \
    --limit 500 --out work/traces.jsonl
python -m latent_verifier.extract --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
    --traces work/traces.jsonl --layer 20 --out work/hidden.npz
python -m latent_verifier.label --traces work/traces.jsonl --hidden work/hidden.npz \
    --out work/dataset.npz
python -m latent_verifier.train --data work/dataset.npz --arch mlp --out work/verifier_mlp.pt
python -m latent_verifier.evaluate --data work/dataset.npz --verifier work/verifier_mlp.pt
```

For MATH, pass `--question-field problem --answer-field solution`. Final answers are graded with
[Math-Verify](https://github.com/huggingface/Math-Verify).

### Hardware and time

- **Steps 1–3** load the reasoning model and then the 7B Math-Shepherd reward model, one at a time, in
  bfloat16 on a GPU. A single 40 GB GPU should be enough for the 1.5B model. That is an estimate; it
  has not been benchmarked.
- **Step 1** generates up to 8,192 tokens per problem, so it takes most of the run time. vLLM is much
  faster than the Hugging Face fallback.
- **Steps 4–5** are light: the MLP is trained on cached vectors. On a GPU, each epoch over the full
  GSM8K training set takes a few seconds.

## Using a trained verifier

```python
from latent_verifier import load_verifier
from latent_verifier.evaluate import predict

verifier = load_verifier("work/verifier_mlp.pt")
quality = predict(verifier, hidden_states)   # hidden_states: (n, d) float array -> (n,) scores in [0, 1]
```

## Data formats

All intermediate files are `.npz` archives that load with `numpy.load(..., allow_pickle=False)`. No
pickled objects are involved.

| File | Contents |
|---|---|
| `traces.jsonl` | one line per problem: `id`, `question`, `gold`, `prompt`, `completion`, `correct` |
| `hidden.npz` | `hidden` (N, d), `trace_id` (N), `step_idx` (N), `layer` |
| `dataset.npz` | `hidden` (M, d), `score` (M), `trace_id` (M), `step_idx` (M), `final_correct` (M) |
| `verifier_*.pt` | `state_dict`, `arch`, `input_dim`, `hidden_dim`, test metrics; loads with `torch.load(..., weights_only=True)` |

## How it works

- **Step boundaries.** A step ends at a token that ends with a blank line (`\n\n`, written `ĊĊ` by
  the Qwen tokenizer). The hidden state is the residual-stream output of decoder layer `--layer`
  (0-indexed) at that token.
- **Targets.** The hidden state at boundary *i* is paired with the reward model's score for step
  *i + 1*. A trace is skipped if its number of text steps is not one more than its number of
  boundaries.
- **Reward-model input.** The step text is the question followed by the completion. Each step is
  followed by its own ` ки` marker paragraph, and the score of a step is the reward model's
  probability of `+` at that marker (see `latent_verifier/label.py`).
- **Splits.** Data are split by trace, so no trace contributes to both training and test. The
  default is 80/10/10 with seed 42.
- **Checkpointing.** Training keeps the weights with the lowest validation loss.

## Running on Jetstream2

The pipeline runs on a [Jetstream2](https://jetstream-cloud.org/) GPU instance. Create one in
[Exosphere](https://jetstream2.exosphere.app/) from a featured Ubuntu image, which includes NVIDIA
drivers. A `g3.xl` (A100 40 GB) is a reasonable starting point for the 1.5B model. Install the
package as shown above, and shelve the instance when you are not using it.

## Models and data

The reasoning model ([DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)),
the reward model ([Math-Shepherd](https://huggingface.co/peiyi9979/math-shepherd-mistral-7b-prm)) and
GSM8K are downloaded from their original sources and are not redistributed here. Their own terms of
use apply.

## License

MIT. See [LICENSE](LICENSE).

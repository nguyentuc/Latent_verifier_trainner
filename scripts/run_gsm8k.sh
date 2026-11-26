#!/usr/bin/env bash
# Full pipeline on GSM8K with DeepSeek-R1-Distill-Qwen-1.5B (needs a GPU).
# Usage: bash scripts/run_gsm8k.sh [N_PROBLEMS]     (default 500; GSM8K train has 7,473)
set -euo pipefail
cd "$(dirname "$0")/.."

N=${1:-500}
MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
LAYER=20
W=work/gsm8k_r1-1.5b
mkdir -p "$W" data

if [ ! -f data/gsm8k_train.jsonl ]; then
  curl -L -o data/gsm8k_train.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl
fi

python -m latent_verifier.generate --model "$MODEL" --data data/gsm8k_train.jsonl \
    --question-field question --answer-field answer --limit "$N" --out "$W/traces.jsonl"
python -m latent_verifier.extract --model "$MODEL" --traces "$W/traces.jsonl" --layer "$LAYER" \
    --out "$W/hidden.npz"
python -m latent_verifier.label --traces "$W/traces.jsonl" --hidden "$W/hidden.npz" \
    --out "$W/dataset.npz"
python -m latent_verifier.train --data "$W/dataset.npz" --arch logistic --out "$W/verifier_logistic.pt"
python -m latent_verifier.train --data "$W/dataset.npz" --arch mlp --out "$W/verifier_mlp.pt"
python -m latent_verifier.evaluate --data "$W/dataset.npz" --verifier "$W/verifier_mlp.pt" \
    --json "$W/metrics_mlp.json"

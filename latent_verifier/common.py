"""Shared helpers: prompt template, reasoning-step boundaries, JSONL I/O."""
import json
from typing import Iterable, List

# Prompt used to generate reasoning traces.
PROMPT = ("Please reason step by step, and put your final answer within \\boxed{{}}.\n"
          "User: {q}\nAssistant: <think>")

# Byte-level BPE tokenizers (Qwen / DeepSeek-R1-Distill) render "\n\n" as "ĊĊ".
# A token that *ends* with "ĊĊ" closes a reasoning step; its hidden state is a decision point.
BOUNDARY_SUFFIX = "ĊĊ"


def boundary_positions(tokens: List[str]) -> List[int]:
    """Indices of tokens that end with a blank line ("\\n\\n"), i.e. reasoning-step boundaries."""
    return [i for i, t in enumerate(tokens) if isinstance(t, str) and t.endswith(BOUNDARY_SUFFIX)]


def split_steps(text: str) -> List[str]:
    """Split a reasoning trace into steps at blank lines, dropping empty pieces."""
    return [s.strip() for s in text.split("\n\n") if s.strip()]


def read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

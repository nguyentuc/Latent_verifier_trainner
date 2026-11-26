"""Latent verifiers for reasoning: extract boundary hidden states, label them with a process
reward model, train a small verifier, and evaluate it.

Pipeline steps are separate modules run with `python -m latent_verifier.<step>`:
generate, extract, label, train, evaluate.
"""
from .common import PROMPT, boundary_positions, split_steps
from .data import load_dataset, split_by_trace
from .models import LogisticVerifier, MLPVerifier, build, load_verifier, save_verifier

__version__ = "0.1.0"

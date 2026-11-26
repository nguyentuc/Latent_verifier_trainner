"""Latent verifiers: small networks that map a hidden state to a predicted step quality in [0, 1]."""
import torch
import torch.nn as nn


class LogisticVerifier(nn.Module):
    """Linear baseline: sigmoid(w . h + b)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 1), nn.Sigmoid())

    def forward(self, h):
        return self.net(h).squeeze(-1)


class MLPVerifier(nn.Module):
    """Two-hidden-layer MLP verifier (d -> 256 -> 128 -> 1).

    For R1-Distill-Qwen-1.5B (d = 1536) this has 426,497 parameters.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1), nn.Sigmoid(),
        )

    def forward(self, h):
        return self.net(h).squeeze(-1)


ARCHS = {"mlp": MLPVerifier, "logistic": LogisticVerifier}


def build(arch: str, input_dim: int, hidden_dim: int = 256) -> nn.Module:
    if arch == "mlp":
        return MLPVerifier(input_dim, hidden_dim)
    if arch == "logistic":
        return LogisticVerifier(input_dim)
    raise ValueError(f"unknown arch {arch!r}; choose from {list(ARCHS)}")


def save_verifier(path: str, model: nn.Module, arch: str, input_dim: int, hidden_dim: int, extra=None):
    """Save weights and config as plain tensors/values (loadable with torch.load(weights_only=True))."""
    torch.save({"state_dict": model.state_dict(), "arch": arch, "input_dim": input_dim,
                "hidden_dim": hidden_dim, **(extra or {})}, path)


def load_verifier(path: str, map_location="cpu") -> nn.Module:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model = build(ckpt["arch"], ckpt["input_dim"], ckpt["hidden_dim"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()

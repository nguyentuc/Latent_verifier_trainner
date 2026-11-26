"""Loading labelled datasets and splitting them by trace."""
from typing import Dict, Tuple

import numpy as np
from sklearn.model_selection import train_test_split


def load_dataset(path: str) -> Dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def split_by_trace(trace_id: np.ndarray, val_frac: float = 0.1, test_frac: float = 0.1,
                   seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row masks (train, val, test). All steps of one trace land in the same split.

    Defaults: 80/10/10, seed 42.
    """
    traces = np.unique(trace_id)
    held = val_frac + test_frac
    train_t, rest_t = train_test_split(traces, test_size=held, random_state=seed)
    val_t, test_t = train_test_split(rest_t, test_size=test_frac / held, random_state=seed)
    return (np.isin(trace_id, train_t), np.isin(trace_id, val_t), np.isin(trace_id, test_t))

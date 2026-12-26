"""Exact paired permutation test used by the benchmark reports."""

import numpy as np


def exact_sign_flip(vals: np.ndarray, observed: float) -> tuple[float, float]:
    """Enumerate every sign vector for 1–20 finite pairs in bounded batches."""
    n = vals.size
    total = 1 << n
    bits = 1 << np.arange(n, dtype=np.uint32)
    batch_size = 8192
    one = two = 0
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        masks = np.arange(start, stop, dtype=np.uint32)[:, None]
        signs = np.where(masks & bits, -1.0, 1.0)
        # Keep the scalar implementation's reduction order for ties.
        means = np.mean(signs * vals, axis=1)
        one += np.count_nonzero(means >= observed)
        two += np.count_nonzero(np.abs(means) >= abs(observed))
    return one / total, two / total

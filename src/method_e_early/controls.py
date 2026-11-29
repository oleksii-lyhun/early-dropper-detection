"""Observation-window controls for Method E."""
from __future__ import annotations

import numpy as np


def random_ordered_subsequence(api, budget: int, rng) -> np.ndarray:
    """Keep ``budget`` randomly chosen calls in their original order."""
    a = np.asarray(api)
    if len(a) <= budget:
        return a
    pos = np.sort(rng.choice(len(a), size=budget, replace=False))
    return a[pos]


def random_contiguous_window(api, budget: int, rng) -> np.ndarray:
    """Return one uniformly positioned contiguous window of at most ``budget``."""
    a = np.asarray(api)
    if len(a) <= budget:
        return a
    start = int(rng.integers(0, len(a) - budget + 1))
    return a[start:start + budget]


def shuffled_prefix(api, budget: int, rng) -> np.ndarray:
    """Permute only the prefix, preserving its multiset and observation budget."""
    return rng.permutation(np.asarray(api)[:budget])

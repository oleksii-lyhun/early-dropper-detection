"""Deterministic rule selection for Method 3.2."""
from __future__ import annotations

import numpy as np


def greedy_select(hits_pos: np.ndarray, weights: np.ndarray, cap: int,
                  rule_tokens: list[tuple[int, ...]]) -> list[int]:
    """Select by coverage gain, weight, then canonical token order."""
    n_rules = hits_pos.shape[1]
    if len(weights) != n_rules or len(rule_tokens) != n_rules:
        raise ValueError("weights and rule_tokens must match hits_pos columns")

    canonical_keys = [tuple(map(int, tokens)) for tokens in rule_tokens]
    chosen, covered = [], np.zeros(hits_pos.shape[0], dtype=bool)
    available = set(range(n_rules))
    while len(chosen) < cap and available:
        gains = {
            j: int((hits_pos[:, j] & ~covered).sum())
            for j in available
        }
        best = min(
            available,
            key=lambda j: (-gains[j], -float(weights[j]), canonical_keys[j], j),
        )
        if gains[best] == 0:
            break
        chosen.append(best)
        covered |= hits_pos[:, best]
        available.discard(best)
    return chosen

"""§1.4 — the shared operating point.

Threshold is calibrated on a validation slice of the TRAIN fold to
FPR_total = 0.10, measured over M+B pooled. Never on test. `fpr_benign` is
reported separately because n=58 makes it far noisier than `fpr_total`.

Two things this module deliberately does NOT do:
  * pick a threshold on the test fold (that is the post-hoc selection §0.4 bans);
  * treat benign and malware_other as interchangeable when calibrating — the
    pool is M+B by §1.4, but the per-class rates are always reported apart.

Open question for Oleksii (Q-1.4b in specs/QUESTIONS_v1.md): the validation
slice used by the n=2004 run is a RANDOM 15% of train (`splits.holdout_val`),
so families leak train->val. For a threshold this matters — a threshold tuned on
seen families will not transfer to unseen ones, which is exactly the test-fold
condition. A family-disjoint validation slice is available here via
`family_disjoint_val` and is the recommended default.
"""
from __future__ import annotations

import numpy as np

TARGET_FPR_TOTAL = 0.10   # §1.4, pending confirmation (Q-1.4a)
VAL_FRAC = 0.15           # inherited from the n=2004 run


def threshold_at_fpr(scores, orig_label, target_fpr: float = TARGET_FPR_TOTAL) -> float:
    """Lowest observed decision threshold satisfying the pooled FPR bound.

    Candidate thresholds are the distinct validation scores plus +inf.  The
    FPR is evaluated after applying the actual ``score >= threshold`` rule, so
    tied negative scores cannot silently exceed the requested bound.  Among
    feasible candidates, the lowest threshold retains the most positives.
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or not np.all(np.isfinite(s)):
        raise ValueError("scores must be a finite one-dimensional array")
    labels = np.asarray(orig_label)
    if labels.ndim != 1 or len(labels) != len(s):
        raise ValueError("orig_label must be one-dimensional and match scores")
    neg = np.isin(labels.astype(str), ("malware_other", "benign"))
    if neg.sum() == 0:
        raise ValueError("no negatives in the calibration slice — cannot set FPR")
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError("target_fpr must lie in [0, 1]")

    candidates = np.concatenate(([np.inf], np.unique(s)))
    feasible = [float(t) for t in candidates
                if float(np.mean(s[neg] >= t)) <= target_fpr]
    if not feasible:  # +inf is always feasible; retained as a defensive guard.
        raise RuntimeError("no feasible threshold found")
    return min(feasible)


def achieved_fpr(scores, orig_label, threshold: float) -> dict:
    """FPR actually achieved at `threshold`, split by class."""
    s = np.asarray(scores, dtype=float)
    o = np.asarray(orig_label).astype(str)
    pred = (s >= threshold).astype(int)
    out = {}
    for name, classes in (("fpr_total", ("malware_other", "benign")),
                          ("fpr_benign", ("benign",)),
                          ("fpr_malware", ("malware_other",))):
        m = np.isin(o, list(classes))
        out[name] = float(pred[m].mean()) if m.any() else float("nan")
    return out


def family_disjoint_val(train_sha, family_of, frac: float = VAL_FRAC, seed: int = 0):
    """Carve a FAMILY-DISJOINT validation slice out of a training fold.

    Whole families move to validation until `frac` of samples is reached, so no
    family appears in both — the same invariant the outer CV enforces.
    Returns (fit_sha, val_sha).
    """
    rng = np.random.default_rng(seed)
    fams: dict[str, list[str]] = {}
    for sha in train_sha:
        fams.setdefault(family_of.get(sha, "unknown") or "unknown", []).append(sha)
    keys = list(fams)
    rng.shuffle(keys)
    target = max(1, int(len(train_sha) * frac))
    val: list[str] = []
    for k in keys:
        if len(val) >= target:
            break
        val.extend(fams[k])
    vs = set(val)
    return sorted(s for s in train_sha if s not in vs), sorted(vs)


def random_val(train_sha, frac: float = VAL_FRAC, seed: int = 0):
    """The n=2004 run's validation slice: a random `frac` of train.

    Kept so the two calibration procedures can be run side by side in one pass
    (§0.1 two-armed instrumentation), not because it is recommended.
    """
    rng = np.random.default_rng(seed)
    idx = np.array(sorted(train_sha))
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * frac))
    return sorted(idx[n_val:]), sorted(idx[:n_val])

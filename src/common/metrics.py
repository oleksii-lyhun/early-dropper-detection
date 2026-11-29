"""Per-fold metrics and the §1.3 results schema.

One function produces one `folds.parquet` row. Keeping the schema in code (not
in a convention) is what lets §7's separate methods be compared later without a
reconciliation step: every method writes the same columns or fails loudly.

Class accounting: `fpr_total` is over M+B together (this is what §1.4 calibrates
against), `fpr_benign` over B alone (n=58 — wide CI, reported separately per
§1.4), `fpr_malware` over M alone. That split needs the ORIGINAL three-way class
per sample, not the binary label, so `orig_label` is a required input.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

TERCILES = ("short", "mid", "long", "all")

# §1.3 row schema. Order is the column order written to folds.parquet.
# `n_pos` / `n_benign` are additions under D-7: a rate without its base is
# unreadable when the base is 1-7 samples, which is what benign is per fold.
FOLD_COLUMNS = [
    "method", "variant", "seed", "fold", "tercile", "n_test", "n_pos", "n_benign",
    "roc_auc", "pr_auc", "f1", "recall", "precision",
    "fpr_total", "fpr_benign", "fpr_malware", "threshold_rule",
]

# D-2: within-tercile metrics are computed per fold and averaged across folds.
# The alternative (pool all folds' scores, then slice) mixes per-fold score
# calibrations and depresses AUC by ~0.13 on the long tercile; it also cannot
# feed the paired tests of §0.2, which need per-fold values.
TERCILE_AGGREGATION = "fold_averaged"

# Tercile boundaries of the frozen n=2004 pool, on trace_len (calls).
# Source: docs/spec/preregistration_2A2.md §2, reconfirmed 2026-07-31 by
# recomputing the 1/3 and 2/3 quantiles (1301.33 / 14884.33). Each bucket
# holds exactly 668 samples.
TERCILE_CUTS = (1301, 14884)


def tercile_of(trace_len) -> np.ndarray:
    """Map trace lengths to {'short','mid','long'} using the frozen cuts."""
    tl = np.asarray(trace_len)
    return np.where(tl <= TERCILE_CUTS[0], "short",
                    np.where(tl <= TERCILE_CUTS[1], "mid", "long"))


def fold_row(method: str, variant: str, seed: int, fold: int, tercile: str,
             y_true, y_pred, score, orig_label, threshold_rule: str) -> dict:
    """Compute one §1.3 row. Degenerate strata yield NaN, never a silent 0.

    A stratum with one class present cannot support a ranking metric; returning
    NaN keeps it out of the paired tests instead of dragging a mean toward an
    arbitrary value.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    score = np.asarray(score, dtype=float)
    orig = np.asarray(orig_label).astype(str)

    if not (len(y_true) == len(y_pred) == len(score) == len(orig)):
        raise ValueError("y_true/y_pred/score/orig_label length mismatch: "
                         f"{len(y_true)}/{len(y_pred)}/{len(score)}/{len(orig)}")
    if tercile not in TERCILES:
        raise ValueError(f"tercile must be one of {TERCILES}, got {tercile!r}")

    both = len(np.unique(y_true)) == 2
    row = {
        "method": method, "variant": variant, "seed": int(seed), "fold": int(fold),
        "tercile": tercile, "n_test": int(len(y_true)),
        "n_pos": int(y_true.sum()), "n_benign": int((orig == "benign").sum()),
        "roc_auc": float(roc_auc_score(y_true, score)) if both else np.nan,
        "pr_auc": float(average_precision_score(y_true, score)) if both else np.nan,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "threshold_rule": threshold_rule,
    }
    row["fpr_total"] = _fpr(y_pred, orig, ("malware_other", "benign"))
    row["fpr_benign"] = _fpr(y_pred, orig, ("benign",))
    row["fpr_malware"] = _fpr(y_pred, orig, ("malware_other",))
    return row


def _fpr(y_pred: np.ndarray, orig: np.ndarray, classes) -> float:
    sel = np.isin(orig, list(classes))
    return float(y_pred[sel].mean()) if sel.any() else float("nan")


def rows_by_tercile(method, variant, seed, fold, y_true, y_pred, score,
                    orig_label, trace_len, threshold_rule) -> list[dict]:
    """The four §1.3 rows (all + three terciles) for one (variant, seed, fold)."""
    terc = tercile_of(trace_len)
    out = [fold_row(method, variant, seed, fold, "all",
                    y_true, y_pred, score, orig_label, threshold_rule)]
    for t in ("short", "mid", "long"):
        m = terc == t
        if m.sum() == 0:
            continue
        out.append(fold_row(method, variant, seed, fold, t,
                            np.asarray(y_true)[m], np.asarray(y_pred)[m],
                            np.asarray(score)[m], np.asarray(orig_label)[m],
                            threshold_rule))
    return out


def validate_frame(df) -> None:
    """Fail loudly if a results frame does not match the §1.3 schema."""
    missing = [c for c in FOLD_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"folds.parquet is missing §1.3 columns: {missing}")
    bad = set(df.tercile.unique()) - set(TERCILES)
    if bad:
        raise ValueError(f"unknown tercile values: {sorted(bad)}")

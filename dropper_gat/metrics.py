"""Evaluation metrics for the dropper detector.

Headline metrics under class imbalance: F1, PR-AUC, precision@low-FPR.
Accuracy is reported but should not be the headline.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)


def precision_at_fpr(y_true, scores, target_fpr):
    """Precision achievable while keeping FPR <= target_fpr (positive=1)."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    ok = np.where(fpr <= target_fpr)[0]
    if len(ok) == 0:
        return 0.0
    t = thr[ok[-1]]
    pred = (scores >= t).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return tp / (tp + fp) if (tp + fp) else 0.0


def evaluate(y_true, y_pred, scores):
    """Return a dict of metrics. scores = P(positive)."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); scores = np.asarray(scores)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
    }
    # AUCs need both classes present
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, scores)
        out["pr_auc"] = average_precision_score(y_true, scores)
        out["prec@fpr=1%"] = precision_at_fpr(y_true, scores, 0.01)
        out["prec@fpr=0.1%"] = precision_at_fpr(y_true, scores, 0.001)
    return out


def aggregate(dicts):
    """Mean +/- 95% CI across folds/seeds for each metric key."""
    keys = sorted({k for d in dicts for k in d})
    agg = {}
    for k in keys:
        vals = np.array([d[k] for d in dicts if k in d], dtype=float)
        if len(vals) == 0:
            continue
        mean = vals.mean()
        ci = 1.96 * vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        agg[k] = (mean, ci)
    return agg


def format_aggregate(agg):
    return "\n".join(f"  {k:14s}: {m:.4f} +/- {c:.4f}" for k, (m, c) in agg.items())

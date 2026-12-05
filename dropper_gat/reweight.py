"""Prevalence-adjusted (re-weighted) evaluation from per-sample test scores.

Consumes results/predictions.csv (produced by
`run_experiments.py --dump-predictions`): one row per (model, seed, fold,
sample) with y_true, y_pred, score, and the original class label.

For a target positive prevalence pi, the NEGATIVES of each test fold are
re-weighted so the effective prevalence becomes pi while the SAME positives and
the SAME model scores are kept. Threshold metrics (F1/precision/recall/FPR) and
PR-AUC are recomputed under those weights; ROC-AUC is prevalence-invariant and is
reported unweighted as a falsification check.

Honesty notes baked into the output:
  * FPR and per-class false-alarm *rates* are mathematically invariant to
    prevalence under uniform negative re-weighting (the weight cancels). What
    moves is precision / F1 / PR-AUC / "fraction of alerts that are false".
    So a falling false-alarm *rate* is NOT something re-weighting can produce;
    only the alert-level false-alarm fraction moves. We report both.
  * Re-weighting cannot manufacture statistical power. With few negatives
    (esp. benign) the FP/TN counts are small integers, so precision CIs stay
    wide. We report raw per-fold counts and the effective sample size (ESS)
    of the weighted negatives so the reader sees exactly how thin the estimate
    is. ESS == n_neg under uniform weights; it shrinks only when --benign-frac
    re-weights the benign:malware_other composition.
  * The existing negatives are ASSUMED representative of the negative
    population. This is an estimate, not a substitute for collecting real
    negatives at the target prevalence.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _weighted_threshold_metrics(y_true, y_pred, w):
    """F1/precision/recall/FPR with per-sample weights at the model's threshold."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); w = np.asarray(w, float)
    tp = w[(y_pred == 1) & (y_true == 1)].sum()
    fp = w[(y_pred == 1) & (y_true == 0)].sum()
    fn = w[(y_pred == 0) & (y_true == 1)].sum()
    tn = w[(y_pred == 0) & (y_true == 0)].sum()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    # alert-level false-alarm: fraction of (weighted) positive predictions that are wrong
    false_alarm_among_alerts = fp / (tp + fp) if (tp + fp) else 0.0
    return dict(precision=precision, recall=recall, fpr=fpr, f1=f1,
                false_alarm_among_alerts=false_alarm_among_alerts)


def _fold_weights(orig_label, y_true, pi, benign_frac=None):
    """Per-sample weights making effective positive prevalence == pi.

    Positives keep weight 1. Negatives share a total mass N' = n_pos*(1-pi)/pi.
    If benign_frac is None the negative mass is spread uniformly; otherwise the
    benign vs malware_other split of that mass is forced to benign_frac so the
    negative *composition* matches a target (this is when ESS < n_neg).

    Returns (weights, info) or (None, reason) if the fold can't be weighted.
    """
    y_true = np.asarray(y_true)
    n_pos = int((y_true == 1).sum())
    neg_mask = y_true == 0
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return None, "single-class fold"
    total_neg_mass = n_pos * (1.0 - pi) / pi
    w = np.ones(len(y_true), dtype=float)

    if benign_frac is None:
        w[neg_mask] = total_neg_mass / n_neg
    else:
        is_benign = (np.asarray(orig_label) == "benign") & neg_mask
        is_mo = neg_mask & ~is_benign
        nb, nm = int(is_benign.sum()), int(is_mo.sum())
        if nb == 0 or nm == 0:
            return None, "fold lacks benign or malware_other for --benign-frac"
        w[is_benign] = (benign_frac * total_neg_mass) / nb
        w[is_mo] = ((1.0 - benign_frac) * total_neg_mass) / nm

    wn = w[neg_mask]
    ess_neg = (wn.sum() ** 2) / (wn ** 2).sum()  # Kish effective sample size
    info = dict(n_pos=n_pos, n_neg=n_neg,
                n_benign=int(((np.asarray(orig_label) == "benign") & neg_mask).sum()),
                ess_neg=float(ess_neg))
    return w, info


def _fold_metrics(g, pi, benign_frac):
    y_true = g["y_true"].values
    y_pred = g["y_pred"].values
    score = g["score"].values
    w, info = _fold_weights(g["orig_label"].values, y_true, pi, benign_frac)
    if w is None:
        return None
    m = _weighted_threshold_metrics(y_true, y_pred, w)
    # PR-AUC honours weights; ROC-AUC is invariant -> report unweighted.
    if len(np.unique(y_true)) == 2:
        m["pr_auc"] = float(average_precision_score(y_true, score, sample_weight=w))
        m["roc_auc"] = float(roc_auc_score(y_true, score))
    m.update(info)
    return m


def _agg(vals):
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    mean = vals.mean()
    ci = 1.96 * vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return (float(mean), float(ci))


def evaluate(df, model, prevalences, benign_frac=None):
    sub = df[(df["model"] == model) & (df["experiment"] == "comparison")]
    out_rows = []
    metric_keys = ["roc_auc", "pr_auc", "f1", "precision", "recall", "fpr",
                   "false_alarm_among_alerts", "ess_neg", "n_pos", "n_neg", "n_benign"]
    for pi in prevalences:
        per_fold = []
        for (seed, fold), g in sub.groupby(["seed", "fold"]):
            fm = _fold_metrics(g, pi, benign_frac)
            if fm is not None:
                per_fold.append(fm)
        if not per_fold:
            continue
        row = {"model": model, "prevalence": pi, "n_folds": len(per_fold)}
        for k in metric_keys:
            mean, ci = _agg([fm.get(k, np.nan) for fm in per_fold])
            row[f"{k}"] = mean
            row[f"{k}_ci95"] = ci
        out_rows.append(row)
    return out_rows


def _fmt(mean, ci):
    if np.isnan(mean):
        return "  n/a"
    return f"{mean:.3f} +/- {ci:.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prevalence-adjusted re-weighted evaluation")
    ap.add_argument("--predictions", default="runs/results/predictions.csv")
    ap.add_argument("--models", nargs="*", default=None,
                    help="models to evaluate (default: all present, e.g. gat rf gcn lstm)")
    ap.add_argument("--prevalence", nargs="*", type=float,
                    default=[0.30, 0.25, 0.20, 0.17],
                    help="target positive prevalences pi")
    ap.add_argument("--benign-frac", type=float, default=None,
                    help="force benign's share of the negative MASS (else uniform). "
                         "Set this to also match negative composition; makes ESS<n_neg.")
    ap.add_argument("--out", default="runs/results/prevalence_adjusted.csv")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.predictions)
    # observed prevalence as the first column = a sanity anchor (metrics should
    # reproduce the raw run at the natural prevalence).
    obs_pi = float((df[df["model"] == df["model"].iloc[0]]
                    .drop_duplicates("sha256")["y_true"] == 1).mean())
    prevalences = [round(obs_pi, 4)] + list(args.prevalence)

    models = args.models or sorted(df["model"].unique())
    all_rows = []
    for model in models:
        rows = evaluate(df, model, prevalences, args.benign_frac)
        all_rows.extend(rows)
        print(f"\n=== model={model}  (benign_frac={args.benign_frac}) ===")
        print(f"{'pi':>6} {'folds':>5} {'ROC-AUC(inv)':>16} {'PR-AUC':>16} "
              f"{'F1':>16} {'precision':>16} {'FPR(inv)':>14} {'ESS_neg':>8} {'n_neg':>6}")
        for r in rows:
            tag = "  <-observed" if abs(r["prevalence"] - obs_pi) < 1e-6 else ""
            print(f"{r['prevalence']:>6.3f} {r['n_folds']:>5} "
                  f"{_fmt(r['roc_auc'], r['roc_auc_ci95']):>16} "
                  f"{_fmt(r['pr_auc'], r['pr_auc_ci95']):>16} "
                  f"{_fmt(r['f1'], r['f1_ci95']):>16} "
                  f"{_fmt(r['precision'], r['precision_ci95']):>16} "
                  f"{_fmt(r['fpr'], r['fpr_ci95']):>14} "
                  f"{r['ess_neg']:>8.1f} {r['n_neg']:>6.1f}{tag}")

    pd.DataFrame(all_rows).to_csv(args.out, index=False)
    print(f"\n[saved] {args.out}")
    print("\nReading guide:")
    print("  * ROC-AUC and FPR are prevalence-INVARIANT (sanity: flat across pi rows).")
    print("    A ROC-AUC that stays inside the observed-row CI as pi changes = the")
    print("    pre-registered invariance PASS.")
    print("  * F1 / PR-AUC / precision / false_alarm_among_alerts are what move with pi.")
    print("  * ESS_neg + n_neg show how thin the negative estimate is; wide CIs there")
    print("    are real uncertainty, not a bug. Re-weighting redistributes mass, it")
    print("    does not add information. Collect real negatives for the final claim.")


if __name__ == "__main__":
    main()

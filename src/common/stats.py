"""Paired tests and intervals for §0.2 — Wilcoxon, Nadeau-Bengio, Bonferroni.

Per D-1 every comparison reports THREE arms and pass/fail reads the normative
one:

  * `p_fold` — paired Wilcoxon over 25 folds. What the n=2004 chapter reports.
    Anti-conservative: the 25 folds are 5 seeds x 5 folds over ONE sample pool,
    so their training sets overlap and they are not independent draws.
  * `p_seed` — paired Wilcoxon over 5 seeds (folds averaged first). Honest about
    the dependence but nearly powerless: at n=5 the smallest attainable
    two-sided Wilcoxon p is 0.0625, so no "p < 0.05" criterion could ever pass.
  * `p_nb` — **NORMATIVE**. Nadeau-Bengio corrected resampled t-test, which
    inflates the variance by the train/test overlap term rho = n_test/n_train
    instead of discarding observations (Nadeau & Bengio, Machine Learning 52(3),
    2003). Keeps 25 observations, prices in the dependence.

`mean_ci` offers a t-quantile as well as the 1.96 normal quantile the existing
chapter code uses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# D-1: which arm decides pass/fail. Change this one name to override.
NORMATIVE_P = "p_nb"

# rho for the corrected resampled t-test: with 5-fold CV each test fold is 1/4
# the size of its training fold. Overridden per call when folds are uneven.
DEFAULT_RHO = 0.25


def mean_ci(values, use_t: bool = False) -> tuple[float, float]:
    """(mean, half-width of the 95% CI). `use_t` swaps 1.96 for t_{.975, n-1}."""
    v = np.asarray([x for x in np.asarray(values, dtype=float) if np.isfinite(x)])
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), 0.0
    q = stats.t.ppf(0.975, len(v) - 1) if use_t else 1.96
    return float(v.mean()), float(q * v.std(ddof=1) / np.sqrt(len(v)))


def nadeau_bengio(diffs, rho: float = DEFAULT_RHO,
                  alternative: str = "two-sided") -> float:
    """Corrected resampled t-test p-value for repeated-CV paired differences.

        t = mean(d) / sqrt( (1/J + rho) * var(d) ),   df = J - 1

    The 1/J term is the ordinary standard error; `rho` = n_test/n_train prices
    in the overlap between the training sets of different folds, which is what
    makes the naive paired test anti-conservative here.
    """
    d = np.asarray([x for x in np.asarray(diffs, dtype=float) if np.isfinite(x)])
    J = len(d)
    if J < 3:
        return float("nan")
    var = d.var(ddof=1)
    if var == 0:
        return 1.0
    t = d.mean() / np.sqrt((1.0 / J + rho) * var)
    if alternative == "two-sided":
        return float(2 * stats.t.sf(abs(t), J - 1))
    if alternative == "greater":
        return float(stats.t.sf(t, J - 1))
    return float(stats.t.cdf(t, J - 1))


def paired_wilcoxon(df: pd.DataFrame, a: str, b: str, metric: str,
                    variant_col: str = "variant",
                    alternative: str = "two-sided",
                    rho: float = DEFAULT_RHO) -> dict:
    """Paired comparison of variant `a` vs `b` on `metric` over shared (seed, fold).

    Returns all three D-1 arms plus `p_normative`. `delta` is mean(a) − mean(b)
    at fold level; `wins` counts folds where a > b.
    """
    piv = df.pivot_table(index=["seed", "fold"], columns=variant_col, values=metric)
    for v in (a, b):
        if v not in piv.columns:
            raise KeyError(f"variant {v!r} not in results (have {sorted(piv.columns)})")
    pair = piv[[a, b]].dropna()
    out = {"a": a, "b": b, "metric": metric, "n_folds": int(len(pair)),
           "mean_a": float(pair[a].mean()), "mean_b": float(pair[b].mean()),
           "delta": float((pair[a] - pair[b]).mean()),
           "wins": int((pair[a] > pair[b]).sum()),
           "p_fold": float("nan"), "p_seed": float("nan"), "p_nb": float("nan"),
           "n_seeds": 0, "rho": rho}
    if len(pair) < 3 or np.allclose(pair[a], pair[b]):
        out["p_normative"] = out[NORMATIVE_P]
        return out
    out["p_fold"] = float(stats.wilcoxon(pair[a], pair[b], alternative=alternative,
                                         zero_method="zsplit").pvalue)
    out["p_nb"] = nadeau_bengio(pair[a] - pair[b], rho=rho, alternative=alternative)
    per_seed = pair.groupby(level="seed").mean()
    out["n_seeds"] = int(len(per_seed))
    if len(per_seed) >= 3 and not np.allclose(per_seed[a], per_seed[b]):
        out["p_seed"] = float(stats.wilcoxon(per_seed[a], per_seed[b],
                                             alternative=alternative,
                                             zero_method="zsplit").pvalue)
    out["p_normative"] = out[NORMATIVE_P]
    return out


def bonferroni(results: list[dict], alpha: float = 0.05,
               p_key: str = "p_normative") -> list[dict]:
    """Annotate a comparison TABLE with its own Bonferroni threshold (§0.2).

    The correction family is the table passed in — that is the unit §0.2 names.
    Adds `alpha_bonf`, `n_comparisons`, `significant`.
    """
    n = max(1, len(results))
    a = alpha / n
    return [{**r, "n_comparisons": n, "alpha_bonf": a,
             "significant": bool(np.isfinite(r.get(p_key, np.nan)) and r[p_key] < a)}
            for r in results]


def spearman_score_length(score, trace_len) -> tuple[float, float]:
    """rho, p for C-C3 (|rho(score, trace_len)| <= 0.15)."""
    s = np.asarray(score, dtype=float)
    t = np.asarray(trace_len, dtype=float)
    m = np.isfinite(s) & np.isfinite(t)
    if m.sum() < 3:
        return float("nan"), float("nan")
    r = stats.spearmanr(s[m], t[m])
    return float(r.statistic), float(r.pvalue)

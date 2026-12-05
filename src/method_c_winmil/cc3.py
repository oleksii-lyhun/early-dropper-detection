"""C-C3 (§4.3): |rho(score, trace length)| <= 0.15, evaluated the D-2 way.

    python -m src.method_c_winmil.cc3 --run-id c_cc3

`c_main` left C-C3 unevaluated, on the grounds that rho is not uniquely
defined once D-2 makes fold-averaging normative. That reasoning applies to
pooling scores ACROSS folds — which is genuinely ill-defined, because each
fold's threshold and each fold's model differ — but not to the criterion
itself. Within a single fold's test set, rho(score, trace_len) is perfectly
well defined, and the D-2 convention says exactly what to do next: average it
over the 25 folds. That is what this computes, with the same paired machinery
as every other §4.3 test.

Spearman, not Pearson: §4.1's claim is about MONOTONE dependence on length
(the frozen rho = -0.256 for RF is Spearman), and window counts scale with
length in a way that makes a linear coefficient the wrong summary.

The RF comparator comes from the frozen OOF scores, so its rho is computed on
exactly the samples and folds the WinMIL arm is scored on.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.common import folds as F, progress as P, results_io as RIO  # noqa: E402
from src.common import stats as ST  # noqa: E402
from src.method_c_winmil import run as R, winmil as W  # noqa: E402
from scripts.dataset.build_token_streams import load as load_tokens  # noqa: E402

METHOD = "method_c_winmil"
CC3_LIMIT = 0.15          # §4.3


def rf_rho(meta) -> pd.DataFrame:
    """Per-fold Spearman rho between the frozen RF OOF score and trace length."""
    ref = R.rf_reference()
    by = {s: i for i, s in enumerate(meta.sha256)}
    tl = meta.trace_len.values
    rows = []
    for (seed, fold), g in ref.groupby(["seed", "fold"]):
        idx = np.array([by[s] for s in g.sha256])
        r, _p = stats.spearmanr(g.score.values, tl[idx])
        rows.append({"variant": "rf_baseline", "seed": int(seed), "fold": int(fold),
                     "rho": float(r)})
    return pd.DataFrame(rows)


def winmil_rho(meta, fa, tok, shas, L, S, cap, rule, k, use_pred, tag,
               n_estimators, budget_s) -> pd.DataFrame:
    """Same, for one WinMIL configuration. Retrains — reuses run_sweep."""
    idx, cache = R.run_sweep(tag, L, S, cap, use_pred, tok, meta, fa, shas,
                             n_estimators, target_fpr=0.10, budget_s=budget_s)
    tl = meta.trace_len.values
    rows = []
    for c in cache:
        te_s = W.aggregate(c["scores"], c["owners"], c["test_i"], rule, k)
        r, _p = stats.spearmanr(te_s, tl[c["test_i"]])
        rows.append({"variant": tag, "seed": int(c["seed"]), "fold": int(c["fold"]),
                     "rho": float(r)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="C-C3 (SPEC §4.3)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--length", type=int, default=200)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--cap", type=int, default=256)          # D-3
    ap.add_argument("--rule", default="topk_mean")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--budget-s", type=float, default=3600)
    a = ap.parse_args(argv)

    tok = load_tokens()
    meta = R.load_meta() if hasattr(R, "load_meta") else None
    if meta is None:
        meta = pd.read_csv(os.path.join(REPO_ROOT, "data", "frozen_run_meta.csv"))
        lab = pd.read_csv(os.path.join(REPO_ROOT, "data", "labels_final.csv")
                          ).set_index("sha256")
        meta["orig_label"] = meta.sha256.map(lab.label)
        meta["y"] = (meta.orig_label == "dropper").astype(int)
    fa = F.load()
    shas = list(meta.sha256)

    tag = f"winmil_L{a.length}_k{a.k}"
    P.log(f"C-C3: rho for {tag} and rf_baseline, per fold then averaged (D-2)")
    d_rf = rf_rho(meta)
    d_wm = winmil_rho(meta, fa, tok, shas, a.length, a.stride, a.cap, a.rule, a.k,
                      False, tag, a.n_estimators, a.budget_s)
    d = pd.concat([d_wm, d_rf], ignore_index=True)

    out = {}
    for v in d.variant.unique():
        s = d[d.variant == v].rho
        mean, half = ST.mean_ci(s, use_t=True)
        out[v] = {"rho_mean": float(mean), "abs_rho_mean": float(abs(mean)),
                  "ci95_halfwidth": float(half),
                  "ci95": [float(mean - half), float(mean + half)],
                  "n_folds": int(len(s)),
                  "rho_min": float(s.min()), "rho_max": float(s.max())}
    primary = out.get(tag, {})
    out["C_C3"] = {
        "limit": CC3_LIMIT,
        "abs_rho": primary.get("abs_rho_mean"),
        "pass": bool(primary.get("abs_rho_mean", 1.0) <= CC3_LIMIT),
        "rf_abs_rho": out["rf_baseline"]["abs_rho_mean"],
        "note": "per-fold Spearman, averaged over folds (D-2); pooling scores "
                "across folds is what c_main correctly declined to do",
    }

    rd = RIO.run_dir(METHOD, a.run_id)
    d.to_csv(os.path.join(rd, "cc3_per_fold.csv"), index=False)
    with open(os.path.join(rd, "cc3.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

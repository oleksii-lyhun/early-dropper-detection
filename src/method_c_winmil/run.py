"""Run Method C over the 25 frozen folds and evaluate the §4.3 criteria.

    python -m src.method_c_winmil.run --run-id c_main
    python -m src.method_c_winmil.run --run-id c_abl --lengths 100,200,400

Each (L, feature-set) pair is one training sweep over 25 folds; the k and
aggregator ablations of §4.4 are computed post-hoc from the cached per-window
scores, so they cost nothing extra.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.common import snapshot as SNAP
from src.common import folds as F, metrics as M, operating_point as OP  # noqa: E402
from src.common import progress as P, results_io as RIO, stats as ST  # noqa: E402
from src.method_c_winmil import winmil as W  # noqa: E402
from scripts.dataset.build_token_streams import load as load_tokens  # noqa: E402

METHOD = "method_c_winmil"


def load_context():
    tok = load_tokens(SNAP.path("tokens"))
    meta = pd.read_csv(SNAP.path("meta"))
    lab = pd.read_csv(SNAP.path("labels")).set_index("sha256")
    meta["orig_label"] = meta.sha256.map(lab.label)
    meta["y"] = (meta.orig_label == "dropper").astype(int)
    fa = F.load()
    shas = list(meta.sha256)
    return tok, meta, fa, shas


def rf_reference() -> pd.DataFrame:
    """Frozen RF OOF scores — the comparator every §4.3 criterion is stated against."""
    p = pd.read_csv(SNAP.path("predictions"))
    return p[p.model == "rf"][["seed", "fold", "sha256", "y_true", "score"]]


def run_sweep(tag: str, L: int, S: int, cap: int, use_pred: bool, tok, meta, fa, shas,
              n_estimators: int, target_fpr: float, seeds=None,
              budget_s: float | None = None):
    """One training sweep over the folds. Returns (window index, score cache).

    `budget_s` is a soft wall-clock budget checked between folds: on expiry the
    sweep stops and returns what it has, and the caller records how many folds
    were actually completed. Nothing here can run unbounded.
    """
    n_api = len(tok["api_vocab"])
    preds = {s: tok["samples"][s]["pred"] for s in shas} if use_pred else None
    idx = W.WindowIndex(tok["samples"], shas, n_api, L, S, cap,
                        use_predicates=use_pred, preds=preds,
                        n_pred=len(tok["predicates"]), label=f"{tag}/index")
    P.log(f"{tag}: index {idx.n_windows:,} windows, {idx.X.nnz:,} nnz, "
          f"{idx.n_features:,} feature columns")

    pos = {s: i for i, s in enumerate(shas)}
    y_bag = meta.y.values
    fam = dict(zip(meta.sha256, meta.family.fillna("unknown")))
    cache = []
    seeds = sorted(fa.seed.unique()) if seeds is None else seeds
    cells = [(s, f) for s in seeds for f in sorted(fa.fold.unique())]
    dl = P.Deadline(budget_s, f"{tag}/folds")
    prog = P.Progress(len(cells), f"{tag}/folds")
    for seed, fold in cells:
        if dl.check():
            break
        tr_sha, te_sha = F.train_test(fa, seed, fold)
        fit_sha, val_sha = OP.family_disjoint_val(tr_sha, fam, seed=seed)   # D-6
        fit_i = np.array([pos[s] for s in fit_sha])
        val_i = np.array([pos[s] for s in val_sha])
        te_i = np.array([pos[s] for s in te_sha])

        sc, own, ncols = W.train_score_fold(
            idx, y_bag, fit_i, np.concatenate([val_i, te_i]), seed=seed * 97 + fold,
            n_estimators=n_estimators)
        cache.append({"seed": seed, "fold": fold, "scores": sc, "owners": own,
                      "val_i": val_i, "test_i": te_i, "n_cols": ncols})
        prog.step(f"seed={seed} fold={fold} cols={ncols:,}")
    prog.done()
    if dl.hit:
        P.log(f"{tag}: PARTIAL — {len(cache)}/{len(cells)} folds completed")
    return idx, cache


def evaluate(tag: str, idx, cache, meta, rule: str, k: int, target_fpr: float,
             variant: str) -> list[dict]:
    """Post-hoc: aggregate cached window scores, calibrate, emit §1.3 rows."""
    rows = []
    orig = meta.orig_label.values
    y = meta.y.values
    tl = meta.trace_len.values
    for c in cache:
        val_s = W.aggregate(c["scores"], c["owners"], c["val_i"], rule, k)
        te_s = W.aggregate(c["scores"], c["owners"], c["test_i"], rule, k)
        thr = OP.threshold_at_fpr(val_s, orig[c["val_i"]], target_fpr)
        pred = (te_s >= thr).astype(int)
        rows += M.rows_by_tercile(METHOD, variant, c["seed"], c["fold"],
                                  y[c["test_i"]], pred, te_s, orig[c["test_i"]],
                                  tl[c["test_i"]], f"fpr_total@{target_fpr}")
    return rows


def rf_rows(meta, target_fpr: float) -> list[dict]:
    """The RF comparator put through the SAME §1.4 calibration, so the
    comparison is like-for-like rather than RF-at-0.5 vs WinMIL-at-FPR-0.10."""
    ref = rf_reference()
    fa = F.load()
    fam = dict(zip(meta.sha256, meta.family.fillna("unknown")))
    by = {s: i for i, s in enumerate(meta.sha256)}
    orig, y, tl = meta.orig_label.values, meta.y.values, meta.trace_len.values
    rows = []
    for seed, gs in ref.groupby("seed"):
        # Within one seed the 5 folds are a partition, so the OOF scores cover
        # every sample exactly once. A validation sample therefore has a score
        # from the fold where IT was the test set — produced by a model that
        # never trained on it. That is the only leak-free way to calibrate a
        # threshold from frozen scores, and it is the same population the
        # WinMIL arm calibrates on.
        sc = dict(zip(gs.sha256, gs.score))
        for fold, g in gs.groupby("fold"):
            tr_sha, te_sha = F.train_test(fa, seed, fold)
            _fit, val_sha = OP.family_disjoint_val(tr_sha, fam, seed=seed)
            vs = np.array([sc[s] for s in val_sha if s in sc])
            vo = np.array([orig[by[s]] for s in val_sha if s in sc])
            if len(vs) < 20:
                continue
            thr = OP.threshold_at_fpr(vs, vo, target_fpr)
            ti = np.array([by[s] for s in te_sha])
            ts = np.array([sc[s] for s in te_sha])
            rows += M.rows_by_tercile(METHOD, "rf_baseline", seed, fold,
                                      y[ti], (ts >= thr).astype(int), ts, orig[ti],
                                      tl[ti], f"fpr_total@{target_fpr}")
    return rows


def check_criteria(df: pd.DataFrame, primary: str = "winmil_L200_k3") -> dict:
    """§4.3 under the D-1/D-2 decisions."""
    out = {}
    long_ = df[df.tercile == "long"]
    c1 = ST.paired_wilcoxon(long_, primary, "rf_baseline", "roc_auc", alternative="greater")
    roc_long = c1["mean_a"]
    out["C_C1"] = {
        "roc_long": roc_long, "rf_long": c1["mean_b"],
        "target_abs": 0.60, "target_rel": c1["mean_b"] + 0.05,
        "delta": c1["delta"], "p_fold": c1["p_fold"], "p_seed": c1["p_seed"],
        "p_nb": c1["p_nb"],
        "pass": bool(roc_long >= 0.60 and c1["delta"] >= 0.05
                     and np.isfinite(c1["p_nb"]) and c1["p_nb"] < 0.05),
    }
    all_ = df[df.tercile == "all"]
    c2 = ST.paired_wilcoxon(all_, primary, "rf_baseline", "roc_auc")
    out["C_C2"] = {"roc": c2["mean_a"], "rf": c2["mean_b"], "delta": c2["delta"],
                   "target": c2["mean_b"] - 0.02,
                   "pass": bool(c2["mean_a"] >= c2["mean_b"] - 0.02)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--lengths", default="200")
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--cap", type=int, default=256)          # D-3
    ap.add_argument("--k-values", default="1,3,5")
    ap.add_argument("--aggregators", default="topk_mean,max,mean,noisy_or")
    ap.add_argument("--with-predicates", action="store_true")
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--target-fpr", type=float, default=OP.TARGET_FPR_TOTAL)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--budget-s", type=float, default=3600,
                    help="soft wall-clock budget per sweep; partial results are recorded")
    a = ap.parse_args(argv)

    tok, meta, fa, shas = load_context()
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
    lengths = [int(x) for x in a.lengths.split(",")]
    ks = [int(x) for x in a.k_values.split(",")]
    aggs = a.aggregators.split(",")

    rows = rf_rows(meta, a.target_fpr)
    P.log(f"rf_baseline: {len(rows)} rows")

    feature_sets = [(False, "")] + ([(True, "_pred")] if a.with_predicates else [])
    for L in lengths:
        for use_pred, suffix in feature_sets:
            tag = f"L{L}{suffix}"
            idx, cache = run_sweep(tag, L, a.stride, a.cap, use_pred, tok, meta, fa,
                                   shas, a.n_estimators, a.target_fpr, seeds,
                                   budget_s=a.budget_s)
            for rule in aggs:
                for k in (ks if rule == "topk_mean" else [1]):
                    variant = (f"winmil_L{L}_k{k}{suffix}" if rule == "topk_mean"
                               else f"winmil_L{L}_{rule}{suffix}")
                    rows += evaluate(tag, idx, cache, meta, rule, k, a.target_fpr, variant)
            del idx, cache

    df = pd.DataFrame(rows)
    path = RIO.write_folds(rows, METHOD, a.run_id)
    P.log(f"saved {os.path.relpath(path, REPO_ROOT)} — {len(df)} rows, {df.variant.nunique()} variants")

    primary = "winmil_L200_k3" if 200 in lengths else f"winmil_L{lengths[0]}_k{ks[0]}"
    crit = check_criteria(df, primary) if primary in set(df.variant) else {}
    comparisons = []
    for v in sorted(set(df.variant) - {"rf_baseline"}):
        for terc in ("all", "long"):
            comparisons.append({**ST.paired_wilcoxon(df[df.tercile == terc], v,
                                                     "rf_baseline", "roc_auc"),
                                "tercile": terc})
    comparisons = ST.bonferroni(comparisons)
    RIO.write_summary(METHOD, a.run_id,
                      {"lengths": lengths, "stride": a.stride, "cap": a.cap,
                       "k_values": ks, "aggregators": aggs,
                       "n_estimators": a.n_estimators, "target_fpr": a.target_fpr,
                       "with_predicates": a.with_predicates,
                       "decisions": ["D-1", "D-2", "D-3", "D-6"]},
                      seeds or sorted(fa.seed.unique()),
                      {"primary_variant": primary, "criteria": crit},
                      comparisons)
    print("\n=== §4.3 criteria ===")
    for k_, v in crit.items():
        print(f"  {k_}: {'PASS' if v['pass'] else 'FAIL'}  {v}")


if __name__ == "__main__":
    main()

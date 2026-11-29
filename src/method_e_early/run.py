"""Method E — prefix classification with a fixed model after calibration.

K is selected by family-disjoint validation or inner CV. In the latter case,
calibration is excluded from the entire selection pool. Test samples never
participate in K selection, fitting, or threshold selection. These procedures
need fresh evaluation; historical run metrics do not validate this revision.

Arms share outer folds, feature construction and classifier settings; only the
observed part of the trace differs:

    early   first K calls, K chosen on val          the method
    full    whole trace                             the frozen RF baseline
    randK   K ordered positions sampled from the whole trace
                                                    C-E2 volume control
    randwinK one contiguous K-call window at a random position
    shuffleK permuted first K calls                 report-only controls

    SNAPSHOT=v3 python -m src.method_e_early.run --run-id e_v3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.common import snapshot as SNAP  # noqa: E402
from src.common import folds as F, metrics as M, operating_point as OP  # noqa: E402
from src.common import progress as P, results_io as RIO, stats as ST  # noqa: E402
from src.method_e_early.calibration import (  # noqa: E402
    fit_val_test_scores,
    require_binary_fit_val,
    checked_inner_indices,
)
from src.method_e_early.controls import (  # noqa: E402
    random_contiguous_window,
    random_ordered_subsequence,
    shuffled_prefix,
)
from scripts.dataset.build_token_streams import load as load_tokens  # noqa: E402

METHOD = "method_e_early"
BUDGETS = [16, 32, 64, 128, 256]          # §6 grid, frozen
COVARIATES = os.path.join(REPO_ROOT, "data", "samples_v2_covariates.csv")


def ngram_dict(api) -> dict:
    """Unigram+bigram COUNTS — identical to dropper_gat.baselines."""
    uni, bi = Counter(), Counter()
    for i, a in enumerate(api):
        uni[int(a)] += 1
        if i > 0:
            bi[(int(api[i - 1]), int(a))] += 1
    d = {f"1:{k}": v for k, v in uni.items()}
    d.update({f"2:{a}>{c}": v for (a, c), v in bi.items()})
    return d


def inner_cv_folds(train_sha, family_of, n_inner: int = 5, seed: int = 0):
    """Family-disjoint inner CV over the selection pool, excluding calibration.

    Whole families are dealt round-robin into `n_inner` bins, so no family spans
    an inner train/test boundary — the same invariant the outer CV enforces.
    The caller reserves calibration before passing this pool.
    """
    if n_inner < 2:
        raise ValueError("n_inner must be at least 2")
    rng = np.random.default_rng(seed)
    fams: dict[str, list[str]] = {}
    for sha in train_sha:
        fams.setdefault(family_of.get(sha, "unknown") or "unknown", []).append(sha)
    keys = list(fams)
    if len(keys) < n_inner:
        raise ValueError("Not enough families for the requested inner splits")
    rng.shuffle(keys)
    bins: list[list[str]] = [[] for _ in range(n_inner)]
    for i, k in enumerate(sorted(keys, key=lambda k: -len(fams[k]))):
        bins[i % n_inner].extend(fams[k])       # largest-first keeps bins even
    out = []
    for i in range(n_inner):
        held = set(bins[i])
        out.append((sorted(s for s in train_sha if s not in held), sorted(held)))
    return out


def _fit_score(feats, tr, te, y, seed):
    """Train-only vocabulary, RF 300/balanced — the frozen baseline recipe."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction import DictVectorizer
    vec = DictVectorizer(sparse=True)
    vec.fit([feats[i] for i in tr])
    X = vec.transform(feats)
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 n_jobs=-1, random_state=seed)
    clf.fit(X[tr], y[tr])
    return clf.predict_proba(X[te])[:, 1]


def main(argv=None):
    from sklearn.metrics import roc_auc_score

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--target-fpr", type=float, default=OP.TARGET_FPR_TOTAL)
    ap.add_argument("--select", choices=["val", "inner-cv"], default="val",
                    help="how K is chosen: single val slice (E, §6) or "
                         "family-disjoint inner CV excluding calibration")
    ap.add_argument("--n-inner", type=int, default=5)
    ap.add_argument("--nb-rho", type=float, default=0.25,
                    help="Explicit NB variance approximation; nominal 5-fold ratio")
    a = ap.parse_args(argv)
    if not np.isfinite(a.nb_rho) or a.nb_rho < 0:
        ap.error("--nb-rho must be finite and nonnegative")

    tok = load_tokens(SNAP.path("tokens"))
    meta = pd.read_csv(SNAP.path("meta"))
    lab = pd.read_csv(SNAP.path("labels")).set_index("sha256")
    meta["orig_label"] = meta.sha256.map(lab.label)
    meta["y"] = (meta.orig_label == "dropper").astype(int)
    fa = F.load()
    shas = list(meta.sha256)
    by = {s: i for i, s in enumerate(shas)}
    y, orig, tl = meta.y.values, meta.orig_label.values, meta.trace_len.values
    fam_map = dict(zip(meta.sha256, meta.family.fillna("unknown")))

    # C-E4: realised droppers (delivery chain observed), negatives unchanged
    cov = pd.read_csv(COVARIATES).set_index("sha256")
    realised = np.array([bool(cov.any_chain.get(s, 0)) for s in shas])

    P.log("building n-gram features per budget ...")
    rng = np.random.default_rng(20260816)
    feats = {}
    for b in BUDGETS:
        feats[f"first{b}"] = [ngram_dict(tok["samples"][s]["api"][:b]) for s in shas]
    feats["full"] = [ngram_dict(tok["samples"][s]["api"]) for s in shas]
    for b in BUDGETS:                       # C-E2: same number of observed calls
        arm = []
        for s in shas:
            api = tok["samples"][s]["api"]
            arm.append(ngram_dict(random_ordered_subsequence(api, b, rng)))
        feats[f"rand{b}"] = arm
    # Added before the repair rerun, with an independent fixed stream so the
    # historical randK feature generation remains byte-for-byte unchanged.
    window_rng = np.random.default_rng(20260913)
    for b in BUDGETS:
        feats[f"randwin{b}"] = [ngram_dict(random_contiguous_window(
            tok["samples"][s]["api"], b, window_rng)) for s in shas]
    shuffle_rng = np.random.default_rng(20260920)
    for b in BUDGETS:
        feats[f"shuffle{b}"] = [ngram_dict(shuffled_prefix(
            tok["samples"][s]["api"], b, shuffle_rng)) for s in shas]

    cells = [(int(s), int(f)) for s in sorted(fa.seed.unique())
             for f in sorted(fa.fold.unique())]
    rows, picks, preds = [], [], []
    prog = P.Progress(len(cells), "E/folds")
    for seed, fold in cells:
        tr_sha, te_sha = F.train_test(fa, seed, fold)
        fit_sha, val_sha = OP.family_disjoint_val(tr_sha, fam_map, seed=seed)   # D-6
        fit = np.array([by[s] for s in fit_sha])
        val = np.array([by[s] for s in val_sha])
        te = np.array([by[s] for s in te_sha])
        require_binary_fit_val(y, fit, val, seed, fold)

        # --- select K without ever touching the test fold ---
        best_k, best_auc = None, -1.0
        val_curve = {}
        if a.select == "inner-cv":
            # val is dedicated calibration; all inner selection uses only fit.
            inner = checked_inner_indices(
                inner_cv_folds(fit_sha, fam_map, a.n_inner, seed=seed),
                by, y, fit_sha, val_sha, fam_map, seed, fold,
            )
            for b in BUDGETS:
                aucs = []
                for itr, ite in inner:
                    s_ = _fit_score(feats[f"first{b}"], itr, ite, y, seed)
                    aucs.append(roc_auc_score(y[ite], s_))
                auc = float(np.mean(aucs))
                val_curve[b] = round(auc, 4)
                if auc > best_auc:
                    best_auc, best_k = auc, b
        else:                                  # E (§6): single 15% val slice
            for b in BUDGETS:
                vs = _fit_score(feats[f"first{b}"], fit, val, y, seed)
                auc = roc_auc_score(y[val], vs)
                val_curve[b] = round(float(auc), 4)
                if auc > best_auc:
                    best_auc, best_k = auc, b
        picks.append({"seed": seed, "fold": fold, "K": best_k,
                      "val_auc": round(best_auc, 4), **{f"val@{k}": v
                                                        for k, v in val_curve.items()}})

        # --- arms scored by the same fit-only model; threshold from val ---
        arm_scores = {}
        for arm, key in (("early", f"first{best_k}"), ("full", "full"),
                         ("randK", f"rand{best_k}"),
                         ("randwinK", f"randwin{best_k}"),
                         ("shuffleK", f"shuffle{best_k}")):
            vs, ts = fit_val_test_scores(feats[key], fit, val, te, y, seed)
            thr = OP.threshold_at_fpr(vs, orig[val], a.target_fpr)
            arm_scores[arm] = (ts, thr)
            rows += M.rows_by_tercile(METHOD, arm, seed, fold, y[te],
                                      (ts >= thr).astype(int), ts, orig[te], tl[te],
                                      f"fpr_total@{a.target_fpr}")
            for k, i in enumerate(te):
                preds.append({"variant": arm, "seed": seed, "fold": fold,
                              "sha256": shas[i], "y_true": int(y[i]),
                              "realised": bool(realised[i]),
                              "score": float(ts[k]), "K": best_k,
                              "pred": int(ts[k] >= thr), "threshold": float(thr),
                              "orig_label": str(orig[i])})
        prog.step(f"s{seed}f{fold} K={best_k} "
                  f"early={roc_auc_score(y[te], arm_scores['early'][0]):.3f}")
    prog.done()

    run_dir = RIO.run_dir(METHOD, a.run_id)
    RIO.write_folds(rows, METHOD, a.run_id)
    pd.DataFrame(picks).to_csv(os.path.join(run_dir, "budget_selection.csv"), index=False)
    pdf = pd.DataFrame(preds)
    pdf.to_csv(os.path.join(run_dir, "predictions.csv"), index=False)

    # ------------------------- criteria -------------------------
    df = pd.DataFrame(rows)
    df = df[df.tercile == "all"]
    piv = df.pivot_table(index=["seed", "fold"], columns="variant", values="roc_auc")

    def contrast(a_, b_):
        d = (piv[a_] - piv[b_]).values
        return {"delta": float(d.mean()), "wins": int((d > 0).sum()),
                "n": int(len(d)),
                "p_nb": float(ST.nadeau_bengio(d, rho=a.nb_rho,
                                               alternative="two-sided")),
                "alternative": "two-sided", "rho": a.nb_rho}

    c1, c2 = contrast("early", "full"), contrast("early", "randK")
    c_window = contrast("early", "randwinK")
    c_shuffle = contrast("early", "shuffleK")
    ks = pd.DataFrame(picks).K
    crit = {
        "C-E1_vs_full": {**c1, "mean_early": round(float(piv["early"].mean()), 4),
                         "mean_full": round(float(piv["full"].mean()), 4),
                         "pass": bool(piv["early"].mean() > piv["full"].mean()
                                      and c1["p_nb"] < 0.05)},
        "C-E2_earliness": {**c2, "mean_randK": round(float(piv["randK"].mean()), 4),
                           "pass": bool(c2["delta"] > 0 and c2["p_nb"] < 0.05)},
        "C-E3_budget": {"median_K": float(ks.median()),
                        "K_distribution": ks.value_counts().sort_index().to_dict(),
                        "pass": bool(ks.median() <= 64)},
        "diagnostic_random_contiguous_window": {
            **c_window,
            "mean_randwinK": round(float(piv["randwinK"].mean()), 4),
            "status": "report_only; not part of frozen C-E1--C-E4",
        },
        "diagnostic_shuffled_prefix": {
            **c_shuffle,
            "mean_shuffleK": float(piv["shuffleK"].mean()),
            "status": "report_only; not part of frozen C-E1--C-E4",
        },
    }

    # C-E4: positives restricted to realised droppers, negatives unchanged
    r4 = {}
    for arm in ("early", "full"):
        sub = pdf[(pdf.variant == arm) & ((pdf.y_true == 0) | pdf.realised)]
        aucs = {(s, f): roc_auc_score(g.y_true, g.score)
                for (s, f), g in sub.groupby(["seed", "fold"])
                if g.y_true.nunique() == 2}
        r4[arm] = aucs
    common = sorted(set(r4["early"]) & set(r4["full"]))
    d4 = np.array([r4["early"][k] - r4["full"][k] for k in common])
    crit["C-E4_realised"] = {
        "mean_early": round(float(np.mean([r4["early"][k] for k in common])), 4),
        "mean_full": round(float(np.mean([r4["full"][k] for k in common])), 4),
        "delta": round(float(d4.mean()), 4), "wins": int((d4 > 0).sum()),
        "n": len(common),
        "p_nb": float(ST.nadeau_bengio(d4, rho=a.nb_rho, alternative="two-sided")),
        "pass": bool(d4.mean() > 0)}          # directional, per §6

    RIO.write_summary(METHOD, a.run_id, vars(a), sorted(fa.seed.unique()),
                      {"criteria": crit, "budgets": BUDGETS,
                       "procedure_revision": "2026-09-20-calibration-held-out",
                       "random_control_seeds": {"randK": 20260816,
                                                "randwinK": 20260913,
                                                "shuffleK": 20260920},
                       "control_repeats": 1, "nb_alternative": "two-sided"}, [])
    with open(os.path.join(run_dir, "criteria_e.json"), "w") as fh:
        json.dump(crit, fh, indent=1)
    print(json.dumps(crit, indent=1))


if __name__ == "__main__":
    main()

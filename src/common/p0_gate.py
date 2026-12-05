"""P0.1 / P0.2 — the blocking Phase-0 gate (§1.2).

    python -m src.common.p0_gate --p01          # export folds_v2.json (no training)
    python -m src.common.p0_gate --p02          # reproduce the RF baseline (TRAINS)
    python -m src.common.p0_gate --p02 --from-frozen   # target check only, no training

NOTHING in Phase 1+ may run until `--p02` prints PASS.

P0.2 reproduces the RF n-gram baseline on the recovered folds and checks it
against ROC-AUC 0.685 +/- 0.010 and FPR 0.250 +/- 0.020. RF is bit-for-bit
reproducible on a fixed machine (see `run_experiments._set_seed`), so the
tolerance is slack, not noise budget: a drift of 0.010 in RF would mean the
folds, the labels or the vectoriser changed, and every downstream paired test
would be comparing against a different baseline than the chapter reports.

`--from-frozen` recomputes the target from the committed OOF scores in
`runs/results_final/predictions.csv` without training anything. It establishes
what the number IS; it does not establish that we can REPRODUCE it, so it does
not satisfy P0.2 on its own.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.common import folds as F  # noqa: E402

# §1.2 gate thresholds — PENDING CONFIRMATION (Q-P02 in QUESTIONS_v1.md).
TARGET_ROC, TOL_ROC = 0.685, 0.010
TARGET_FPR, TOL_FPR = 0.250, 0.020

# Cheapest source that still supports the RF path: the precached pickle carries
# `_fi_ngram` per sample, so `baselines.random_forest_ngrams` never walks a raw
# trace. 151 MB instead of 6.5 GB. Confirm which of the two is the adjudicated
# arm before relying on it (Q-D2).
SAMPLES_CACHED = os.path.join(REPO_ROOT, "data", "samples_full_cached.pkl")
SAMPLES_FULL = os.path.join(REPO_ROOT, "data", "samples_full.pkl")
LABELS_ADJUDICATED = os.path.join(REPO_ROOT, "data", "labels_final.csv")


def p01(out: str = F.FOLDS_JSON) -> dict:
    hdr = F.export(out)
    print(f"[P0.1] wrote {os.path.relpath(out, REPO_ROOT)}")
    print(f"[P0.1] {hdr['n_samples']} samples x {hdr['n_seeds']} seeds, "
          f"verification={hdr['verification']}")
    print("[P0.1] PASS" if hdr["verification"]["exact"] else "[P0.1] FAIL")
    return hdr


def p02_from_frozen(pred_csv: str = F.PREDICTIONS_ADJUDICATED) -> dict:
    """Recompute the RF reference from committed OOF scores. No training."""
    from sklearn.metrics import roc_auc_score
    p = pd.read_csv(pred_csv)
    rf = p[p.model == "rf"]
    rows = []
    for (s, f), g in rf.groupby(["seed", "fold"]):
        tn = int(((g.y_pred == 0) & (g.y_true == 0)).sum())
        fp = int(((g.y_pred == 1) & (g.y_true == 0)).sum())
        rows.append({"seed": s, "fold": f,
                     "roc_auc": roc_auc_score(g.y_true, g.score),
                     "fpr": fp / (fp + tn) if (fp + tn) else np.nan})
    d = pd.DataFrame(rows)
    return _verdict(d, source=os.path.relpath(pred_csv, REPO_ROOT), trained=False)


def p02(samples_pkl: str = SAMPLES_CACHED, labels: str = LABELS_ADJUDICATED,
        limit_folds: int | None = None) -> dict:
    """Retrain the RF baseline on the recovered folds. THIS TRAINS."""
    from sklearn.metrics import roc_auc_score
    from dropper_gat import baselines, graphs
    from dropper_gat.run_experiments import _apply_label_override

    print(f"[P0.2] loading {os.path.relpath(samples_pkl, REPO_ROOT)} ...", flush=True)
    t0 = time.time()
    samples = graphs.load_samples(samples_pkl)
    print(f"[P0.2] {len(samples)} samples in {time.time()-t0:.0f}s", flush=True)
    if labels:
        _apply_label_override(samples, labels)

    fa = F.load() if os.path.exists(F.FOLDS_JSON) else F.folds_from_replay()
    idx_of = {s["sha256"]: i for i, s in enumerate(samples)}
    label_map = graphs.default_label_map(binary=True)

    rows = []
    cells = [(s, f) for s in sorted(fa.seed.unique()) for f in sorted(fa.fold.unique())]
    for n, (seed, fold) in enumerate(cells[:limit_folds] if limit_folds else cells, 1):
        tr_sha, te_sha = F.train_test(fa, seed, fold)
        tr = np.array([idx_of[s] for s in tr_sha])
        te = np.array([idx_of[s] for s in te_sha])
        t = time.time()
        # seed=fold reproduces the n=2004 run's RF seeding exactly
        # (`run_experiments.py`: random_forest_ngrams(..., seed=fold)).
        y, pred, score = baselines.random_forest_ngrams(samples, tr, te, label_map, seed=fold)
        tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        rows.append({"seed": seed, "fold": fold,
                     "roc_auc": roc_auc_score(y, score),
                     "fpr": fp / (fp + tn) if (fp + tn) else np.nan})
        print(f"[P0.2] {n}/{len(cells)} seed={seed} fold={fold} "
              f"ROC={rows[-1]['roc_auc']:.4f} FPR={rows[-1]['fpr']:.4f} "
              f"({time.time()-t:.0f}s)", flush=True)
    return _verdict(pd.DataFrame(rows),
                    source=os.path.relpath(samples_pkl, REPO_ROOT), trained=True)


def _verdict(d: pd.DataFrame, source: str, trained: bool) -> dict:
    roc, fpr = d.roc_auc.mean(), d.fpr.mean()
    ok_roc = abs(roc - TARGET_ROC) <= TOL_ROC
    ok_fpr = abs(fpr - TARGET_FPR) <= TOL_FPR
    res = {
        "source": source, "trained": trained, "n_folds": int(len(d)),
        "roc_auc_mean": float(roc), "roc_auc_target": TARGET_ROC, "roc_auc_ok": bool(ok_roc),
        "fpr_mean": float(fpr), "fpr_target": TARGET_FPR, "fpr_ok": bool(ok_fpr),
        "pass": bool(ok_roc and ok_fpr and trained),
    }
    print(json.dumps(res, indent=2))
    print(f"[P0.2] {'PASS' if res['pass'] else 'NOT SATISFIED'}"
          + ("" if trained else "  (target established only — no training performed)"))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase-0 blocking gate (SPEC §1.2)")
    ap.add_argument("--p01", action="store_true", help="export folds_v2.json (no training)")
    ap.add_argument("--p02", action="store_true", help="RF baseline sanity gate")
    ap.add_argument("--from-frozen", action="store_true",
                    help="P0.2 target from committed OOF scores; trains nothing")
    ap.add_argument("--samples", default=SAMPLES_CACHED)
    ap.add_argument("--labels", default=LABELS_ADJUDICATED)
    ap.add_argument("--limit-folds", type=int, default=None,
                    help="smoke-test on the first N cells instead of all 25")
    a = ap.parse_args(argv)
    if not (a.p01 or a.p02):
        ap.error("pass --p01 and/or --p02")
    if a.p01:
        p01()
    if a.p02:
        p02_from_frozen() if a.from_frozen else p02(a.samples, a.labels, a.limit_folds)


if __name__ == "__main__":
    main()

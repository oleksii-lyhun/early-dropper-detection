"""C-B2 (§3.4) and the §3.3 seed-3 breakout — the two §3 items no script computed.

    python -m src.method_b_trustnet.criteria --run-id b_main

Two gaps this closes.

C-B2 ("recall >= 0.9x centralised RF, FPR <= 1.1x") was quoted in
`docs/repair/SUMMARY_v1.md` but produced by no code and absent from every
`summary.json`, so the number could not be reproduced or checked. It is
computed here against the SAME comparator and the SAME operating point the
rest of the repair uses: the frozen RF OOF scores calibrated to FPR_total
= 0.10 on a family-disjoint validation slice (D-6), which is exactly
`method_c_winmil.run.rf_rows`. Reusing that function rather than
re-deriving it is deliberate — a second implementation of "the centralised
RF" is a second chance to disagree with chapter V.

§3.3 asks for seed 3 on its own row: the frozen chapter records it as a
degenerate split on which every model fails, so folding it into a 5-seed
mean hides a known pathology inside the average. Both the pooled and the
seed-3-excluded figures are emitted, so the effect of the exclusion is
visible instead of assumed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.common import progress as P, results_io as RIO  # noqa: E402

METHOD = "method_b_trustnet"
RECALL_MIN_RATIO = 0.90      # §3.4 C-B2
FPR_MAX_RATIO = 1.10         # §3.4 C-B2
DEGENERATE_SEED = 3          # §3.3


def centralised_rf(target_fpr: float) -> pd.DataFrame:
    """The centralised comparator: frozen RF OOF, §1.4 calibration, per (seed, fold)."""
    from src.method_c_winmil import run as CR
    meta = pd.read_csv(os.path.join(REPO_ROOT, "data", "frozen_run_meta.csv"))
    lab = pd.read_csv(os.path.join(REPO_ROOT, "data", "labels_final.csv")
                      ).set_index("sha256")
    meta["orig_label"] = meta.sha256.map(lab.label)
    meta["y"] = (meta.orig_label == "dropper").astype(int)
    rows = CR.rf_rows(meta, target_fpr)
    d = pd.DataFrame(rows)
    return d[d.tercile == "all"][["seed", "fold", "recall", "fpr_total"]]


def c_b2(df: pd.DataFrame, rf: pd.DataFrame, variant_prefix: str,
         drop_seed3: bool) -> dict:
    """Recall and FPR of each scenario against the centralised RF, per §3.4.

    THE COMPARATOR MUST BE FOLD-MATCHED. B encodes the MC stream into `fold`
    as fold*100 + stream and was run on fold 0 only, so its test set is fold 0
    of each seed. Fold 0 is not a typical fold for the RF -- recall 0.4536 and
    FPR 0.3003 there against 0.3292 / 0.1413 averaged over all 25 cells.
    Dividing B's fold-0 numbers by the RF's 25-fold average therefore flatters
    B's recall and penalises its FPR, and it inverts BOTH halves of C-B2. The
    base folds are recovered from the data rather than assumed.
    """
    a = df[df.tercile == "all"].copy()
    if drop_seed3:
        a = a[a.seed != DEGENERATE_SEED]
    base_folds = sorted({int(f) // 100 for f in a.fold.unique()})
    rf_m = rf[rf.fold.isin(base_folds)]
    out = {"_comparator_folds": base_folds}
    for v in sorted(x for x in a.variant.unique() if x.startswith(variant_prefix)):
        g = a[a.variant == v]
        seeds = sorted(g.seed.unique())
        ref = rf_m[rf_m.seed.isin(seeds)]
        if not len(ref):
            continue
        rec, fpr = float(g.recall.mean()), float(g.fpr_total.mean())
        rec_rf, fpr_rf = float(ref.recall.mean()), float(ref.fpr_total.mean())
        rr = rec / rec_rf if rec_rf else np.nan
        fr = fpr / fpr_rf if fpr_rf else np.nan
        out[v] = {
            "recall": rec, "recall_rf": rec_rf, "recall_ratio": rr,
            "fpr": fpr, "fpr_rf": fpr_rf, "fpr_ratio": fr,
            "recall_ok": bool(rr >= RECALL_MIN_RATIO),
            "fpr_ok": bool(fr <= FPR_MAX_RATIO),
            "pass": bool(rr >= RECALL_MIN_RATIO and fr <= FPR_MAX_RATIO),
        }
    return out


def seed_breakout(df: pd.DataFrame, variant_prefix: str) -> dict:
    """§3.3: seed 3 on its own row, next to the other four."""
    a = df[df.tercile == "all"]
    a = a[a.variant.str.startswith(variant_prefix)]
    out = {}
    for v in sorted(a.variant.unique()):
        g = a[a.variant == v]
        s3 = g[g.seed == DEGENERATE_SEED]
        rest = g[g.seed != DEGENERATE_SEED]
        out[v] = {
            "seed3_roc_auc": float(s3.roc_auc.mean()) if len(s3) else np.nan,
            "seed3_recall": float(s3.recall.mean()) if len(s3) else np.nan,
            "others_roc_auc": float(rest.roc_auc.mean()) if len(rest) else np.nan,
            "others_recall": float(rest.recall.mean()) if len(rest) else np.nan,
            "delta_roc_auc": (float(s3.roc_auc.mean() - rest.roc_auc.mean())
                              if len(s3) and len(rest) else np.nan),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="C-B2 and the §3.3 seed-3 breakout")
    ap.add_argument("--run-id", default="b_main")
    ap.add_argument("--variant-prefix", default="trustnet_")
    ap.add_argument("--target-fpr", type=float, default=0.10)
    a = ap.parse_args(argv)

    df = RIO.read_folds(METHOD, a.run_id)
    P.log("C-B2: building the centralised RF comparator (frozen OOF, D-6 calibration)")
    rf = centralised_rf(a.target_fpr)

    res = {
        "run_id": a.run_id,
        "comparator": "centralised RF, frozen OOF scores, FPR_total=0.10 on a "
                      "family-disjoint validation slice (D-6) — the same rows "
                      "method_c_winmil.run.rf_rows produces",
        "C_B2_thresholds": {"recall_min_ratio": RECALL_MIN_RATIO,
                            "fpr_max_ratio": FPR_MAX_RATIO},
        "C_B2_all_seeds": c_b2(df, rf, a.variant_prefix, drop_seed3=False),
        "C_B2_excluding_seed3": c_b2(df, rf, a.variant_prefix, drop_seed3=True),
        "seed3_breakout": seed_breakout(df, a.variant_prefix),
        "note_seed3": "§3.3 records seed 3 as a degenerate split; both pooled and "
                      "seed-3-excluded figures are given so the exclusion's effect "
                      "is visible rather than assumed",
    }
    cells = [v for k, v in res["C_B2_all_seeds"].items() if not k.startswith("_")]
    res["C_B2_verdict"] = "PASS" if any(v["pass"] for v in cells) else "FAIL"
    res["C_B2_which_half_fails"] = {
        "recall_ok_cells": sum(v["recall_ok"] for v in cells),
        "fpr_ok_cells": sum(v["fpr_ok"] for v in cells),
        "n_cells": len(cells),
    }
    # The unmatched comparison is emitted too, because docs/repair/SUMMARY_v1.md
    # was written from it and the correction has to be checkable, not asserted.
    rf_all = rf
    unmatched = {}
    a_all = df[df.tercile == "all"]
    for v in sorted(x for x in a_all.variant.unique() if x.startswith(a.variant_prefix)):
        g = a_all[a_all.variant == v]
        unmatched[v] = {
            "recall_ratio": float(g.recall.mean() / rf_all.recall.mean()),
            "fpr_ratio": float(g.fpr_total.mean() / rf_all.fpr_total.mean()),
        }
    res["C_B2_unmatched_25fold_rf_SUPERSEDED"] = {
        "why": "B ran fold 0 only; this divides by the RF averaged over all 25 "
               "cells. It is the calculation behind SUMMARY_v1's 0.93-1.03x "
               "recall and 1.40-1.85x FPR, and it is wrong -- kept so the "
               "correction can be verified.",
        "ratios": unmatched,
    }

    out = os.path.join(RIO.run_dir(METHOD, a.run_id), "criteria_b2_seed3.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    P.log(f"wrote {os.path.relpath(out, REPO_ROOT)}")


if __name__ == "__main__":
    main()

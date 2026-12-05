"""H2 degradation evaluation: paired clean-vs-obfuscated robustness.

Consumes the clean samples pkl, the obfuscated-twins samples pkl, and
h2_manifest.csv (from h2_pairing.py). Produces the pre-registered H2 numbers:

  * ROC-AUC / PR-AUC on (a) clean test, (b) obf test, (c) mixed.
  * degradation = clean - obf, PAIRED across family-disjoint folds (mean +/- 95% CI).
  * paired verdict-flip rate and mean dropper-score change (same sample, clean vs
    its obf twin).
  * the comparison that IS the H2 thesis: degradation(behavioral GAT) vs
    degradation(STATIC baseline). The behavioral detector should degrade LESS.

LEAKAGE GUARD: folds are family-disjoint on the CLEAN family. An obf twin is only
ever a TEST item, in the fold where its clean parent's family is held out — so the
model never trained on that family in either clean or obf form.

STATIC-BASELINE BOUNDARY (important, do not fudge):
  The plan compares against a STATIC-feature baseline (PE header/imports/EMBER-like).
  The repo's random_forest_ngrams is BEHAVIORAL (API n-grams) — using it as the
  "static baseline" would invalidate the H2 claim. So:
    - provide a real static extractor via --static-module (see static_features stub),
    - OR run without it: the script then reports ONLY the behavioral degradation and
      explicitly marks the baseline comparison as NOT DONE. It will not silently
      substitute a behavioral RF and call it static.
"""
import argparse
import importlib
import os
from types import SimpleNamespace

import numpy as np


# --------------------------- pure helpers (self-testable) ---------------------------

def auc_pair(y_true, scores):
    """(roc_auc, pr_auc) or (nan, nan) if a single class."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y_true, scores)), float(average_precision_score(y_true, scores))


def paired_flip(clean_by_sha, obf_by_parent, threshold=0.5):
    """Per-sample clean vs obf change for samples present in BOTH.

    clean_by_sha:   {clean_sha: score}
    obf_by_parent:  {clean_sha (parent): score of its obf twin}
    Returns dict with flip_rate (verdict crossed `threshold`), mean signed score
    delta (obf - clean), and n paired. Verdict-flip is the headline paired metric.
    """
    shared = sorted(set(clean_by_sha) & set(obf_by_parent))
    if not shared:
        return dict(n=0, flip_rate=float("nan"), mean_delta=float("nan"))
    flips, deltas = 0, []
    for sha in shared:
        c, o = clean_by_sha[sha], obf_by_parent[sha]
        if (c >= threshold) != (o >= threshold):
            flips += 1
        deltas.append(o - c)
    return dict(n=len(shared), flip_rate=flips / len(shared),
                mean_delta=float(np.mean(deltas)))


def agg_ci(vals):
    """mean +/- 95% CI over folds, ignoring nans."""
    v = np.asarray([x for x in vals if x == x], float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return (float(v.mean()), float(ci))


def h2_verdict(beh_deg, beh_ci, static_deg, noise_threshold):
    """Pre-registered H2 decision (Experiment_Plan Sec. 2).

    PASS requires: behavioral degradation is small (<= noise_threshold, i.e. inside
    Exp-1 ROC-AUC CI half-width) AND meaningfully less than the static baseline's.
    """
    small = (beh_deg <= noise_threshold) if beh_deg == beh_deg else False
    if static_deg != static_deg:  # no valid static baseline run
        return dict(behavioral_small=small, beats_static="NOT_DONE",
                    verdict="INCOMPLETE: static baseline not run")
    beats = static_deg - beh_deg > beh_ci  # margin exceeds behavioral noise
    verdict = "H2-PASS" if (small and beats) else "H2-FAIL"
    return dict(behavioral_small=small, beats_static=bool(beats), verdict=verdict)


def h2_verdict_paired(beh_deg_p, beh_ci_p, static_deg_p, noise_threshold):
    """SPEC v2 §3.1a (Amendment 4, frozen 2026-08-17): the same decision as
    `h2_verdict`, on the PAIRED degradation — clean parents vs their own twins,
    the same binaries in both forms, so subset composition cancels.

    Thresholds are unchanged from §3.1; only the metric fed in differs. The
    amendment discloses in full that it was written AFTER its numbers were seen,
    so a pass here is confirmatory on the same data, not an independent test.
    `h2_verdict` (unpaired) is neither redefined nor superseded.
    """
    small = (beh_deg_p <= noise_threshold) if beh_deg_p == beh_deg_p else False
    if static_deg_p != static_deg_p:
        return dict(behavioral_small=small, beats_static="NOT_DONE",
                    verdict="INCOMPLETE: static paired arm not run")
    beats = static_deg_p - beh_deg_p > beh_ci_p
    return dict(behavioral_small=small, beats_static=bool(beats),
                verdict="H2p-PASS" if (small and beats) else "H2p-FAIL")


# --------------------------- data joining ---------------------------

def build_pairs(clean_samples, obf_samples, manifest_rows):
    """Attach each obf sample to its clean parent's FAMILY (for leakage-safe folds).

    Returns: obf_family (parallel to obf_samples), parent_sha (parallel), and the
    clean family list. Obf samples whose parent isn't found are dropped (logged).
    """
    parent_of = {r["obf_sha256"]: r["clean_sha256"]
                 for r in manifest_rows if r.get("obf_sha256")}
    clean_fam = {s["sha256"]: s["family"] for s in clean_samples}
    obf_family, parent_sha, keep = [], [], []
    dropped = 0
    for i, s in enumerate(obf_samples):
        psha = parent_of.get(s["sha256"])
        fam = clean_fam.get(psha) if psha else None
        if fam is None:
            dropped += 1
            continue
        obf_family.append(fam); parent_sha.append(psha); keep.append(i)
    if dropped:
        print(f"[pairs] dropped {dropped} obf sample(s) with no resolvable clean parent")
    return keep, obf_family, parent_sha


# --------------------------- torch eval (lazy) ---------------------------

def _args_ns(**kw):
    base = dict(batch_size=32, hidden=64, heads=8, dropout=0.4, epochs=100, lr=1e-3)
    base.update(kw)
    return SimpleNamespace(**base)


def _train_clean_and_predict(clean_samples, clean_tr, clean_te, obf_samples,
                             obf_te_idx, label_map, args, device):
    """Train GAT on clean_tr, return (clean_test y/p/s, obf_test y/p/s) using one vocab."""
    from . import graphs, splits
    from .models import GATNet
    from .train_gnn import _train_one
    from .run_experiments import _class_weight, _set_seed, _seed_for
    from torch_geometric.loader import DataLoader
    import torch

    _set_seed(_seed_for(getattr(args, "_seed", 0), getattr(args, "_fold", 0), "h2_gat"))
    tr2, va = splits.holdout_val(clean_tr, frac=0.15, seed=0)
    vocab = graphs.build_vocab(clean_samples, tr2)
    num_apis = max(vocab.values()) if vocab else 1
    clean_data, _ = graphs.make_pyg_dataset(clean_samples, vocab, label_map)
    obf_data, _ = graphs.make_pyg_dataset(obf_samples, vocab, label_map)

    def loader(data, idx, shuffle=False):
        return DataLoader([data[i] for i in idx], batch_size=args.batch_size, shuffle=shuffle)

    model = GATNet(graphs.NODE_FEATURE_DIM, num_apis, num_classes=2, hidden=args.hidden,
                   heads=args.heads, dropout=args.dropout,
                   edge_dim=graphs.EDGE_FEATURE_DIM).to(device)
    cw = _class_weight(clean_samples, tr2, label_map, device)
    model = _train_one(model, loader(clean_data, tr2, True), loader(clean_data, va),
                       device, args.epochs, args.lr, cw)

    def predict(data, idx):
        from .train_gnn import _predict
        return _predict(model, loader(data, idx), device)

    return predict(clean_data, clean_te), predict(obf_data, obf_te_idx)


def run(args):
    import torch
    from . import graphs, splits
    from .h2_pairing import load_manifest

    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"
    label_map = graphs.default_label_map(binary=True)
    clean = graphs.load_samples(args.clean_samples)
    obf = graphs.load_samples(args.obf_samples)
    manifest = load_manifest(args.manifest)

    keep, obf_family, parent_sha = build_pairs(clean, obf, manifest)
    obf = [obf[i] for i in keep]  # only resolvable twins
    obf_family = np.array(obf_family); parent_sha = np.array(parent_sha)

    import pandas as pd
    clean_meta = pd.DataFrame([{"sha256": s["sha256"], "label": s["label"],
                                "family": s["family"], "first_seen": s["first_seen"]}
                               for s in clean])

    static_mod = importlib.import_module(args.static_module) if args.static_module else None
    if static_mod is None:
        print("\n*** STATIC BASELINE NOT PROVIDED ***\n"
              "Reporting behavioral degradation only. The behavioral-vs-static\n"
              "comparison (the actual H2 thesis) is marked NOT_DONE. Wire a real\n"
              "static-feature extractor via --static-module to complete it.\n")

    beh_deg, beh_flip, beh_delta, static_deg = [], [], [], []

    # The CAPE store never held the whole corpus, so a few samples have no bytes.
    # Restricting BOTH arms to the same resolvable subset keeps the comparison
    # honest; the alternative (static silently sees fewer samples) would not be.
    keep_mask = None
    if static_mod is not None and getattr(args, "require_bytes", False):
        have = static_mod.resolvable([s["sha256"] for s in clean])
        keep_mask = np.array([s["sha256"] in have for s in clean])
        n_drop = int((~keep_mask).sum())
        have_o = static_mod.resolvable([s["sha256"] for s in obf])
        keep_obf = np.array([s["sha256"] in have_o for s in obf])
        print(f"[bytes] clean: {int(keep_mask.sum())}/{len(clean)} resolvable "
              f"({n_drop} dropped from BOTH arms); "
              f"obf: {int(keep_obf.sum())}/{len(obf)}")
        if not keep_obf.all():
            raise SystemExit("packed twins missing bytes — the static arm cannot "
                             "score them; recover them before running")

    fold_rows = []
    for seed in range(args.seeds):
        for fold, (tr, te) in enumerate(splits.family_disjoint_kfold(clean_meta, k=args.kfold, seed=seed)):
            if keep_mask is not None:
                tr = np.asarray([i for i in tr if keep_mask[i]])
                te = np.asarray([i for i in te if keep_mask[i]])
            test_fams = set(clean_meta.iloc[te]["family"].values)
            obf_te = [j for j, f in enumerate(obf_family) if f in test_fams]
            if len(tr) < 4 or len(te) < 1 or not obf_te:
                continue
            fold_args = _args_ns(**vars(args)); fold_args._seed = seed; fold_args._fold = fold
            (yc, pc, sc), (yo, po, so) = _train_clean_and_predict(
                clean, tr, te, obf, obf_te, label_map, fold_args, device)
            roc_c, _ = auc_pair(yc, sc)
            roc_o, _ = auc_pair(yo, so)
            if roc_c == roc_c and roc_o == roc_o:
                beh_deg.append(roc_c - roc_o)
            # paired flip/delta: clean test sample sha -> score, obf twin parent -> score
            clean_by_sha = {clean[i]["sha256"]: s for i, s in zip(te, sc)}
            obf_by_parent = {parent_sha[j]: s for j, s in zip(obf_te, so)}
            pf = paired_flip(clean_by_sha, obf_by_parent)
            beh_flip.append(pf["flip_rate"]); beh_delta.append(pf["mean_delta"])

            # PAIRED arm. `beh_deg` above differences two DIFFERENT sample sets:
            # the whole clean test fold against the twin subset. Whatever makes
            # the packable subset harder (or easier) than the fold at large is
            # therefore charged to "packing". The twin's clean parent is
            # necessarily in this same test split — the guard picks twins whose
            # clean family is held out — so the identical binaries can be scored
            # in both forms and the subset effect cancels. Reported, not gated:
            # the frozen verdict still runs on `beh_deg`.
            has_par = np.array([parent_sha[j] in clean_by_sha for j in obf_te])
            roc_p = float("nan")
            if has_par.any():
                s_par = np.array([clean_by_sha[parent_sha[j]] for j in obf_te
                                  if parent_sha[j] in clean_by_sha])
                roc_p, _ = auc_pair(np.asarray(yo)[has_par], s_par)

            row = {"seed": seed, "fold": fold, "n_clean_test": len(te),
                   "n_obf_test": len(obf_te), "beh_clean_auc": roc_c,
                   "beh_obf_auc": roc_o, "beh_deg": roc_c - roc_o,
                   "beh_parents_auc": roc_p, "n_parents": int(has_par.sum()),
                   "beh_deg_paired": roc_p - roc_o,
                   "flip_rate": pf["flip_rate"], "mean_delta": pf["mean_delta"],
                   "n_paired": pf["n"]}
            if static_mod is not None:
                yc2, sc2 = static_mod.predict(clean, tr, te, label_map, seed=fold)
                yo2, so2 = static_mod.predict_cross(clean, tr, obf, obf_te, label_map, seed=fold)
                rc, _ = auc_pair(yc2, sc2); ro, _ = auc_pair(yo2, so2)
                if rc == rc and ro == ro:
                    static_deg.append(rc - ro)
                row.update(static_clean_auc=rc, static_obf_auc=ro, static_deg=rc - ro)
                st_by_sha = {clean[i]["sha256"]: v for i, v in zip(te, sc2)}
                hp = np.array([parent_sha[j] in st_by_sha for j in obf_te])
                if hp.any():
                    sp = np.array([st_by_sha[parent_sha[j]] for j in obf_te
                                   if parent_sha[j] in st_by_sha])
                    rpz, _ = auc_pair(np.asarray(yo2)[hp], sp)
                    row.update(static_parents_auc=rpz, static_deg_paired=rpz - ro)
            fold_rows.append(row)
            print(f"[h2] seed={seed} fold={fold}: clean_auc={roc_c:.3f} "
                  f"obf_auc={roc_o:.3f} flip={pf['flip_rate']:.2f}"
                  + (f" | static {row['static_clean_auc']:.3f}->{row['static_obf_auc']:.3f}"
                     if static_mod is not None else ""), flush=True)

    bd, bd_ci = agg_ci(beh_deg)
    sd, sd_ci = agg_ci(static_deg)
    flip, flip_ci = agg_ci(beh_flip)
    delta, delta_ci = agg_ci(beh_delta)
    verdict = h2_verdict(bd, bd_ci, sd, args.noise_threshold)

    print("\n================ H2 RESULTS ================")
    print(f"behavioral (GAT) ROC-AUC degradation : {bd:+.3f} +/- {bd_ci:.3f}")
    print(f"  paired verdict-flip rate           : {flip:.3f} +/- {flip_ci:.3f}")
    print(f"  mean dropper-score delta (obf-clean): {delta:+.3f} +/- {delta_ci:.3f}")
    if static_deg:
        print(f"static baseline ROC-AUC degradation  : {sd:+.3f} +/- {sd_ci:.3f}")
    else:
        print("static baseline                      : NOT_DONE (no --static-module)")
    print(f"noise threshold (Exp-1 CI half-width): {args.noise_threshold}")
    print(f"behavioral degradation small         : {verdict['behavioral_small']}")
    print(f"beats static baseline                : {verdict['beats_static']}")
    print(f"VERDICT                              : {verdict['verdict']}")
    packers = sorted({r.get("packer") for r in manifest if r.get("packer")})
    print(f"scope: packers present in manifest only — NOT robustness to all obfuscation.")
    print(f"scope: packers in this manifest = {packers}")

    if getattr(args, "out_dir", None):
        import json
        os.makedirs(args.out_dir, exist_ok=True)
        pd.DataFrame(fold_rows).to_csv(
            os.path.join(args.out_dir, "h2_folds.csv"), index=False)
        summary = {
            "n_clean": len(clean), "n_obf_paired": len(obf),
            "seeds": args.seeds, "kfold": args.kfold, "cells": len(fold_rows),
            "packers": packers,
            "noise_threshold": args.noise_threshold,
            "behavioral_paired": {
                "degradation": float(pd.DataFrame(fold_rows).beh_deg_paired.dropna().mean())
                if fold_rows else float("nan"),
                "n": int(pd.DataFrame(fold_rows).beh_deg_paired.notna().sum())
                if fold_rows else 0,
                "note": "parents vs twins — same binaries; cancels subset composition"},
            "behavioral": {"degradation": bd, "ci95": bd_ci,
                           "flip_rate": flip, "flip_ci95": flip_ci,
                           "mean_score_delta": delta, "delta_ci95": delta_ci},
            "static": ({"degradation": sd, "ci95": sd_ci, "n": len(static_deg)}
                       if static_deg else None),
            "verdict": verdict,
        }
        with open(os.path.join(args.out_dir, "h2_summary.json"), "w") as fh:
            json.dump(summary, fh, indent=1)
        print(f"\nartifacts -> {args.out_dir}/{{h2_folds.csv,h2_summary.json}}")


def _self_test():
    """Exercise the pure pairing/aggregation logic without torch."""
    fp = paired_flip({"a": 0.9, "b": 0.8, "c": 0.2}, {"a": 0.3, "b": 0.7, "d": 0.1})
    assert fp["n"] == 2, fp
    assert abs(fp["flip_rate"] - 0.5) < 1e-9, fp           # 'a' flips, 'b' doesn't
    assert abs(fp["mean_delta"] - ((0.3 - 0.9) + (0.7 - 0.8)) / 2) < 1e-9, fp
    m, ci = agg_ci([0.1, 0.2, 0.3]); assert abs(m - 0.2) < 1e-9
    v = h2_verdict(0.02, 0.01, 0.10, 0.05)
    assert v["verdict"] == "H2-PASS", v
    v2 = h2_verdict(0.02, 0.01, float("nan"), 0.05)
    assert v2["verdict"].startswith("INCOMPLETE"), v2
    v3 = h2_verdict(0.09, 0.01, 0.10, 0.05)               # behavioral not small
    assert v3["verdict"] == "H2-FAIL", v3
    p1 = h2_verdict_paired(-0.06, 0.05, 0.02, 0.0557)     # small AND beats static
    assert p1["verdict"] == "H2p-PASS", p1
    p2 = h2_verdict_paired(0.13, 0.06, 0.02, 0.0557)      # degrades past the bar
    assert p2["verdict"] == "H2p-FAIL", p2
    p3 = h2_verdict_paired(-0.06, 0.50, 0.02, 0.0557)     # margin inside noise
    assert p3["verdict"] == "H2p-FAIL", p3
    print("[self-test] pairing + verdict logic OK")


def main(argv=None):
    ap = argparse.ArgumentParser(description="H2 paired degradation evaluation")
    ap.add_argument("--clean-samples", default="data/samples_enriched.pkl")
    ap.add_argument("--obf-samples", default="data/samples_obf_enriched.pkl")
    ap.add_argument("--manifest", default="h2_manifest.csv")
    ap.add_argument("--static-module", default=None,
                    help="import path of a static-feature baseline (see static_features stub)")
    ap.add_argument("--noise-threshold", type=float, default=0.05,
                    help="Exp-1 ROC-AUC CI half-width; degradation below this = within noise")
    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--out-dir", default=None,
                    help="write h2_folds.csv + h2_summary.json here (run record)")
    ap.add_argument("--require-bytes", action="store_true",
                    help="restrict BOTH arms to samples the static baseline can "
                         "featurize, so the two are compared on identical data")
    ap.add_argument("--self-test", action="store_true", help="run pure-logic self-test and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        _self_test()
        return
    run(args)


if __name__ == "__main__":
    main()

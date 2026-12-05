"""Run all experiments and collect results into one tidy CSV + a manifest.

Outputs (default into runs/results/):
  all_results.csv  : one row per (experiment, model/variant, seed, fold) with metrics
  run_manifest.json: timestamp, args, package versions, dataset stats

Experiments:
  comparison  : GAT/GCN/RF/LSTM on identical family-disjoint folds
  specificity : per-original-class rates for GAT (dropper recall, MO/benign false alarms)
  temporal    : GAT trained < cutoff, tested >= cutoff
  ablation    : GAT variants (full / no-edge / no-emb / heads=1) + GCN as no-attention
  robustness  : (optional) comparison re-run on an obfuscated samples file

Numbers come from YOUR data; nothing is hard-coded.
"""
import argparse
import json
import os
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import baselines, graphs, metrics, splits
from .train_gnn import (_build_loaders, _make_model, _predict, _train_one, _meta_df)


def _class_weight(samples, idx, label_map, device):
    import torch
    y = np.array([label_map[samples[i]["label"]] for i in idx])
    pos = max(1, int((y == 1).sum())); neg = int((y == 0).sum())
    return torch.tensor([1.0, max(1.0, neg / pos)], dtype=torch.float, device=device)


def _set_seed(s):
    """Seed every RNG that GNN training touches (weight init, dropout, loader
    shuffle). This makes RF/LSTM bit-for-bit reproducible on the same
    machine/library versions, and fixes the GAT's random init/dropout/shuffle.

    CORRECTION (measured 2026-07-30, re-running Sec. B on the adjudicated
    labels): the earlier claim that **GCN** is also bit-for-bit reproducible is
    wrong. Re-running seed 0 against the frozen `runs/results_full/` reproduces RF and
    LSTM exactly (Δ = 0) but GCN drifts ~1e-4..7e-3 per fold — the same scatter
    nondeterminism documented below for the GAT, an order of magnitude smaller.
    Within one process GCN *is* reproducible; the drift appears across runs.
    The GAT's drift is the larger one, up to ~0.09 PR-AUC on a single fold.

    Caveat (measured): the GAT is NOT bit-exact even so — PyG's GATConv attention
    aggregation uses a scatter kernel that is nondeterministic on CPU and lies
    outside torch.use_deterministic_algorithms' control, and early stopping
    amplifies the drift into ~1e-2 per-fold metric variation. Forcing
    set_num_threads(1) + strict determinism did NOT remove it (only slowed
    training ~5x), so we don't pay that cost. For the exact reported GAT numbers,
    rely on the committed results CSV; re-runs reproduce them to ~±0.01-0.04
    per fold (the aggregated mean±CI over 15 folds is far more stable)."""
    import random
    import numpy as np
    import torch
    s = int(s) & 0x7FFFFFFF
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _seed_for(seed, fold, tag):
    """Deterministic per-(seed, fold, model) RNG seed. Uses crc32 (not the
    salted builtin hash()) so it is stable across processes."""
    import zlib
    return (int(seed) * 1_000_003 + int(fold) * 9_176 + zlib.crc32(tag.encode())) & 0x7FFFFFFF


def _gnn_fold(name, samples, label_map, tr, te, args, device, rng_seed=None, **model_kw):
    if rng_seed is not None:
        _set_seed(rng_seed)
    tr2, va = splits.holdout_val(tr, frac=0.15, seed=0)
    loader_tr, loader_va, loader_te, num_apis = _build_loaders(
        samples, label_map, tr2, va, te, args.batch_size)
    cw = _class_weight(samples, tr2, label_map, device)
    if name in ("gat", "gat_variant"):
        from .models import GATNet
        model = GATNet(graphs.NODE_FEATURE_DIM, num_apis, num_classes=2,
                       hidden=args.hidden, heads=model_kw.get("heads", args.heads),
                       dropout=args.dropout, edge_dim=graphs.EDGE_FEATURE_DIM,
                       use_edge_attr=model_kw.get("use_edge_attr", True),
                       use_api_emb=model_kw.get("use_api_emb", True)).to(device)
    else:
        model = _make_model("gcn", num_apis, 2, device, args.heads, args.hidden, args.dropout)
    model = _train_one(model, loader_tr, loader_va, device, args.epochs, args.lr, cw)
    return _predict(model, loader_te, device)


def _apply_label_override(samples, path):
    """Replace each sample's `label` from a CSV keyed by sha256 (col `label`).

    Additive and opt-in: without --labels nothing changes, so the frozen
    `runs/results_full/` run stays reproducible. Used to re-run Method 3.1 on the
    adjudicated labels of SPEC 2A.2 (`data/labels_final.csv`) without duplicating the
    6.5 GB samples pickle. Fails loudly on any sample the table does not cover —
    a silent partial relabel would mix two labellings in one run.
    """
    tab = pd.read_csv(path).set_index("sha256")["label"].to_dict()
    missing = [s["sha256"] for s in samples if s["sha256"] not in tab]
    if missing:
        raise SystemExit(f"--labels {path}: {len(missing)} samples not covered "
                         f"(e.g. {missing[:3]}) — refusing to relabel partially")
    changed = 0
    for s in samples:
        new = tab[s["sha256"]]
        if new != s["label"]:
            s["label"] = new
            changed += 1
    print(f"[labels] {path}: {changed} of {len(samples)} samples relabelled")
    return changed


def run(args):
    import torch
    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    samples = graphs.load_samples(args.samples)
    if getattr(args, "labels", None):
        _apply_label_override(samples, args.labels)
    if getattr(args, "subset", None):
        keep = {l.strip() for l in open(args.subset) if l.strip()}
        before = len(samples)
        samples = [x for x in samples if x["sha256"] in keep]
        if not samples:
            raise SystemExit(f"--subset {args.subset}: kept 0 samples")
        print(f"[subset] {args.subset}: {before} -> {len(samples)} samples", flush=True)
    if getattr(args, "precache", False):
        if args.temporal_cutoff or args.obfuscated_samples:
            raise SystemExit("--precache covers comparison/ablation only; it frees "
                             "raw traces that temporal/robustness paths still read")
        graphs.precompute_fold_invariants(samples, drop_traces=True)
    if getattr(args, "precache_out", None):
        import pickle
        with open(args.precache_out, "wb") as fh:
            pickle.dump(samples, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[precache] wrote {args.precache_out} — pass it as --samples to "
              f"shards; they skip the trace walk entirely", flush=True)
    meta = _meta_df(samples)
    label_map = graphs.default_label_map(binary=True)
    rows = []
    pred_rows = []  # per-sample test predictions, for prevalence re-weighting

    seed_list = ([int(x) for x in args.seed_list.split(",")]
                 if getattr(args, "seed_list", None) else list(range(args.seeds)))

    def folds():
        for seed in seed_list:
            for fold, (tr, te) in enumerate(splits.family_disjoint_kfold(meta, k=args.kfold, seed=seed)):
                yield seed, fold, tr, te

    # ---- comparison + specificity ----
    for seed, fold, tr, te in (() if args.ablation_only else folds()):
        for m in ("gat", "gcn", "rf", "lstm"):
            if m in ("gat", "gcn"):
                y, p, s = _gnn_fold(m, samples, label_map, tr, te, args, device,
                                    rng_seed=_seed_for(seed, fold, m))
            elif m == "rf":
                y, p, s = baselines.random_forest_ngrams(samples, tr, te, label_map, seed=fold)
            else:
                vocab = graphs.build_vocab(samples, tr)
                y, p, s = baselines.lstm_sequence(samples, tr, te, label_map, vocab, seed=fold)
            rec = metrics.evaluate(y, p, s)
            rec.update(experiment="comparison", model=m, seed=seed, fold=fold)
            rows.append(rec)
            if args.dump_predictions:  # per-sample scores in test-fold order (loaders use shuffle=False)
                te_meta = meta.iloc[te]
                for sha, orig, yt, pr, sc in zip(
                        te_meta["sha256"].values, te_meta["label"].values, y, p, s):
                    pred_rows.append({
                        "experiment": "comparison", "model": m, "seed": seed, "fold": fold,
                        "sha256": sha, "orig_label": orig,
                        "y_true": int(yt), "y_pred": int(pr), "score": float(sc),
                    })
            if m == "gat":  # per-original-class specificity from the same predictions
                orig = meta.iloc[te]["label"].values
                sp = {
                    "dropper_recall": float((p[orig == "dropper"] == 1).mean()) if (orig == "dropper").any() else float("nan"),
                    "mo_false_alarm": float((p[orig == "malware_other"] == 1).mean()) if (orig == "malware_other").any() else float("nan"),
                    "benign_false_alarm": float((p[orig == "benign"] == 1).mean()) if (orig == "benign").any() else float("nan"),
                    "experiment": "specificity", "model": "gat", "seed": seed, "fold": fold,
                }
                rows.append(sp)
        print(f"[comparison] seed={seed} fold={fold} done")

    # ---- ablation ----
    variants = [
        ("gat_full", dict(use_edge_attr=True, use_api_emb=True, heads=args.heads)),
        ("gat_no_edge", dict(use_edge_attr=False, use_api_emb=True, heads=args.heads)),
        ("gat_no_emb", dict(use_edge_attr=True, use_api_emb=False, heads=args.heads)),
        ("gat_heads1", dict(use_edge_attr=True, use_api_emb=True, heads=1)),
        ("gcn_no_attention", None),
    ]
    for seed, fold, tr, te in (() if args.comparison_only else folds()):
        for vname, kw in variants:
            rs = _seed_for(seed, fold, vname)
            if kw is None:
                y, p, s = _gnn_fold("gcn", samples, label_map, tr, te, args, device, rng_seed=rs)
            else:
                y, p, s = _gnn_fold("gat_variant", samples, label_map, tr, te, args, device,
                                    rng_seed=rs, **kw)
            rec = metrics.evaluate(y, p, s)
            rec.update(experiment="ablation", model=vname, seed=seed, fold=fold)
            rows.append(rec)
        print(f"[ablation] seed={seed} fold={fold} done")

    # ---- temporal ----
    if args.temporal_cutoff and not args.comparison_only and not args.ablation_only:
        tr, te = splits.temporal_split(meta, args.temporal_cutoff)
        if len(tr) and len(te):
            for seed in seed_list:
                y, p, s = _gnn_fold("gat", samples, label_map, tr, te, args, device,
                                    rng_seed=_seed_for(seed, 0, "temporal_gat"))
                rec = metrics.evaluate(y, p, s)
                rec.update(experiment="temporal", model="gat", seed=seed, fold=0)
                rows.append(rec)
            print("[temporal] done")

    # ---- robustness (optional, on obfuscated re-traced samples) ----
    if args.obfuscated_samples and os.path.exists(args.obfuscated_samples):
        obf = graphs.load_samples(args.obfuscated_samples)
        ometa = _meta_df(obf)
        oy = np.array([label_map[s["label"]] for s in obf])
        if len(set(oy.tolist())) < 2:
            print(f"[robustness] skipped: obfuscated set is single-class "
                  f"({ometa['label'].value_counts().to_dict()}) — no valid split")
        for seed in seed_list if len(set(oy.tolist())) >= 2 else ():
            for fold, (tr, te) in enumerate(splits.family_disjoint_kfold(ometa, k=args.kfold, seed=seed)):
                # family-disjoint folds can leave a split empty or single-class
                ytr = oy[tr] if len(tr) else np.array([])
                if len(tr) < 4 or len(te) < 1 or len(set(ytr.tolist())) < 2:
                    print(f"[robustness] skip seed={seed} fold={fold}: degenerate split "
                          f"(|tr|={len(tr)} |te|={len(te)})")
                    continue
                for m in ("gat", "rf"):
                    if m == "gat":
                        y, p, s = _gnn_fold("gat", obf, label_map, tr, te, args, device)
                    else:
                        y, p, s = baselines.random_forest_ngrams(obf, tr, te, label_map, seed=fold)
                    rec = metrics.evaluate(y, p, s)
                    rec.update(experiment="robustness", model=m, seed=seed, fold=fold)
                    rows.append(rec)
        print("[robustness] done")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, "all_results.csv")
    df.to_csv(out_csv, index=False)

    if pred_rows:
        pred_csv = os.path.join(args.out_dir, "predictions.csv")
        pd.DataFrame(pred_rows).to_csv(pred_csv, index=False)
        print(f"[saved] {pred_csv}  ({len(pred_rows)} per-sample rows)")

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "dataset": {
            "n_used": len(samples),
            "by_label": meta["label"].value_counts().to_dict(),
            "n_families": int(meta["family"].nunique()),
        },
        "versions": {"python": platform.python_version()},
    }
    try:
        import torch, torch_geometric, sklearn  # noqa
        manifest["versions"].update(torch=torch.__version__,
                                    torch_geometric=torch_geometric.__version__,
                                    sklearn=sklearn.__version__)
    except Exception:  # noqa: BLE001
        pass
    with open(os.path.join(args.out_dir, "run_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\n[saved] {out_csv}\n[saved] {os.path.join(args.out_dir, 'run_manifest.json')}")
    print("Now run:  python -m dropper_gat.report --results", args.out_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run all experiments -> tidy results CSV")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--labels", default=None,
                    help="CSV (sha256,label) overriding the labels in --samples; "
                         "used to re-run on the SPEC 2A.2 adjudicated data/labels_final.csv")
    ap.add_argument("--seed-list", default=None,
                    help="comma-separated seeds to run instead of range(--seeds); "
                         "for sharding one run across processes")
    ap.add_argument("--subset", default=None,
                    help="file of sha256 (one per line) to RESTRICT the dataset to. "
                         "Used to retrain on behaviourally realised droppers only "
                         "(Sec. B.3); removes samples rather than relabelling them")
    ap.add_argument("--precache-out", default=None,
                    help="dump the precached samples (traces freed) to this pickle so "
                         "parallel shards load it instead of the 6.5 GB original")
    ap.add_argument("--precache", action="store_true",
                    help="precompute fold-invariant per-sample data once and free the "
                         "raw traces (~30 GB). Pure memoisation — same numbers, far "
                         "less CPU and RAM. comparison/ablation only")
    ap.add_argument("--obfuscated-samples", default=None, help="re-traced obfuscated set for robustness")
    ap.add_argument("--dump-predictions", action="store_true",
                    help="write results/predictions.csv (per-sample test scores) for prevalence re-weighting")
    ap.add_argument("--comparison-only", action="store_true",
                    help="run only the comparison experiment (skip ablation + temporal)")
    ap.add_argument("--ablation-only", action="store_true",
                    help="run only the ablation experiment (skip comparison + temporal)")
    ap.add_argument("--out-dir", default="runs/results")
    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--temporal-cutoff", default=None, help="e.g. 2024-06-01")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cuda", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()

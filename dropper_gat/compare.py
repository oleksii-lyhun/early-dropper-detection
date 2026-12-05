"""Run all models on IDENTICAL family-disjoint folds and print a comparison.

This produces the paper's main "Model Comparison" table from your data.

python -m dropper_gat.compare --samples data/samples.pkl --kfold 5 --seeds 3
"""
import argparse

import numpy as np
import pandas as pd

from . import baselines, graphs, metrics, splits
from .train_gnn import (_build_loaders, _make_model, _predict, _train_one, _meta_df)


def _run_gnn(name, samples, label_map, tr, te, num_classes, args, device):
    import torch
    tr2, va = splits.holdout_val(tr, frac=0.15, seed=0)
    loader_tr, loader_va, loader_te, num_apis = _build_loaders(
        samples, label_map, tr2, va, te, args.batch_size)
    ytr = np.array([label_map[samples[i]["label"]] for i in tr2])
    pos = max(1, int((ytr == 1).sum())); neg = int((ytr == 0).sum())
    class_w = torch.tensor([1.0, max(1.0, neg / pos)], dtype=torch.float, device=device)
    model = _make_model(name, num_apis, num_classes, device, args.heads, args.hidden, args.dropout)
    model = _train_one(model, loader_tr, loader_va, device, args.epochs, args.lr, class_w)
    return _predict(model, loader_te, device)


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser(description="Compare GAT/GCN/RF/LSTM on identical folds")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--models", default="gat,gcn,rf,lstm")
    ap.add_argument("--out-csv", default="runs/comparison.csv")
    args = ap.parse_args(argv)

    device = "cpu"
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    samples = graphs.load_samples(args.samples)
    meta = _meta_df(samples)
    label_map = graphs.default_label_map(binary=True)

    folds = []
    for seed in range(args.seeds):
        for tr, te in splits.family_disjoint_kfold(meta, k=args.kfold, seed=seed):
            folds.append((tr, te))

    results = {m: [] for m in wanted}
    for fi, (tr, te) in enumerate(folds):
        vocab = graphs.build_vocab(samples, tr)  # for LSTM
        for m in wanted:
            if m in ("gat", "gcn"):
                y, p, s = _run_gnn(m, samples, label_map, tr, te, 2, args, device)
            elif m == "rf":
                y, p, s = baselines.random_forest_ngrams(samples, tr, te, label_map, seed=fi)
            elif m == "lstm":
                y, p, s = baselines.lstm_sequence(samples, tr, te, label_map, vocab, seed=fi)
            else:
                continue
            results[m].append(metrics.evaluate(y, p, s))
        print(f"[fold {fi+1}/{len(folds)}] done")

    print("\n=== Model comparison (mean +/- 95% CI over folds) ===")
    rows = []
    for m in wanted:
        agg = metrics.aggregate(results[m])
        print(f"\n[{m.upper()}]")
        print(metrics.format_aggregate(agg))
        row = {"model": m}
        for k, (mean, ci) in agg.items():
            row[k] = f"{mean:.3f}+/-{ci:.3f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"\n[saved] {args.out_csv}")


if __name__ == "__main__":
    main()

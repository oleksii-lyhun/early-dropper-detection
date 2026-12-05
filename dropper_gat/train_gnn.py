"""Train and evaluate the GNN dropper detector.

Examples
--------
# family-disjoint 5-fold CV, GAT, 3 seeds:
python -m dropper_gat.train_gnn --samples data/samples.pkl --model gat --kfold 5 --seeds 3

# temporal generalization (train < 2024-06-01, test >= 2024-06-01):
python -m dropper_gat.train_gnn --samples data/samples.pkl --model gat \
    --temporal-cutoff 2024-06-01

The reported numbers are produced from YOUR data. Nothing is hard-coded.
"""
import argparse

import numpy as np
import pandas as pd

from . import graphs, metrics, splits


def _meta_df(samples):
    return pd.DataFrame([{"sha256": s["sha256"], "label": s["label"],
                          "family": s["family"], "first_seen": s["first_seen"]}
                         for s in samples])


def _train_one(model, loader_tr, loader_val, device, epochs, lr, class_w, patience=15):
    import torch
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    lossf = torch.nn.CrossEntropyLoss(weight=class_w)
    best_val, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for batch in loader_tr:
            batch = batch.to(device)
            opt.zero_grad()
            out = model(batch)
            loss = lossf(out, batch.y.view(-1))
            loss.backward(); opt.step()
        # validation F1
        yv, pv, _ = _predict(model, loader_val, device)
        from sklearn.metrics import f1_score
        f1 = f1_score(yv, pv, zero_division=0)
        if f1 > best_val:
            best_val, best_state, bad = f1, {k: v.detach().cpu().clone()
                                             for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _predict(model, loader, device):
    import torch
    model.eval()
    ys, ps, ss = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            ys.append(batch.y.view(-1).cpu().numpy())
            ps.append((prob >= 0.5).astype(int))
            ss.append(prob)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ss)


def _build_loaders(samples, label_map, tr, va, te, batch_size):
    from torch_geometric.loader import DataLoader
    vocab = graphs.build_vocab(samples, tr)
    data_list, _ = graphs.make_pyg_dataset(samples, vocab, label_map)
    g = lambda idx: DataLoader([data_list[i] for i in idx], batch_size=batch_size,
                               shuffle=False)
    return (DataLoader([data_list[i] for i in tr], batch_size=batch_size, shuffle=True),
            g(va), g(te), max(vocab.values()) if vocab else 1)


def _make_model(name, num_apis, num_classes, device, heads, hidden, dropout):
    from .models import GATNet, GCNNet
    if name == "gat":
        m = GATNet(graphs.NODE_FEATURE_DIM, num_apis, hidden=hidden, heads=heads,
                   num_classes=num_classes, dropout=dropout,
                   edge_dim=graphs.EDGE_FEATURE_DIM)
    else:
        m = GCNNet(graphs.NODE_FEATURE_DIM, num_apis, hidden=hidden,
                   num_classes=num_classes, dropout=dropout)
    return m.to(device)


def run(args):
    import torch
    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"
    samples = graphs.load_samples(args.samples)
    meta = _meta_df(samples)
    label_map = graphs.default_label_map(binary=(args.task == "binary"))
    num_classes = 2 if args.task == "binary" else 3

    folds = []
    if args.temporal_cutoff:
        tr, te = splits.temporal_split(meta, args.temporal_cutoff)
        folds = [(tr, te)]
        print(f"[temporal] train={len(tr)} test={len(te)} cutoff={args.temporal_cutoff}")
    else:
        for seed in range(args.seeds):
            for tr, te in splits.family_disjoint_kfold(meta, k=args.kfold, seed=seed):
                folds.append((tr, te))

    per_fold = []
    for fi, (tr, te) in enumerate(folds):
        tr2, va = splits.holdout_val(tr, frac=0.15, seed=fi)
        loader_tr, loader_va, loader_te, num_apis = _build_loaders(
            samples, label_map, tr2, va, te, args.batch_size)

        ytr = meta.iloc[tr2]["label"].map(label_map).values
        pos = max(1, int((ytr == 1).sum())); neg = int((ytr == 0).sum())
        class_w = torch.tensor([1.0, max(1.0, neg / pos)] + ([1.0] if num_classes == 3 else []),
                               dtype=torch.float, device=device)[:num_classes]

        model = _make_model(args.model, num_apis, num_classes, device,
                            args.heads, args.hidden, args.dropout)
        model = _train_one(model, loader_tr, loader_va, device,
                           args.epochs, args.lr, class_w)
        y, p, s = _predict(model, loader_te, device)
        m = metrics.evaluate(y, p, s)
        per_fold.append(m)
        print(f"[fold {fi+1}/{len(folds)}] F1={m['f1']:.3f} "
              f"PR-AUC={m.get('pr_auc', float('nan')):.3f} FPR={m['fpr']:.3f}")

    agg = metrics.aggregate(per_fold)
    print(f"\n=== {args.model.upper()} ({args.task}) aggregate over {len(folds)} folds ===")
    print(metrics.format_aggregate(agg))
    if args.out_csv:
        pd.DataFrame(per_fold).to_csv(args.out_csv, index=False)
        print(f"[saved] per-fold metrics -> {args.out_csv}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train/evaluate GNN dropper detector")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--model", choices=["gat", "gcn"], default="gat")
    ap.add_argument("--task", choices=["binary", "3class"], default="binary")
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
    ap.add_argument("--out-csv", default=None)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()

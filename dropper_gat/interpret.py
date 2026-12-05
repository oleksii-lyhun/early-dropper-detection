"""Extract attention-weighted API transitions from a trained GAT.

Trains a GAT on all data (or loads a checkpoint), then for given dropper
samples reports the highest-attention edges (API_i -> API_j). Use this to
check that the model focuses on plausible dropper TTPs, e.g.
    VirtualAlloc -> WriteProcessMemory -> CreateRemoteThread
"""
import argparse

import numpy as np

from . import graphs


def top_edges_for_sample(model, data, inv_api, topk=10):
    """Return list of (api_src, api_dst, attention) sorted by attention."""
    import torch
    model.eval()
    from torch_geometric.loader import DataLoader
    batch = next(iter(DataLoader([data], batch_size=1)))
    with torch.no_grad():
        _, (edge_index, alpha) = model(batch, return_attention=True)
    alpha = alpha.mean(dim=1).cpu().numpy() if alpha.dim() > 1 else alpha.cpu().numpy()
    ei = edge_index.cpu().numpy()
    api_idx = data.api_idx.cpu().numpy()
    rows = []
    for e in range(ei.shape[1]):
        s, d = ei[0, e], ei[1, e]
        if s == d:
            continue
        rows.append((inv_api.get(int(api_idx[s]), "?"),
                     inv_api.get(int(api_idx[d]), "?"), float(alpha[e])))
    rows.sort(key=lambda r: r[2], reverse=True)
    return rows[:topk]


def main(argv=None):
    import torch
    from .models import GATNet
    from .train_gnn import _build_loaders, _train_one, _meta_df
    from . import splits

    ap = argparse.ArgumentParser(description="Attention interpretation")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--n-samples", type=int, default=3, help="how many droppers to explain")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args(argv)

    samples = graphs.load_samples(args.samples)
    meta = _meta_df(samples)
    label_map = graphs.default_label_map(binary=True)

    all_idx = np.arange(len(samples))
    tr, va = splits.holdout_val(all_idx, frac=0.15, seed=0)
    vocab = graphs.build_vocab(samples, tr)
    inv_api = {v: k for k, v in vocab.items()}
    data_list, _ = graphs.make_pyg_dataset(samples, vocab, label_map)

    loader_tr, loader_va, _, num_apis = _build_loaders(
        samples, label_map, tr, va, va, batch_size=32)
    model = GATNet(graphs.NODE_FEATURE_DIM, num_apis, num_classes=2)
    class_w = torch.tensor([1.0, 1.0])
    model = _train_one(model, loader_tr, loader_va, "cpu", args.epochs, 1e-3, class_w)

    shown = 0
    for i, s in enumerate(samples):
        if s["label"] != "dropper":
            continue
        print(f"\n# {s['sha256'][:12]} ({s['family']}) top-{args.topk} attention edges")
        for a, b, w in top_edges_for_sample(model, data_list[i], inv_api, args.topk):
            print(f"  {w:.3f}  {a} -> {b}")
        shown += 1
        if shown >= args.n_samples:
            break


if __name__ == "__main__":
    main()

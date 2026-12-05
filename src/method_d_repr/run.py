"""Method 3.1 representation panel (SPEC v2 §5): learned encoders over
argument-enriched category:predicate tokens vs the RF n-gram baseline.

    SNAPSHOT=v3 python -m src.method_d_repr.run --run-id d_v3 --models seq_gru,graph_sage,graph_gat

All models share the 25 family-disjoint v3 folds, a family-disjoint fit/val
split, early stopping on val, and a val-calibrated FPR_total=0.10 threshold —
the same protocol as A′, so the comparison isolates the representation.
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

import torch
from torch.utils.data import DataLoader, Dataset

from src.common import snapshot as SNAP  # noqa: E402
from src.common import folds as F, operating_point as OP, metrics as M  # noqa: E402
from src.common import progress as P, results_io as RIO, stats as ST  # noqa: E402
from src.common import features as FE  # noqa: E402
from src.method_d_repr.models import BiGRU, TokenGraphNet  # noqa: E402
from scripts.dataset.build_token_streams import load as load_tokens  # noqa: E402

METHOD = "method_d_repr"
N_PRED = len(FE.PREDICATES)
VOCAB = len(FE.CATEGORIES) * N_PRED
GRAPH_MAX_LEN = 2048       # token window feeding the transition graph
SEQ_MAX_LEN = 512          # BiGRU window (matches the manuscript LSTM; MPS GRU is
                           # too slow at 2048 — disclosed compute cap, not tuning)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def collapsed_tokens(d, max_len: int) -> np.ndarray:
    """category*N_PRED + predicate, consecutive repeats collapsed (SPEC §5)."""
    tok = d["cat"].astype(np.int64) * N_PRED + d["pred"].astype(np.int64)
    if len(tok) > 1:
        keep = np.ones(len(tok), dtype=bool)
        keep[1:] = tok[1:] != tok[:-1]
        tok = tok[keep]
    if len(tok) > max_len:                        # keep the tail: injection is late
        tok = tok[-max_len:]
    return tok.astype(np.int64)


# --------------------------- sequence arm --------------------------------------

class SeqDS(Dataset):
    def __init__(self, seqs, y, idx):
        self.seqs, self.y, self.idx = seqs, y, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        s = self.seqs[i]
        return torch.from_numpy(s + 1), len(s), int(self.y[i])   # +1: reserve 0 for pad


def _seq_collate(batch):
    seqs, lens, ys = zip(*batch)
    T = max(lens)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    for r, s in enumerate(seqs):
        x[r, :len(s)] = s
    return x, torch.tensor(lens), torch.tensor(ys)


def _train_seq(seqs, y, fit_i, val_i, seed):
    torch.manual_seed(seed)
    model = BiGRU(VOCAB).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    npos = max(1, int(y[fit_i].sum())); nneg = max(1, len(fit_i) - npos)
    w = torch.tensor([1.0, nneg / npos], dtype=torch.float32).to(DEVICE)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    tr = DataLoader(SeqDS(seqs, y, fit_i), batch_size=32, shuffle=True,
                    collate_fn=_seq_collate)
    best_auc, best_state, patience = -1.0, None, 0
    for epoch in range(40):
        model.train()
        for x, lens, yb in tr:
            opt.zero_grad()
            out = model(x.to(DEVICE), lens)
            lossf(out, yb.to(DEVICE)).backward()
            opt.step()
        va = _score_seq(model, seqs, val_i)
        auc = _auc(y[val_i], va)
        if auc > best_auc + 1e-4:
            best_auc, best_state, patience = auc, {k: v.cpu().clone()
                                                   for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 6:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def _score_seq(model, seqs, idx):
    model.eval()
    ds = SeqDS(seqs, np.zeros(len(seqs)), idx)
    dl = DataLoader(ds, batch_size=64, collate_fn=_seq_collate)
    out = []
    for x, lens, _ in dl:
        p = torch.softmax(model(x.to(DEVICE), lens), dim=-1)[:, 1]
        out.append(p.cpu().numpy())
    return np.concatenate(out)


# --------------------------- graph arm -----------------------------------------

def _build_graph(tok):
    """Per-sample token-transition graph: node = distinct token, edge = bigram."""
    from torch_geometric.data import Data
    if len(tok) == 0:
        return Data(x=torch.zeros(1, 1, dtype=torch.long),
                    edge_index=torch.zeros(2, 0, dtype=torch.long))
    uniq, inv = np.unique(tok, return_inverse=True)
    node_x = torch.from_numpy(uniq.astype(np.int64)).unsqueeze(-1)
    if len(tok) > 1:
        e = np.stack([inv[:-1], inv[1:]])
        e = np.unique(e, axis=1)                 # dedup transitions
        edge_index = torch.from_numpy(e.astype(np.int64))
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
    return Data(x=node_x, edge_index=edge_index)


def _train_graph(graphs, y, fit_i, val_i, seed, conv):
    from torch_geometric.loader import DataLoader as GLoader
    torch.manual_seed(seed)
    model = TokenGraphNet(VOCAB, conv=conv).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    npos = max(1, int(y[fit_i].sum())); nneg = max(1, len(fit_i) - npos)
    w = torch.tensor([1.0, nneg / npos], dtype=torch.float32).to(DEVICE)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    fit_graphs = [_attach_y(graphs[i], y[i]) for i in fit_i]
    tr = GLoader(fit_graphs, batch_size=32, shuffle=True)
    best_auc, best_state, patience = -1.0, None, 0
    for epoch in range(40):
        model.train()
        for b in tr:
            b = b.to(DEVICE)
            opt.zero_grad()
            lossf(model(b), b.y).backward()
            opt.step()
        va = _score_graph(model, graphs, val_i)
        auc = _auc(y[val_i], va)
        if auc > best_auc + 1e-4:
            best_auc, best_state, patience = auc, {k: v.cpu().clone()
                                                   for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 6:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


def _attach_y(g, yi):
    g = g.clone()
    g.y = torch.tensor([int(yi)], dtype=torch.long)
    return g


@torch.no_grad()
def _score_graph(model, graphs, idx):
    from torch_geometric.loader import DataLoader as GLoader
    model.eval()
    dl = GLoader([graphs[i] for i in idx], batch_size=64)
    out = []
    for b in dl:
        b = b.to(DEVICE)
        out.append(torch.softmax(model(b), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


# --------------------------- shared --------------------------------------------

def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else 0.5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--models", default="seq_gru,graph_sage,graph_gat")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--target-fpr", type=float, default=OP.TARGET_FPR_TOTAL)
    ap.add_argument("--device", default=None, choices=["mps", "cpu"],
                    help="override the auto-selected device (MPS RNN kernels are slow)")
    ap.add_argument("--resume", action="store_true",
                    help="skip cells already present in the run's checkpoint")
    a = ap.parse_args(argv)

    global DEVICE
    if a.device:
        DEVICE = torch.device(a.device)

    tok = load_tokens(SNAP.path("tokens"))
    cached_preds = list(tok.get("predicates", []))
    if cached_preds != list(FE.PREDICATES[:len(cached_preds)]):
        raise SystemExit("token cache predicate vocab is not a prefix of features.PREDICATES")
    meta = pd.read_csv(SNAP.path("meta"))
    lab = pd.read_csv(SNAP.path("labels")).set_index("sha256")
    meta["orig_label"] = meta.sha256.map(lab.label)
    meta["y"] = (meta.orig_label == "dropper").astype(int)
    fa = F.load()
    shas = list(meta.sha256)
    by = {s: i for i, s in enumerate(shas)}
    y, orig, tl = meta.y.values, meta.orig_label.values, meta.trace_len.values
    fam_map = dict(zip(meta.sha256, meta.family.fillna("unknown")))

    want = a.models.split(",")
    P.log(f"building token sequences on {DEVICE} ...")
    seqs = None
    if "seq_gru" in want:
        seqs = [collapsed_tokens(tok["samples"][s], SEQ_MAX_LEN) for s in shas]
    graphs = None
    if any(m.startswith("graph") for m in want):
        P.log("building token-transition graphs ...")
        graphs = [_build_graph(collapsed_tokens(tok["samples"][s], GRAPH_MAX_LEN))
                  for s in shas]

    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else sorted(fa.seed.unique())
    folds = [int(x) for x in a.folds.split(",")] if a.folds else sorted(fa.fold.unique())

    # Per-cell checkpoint. The first run of this panel was SIGKILLed at 37/50
    # and lost everything, because results were only written at the end; each
    # cell is independent, so appending as we go costs nothing and makes the
    # panel resumable.
    run_dir = RIO.run_dir(METHOD, a.run_id)
    ckpt_path = os.path.join(run_dir, "cells.jsonl")
    done = set()
    rows, preds = [], []
    if a.resume and os.path.exists(ckpt_path):
        with open(ckpt_path) as fh:
            for line in fh:
                rec = json.loads(line)
                done.add((rec["variant"], rec["seed"], rec["fold"]))
                rows += rec["rows"]
                preds += rec["preds"]
        P.log(f"resume: {len(done)} cells already done")

    cells = [(m, s, f) for m in want for s in seeds for f in folds
             if (m, int(s), int(f)) not in done]
    prog = P.Progress(len(cells), "D/panel")
    for model_name, seed, fold in cells:
        tr_sha, te_sha = F.train_test(fa, seed, fold)
        fit_sha, val_sha = OP.family_disjoint_val(tr_sha, fam_map, seed=seed)
        fit_i = np.array([by[s] for s in fit_sha])
        val_i = np.array([by[s] for s in val_sha])
        te_i = np.array([by[s] for s in te_sha])
        sd = seed * 1000 + fold

        if model_name == "seq_gru":
            model = _train_seq(seqs, y, fit_i, val_i, sd)
            val_s = _score_seq(model, seqs, val_i)
            te_s = _score_seq(model, seqs, te_i)
        elif model_name in ("graph_sage", "graph_gat"):
            conv = "sage" if model_name.endswith("sage") else "gat"
            model = _train_graph(graphs, y, fit_i, val_i, sd, conv)
            val_s = _score_graph(model, graphs, val_i)
            te_s = _score_graph(model, graphs, te_i)
        else:
            raise SystemExit(f"unknown model {model_name}")

        thr = OP.threshold_at_fpr(val_s, orig[val_i], a.target_fpr)
        pred = (te_s >= thr).astype(int)
        cell_rows = M.rows_by_tercile(METHOD, model_name, seed, fold, y[te_i], pred,
                                      te_s, orig[te_i], tl[te_i],
                                      f"fpr_total@{a.target_fpr}")
        cell_preds = [{"variant": model_name, "seed": int(seed), "fold": int(fold),
                       "sha256": shas[i], "y_true": int(y[i]),
                       "score": float(te_s[k]), "pred": int(pred[k])}
                      for k, i in enumerate(te_i)]
        rows += cell_rows
        preds += cell_preds
        with open(ckpt_path, "a") as fh:
            fh.write(json.dumps({"variant": model_name, "seed": int(seed),
                                 "fold": int(fold), "rows": cell_rows,
                                 "preds": cell_preds}, default=float) + "\n")

        # Release the cell's model before the next one. Without this the MPS
        # allocator grew monotonically across cells: the first panel run decayed
        # from ~160 s to ~35 min per cell and was OOM-killed at 37/50.
        del model
        if DEVICE.type == "mps":
            torch.mps.empty_cache()

        prog.step(f"{model_name} s{seed}f{fold} auc={_auc(y[te_i], te_s):.3f}")
    prog.done()

    RIO.write_folds(rows, METHOD, a.run_id)
    pd.DataFrame(preds).to_csv(os.path.join(run_dir, "predictions.csv"), index=False)

    # --- criteria vs RF baseline (C-D1) + attention contrast (C-D2) ---
    df = pd.DataFrame(rows)
    df = df[df.tercile == "all"]
    rf = pd.read_csv(os.path.join(REPO_ROOT, "runs/repair/v3/predictions_v3.csv"))
    from sklearn.metrics import roc_auc_score
    rf_auc = {(int(s), int(f)): roc_auc_score(g.y_true, g.score)
              for (s, f), g in rf.groupby(["seed", "fold"]) if g.y_true.nunique() == 2}
    rf_mean = float(np.mean(list(rf_auc.values())))

    crit = {"rf_baseline_roc_auc": round(rf_mean, 4)}
    for m in want:
        sub = df[df.variant == m][["seed", "fold", "roc_auc"]]
        paired = [(r.roc_auc, rf_auc[(int(r.seed), int(r.fold))]) for r in sub.itertuples()
                  if (int(r.seed), int(r.fold)) in rf_auc]
        d = np.array([a_ - b_ for a_, b_ in paired])
        p_nb = ST.nadeau_bengio(d, alternative="greater") if len(d) > 1 else np.nan
        crit[f"C-D1_{m}"] = {"mean_roc_auc": round(float(sub.roc_auc.mean()), 4),
                             "delta_vs_rf": round(float(d.mean()), 4),
                             "wins": int((d > 0).sum()), "n": len(d),
                             "p_nb": round(float(p_nb), 4) if not np.isnan(p_nb) else None,
                             "pass": bool(sub.roc_auc.mean() > rf_mean and not np.isnan(p_nb) and p_nb < 0.05)}
    if "graph_sage" in want and "graph_gat" in want:
        sage = df[df.variant == "graph_sage"].set_index(["seed", "fold"]).roc_auc
        gat = df[df.variant == "graph_gat"].set_index(["seed", "fold"]).roc_auc
        j = sage.to_frame("sage").join(gat.to_frame("gat"), how="inner")
        crit["C-D2_attention"] = {"sage_mean": round(float(j.sage.mean()), 4),
                                  "gat_mean": round(float(j.gat.mean()), 4),
                                  "sage_ge_gat": bool(j.sage.mean() >= j.gat.mean())}
    RIO.write_summary(METHOD, a.run_id, vars(a), seeds,
                      {"criteria": crit, "device": str(DEVICE),
                       "seq_max_len": SEQ_MAX_LEN, "graph_max_len": GRAPH_MAX_LEN}, [])
    print(json.dumps(crit, indent=1, default=str))


if __name__ == "__main__":
    main()

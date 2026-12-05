"""B-abl2, gat_base arm: a federated node whose detector is a shard GAT.

§3.1 defect 1 is that the shard GATs of 3.3 scored F1 0.25-0.30 and drifted
between runs by more than the effects being measured; §3.2 answers it by making
the node base an RF. B-abl2 is the control that shows what that choice bought,
so this module re-introduces the GAT base deliberately and measures BOTH its
level and its run-to-run drift.

Only the BASE changes. The novelty filter stays an IsolationForest over the
same TF-IDF n-grams, trust stays a Beta reputation on votes, aggregation stays
the trust-weighted mean. If the arm moves, the node base moved it.

Addressing. An RF node scores whatever feature rows it is handed; a GAT node is
addressed by graph. Rather than thread a second data structure through
`run_round`, each node runs ONE forward pass over the whole dataset after
fitting and caches the resulting per-sample probability. Votes are then a
lookup by dataset index (`Node.vote`'s `idx`). This is not a shortcut: the
cache is written by a model trained only on that node's shard, and every read
is a plain index into it.

Determinism. This arm is NOT reproducible bit-for-bit — that is the finding it
exists to record, not a defect of the harness. `--drift-repeats` refits the
same cells with a different torch seed so the report can state the drift
alongside the level.
"""
from __future__ import annotations

import numpy as np

from src.method_b_trustnet import trustnet as T


class GraphBank:
    """PyG graphs for every sample, with a vocabulary built on train only.

    The vocabulary depends on the fold's fit set, so a bank is valid for one
    (seed, fold) and is rebuilt when that changes. Graph STRUCTURE does not
    depend on the vocabulary, so the expensive part is cached across banks.
    """

    def __init__(self, samples, label_map):
        self.samples = samples
        self.label_map = label_map
        self._vocab_key = None
        self.data_list = None
        self.num_apis = 1

    def build(self, fit_idx: np.ndarray):
        from dropper_gat import graphs
        key = hash(fit_idx.tobytes())
        if key == self._vocab_key:
            return self
        vocab = graphs.build_vocab(self.samples, fit_idx)
        self.data_list, _ = graphs.make_pyg_dataset(self.samples, vocab, self.label_map)
        self.num_apis = max(vocab.values()) if vocab else 1
        self._vocab_key = key
        return self


class GATNode(T.Node):
    """A TrustNet node whose detector is a GAT over the shard's DACGs."""

    def __init__(self, node_id, shard_idx, families, bank: GraphBank,
                 *, alpha_eta: float,
                 epochs: int = 30, patience: int = 6, hidden: int = 64,
                 heads: int = 8, dropout: float = 0.4, batch_size: int = 32):
        super().__init__(node_id, shard_idx, families, alpha_eta=alpha_eta)
        self.bank = bank
        self.epochs, self.patience = epochs, patience
        self.hidden, self.heads, self.dropout = hidden, heads, dropout
        self.batch_size = batch_size
        self._scores = None            # per-sample P(dropper), filled by fit()

    def fit(self, X, y, seed: int):
        import torch
        from sklearn.ensemble import IsolationForest
        from torch_geometric.loader import DataLoader
        from dropper_gat.train_gnn import _train_one, _make_model

        Xs, ys = X[self.shard_idx], y[self.shard_idx]
        if len(np.unique(ys)) < 2:            # degenerate shard: abstain always
            self.clf = None
            return self

        # novelty filter — identical to the RF node, so B-abl2 isolates the base
        Xs = self._fit_local_tfidf(Xs)
        if Xs is None:
            self.clf = None
            return self
        self.novelty = IsolationForest(n_estimators=100, random_state=seed,
                                       n_jobs=1).fit(Xs)
        s = self.novelty.score_samples(Xs)
        self.nov_threshold = float(np.quantile(s, self.alpha_eta))

        # a shard is small; hold out 20% of it for the early-stopping signal
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(self.shard_idx))
        n_val = max(1, int(0.2 * len(perm)))
        va_i = self.shard_idx[perm[:n_val]]
        tr_i = self.shard_idx[perm[n_val:]]
        if len(np.unique(y[tr_i])) < 2 or len(np.unique(y[va_i])) < 2:
            tr_i, va_i = self.shard_idx, self.shard_idx

        dl = self.bank.data_list
        loader_tr = DataLoader([dl[i] for i in tr_i], batch_size=self.batch_size,
                               shuffle=True)
        loader_va = DataLoader([dl[i] for i in va_i], batch_size=self.batch_size,
                               shuffle=False)
        ytr = y[tr_i]
        pos = max(1, int((ytr == 1).sum())); neg = int((ytr == 0).sum())
        class_w = torch.tensor([1.0, max(1.0, neg / pos)], dtype=torch.float)

        torch.manual_seed(seed)
        model = _make_model("gat", self.bank.num_apis, 2, "cpu",
                            self.heads, self.hidden, self.dropout)
        model = _train_one(model, loader_tr, loader_va, "cpu", self.epochs,
                           1e-3, class_w, patience=self.patience)

        # one forward pass over everything; votes are lookups from here on
        model.eval()
        out = np.empty(len(dl), dtype=np.float64)
        with torch.no_grad():
            pos_w = 0
            for batch in DataLoader(dl, batch_size=128, shuffle=False):
                p = torch.softmax(model(batch), dim=1)[:, 1].cpu().numpy()
                out[pos_w:pos_w + len(p)] = p
                pos_w += len(p)
        self._scores = out
        self.clf = model
        return self

    def vote(self, X, idx=None):
        """Scores come from the cached forward pass; abstention from X."""
        n = X.shape[0]
        if self.clf is None or self._scores is None:
            return np.full(n, np.nan), np.ones(n, dtype=bool)
        if idx is None:
            raise ValueError("GATNode.vote needs dataset indices (idx)")
        p = self._scores[np.asarray(idx)]
        if self.compromised:
            p = 1.0 - p                       # §3.2 inversion
        X_local = self._transform_local_tfidf(X)
        if X_local is None:
            return np.full(n, np.nan), np.ones(n, dtype=bool)
        abstain = self.novelty.score_samples(X_local) < self.nov_threshold
        p = np.where(abstain, np.nan, p)
        return p, abstain

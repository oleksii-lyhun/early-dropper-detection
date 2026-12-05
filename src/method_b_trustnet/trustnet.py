"""Method B — TrustNet-R (SPEC §3): federated detection with node trust.

Four defects of 3.3 this addresses (§3.1), each with the construction that
answers it:

  1. shard GATs scored F1 0.25-0.30 and drifted more between runs than the
     effects being measured  ->  the node base is an RF over API n-grams, which
     is deterministic on a fixed machine (B-abl2 keeps a GAT arm for contrast);
  2. the honeypot layer punished IGNORANCE as if it were dishonesty -- honest
     nodes disagreed with decoys from families they had never seen  ->  nodes
     ABSTAIN on inputs their own training distribution does not cover
     (IsolationForest over TF-IDF n-grams, novelty > train q95), and abstention
     never updates trust;
  3. max aggregation was permissive enough to satisfy C3 without detecting
     anything  ->  trust-weighted MEAN (§0.4 bans max as a recall device);
  4. the family scenario credited decoys drawn from outside a node's own shard
     ->  those decoys are excluded from that node's trust update.

Trust is a Beta reputation on VOTES ONLY. Eviction needs both an absolute floor
and a relative one (tau < tau_min AND tau < median - 0.10), so a round where
every node looks bad evicts nobody.
"""
from __future__ import annotations

import numpy as np

TAU_MIN = 0.40            # D-5a
EVICT_MARGIN = 0.10       # §3.2


class Node:
    """One federated participant: a detector, a novelty filter, a reputation."""

    def __init__(self, node_id: int, shard_idx: np.ndarray, families: set,
                 *, alpha_eta: float):
        if not 0.0 < alpha_eta < 1.0:
            raise ValueError("alpha_eta must be strictly between 0 and 1")
        self.id = node_id
        self.shard_idx = shard_idx
        self.families = families
        self.alpha_eta = float(alpha_eta)
        self.alpha = 1.0          # Beta(1,1): prior trust 0.5
        self.beta = 1.0
        self.compromised = False
        self.clf = None
        self.novelty = None
        self.tfidf = None
        self.feature_mask = None
        self.nov_threshold = np.inf
        self.evicted = False

    @property
    def tau(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def fit(self, X, y, seed: int):
        from sklearn.ensemble import IsolationForest, RandomForestClassifier
        Xs, ys = X[self.shard_idx], y[self.shard_idx]
        if len(np.unique(ys)) < 2:            # degenerate shard: abstain always
            self.clf = None
            return self
        Xs = self._fit_local_tfidf(Xs)
        if Xs is None:                        # no reproducible local vocabulary
            self.clf = None
            return self
        self.clf = RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                          n_jobs=1, random_state=seed,
                                          min_samples_leaf=2).fit(Xs, ys)
        self.novelty = IsolationForest(n_estimators=100, random_state=seed,
                                       n_jobs=1).fit(Xs)
        # calibrate the novelty bar on the node's OWN training distribution
        s = self.novelty.score_samples(Xs)
        self.nov_threshold = float(np.quantile(s, self.alpha_eta))
        return self

    def _fit_local_tfidf(self, Xs):
        """Fit vocabulary support and IDF on this node's fit rows only."""
        from scipy import sparse
        from sklearn.feature_extraction.text import TfidfTransformer

        if sparse.issparse(Xs):
            mask = np.asarray(Xs.getnnz(axis=0)).ravel() > 0
        else:
            mask = np.any(np.asarray(Xs) != 0, axis=0)
        self.feature_mask = np.asarray(mask, dtype=bool)
        if not self.feature_mask.any():
            self.tfidf = None
            return None
        local_counts = Xs[:, self.feature_mask]
        self.tfidf = TfidfTransformer().fit(local_counts)
        return self.tfidf.transform(local_counts).tocsr()

    def _transform_local_tfidf(self, X):
        if self.tfidf is None or self.feature_mask is None:
            return None
        return self.tfidf.transform(X[:, self.feature_mask]).tocsr()

    def vote(self, X, idx=None):
        """(scores, abstain_mask). Abstention is 'I have not seen this', not 0.5.

        `idx` is the dataset-level index of the rows in `X`. This base ignores
        it — an RF scores the rows it is handed. It exists so B-abl2's GAT node
        (`gat_node.GATNode`), which is addressed by graph id rather than by
        feature row, can share every call site unchanged.
        """
        n = X.shape[0]
        X_local = self._transform_local_tfidf(X)
        if self.clf is None or X_local is None:
            return np.full(n, np.nan), np.ones(n, dtype=bool)
        p = self.clf.predict_proba(X_local)[:, 1]
        if self.compromised:
            p = 1.0 - p                       # §3.2 inversion
        abstain = self.novelty.score_samples(X_local) < self.nov_threshold
        p = np.where(abstain, np.nan, p)
        return p, abstain


def make_shards(train_idx, families, n_nodes: int, scenario: str, rng):
    """Partition the training fold across nodes (§3.3)."""
    tr = np.asarray(train_idx)
    if scenario == "random":
        perm = rng.permutation(len(tr))
        return [tr[perm[i::n_nodes]] for i in range(n_nodes)]
    if scenario == "imbalanced":
        perm = rng.permutation(len(tr))
        w = np.array([0.4, 0.25, 0.15, 0.12, 0.08])[:n_nodes]
        w = w / w.sum()
        cuts = np.cumsum((w * len(tr)).astype(int))[:-1]
        return [s for s in np.split(tr[perm], cuts)]
    # family: whole families to one node -- the non-IID case the method is for
    fams = sorted({families[i] for i in tr})
    rng.shuffle(fams)
    assign = {f: i % n_nodes for i, f in enumerate(fams)}
    return [tr[[assign[families[i]] == k for i in tr]] for k in range(n_nodes)]


def run_round(nodes, X, y, families, test_idx, decoy_idx, scenario: str,
              tau_min: float = TAU_MIN, use_abstention: bool = True):
    """One federated round: decoy probes update trust, then aggregate on test.

    Decoys are labelled probes. A node's trust moves only on decoys it actually
    VOTED on; abstentions are neither rewarded nor punished, which is the whole
    point of defect 2. In the family scenario a decoy whose family is outside
    the node's shard is skipped entirely (§3.2).
    """
    # --- trust update on decoys ---
    for nd in nodes:
        if nd.clf is None:
            continue
        keep = decoy_idx
        if scenario == "family":
            keep = np.asarray([i for i in decoy_idx if families[i] in nd.families])
        if len(keep) == 0:
            continue
        p, abst = nd.vote(X[keep], keep)
        if not use_abstention:
            abst = np.zeros(len(keep), dtype=bool)
            p = np.where(np.isnan(p), 0.5, p)
        voted = ~abst & ~np.isnan(p)
        if not voted.any():
            continue
        correct = ((p[voted] >= 0.5).astype(int) == y[keep][voted])
        nd.alpha += float(correct.sum())
        nd.beta += float((~correct).sum())

    # --- eviction: absolute AND relative (§3.2) ---
    taus = np.array([nd.tau for nd in nodes])
    med = float(np.median(taus))
    for nd, t in zip(nodes, taus):
        nd.evicted = bool(t < tau_min and t < med - EVICT_MARGIN)

    # --- aggregate on the test fold ---
    active = [nd for nd in nodes if not nd.evicted and nd.clf is not None]
    n = len(test_idx)
    if not active:
        return np.full(n, np.nan), np.ones(n, dtype=bool), taus
    P = np.full((len(active), n), np.nan)
    for r, nd in enumerate(active):
        p, abst = nd.vote(X[test_idx], test_idx)
        if not use_abstention:
            p = np.where(np.isnan(p), 0.5, p)
        P[r] = p
    W = np.array([nd.tau for nd in active])[:, None] * np.ones((1, n))
    W = np.where(np.isnan(P), 0.0, W)
    num = np.nansum(np.where(np.isnan(P), 0.0, P) * W, axis=0)
    den = W.sum(axis=0)
    unknown = den == 0                        # every node abstained
    scores = np.where(unknown, np.nan, num / np.maximum(den, 1e-12))
    return scores, unknown, np.array([nd.tau for nd in nodes])


def probes_to_detection(nodes, X, y, families, decoy_idx, scenario: str,
                        tau_min: float = TAU_MIN, use_abstention: bool = True):
    """How many labelled probes are needed before each compromised node is evicted.

    C-B1's second half asks for the NUMBER OF PROBES to a decision, but
    `run_round` spends a fixed decoy budget and checks eviction once at the end,
    so it can only answer "was it caught", never "how fast" (amendment 4).

    Here decoys arrive ONE AT A TIME and the §3.2 eviction rule is evaluated
    after every probe, which is what an operator running a honeypot actually
    does. Returns (per_node_probe_count, n_probes_offered):
    `per_node_probe_count[i]` is the 1-based probe index at which node i first
    satisfied the eviction rule, or np.inf if it never did.

    Deliberately non-destructive: node trust is copied, not mutated, so calling
    this cannot perturb a `run_round` result computed from the same nodes.
    """
    alpha = np.array([nd.alpha for nd in nodes], dtype=float)
    beta = np.array([nd.beta for nd in nodes], dtype=float)
    first = np.full(len(nodes), np.inf)

    # Per-node probe eligibility, matching run_round: in the family scenario a
    # node never sees a decoy from outside its own shard (§3.2).
    eligible = []
    for nd in nodes:
        if nd.clf is None:
            eligible.append(set())
        elif scenario == "family":
            eligible.append({i for i in decoy_idx if families[i] in nd.families})
        else:
            eligible.append(set(decoy_idx))

    for step, d in enumerate(decoy_idx, start=1):
        for j, nd in enumerate(nodes):
            if nd.clf is None or d not in eligible[j]:
                continue
            p, abst = nd.vote(X[[d]], np.array([d]))
            if not use_abstention:
                abst = np.zeros(1, dtype=bool)
                p = np.where(np.isnan(p), 0.5, p)
            if abst[0] or np.isnan(p[0]):
                continue                      # abstention never moves trust
            if (int(p[0] >= 0.5) == y[d]):
                alpha[j] += 1.0
            else:
                beta[j] += 1.0
        taus = alpha / (alpha + beta)
        med = float(np.median(taus))
        newly = (taus < tau_min) & (taus < med - EVICT_MARGIN) & ~np.isfinite(first)
        first[newly] = step
    return first, len(decoy_idx)


def majority_vote(nodes, X, test_idx, use_abstention: bool = True):
    """Unweighted majority of the same votes — the §3.4 C-B3 comparator."""
    active = [nd for nd in nodes if nd.clf is not None]
    n = len(test_idx)
    if not active:
        return np.full(n, np.nan)
    P = np.full((len(active), n), np.nan)
    for r, nd in enumerate(active):
        p, abst = nd.vote(X[test_idx], test_idx)
        if not use_abstention:
            p = np.where(np.isnan(p), 0.5, p)
        P[r] = p
    with np.errstate(invalid="ignore"):
        return np.nanmean(P, axis=0)

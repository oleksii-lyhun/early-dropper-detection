"""Method C — WinMIL (SPEC §4): windowed multiple-instance detection.

Premise, restated per D-2. The spec's §4.1 says the long tercile is a coin flip.
Under the normative fold-averaged aggregation it is not: RF reaches 0.6322
there. The real defect is the SPREAD — RF falls from 0.786 (short) to 0.632
(long) and its score correlates with trace length at rho = -0.256. WinMIL
attacks that by scoring fixed-length windows and aggregating, so a long trace
cannot be scored differently just for being long.

Construction (§4.2):
  * windows of L calls, stride S, capped at `max_windows` per sample (D-3),
    selected on a uniform grid over the trace so coverage is not front-loaded;
  * each window scored by an RF over its own API unigram+bigram counts, the
    window inheriting the bag label (MIL);
  * bag score = mean of the top-k window scores.

Leakage control: the n-gram column space is masked to n-grams SEEN IN THE
TRAINING FOLD (§4.2). The integer feature index is a fixed identity encoding,
not a fitted transform, so masking is exactly equivalent to fitting a vocabulary
on train and is far cheaper than a DictVectorizer over ~150k windows.

Per-window scores are cached, which makes the §4.4 k and aggregator ablations
free: they are post-hoc functions of the same scores. Only L and the feature
set require retraining.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from src.common import progress as P

# Aggregators for §4.4. All operate on one sample's window scores.
def agg_topk_mean(scores: np.ndarray, k: int) -> float:
    if len(scores) == 0:
        return 0.0
    k = min(max(1, k), len(scores))
    return float(np.sort(scores)[-k:].mean())


def agg_max(scores: np.ndarray, k: int = 1) -> float:
    return float(scores.max()) if len(scores) else 0.0


def agg_mean(scores: np.ndarray, k: int = 1) -> float:
    return float(scores.mean()) if len(scores) else 0.0


def agg_noisy_or(scores: np.ndarray, k: int = 1) -> float:
    if len(scores) == 0:
        return 0.0
    p = np.clip(scores, 1e-6, 1 - 1e-6)
    return float(1.0 - np.exp(np.log1p(-p).sum()))


AGGREGATORS = {"topk_mean": agg_topk_mean, "max": agg_max,
               "mean": agg_mean, "noisy_or": agg_noisy_or}


def window_bounds(n_calls: int, L: int, S: int, max_windows: int) -> np.ndarray:
    """Start offsets of the windows for one trace (D-3 cap applied).

    Windows shorter than L are kept only when the trace itself is shorter than
    L — otherwise a ragged tail window would be scored on fewer calls than every
    other window, which is the length dependence the method exists to remove.
    """
    if n_calls <= L:
        return np.zeros(1, dtype=np.int64)
    starts = np.arange(0, n_calls - L + 1, S, dtype=np.int64)
    if len(starts) > max_windows:
        pick = np.unique(np.round(np.linspace(0, len(starts) - 1, max_windows)).astype(int))
        starts = starts[pick]
    return starts


class WindowIndex:
    """Window -> (sample, slice) index plus the sparse n-gram design matrix.

    Built once per (L, S, cap) over the whole corpus: the matrix does not depend
    on the fold, only the column mask and the model do.
    """

    def __init__(self, streams: dict, shas: list[str], n_api: int,
                 L: int, S: int, max_windows: int, use_predicates: bool = False,
                 preds: dict | None = None, n_pred: int = 0, label: str = "index"):
        self.L, self.S, self.max_windows = L, S, max_windows
        self.n_api = n_api
        self.use_predicates = use_predicates
        # column layout: [unigram | bigram | (optional) predicate unigram]
        self.n_uni = n_api
        self.n_bi = n_api * n_api
        self.n_pred = n_pred if use_predicates else 0
        self.n_features = self.n_uni + self.n_bi + self.n_pred

        rows, cols, data, owner = [], [], [], []
        w = 0
        prog = P.Progress(len(shas), label, every=max(1, len(shas) // 8))
        for si, sha in enumerate(shas):
            prog.step()
            a = streams[sha]["api"].astype(np.int64)
            if len(a) == 0:
                continue
            big = a[:-1] * n_api + a[1:] if len(a) > 1 else np.empty(0, dtype=np.int64)
            p = preds[sha].astype(np.int64) if (use_predicates and preds) else None
            for s0 in window_bounds(len(a), L, S, max_windows):
                e0 = min(s0 + L, len(a))
                u, cu = np.unique(a[s0:e0], return_counts=True)
                rows.append(np.full(len(u), w)); cols.append(u); data.append(cu)
                if e0 - s0 > 1:
                    b, cb = np.unique(big[s0:e0 - 1], return_counts=True)
                    rows.append(np.full(len(b), w)); cols.append(b + self.n_uni)
                    data.append(cb)
                if p is not None:
                    q, cq = np.unique(p[s0:e0], return_counts=True)
                    rows.append(np.full(len(q), w))
                    cols.append(q + self.n_uni + self.n_bi); data.append(cq)
                owner.append(si)
                w += 1
        prog.done()
        self.owner = np.asarray(owner, dtype=np.int32)
        self.shas = list(shas)
        self.X = sparse.csr_matrix(
            (np.concatenate(data).astype(np.float32),
             (np.concatenate(rows), np.concatenate(cols))),
            shape=(w, self.n_features))
        self.n_windows = w

    def windows_of(self, sample_idx: np.ndarray) -> np.ndarray:
        """Row indices of every window belonging to the given sample indices."""
        return np.flatnonzero(np.isin(self.owner, sample_idx))


def train_score_fold(idx: WindowIndex, y_bag: np.ndarray,
                     fit_samples: np.ndarray, score_samples: np.ndarray,
                     seed: int, n_estimators: int = 200,
                     n_jobs: int = -1):
    """Fit the window RF on `fit_samples`, return per-window scores for
    `score_samples` and the owning sample index of each.

    The column mask implements §4.2's "vocabulary from the training fold only":
    any n-gram unseen in the fitting windows is zeroed everywhere, so it cannot
    inform a split or a prediction.
    """
    from sklearn.ensemble import RandomForestClassifier

    wf = idx.windows_of(fit_samples)
    ws = idx.windows_of(score_samples)
    Xf = idx.X[wf]

    seen = np.asarray((Xf != 0).sum(axis=0)).ravel() > 0
    keep = np.flatnonzero(seen)
    Xf = Xf[:, keep]
    yf = y_bag[idx.owner[wf]]

    clf = RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced",
                                 n_jobs=n_jobs, random_state=seed, min_samples_leaf=2)
    clf.fit(Xf, yf)
    scores = clf.predict_proba(idx.X[ws][:, keep])[:, 1]
    return scores, idx.owner[ws], len(keep)


def aggregate(scores: np.ndarray, owners: np.ndarray, sample_idx: np.ndarray,
              rule: str = "topk_mean", k: int = 3) -> np.ndarray:
    """Bag scores for `sample_idx`, in that order."""
    fn = AGGREGATORS[rule]
    order = np.argsort(owners, kind="stable")
    o_sorted, s_sorted = owners[order], scores[order]
    bounds = np.searchsorted(o_sorted, sample_idx, side="left")
    ends = np.searchsorted(o_sorted, sample_idx, side="right")
    return np.asarray([fn(s_sorted[b:e], k) for b, e in zip(bounds, ends)])

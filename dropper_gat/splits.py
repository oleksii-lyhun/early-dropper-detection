"""Train/test splitting that prevents leakage.

family_disjoint_kfold : k folds where no family appears in two folds
temporal_split        : train on samples before a cutoff date, test after
"""
import numpy as np


def family_disjoint_kfold(meta_df, k=5, seed=0):
    """Yield (train_idx, test_idx) so that families never cross folds.

    meta_df must have a 'family' column. Benign samples typically share the
    family label 'benign'; to avoid putting all benign in one fold we split
    benign by sha256 hash buckets instead of by the single 'benign' family.
    """
    rng = np.random.default_rng(seed)
    fams = {}
    for i, row in meta_df.reset_index(drop=True).iterrows():
        fam = row["family"] or "unknown"
        if fam in ("benign", "", "unknown"):
            fam = f"_bucket_{int(row['sha256'][:8], 16) % (k * 4)}"  # spread out
        fams.setdefault(fam, []).append(i)

    fam_keys = list(fams.keys())
    rng.shuffle(fam_keys)
    fold_of = {f: j % k for j, f in enumerate(fam_keys)}

    for fold in range(k):
        test_idx, train_idx = [], []
        for fam, idxs in fams.items():
            (test_idx if fold_of[fam] == fold else train_idx).extend(idxs)
        yield np.asarray(sorted(train_idx)), np.asarray(sorted(test_idx))


def temporal_split(meta_df, cutoff, date_col="first_seen"):
    """Return (train_idx, test_idx): train = dates < cutoff, test = dates >= cutoff."""
    import pandas as pd
    d = meta_df.reset_index(drop=True).copy()
    dates = pd.to_datetime(d[date_col], errors="coerce")
    cut = pd.to_datetime(cutoff)
    train_idx = np.where(dates < cut)[0]
    test_idx = np.where(dates >= cut)[0]
    return np.asarray(sorted(train_idx)), np.asarray(sorted(test_idx))


def holdout_val(train_idx, frac=0.15, seed=0):
    """Carve a validation set out of a training index array."""
    rng = np.random.default_rng(seed)
    idx = np.array(train_idx)
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * frac))
    return idx[n_val:], idx[:n_val]

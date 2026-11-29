"""Score-scale-preserving calibration helper for Method E."""
from __future__ import annotations

import numpy as np


def require_binary_fit_val(y, fit, val, seed: int, fold: int) -> None:
    """Fail closed when fitting or K-selection lacks one binary class."""
    for name, idx in (("fit", fit), ("val", val)):
        classes = np.unique(np.asarray(y)[idx])
        if not np.array_equal(classes, [0, 1]):
            raise ValueError(
                f"seed={seed} fold={fold}: {name} has binary classes "
                f"{classes.tolist()}, expected [0, 1]; K selection/calibration "
                "would be undefined"
            )


def checked_inner_indices(inner, by, y, selection_sha, calibration_sha, family_of,
                          seed: int, fold: int):
    """Validate every inner split before fitting any candidate K.

    Calibration is held out from the entire selection pool, not just from an
    individual inner fit. Missing classes invalidate the procedure; they are
    never skipped or assigned chance AUC.
    """
    pool, calibration = set(selection_sha), set(calibration_sha)
    if pool & calibration:
        raise ValueError("K-selection and calibration samples overlap")
    def families(shas):
        return {family_of[s] for s in shas}

    if families(pool) & families(calibration):
        raise ValueError("K-selection and calibration families overlap")
    if len(inner) < 2:
        raise ValueError("Inner CV requires at least two nonempty splits")
    checked, held_out = [], []
    for inner_fold, (train_sha, val_sha) in enumerate(inner):
        train, val = set(train_sha), set(val_sha)
        if train & val or train | val != pool:
            raise ValueError(f"inner_fold={inner_fold}: invalid selection partition")
        if families(train) & families(val):
            raise ValueError(f"inner_fold={inner_fold}: families overlap")
        train_idx = np.array([by[s] for s in train_sha], dtype=int)
        val_idx = np.array([by[s] for s in val_sha], dtype=int)
        require_binary_fit_val(y, train_idx, val_idx, seed, fold)
        checked.append((train_idx, val_idx))
        held_out.extend(val_sha)
    if len(held_out) != len(pool) or set(held_out) != pool:
        raise ValueError("Each selection sample must be held out exactly once")
    return checked


def fit_val_test_scores(feats, fit, val, test, y, seed):
    """Fit once on ``fit`` and score ``val`` and ``test`` without refitting."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction import DictVectorizer

    vec = DictVectorizer(sparse=True)
    vec.fit([feats[i] for i in fit])
    x = vec.transform(feats)
    clf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(x[fit], y[fit])
    return clf.predict_proba(x[val])[:, 1], clf.predict_proba(x[test])[:, 1]

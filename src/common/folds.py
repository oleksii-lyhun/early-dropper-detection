"""P0.1 — fold assignment: export, load, verify.

SPEC_remont_metodiv_v1 §1.2. The 25 folds (5 seeds x family-disjoint 5-fold) of
the frozen n=2004 run are recoverable two independent ways, and they agree
exactly (verified 2026-07-31):

  1. READ  — `runs/results_final/predictions.csv` records (sha256, seed, fold)
             for every sample x seed of the adjudicated-label run.
  2. REPLAY — `dropper_gat.splits.family_disjoint_kfold` is a pure function of
             (meta rows in pickle order, `family` column, seed). Replaying it
             over `data/frozen_run_meta.csv` reproduces arm 1 with match=1.0000
             on all 2004 samples for all 5 seeds.

Arm 2 matters because it means folds stay reproducible even if the predictions
CSV is lost, and it independently confirms that `frozen_run_meta.csv` preserves
the pickle row order the splitter depends on.

Note `--labels` in the 2004 run overrides `label` only, never `family`, so the
adjudication does NOT move fold boundaries: the original-label and
adjudicated-label runs share identical fold assignments. Verify with
`verify_folds(...)` against both predictions files before relying on it.
"""
from __future__ import annotations

import json
import os

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common import snapshot as _snap  # noqa: E402

# Sources of record, resolved through the active snapshot (SNAPSHOT env var,
# default v2) so v2 commands keep reading exactly what they always read.
FROZEN_META = _snap.path("meta")
FOLDS_JSON = _snap.path("folds")
PREDICTIONS_ADJUDICATED = _snap.path("predictions")
PREDICTIONS_ORIGINAL = os.path.join(REPO_ROOT, "runs", "results_full", "predictions.csv")

N_SEEDS = 5
K_FOLDS = 5
N_SAMPLES = 2004


def folds_from_predictions(path: str = PREDICTIONS_ADJUDICATED,
                           model: str = "gat") -> pd.DataFrame:
    """Read fold assignment out of a frozen predictions CSV.

    Returns a long frame [sha256, seed, fold]. One model is enough — every model
    in a run shares the folds — but which one is a parameter so the invariant can
    be cross-checked across models.
    """
    p = pd.read_csv(path, usecols=["model", "seed", "fold", "sha256"])
    fa = p[p.model == model][["sha256", "seed", "fold"]].drop_duplicates()
    _assert_wellformed(fa, f"{path} (model={model})")
    return fa.reset_index(drop=True)


def folds_from_replay(meta_csv: str = FROZEN_META, seeds: int = N_SEEDS,
                      k: int = K_FOLDS) -> pd.DataFrame:
    """Recompute fold assignment by replaying the original splitter.

    Imports the production splitter rather than reimplementing it — a
    reimplementation that drifted would silently invalidate every paired test.
    """
    import sys
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    from dropper_gat import splits  # noqa: PLC0415  (deliberate: single source of truth)

    meta = pd.read_csv(meta_csv)
    rows = []
    for seed in range(seeds):
        for fold, (_tr, te) in enumerate(splits.family_disjoint_kfold(meta, k=k, seed=seed)):
            for i in te:
                rows.append({"sha256": meta.sha256.iloc[i], "seed": seed, "fold": fold})
    fa = pd.DataFrame(rows)
    _assert_wellformed(fa, f"replay({meta_csv})")
    return fa


def _assert_wellformed(fa: pd.DataFrame, source: str) -> None:
    """Every sample appears exactly once per seed — i.e. the folds partition."""
    dup = fa.groupby(["sha256", "seed"]).fold.nunique()
    if (dup > 1).any():
        bad = dup[dup > 1].index.tolist()[:5]
        raise ValueError(f"{source}: sample assigned to >1 fold within a seed, e.g. {bad}")
    per_seed = fa.groupby("seed").sha256.nunique()
    if per_seed.nunique() != 1:
        raise ValueError(f"{source}: seeds cover different sample counts: {per_seed.to_dict()}")


def verify_folds(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Compare two fold assignments. Returns a report dict; never raises.

    `match` is the fraction of (sha256, seed) pairs landing in the same fold.
    Anything below 1.0 means the two arms disagree and P0.1 is NOT satisfied.
    """
    ka, kb = a.set_index(["sha256", "seed"]).fold, b.set_index(["sha256", "seed"]).fold
    common = ka.index.intersection(kb.index)
    match = float((ka.loc[common] == kb.loc[common]).mean()) if len(common) else 0.0
    return {
        "n_a": int(len(ka)), "n_b": int(len(kb)), "n_common": int(len(common)),
        "match": match, "exact": bool(match == 1.0 and len(common) == len(ka) == len(kb)),
    }


def export(out_path: str = FOLDS_JSON, provenance: str = "predictions+replay") -> dict:
    """Write `folds_v2.json`: {sha256: {"0": fold, ..., "4": fold}} plus a header.

    Runs BOTH arms and refuses to write unless they agree exactly, so the
    artefact can never encode a fold assignment that only one source supports.
    """
    a = folds_from_predictions()
    b = folds_from_replay()
    rep = verify_folds(a, b)
    if not rep["exact"]:
        raise SystemExit(f"P0.1 FAILED: predictions and replay disagree -> {rep}")

    wide = a.pivot(index="sha256", columns="seed", values="fold")
    payload = {
        "_header": {
            "spec": "SPEC_remont_metodiv_v1 §1.2 P0.1",
            "n_samples": int(len(wide)),
            "n_seeds": int(wide.shape[1]),
            "k_folds": K_FOLDS,
            "provenance": provenance,
            "sources": {
                "predictions": os.path.relpath(PREDICTIONS_ADJUDICATED, REPO_ROOT),
                "replay_meta": os.path.relpath(FROZEN_META, REPO_ROOT),
                "splitter": "dropper_gat.splits.family_disjoint_kfold",
            },
            "verification": rep,
        },
        "folds": {sha: {str(c): int(v) for c, v in row.items()}
                  for sha, row in wide.iterrows()},
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
    return payload["_header"]


def load(path: str = FOLDS_JSON) -> pd.DataFrame:
    """Load `folds_v2.json` back into the long [sha256, seed, fold] frame."""
    with open(path) as fh:
        payload = json.load(fh)
    rows = [{"sha256": sha, "seed": int(s), "fold": int(f)}
            for sha, per_seed in payload["folds"].items()
            for s, f in per_seed.items()]
    return pd.DataFrame(rows)


def train_test(fa: pd.DataFrame, seed: int, fold: int):
    """(train_sha, test_sha) for one (seed, fold) cell, as sorted lists."""
    g = fa[fa.seed == seed]
    te = sorted(g[g.fold == fold].sha256)
    tr = sorted(g[g.fold != fold].sha256)
    return tr, te


if __name__ == "__main__":
    hdr = export()
    print(json.dumps(hdr, indent=2))

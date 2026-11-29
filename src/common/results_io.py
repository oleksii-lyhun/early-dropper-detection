"""Writer/reader for the §1.3 results layout.

    results/{method}/{run_id}/folds.parquet
    results/{method}/{run_id}/summary.json

`summary.json` carries the git hash, the config and the seeds, so a run is
self-describing: §0.1 requires that a frozen criterion be checkable against the
exact code and config that produced the numbers.

Layout per D-8: §7 says `results/{method}/{run_id}/`, but `results/` is
write-up-only by commit 209c21f, so generated output goes to
`runs/repair/{method}/{run_id}/` instead. Markdown reports go to `docs/repair/`
because `reports/` is the CAPE corpus. `RESULTS_ROOT` is the single switch.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone

import pandas as pd

from . import metrics as m

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS_ROOT = os.path.join(REPO_ROOT, "runs", "repair")      # D-8
REPORTS_ROOT = os.path.join(REPO_ROOT, "docs", "repair")      # D-8


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                                      text=True, stderr=subprocess.DEVNULL)
        return bool(out.strip())
    except Exception:  # noqa: BLE001
        return True


def run_dir(method: str, run_id: str, create: bool = True) -> str:
    d = os.path.join(RESULTS_ROOT, method, run_id)
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def write_folds(rows, method: str, run_id: str) -> str:
    """Validate against the §1.3 schema and write folds.parquet."""
    df = pd.DataFrame(list(rows))
    m.validate_frame(df)
    df = df[m.FOLD_COLUMNS + [c for c in df.columns if c not in m.FOLD_COLUMNS]]
    path = os.path.join(run_dir(method, run_id), "folds.parquet")
    try:
        df.to_parquet(path, index=False)
    except (ImportError, ValueError) as e:
        raise SystemExit(f"parquet engine unavailable ({e}). `pip install pyarrow` "
                         f"— see QUESTIONS_v1.md Q-E1") from e
    return path


def variant_intervals(method: str, run_id: str,
                      metrics=("roc_auc", "pr_auc", "f1", "recall",
                               "fpr_total")) -> dict:
    """Per-(variant, tercile) mean and 95% CI half-width, as §1.3 requires.

    Read back from the parquet that `write_folds` just wrote rather than
    recomputed from the caller's rows: the artifact is what a reader will
    check, so the interval has to describe the artifact.

    Fold-averaged with a t interval, matching D-2 and the report tables. The
    fold is the unit here; it is NOT the Nadeau-Bengio correction, which
    applies to the paired TESTS in `comparisons` and is reported there.
    """
    from src.common import stats as ST
    try:
        df = read_folds(method, run_id)
    except Exception:  # noqa: BLE001 — a summary must still be written
        return {}
    out = {}
    for (v, t), g in df.groupby(["variant", "tercile"]):
        cell = {}
        for m_ in metrics:
            if m_ not in g:
                continue
            mean, half = ST.mean_ci(g[m_], use_t=True)
            cell[m_] = {"mean": mean, "ci95_halfwidth": half,
                        "ci95": [mean - half, mean + half]}
        cell["n_folds"] = int(len(g))
        out[f"{v}|{t}"] = cell
    return out


def write_summary(method: str, run_id: str, config: dict, seeds, aggregates: dict,
                  comparisons: list[dict], notes: str = "") -> str:
    payload = {
        "method": method,
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_hash": git_hash(),
        "git_dirty": git_dirty(),
        "spec": "specs/SPEC_remont_metodiv_v1.md",
        "config": config,
        "seeds": list(seeds),
        "aggregates": aggregates,
        "intervals_95ci": variant_intervals(method, run_id),
        "comparisons": comparisons,
        "notes": notes,
    }
    path = os.path.join(run_dir(method, run_id), "summary.json")
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
    return path


def report_path(name: str) -> str:
    """Path for a markdown report under `docs/repair/` (D-8)."""
    os.makedirs(REPORTS_ROOT, exist_ok=True)
    return os.path.join(REPORTS_ROOT, name)


def read_folds(method: str, run_id: str) -> pd.DataFrame:
    df = pd.read_parquet(os.path.join(run_dir(method, run_id, create=False),
                                      "folds.parquet"))
    m.validate_frame(df)
    return df

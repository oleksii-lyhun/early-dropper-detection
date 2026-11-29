"""Which data snapshot a run reads. Selected by the SNAPSHOT env var.

    SNAPSHOT=v3 python -m src.method_c_winmil.run --run-id c_v3

Default is `v2`, so every existing command keeps reading exactly what it read
before and the committed v2 results stay reproducible without edits.

Snapshot v3 (§5) is not v2-plus-more-benign: it REPLACES the benign class
(486 length-balanced samples for 58 long-trace ones), which changes pi
0.3034 -> 0.2500 and forces new folds, because family-disjointness is a
property of the actual family list. Every artifact below therefore has a v3
counterpart, and mixing them silently — v2 folds against v3 samples, say —
would produce numbers that look fine and mean nothing. Resolving them in one
place is what stops that.

The RF anchor moves too. Criteria are stated relative to the baseline (C-C1 vs
RF+0.05, C-A3 vs 0.5x RF median F1, ...), and v2's frozen OOF scores are not
v3's baseline — they describe a different corpus. `predictions` points at the
snapshot's own scores.
"""
from __future__ import annotations

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_SNAPSHOTS = {
    "v2": {
        "meta": "data/frozen_run_meta.csv",
        "labels": "data/labels_final.csv",
        "folds": "data/folds_v2.json",
        "tokens": "data/token_streams_v2.pkl",
        "samples": "data/samples_full_cached.pkl",
        "predictions": "runs/results_final/predictions.csv",
    },
    "v3": {
        "meta": "data/frozen_run_meta_v3.csv",
        "labels": "data/labels_v3.csv",
        "folds": "data/folds_v3.json",
        "tokens": "data/token_streams_v3.pkl",
        "samples": "data/samples_v3_cached.pkl",
        "predictions": "runs/repair/v3/predictions_v3.csv",
    },
    # v3p2 = the SAME v3 corpus/folds re-tokenised under the SPEC v2 §1
    # predicate vocabulary (28 predicates: v1 + PATH_APPDATA, SIZE_GE_64K).
    # Directly comparable to v3 — only the token streams differ. Method A″.
    "v3p2": {
        "meta": "data/frozen_run_meta_v3.csv",
        "labels": "data/labels_v3.csv",
        "folds": "data/folds_v3.json",
        "tokens": "data/token_streams_v3p2.pkl",
        "samples": "data/samples_v3_cached.pkl",
        "predictions": "runs/repair/v3/predictions_v3.csv",
    },
    # v3e = v3 with the 206 Amendment-12 droppers' token streams replaced by the
    # network re-detonation (route=inetsim). Same meta/labels/folds/predictions,
    # so it is directly comparable to v3; only the tokens differ. Enrichment probe.
    "v3e": {
        "meta": "data/frozen_run_meta_v3.csv",
        "labels": "data/labels_v3.csv",
        "folds": "data/folds_v3.json",
        "tokens": "data/token_streams_v3e.pkl",
        "samples": "data/samples_v3_cached.pkl",
        "predictions": "runs/repair/v3/predictions_v3.csv",
    },
    # v4 = the SPEC v3 campaign snapshot. Built ALONGSIDE v3, never replacing it.
    # Malware is a wholly independent corpus (v4 campaign, route=inetsim): 175
    # dropper + 193 malware_other. Benign is REUSED from v3's pool (no fresh
    # benign detonation, decision 18.08.2026): 332 subsampled to hit pi=0.2500,
    # the same operating point as v3. Total 700, 362 families. Folds are new and
    # family-disjoint (replay-only bootstrap; see build note in folds_v4.json).
    # DISCLOSED DEVIATION: mwo=193 is 7 below the SPEC v3 §1.1 start-minimum 200;
    # proceeding by user decision, restated in every stream report. v3<->v4
    # comparisons are cross-environment. tokens/predictions appear after their
    # own build steps (token_streams_v4 for A'-v4; predictions_v4 = RF anchor).
    "v4": {
        "meta": "data/frozen_run_meta_v4.csv",
        "labels": "data/labels_v4.csv",
        "folds": "data/folds_v4.json",
        "tokens": "data/token_streams_v4.pkl",
        "samples": "data/samples_v4_cached.pkl",
        "predictions": "runs/repair/v4/predictions_v4.csv",
    },
}


def name() -> str:
    s = os.environ.get("SNAPSHOT", "v2").strip().lower()
    if s not in _SNAPSHOTS:
        raise ValueError(f"unknown SNAPSHOT={s!r}; known: {sorted(_SNAPSHOTS)}")
    return s


def path(key: str) -> str:
    snap = _SNAPSHOTS[name()]
    if key not in snap:
        raise KeyError(f"no {key!r} in snapshot {name()}")
    return os.path.join(REPO_ROOT, snap[key])


def describe() -> str:
    return f"snapshot={name()} " + " ".join(
        f"{k}={os.path.basename(v)}" for k, v in _SNAPSHOTS[name()].items())

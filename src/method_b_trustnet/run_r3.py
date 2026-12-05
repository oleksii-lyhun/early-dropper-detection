"""Method B‴ — multi-round rule-library exchange (SPEC v3 §6).

The single intervention over B″ (`run_r2`): accepted foreign rules join the
node's NEXT publication, so knowledge spreads transitively across R rounds. A
lone family-carrier node, which in one round has no neighbour to learn its
family from, can in round ≥2 receive it through an intermediary. Everything else
— receiver-local Wilson validation, the poison model, and source assessment —
is shared with B″.

R = 1 reproduces B″ exactly: the loop body runs once, no re-publication happens,
`accepted` and the reject/flag matrices are identical to `run_r2.evaluate_cell`.
Normative R = 3; reporting grid R ∈ {1, 2, 5} (R = 1 is the correctness anchor).

Safety note (C-B‴1): transitivity is prevented from spreading poison NOT by
removing nodes, but by per-hop re-validation — every receiver re-computes κ̂ on
its OWN negatives every round, so a poisoned rule that reaches an honest node
with enough local negatives is rejected before it can be re-published. Eviction
stays a measured flag (as in B″), not an enforced removal, so the only change
from B″ is the multi-round exchange. We additionally track, per honest node, how
many accepted rules originate from a compromised node (`n_poison_merged`) — a
direct leak counter the pre-registered detection metric would otherwise hide.

The Wilson level, tolerance, and all receiver/source minima are mandatory CLI
inputs.  Historical B‴ artifacts predate this implementation and are not
reinterpreted as Wilson-validated results.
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

from src.common import snapshot as SNAP  # noqa: E402
from src.common import folds as F, operating_point as OP  # noqa: E402
from src.common import progress as P, results_io as RIO, stats as ST  # noqa: E402
from src.common import features as FE  # noqa: E402
from src.method_a_seqrules import mining as MIN  # noqa: E402,F401  (used via helpers)
from src.method_a_seqrules.run import token_seqs, build_library  # noqa: E402
from scripts.dataset.build_token_streams import load as load_tokens  # noqa: E402
from src.method_b_trustnet import trustnet as T  # noqa: E402
from src.method_b_trustnet import rule_validation as RV  # noqa: E402
# frozen B″ pieces reused verbatim — never re-implemented, so R=1 stays ≡ B″
from src.method_b_trustnet.run_r2 import (  # noqa: E402
    N_NODES, _mine_poison, _score_lib, _validate_rules)

METHOD = "method_b_trustnet"


def _key(rule):
    return tuple(rule["tokens"])


def _flag_metrics(reject, pair_counts, comp, n_nodes, validation_policy):
    """B″ source assessment on one round's decisive receiver states."""
    flagged = np.zeros(n_nodes, dtype=bool)
    assessments = []
    for pub in range(n_nodes):
        assessment = RV.assess_source(
            {r: pair_counts.get((pub, r), RV.ReceiverRuleCounts())
             for r in range(n_nodes) if r != pub},
            min_evaluated_rules=validation_policy["min_evaluated_rules"],
            min_receivers=validation_policy["min_receivers"],
        )
        assessments.append(assessment)
        flagged[pub] = assessment.state is RV.SourceState.FLAGGED
    comp_arr = np.array([n in comp for n in range(n_nodes)])
    det_vals = []
    for pub in comp:
        rr = reject[pub, [c for c in range(n_nodes) if c != pub]]
        rr = rr[~np.isnan(rr)]
        if len(rr):
            det_vals.append(float(rr.mean()))
    detection = float(np.mean(det_vals)) if det_vals else np.nan
    false_evict = float(flagged[~comp_arr].mean()) if (~comp_arr).any() else np.nan
    n_undefined = sum(a.state is RV.SourceState.UNDEFINED for a in assessments)
    return flagged, detection, false_evict, n_undefined


def evaluate_cell(seqs, y, orig, fam_arr, fam_map, by, fa, seed, fold, scenario,
                  k_comp, cfg, n_tokens, target_fpr, deadline, r_grid,
                  validation_policy):
    """One (scenario, seed, fold) across R rounds; snapshot accepted at each R in
    r_grid and score there. Mining happens once; only exchange/score repeat."""
    tr_sha, te_sha = F.train_test(fa, seed, fold)
    te = np.array([by[s] for s in te_sha])
    fit_sha, val_sha = OP.family_disjoint_val(tr_sha, fam_map, seed=seed)   # D-6
    fit = np.array([by[s] for s in fit_sha])
    val = np.array([by[s] for s in val_sha])

    rng = np.random.default_rng(seed * 7919 + fold * 131 + k_comp)
    shards = T.make_shards(fit, fam_arr, N_NODES, scenario, rng)
    n_nodes = len(shards)
    comp = set(rng.choice(n_nodes, size=min(k_comp, n_nodes - 1),
                          replace=False).tolist()) if k_comp else set()

    # --- each node mines its LOCAL library once (byte-for-byte B″), tag origin ---
    libs_local = []
    for nid, shard in enumerate(shards):
        cfg_n = dict(cfg, seed=seed * 1000 + fold * 10 + nid)
        if nid in comp:
            rules = _mine_poison(seqs, shard, y, cfg_n, n_tokens, deadline)
        else:
            rules, _ = build_library(seqs, y, fam_arr, orig, shard, cfg_n,
                                     "full_L", deadline)
        for rr in rules:
            rr["_origin"] = nid
        libs_local.append(rules)

    published = [list(libs_local[n]) for n in range(n_nodes)]     # round-1 publication
    accepted = {r: [] for r in range(n_nodes)}
    held_keys = {r: {_key(x) for x in libs_local[r]} for r in range(n_nodes)}

    r_max = max(r_grid)
    snap_accepted = {}
    snap_reject = {}
    snap_pair_counts = {}
    for rnd in range(1, r_max + 1):
        reject = np.full((n_nodes, n_nodes), np.nan)
        pair_counts = {}
        for r in range(n_nodes):
            r_b = shards[r][orig[shards[r]] == "benign"]
            r_m = shards[r][orig[shards[r]] == "malware_other"]
            for pub in range(n_nodes):
                if pub == r or not published[pub]:
                    continue
                plist = published[pub]
                pats = [tuple(rule["tokens"]) for rule in plist]
                decisions = _validate_rules(seqs, r_b, r_m, pats,
                                            cfg["max_gap"], cfg["occ_cap"],
                                            validation_policy)
                counts = RV.count_rule_states(d.state for d in decisions)
                pair_counts[(pub, r)] = counts
                if counts.evaluated >= validation_policy["min_evaluated_rules"]:
                    reject[pub, r] = counts.rejected / counts.evaluated
                ok_idx = [j for j, d in enumerate(decisions)
                          if d.state is RV.RuleState.ACCEPTED]
                for j in ok_idx:
                    rule = plist[j]
                    k = _key(rule)
                    if k not in held_keys[r]:
                        held_keys[r].add(k)
                        accepted[r].append(rule)
        if rnd in r_grid:
            snap_accepted[rnd] = {r: list(accepted[r]) for r in range(n_nodes)}
            snap_reject[rnd] = reject.copy()
            snap_pair_counts[rnd] = dict(pair_counts)
        # transitive re-publication for the next round (the sole intervention)
        if rnd < r_max:
            for nid in range(n_nodes):
                published[nid] = (libs_local[nid] if nid in comp
                                  else libs_local[nid] + accepted[nid])

    # --- score + diagnostics at each R in the grid ---
    node_rows, diag_rows = [], []
    comp_arr = np.array([n in comp for n in range(n_nodes)])
    for R in r_grid:
        flagged, detection, false_evict, n_undefined = _flag_metrics(
            snap_reject[R], snap_pair_counts[R], comp, n_nodes,
            validation_policy)
        for nid in range(n_nodes):
            if nid in comp or not libs_local[nid]:
                continue
            local_rules = libs_local[nid]
            merged = local_rules + snap_accepted[R][nid]
            n_poison = sum(1 for x in snap_accepted[R][nid] if x.get("_origin") in comp)
            auc_l, rec_l, nl = _score_lib(seqs, fit, val, te, y, orig, local_rules,
                                          cfg["max_gap"], cfg["occ_cap"], target_fpr)
            auc_m, rec_m, nm = _score_lib(seqs, fit, val, te, y, orig, merged,
                                          cfg["max_gap"], cfg["occ_cap"], target_fpr)
            node_rows.append({"scenario": scenario, "R": R, "seed": int(seed),
                              "fold": int(fold), "node": nid,
                              "auc_local": auc_l, "auc_merged": auc_m,
                              "recall_local": rec_l, "recall_merged": rec_m,
                              "n_local": nl, "n_merged": nm, "n_poison_merged": n_poison})
        diag_rows.append({"scenario": scenario, "R": R, "seed": int(seed),
                          "fold": int(fold), "detection": detection,
                          "false_evict": false_evict,
                          "n_flagged_honest": int(flagged[~comp_arr].sum()),
                          "n_honest": int((~comp_arr).sum()),
                          "n_sources_undefined": int(n_undefined),
                          "n_rules_accepted": int(sum(
                              x.accepted for x in snap_pair_counts[R].values())),
                          "n_rules_rejected": int(sum(
                              x.rejected for x in snap_pair_counts[R].values())),
                          "n_rules_deferred": int(sum(
                              x.deferred for x in snap_pair_counts[R].values())),
                          "n_rules_incompatible": int(sum(
                              x.incompatible for x in snap_pair_counts[R].values()))})
    return node_rows, diag_rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--scenarios", default="random,family,imbalanced")
    ap.add_argument("--rounds", default="1,2,3,5", help="R grid; R=1 must reproduce B″")
    ap.add_argument("--normative-r", type=int, default=3, help="R at which criteria are judged")
    ap.add_argument("--k-comp", type=int, default=2)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--folds", default="0")
    ap.add_argument("--min-support", type=float, default=0.10)
    ap.add_argument("--kappa-b", type=float, default=0.80)
    ap.add_argument("--kappa-m", type=float, default=0.70)
    ap.add_argument("--min-families", type=int, default=5)
    ap.add_argument("--library-max", type=int, default=30)
    ap.add_argument("--max-gap", type=int, default=5)
    ap.add_argument("--occ-cap", type=int, default=128)
    ap.add_argument("--max-candidates-level", type=int, default=20000)
    ap.add_argument("--max-candidates-kappa", type=int, default=2500)
    ap.add_argument("--target-fpr", type=float, default=OP.TARGET_FPR_TOTAL)
    ap.add_argument("--alpha-kappa", type=float, required=True)
    ap.add_argument("--delta-kappa", type=float, required=True)
    ap.add_argument("--min-benign", type=int, required=True)
    ap.add_argument("--min-other-malware", type=int, required=True)
    ap.add_argument("--min-evaluated-rules", type=int, required=True)
    ap.add_argument("--min-receivers", type=int, required=True)
    ap.add_argument("--budget-s", type=float, default=9000)
    ap.add_argument("--aprime-folds",
                    default="runs/repair/method_a_seqrules/aprime_v4/folds.parquet",
                    help="centralized A′ folds parquet for the C-B‴2 recall bar")
    a = ap.parse_args(argv)
    validation_policy = {
        "kappa_b_min": a.kappa_b,
        "kappa_m_min": a.kappa_m,
        "delta_kappa": a.delta_kappa,
        "alpha_kappa": a.alpha_kappa,
        "min_benign": a.min_benign,
        "min_other_malware": a.min_other_malware,
        "min_evaluated_rules": a.min_evaluated_rules,
        "min_receivers": a.min_receivers,
    }
    RV.validate_policy(**validation_policy)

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
    y, orig = meta.y.values, meta.orig_label.values
    fam_arr = meta.family.fillna("unknown").values
    fam_map = dict(zip(meta.sha256, fam_arr))
    seqs = [token_seqs(tok, shas, True)[s] for s in shas]

    n_tokens = len(FE.CATEGORIES) * len(FE.PREDICATES)
    cfg = dict(use_predicates=True, use_kappa_M=True, seeding="frequency_all",
               scorer="learned", min_support_pos=a.min_support, kappa_B_min=a.kappa_b,
               kappa_M_min=a.kappa_m, min_families=a.min_families,
               library_max_rules=a.library_max, max_gap=a.max_gap, occ_cap=a.occ_cap,
               seed_frac=0.25, max_candidates_per_level=a.max_candidates_level,
               max_candidates_for_kappa=a.max_candidates_kappa, attention_weights=None)
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else sorted(fa.seed.unique())
    folds = [int(x) for x in a.folds.split(",")]
    scen = a.scenarios.split(",")
    r_grid = sorted(int(x) for x in a.rounds.split(","))

    dl = P.Deadline(a.budget_s, "B3/grid")
    cells = [(sc, sd, f) for sc in scen for sd in seeds for f in folds]
    prog = P.Progress(len(cells), "B3/grid")
    node_rows, diag = [], []
    for scenario, seed, fold in cells:
        if dl.check():
            break
        nr, dr = evaluate_cell(seqs, y, orig, fam_arr, fam_map, by, fa, seed, fold,
                               scenario, a.k_comp, cfg, n_tokens, a.target_fpr, dl,
                               r_grid, validation_policy)
        node_rows += nr
        diag += dr
        last = dr[-1] if dr else {"detection": np.nan}
        prog.step(f"{scenario} s{seed} f{fold} det@{r_grid[-1]}={last.get('detection')}")
    prog.done()

    nd = pd.DataFrame(node_rows)
    dd = pd.DataFrame(diag)
    run_dir = RIO.run_dir(METHOD, a.run_id)
    nd.to_csv(os.path.join(run_dir, "node_scores.csv"), index=False)
    dd.to_csv(os.path.join(run_dir, "diagnostics.csv"), index=False)

    # centralized A′ recall (C-B‴2 bar) — A′-v4 pipeline, full_L, tercile all
    aprime = pd.read_parquet(os.path.join(REPO_ROOT, a.aprime_folds))
    cen_rec = float(aprime[(aprime.variant == "full_L") & (aprime.tercile == "all")].recall.mean())

    R = a.normative_r
    crit = {"normative_R": R, "R_grid": r_grid,
            "centralized_recall_v4": round(cen_rec, 4)}
    # C-B‴1: security does not regress under transitivity (per scenario, at R)
    for sc in scen:
        d = dd[(dd.scenario == sc) & (dd.R == R)]
        fe = float(d.false_evict.mean()) if len(d) else np.nan
        det = float(d.detection.mean()) if len(d) else np.nan
        crit[f"C-B3.1_{sc}"] = {"false_evict": round(fe, 4), "detection": round(det, 4),
                                "pass": bool(fe < 0.05 and det >= 0.90)}
    # C-B‴2: median family-node recall (merged) ≥ 0.9 × centralized A′ recall, at R
    famR = nd[(nd.scenario == "family") & (nd.R == R)]
    med_rec = float(famR.recall_merged.median()) if len(famR) else np.nan
    crit["C-B3.2_family_recall"] = {"median_node_recall": round(med_rec, 4),
                                    "bar": round(0.9 * cen_rec, 4),
                                    "pass": bool(med_rec >= 0.9 * cen_rec)}
    # C-B‴3: transfer merged > local ROC-AUC, paired NB, at R
    pr = nd[nd.R == R].dropna(subset=["auc_local", "auc_merged"])
    diffs = (pr.auc_merged - pr.auc_local).values
    p_nb = ST.nadeau_bengio(diffs, alternative="greater") if len(diffs) > 1 else np.nan
    crit["C-B3.3_transfer"] = {"mean_delta_auc": round(float(diffs.mean()), 4) if len(diffs) else None,
                               "wins": int((diffs > 0).sum()), "n": int(len(diffs)),
                               "p_nb": round(float(p_nb), 4) if not np.isnan(p_nb) else None,
                               "pass": bool(len(diffs) > 1 and diffs.mean() > 0 and p_nb < 0.05)}
    # mechanism grid: family coverage + security + poison leak by round
    grid = []
    for Rg in r_grid:
        fam = nd[(nd.scenario == "family") & (nd.R == Rg)]
        dsec = dd[dd.R == Rg]
        leak = int(nd[nd.R == Rg].n_poison_merged.sum())
        grid.append({"R": Rg,
                     "family_median_recall": round(float(fam.recall_merged.median()), 4) if len(fam) else None,
                     "mean_delta_auc": round(float((nd[nd.R == Rg].auc_merged - nd[nd.R == Rg].auc_local).mean()), 4),
                     "false_evict": round(float(dsec.false_evict.mean()), 4) if len(dsec) else None,
                     "detection": round(float(dsec.detection.mean()), 4) if len(dsec) else None,
                     "poison_rules_leaked_to_honest": leak})
    crit["round_grid"] = grid

    RIO.write_summary(METHOD, a.run_id, vars(a), seeds,
                      {"criteria": crit, "n_cells": len(cells),
                       "note": "B‴ multi-round; R=1 anchors to B″; single intervention "
                               "= transitive re-publication"}, [])
    with open(os.path.join(run_dir, "criteria_b3.json"), "w") as fh:
        json.dump(crit, fh, indent=1, default=str)
    print(json.dumps(crit, indent=1, default=str))


if __name__ == "__main__":
    main()

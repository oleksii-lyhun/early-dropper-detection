"""Method B″ — RuleNet: distributed detection by RULE-LIBRARY exchange (SPEC v2 §2).

The blocker B′ diagnosed: the peer-consensus channel punishes honest specialists,
because model votes are opaque — an honest node that disagrees with incompetent
peers is indistinguishable from an inverter. B″ replaces the exchanged object.
Each node mines a local A′-style rule library on its own shard and publishes the
RULES (token chains + ν⁺, κ_B, κ_M, family count), not weights or votes. A
receiver validates every foreign rule by RE-COMPUTING κ̂_B / κ̂_M on its own
local data, so a rule is judged on what it does, not on who sent it. A knowledge
gap is then the ABSENCE of rules, never a suspicious vote; and label inversion is
caught because an inverted rule fires on exactly the benign / other-malware it
claims to be specific against, collapsing κ̂ locally.

Decision recorded before this run (SPEC v2 §2, last paragraph): A″ failed C-A″1,
so B″ runs the A′ pipeline (snapshot v3, no collapse, full_L config) for per-shard
mining — the same pipeline whose centralized recall C-B″3 compares against.

The Wilson level, tolerance, and all receiver/source minima are mandatory CLI
inputs.  Historical B″ artifacts predate this implementation and are not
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
from src.method_a_seqrules import mining as MIN  # noqa: E402
from src.method_a_seqrules.run import token_seqs, build_library, score_learned  # noqa: E402
from src.method_b_trustnet import trustnet as T  # noqa: E402
from src.method_b_trustnet import rule_validation as RV  # noqa: E402
from scripts.dataset.build_token_streams import load as load_tokens  # noqa: E402
from sklearn.metrics import roc_auc_score, recall_score

METHOD = "method_b_trustnet"
N_NODES = 6                       # SPEC v2 §2


def _specificity_successes(seqs, neg_idx, patterns, max_gap, occ_cap):
    """Per-rule non-firing counts and the receiver-local denominator."""
    if len(neg_idx) == 0 or not patterns:
        return np.zeros(len(patterns), dtype=int), int(len(neg_idx))
    H = MIN.presence_matrix([seqs[i] for i in neg_idx], patterns, max_gap, occ_cap,
                            "  reval")
    return np.asarray((~H.astype(bool)).sum(axis=0)).ravel().astype(int), int(len(neg_idx))


def _validate_rules(seqs, benign_idx, malware_idx, patterns, max_gap, occ_cap,
                    policy):
    """Validate rules produced under the same in-process token encoding.

    External records are not accepted by these experiment drivers: they first
    need an explicit revision/normalisation/gap compatibility check.  Hence the
    compatibility input below is true only for rules mined from this run's one
    shared token cache.
    """
    sb, nb = _specificity_successes(seqs, benign_idx, patterns, max_gap, occ_cap)
    sm, nm = _specificity_successes(seqs, malware_idx, patterns, max_gap, occ_cap)
    return [
        RV.evaluate_rule(
            RV.SpecificityCounts(int(sb[j]), nb),
            RV.SpecificityCounts(int(sm[j]), nm),
            compatible=True,
            kappa_b_min=policy["kappa_b_min"],
            kappa_m_min=policy["kappa_m_min"],
            delta_kappa=policy["delta_kappa"],
            alpha_kappa=policy["alpha_kappa"],
            min_benign=policy["min_benign"],
            min_other_malware=policy["min_other_malware"],
        )
        for j in range(len(patterns))
    ]


def _mine_poison(seqs, shard, y, cfg, n_tokens, deadline):
    """A compromised node's library: high-support patterns from its shard's
    NON-droppers, published as if dropper rules and WITHOUT the specificity
    filter (a poisoner does not screen against benign it wants flagged). These
    fire on benign / other-malware, so an honest receiver's κ̂ re-validation
    rejects them — which is exactly what B″ is testing."""
    neg = shard[y[shard] == 0]
    if len(neg) == 0:
        return []
    pats, _ = MIN.mine([seqs[i] for i in neg], cfg["min_support_pos"], n_tokens,
                       max_gap=cfg["max_gap"], occ_cap=cfg["occ_cap"],
                       max_candidates_per_level=cfg["max_candidates_per_level"],
                       deadline=deadline)
    pats = sorted(pats, key=lambda p: -p["support"])[:cfg["library_max_rules"]]
    # metadata is self-reported and deliberately dishonest (claims high specificity)
    return [{"tokens": list(map(int, p["tokens"])), "kappa_B": 0.99,
             "kappa_M": 0.99, "weight": 1.0, "support_pos": int(p["support"]),
             "n_families": cfg["min_families"]} for p in pats]


def _score_lib(seqs, fit_i, val_i, te_i, y, orig, rules, max_gap, occ_cap, target_fpr):
    """ROC-AUC + recall of a rule library on a node's test slice, calibrated on val."""
    if not rules:
        return np.nan, np.nan, 0
    val_s, te_s = score_learned(seqs, fit_i, val_i, te_i, y[fit_i], y[val_i],
                                rules, max_gap, occ_cap)
    thr = OP.threshold_at_fpr(val_s, orig[val_i], target_fpr)
    pred = (te_s >= thr).astype(int)
    yte = y[te_i]
    auc = roc_auc_score(yte, te_s) if len(np.unique(yte)) == 2 else np.nan
    rec = recall_score(yte, pred, zero_division=0)
    return float(auc), float(rec), len(rules)


def evaluate_cell(seqs, y, orig, fam_arr, fam_map, by, fa, seed, fold, scenario,
                  k_comp, cfg, n_tokens, target_fpr, deadline, validation_policy):
    """One (scenario, seed, fold): mine per shard, exchange, validate, score."""
    tr_sha, te_sha = F.train_test(fa, seed, fold)
    tr = np.array([by[s] for s in tr_sha])
    te = np.array([by[s] for s in te_sha])
    fit_sha, val_sha = OP.family_disjoint_val(tr_sha, fam_map, seed=seed)   # D-6
    fit = np.array([by[s] for s in fit_sha])
    val = np.array([by[s] for s in val_sha])

    rng = np.random.default_rng(seed * 7919 + fold * 131 + k_comp)
    shards = T.make_shards(fit, fam_arr, N_NODES, scenario, rng)
    # The frozen B′ imbalanced generator caps at 5 weight buckets, so it yields 5
    # shards where random/family yield N_NODES; derive node count from the actual
    # partition rather than assuming N_NODES. Disclosed in the B″ report.
    n_nodes = len(shards)
    comp = set(rng.choice(n_nodes, size=min(k_comp, n_nodes - 1),
                          replace=False).tolist()) if k_comp else set()

    # --- each node mines and publishes a library ---
    libs = []
    for nid, shard in enumerate(shards):
        cfg_n = dict(cfg, seed=seed * 1000 + fold * 10 + nid)
        if nid in comp:
            libs.append(_mine_poison(seqs, shard, y, cfg_n, n_tokens, deadline))
        else:
            rules, _ = build_library(seqs, y, fam_arr, orig, shard, cfg_n,
                                     "full_L", deadline)
            libs.append(rules)

    # --- receivers re-validate every foreign rule on their own negatives ---
    # reject[(publisher, receiver)] is defined only when enough rules received a
    # decisive accepted/rejected state.  Deferred rules are never merged.
    reject = np.full((n_nodes, n_nodes), np.nan)
    accepted = {r: [] for r in range(n_nodes)}          # foreign rules receiver r keeps
    pair_counts = {}
    for r in range(n_nodes):
        r_b = shards[r][orig[shards[r]] == "benign"]
        r_m = shards[r][orig[shards[r]] == "malware_other"]
        for pub in range(n_nodes):
            if pub == r or not libs[pub]:
                continue
            pats = [tuple(rule["tokens"]) for rule in libs[pub]]
            decisions = _validate_rules(seqs, r_b, r_m, pats,
                                        cfg["max_gap"], cfg["occ_cap"],
                                        validation_policy)
            counts = RV.count_rule_states(d.state for d in decisions)
            pair_counts[(pub, r)] = counts
            if counts.evaluated >= validation_policy["min_evaluated_rules"]:
                reject[pub, r] = counts.rejected / counts.evaluated
            accepted[r] += [libs[pub][j] for j, d in enumerate(decisions)
                            if d.state is RV.RuleState.ACCEPTED]

    # --- detection + eviction (median receiver rejects >= 50% -> flag) ---
    flagged = np.zeros(n_nodes, dtype=bool)
    source_assessments = []
    for pub in range(n_nodes):
        assessment = RV.assess_source(
            {r: pair_counts.get((pub, r), RV.ReceiverRuleCounts())
             for r in range(n_nodes) if r != pub},
            min_evaluated_rules=validation_policy["min_evaluated_rules"],
            min_receivers=validation_policy["min_receivers"],
        )
        source_assessments.append(assessment)
        flagged[pub] = assessment.state is RV.SourceState.FLAGGED
    comp_arr = np.array([n in comp for n in range(n_nodes)])
    # per-poisoned-rule rejection rate across receivers (SPEC "усереднено")
    det_vals = []
    for pub in comp:
        rr = reject[pub, [c for c in range(n_nodes) if c != pub]]
        rr = rr[~np.isnan(rr)]
        if len(rr):
            det_vals.append(float(rr.mean()))
    detection = float(np.mean(det_vals)) if det_vals else np.nan
    false_evict = float(flagged[~comp_arr].mean()) if (~comp_arr).any() else np.nan

    # --- per honest node: local-only vs merged (local + accepted foreign) ---
    rows = []
    for nid in range(n_nodes):
        if nid in comp or not libs[nid]:
            continue
        local_rules = libs[nid]
        merged = local_rules + accepted[nid]
        auc_l, rec_l, nl = _score_lib(seqs, fit, val, te, y, orig, local_rules,
                                      cfg["max_gap"], cfg["occ_cap"], target_fpr)
        auc_m, rec_m, nm = _score_lib(seqs, fit, val, te, y, orig, merged,
                                      cfg["max_gap"], cfg["occ_cap"], target_fpr)
        rows.append({"scenario": scenario, "seed": int(seed), "fold": int(fold),
                     "node": nid, "auc_local": auc_l, "auc_merged": auc_m,
                     "recall_local": rec_l, "recall_merged": rec_m,
                     "n_local": nl, "n_merged": nm})
    state_totals = RV.ReceiverRuleCounts(
        accepted=sum(v.accepted for v in pair_counts.values()),
        rejected=sum(v.rejected for v in pair_counts.values()),
        deferred=sum(v.deferred for v in pair_counts.values()),
        incompatible=sum(v.incompatible for v in pair_counts.values()),
    )
    return rows, {"scenario": scenario, "seed": int(seed), "fold": int(fold),
                  "k_comp": k_comp, "detection": detection,
                  "false_evict": false_evict, "n_flagged_honest": int(flagged[~comp_arr].sum()),
                  "n_honest": int((~comp_arr).sum()),
                  "n_sources_undefined": int(sum(
                      a.state is RV.SourceState.UNDEFINED for a in source_assessments)),
                  "n_rules_accepted": state_totals.accepted,
                  "n_rules_rejected": state_totals.rejected,
                  "n_rules_deferred": state_totals.deferred,
                  "n_rules_incompatible": state_totals.incompatible}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--scenarios", default="random,family,imbalanced")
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
    ap.add_argument("--budget-s", type=float, default=5400)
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

    dl = P.Deadline(a.budget_s, "B2/grid")
    cells = [(sc, sd, f) for sc in scen for sd in seeds for f in folds]
    prog = P.Progress(len(cells), "B2/grid")
    node_rows, diag = [], []
    for scenario, seed, fold in cells:
        if dl.check():
            break
        r, d = evaluate_cell(seqs, y, orig, fam_arr, fam_map, by, fa, seed, fold,
                             scenario, a.k_comp, cfg, n_tokens, a.target_fpr, dl,
                             validation_policy)
        node_rows += r
        diag.append(d)
        prog.step(f"{scenario} s{seed} f{fold} det={d['detection']}")
    prog.done()

    nd = pd.DataFrame(node_rows)
    dd = pd.DataFrame(diag)
    run_dir = RIO.run_dir(METHOD, a.run_id)
    nd.to_csv(os.path.join(run_dir, "node_scores.csv"), index=False)
    dd.to_csv(os.path.join(run_dir, "diagnostics.csv"), index=False)

    # --- criteria ---
    crit = {}
    for sc in scen:
        d = dd[dd.scenario == sc]
        det = float(d.detection.mean())
        fe = float(d.false_evict.mean())
        crit[f"C-B''1_{sc}"] = {"false_evict": round(fe, 4), "pass": bool(fe < 0.05)}
        crit[f"C-B''2_{sc}"] = {"detection": round(det, 4), "pass": bool(det >= 0.90)}

    # C-B''3: median node recall (merged) >= 0.9 x centralized A' recall, family
    aprime = pd.read_parquet(os.path.join(
        REPO_ROOT, "runs/repair/method_a_seqrules/aprime_v3_pred/folds.parquet"))
    cen_rec = float(aprime[(aprime.variant == "full_L") & (aprime.tercile == "all")].recall.mean())
    fam_rows = nd[nd.scenario == "family"]
    med_rec = float(fam_rows.recall_merged.median()) if len(fam_rows) else np.nan
    crit["C-B''3_family_recall"] = {"median_node_recall": round(med_rec, 4),
                                    "centralized_recall": round(cen_rec, 4),
                                    "bar": round(0.9 * cen_rec, 4),
                                    "pass": bool(med_rec >= 0.9 * cen_rec)}

    # C-B''4: merged > local ROC-AUC, paired over nodes x seeds, p_nb < 0.05
    paired = nd.dropna(subset=["auc_local", "auc_merged"])
    diffs = (paired.auc_merged - paired.auc_local).values
    p_nb = ST.nadeau_bengio(diffs, alternative="two-sided") if len(diffs) > 1 else np.nan
    crit["C-B''4_transfer"] = {"mean_delta_auc": round(float(diffs.mean()), 4) if len(diffs) else None,
                               "wins": int((diffs > 0).sum()), "n": int(len(diffs)),
                               "p_nb": round(float(p_nb), 4) if not np.isnan(p_nb) else None,
                               "alternative": "two-sided",
                               "inference_status": "descriptive_only_nested_nodes",
                               "pass": None}

    RIO.write_summary(METHOD, a.run_id, vars(a), seeds,
                      {"criteria": crit, "n_cells": len(cells),
                       "decision": "A″ failed C-A″1 -> B″ runs A′ pipeline (v3, no collapse)"},
                      [])
    print(json.dumps(crit, indent=1, default=str))


if __name__ == "__main__":
    main()

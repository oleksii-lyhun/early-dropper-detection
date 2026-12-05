"""Run Method B over 3 scenarios x 5 seeds and evaluate §3.4.

    python -m src.method_b_trustnet.run --run-id b_main

Grid: scenario in {random, family, imbalanced} x split seed x k compromised
nodes in {0,1,2} (k <= N/2, N=5), with `--mc-streams` Monte-Carlo draws of which
nodes are compromised. Seed 3 is reported separately (§3.3) because the frozen
chapter records it as a degenerate split on which every model fails.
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

from src.common import snapshot as SNAP
from src.common import folds as F, metrics as M, operating_point as OP  # noqa: E402
from src.common import progress as P, results_io as RIO, stats as ST  # noqa: E402
from src.method_b_trustnet import trustnet as T  # noqa: E402
from src.method_b_trustnet import trustnet_s as TS  # noqa: E402
from scripts.dataset.build_token_streams import load as load_tokens  # noqa: E402

METHOD = "method_b_trustnet"
N_NODES = 5


def build_features(tok, shas):
    """Build raw API unigram+bigram counts.

    The node, not this dataset-level routine, fits its TF--IDF mapping.  Returning
    counts is essential: fitting IDF here would expose every node to validation
    and test-document frequencies before the node split exists.
    """
    from scipy import sparse
    n_api = len(tok["api_vocab"])
    rows, cols, data = [], [], []
    prog = P.Progress(len(shas), "B/features", every=max(1, len(shas) // 4))
    for i, s in enumerate(shas):
        a = tok["samples"][s]["api"].astype(np.int64)
        if len(a):
            u, c = np.unique(a, return_counts=True)
            rows.append(np.full(len(u), i)); cols.append(u); data.append(c)
            if len(a) > 1:
                b = a[:-1] * n_api + a[1:]
                ub, cb = np.unique(b, return_counts=True)
                rows.append(np.full(len(ub), i)); cols.append(ub + n_api); data.append(cb)
        prog.step()
    prog.done()
    shape = (len(shas), n_api + n_api * n_api)
    if not data:
        return sparse.csr_matrix(shape, dtype=np.float32)
    return sparse.csr_matrix((np.concatenate(data).astype(np.float32),
                              (np.concatenate(rows), np.concatenate(cols))),
                             shape=shape)


def evaluate_config(X, y, orig, tl, families, fa, seed, fold, scenario, k_comp,
                    mc_streams, target_fpr, use_abstention, rng_base, alpha_eta,
                    bank=None, gat_cfg=None, seed_offset=0, use_sprt=False):
    """One (scenario, seed, fold, k) cell, averaged over MC compromise draws."""
    tr_sha, te_sha = F.train_test(fa, seed, fold)
    by = evaluate_config.by
    tr = np.array([by[s] for s in tr_sha])
    te = np.array([by[s] for s in te_sha])
    fam_map = evaluate_config.fam_map
    fit_sha, val_sha = OP.family_disjoint_val(tr_sha, fam_map, seed=seed)   # D-6
    fit = np.array([by[s] for s in fit_sha])
    val = np.array([by[s] for s in val_sha])
    if bank is not None:
        bank.build(fit)                       # train-fold vocabulary only

    out = []
    for stream in range(mc_streams):
        rng = np.random.default_rng(rng_base + stream)
        shards = T.make_shards(fit, families, N_NODES, scenario, rng)
        if bank is None:
            nodes = [T.Node(i, sh, {families[j] for j in sh}, alpha_eta=alpha_eta)
                     for i, sh in enumerate(shards)]
        else:
            from src.method_b_trustnet.gat_node import GATNode
            nodes = [GATNode(i, sh, {families[j] for j in sh}, bank,
                             alpha_eta=alpha_eta, **gat_cfg)
                     for i, sh in enumerate(shards)]
        for nd in nodes:
            # seed_offset is 0 for the reported run; --drift-repeats refits the
            # same cells with a different offset to measure GAT drift (B-abl2).
            nd.fit(X, y, seed=seed * 1000 + fold * 10 + nd.id + seed_offset)
        comp = rng.choice(N_NODES, size=k_comp, replace=False) if k_comp else []
        for c in comp:
            nodes[c].compromised = True

        # decoys: labelled probes drawn from the validation slice
        n_decoy = min(len(val), 40)
        decoys = rng.choice(val, size=n_decoy, replace=False)
        if use_sprt:                                         # Method B' (Amend. 10)
            sc, unk, taus = TS.run_round_s(nodes, X, y, families, te, decoys, scenario)
        else:
            sc, unk, taus = T.run_round(nodes, X, y, families, te, decoys, scenario,
                                        use_abstention=use_abstention)
        maj = T.majority_vote(nodes, X, te, use_abstention=use_abstention)

        # Eviction / SPRT state is read from the test-pool round above; snapshot
        # it BEFORE the calibration round, which re-runs the SPRT and overwrites.
        evicted = np.array([nd.evicted for nd in nodes])
        honest = np.array([not nd.compromised for nd in nodes])
        det = float(evicted[~honest].mean()) if (~honest).any() else np.nan
        false_evict = float(evicted[honest].mean()) if honest.any() else np.nan
        # SPRT expected sample size (Amendment 10): probes to a compromised-node
        # decision, replacing C-B1's coupled "median decoys <= 15" half.
        if use_sprt:
            asn = [nd.sprt_nobs for nd in nodes
                   if nd.compromised and getattr(nd, "sprt_decided", 0) == 1]
            asn_median = float(np.median(asn)) if asn else np.nan
        else:
            asn_median = np.nan

        # calibrate on the validation slice under the same aggregation
        if use_sprt:
            vsc, _vu, _t = TS.run_round_s(nodes, X, y, families, val, decoys, scenario)
        else:
            vsc, _vu, _t = T.run_round(nodes, X, y, families, val, decoys, scenario,
                                       use_abstention=use_abstention)
        vfill = np.where(np.isnan(vsc), 0.0, vsc)
        thr = OP.threshold_at_fpr(vfill, orig[val], target_fpr)

        if use_sprt:
            # C-B'4 (rewritten): abstention on a held-out slice of each honest
            # node's OWN shard — measurable where the old C-B4 (own families in
            # the test fold) is NaN under family-disjoint CV.
            own_abst = []
            for nd in nodes:
                if nd.compromised or nd.clf is None:
                    continue
                a4 = TS.own_shard_holdout_abstention(
                    T.Node, X, y, families, nd.shard_idx,
                    seed=seed * 1000 + fold * 10 + nd.id,
                    alpha_eta=alpha_eta, rng=rng)
                if not np.isnan(a4):
                    own_abst.append(a4)
        else:
            # C-B4 (original): an honest node abstaining on its OWN families
            own_abst = []
            for nd in nodes:
                if nd.compromised or nd.clf is None:
                    continue
                own = np.array([i for i in te if families[i] in nd.families])
                if len(own):
                    _p, ab = nd.vote(X[own], own)
                    own_abst.append(float(ab.mean()))
        out.append({"score": np.where(np.isnan(sc), 0.0, sc),
                    "unknown": unk, "maj": np.where(np.isnan(maj), 0.0, maj),
                    "thr": thr, "test": te,
                    "detect": det, "false_evict": false_evict,
                    "n_decoys": n_decoy, "asn_median": asn_median,
                    "own_abstention": float(np.mean(own_abst)) if own_abst else np.nan})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--scenarios", default="random,family,imbalanced")
    ap.add_argument("--k-values", default="0,1,2")
    ap.add_argument("--mc-streams", type=int, default=6)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--folds", default="0")
    ap.add_argument("--target-fpr", type=float, default=OP.TARGET_FPR_TOTAL)
    ap.add_argument("--alpha-eta", type=float, required=True,
                    help="lower-tail novelty quantile, fixed before evaluation")
    ap.add_argument("--no-abstention", action="store_true", help="B-abl1")
    ap.add_argument("--node-base", choices=["rf", "gat"], default="rf",
                    help="B-abl2: 'gat' re-introduces the 3.3 shard-GAT base")
    ap.add_argument("--gat-epochs", type=int, default=30)
    ap.add_argument("--gat-patience", type=int, default=6)
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="B-abl2 drift probe: refit the same cells differently")
    ap.add_argument("--trustnet-s", action="store_true",
                    help="Method B' (Amendment 10): SPRT eviction + peer consensus")
    ap.add_argument("--budget-s", type=float, default=5400)
    a = ap.parse_args(argv)
    if not 0.0 < a.alpha_eta < 1.0:
        ap.error("--alpha-eta must be strictly between 0 and 1")

    tok = load_tokens(SNAP.path("tokens"))
    meta = pd.read_csv(SNAP.path("meta"))
    lab = pd.read_csv(SNAP.path("labels")).set_index("sha256")
    meta["orig_label"] = meta.sha256.map(lab.label)
    meta["y"] = (meta.orig_label == "dropper").astype(int)
    fa = F.load()
    shas = list(meta.sha256)
    X = build_features(tok, shas)
    y, orig, tl = meta.y.values, meta.orig_label.values, meta.trace_len.values
    families = meta.family.fillna("unknown").values
    evaluate_config.by = {s: i for i, s in enumerate(shas)}
    evaluate_config.fam_map = dict(zip(meta.sha256, families))

    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else sorted(fa.seed.unique())
    folds = [int(x) for x in a.folds.split(",")]
    ks = [int(x) for x in a.k_values.split(",")]
    scen = a.scenarios.split(",")

    bank, gat_cfg = None, None
    if a.node_base == "gat":
        from dropper_gat import graphs
        from dropper_gat.run_experiments import _apply_label_override
        from src.method_b_trustnet.gat_node import GraphBank
        P.log("B-abl2: loading graphs for the GAT node base ...")
        gs = graphs.load_samples(os.path.join(REPO_ROOT, "data",
                                              os.path.basename(SNAP.path("samples"))))
        _apply_label_override(gs, SNAP.path("labels"))
        assert [s["sha256"] for s in gs] == shas, \
            "graph order must match the feature matrix — votes are index lookups"
        bank = GraphBank(gs, graphs.default_label_map(binary=True))
        gat_cfg = dict(epochs=a.gat_epochs, patience=a.gat_patience)

    rows, diag = [], []
    cells = [(s, sd, f, k) for s in scen for sd in seeds for f in folds for k in ks]
    dl = P.Deadline(a.budget_s, "B/grid")
    prog = P.Progress(len(cells), "B/grid")
    variant_tag = ("trustnet_s" if a.trustnet_s
                   else ("abl1_no_abstention" if a.no_abstention
                         else ("abl2_gat_base" if a.node_base == "gat" else "trustnet")))
    for scenario, seed, fold, k in cells:
        if dl.check():
            break
        res = evaluate_config(X, y, orig, tl, families, fa, seed, fold, scenario, k,
                              a.mc_streams, a.target_fpr, not a.no_abstention,
                              rng_base=seed * 7919 + fold * 131 + k,
                              alpha_eta=a.alpha_eta,
                              bank=bank, gat_cfg=gat_cfg, seed_offset=a.seed_offset,
                              use_sprt=a.trustnet_s)
        for st, r in enumerate(res):
            te = r["test"]
            pred = (r["score"] >= r["thr"]).astype(int)
            rows += M.rows_by_tercile(
                METHOD, f"{variant_tag}_{scenario}_k{k}", seed, fold * 100 + st,
                y[te], pred, r["score"], orig[te], tl[te],
                f"fpr_total@{a.target_fpr}")
            rows += M.rows_by_tercile(
                METHOD, f"majority_{scenario}_k{k}", seed, fold * 100 + st,
                y[te], (r["maj"] >= 0.5).astype(int), r["maj"], orig[te], tl[te],
                "majority@0.5")
            diag.append({"scenario": scenario, "seed": int(seed), "fold": int(fold),
                         "k": k, "stream": st, "detect": r["detect"],
                         "false_evict": r["false_evict"], "n_decoys": r["n_decoys"],
                         "asn_median": r.get("asn_median", np.nan),
                         "own_abstention": r["own_abstention"],
                         "unknown_frac": float(r["unknown"].mean())})
        prog.step(f"{scenario} s{seed} f{fold} k{k}")
    prog.done()

    RIO.write_folds(rows, METHOD, a.run_id)
    dd = pd.DataFrame(diag)
    dd.to_csv(os.path.join(RIO.run_dir(METHOD, a.run_id), "diagnostics.csv"), index=False)

    df = pd.DataFrame(rows)
    crit, comparisons = {}, []
    for scenario in scen:
        v, mv = f"{variant_tag}_{scenario}_k1", f"majority_{scenario}_k1"
        if {v, mv} <= set(df.variant):
            c = ST.paired_wilcoxon(df[df.tercile == "all"], v, mv, "recall",
                                   alternative="greater")
            comparisons.append({**c, "name": f"C-B3 {scenario} k=1"})
        d = dd[(dd.scenario == scenario) & (dd.k > 0)]
        fe = float(dd[dd.scenario == scenario].false_evict.mean())
        if a.trustnet_s:
            # C-B'1 (Amendment 10): detection >= 0.8 AND false eviction <= 0.05
            # (SPRT alpha). ASN replaces the coupled "decoys median <= 15" half —
            # reported, not gated.
            asn = dd[(dd.scenario == scenario) & (dd.k > 0)].asn_median
            crit[f"C_B1_{scenario}"] = {
                "detect": float(d.detect.mean()) if len(d) else np.nan,
                "false_evict": fe,
                "sprt_asn_median": float(asn.median()) if asn.notna().any() else np.nan,
                "pass": bool(len(d) and d.detect.mean() >= 0.8 and fe <= 0.05)}
        else:
            crit[f"C_B1_{scenario}"] = {
                "detect": float(d.detect.mean()) if len(d) else np.nan,
                "decoys_median": float(dd[dd.scenario == scenario].n_decoys.median()),
                "false_evict": fe,
                "pass": bool(len(d) and d.detect.mean() >= 0.8
                             and dd[dd.scenario == scenario].n_decoys.median() <= 15
                             and fe <= 0.05)}
        oa = dd[dd.scenario == scenario].own_abstention.mean()
        crit[f"C_B4_{scenario}"] = {"own_abstention": float(oa),
                                    "pass": bool(oa <= 0.10)}
    comparisons = ST.bonferroni(comparisons)
    RIO.write_summary(METHOD, a.run_id, vars(a), seeds,
                      {"criteria": crit, "n_cells": len(cells)}, comparisons)
    print(json.dumps({"criteria": crit, "comparisons": comparisons},
                     indent=1, default=str))


if __name__ == "__main__":
    main()

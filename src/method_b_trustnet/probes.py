"""C-B1, second half: probes-to-detection (SPEC amendment 4, decision D-9).

    python -m src.method_b_trustnet.probes --run-id b_probes

§3.4's C-B1 requires "median decoys <= 15". `b_main` implements a fixed budget
of 40 decoys per round and checks eviction once at the end, so it can report
WHETHER a compromised node was caught but never HOW MANY probes that took.
Amendment 4 recorded the mismatch and left the half unscored -- neither passed
nor failed. D-9 resolves it as probes-to-detection, which is what the criterion
literally asks for.

Two things this does differently from `b_main`, both required by the criterion:

  * probes arrive ONE AT A TIME and eviction is re-evaluated after each, so the
    answer is a probe count rather than a yes/no;
  * the budget is raised from 40 to `--max-probes` (default 200, capped by the
    validation slice). With a budget of 40 a median above 40 is indistinguishable
    from "never", and reporting a censored median as a failure would be
    measuring the budget rather than the method.

Right-censoring is reported explicitly instead of being imputed: streams that
never evict are counted, and the median is only called PASS/FAIL when it is
identifiable (i.e. when more than half the streams detected at all). A median
that falls in the censored region is reported as "> max_probes", which is a
determinate FAIL against a bar of 15 without pretending to a point estimate.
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

from src.common import folds as F, operating_point as OP  # noqa: E402
from src.common import progress as P, results_io as RIO  # noqa: E402
from src.method_b_trustnet import run as BR, trustnet as T  # noqa: E402
from scripts.dataset.build_token_streams import load as load_tokens  # noqa: E402

METHOD = "method_b_trustnet"
DECOY_MEDIAN_MAX = 15         # §3.4 C-B1


def main(argv=None):
    ap = argparse.ArgumentParser(description="C-B1 probes-to-detection (D-9)")
    ap.add_argument("--run-id", default="b_probes")
    ap.add_argument("--scenarios", default="random,family,imbalanced")
    ap.add_argument("--k-values", default="1,2")     # k=0 has nothing to detect
    ap.add_argument("--mc-streams", type=int, default=30)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--max-probes", type=int, default=200)
    ap.add_argument("--alpha-eta", type=float, required=True,
                    help="lower-tail novelty quantile, fixed before evaluation")
    ap.add_argument("--budget-s", type=float, default=7200)
    a = ap.parse_args(argv)
    if not 0.0 < a.alpha_eta < 1.0:
        ap.error("--alpha-eta must be strictly between 0 and 1")

    tok = load_tokens()
    meta = pd.read_csv(os.path.join(REPO_ROOT, "data", "frozen_run_meta.csv"))
    lab = pd.read_csv(os.path.join(REPO_ROOT, "data", "labels_final.csv")
                      ).set_index("sha256")
    meta["orig_label"] = meta.sha256.map(lab.label)
    meta["y"] = (meta.orig_label == "dropper").astype(int)
    fa = F.load()
    shas = list(meta.sha256)
    X = BR.build_features(tok, shas)
    y = meta.y.values
    families = meta.family.fillna("unknown").values
    by = {s: i for i, s in enumerate(shas)}
    fam_map = dict(zip(meta.sha256, families))

    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else sorted(fa.seed.unique())
    ks = [int(x) for x in a.k_values.split(",")]
    scen = a.scenarios.split(",")

    rows = []
    cells = [(s, sd, k) for s in scen for sd in seeds for k in ks]
    dl = P.Deadline(a.budget_s, "B/probes")
    prog = P.Progress(len(cells), "B/probes")
    for scenario, seed, k in cells:
        if dl.check():
            break
        tr_sha, _te_sha = F.train_test(fa, seed, a.fold)
        fit_sha, val_sha = OP.family_disjoint_val(tr_sha, fam_map, seed=seed)  # D-6
        fit = np.array([by[s] for s in fit_sha])
        val = np.array([by[s] for s in val_sha])

        for stream in range(a.mc_streams):
            rng = np.random.default_rng(seed * 7919 + a.fold * 131 + k + stream)
            shards = T.make_shards(fit, families, BR.N_NODES, scenario, rng)
            nodes = [T.Node(i, sh, {families[j] for j in sh}, alpha_eta=a.alpha_eta)
                     for i, sh in enumerate(shards)]
            for nd in nodes:
                nd.fit(X, y, seed=seed * 1000 + a.fold * 10 + nd.id)
            comp = rng.choice(BR.N_NODES, size=k, replace=False)
            for c in comp:
                nodes[c].compromised = True

            n_probe = min(len(val), a.max_probes)
            decoys = rng.choice(val, size=n_probe, replace=False)
            first, offered = T.probes_to_detection(nodes, X, y, families, decoys,
                                                   scenario)
            for c in comp:
                rows.append({"scenario": scenario, "seed": int(seed), "k": k,
                             "stream": stream, "node": int(c),
                             "probes": float(first[c]),
                             "detected": bool(np.isfinite(first[c])),
                             "probes_offered": int(offered)})
            # Every honest node is recorded, evicted or not, so the false
            # eviction RATE has a denominator. C-B1 bounds that rate at 5%, and
            # incremental eviction is exactly where it is expected to suffer.
            for j, nd in enumerate(nodes):
                if nd.compromised or nd.clf is None:
                    continue
                rows.append({"scenario": scenario, "seed": int(seed), "k": k,
                             "stream": stream, "node": j,
                             "probes": float(first[j]),
                             "detected": bool(np.isfinite(first[j])),
                             "probes_offered": int(offered),
                             "honest": True})
        prog.step(f"{scenario} s{seed} k{k}")
    prog.done()

    d = pd.DataFrame(rows)
    # Honest rows carry `honest`; compromised rows omit it, so the column is
    # missing entirely if a cell had no honest nodes. Force a real bool dtype --
    # on an object column `~` does bitwise negation and silently yields ints,
    # which pandas then reads as column keys.
    if "honest" not in d:
        d["honest"] = False
    d["honest"] = d.honest.fillna(False).astype(bool)
    comp_d = d[~d.honest]
    honest_d = d[d.honest]

    out = {"criterion": "C-B1 second half — median probes to detection <= 15",
           "resolution": "amendment 4 / decision D-9",
           "max_probes": a.max_probes, "mc_streams": a.mc_streams,
           "per_scenario": {}}
    for scenario in scen:
        g = comp_d[comp_d.scenario == scenario]
        if not len(g):
            continue
        det = g[g.detected]
        rate = float(g.detected.mean())
        # Median over ALL compromised instances, non-detections held at +inf.
        # This is the criterion's own quantity: it is finite exactly when more
        # than half the streams evict, and +inf otherwise -- which is a
        # determinate FAIL against a bar of 15, not a missing value.
        med_all = float(np.median(g.probes.to_numpy()))
        median_report = (med_all if np.isfinite(med_all)
                         else f"> {a.max_probes} (censored: only {rate:.1%} of "
                              f"compromised nodes are ever evicted)")
        med = float(np.median(det.probes)) if len(det) else None
        h = honest_d[honest_d.scenario == scenario]
        fe_rate = float(h.detected.mean()) if len(h) else float("nan")
        decoy_ok = bool(isinstance(median_report, float)
                        and median_report <= DECOY_MEDIAN_MAX)
        out["per_scenario"][scenario] = {
            "detection_rate": rate,
            "n_compromised_node_instances": int(len(g)),
            "median_probes_all_streams": median_report,
            "median_probes_among_detected": med,
            "p25_among_detected": float(np.percentile(det.probes, 25)) if len(det) else None,
            "p75_among_detected": float(np.percentile(det.probes, 75)) if len(det) else None,
            "false_eviction_rate": fe_rate,
            "n_honest_node_instances": int(len(h)),
            "decoy_half_pass": decoy_ok,
            # C-B1 is a conjunction: detection >= 0.8 AND median probes <= 15
            # AND false eviction <= 5%. Reported together because under
            # incremental eviction the halves pull against each other.
            "C_B1_full_pass": bool(rate >= 0.80 and decoy_ok and fe_rate <= 0.05),
        }
    out["C_B1_decoy_half"] = (
        "PASS" if all(v["decoy_half_pass"] for v in out["per_scenario"].values())
        else "FAIL")
    out["C_B1_full"] = (
        "PASS" if all(v["C_B1_full_pass"] for v in out["per_scenario"].values())
        else "FAIL")

    rd = RIO.run_dir(METHOD, a.run_id)
    d.to_csv(os.path.join(rd, "probes_to_detection.csv"), index=False)
    with open(os.path.join(rd, "probes_to_detection.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()

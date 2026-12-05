"""Method A — SeqRules: mine, filter, select, score, evaluate §2.5.

    python -m src.method_a_seqrules.run --run-id a_main
    python -m src.method_a_seqrules.run --run-id a_abl --variants full,abl1,abl2

The failure being repaired (§2.1): 3.2's template language was too coarse and its
admission filter screened only on benign, so templates frequent in BOTH droppers
and other malware were admitted freely and the score inverted once malware_other
became two-thirds of the data. SeqRules answers both: tokens carry an argument
predicate (§2.2), and admission screens on kappa_B AND kappa_M (§2.3).

Every stage is deadline-bounded (D-5b): mining, matching and selection each stop
and record a partial library rather than running unbounded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import multiprocessing as mp

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.common import folds as F, features as FE, metrics as M  # noqa: E402
from src.common import operating_point as OP, progress as P  # noqa: E402
from src.common import results_io as RIO, stats as ST  # noqa: E402
from src.method_a_seqrules import mining as MIN  # noqa: E402
from src.method_a_seqrules.selection import greedy_select  # noqa: E402
from scripts.dataset.build_token_streams import load as load_tokens  # noqa: E402
from src.common import snapshot as SNAP  # noqa: E402

METHOD = "method_a_seqrules"


def _json_default(o):
    """numpy scalars are not JSON-serialisable; the rules library is full of them."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, set):
        return sorted(o)
    return str(o)
N_PRED = len(FE.PREDICATES)


def token_seqs(tok: dict, shas: list[str], use_predicates: bool,
               collapse_repeats: bool = False):
    """token = category * |PRED| + predicate, or category alone for A-abl2.

    `collapse_repeats` (SPEC v2 §1, Method A″) replaces every run of consecutive
    identical tokens with a single token before mining AND matching. Motivation
    (diagnostic, 2026-08-14): 77 % of raw calls are NONE-tokens and loops inflate
    traces ~3x, so a gap bound of 5 spans ~5 raw calls; on the collapsed stream
    the same bound spans ~15, which puts delivery chains within the miner's reach.
    Applied uniformly to fit/val/test — it is a stream normalisation, not a fold
    parameter.
    """
    out = {}
    for s in shas:
        d = tok["samples"][s]
        cat = d["cat"].astype(np.int16)
        seq = (cat * N_PRED + d["pred"].astype(np.int16)) if use_predicates else cat
        if collapse_repeats and len(seq) > 1:
            keep = np.ones(len(seq), dtype=bool)
            keep[1:] = seq[1:] != seq[:-1]
            seq = seq[keep]
        out[s] = seq
    return out


def kappa(hits: np.ndarray) -> np.ndarray:
    """Specificity against a negative subset: 1 - fraction of it that fires."""
    return 1.0 - (hits.mean(axis=0) if len(hits) else np.zeros(hits.shape[1]))


def build_library(seqs, y, fam, orig, train_idx, cfg, variant, deadline):
    """Mine + filter + select on ONE training fold. Returns (rules, diagnostics)."""
    tr = np.asarray(train_idx)
    pos = tr[y[tr] == 1]
    n_tokens = (len(FE.CATEGORIES) * N_PRED if cfg["use_predicates"]
                else len(FE.CATEGORIES))

    seed_tokens = None
    if cfg["seeding"] != "frequency_all":
        counts = np.zeros(n_tokens, dtype=np.int64)
        for i in pos:
            counts[np.unique(seqs[i])] += 1
        n_seed = max(4, int(cfg["seed_frac"] * n_tokens))
        if cfg["seeding"] == "frequency":
            seed_tokens = set(np.argsort(-counts)[:n_seed].tolist())
        elif cfg["seeding"] == "random":
            rng = np.random.default_rng(cfg["seed"])
            nz = np.flatnonzero(counts)
            seed_tokens = set(rng.choice(nz, size=min(n_seed, len(nz)),
                                         replace=False).tolist())
        elif cfg["seeding"] == "attention":
            w = cfg["attention_weights"]
            seed_tokens = set(np.argsort(-w)[:n_seed].tolist())

    pats, mstats = MIN.mine([seqs[i] for i in pos], cfg["min_support_pos"], n_tokens,
                            max_gap=cfg["max_gap"], occ_cap=cfg["occ_cap"],
                            max_candidates_per_level=cfg["max_candidates_per_level"],
                            seed_tokens=seed_tokens, deadline=deadline)
    P.log(f"  mined {len(pats)} closed patterns (levels {mstats['levels']}, "
          f"timed_out={mstats['timed_out']})")
    if not pats:
        return [], {"mining": mstats, "n_candidates": 0, "n_admitted": 0}

    # Candidate subsampling for the kappa stage is RANDOM, not top-by-support.
    # Ranking by support selects the most generic chains, which are exactly the
    # ones that fail specificity: screening the top 1500 by support admitted 0
    # of 1500, while a random 1200 of the same mined set contained 332 that pass
    # both kappa bars. Support is already bounded below by nu+, so every
    # candidate is admissible on frequency and the random draw is unbiased over
    # the remaining axis (specificity), which is what admission tests.
    if len(pats) > cfg["max_candidates_for_kappa"]:
        rng = np.random.default_rng(cfg["seed"])
        pick = rng.choice(len(pats), size=cfg["max_candidates_for_kappa"],
                          replace=False)
        pats = [pats[j] for j in sorted(pick)]
    cand = [p["tokens"] for p in pats]

    # family diversity of each candidate's positive support (§2.3)
    fam_pos = np.asarray([fam[i] for i in pos])
    n_fams = np.asarray([len({fam_pos[k] for k in p["sids"]}) for p in pats])

    b_idx = tr[orig[tr] == "benign"]
    m_idx = tr[orig[tr] == "malware_other"]
    hb = MIN.presence_matrix([seqs[i] for i in b_idx], cand, cfg["max_gap"],
                             cfg["occ_cap"], "  kappa_B", deadline)
    hm = MIN.presence_matrix([seqs[i] for i in m_idx], cand, cfg["max_gap"],
                             cfg["occ_cap"], "  kappa_M", deadline)
    kB, kM = kappa(hb), kappa(hm)

    ok = (n_fams >= cfg["min_families"]) & (kB >= cfg["kappa_B_min"])
    if cfg["use_kappa_M"]:                                   # A-abl1 turns this off
        ok &= kM >= cfg["kappa_M_min"]
    keep = np.flatnonzero(ok)
    P.log(f"  admitted {len(keep)}/{len(cand)} "
          f"(kappa_M {'on' if cfg['use_kappa_M'] else 'OFF'})")
    if len(keep) == 0:
        return [], {"mining": mstats, "n_candidates": len(cand), "n_admitted": 0}

    hp = MIN.presence_matrix([seqs[i] for i in pos], [cand[j] for j in keep],
                             cfg["max_gap"], cfg["occ_cap"], "  cover", deadline)
    w = kB[keep] * kM[keep]
    sel = greedy_select(hp, w, cfg["library_max_rules"],
                        [cand[j] for j in keep])
    rules = [{"tokens": list(map(int, cand[keep[j]])),
              "kappa_B": float(kB[keep[j]]), "kappa_M": float(kM[keep[j]]),
              "weight": float(w[j]), "support_pos": int(pats[keep[j]]["support"]),
              "n_families": int(n_fams[keep[j]])} for j in sel]
    return rules, {"mining": mstats, "n_candidates": len(cand),
                   "n_admitted": int(len(keep)), "n_selected": len(rules),
                   "pos_coverage": float(hp[:, sel].any(axis=1).mean()) if sel else 0.0}


def score(seqs, idx, rules, max_gap, occ_cap):
    """Q(s) = sum_k w_k * [rule_k in s] — the hand-set scorer of Method A."""
    if not rules:
        return np.zeros(len(idx))
    pats = [tuple(r["tokens"]) for r in rules]
    w = np.asarray([r["weight"] for r in rules])
    H = MIN.presence_matrix([seqs[i] for i in idx], pats, max_gap, occ_cap, "  score")
    return H @ w


def _hits(seqs, idx, rules, max_gap, occ_cap, label):
    """Binary [n x |rules|] rule-firing matrix for the given samples."""
    pats = [tuple(r["tokens"]) for r in rules]
    return MIN.presence_matrix([seqs[i] for i in idx], pats, max_gap, occ_cap,
                               label).astype(np.float64)


def score_learned(seqs, fit_i, val_i, te_i, y_fit, y_val, rules, max_gap,
                  occ_cap, recal_only=False):
    """Method A' scorer (Amendment 10): the admitted library is unchanged; only
    the *combination* of rule firings changes from the hand-set weighted sum to
    an in-fold L2 logistic regression. C is chosen on the family-disjoint val
    slice by ROC-AUC (pre-registered model selection, not post-hoc tuning); the
    same slice then sets the operating-point threshold, exactly as in A.

    `recal_only=True` (A'-abl_recal) collapses the rule-hit matrix to the SINGLE
    hand-set score Q(s)=H@w before the logistic. That isolates the two things
    the full A' scorer does at once: a monotone RECALIBRATION of the hand-set
    combination (which abl_recal also does) versus learning PER-RULE weights
    (which only full_L does). If full_L beats abl_recal, the gain is genuinely
    from per-rule weighting, not from recalibrating the operating point.
    Returns (val_scores, test_scores)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    if not rules:
        return np.zeros(len(val_i)), np.zeros(len(te_i))
    Xf = _hits(seqs, fit_i, rules, max_gap, occ_cap, "  A'fit")
    Xv = _hits(seqs, val_i, rules, max_gap, occ_cap, "  A'val")
    Xt = _hits(seqs, te_i, rules, max_gap, occ_cap, "  A'test")
    if recal_only:
        w = np.asarray([r["weight"] for r in rules])
        Xf, Xv, Xt = (Xf @ w)[:, None], (Xv @ w)[:, None], (Xt @ w)[:, None]

    # Degenerate fit fold (one class, or no firing variation) => fall back to the
    # hand-set weighted sum so the cell still yields a score rather than crashing.
    if len(np.unique(y_fit)) < 2 or Xf.std() == 0:
        w = np.asarray([r["weight"] for r in rules])
        return Xv @ w if not recal_only else Xv[:, 0], \
            Xt @ w if not recal_only else Xt[:, 0]

    sc = StandardScaler().fit(Xf)
    Xf, Xv, Xt = sc.transform(Xf), sc.transform(Xv), sc.transform(Xt)

    best_auc, best = -1.0, None
    for C in (0.1, 1.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        clf.fit(Xf, y_fit)
        try:
            auc = roc_auc_score(y_val, clf.predict_proba(Xv)[:, 1]) \
                if len(np.unique(y_val)) == 2 else 0.5
        except ValueError:
            auc = 0.5
        if auc > best_auc:
            best_auc, best = auc, clf
    return best.predict_proba(Xv)[:, 1], best.predict_proba(Xt)[:, 1]


_CTX: dict = {}


def _cell(cell):
    """One (variant, seed, fold): mine -> filter -> select -> calibrate -> score."""
    vname, seed, fold = cell
    c = _CTX
    a = c["args"]
    vcfg = c["VARIANTS"][vname]
    seqs = [c["seq_cache"][vcfg["use_predicates"]][s] for s in c["shas"]]
    by, y, orig, tl = c["by"], c["y"], c["orig"], c["tl"]

    tr_sha, te_sha = F.train_test(c["fa"], seed, fold)
    fit_sha, val_sha = OP.family_disjoint_val(tr_sha, c["fam_map"], seed=seed)  # D-6
    fit_i = np.array([by[s] for s in fit_sha])
    val_i = np.array([by[s] for s in val_sha])
    te_i = np.array([by[s] for s in te_sha])

    # A-abl3 attention arm reads the per-cell GAT weights cached by
    # scripts/analysis/gat_attention_seeds.py. Absent cache => the arm cannot
    # run; failing loudly beats silently seeding from a uniform prior, which
    # would make it a relabelled copy of frequency_all.
    att = None
    if vcfg["seeding"] == "attention":
        att = np.asarray(c["attention"][f"s{seed}f{fold}"]["token_weights"],
                         dtype=np.float64)

    cfg = dict(vcfg, min_support_pos=a.min_support, kappa_B_min=a.kappa_b,
               kappa_M_min=a.kappa_m, min_families=a.min_families,
               library_max_rules=a.library_max, max_gap=a.max_gap,
               occ_cap=a.occ_cap, seed_frac=0.25, seed=seed * 31 + fold,
               max_candidates_per_level=a.max_candidates_level,
               max_candidates_for_kappa=a.max_candidates_kappa,
               attention_weights=att)
    dl = P.Deadline(a.mine_timeout_s, f"A/{vname} s{seed}f{fold}")
    rules, diag = build_library(seqs, y, c["fam_arr"], orig, fit_i, cfg, vname, dl)
    diag.update(variant=vname, seed=int(seed), fold=int(fold),
                timed_out=bool(dl.hit), n_rules=len(rules))

    scorer = vcfg.get("scorer", "weighted")
    if scorer == "learned":                                 # Method A' (Amend. 10)
        val_s, te_s = score_learned(seqs, fit_i, val_i, te_i, y[fit_i], y[val_i],
                                    rules, a.max_gap, a.occ_cap,
                                    recal_only=vcfg.get("recal_only", False))
    else:                                                   # Method A hand-set sum
        val_s = score(seqs, val_i, rules, a.max_gap, a.occ_cap)
        te_s = score(seqs, te_i, rules, a.max_gap, a.occ_cap)
    thr = OP.threshold_at_fpr(val_s, orig[val_i], a.target_fpr) if rules else 1.0
    rows = M.rows_by_tercile(METHOD, vname, seed, fold, y[te_i],
                             (te_s >= thr).astype(int), te_s, orig[te_i],
                             tl[te_i], f"fpr_total@{a.target_fpr}")
    # Optional per-sample dump for downstream family-level analysis. Off by
    # default; the aggregate rows above are unaffected.
    preds = []
    if getattr(a, "dump_predictions", False):
        for k, i in enumerate(te_i):
            preds.append({"variant": vname, "seed": int(seed), "fold": int(fold),
                          "sha256": c["shas"][i], "family": c["fam_arr"][i],
                          "orig_label": orig[i], "y_true": int(y[i]),
                          "score": float(te_s[k]), "pred": int(te_s[k] >= thr)})
    return vname, seed, fold, rows, rules, diag, preds


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--variants", default="full,abl1,abl2,seed_random")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--min-support", type=float, default=0.10)
    ap.add_argument("--kappa-b", type=float, default=0.80)
    ap.add_argument("--kappa-m", type=float, default=0.70)
    ap.add_argument("--min-families", type=int, default=5)
    ap.add_argument("--library-max", type=int, default=30)
    ap.add_argument("--max-gap", type=int, default=5)
    ap.add_argument("--occ-cap", type=int, default=128)
    ap.add_argument("--max-candidates-level", type=int, default=20000)
    ap.add_argument("--max-candidates-kappa", type=int, default=2500)
    ap.add_argument("--mine-timeout-s", type=float, default=900)   # D-5b
    ap.add_argument("--attention-cache",
                    default=os.path.join(REPO_ROOT, "data", "gat_attention_seeds.json"),
                    help="A-abl3 attention arm (scripts.analysis.gat_attention_seeds)")
    ap.add_argument("--target-fpr", type=float, default=OP.TARGET_FPR_TOTAL)
    ap.add_argument("--dump-predictions", action="store_true",
                    help="write per-sample test predictions.csv (sha, family, score, pred)")
    ap.add_argument("--collapse-repeats", action="store_true",
                    help="SPEC v2 §1 (A″): collapse runs of consecutive identical "
                         "tokens before mining and matching")
    a = ap.parse_args(argv)

    tok = load_tokens(SNAP.path("tokens"))
    # The cached streams store predicate CODES; they are only meaningful if the
    # cache's vocabulary is a prefix of the current one (append-only evolution).
    cached_preds = list(tok.get("predicates", []))
    if cached_preds != list(FE.PREDICATES[:len(cached_preds)]):
        raise SystemExit("token cache predicate vocabulary is not a prefix of "
                         "src.common.features.PREDICATES — rebuild the streams")
    meta = pd.read_csv(SNAP.path("meta"))
    lab = pd.read_csv(SNAP.path("labels")).set_index("sha256")
    meta["orig_label"] = meta.sha256.map(lab.label)
    meta["y"] = (meta.orig_label == "dropper").astype(int)
    fa = F.load()
    shas = list(meta.sha256)
    by = {s: i for i, s in enumerate(shas)}
    y, orig, tl = meta.y.values, meta.orig_label.values, meta.trace_len.values
    fam_arr = meta.family.fillna("unknown").values
    fam_map = dict(zip(meta.sha256, fam_arr))

    VARIANTS = {
        "full":        dict(use_predicates=True,  use_kappa_M=True,  seeding="frequency_all"),
        "abl1":        dict(use_predicates=True,  use_kappa_M=False, seeding="frequency_all"),
        "abl2":        dict(use_predicates=False, use_kappa_M=True,  seeding="frequency_all"),
        "seed_freq":   dict(use_predicates=True,  use_kappa_M=True,  seeding="frequency"),
        "seed_random": dict(use_predicates=True,  use_kappa_M=True,  seeding="random"),
        "seed_attention": dict(use_predicates=True, use_kappa_M=True, seeding="attention"),
        # Method A' (Amendment 10): identical library, learned scorer. full_L
        # shares full's mining/admission/selection so a run containing both puts
        # A and A' on the same folds and same rules — C-A'2 isolates the scorer.
        "full_L":       dict(use_predicates=True, use_kappa_M=True,  seeding="frequency_all", scorer="learned"),
        # A'-abl_recal: logistic over the SINGLE hand-set score — recalibration
        # without per-rule weights. full_L minus this = the value of per-rule
        # learned weights.
        "full_L_recal": dict(use_predicates=True, use_kappa_M=True,  seeding="frequency_all", scorer="learned", recal_only=True),
    }
    want = [v.strip() for v in a.variants.split(",")]

    attention = {}
    if "seed_attention" in want:
        if not os.path.exists(a.attention_cache):
            ap.error(f"seed_attention needs {os.path.relpath(a.attention_cache, REPO_ROOT)}"
                     " — build it with scripts.analysis.gat_attention_seeds first")
        with open(a.attention_cache) as fh:
            attention = json.load(fh)["folds"]
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else sorted(fa.seed.unique())

    seq_cache = {True: token_seqs(tok, shas, True, a.collapse_repeats),
                 False: token_seqs(tok, shas, False, a.collapse_repeats)}

    # Fold-level parallelism. Each cell is independent (its own mining, its own
    # library, its own threshold), so the only shared state is read-only and
    # inherited through fork. Serially this is ~90s x 100 cells; on 16 cores it
    # is minutes.
    global _CTX
    _CTX = dict(seq_cache=seq_cache, shas=shas, by=by, y=y, orig=orig, tl=tl,
                fam_arr=fam_arr, fam_map=fam_map, fa=fa, args=a, VARIANTS=VARIANTS,
                attention=attention)

    cells = [(v, s, f) for v in want for s in seeds
             for f in sorted(fa.fold.unique())]
    rows, libraries, diags, preds_all = [], {}, [], []
    prog = P.Progress(len(cells), "A/cells")
    # fork, not spawn: workers must inherit _CTX (the token streams are
    # ~76 MB and re-importing them per worker under spawn would also lose
    # the module-global context entirely). macOS defaults to spawn.
    ctx = mp.get_context("fork")
    with ctx.Pool(min(a.jobs, len(cells))) as pool:
        for vname, seed, fold, r_rows, r_rules, r_diag, r_preds in pool.imap_unordered(
                _cell, cells, chunksize=1):
            rows += r_rows
            libraries[f"{vname}_s{seed}_f{fold}"] = r_rules
            diags.append(r_diag)
            preds_all += r_preds
            prog.step(f"{vname} s{seed}f{fold} rules={len(r_rules)}")
    prog.done()

    if a.dump_predictions and preds_all:
        pp = os.path.join(RIO.run_dir(METHOD, a.run_id), "predictions.csv")
        pd.DataFrame(preds_all).to_csv(pp, index=False)
        P.log(f"wrote per-sample predictions {os.path.relpath(pp, REPO_ROOT)}")

    path = RIO.write_folds(rows, METHOD, a.run_id)
    with open(os.path.join(RIO.run_dir(METHOD, a.run_id), "rules_library.json"), "w") as fh:
        json.dump({"token_names": [FE.token_name(i) for i in range(FE.VOCAB_SIZE)],
                   "libraries": libraries, "diagnostics": diags}, fh, indent=1, default=_json_default)
    P.log(f"saved {os.path.relpath(path, REPO_ROOT)} + rules_library.json")

    df = pd.DataFrame(rows)
    comparisons = []
    if "full" in want and "abl1" in want:
        comparisons.append({**ST.paired_wilcoxon(df[df.tercile == "all"], "full",
                                                 "abl1", "roc_auc",
                                                 alternative="two-sided"),
                            "tercile": "all", "name": "C-A2 full>abl1"})
    # C-A'2 (Amendment 10): the learned scorer must beat the hand-set one on the
    # SAME library. A positive effect and two-sided p_nb are required.
    if "full_L" in want and "full" in want:
        comparisons.append({**ST.paired_wilcoxon(df[df.tercile == "all"], "full_L",
                                                 "full", "roc_auc",
                                                 alternative="two-sided"),
                            "tercile": "all", "name": "C-A'2 full_L>full"})
    # Every pairwise test is anchored on `full`; a run that does not include it
    # (an ablation-only sweep) still has a valid parquet, so skip the tests
    # rather than throwing away a completed run at the last step.
    if "full" in want:
        for other in [v for v in want if v != "full"]:
            comparisons.append({**ST.paired_wilcoxon(df[df.tercile == "all"], "full",
                                                     other, "roc_auc"),
                                "tercile": "all", "name": f"full vs {other}"})
    else:
        P.log("no 'full' arm in this run — pairwise tests skipped")
    comparisons = ST.bonferroni(comparisons)
    RIO.write_summary(METHOD, a.run_id, vars(a), seeds,
                      {"variants": want,
                       "n_rules_mean": float(np.mean([d["n_rules"] for d in diags])),
                       "timed_out_folds": int(sum(d["timed_out"] for d in diags))},
                      comparisons)
    print(json.dumps(comparisons, indent=1, default=str))


if __name__ == "__main__":
    main()

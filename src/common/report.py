"""Generate the per-method markdown reports into `docs/repair/` (D-8).

    python -m src.common.report --method method_c_winmil --run-id c_main

Every table carries all three D-1 p-arms, with the normative one marked, so a
reader can see both what the chapter's convention would have said and what the
dependence-corrected test says.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from src.common import results_io as RIO, stats as ST


def _agg(df: pd.DataFrame, metric: str, tercile: str = "all") -> pd.DataFrame:
    d = df[df.tercile == tercile]
    g = d.groupby("variant")[metric]
    out = g.agg(["mean", "count"]).rename(columns={"mean": metric})
    out["ci"] = [ST.mean_ci(d[d.variant == v][metric], use_t=True)[1] for v in out.index]
    return out.sort_values(metric, ascending=False)


def method_report(method: str, run_id: str, ref: str, title: str,
                  extra: str = "") -> str:
    df = RIO.read_folds(method, run_id)
    with open(os.path.join(RIO.run_dir(method, run_id, create=False),
                           "summary.json")) as fh:
        summary = json.load(fh)

    L = [f"# {title}", "",
         f"Run `{run_id}` · git `{summary['git_hash'][:12]}` · "
         f"{summary['timestamp_utc'][:19]}Z",
         "", f"Спека: `specs/SPEC_remont_metodiv_v1.md`. "
         f"Рішення: `specs/DECISIONS_v1.md`. Нормативне плече p — "
         f"**{ST.NORMATIVE_P}** (D-1).", ""]

    L += ["## Головна таблиця (терциль `all`, усереднення по фолдах — D-2)", "",
          "| варіант | ROC-AUC | PR-AUC | F1 | recall | FPR_total | FPR_benign | n |",
          "|---|---|---|---|---|---|---|---|"]
    a = df[df.tercile == "all"].groupby("variant").agg(
        roc=("roc_auc", "mean"), pr=("pr_auc", "mean"), f1=("f1", "mean"),
        rec=("recall", "mean"), fpr=("fpr_total", "mean"),
        fprb=("fpr_benign", "mean"), n=("roc_auc", "count")
    ).sort_values("roc", ascending=False)
    for v, r in a.iterrows():
        mark = " **←**" if v == ref else ""
        L.append(f"| `{v}`{mark} | {r.roc:.4f} | {r.pr:.4f} | {r.f1:.4f} | "
                 f"{r.rec:.4f} | {r.fpr:.4f} | {r.fprb:.4f} | {int(r.n)} |")

    L += ["", "## За терцилями довжини траси (ROC-AUC)", "",
          "`short` не має жодного benign у всіх 25 фолдах, тому `fpr_benign` "
          "там `n/a` (D-7).", "",
          "| варіант | short | mid | long | розрив short−long |",
          "|---|---|---|---|---|"]
    piv = df.pivot_table(index="variant", columns="tercile", values="roc_auc",
                         aggfunc="mean")
    for v in a.index:
        if v not in piv.index:
            continue
        s, m, l = (piv.loc[v].get(k, np.nan) for k in ("short", "mid", "long"))
        L.append(f"| `{v}` | {s:.4f} | {m:.4f} | {l:.4f} | {s - l:+.4f} |")

    comps = summary.get("comparisons") or []
    if comps:
        L += ["", "## Парні порівняння (§0.2)", "",
              "| порівняння | страта | Δ | p_fold | p_seed | **p_nb** | "
              "α Бонферроні | значуще |", "|---|---|---|---|---|---|---|---|"]
        for c in comps:
            if not isinstance(c, dict) or "a" not in c:
                continue
            nm = c.get("name", f"{c['a']} vs {c['b']}")
            L.append(f"| {nm} | {c.get('tercile', '—')} | {c.get('delta', float('nan')):+.4f} | "
                     f"{c.get('p_fold', float('nan')):.4f} | "
                     f"{c.get('p_seed', float('nan')):.4f} | "
                     f"**{c.get('p_nb', float('nan')):.4f}** | "
                     f"{c.get('alpha_bonf', float('nan')):.4f} | "
                     f"{'ТАК' if c.get('significant') else 'ні'} |")

    crit = (summary.get("aggregates") or {}).get("criteria")
    if crit:
        L += ["", "## Заморожені критерії", "",
              "| критерій | стан | числа |", "|---|---|---|"]
        for k, v in crit.items():
            state = "**PASS**" if v.get("pass") else "**FAIL**"
            nums = ", ".join(f"{kk}={vv:.4f}" if isinstance(vv, float) else f"{kk}={vv}"
                             for kk, vv in v.items() if kk != "pass")
            L.append(f"| {k} | {state} | {nums} |")

    if extra:
        L += ["", extra]
    L += ["", "---", "",
          f"Джерело: `{os.path.relpath(RIO.run_dir(method, run_id, create=False), RIO.REPO_ROOT)}/"
          f"{{folds.parquet, summary.json}}`."]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--ref", default="rf_baseline")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    md = method_report(a.method, a.run_id, a.ref, a.title or a.method)
    out = a.out or RIO.report_path(f"{a.method}_{a.run_id}.md")
    with open(out, "w") as fh:
        fh.write(md + "\n")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()

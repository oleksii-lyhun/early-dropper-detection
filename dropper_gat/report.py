"""Aggregate experiment results into paper-ready tables + significance tests.

Reads <run>/all_results.csv (from run_experiments) and writes:
  <run>/report.md   : Markdown tables + significance summary
  <run>/tables.tex  : LaTeX (booktabs) versions of the tables
Generated tables live WITH their run under runs/; results/ holds only the
hand-written dissertation section.
  results/f1_comparison.png (optional, if matplotlib is available)

python -m dropper_gat.report --results results [--samples data/samples.pkl] [--metadata data/metadata.csv]
"""
import argparse
import os

import numpy as np
import pandas as pd


def _df_to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _ci(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    mean = vals.mean()
    ci = 1.96 * vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return (mean, ci)


def agg_by(df, metric_cols, group="model"):
    out = {}
    for g, sub in df.groupby(group):
        out[g] = {m: _ci(sub[m]) for m in metric_cols if m in sub.columns}
    return out


def _fmt(mc):
    m, c = mc
    if np.isnan(m):
        return "-"
    return f"{m:.3f} ± {c:.3f}"


def md_table(agg, metric_cols, group_name="Model", order=None):
    models = order or list(agg.keys())
    header = "| " + group_name + " | " + " | ".join(metric_cols) + " |"
    sep = "|" + "---|" * (len(metric_cols) + 1)
    lines = [header, sep]
    for mdl in models:
        if mdl not in agg:
            continue
        cells = [_fmt(agg[mdl].get(m, (float("nan"), float("nan")))) for m in metric_cols]
        lines.append("| " + str(mdl) + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def latex_table(agg, metric_cols, caption, label, group_name="Model", order=None):
    models = order or list(agg.keys())
    cols = "l" + "c" * len(metric_cols)
    head = " & ".join([group_name] + [m.replace("_", "\\_") for m in metric_cols]) + " \\\\"
    body = []
    for mdl in models:
        if mdl not in agg:
            continue
        cells = [_fmt(agg[mdl].get(m, (float("nan"), float("nan")))).replace("±", "$\\pm$")
                 for m in metric_cols]
        body.append(str(mdl).replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label +
            "}\n\\begin{tabular}{" + cols + "}\n\\toprule\n" + head +
            "\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}")


def significance(df_comp, metric, ref="gat"):
    """Paired test of ref vs each other model across matched (seed,fold)."""
    try:
        from scipy.stats import wilcoxon
    except Exception:  # noqa: BLE001
        return ["(scipy unavailable - significance test skipped)"]
    piv = df_comp.pivot_table(index=["seed", "fold"], columns="model", values=metric)
    if ref not in piv.columns:
        return [f"(reference model '{ref}' not present)"]
    lines = []
    for other in piv.columns:
        if other == ref:
            continue
        pair = piv[[ref, other]].dropna()
        if len(pair) < 3 or np.allclose(pair[ref], pair[other]):
            lines.append(f"  {ref} vs {other}: n={len(pair)} (too few or identical)")
            continue
        try:
            stat, p = wilcoxon(pair[ref], pair[other])
            diff = (pair[ref] - pair[other]).mean()
            star = "*" if p < 0.05 else ""
            lines.append(f"  {ref} vs {other} ({metric}): mean diff={diff:+.3f}, p={p:.4f}{star}")
        except Exception as e:  # noqa: BLE001
            lines.append(f"  {ref} vs {other}: test failed ({e})")
    return lines


def dataset_summary(samples_pkl, metadata_csv):
    rows = []
    if metadata_csv and os.path.exists(metadata_csv):
        md = pd.read_csv(metadata_csv, dtype=str).fillna("")
        md.columns = [c.lower() for c in md.columns]
        for lab, sub in md.groupby("label"):
            det = (sub["detonated"].str.lower() == "true").sum() if "detonated" in sub else ""
            rows.append({"class": lab, "collected": len(sub), "detonated": det,
                         "families": sub["family"].nunique() if "family" in sub else ""})
    if samples_pkl and os.path.exists(samples_pkl):
        import pickle
        with open(samples_pkl, "rb") as fh:
            s = pickle.load(fh)
        used = pd.Series([x["label"] for x in s]).value_counts()
        fam = pd.DataFrame([{"label": x["label"], "family": x["family"]} for x in s])
        if rows:
            for r in rows:
                r["used"] = int(used.get(r["class"], 0))
        else:
            for lab in used.index:
                rows.append({"class": lab, "used": int(used[lab]),
                             "families": int(fam[fam.label == lab]["family"].nunique())})
    return pd.DataFrame(rows)


def build_report(results_dir, samples_pkl=None, metadata_csv=None):
    df = pd.read_csv(os.path.join(results_dir, "all_results.csv"))
    md, tex = ["# Experiment results\n"], []

    comp_metrics = ["f1", "pr_auc", "roc_auc", "prec@fpr=1%", "fpr", "fnr"]
    model_order = ["gat", "gcn", "rf", "lstm"]

    # dataset summary
    ds = dataset_summary(samples_pkl, metadata_csv)
    if not ds.empty:
        md.append("## Dataset summary\n")
        md.append(_df_to_md(ds))
        md.append("")

    # comparison
    if "comparison" in df["experiment"].values:
        sub = df[df.experiment == "comparison"]
        agg = agg_by(sub, comp_metrics)
        md.append("## Model comparison (family-disjoint; mean ± 95% CI)\n")
        md.append(md_table(agg, comp_metrics, order=model_order))
        md.append("")
        tex.append(latex_table(agg, comp_metrics, "Model comparison (family-disjoint).",
                               "tab:comparison", order=model_order))
        md.append("### Significance (paired Wilcoxon, GAT vs baselines)\n")
        md += significance(sub, "f1")
        md += significance(sub, "pr_auc")
        md.append("")

    # specificity
    if "specificity" in df["experiment"].values:
        sub = df[df.experiment == "specificity"]
        cols = ["dropper_recall", "mo_false_alarm", "benign_false_alarm"]
        agg = agg_by(sub, cols)
        md.append("## Specificity of GAT (mean ± 95% CI)\n")
        md.append(md_table(agg, cols))
        md.append("")

    # temporal vs family-split
    if "temporal" in df["experiment"].values:
        tsub = df[df.experiment == "temporal"]
        csub = df[(df.experiment == "comparison") & (df.model == "gat")]
        tm, _ = _ci(tsub["f1"]); cm, _ = _ci(csub["f1"])
        md.append("## Temporal generalization (GAT, F1)\n")
        md.append(f"- family-split F1: {cm:.3f}\n- temporal-split F1: {tm:.3f}\n"
                  f"- drop: {cm - tm:+.3f}\n")

    # ablation
    if "ablation" in df["experiment"].values:
        sub = df[df.experiment == "ablation"]
        agg = agg_by(sub, ["f1", "pr_auc"])
        order = ["gat_full", "gat_no_edge", "gat_no_emb", "gat_heads1", "gcn_no_attention"]
        md.append("## Ablation (mean ± 95% CI)\n")
        md.append(md_table(agg, ["f1", "pr_auc"], group_name="Variant", order=order))
        md.append("")
        tex.append(latex_table(agg, ["f1", "pr_auc"], "Ablation study.", "tab:ablation",
                               group_name="Variant", order=order))

    # robustness
    if "robustness" in df["experiment"].values:
        rsub = df[df.experiment == "robustness"]
        csub = df[df.experiment == "comparison"]
        md.append("## Robustness to obfuscation (F1: original vs obfuscated)\n")
        rows = []
        for m in rsub["model"].unique():
            o, _ = _ci(csub[csub.model == m]["f1"])
            ob, _ = _ci(rsub[rsub.model == m]["f1"])
            rows.append({"model": m, "original_F1": f"{o:.3f}", "obfuscated_F1": f"{ob:.3f}",
                         "drop": f"{o - ob:+.3f}"})
        md.append(_df_to_md(pd.DataFrame(rows)))
        md.append("")

    # write outputs
    with open(os.path.join(results_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    with open(os.path.join(results_dir, "tables.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(tex))

    # optional plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sub = df[df.experiment == "comparison"]
        if not sub.empty:
            means = [(_ci(sub[sub.model == m]["f1"])) for m in model_order if m in sub.model.values]
            labels = [m for m in model_order if m in sub.model.values]
            ys = [a[0] for a in means]; es = [a[1] for a in means]
            plt.figure(figsize=(5, 3))
            plt.bar(labels, ys, yerr=es, capsize=4, color="#2e6da4")
            plt.ylabel("F1"); plt.ylim(0, 1); plt.title("Model comparison (F1)")
            plt.tight_layout()
            plt.savefig(os.path.join(results_dir, "f1_comparison.png"), dpi=200)
    except Exception:  # noqa: BLE001
        pass

    print(f"[saved] {os.path.join(results_dir, 'report.md')}")
    print(f"[saved] {os.path.join(results_dir, 'tables.tex')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Aggregate results into paper tables")
    ap.add_argument("--results", default="runs/results")
    ap.add_argument("--samples", default=None)
    ap.add_argument("--metadata", default=None)
    args = ap.parse_args(argv)
    build_report(args.results, args.samples, args.metadata)


if __name__ == "__main__":
    main()

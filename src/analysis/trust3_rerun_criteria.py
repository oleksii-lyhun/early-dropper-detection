# -*- coding: utf-8 -*-
"""Агрегація критеріїв виправленої підтверджувальної перевірки 4.2.5-bis.

Пре-реєстрація: цей скрипт зафіксовано ДО запуску прогону
(docs/plans/Experiment_Plan_4_2_5_rerun.md) і після запуску не змінюється.

Вхід:  runs/results_trust3_rerun/trust3_{scenario}_s{seed}.csv,
       scenario ∈ {random, family, imbalanced}, seed ∈ 100..124.
Вихід: runs/results_trust3_rerun/criteria_report.md (+ stdout).

Операційна точка (зафіксована): λ = 0,9; τ_min = 0,4; ρ_h = 0,1.

Критерії:
  С1′ (первинний тест — random): при атаці A1, k = 1 парна різниця
      trust_f1 − majority_f1 > 0 і двобічний точний Вілкоксон p < 0,05 за
      25 сідами. Вторинні: family, imbalanced (поправка Голма за двома),
      а також trust_f1 − mean_f1 (ізолює ефект ваг довіри; Голм за трьома
      сценаріями) і A2 описово.
  С2′: у кожному сценарії (A1, k = 1):
      (i) приманки: per-seed нижня межа цензурованої медіани
          L_s = detect_decoys_med_s, якщо detect_rate_s ≥ 0,5, інакше +inf;
          статистика сценарію — медіана L_s за сідами. L — НИЖНЯ межа
          справжньої цензурованої медіани (заморожений скрипт прогону
          агрегує потоки і не дає попотокових значень), тому L > 15 —
          остаточне невиконання, а L ≤ 15 — необхідна умова виконання, що
          звітується з цим застереженням;
      (ii) хибні виселення: середнє за сідами false_evict_frac ≤ 0,05
          (k = 1; значення за k = 0 звітується описово).
  С3′ (family): середнє за сідами парних відношень повноти
      dist_k0_recall / cen_recall ≥ 0,9 І середнє відношень точності
      P(dist) / P(cen) ≥ 0,9, де точність відновлюється з F1 та повноти:
      P = F1·R / (2R − F1) (рядки з 2R − F1 ≤ 0 чи R = 0 виключаються і
      перелічуються у звіті).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN_DIR = os.path.join(REPO, "runs", "results_trust3_rerun")
SCENARIOS = ("random", "family", "imbalanced")
SEEDS = range(100, 125)
OP = {"lam": 0.9, "tau_min": 0.4, "rho_h": 0.1}
ALPHA = 0.05


def load():
    frames, missing = [], []
    for sc in SCENARIOS:
        for s in SEEDS:
            p = os.path.join(RUN_DIR, f"trust3_{sc}_s{s}.csv")
            if os.path.exists(p):
                frames.append(pd.read_csv(p))
            else:
                missing.append(os.path.basename(p))
    if missing:
        print(f"УВАГА: відсутні {len(missing)} CSV: {missing[:5]}…")
    df = pd.concat(frames, ignore_index=True)
    for col, val in OP.items():
        df = df[np.isclose(df[col], val)]
    return df


def prec(f1, r):
    denom = 2 * r - f1
    if denom <= 0 or r <= 0 or f1 <= 0:
        return np.nan
    return f1 * r / denom


def wtest(diffs):
    diffs = np.asarray(diffs, dtype=float)
    if np.allclose(diffs, 0):
        return 1.0
    return float(wilcoxon(diffs, alternative="two-sided",
                          method="exact" if len(diffs) <= 25 else "auto").pvalue)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    m = len(ps)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    df = load()
    out = ["# 4.2.5-bis — звіт за критеріями (пре-зареєстрована агрегація)", ""]

    # ---------- С1′ ----------
    out.append("## С1′ — перевага зваженої довірою агрегації (A1, k=1)")
    p_secondary, rows_c1 = {}, {}
    for sc in SCENARIOS:
        g = (df[(df.scenario == sc) & (df.attack == "A1") & (df.k == 1)]
             .sort_values("seed"))
        d_maj = (g.trust_f1 - g.majority_f1).values
        d_mean = (g.trust_f1 - g.mean_f1).values
        rows_c1[sc] = dict(n=len(g),
                           d_maj_mean=float(np.mean(d_maj)), p_maj=wtest(d_maj),
                           d_mean_mean=float(np.mean(d_mean)), p_mean=wtest(d_mean))
    p_primary = rows_c1["random"]["p_maj"]
    sec = ["family", "imbalanced"]
    adj_sec = holm([rows_c1[sc]["p_maj"] for sc in sec])
    adj_mean = holm([rows_c1[sc]["p_mean"] for sc in SCENARIOS])
    c1_pass = rows_c1["random"]["d_maj_mean"] > 0 and p_primary < ALPHA
    out.append(f"- ПЕРВИННИЙ (random, vs більшість): Δ = "
               f"{rows_c1['random']['d_maj_mean']:+.4f}, p = {p_primary:.4g} → "
               f"{'ВИКОНАНО' if c1_pass else 'НЕ ВИКОНАНО'} (n = {rows_c1['random']['n']})")
    for sc, a in zip(sec, adj_sec):
        out.append(f"- вторинний ({sc}, vs більшість): Δ = "
                   f"{rows_c1[sc]['d_maj_mean']:+.4f}, p = {rows_c1[sc]['p_maj']:.4g}, "
                   f"Голм p = {a:.4g}")
    for sc, a in zip(SCENARIOS, adj_mean):
        out.append(f"- вторинний ({sc}, vs незважене середнє): Δ = "
                   f"{rows_c1[sc]['d_mean_mean']:+.4f}, p = {rows_c1[sc]['p_mean']:.4g}, "
                   f"Голм p = {a:.4g}")
    out.append("")

    # ---------- С2′ ----------
    out.append("## С2′ — приманки та хибні виселення (A1)")
    for sc in SCENARIOS:
        g1 = df[(df.scenario == sc) & (df.attack == "A1") & (df.k == 1)].sort_values("seed")
        g0 = df[(df.scenario == sc) & (df.attack == "A1") & (df.k == 0)].sort_values("seed")
        L = np.where(g1.detect_rate.values >= 0.5,
                     g1.detect_decoys_med.values, np.inf)
        L_med = float(np.median(L))
        fe1 = float(np.mean(g1.false_evict_frac.values))
        fe0 = float(np.mean(g0.false_evict_frac.values))
        rate = float(np.mean(g1.detect_rate.values))
        decoys_ok = L_med <= 15 and np.isfinite(L_med)
        fe_ok = fe1 <= 0.05
        verdict = ("НЕ ВИКОНАНО (остаточно: нижня межа > 15)" if not decoys_ok else
                   "необхідну умову виконано (L ≤ 15; точна цензурована медіана "
                   "недоступна з агрегатів)") + \
                  ("; виселення ≤ 5 % ВИКОНАНО" if fe_ok else "; виселення > 5 % — НЕ ВИКОНАНО")
        out.append(f"- {sc}: медіана L = {L_med:.1f} приманок; частка виявлення "
                   f"{rate:.2f}; хибні виселення k=1: {fe1:.3f} (k=0: {fe0:.3f}) → {verdict}")
    out.append("")

    # ---------- С3′ ----------
    out.append("## С3′ — колективна повнота з підлогою точності (family, k=0)")
    g = df[(df.scenario == "family") & (df.attack == "A1") & (df.k == 0)].sort_values("seed")
    g = g.drop_duplicates("seed")
    rec_ratio = (g.dist_k0_recall / g.cen_recall).values
    p_dist = np.array([prec(f, r) for f, r in zip(g.dist_k0, g.dist_k0_recall)])
    p_cen = np.array([prec(f, r) for f, r in zip(g.cen_f1, g.cen_recall)])
    valid = np.isfinite(p_dist) & np.isfinite(p_cen) & (p_cen > 0)
    prec_ratio = p_dist[valid] / p_cen[valid]
    rr, pr = float(np.mean(rec_ratio)), float(np.mean(prec_ratio))
    c3_pass = rr >= 0.9 and pr >= 0.9
    out.append(f"- відношення повноти: {rr:.3f} (сідів: {len(rec_ratio)}); "
               f"відношення точності: {pr:.3f} (валідних: {int(valid.sum())}, "
               f"виключено: {int((~valid).sum())}) → "
               f"{'ВИКОНАНО' if c3_pass else 'НЕ ВИКОНАНО'} (обидва ≥ 0,90)")
    out.append("")

    # ---------- описово ----------
    out.append("## Описово (без критеріїв)")
    for sc in SCENARIOS:
        g3 = df[(df.scenario == sc) & (df.attack == "A1") & (df.k == 3)]
        d3 = float(np.mean(g3.trust_f1 - g3.majority_f1))
        m0 = df[(df.scenario == sc) & (df.attack == "A1") & (df.k == 0)].majority_f1.mean()
        m3 = g3.majority_f1.mean()
        out.append(f"- {sc}, k=3: Δ(trust−majority) = {d3:+.4f}; "
                   f"падіння majority F1 від k=0: {m0 - m3:+.4f}")
    text = "\n".join(out)
    os.makedirs(RUN_DIR, exist_ok=True)
    with open(os.path.join(RUN_DIR, "criteria_report.md"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())

# Early Dropper Detection — supplementary code, data manifest and results

Supplementary materials for the PhD thesis **“Methods and means of detecting
malicious droppers in computer systems”** by Oleksii Lyhun (Khmelnytskyi
National University, 2027): code of the methods, corpus manifests, frozen
folds and the canonical per-split results behind chapter 4 and appendix В.
The early-detection part also accompanies the article *“Method for early
detection of malicious droppers from the initial fragment of the API call
sequence”* (Scientific Bulletin of UNFU).

Супровідні матеріали до дисертації **«Методи та засоби виявлення зловмисних
дроперів у комп’ютерних системах»** О. О. Лигуна (ХНУ, 2027): код методів,
переліки корпусу, зафіксовані розбиття та канонічні результати прогонів, з яких
сформовано розділ 4 і додаток В. Частина про раннє виявлення є також супроводом
до статті «Метод раннього виявлення зловмисних дроперів за початковим фрагментом
послідовності викликів API» (Науковий вісник НЛТУ України).

No malware binaries or sandbox reports are distributed. The corpus is
described by SHA-256 manifests; samples can be located by hash in public
repositories (e.g. MalwareBazaar) and detonated in CAPEv2 as described below.

## Structure / Структура

- `dropper_gat/` — first-generation package (initial set of 2004 programs,
  thesis §4.2–4.3): CAPEv2 report parsing (`parse_reports.py`), directed
  API-call graphs (`graphs.py`), graph-attention model and baselines
  (`models.py`, `baselines.py`, `train_gnn.py`, `static_features.py`),
  family-disjoint splitting (`splits.py`), metrics, experiment runner and
  reports (`run_experiments.py`, `compare.py`, `report.py`), paired UPX
  packing experiment (`h2_pairing.py`, `h2_eval.py`), corpus collection and
  CAPEv2 submission (`collect_samples.py`, `gather_benign.py`,
  `submit_cape.py`; credentials only via environment variables).
- `src/common/` — shared protocol: data snapshot selection (`snapshot.py`),
  frozen family-disjoint folds (`folds.py`), “category–predicate” token
  vocabulary (`features.py`), shared operating point at a bounded
  false-positive rate (`operating_point.py`), per-split metrics and paired
  tests — Nadeau–Bengio, Wilcoxon, Bonferroni (`metrics.py`, `stats.py`),
  results I/O and reports.
- `src/method_e_early/` — early detection from the initial fragment of the
  API-call sequence: selection of the bound K on tuning data, control
  selections of events, threshold calibration (thesis §3.2, §4.2).
- `src/method_a_seqrules/` — formation of recognition rules over system
  events: gap-constrained sequential mining, dual specificity, greedy
  selection by coverage gain, final scorer (thesis §3.3, §4.2).
- `src/method_b_trustnet/` — distributed detection: node trust from hidden
  control programs and abstention (`trustnet.py`, `trustnet_s.py`,
  `probes.py`), verification states of received rules and rule-library
  exchange (`rule_validation.py`, `run_r2.py`, `run_r3.py`), criteria
  (`criteria.py`) (thesis §3.4, §4.3).
- `src/method_c_winmil/`, `src/method_d_repr/` — auxiliary studies
  (windowed multiple-instance detection, representation panel).
- `src/analysis/` — time to accumulate K calls, sandbox VM-pool simulation,
  aggregation of the pre-registered trust re-run.
- `data/` — corpus manifests with SHA-256, class and family labels
  (`corpus_manifest_v3.csv` — main set of 2432 programs;
  `dataset_manifest.csv` — full corpus; `dataset_v4.csv` — additional
  series of 700 programs), frozen folds (`folds_v2.json` — initial set,
  `folds_v3.json` — main set, `folds_v4.json` — additional series) and
  fold provenance (`frozen_run_meta*.csv`).
- `results/` — canonical runs behind the tables of thesis chapter 4 and
  appendix В:
  - `e_v3_final/` — early detection, main set: per-sample predictions for
    the initial fragment, full sequence and three controls, budget
    selection, criteria, summary (tables В.1, В.3, В.4);
  - `aprime_v3/` — rule method: predictions, rule libraries, summary
    (table В.2); `cascade_v3/` — rules → full-model cascade (В.5);
    `rf_full_v3/` — full-sequence n-gram Random Forest baseline;
  - `trust3_rerun/` — pre-registered trust-weighting re-run, 25 seeds ×
    3 data-distribution scenarios (В.6, В.7); `rule_exchange_b2_v3/` —
    rule-library exchange (В.8);
  - `e_v4/` — additional series of 700 programs (В.9);
  - `upx_paired/` — paired UPX experiment on 149 twins for rules,
    graph-attention model and static classifier (В.10);
  - `gat_vs_rf_2004/` — first-generation comparison on the initial set
    (table 4.2); `vm_pool_sim.json`, `time_to_k_stats.json`;
  - `appendix_B_tables/` — per-split tables exactly as printed in
    appendix В, derived from the folders above.
- `requirements.txt`, `ENVIRONMENT.txt` — dependencies and pinned versions.

## Reproducing / Відтворення

Samples are detonated in CAPEv2 2.5 (KVM/QEMU, Windows guest, 180 s window,
no network; the additional series — with simulated network services).
Reports are parsed into per-process call sequences
(`python -m dropper_gat.parse_reports`), the data snapshot is selected with
the `SNAPSHOT` environment variable (`v2`, `v3`, `v4`), and the methods are
run from the repository root as Python modules, e.g.

```
SNAPSHOT=v3 python -m src.method_e_early.run --run-id e_v3 --select val --nb-rho 0.25
SNAPSHOT=v3 python -m src.method_a_seqrules.run --run-id a_v3
SNAPSHOT=v3 python -m src.method_b_trustnet.run_r2 --run-id b2_v3
```

All experiments use the frozen folds in `data/folds_*.json` and fixed RNG
seeds; the n-gram, rule and distributed methods reproduce bit-for-bit, the
graph-attention model on CPU reproduces within ±0.01–0.04 ROC-AUC per split.
Success criteria were frozen before the runs (see thesis chapter 4).

Зразки виконують у пісочниці CAPEv2 2.5 (KVM/QEMU, гість Windows, вікно
180 с, без мережі). Звіти розбирають у послідовності викликів за процесами,
знімок даних задають змінною `SNAPSHOT`, методи запускають із кореня
репозиторію як модулі Python (приклади вище). Усі досліди використовують
зафіксовані розбиття та зерна генераторів.

## License

MIT (code and manifests). No malware binaries or sandbox reports are included.

# Early Dropper Detection — data manifest and code

Supplementary materials for the article **“Method for early detection of
malicious droppers from the initial fragment of the API call sequence”**
(О. О. Лигун, Б. О. Савенко, А. В. Боярчук; Науковий вісник НЛТУ України).

Супровідні матеріали до статті **«Метод раннього виявлення зловмисних
дроперів за початковим фрагментом послідовності викликів API»**.

## Contents / Вміст

- `data/corpus_manifest_v3.csv` — SHA-256, class label, family label,
  first-seen date, trace length and process count for all 2432 corpus
  samples (перелік SHA-256 усіх зразків корпусу з класовими та родинними
  мітками). Malicious binaries are **not** distributed; they can be located
  by hash in public repositories (e.g. MalwareBazaar).
- `data/folds_v3.json` — the 25 family-disjoint splits (5×5 CV) with seeds,
  identical for all compared variants (25 родинно-роз'єднаних розбиттів).
- `src/method_e_early/` — the early-detection method: counting
  representation of the initial fragment, observation-bound selection,
  threshold calibration, controls (код методу).
- `src/common/` — shared protocol code: features, folds, metrics,
  operating point, Nadeau–Bengio statistics (спільний протокол).
- `src/analysis/time_to_k.py` — time to accumulate the first K calls from
  sandbox report timestamps (час накопичення перших K викликів).
- `src/analysis/vm_pool_sim.py` — discrete-event simulation of sandbox
  guest-VM holding under the fixed-window vs early-termination policies
  (модельний потік зразків: утримання гостьових ВМ).
- `results/e_v3_final/` — per-split outputs of the final run: selected K,
  thresholds, per-sample predictions, summary (результати за кожним
  розбиттям).
- `results/upx_paired_verdict.json` — paired UPX-twin experiment verdict
  (первинні значення досліду з перепакуванням).
- `results/vm_pool_sim.json`, `results/time_to_k_stats.json` — simulation
  and timing outputs reported in the article.
- `ENVIRONMENT.txt` — pinned software versions (версії середовища).

## Reproducing / Відтворення

Samples are detonated in CAPEv2 2.5 (KVM/QEMU, Windows guest, 180 s window,
no network). Reports are parsed into per-process call sequences; the method
consumes only the first K calls. RNG seeds are fixed per split and stored
in `data/folds_v3.json`; all compared variants share identical splits,
dictionaries and classifier configuration (Random Forest, 300 trees,
class-weighted).

Запуск методу (за наявності локально зібраних звітів):

```
python -m src.method_e_early.run --run-id demo
```

## License

MIT. The manifest lists hashes and metadata only; no malware binaries are
included or distributed.

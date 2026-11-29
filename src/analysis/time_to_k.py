# -*- coding: utf-8 -*-
"""Час накопичення перших K викликів API у трасах зрізу v3 (n=2432).

Джерела звітів: reports_all/ (розпакувати з backup/reports_all.tar.zst у корінь
репозиторію), runs/repair/i1_benign/out*/ (локальні) та reports/ (локальні).
Вихід: runs/analysis/time_to_k/. Разовий описовий аналіз для §3.1/§4.2.3
дисертації; жодних критеріїв не перевіряє.

Порядок викликів відтворює dropper_gat/parse_reports.py: процеси в порядку
появи у звіті, виклики кожного процесу поспіль (конкатенація). Для зразків з
трасою, коротшою за K, момент рішення = останній виклик (min(K, T), як у
формулі (3.2) дисертації). Час = розмах міток (max - min) серед перших
min(K, T) викликів; додатково рахуємо наївне ts[K-1] - ts[0] для контролю
немонотонності міжпроцесного чергування.
"""
import csv, glob, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "runs", "analysis", "time_to_k")
KS = (32, 64)


def parse_ts(t):
    if isinstance(t, (int, float)):
        return float(t) if t else None
    if isinstance(t, str):
        for fmt in ("%Y-%m-%d %H:%M:%S,%f", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(t, fmt).timestamp()
            except ValueError:
                continue
    return None


def one(args):
    sha, path = args
    try:
        with open(path) as f:
            r = json.load(f)
    except Exception as e:
        return {"sha": sha, "err": f"json:{type(e).__name__}"}
    beh = r.get("behavior") or {}
    procs = beh.get("processes") or r.get("processes") or []
    calls = []
    for p in procs:
        for c in (p.get("calls") or p.get("api_calls") or []):
            if isinstance(c, dict) and (c.get("api") or c.get("name")):
                calls.append(c)
        if len(calls) >= max(KS):
            break
    if not calls:
        return {"sha": sha, "err": "no_calls"}
    out = {"sha": sha, "T_seen": len(calls)}
    for K in KS:
        head = calls[: min(K, len(calls))]
        tss = [parse_ts(c.get("timestamp", c.get("time"))) for c in head]
        tss = [t for t in tss if t is not None]
        if len(tss) < 2:
            out[f"err_k{K}"] = "no_ts"
            continue
        out[f"span_{K}"] = max(tss) - min(tss)
        out[f"naive_{K}"] = tss[-1] - tss[0]
        out[f"trunc_{K}"] = int(len(head) < K)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    labels = {}
    with open(os.path.join(REPO, "data/labels_v3.csv")) as f:
        for row in csv.DictReader(f):
            labels[row["sha256"]] = row["label"]

    paths = {}
    for p in glob.glob(os.path.join(REPO, "reports_all/*.json")):
        paths.setdefault(os.path.basename(p)[:-5], p)
    for p in glob.glob(os.path.join(REPO, "runs/repair/i1_benign/out*/*.json")):
        paths.setdefault(os.path.basename(p)[:-5], p)
    for p in glob.glob(os.path.join(REPO, "reports/*/*.json")):
        paths.setdefault(os.path.basename(p)[:-5], p)

    todo = [(s, paths[s]) for s in labels if s in paths]
    missing = [s for s in labels if s not in paths]
    print(f"зразків v3: {len(labels)}; знайдено звітів: {len(todo)}; без звіту: {len(missing)}", flush=True)

    rows, done = [], 0
    with ProcessPoolExecutor(max_workers=10) as ex:
        for res in ex.map(one, todo, chunksize=16):
            rows.append(res)
            done += 1
            if done % 200 == 0:
                print(f"  оброблено {done}/{len(todo)}", flush=True)

    with open(os.path.join(OUT, "time_to_k_raw.json"), "w") as f:
        json.dump({"rows": rows, "missing": missing}, f)

    errs = [r for r in rows if "err" in r]
    print(f"помилок читання: {len(errs)}")

    def stats(vals):
        vals = sorted(vals)
        n = len(vals)
        med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
        rng = random.Random(20260908)
        boots = []
        for _ in range(10000):
            bs = sorted(rng.choice(vals) for _ in range(n))
            boots.append(bs[n // 2] if n % 2 else (bs[n // 2 - 1] + bs[n // 2]) / 2)
        boots.sort()
        return {"n": n, "median": med,
                "ci_lo": boots[249], "ci_hi": boots[9749],
                "p25": vals[int(0.25 * n)], "p75": vals[int(0.75 * n)],
                "p95": vals[int(0.95 * n)], "max": vals[-1]}

    report = {}
    for K in KS:
        ok = [r for r in rows if f"span_{K}" in r]
        report[f"K={K}"] = {
            "усі": stats([r[f"span_{K}"] for r in ok]),
            "обрізаних (T<K)": sum(r.get(f"trunc_{K}", 0) for r in ok),
            "негативних naive": sum(1 for r in ok if r[f"naive_{K}"] < 0),
        }
        for cls in ("dropper", "malware_other", "benign"):
            labs = {r["sha"] for r in ok}
            vals = [r[f"span_{K}"] for r in ok if labels_map.get(r["sha"]) == cls]
            if vals:
                report[f"K={K}"][cls] = stats(vals)

    with open(os.path.join(OUT, "time_to_k_stats.json"), "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    labels_map = {}
    with open(os.path.join(REPO, "data/labels_v3.csv")) as f:
        for row in csv.DictReader(f):
            labels_map[row["sha256"]] = row["label"]
    main()

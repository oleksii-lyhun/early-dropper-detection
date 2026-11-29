# -*- coding: utf-8 -*-
"""Модельний потік зразків: утримання гостьових ВМ пісочниці за базової
та ранньої політик спостереження (відповідь на заув. 1 і питання 26
рецензії НЛТУ, раунд 2; профіль F7 — обчислювальна інфраструктура).

Вхід: runs/analysis/time_to_k/time_to_k_raw.json (посемплові часи
накопичення перших 64 викликів, виміряні за мітками звітів пісочниці;
генерується src/analysis/time_to_k.py із локальних звітів зрізу v3,
n = 2432).

Модель. Потік зразків — пуассонівський з інтенсивністю λ. Кожен зразок
займає одну гостьову ВМ на час сеансу:
  базова політика:  s = o + W,            W = 180 с (фіксоване вікно);
  рання політика:   s = o + t_obs(d),     t_obs(d) = min(θ64(d), W),
                    і з імовірністю α зразок додатково проходить
                    повний сеанс поглибленого аналізу (o + W).
o — накладні витрати підготовки сеансу (відкат знімка, запуск гостя,
доставка зразка); α — частка зразків, переданих на поглиблений етап.
t_obs(d) семплюється з емпіричного розподілу зрізу v3 (бутстреп).

Метрики: середня і пікова (99-й перцентиль) кількість одночасно
утримуваних ВМ за фіксованої λ (дискретно-подієва симуляція;
середнє звіряється із законом Літтла λ·E[s]) та пропускна здатність
вузла з фіксованим пулом ВМ. Пам'ять вузла пропорційна кількості
одночасних ВМ за фіксованого обсягу на гостя (R_VM, ГіБ).

Запуск:  .venv/bin/python -m src.analysis.vm_pool_sim
"""
import json
import os
import random

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(REPO, "runs", "analysis", "time_to_k", "time_to_k_raw.json")
OUT = os.path.join(REPO, "runs", "analysis", "vm_pool_sim")

W = 180.0          # вікно детонації, с
SEED = 20261129
N_SIM = 200_000    # зразків у симуляції на конфігурацію
LAMBDA = 20 / 60.0  # інтенсивність потоку, зразків/с (= 1200/год)
OVERHEADS = (15.0, 30.0, 60.0)   # o, с
ALPHAS = (0.0, 0.25, 0.5)        # частка передань на поглиблений етап
R_VM = 4.0         # ГіБ на гостьову ВМ (для прикладу в тексті)


def load_tobs():
    with open(RAW) as f:
        rows = json.load(f)["rows"]
    vals = []
    for r in rows:
        if "span_64" in r:
            vals.append(min(float(r["span_64"]), W))
    return vals


def simulate(tobs, lam, o, alpha, rng):
    """Пуассонівські прибуття; повертає (сер., p99) одночасних ВМ."""
    t = 0.0
    events = []  # (час_завершення)
    busy_samples = []
    import heapq
    heap = []
    # зважено семплюємо наперед
    for _ in range(N_SIM):
        t += rng.expovariate(lam)
        hold = o + rng.choice(tobs)
        if rng.random() < alpha:
            hold += o + W
        # знімаємо завершені
        while heap and heap[0] <= t:
            heapq.heappop(heap)
        heapq.heappush(heap, t + hold)
        busy_samples.append(len(heap))
    # відкидаємо розігрів (перші 10 %)
    tail = busy_samples[N_SIM // 10:]
    tail.sort()
    mean = sum(tail) / len(tail)
    p99 = tail[int(0.99 * len(tail))]
    return mean, p99


def main():
    os.makedirs(OUT, exist_ok=True)
    tobs = load_tobs()
    n = len(tobs)
    tobs_sorted = sorted(tobs)
    e_tobs = sum(tobs) / n
    med = tobs_sorted[n // 2]
    p95 = tobs_sorted[int(0.95 * n)]
    print(f"t_obs: n={n}, медіана={med:.3f} с, середнє={e_tobs:.2f} с, p95={p95:.2f} с")

    rng = random.Random(SEED)
    results = {"t_obs": {"n": n, "median": med, "mean": e_tobs, "p95": p95},
               "lambda_per_hour": LAMBDA * 3600, "W": W, "R_VM_GiB": R_VM,
               "configs": []}
    for o in OVERHEADS:
        base_es = o + W
        base_mean, base_p99 = simulate(tobs, LAMBDA, o, 1.0, rng) if False else (None, None)
        # базова політика: hold = o + W завжди (симулюємо окремо)
        t = 0.0
        import heapq
        heap, busy = [], []
        for _ in range(N_SIM):
            t += rng.expovariate(LAMBDA)
            while heap and heap[0] <= t:
                heapq.heappop(heap)
            heapq.heappush(heap, t + base_es)
            busy.append(len(heap))
        tail = sorted(busy[N_SIM // 10:])
        base_mean = sum(tail) / len(tail)
        base_p99 = tail[int(0.99 * len(tail))]
        row_base = {"policy": "base", "o": o, "alpha": None,
                    "E_s": base_es, "little": LAMBDA * base_es,
                    "mean_vms": base_mean, "p99_vms": base_p99,
                    "mem_mean_GiB": base_mean * R_VM, "mem_p99_GiB": base_p99 * R_VM}
        results["configs"].append(row_base)
        print(f"\no={o:.0f} с БАЗОВА: E[s]={base_es:.1f} с, Літтл={LAMBDA*base_es:.1f}, "
              f"сер.ВМ={base_mean:.1f}, p99={base_p99}, пам'ять сер.={base_mean*R_VM:.0f} ГіБ")
        for a in ALPHAS:
            es = o + e_tobs + a * (o + W)
            m, p = simulate(tobs, LAMBDA, o, a, rng)
            row = {"policy": "early", "o": o, "alpha": a,
                   "E_s": es, "little": LAMBDA * es,
                   "mean_vms": m, "p99_vms": p,
                   "mem_mean_GiB": m * R_VM, "mem_p99_GiB": p * R_VM,
                   "ratio_mean": base_mean / m if m else None}
            results["configs"].append(row)
            print(f"  рання α={a:.2f}: E[s]={es:.1f} с, сер.ВМ={m:.1f}, p99={p}, "
                  f"пам'ять сер.={m*R_VM:.0f} ГіБ, виграш ×{base_mean/m:.2f}")

    with open(os.path.join(OUT, "vm_pool_sim.json"), "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(f"\nзбережено: {os.path.join(OUT, 'vm_pool_sim.json')}")


if __name__ == "__main__":
    main()

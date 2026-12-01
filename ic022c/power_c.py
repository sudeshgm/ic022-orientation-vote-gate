"""IC022c operating characteristics of the decision rule (ic022c/PREREG.md section 8).
Paired item outcomes d in {+1 (only UGA correct), -1 (only arm* correct), 0}, with P(+1) = (p_d + gain) / 2 and
P(-1) = (p_d - gain) / 2, clustered as in ic022c/split.csv: within a cluster, each item after the first repeats the
first item's outcome with probability rho, otherwise it is drawn independently (marginals unchanged).
SE_hat = cluster-level standard error of M (the limit of the cluster bootstrap SD); interval M +/- 1.96 SE_hat;
C <= 40% assumed.  Run: python ic022c/power_c.py [sims] > ic022c/power_c_results.json"""
import csv
import json
import math
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DELTA = 3.0
Z_POWER = 0.842
PD_ASSUMED = (0.06, 0.09, 0.12, 0.15, 0.18)
TRUE_GAINS = (0.0, 1.0, 2.0, 3.0, 4.0)
RHOS = (0.0, 0.5)


def classify(M, lo, hi, se, delta=DELTA):
    if lo > 0 and M >= delta - Z_POWER * se:
        return "go"
    if hi < delta:
        return "kill"
    return "noise"


def cluster_sizes(split_path=os.path.join(HERE, "split.csv"), sources=None):
    rows = [r for r in csv.DictReader(open(split_path)) if sources is None or r["source"] in sources]
    return sorted(Counter(r["cluster"] for r in rows).values())


def simulate(true_delta, p_d, sizes, rho, sims=20000, seed=0, delta=DELTA):
    if p_d < true_delta / 100:
        return None
    rng = np.random.default_rng(seed)
    probs = [(p_d + true_delta / 100) / 2, (p_d - true_delta / 100) / 2]
    probs.append(1 - sum(probs))
    vals = np.array([1.0, -1.0, 0.0])
    sizes = np.asarray(sizes)
    n, k = int(sizes.sum()), len(sizes)
    cid = np.repeat(np.arange(k), sizes)
    first = np.r_[0, np.cumsum(sizes)[:-1]]
    is_first = np.zeros(n, dtype=bool)
    is_first[first] = True
    out = {"go": 0, "kill": 0, "noise": 0}
    for _ in range(sims):
        d = vals[rng.choice(3, size=n, p=probs)]
        copy = (~is_first) & (rng.random(n) < rho)
        d = np.where(copy, d[first][cid], d)
        S = np.bincount(cid, weights=d, minlength=k)
        M = d.mean()
        se = 100 * math.sqrt(k / (k - 1) * ((S - sizes * M) ** 2).sum()) / n
        M *= 100
        out[classify(M, M - 1.96 * se, M + 1.96 * se, se, delta)] += 1
    return {x: v / sims for x, v in out.items()}


def report(sizes, sims=20000):
    n = int(sum(sizes))
    return {"n_items": n, "n_clusters": len(sizes), "delta": DELTA, "sims": sims,
            "rule": "GO iff C <= 40 and lo > 0 and M >= 3.0 - 0.842*SE_hat; "
                    "KILL iff not GO and (C > 40 or hi < 3.0); else INCONCLUSIVE",
            "oc": {f"rho={rho}": {f"{p:.2f}": {f"{d:+.1f}": simulate(d, p, sizes, rho, sims) for d in TRUE_GAINS
                                               if p >= d / 100} for p in PD_ASSUMED} for rho in RHOS}}


if __name__ == "__main__":
    sims = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    designs = {"pooled": cluster_sizes(), "V_only": cluster_sizes(sources=("V",)),
               "S_only": cluster_sizes(sources=("S",))}
    print(json.dumps({k: report(v, sims=sims) for k, v in designs.items()}, indent=1, sort_keys=True))

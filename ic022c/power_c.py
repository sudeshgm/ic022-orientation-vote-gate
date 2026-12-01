"""IC022c operating characteristics of the section 10 rule (draft): paired item outcomes with clusters
(3DSRBench-synthetic common/uncommon views of one question form a cluster of 2; ViewSpatial items are singletons).
SE_hat is the cluster-level standard error (the limit of the cluster bootstrap SD); interval M +/- 1.96 SE_hat.
Run: python ic022c/power_c.py"""
import json
import math
import sys

import numpy as np

DELTA = 3.0
Z_POWER = 0.842
PD_ASSUMED = (0.06, 0.09, 0.12, 0.15, 0.18)
TRUE_GAINS = (0.0, 1.0, 2.0, 3.0, 4.0)


def classify(M, lo, hi, se, delta=DELTA):
    if lo > 0 and M >= delta - Z_POWER * se:
        return "go"
    if hi < delta:
        return "kill"
    return "noise"


def simulate(true_delta, p_d, n_single, n_pairs, rho, sims=20000, seed=0, delta=DELTA):
    rng = np.random.default_rng(seed)
    b, c = (p_d + true_delta / 100) / 2, (p_d - true_delta / 100) / 2
    if c < 0:
        return None
    probs = [b, c, 1 - b - c]
    vals = np.array([1.0, -1.0, 0.0])
    n = n_single + 2 * n_pairs
    k = n_single + n_pairs
    out = {"go": 0, "kill": 0, "noise": 0}
    for _ in range(sims):
        s = vals[rng.choice(3, size=n_single, p=probs)]
        a1 = vals[rng.choice(3, size=n_pairs, p=probs)]
        a2 = np.where(rng.random(n_pairs) < rho, a1, vals[rng.choice(3, size=n_pairs, p=probs)])
        S = np.concatenate([s, a1 + a2])
        m = np.concatenate([np.ones(n_single), 2 * np.ones(n_pairs)])
        M = S.sum() / n
        se = 100 * math.sqrt(k / (k - 1) * ((S - m * M) ** 2).sum()) / n
        M *= 100
        out[classify(M, M - 1.96 * se, M + 1.96 * se, se, delta)] += 1
    return {x: v / sims for x, v in out.items()}


def report(n_single, n_pairs, rhos=(0.0, 0.5), sims=20000):
    res = {"n_items": n_single + 2 * n_pairs, "n_single": n_single, "n_pairs": n_pairs, "delta": DELTA, "sims": sims,
           "rule": "GO iff C <= 40 and lo > 0 and M >= 3.0 - 0.842*SE_hat; KILL iff not GO and (C > 40 or hi < 3.0)",
           "oc": {}}
    for rho in rhos:
        res["oc"][f"rho={rho}"] = {f"{p:.2f}": {f"{d:+.1f}": simulate(d, p, n_single, n_pairs, rho, sims)
                                              for d in TRUE_GAINS if p >= d / 100} for p in PD_ASSUMED}
    return res


if __name__ == "__main__":
    designs = {"pooled": (620, 189), "viewspatial_only": (620, 0), "synthetic_only": (0, 189)}
    sims = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    print(json.dumps({k: report(*v, sims=sims) for k, v in designs.items()}, indent=1))

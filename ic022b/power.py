"""Operating characteristics of the IC022b decision rule (PREREG_DRAFT.md sections 8 and 10).

Rule (C <= 40% assumed here): with M the paired accuracy difference accuracy(UGA) - accuracy(arm*) in points,
[lo, hi] its percentile 95% bootstrap interval and SE_hat the SD of the 10,000 bootstrap draws of M,
    GO    iff lo > 0 and M >= delta - z_{0.80} * SE_hat         (delta = 5.0, z_{0.80} = 0.842)
    KILL  iff not GO and hi < delta
    INCONCLUSIVE (noise) otherwise.
Derivation: M is approximately normal with mean Delta (true gain) and SD SE. Requiring M >= delta - z_{0.80} SE
gives P(M >= bar | Delta = delta) = 0.80 whatever the discordance; lo > 0 keeps P(GO | Delta = 0) <= 2.5%.
SE depends on the unknown discordance p_d (share of items on which exactly one of UGA and arm* is correct):
Var(M) = (p_d - Delta^2) / n (x 100^2). The rule uses the measured SE_hat, so no p_d enters the decision; the
assumed p_d values below only form a sensitivity table.

    python ic022b/power.py            # tables
    python ic022b/power.py --json
"""
import argparse
import json
import math
import os
import sys
from statistics import NormalDist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ic022b import constants as C  # noqa: E402

N_TEST = 545
Z = NormalDist()
TRUE_GAINS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)


def se_points(p_d, delta_pts, n=N_TEST):
    d = delta_pts / 100.0
    return 100.0 * math.sqrt(max(p_d - d * d, 1e-12) / n)


def classify(M, lo, hi, se_hat, delta=C.DELTA):
    if lo > 0 and M >= delta - C.Z_POWER * se_hat:
        return "go"
    if hi < delta:
        return "kill"
    return "noise"


def analytic_oc(true_delta, p_d, delta=C.DELTA, n=N_TEST, alpha=C.ALPHA_TWO_SIDED):
    """Normal approximation with SE_hat = SE (C <= 40% assumed)."""
    za = Z.inv_cdf(1 - alpha / 2)
    se = se_points(p_d, true_delta, n)
    go_cut = max(za * se, delta - C.Z_POWER * se)
    p_go = 1 - Z.cdf((go_cut - true_delta) / se)
    p_kill = Z.cdf((min(delta - za * se, go_cut) - true_delta) / se)
    return {"go": p_go, "kill": p_kill, "noise": max(0.0, 1 - p_go - p_kill)}


def simulate_oc(true_delta, p_d, delta=C.DELTA, n=N_TEST, sims=20000, seed=0, boot=0, alpha=C.ALPHA_TWO_SIDED):
    """Monte Carlo over paired outcomes. boot=0: SE_hat = SD of the item differences / sqrt(n) (the limit of the
    bootstrap SD) and interval M +/- z SE_hat; boot>0: percentile bootstrap and SD of that many draws."""
    import numpy as np
    rng = np.random.default_rng(seed)
    b, c = (p_d + true_delta / 100) / 2, (p_d - true_delta / 100) / 2
    if c < 0:
        raise ValueError("p_d < Delta")
    za = Z.inv_cdf(1 - alpha / 2)
    out = {"go": 0, "kill": 0, "noise": 0}
    for _ in range(sims):
        u = rng.choice(3, size=n, p=[b, c, 1 - b - c])
        d = np.where(u == 0, 1.0, np.where(u == 1, -1.0, 0.0))
        M = 100 * d.mean()
        if boot:
            draws = 100 * d[rng.integers(0, n, size=(boot, n))].mean(axis=1)
            lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            se = float(draws.std())
        else:
            se = 100 * float(d.std()) / math.sqrt(n)
            lo, hi = M - za * se, M + za * se
        out[classify(M, lo, hi, se, delta)] += 1
    return {k: float(v) / sims for k, v in out.items()}


def report(sims=20000):
    oc = {f"{p:.2f}": {f"{d:+.1f}": simulate_oc(d, p, sims=sims, seed=0) for d in TRUE_GAINS if p >= d / 100}
          for p in C.PD_ASSUMED}
    bars = {f"{p:.2f}": round(C.DELTA - C.Z_POWER * se_points(p, C.DELTA), 2) for p in C.PD_ASSUMED}
    return {"rule": "GO iff lo > 0 and M >= 5.0 - 0.842*SE_hat; KILL iff not GO and hi < 5.0", "n": N_TEST,
            "operating_characteristics_mc_by_assumed_discordance": oc,
            "go_bar_on_M_at_assumed_discordance": bars, "sims": sims}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--sims", type=int, default=20000)
    a = ap.parse_args()
    r = report(a.sims)
    if a.json:
        print(json.dumps(r, indent=2))
        return
    print(r["rule"], "n =", r["n"])
    print("P(GO)/P(KILL)/P(noise) by true gain; rows: assumed discordance")
    for p, row in r["operating_characteristics_mc_by_assumed_discordance"].items():
        print(p, "  ".join(f"{d}: {v['go']:.3f}/{v['kill']:.3f}/{v['noise']:.3f}" for d, v in row.items()))
    print("GO bar on M (5.0 - 0.842*SE) at assumed discordance:", r["go_bar_on_M_at_assumed_discordance"])


if __name__ == "__main__":
    main()

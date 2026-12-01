"""Power calculation and operating characteristics of the IC022b decision rule (PREREG_DRAFT.md section 8).

Inputs fixed before any IC022b number exists: n test items, minimum meaningful gain delta (points), two-sided
alpha, target power, planning discordance p_d (share of items on which exactly one of UGA and arm* is correct).
No IC022 result enters: delta is the meaningful gain fixed before IC022 was run, and p_d is a stated planning
value whose influence is shown by the sensitivity table.

Paired difference of accuracies M (points). With b, c the shares of items where only UGA / only arm* is
correct: Delta = b - c, p_d = b + c, Var(M) = (p_d - Delta^2) / n (x 100^2).
GO needs the lower end of the 95% interval above L0. Setting P(GO | Delta = delta) = power at the planning SE:
    L0 = delta - (z_{1-alpha/2} + z_{power}) * SE_plan,   SE_plan = 100 * sqrt((p_d - (delta/100)^2) / n).
KILL needs the upper end of the 95% interval below delta (the data exclude the meaningful gain), or C > 40%.

    python ic022b/power.py            # prints the derivation, L0 and the tables
    python ic022b/power.py --json     # machine-readable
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


def se_points(p_d, delta_pts, n):
    d = delta_pts / 100.0
    return 100.0 * math.sqrt(max(p_d - d * d, 1e-12) / n)


def lower_bar(delta=C.DELTA, p_d=C.PD_PLAN, n=N_TEST, alpha=C.ALPHA_TWO_SIDED, power=C.POWER):
    za, zb = Z.inv_cdf(1 - alpha / 2), Z.inv_cdf(power)
    se = se_points(p_d, delta, n)
    return {"delta": delta, "p_d": p_d, "n": n, "alpha_two_sided": alpha, "power": power, "z_alpha": za,
            "z_power": zb, "se_plan": se, "L0_exact": delta - (za + zb) * se,
            "L0": round(delta - (za + zb) * se, 2)}


def analytic_oc(true_delta, p_d, L0, delta=C.DELTA, n=N_TEST, alpha=C.ALPHA_TWO_SIDED):
    """Normal approximation of P(GO), P(KILL), P(INCONCLUSIVE noise) (C <= 40% assumed)."""
    za = Z.inv_cdf(1 - alpha / 2)
    se = se_points(p_d, true_delta, n)
    p_go = 1 - Z.cdf((L0 + za * se - true_delta) / se)
    p_kill = Z.cdf((delta - za * se - true_delta) / se)
    p_go, p_kill = max(0.0, p_go), max(0.0, min(1.0 - p_go, p_kill))
    return {"go": p_go, "kill": p_kill, "noise": max(0.0, 1 - p_go - p_kill)}


def simulate_oc(true_delta, p_d, L0, delta=C.DELTA, n=N_TEST, sims=20000, seed=0, boot=0, alpha=C.ALPHA_TWO_SIDED):
    """Monte Carlo over paired outcomes. boot=0: interval M +/- z*SE_hat; boot>0: percentile bootstrap with
    that many draws (the analysis setting is 10,000)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    b, c = (p_d + true_delta / 100) / 2, (p_d - true_delta / 100) / 2
    if c < 0:
        raise ValueError("p_d < Delta")
    za = Z.inv_cdf(1 - alpha / 2)
    go = kill = 0
    for _ in range(sims):
        u = rng.choice(3, size=n, p=[b, c, 1 - b - c])  # 0: only UGA correct, 1: only arm* correct, 2: tie
        d = np.where(u == 0, 1.0, np.where(u == 1, -1.0, 0.0))
        if boot:
            idx = rng.integers(0, n, size=(boot, n))
            lo, hi = np.percentile(100 * d[idx].mean(axis=1), [100 * alpha / 2, 100 * (1 - alpha / 2)])
        else:
            m = 100 * d.mean()
            se = 100 * d.std() / math.sqrt(n)
            lo, hi = m - za * se, m + za * se
        go += lo > L0
        kill += (lo <= L0) and (hi < delta)
    return {"go": float(go) / sims, "kill": float(kill) / sims, "noise": 1 - float(go + kill) / sims}


def report(sims=20000):
    base = lower_bar()
    L0 = base["L0"]
    deltas = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    pds = (0.06, 0.09, 0.12, 0.15, 0.18)
    oc = {f"{p:.2f}": {f"{d:+.1f}": simulate_oc(d, p, L0, sims=sims, seed=0) for d in deltas if p >= d / 100}
          for p in pds}
    l0_sens = {f"{p:.2f}": lower_bar(p_d=p)["L0"] for p in pds}
    l0_delta = {f"{d:.1f}": lower_bar(delta=d)["L0"] for d in (3.0, 4.0, 5.0)}
    mde = {f"{p:.2f}": round((Z.inv_cdf(1 - C.ALPHA_TWO_SIDED / 2) + Z.inv_cdf(C.POWER)) * se_points(p, 4.0, N_TEST), 2)
           for p in pds}
    return {"plan": base, "operating_characteristics_mc": oc, "L0_if_planning_p_d_were": l0_sens,
            "L0_if_delta_were": l0_delta, "mde_lower_gt_0_80pct": mde, "sims": sims}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--sims", type=int, default=20000)
    a = ap.parse_args()
    r = report(a.sims)
    if a.json:
        print(json.dumps(r, indent=2))
        return
    p = r["plan"]
    print(f"n={p['n']} delta={p['delta']} p_d={p['p_d']} alpha={p['alpha_two_sided']} power={p['power']}")
    print(f"SE_plan={p['se_plan']:.3f} pts; L0 = {p['delta']} - ({p['z_alpha']:.3f}+{p['z_power']:.3f})*{p['se_plan']:.3f}"
          f" = {p['L0_exact']:.3f} -> {p['L0']}")
    print("P(GO)/P(KILL)/P(noise) by true gain (rows: p_d):")
    for pd_, row in r["operating_characteristics_mc"].items():
        print(pd_, "  ".join(f"{d}: {v['go']:.3f}/{v['kill']:.3f}/{v['noise']:.3f}" for d, v in row.items()))
    print("L0 if planning p_d were:", r["L0_if_planning_p_d_were"])
    print("L0 if delta were:", r["L0_if_delta_were"])
    print("MDE for 'lower end > 0' at 80% power:", r["mde_lower_gt_0_80pct"])


if __name__ == "__main__":
    main()

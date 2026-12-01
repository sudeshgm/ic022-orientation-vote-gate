"""Dev-only tuning (PREREG.md section 7): swaps (facing and viewpoint_towards_object only), B6 swaps, s*, tau,
B0 classes."""
from collections import Counter

from ic022.stats import accuracy, call_rate

from . import arms_b as A
from . import constants as C
from . import rules as R
from .questions import CATEGORIES, FACING


def _cat(cache, ids, cat):
    return [i for i in ids if cache[i]["category"] == cat]


def choose_swap(cache, items, gold, dev, fn):
    """Per category in SWAP_CATEGORIES: swap by dev accuracy of fn(rec, swap, b1), ties to no swap.
    parallel and same_direction: False by construction (no dev number is computed for them)."""
    out, table = {}, {}
    for cat in CATEGORIES:
        if cat not in C.SWAP_CATEGORIES:
            out[cat] = False
            continue
        ids = _cat(cache, dev, cat)
        acc = {sw: accuracy({i: fn(cache[i], sw, A.b1(cache[i], items[i])) for i in ids}, gold, ids)
               for sw in (False, True)}
        out[cat] = bool(acc[True] > acc[False])
        table[cat] = {"no_swap": acc[False], "swap": acc[True]}
    return out, table


def choose_s_star(cache, items, gold, dev, swap):
    curve = {}
    for s in C.S_GRID:
        pred = {i: A.b5b(cache[i], swap[cache[i]["category"]], A.b1(cache[i], items[i]), s) for i in dev}
        curve[s] = accuracy(pred, gold, dev)
    return max(C.S_GRID, key=lambda s: (curve[s], -s)), curve


def choose_tau(cache, items, gold, dev, swap):
    curve = {}
    for t in C.TAU_GRID:
        pred, calls = {}, {}
        for i in dev:
            pred[i], calls[i], _ = R.uga_predict(cache[i], swap[cache[i]["category"]], t, A.b1(cache[i], items[i]))
        curve[t] = {"accuracy": accuracy(pred, gold, dev), "call_rate": call_rate(calls, dev)}
    ok = [t for t in C.TAU_GRID if curve[t]["call_rate"] <= C.CALL_RATE_CAP]
    return (max(ok, key=lambda t: (curve[t]["accuracy"], -t)) if ok else -1.0), curve


def choose_b0(cache, items, gold, dev):
    out = {}
    for cat in CATEGORIES:
        ids = _cat(cache, dev, cat)
        if cat == FACING:
            cnt = Counter("AB"[items[i]["options"].index(gold[i])] for i in ids)
            out[cat] = max("AB", key=lambda k: (cnt.get(k, 0), -"AB".index(k)))
        else:
            opts = C.OPTIONS[cat]
            cnt = Counter(gold[i] for i in ids)
            out[cat] = max(opts, key=lambda o: (cnt.get(o, 0), -opts.index(o)))
    return out


def tune(cache, items, gold, dev, prompts):
    swap, swap_table = choose_swap(cache, items, gold, dev, A.b3)
    b6_swap, b6_table = choose_swap(cache, items, gold, dev, lambda r, sw, a1: A.b6(r, sw, a1, prompts))
    s_star, s_curve = choose_s_star(cache, items, gold, dev, swap)
    tau, tau_curve = choose_tau(cache, items, gold, dev, swap)
    b0 = choose_b0(cache, items, gold, dev)
    choices = {"swap": swap, "b6_swap": b6_swap, "s_star": s_star, "tau": tau, "b0": b0}
    curves = {"swap_dev_accuracy_B3": swap_table, "b6_swap_dev_accuracy": b6_table,
              "s_star_dev_accuracy_B5b": {str(k): v for k, v in s_curve.items()},
              "tau_dev": {str(k): v for k, v in tau_curve.items()}}
    return choices, curves

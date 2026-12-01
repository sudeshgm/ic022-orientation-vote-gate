"""Dev-only tuning (section 7): sign swaps, B6 swap, s*, tau, B0 majority classes."""
from collections import Counter

from . import constants as C
from . import arms as A
from .stats import accuracy, call_rate
from .uga import uga_predict


def _cat_ids(cache, ids, cat):
    return [i for i in ids if cache[i]["category"] == cat]


def choose_swap(cache, items, gold, dev, fn):
    """Per category: swap chosen by dev accuracy of fn(rec, item, swap, b1); ties to no swap."""
    out, table = {}, {}
    for cat in C.CATEGORIES:
        ids = _cat_ids(cache, dev, cat)
        acc = {}
        for sw in (False, True):
            pred = {i: fn(cache[i], items[i], sw, A.b1(cache[i], items[i])) for i in ids}
            acc[sw] = accuracy(pred, gold, ids)
        out[cat] = bool(acc[True] > acc[False])
        table[cat] = {"no_swap": acc[False], "swap": acc[True]}
    return out, table


def choose_s_star(cache, items, gold, dev, swap):
    curve = {}
    for s in C.S_GRID:
        pred = {i: A.b5b(cache[i], items[i], swap[cache[i]["category"]], A.b1(cache[i], items[i]), s) for i in dev}
        curve[s] = accuracy(pred, gold, dev)
    best = max(C.S_GRID, key=lambda s: (curve[s], -s))
    return best, curve


def choose_tau(cache, items, gold, dev, swap):
    curve = {}
    for t in C.TAU_GRID:
        pred, calls = {}, {}
        for i in dev:
            a, c, _ = uga_predict(cache[i], swap[cache[i]["category"]], t, A.b1(cache[i], items[i]))
            pred[i], calls[i] = a, c
        curve[t] = {"accuracy": accuracy(pred, gold, dev), "call_rate": call_rate(calls, dev)}
    ok = [t for t in C.TAU_GRID if curve[t]["call_rate"] <= C.CALL_RATE_CAP]
    best = max(ok, key=lambda t: (curve[t]["accuracy"], -t)) if ok else -1.0
    return best, curve


def choose_b0(cache, items, gold, dev):
    out = {}
    for cat in C.CATEGORIES:
        cnt = Counter(gold[i] for i in _cat_ids(cache, dev, cat))
        opts = C.OPTIONS[cat]
        out[cat] = max(opts, key=lambda o: (cnt.get(o, 0), -opts.index(o)))
    return out


def tune(cache, items, gold, dev, prompts):
    swap, swap_table = choose_swap(cache, items, gold, dev, A.b3)
    b6_swap, b6_table = choose_swap(cache, items, gold, dev,
                                    lambda r, it, sw, a1: A.b6(r, it, sw, a1, prompts))
    s_star, s_curve = choose_s_star(cache, items, gold, dev, swap)
    tau, tau_curve = choose_tau(cache, items, gold, dev, swap)
    b0 = choose_b0(cache, items, gold, dev)
    choices = {"swap": swap, "b6_swap": b6_swap, "s_star": s_star, "tau": tau, "b0": b0}
    curves = {"swap_dev_accuracy_B3": swap_table, "b6_swap_dev_accuracy": b6_table,
              "s_star_dev_accuracy_B5b": {str(k): v for k, v in s_curve.items()},
              "tau_dev": {str(k): v for k, v in tau_curve.items()}}
    return choices, curves

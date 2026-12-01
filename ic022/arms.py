"""All arms of section 6 (B0-B6, UGA) from the perception cache."""
from collections import Counter

import numpy as np

from . import constants as C
from .geometry import rule, xz
from .hypotheses import argmax_hypothesis, front_vectors, single_estimate
from .parsing import parse_b1, parse_b6, parse_sympl
from .uga import uga_predict

FAIL = "__fail__"  # B2a failure / unparseable: a prediction that is never correct


def b1(rec, item):
    return parse_b1((rec.get("b1") or {}).get("reply"), item["options"])


def b3(rec, item, swap, b1_ans):
    if not rec.get("expert_ok"):
        return b1_ans
    f, pr, pt = single_estimate(rec)
    return rule(rec["category"], f, pr, pt, swap)


def b4(rec, item, swap, b1_ans):
    if not rec.get("expert_ok"):
        return b1_ans
    _, f, pr, pt = argmax_hypothesis(rec)
    return rule(rec["category"], f, pr, pt, swap)


def b5a(rec, item, swap, b1_ans):
    if rec["category"] == C.VIEW:
        return b1_ans
    return b4(rec, item, swap, b1_ans)


def det_score(rec):
    s = rec.get("det_score")
    return 0.0 if s is None else float(s)


def b5b(rec, item, swap, b1_ans, s_star):
    if (not rec.get("expert_ok")) or det_score(rec) < s_star:
        return b1_ans
    return b4(rec, item, swap, b1_ans)


def b6_class(rec, prompts):
    votes = parse_b6((rec.get("b6") or {}).get("replies") or [None, None, None], prompts["B6_answer_map"])
    cnt = Counter(v for v in votes if v is not None)
    for cls in C.B6_CLASSES:
        if cnt.get(cls, 0) >= 2:
            return cls, votes, False
    f = xz(front_vectors(rec)[0])
    vecs = prompts["B6_direction_vectors"]
    dots = [float(np.dot(f, np.asarray(vecs[c], dtype=float))) for c in C.B6_CLASSES]
    best = max(range(4), key=lambda i: (dots[i], -i))
    return C.B6_CLASSES[best], votes, True


def b6(rec, item, swap, b1_ans, prompts):
    if not rec.get("expert_ok"):
        return b1_ans
    cls, _, _ = b6_class(rec, prompts)
    f = np.asarray(prompts["B6_direction_vectors"][cls], dtype=float)
    _, pr, pt = single_estimate(rec)
    return rule(rec["category"], f, pr, pt, swap)


def b2_raw(rec):
    b2 = rec.get("b2")
    return None if b2 is None else b2.get("raw")


def b2a(rec, item):
    p = parse_sympl(b2_raw(rec), rec["category"])
    return FAIL if p is None else p


def b2b(rec, item, b1_ans):
    p = parse_sympl(b2_raw(rec), rec["category"])
    return b1_ans if p is None else p


def b2_parseable(rec):
    return parse_sympl(b2_raw(rec), rec["category"]) is not None


def all_predictions(cache, items, ids, choices, prompts):
    """Per-arm predictions and UGA call flags for ids. choices: dict with swap, b6_swap, s_star, tau, b0."""
    preds = {a: {} for a in C.ALL_ARMS}
    calls, infos = {}, {}
    for i in ids:
        rec, item = cache[i], items[i]
        cat = rec["category"]
        sw, sw6 = choices["swap"][cat], choices["b6_swap"][cat]
        a1 = b1(rec, item)
        preds["B0"][i] = choices["b0"][cat]
        preds["B1"][i] = a1
        preds["B2a"][i] = b2a(rec, item) if rec.get("b2") is not None else None
        preds["B2b"][i] = b2b(rec, item, a1) if rec.get("b2") is not None else None
        preds["B3"][i] = b3(rec, item, sw, a1)
        preds["B4"][i] = b4(rec, item, sw, a1)
        preds["B5a"][i] = b5a(rec, item, sw, a1)
        preds["B5b"][i] = b5b(rec, item, sw, a1, choices["s_star"])
        preds["B6"][i] = b6(rec, item, sw6, a1, prompts)
        ans, called, info = uga_predict(rec, sw, choices["tau"], a1)
        preds["UGA"][i] = ans
        calls[i] = called
        infos[i] = info
    return preds, calls, infos

"""All arms of PREREG.md section 6 (B0-B6, UGA) from the IC022b perception cache."""
from collections import Counter

import numpy as np

from ic022.parsing import parse_b1, parse_b6

from . import constants as C
from . import rules as R
from .questions import FACING, PARALLEL, SAME

ALL_ARMS = ("B0",) + C.BINDING_ARMS + ("UGA",)
B6_CLASSES = ("toward", "away", "left", "right")


def b1(rec, item):
    return parse_b1((rec.get("b1") or {}).get("reply"), item["options"])


def b3(rec, swap, a1, same_deg=C.SAME_DIR_DEG):
    if not rec.get("expert_ok"):
        return a1
    return R.apply(rec, R.single_estimate(rec), swap, same_deg)


def b4(rec, swap, a1, same_deg=C.SAME_DIR_DEG):
    if not rec.get("expert_ok"):
        return a1
    return R.apply(rec, R.argmax_hypothesis(rec), swap, same_deg)


def b5a(rec, swap, a1, same_deg=C.SAME_DIR_DEG):
    if rec["category"] in C.B5A_TO_VLM:
        return a1
    return b4(rec, swap, a1, same_deg)


def det_score(rec):
    s = rec.get("det_score")
    return 0.0 if s is None else float(s)


def b5b(rec, swap, a1, s_star, same_deg=C.SAME_DIR_DEG):
    if (not rec.get("expert_ok")) or det_score(rec) < s_star:
        return a1
    return b4(rec, swap, a1, same_deg)


def b6_class(rec, who, prompts):
    """(class, votes, fallback) for one oriented object (addendum A1.5)."""
    votes = parse_b6(((rec.get("b6") or {}).get(who)) or [None, None, None], prompts["B6_answer_map"])
    cnt = Counter(v for v in votes if v is not None)
    for cls in B6_CLASSES:
        if cnt.get(cls, 0) >= 2:
            return cls, votes, False
    f = R.xz(R.fronts(rec, who)[0])
    vecs = prompts["B6_direction_vectors"]
    dots = [float(np.dot(f, np.asarray(vecs[c], dtype=float))) for c in B6_CLASSES]
    best = max(range(4), key=lambda i: (dots[i], -i))
    return B6_CLASSES[best], votes, True


def b6(rec, swap, a1, prompts, same_deg=C.SAME_DIR_DEG):
    if not rec.get("expert_ok"):
        return a1
    h = R.single_estimate(rec)
    vecs = prompts["B6_direction_vectors"]
    h["f_ref"] = np.asarray(vecs[b6_class(rec, "ref", prompts)[0]], dtype=float)
    if rec["category"] in (PARALLEL, SAME):
        h["f_t1"] = np.asarray(vecs[b6_class(rec, "t1", prompts)[0]], dtype=float)
    return R.apply(rec, h, swap, same_deg)


def b0(rec, item, b0_choice):
    """Facing: majority option position (A/B) from dev; others: majority option text (addendum A1.1)."""
    v = b0_choice[rec["category"]]
    if rec["category"] == FACING:
        return item["options"]["AB".index(v)]
    return v


def predict_item(rec, item, choices, prompts, same_deg=C.SAME_DIR_DEG):
    """{arm: answer}, UGA call flag, UGA info."""
    cat = rec["category"]
    sw, sw6 = bool(choices["swap"].get(cat, False)), bool(choices["b6_swap"].get(cat, False))
    a1 = b1(rec, item)
    out = {"B0": b0(rec, item, choices["b0"]), "B1": a1}
    if rec.get("b2") is not None or cat != FACING:
        out["B2a"], out["B2b"] = R.b2_arms(rec, a1)
    else:
        out["B2a"] = out["B2b"] = None  # SymPL output absent (it is recorded for test items only)
    out["B3"] = b3(rec, sw, a1, same_deg)
    out["B4"] = b4(rec, sw, a1, same_deg)
    out["B5a"] = b5a(rec, sw, a1, same_deg)
    out["B5b"] = b5b(rec, sw, a1, choices["s_star"], same_deg)
    out["B6"] = b6(rec, sw6, a1, prompts, same_deg)
    ans, called, info = R.uga_predict(rec, sw, choices["tau"], a1, same_deg)
    out["UGA"] = ans
    return out, called, info


def all_predictions(cache, items, ids, choices, prompts, same_deg=C.SAME_DIR_DEG):
    preds = {a: {} for a in ALL_ARMS}
    calls, infos = {}, {}
    for i in ids:
        p, c, inf = predict_item(cache[i], items[i], choices, prompts, same_deg)
        for a in ALL_ARMS:
            preds[a][i] = p[a]
        calls[i], infos[i] = c, inf
    return preds, calls, infos

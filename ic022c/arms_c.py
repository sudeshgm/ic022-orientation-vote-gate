"""All arms of ic022c/PREREG.md section 6 (B0-B6, UGA) from the IC022c perception cache."""
import numpy as np

from ic022.parsing import parse_b1
from ic022b.arms_b import b6_class

from . import constants as C
from . import rules_c as R

ALL_ARMS = ("B0",) + C.BINDING_ARMS + ("UGA",)


def b1(rec, item):
    return parse_b1((rec.get("b1") or {}).get("reply"), item["options"])


def b3(rec, a1, same_deg=C.SAME_DIR_DEG):
    return R.apply(rec, R.single_estimate(rec), same_deg) if rec.get("expert_ok") else a1


def b4(rec, a1, same_deg=C.SAME_DIR_DEG):
    return R.apply(rec, R.argmax_hypothesis(rec), same_deg) if rec.get("expert_ok") else a1


def b5a(rec, a1, same_deg=C.SAME_DIR_DEG):
    return a1 if rec["category"] in C.B5A_TO_VLM else b4(rec, a1, same_deg)


def det_score(rec):
    s = rec.get("det_score")
    return 0.0 if s is None else float(s)


def b5b(rec, a1, s_star, same_deg=C.SAME_DIR_DEG):
    if (not rec.get("expert_ok")) or det_score(rec) < s_star:
        return a1
    return b4(rec, a1, same_deg)


def b6(rec, a1, prompts, same_deg=C.SAME_DIR_DEG):
    if not rec.get("expert_ok"):
        return a1
    h = R.single_estimate(rec)
    vecs = prompts["B6_direction_vectors"]
    h["f_ref"] = np.asarray(vecs[b6_class(rec, "ref", prompts)[0]], dtype=float)
    if rec["category"] in R.TWO_ORIENTED:
        h["f_t1"] = np.asarray(vecs[b6_class(rec, "t1", prompts)[0]], dtype=float)
    return R.apply(rec, h, same_deg)


def b0(item):
    return item["options"][0]


def predict_item(rec, item, choices, prompts, same_deg=C.SAME_DIR_DEG):
    """{arm: answer}, UGA call flag, UGA info. No sign swap exists in IC022c (fixed_choices.json)."""
    if any(choices["swap"].values()) or any(choices["b6_swap"].values()):
        raise ValueError("IC022c fixes every swap to False")
    a1 = b1(rec, item)
    out = {"B0": b0(item), "B1": a1}
    out["B2a"], out["B2b"] = R.b2_arms(rec, a1)
    out["B3"] = b3(rec, a1, same_deg)
    out["B4"] = b4(rec, a1, same_deg)
    out["B5a"] = b5a(rec, a1, same_deg)
    out["B5b"] = b5b(rec, a1, choices["s_star"], same_deg)
    out["B6"] = b6(rec, a1, prompts, same_deg)
    out["UGA"], called, info = R.uga_predict(rec, choices["tau"], a1, same_deg)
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

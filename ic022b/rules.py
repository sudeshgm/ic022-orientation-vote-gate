"""Geometric rules, hypotheses and the UGA decision layer for the four IC022b categories
(PREREG_DRAFT.md sections 4-6). Frame: section-3 camera frame of IC022 (x right, y up, z toward the viewer);
expert front vectors are converted from SymPL's source frame with (x, y, z) -> (x, -y, -z) (IC022 addendum A1).
All rules use the x-z plane."""
from collections import Counter
from fractions import Fraction
import math

import numpy as np

from . import constants as C
from .questions import FACING, PARALLEL, SAME, VTOWARD


def s_to_t(v):
    v = np.asarray(v, dtype=float).reshape(3)
    return np.array([v[0], -v[1], -v[2]])


def xz(v):
    v = np.asarray(v, dtype=float).reshape(3)
    return np.array([v[0], 0.0, v[2]])


def left_of(f):
    f = np.asarray(f, dtype=float)
    return np.array([f[2], 0.0, -f[0]])


def angle_deg(a, b):
    a, b = xz(a), xz(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 90.0
    c = float(np.dot(a, b) / (na * nb))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def options(rec_or_item):
    cat = rec_or_item["category"]
    return tuple(rec_or_item["options"]) if cat == FACING else C.OPTIONS[cat]


def swap_answer(cat, ans, opts):
    """Swapped answer; parallel and same_direction are never swapped (constants.SWAP_CATEGORIES)."""
    if cat not in C.SWAP_CATEGORIES:
        return ans
    if cat == FACING:
        return opts[1] if ans == opts[0] else opts[0]
    return C.SWAP[cat][ans]


def rule(cat, opts, f_ref, f_t1=None, p_ref=None, p_t1=None, p_t2=None, swap=False, same_deg=C.SAME_DIR_DEG):
    """Answer text for one hypothesis. same_deg: same_direction threshold (45; 90 is a reported sensitivity)."""
    if cat == FACING:
        a1 = angle_deg(f_ref, xz(p_t1) - xz(p_ref))
        a2 = angle_deg(f_ref, xz(p_t2) - xz(p_ref))
        ans = opts[0] if a1 <= a2 else opts[1]
    elif cat == VTOWARD:
        c = xz(p_t1) - xz(p_ref)
        ang = angle_deg(f_ref, c)
        if ang < C.VIEW_FRONT_DEG:
            ans = "front"
        elif ang > 180.0 - C.VIEW_FRONT_DEG:
            ans = "back"
        else:
            ans = "left" if float(np.dot(c, left_of(xz(f_ref)))) > 0 else "right"
    elif cat == PARALLEL:
        th = angle_deg(f_ref, f_t1)
        ans = "parallel" if (th < C.PARALLEL_DEG or th > 180.0 - C.PARALLEL_DEG) else "perpendicular"
    elif cat == SAME:
        ans = "same or similar directions" if angle_deg(f_ref, f_t1) < same_deg else "very different directions"
    else:
        raise ValueError(cat)
    return swap_answer(cat, ans, opts) if swap else ans


def fronts(rec, who):
    return [s_to_t(o["front"]) for o in rec["orient"][who]]


def confs(rec, who):
    return [float(o["confidence"]) for o in rec["orient"][who]]


def _p(rec, who, scale=1.0):
    v = rec["P"].get(who)
    return None if v is None else np.asarray(v, dtype=float) * scale


def hypotheses(rec):
    """List of dicts (k_ref, k_t1, s, f_ref, f_t1, p_ref, p_t1, p_t2). Orientation-major order.
    FACING / VTOWARD: 4 reference orientations x target depth scaled by 0.92 and 1.08 (both targets jointly for
    FACING), K = 8. PARALLEL / SAME: 4 x 4 pairs of reference and target orientations, K = 16."""
    cat = rec["category"]
    fr = fronts(rec, "ref")
    out = []
    if cat in (FACING, VTOWARD):
        for k, f in enumerate(fr):
            for s in C.DEPTH_SCALES:
                out.append({"k_ref": k, "k_t1": None, "s": s, "f_ref": f, "f_t1": None, "p_ref": _p(rec, "ref"),
                            "p_t1": _p(rec, "t1", s), "p_t2": _p(rec, "t2", s) if cat == FACING else None})
    else:
        ft = fronts(rec, "t1")
        for k, f in enumerate(fr):
            for j, g in enumerate(ft):
                out.append({"k_ref": k, "k_t1": j, "s": 1.0, "f_ref": f, "f_t1": g, "p_ref": None, "p_t1": None,
                            "p_t2": None})
    assert len(out) == C.K_HYP[cat]
    return out


def apply(rec, h, swap, same_deg=C.SAME_DIR_DEG):
    return rule(rec["category"], options(rec), h["f_ref"], h["f_t1"], h["p_ref"], h["p_t1"], h["p_t2"], swap,
                same_deg=same_deg)


def single_estimate(rec):
    cat = rec["category"]
    two = cat in (PARALLEL, SAME)
    return {"k_ref": 0, "k_t1": 0 if two else None, "s": 1.0, "f_ref": fronts(rec, "ref")[0],
            "f_t1": fronts(rec, "t1")[0] if two else None, "p_ref": _p(rec, "ref"), "p_t1": _p(rec, "t1"),
            "p_t2": _p(rec, "t2")}


def _argmax(c):
    return max(range(len(c)), key=lambda i: (c[i], -i))


def argmax_hypothesis(rec):
    """B4: highest-confidence orientation per oriented object (ties to the first crop), unscaled positions."""
    h = single_estimate(rec)
    k = _argmax(confs(rec, "ref"))
    h["k_ref"], h["f_ref"] = k, fronts(rec, "ref")[k]
    if rec["category"] in (PARALLEL, SAME):
        j = _argmax(confs(rec, "t1"))
        h["k_t1"], h["f_t1"] = j, fronts(rec, "t1")[j]
    return h


def margin(answers, k):
    c = sorted(Counter(answers).values(), reverse=True)
    return ((c[0] if c else 0) - (c[1] if len(c) > 1 else 0)) / k


def ordered(answers, opts, single):
    cnt = Counter(answers)
    return sorted(cnt, key=lambda a: (-cnt[a], 0 if a == single else 1, list(opts).index(a)))


# UGA attribute queries: (object slot, attribute) in fixed order; attribute 0 = f_x > 0 (facing image right),
# 1 = f_z > 0 (facing the camera).
ATTR_SLOTS = {FACING: (("ref", 0), ("ref", 1)), PARALLEL: (("ref", 0), ("ref", 1), ("t1", 0), ("t1", 1)),
              SAME: (("ref", 0), ("ref", 1), ("t1", 0), ("t1", 1))}
ATTR_KEYS = ("0_facing_image_right", "1_facing_camera")


def attr_value(h, slot):
    who, a = slot
    f = h["f_ref"] if who == "ref" else h["f_t1"]
    return bool(f[0] > 0) if a == 0 else bool(f[2] > 0)


def separation(answers, flags, opts):
    t = [a for a, x in zip(answers, flags) if x]
    f = [a for a, x in zip(answers, flags) if not x]
    if not t or not f:
        return Fraction(0)
    return sum((abs(Fraction(t.count(a), len(t)) - Fraction(f.count(a), len(f))) for a in opts), Fraction(0))


def choose_attribute(H, answers, cat, opts):
    seps = [separation(answers, [attr_value(h, s) for h in H], opts) for s in ATTR_SLOTS[cat]]
    j = max(range(len(seps)), key=lambda i: (seps[i], -i))
    return j, seps


def bank_key(slot):
    who, a = slot
    return f"{who}|{ATTR_KEYS[a]}"


def yes(reply):
    return reply is not None and "yes" in str(reply).lower()


def rule_answers(rec, swap, same_deg=C.SAME_DIR_DEG):
    """(H, answers of the K hypotheses, single-estimate answer)."""
    H = hypotheses(rec)
    return H, [apply(rec, h, swap, same_deg) for h in H], apply(rec, single_estimate(rec), swap, same_deg)


def uga_predict(rec, swap, tau, b1_answer, same_deg=C.SAME_DIR_DEG):
    """(answer, called, info), as IC022 section 6 with the category extensions of PREREG_DRAFT.md section 6."""
    if not rec.get("expert_ok"):
        return b1_answer, True, {"route": "expert_fail"}
    cat, opts = rec["category"], options(rec)
    H, answers, single = rule_answers(rec, swap, same_deg)
    m = margin(answers, C.K_HYP[cat])
    order = ordered(answers, opts, single)
    info = {"margin": m, "pre_query": order[0], "single": single}
    if m > tau:
        info["route"] = "vote"
        return order[0], False, info
    info["route"] = "gate"
    if cat == VTOWARD:
        side = order[0]
        reply = rec["uga_bank"][f"side|{side}"]
        info.update(side=side, reply=reply)
        return (side if (yes(reply) or len(order) < 2) else order[1]), True, info
    j, seps = choose_attribute(H, answers, cat, opts)
    slot = ATTR_SLOTS[cat][j]
    reply = rec["uga_bank"][bank_key(slot)]
    want = yes(reply)
    kept = [a for a, h in zip(answers, H) if attr_value(h, slot) == want]
    info.update(attribute=bank_key(slot), separation=[float(s) for s in seps], reply=reply, n_kept=len(kept))
    if not kept:
        return single, True, info
    return ordered(kept, opts, single)[0], True, info


# B2a / B2b (section 6): released SymPL binds on the facing category only.
B2_FAIL = "FAIL"  # an unparseable SymPL output on a facing item; never equal to an option, so scored wrong


def b2_arms(rec, b1_answer):
    """(B2a, B2b) for one item. Facing: B2a = parsed SymPL answer, or FAIL when unparseable; B2b = parsed SymPL
    answer, or B1's answer when unparseable. Other categories (no SymPL reasoning category): B2a = B2b = B1."""
    from .questions import parse_sympl_answer
    if rec["category"] != C.SYMPL_CATEGORY:
        return b1_answer, b1_answer
    b2 = rec.get("b2") or {}
    parsed = parse_sympl_answer(b2.get("raw"), b2.get("sympl_category"), options(rec))
    return (parsed if parsed is not None else B2_FAIL), (parsed if parsed is not None else b1_answer)

"""Geometric rules, hypotheses and the UGA vote for the seven IC022c categories (ic022c/PREREG.md sections 4-6).
Frame: section-3 camera frame of IC022 (x right, y up, z toward the viewer); expert front vectors are converted
from SymPL's source frame with (x, y, z) -> (x, -y, -z) (IC022 addendum A1). All rules use the x-z plane."""
from collections import Counter
import math

import numpy as np

from ic022 import geometry as G1
from ic022b import rules as RB

from . import constants as C

s_to_t, xz, left_of, angle_deg = RB.s_to_t, RB.xz, RB.left_of, RB.angle_deg
B2_FAIL = RB.B2_FAIL  # unparseable SymPL output on a mapped item: never equal to an option, so scored wrong


def options(rec_or_item):
    cat = rec_or_item["category"]
    return tuple(rec_or_item["options"]) if C.OPTIONS[cat] is None else C.OPTIONS[cat]


def prd_theta(f_x, p_x, p_y):
    """Signed angle (degrees) in the x-z plane from X's front f_x to c = P_Y - P_X, positive toward left(f_x)."""
    f, c = xz(f_x), xz(p_y) - xz(p_x)
    return math.degrees(math.atan2(float(np.dot(c, left_of(f))), float(np.dot(c, f))))


def circ_dist(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def nearest_option(theta, opts):
    """Offered option whose sector centre is nearest theta; ties to the earlier option."""
    d = [circ_dist(theta, C.DIR_DEG[o]) for o in opts]
    return opts[min(range(len(opts)), key=lambda i: (d[i], i))]


def rule(cat, opts, f_ref, f_t1=None, p_ref=None, p_t1=None, p_t2=None, same_deg=C.SAME_DIR_DEG):
    """Answer text for one hypothesis (no sign swap in IC022c, section 7)."""
    if cat in (C.FACING, C.PARALLEL, C.SAME):
        return RB.rule(cat, opts, f_ref, f_t1, p_ref, p_t1, p_t2, swap=False, same_deg=same_deg)
    if cat in (C.FRONT, C.LEFT):
        return G1.rule(cat, f_ref, p_ref, p_t1, swap=False)
    if cat == C.VIEW:
        return G1.rule(cat, f_ref, p_ref, None, swap=False)
    if cat == C.PRD:
        return nearest_option(prd_theta(f_ref, p_ref, p_t1), list(opts))
    raise ValueError(cat)


def fronts(rec, who):
    return [s_to_t(o["front"]) for o in rec["orient"][who]]


def confs(rec, who):
    return [float(o["confidence"]) for o in rec["orient"][who]]


def _p(rec, who, scale=1.0):
    v = (rec.get("P") or {}).get(who)
    return None if v is None else np.asarray(v, dtype=float) * scale


TWO_ORIENTED = (C.PARALLEL, C.SAME)
SCALED_TARGET = (C.FACING, C.FRONT, C.LEFT, C.PRD)


def hypotheses(rec):
    """Orientation-major list of dicts (k_ref, k_t1, s, f_ref, f_t1, p_ref, p_t1, p_t2) (section 5)."""
    cat = rec["category"]
    fr = fronts(rec, "ref")
    out = []
    for k, f in enumerate(fr):
        if cat in SCALED_TARGET:
            for s in C.DEPTH_SCALES:
                out.append({"k_ref": k, "k_t1": None, "s": s, "f_ref": f, "f_t1": None, "p_ref": _p(rec, "ref"),
                            "p_t1": _p(rec, "t1", s), "p_t2": _p(rec, "t2", s) if cat == C.FACING else None})
        elif cat == C.VIEW:
            for _ in range(2):
                out.append({"k_ref": k, "k_t1": None, "s": 1.0, "f_ref": f, "f_t1": None, "p_ref": _p(rec, "ref"),
                            "p_t1": None, "p_t2": None})
        elif cat in TWO_ORIENTED:
            for j, g in enumerate(fronts(rec, "t1")):
                out.append({"k_ref": k, "k_t1": j, "s": 1.0, "f_ref": f, "f_t1": g, "p_ref": None, "p_t1": None,
                            "p_t2": None})
        else:
            raise ValueError(cat)
    assert len(out) == C.K_HYP[cat]
    return out


def apply(rec, h, same_deg=C.SAME_DIR_DEG):
    return rule(rec["category"], options(rec), h["f_ref"], h["f_t1"], h["p_ref"], h["p_t1"], h["p_t2"], same_deg)


def single_estimate(rec):
    two = rec["category"] in TWO_ORIENTED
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
    if rec["category"] in TWO_ORIENTED:
        j = _argmax(confs(rec, "t1"))
        h["k_t1"], h["f_t1"] = j, fronts(rec, "t1")[j]
    return h


def margin(answers, k):
    c = sorted(Counter(answers).values(), reverse=True)
    return ((c[0] if c else 0) - (c[1] if len(c) > 1 else 0)) / k


def ordered(answers, opts, single):
    cnt = Counter(answers)
    return sorted(cnt, key=lambda a: (-cnt[a], 0 if a == single else 1, list(opts).index(a)))


def rule_answers(rec, same_deg=C.SAME_DIR_DEG):
    """(H, answers of the K hypotheses, single-estimate answer)."""
    H = hypotheses(rec)
    return H, [apply(rec, h, same_deg) for h in H], apply(rec, single_estimate(rec), same_deg)


def uga_predict(rec, tau, b1_answer, same_deg=C.SAME_DIR_DEG):
    """(answer, called, info). Expert failure: B1, counted as a call. Otherwise the vote; IC022c fixes tau = -1, so
    m > tau always holds and no query is issued (no query bank is recorded)."""
    if not rec.get("expert_ok"):
        return b1_answer, True, {"route": "expert_fail"}
    cat, opts = rec["category"], options(rec)
    H, answers, single = rule_answers(rec, same_deg)
    m = margin(answers, C.K_HYP[cat])
    order = ordered(answers, opts, single)
    info = {"margin": m, "pre_query": order[0], "single": single, "route": "vote"}
    if not m > tau:
        raise ValueError("IC022c records no UGA query bank; tau must be below every margin (tau = -1)")
    return order[0], False, info


def b2_arms(rec, b1_answer):
    """(B2a, B2b): on the SymPL-mapped categories the parsed SymPL answer, or FAIL (B2a) / B1 (B2b) when
    unparseable; elsewhere B2a = B2b = B1."""
    from ic022b.questions import parse_sympl_answer
    if rec["category"] not in C.SYMPL_MAPPED:
        return b1_answer, b1_answer
    b2 = rec.get("b2") or {}
    parsed = parse_sympl_answer(b2.get("raw"), b2.get("sympl_category"), options(rec))
    return (parsed if parsed is not None else B2_FAIL), (parsed if parsed is not None else b1_answer)

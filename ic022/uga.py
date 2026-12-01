"""Method UGA (section 6): vote, margin gate, one yes/no query replayed from the cache."""
from fractions import Fraction

from . import constants as C
from .geometry import rule
from .hypotheses import hypotheses, single_estimate
from .parsing import yes
from .vote import margin, ordered

ATTR_KEYS = ("0_facing_image_right", "1_facing_camera")


def attributes(f):
    """(f_x > 0 'facing image right', f_z > 0 'facing the camera') in the section-3 frame."""
    return (bool(f[0] > 0), bool(f[2] > 0))


def separation(answers, attrs, j, category):
    """sum_a |P(a | attr true) - P(a | attr false)|; 0 if either side is empty."""
    t = [a for a, x in zip(answers, attrs) if x[j]]
    f = [a for a, x in zip(answers, attrs) if not x[j]]
    if not t or not f:
        return Fraction(0)
    return sum((abs(Fraction(t.count(a), len(t)) - Fraction(f.count(a), len(f))) for a in C.OPTIONS[category]),
               Fraction(0))


def choose_attribute(answers, attrs, category):
    s0 = separation(answers, attrs, 0, category)
    s1 = separation(answers, attrs, 1, category)
    return (1 if s1 > s0 else 0), (s0, s1)


def rule_answers(rec, swap):
    cat = rec["category"]
    H = hypotheses(rec)
    answers = [rule(cat, f, pr, pt, swap) for (_, f, pr, pt) in H]
    f0, pr0, pt0 = single_estimate(rec)
    single = rule(cat, f0, pr0, pt0, swap)
    return H, answers, single


def uga_predict(rec, swap, tau, b1_answer):
    """Returns (answer, called, info). called counts toward the call rate (gated query or expert-failure fallback)."""
    if not rec.get("expert_ok"):
        return b1_answer, True, {"route": "expert_fail"}
    cat = rec["category"]
    H, answers, single = rule_answers(rec, swap)
    m = margin(answers)
    order = ordered(answers, cat, single)
    info = {"margin": m, "pre_query": order[0], "single": single}
    if m > tau:
        info["route"] = "vote"
        return order[0], False, info
    info["route"] = "gate"
    if cat == C.VIEW:
        side = order[0]
        reply = rec["uga_view"][side]
        ans = side if (yes(reply) or len(order) < 2) else order[1]
        info.update(side=side, reply=reply)
        return ans, True, info
    attrs = [attributes(f) for (_, f, _, _) in H]
    j, seps = choose_attribute(answers, attrs, cat)
    reply = rec["uga_attr"][ATTR_KEYS[j]]
    want = yes(reply)
    kept = [a for a, x in zip(answers, attrs) if x[j] == want]
    info.update(attribute=j, separation=[float(s) for s in seps], reply=reply, n_kept=len(kept))
    if not kept:
        return single, True, info
    return ordered(kept, cat, single)[0], True, info

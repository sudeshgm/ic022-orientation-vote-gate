"""Vote over rule outcomes, margin, and ordering (section 6 steps 1-2; A3.3)."""
from collections import Counter

from . import constants as C


def counts(answers):
    return Counter(answers)


def margin(answers, k=C.K_HYP):
    """m = (n1 - n2) / K (n2 = 0 if unanimous). K is the number of hypotheses voted (8)."""
    c = sorted(Counter(answers).values(), reverse=True)
    n1 = c[0] if c else 0
    n2 = c[1] if len(c) > 1 else 0
    return (n1 - n2) / k


def ordered(answers, category, single_answer):
    """Answers sorted by count desc; equal counts: single estimate's answer first, then option order."""
    cnt = Counter(answers)
    opts = C.OPTIONS[category]

    def key(a):
        return (-cnt[a], 0 if a == single_answer else 1, opts.index(a))
    return sorted(cnt, key=key)


def top(answers, category, single_answer):
    return ordered(answers, category, single_answer)[0]

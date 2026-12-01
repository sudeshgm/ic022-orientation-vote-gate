"""IC022c question parsing (label-free: question text, options and category only).
S items use the IC022 / IC022b parsers; V items (ViewSpatial person-perspective relative direction) use the fixed
patterns below."""
import re

from ic022b import questions as QB

from . import constants as C

_IC022_TWO = re.compile(r"If I stand at the (.+?)'s position facing where it is facing, is the (.+?) "
                        r"(?:on the left or right of me|in front of me or behind me)\?")
_IC022_VIEW = re.compile(r"Which side of the (.+?) is facing the camera\?")


def parse_names_s(question, category):
    """(ref, t1, t2) for S categories."""
    if category in (C.FACING, C.PARALLEL, C.SAME):
        return QB.parse_names(question, category)
    if category == C.VIEW:
        m = _IC022_VIEW.search(question or "")
        return (m.group(1), None, None) if m else (None, None, None)
    if category in (C.FRONT, C.LEFT):
        m = _IC022_TWO.search(question or "")
        return (m.group(1), m.group(2), None) if m else (None, None, None)
    raise ValueError(category)


# ---------------------------------------------------------------- V
_VERB = r"(?:located|positioned|situated|placed|standing|sitting|lying)"
_REL = r"(?: (?:relative to|in relation to|with respect to|compared to) (?:him|her|it|them|me|himself|herself))?"
_X1 = r"From the perspective of (?P<x>[^,?]+?), "
_X2 = r"From (?:the|this|a|an|that) (?P<x>[^,?]+?)'s perspective, "
_TAILS = (rf"where (?:is|was) (?P<y>[^?]+?)(?: {_VERB})?{_REL}\?$",
          rf"(?P<y>[^?]+?) (?:is|was) in what position{_REL}\?$",
          rf"in which direction is (?P<y>[^?]+?)(?: {_VERB})?{_REL}\?$",
          rf"at what position is (?P<y>[^?]+?)\?$")
V_PATTERNS = tuple(re.compile("^" + x + t) for x in (_X1, _X2) for t in _TAILS)
_DET = re.compile(r"^(?:the|this|that|a|an)\s+", re.I)
_BESIDE = re.compile(r"\s+(?:beside|next to|near) (?:him|her|it|them)$", re.I)
V_EXCLUDE = (  # (reason, pattern) in order
    ("not_direction", re.compile(r"^Which (?:hand|foot)\b")),
    ("plural_target", re.compile(r"\bwhere are\b|\bthose two\b|\bthese two\b|\bare in which direction\b", re.I)),
    ("counterfactual", re.compile(r"\bshould\b", re.I)),
)


def _clean(s):
    s = _BESIDE.sub("", s.strip())
    return _DET.sub("", s).strip()


def parse_names_v(question):
    """(X, Y) or (None, None)."""
    q = " ".join((question or "").split())
    for p in V_PATTERNS:
        m = p.match(q)
        if m:
            x, y = _clean(m.group("x")), _clean(m.group("y"))
            if x and y and x.lower() != y.lower():
                return x, y
            return None, None
    return None, None


def v_exclusion(question):
    """Exclusion reason for a V question, or None if it is kept (parsed X and Y)."""
    q = " ".join((question or "").split())
    for reason, p in V_EXCLUDE:
        if p.search(q):
            return reason
    x, y = parse_names_v(q)
    return None if x else "unparsed"


_OPT = re.compile(r"(?:^|\n)\s*([A-D])\.\s*([^\n]+)")


def parse_v_choices(choices):
    """Option texts in letter order from ViewSpatial's 'A. front\\nB. ...' string; all must be 8-way directions."""
    got = _OPT.findall(choices or "")
    letters = [g[0] for g in got]
    opts = [g[1].strip().lower() for g in got]
    if letters != list("ABCD")[:len(letters)] or not opts or any(o not in C.DIRECTIONS8 for o in opts):
        return None
    return opts


def names(item):
    """(ref, t1, t2) of an item dict (source, category, question)."""
    if item["category"] == C.PRD:
        x, y = parse_names_v(item["question"])
        return (x, y, None)
    return parse_names_s(item["question"], item["category"])

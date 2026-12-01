"""Question parsing and the SymPL reasoning-category mapping for IC022b (label-free: question text and the
benchmark category only; the answer column is never used)."""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
MAPPING_PATH = os.path.join(HERE, "sympl_mapping.json")

FACING = "multi_object_facing"
PARALLEL = "multi_object_parallel"
SAME = "multi_object_same_direction"
VTOWARD = "multi_object_viewpoint_towards_object"
CATEGORIES = (FACING, PARALLEL, SAME, VTOWARD)  # sorted order

# Object names per category: (reference, target_1, target_2); unused slots are None.
_NAMES = {
    FACING: re.compile(r"Which object is the (.+?) facing towards, the (.+?) or the (.+?)\?\s*$"),
    VTOWARD: re.compile(r"Which side of the (.+?) is facing the (.+?)\?\s*$"),
    PARALLEL: re.compile(r"orientations of the (.+?) and the (.+?), parallel of perpendicular to each other\?\s*$"),
    SAME: re.compile(r"Are the (.+?) and the (.+?) facing same or similar directions, or very different directions\?\s*$"),
}


def parse_names(question, category):
    """(ref, t1, t2). FACING: ref faces t1 or t2. VTOWARD: side of ref facing t1. PARALLEL / SAME: ref and t1."""
    m = _NAMES[category].search(question or "")
    if not m:
        return (None, None, None)
    g = list(m.groups()) + [None] * (3 - len(m.groups()))
    return tuple(g)


def load_mapping(path=MAPPING_PATH):
    with open(path) as f:
        return json.load(f)


def sympl_category(question, benchmark_category, mapping=None):
    """SymPL reasoning category for one question, or None when released SymPL defines no category for it.
    The first rule whose pattern matches the question decides; it must agree with the benchmark category,
    otherwise the question is unmapped (ValueError)."""
    mapping = mapping or load_mapping()
    for r in mapping["rules"]:
        if re.search(r["pattern"], question or ""):
            if r["benchmark_category"] != benchmark_category:
                raise ValueError(f"question matches rule {r['id']} ({r['benchmark_category']}), "
                                 f"item category is {benchmark_category}")
            return r["sympl_category"]
    raise ValueError("no mapping rule matches the question")


def rule_id(question, mapping=None):
    mapping = mapping or load_mapping()
    for r in mapping["rules"]:
        if re.search(r["pattern"], question or ""):
            return r["id"]
    return None


def _norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).split()


def parse_sympl_answer(raw, sympl_cat, options):
    """Option text for a SymPL output, or None if unparseable (mapping file, section answer_parsing)."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower().startswith("fail"):
        return None
    if sympl_cat == "left_right":
        low = s.lower()
        hits = [o for o in options if ("left" in o.lower() and low == "left") or ("right" in o.lower() and low == "right")]
        return hits[0] if len(hits) == 1 else None
    if sympl_cat in ("facing", "front_behind", "closer"):
        w = " ".join(_norm(s))
        hits = []
        for o in options:
            ow = " ".join(_norm(o))
            if ow and (w == ow or f" {ow} " in f" {w} " or f" {w} " in f" {ow} "):
                hits.append(o)
        if len(hits) > 1:  # prefer an exact match
            exact = [o for o in hits if " ".join(_norm(o)) == w]
            hits = exact if len(exact) == 1 else hits
        return hits[0] if len(hits) == 1 else None
    return None

import json
import os

import pytest

from ic022 import arms as A
from ic022 import constants as C
from ic022.parsing import first_word, parse_b1, parse_b6, parse_sympl, yes
from synth import item_of, make_record

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = json.load(open(os.path.join(ROOT, "prompts.json")))
INTO, CAM, RIGHT, LEFTV = (0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0)


def test_b1_parsing():
    opts = list(C.OPTIONS[C.VIEW])
    assert parse_b1("C", opts) == "back"
    assert parse_b1("The answer is D.", opts) == "right"
    assert parse_b1("Answer: B) left", opts) == "left"
    assert parse_b1("nothing", opts) == "front"            # unparseable -> option A
    assert parse_b1(None, opts) == "front"
    assert parse_b1("C", list(C.OPTIONS[C.FRONT])) == "in front of"   # letter outside the options -> A
    assert parse_b1("BACK", opts) == "front"               # not a standalone letter


def test_b6_parsing():
    amap = PROMPTS["B6_answer_map"]
    assert parse_b6(["B", "(C)", "It faces left."], amap) == ["away", "left", "left"]
    assert parse_b6(["x", "", "nothing"], amap) == [None, None, None]
    assert first_word("Right, toward the left") == "right"


def test_yes_no():
    assert yes("Yes") and yes("yes.") and not yes("No") and not yes(None) and not yes("")


@pytest.mark.parametrize("raw,cat,out", [
    ("Left", C.LEFT, "on the left"), ("Right", C.LEFT, "on the right"),
    ("fail : object detection fail", C.LEFT, None), ("fail", C.FRONT, None), (None, C.FRONT, None),
    ("the cat", C.FRONT, None), ("front", C.FRONT, "in front of"), ("Behind", C.FRONT, "behind"),
    ("back", C.FRONT, "behind"), ("back", C.VIEW, "back"), ("behind", C.VIEW, "back"),
    ("left side", C.VIEW, "left"), ("front", C.LEFT, None), ("leftmost", C.LEFT, None),
    ("right then left", C.LEFT, "on the right"),
])
def test_sympl_parsing(raw, cat, out):
    assert parse_sympl(raw, cat) == out


def test_b2a_b2b():
    r = make_record("t", C.LEFT, b2_raw="fail : x", b1_reply="B")
    it = item_of(r)
    assert A.b2a(r, it) == A.FAIL and A.b2b(r, it, "on the right") == "on the right"
    r = make_record("t", C.LEFT, b2_raw="Left")
    assert A.b2a(r, it) == "on the left" and A.b2b(r, it, "x") == "on the left"
    assert A.b2_parseable(r)


def test_b3_b4_b5():
    r = make_record("t", C.LEFT, fronts=[INTO, CAM, CAM, CAM], conf=(0.1, 0.9, 0.2, 0.2), p_tgt=(-2, 0, -5),
                    det_score=0.25)
    it = item_of(r)
    assert A.b3(r, it, False, "B1") == "on the left"        # single: INTO
    assert A.b4(r, it, False, "B1") == "on the right"       # argmax confidence: CAM
    assert A.b4(r, it, True, "B1") == "on the left"
    assert A.b5a(r, it, False, "B1") == "on the right"
    assert A.b5b(r, it, False, "B1", 0.2) == "on the right"
    assert A.b5b(r, it, False, "B1", 0.3) == "B1"           # detection score below s*
    v = make_record("v", C.VIEW, fronts=[CAM] * 4)
    assert A.b5a(v, item_of(v), False, "B1") == "B1"        # viewpoint -> B1
    f = make_record("f", C.FRONT, expert_ok=False)
    for fn in (A.b3, A.b4, A.b5a):
        assert fn(f, item_of(f), False, "B1") == "B1"
    assert A.b5b(f, item_of(f), False, "B1", 0.0) == "B1"
    assert A.b6(f, item_of(f), False, "B1", PROMPTS) == "B1"


def test_b6_majority_split_and_fallback():
    r = make_record("t", C.FRONT, fronts=[RIGHT] * 4, p_tgt=(0, 0, -9), b6=("A", "(A)", "away"))
    cls, votes, fb = A.b6_class(r, PROMPTS)
    assert (cls, fb) == ("toward", False)
    assert A.b6(r, item_of(r), False, "B1", PROMPTS) == "behind"   # facing camera, target further away
    r = make_record("t", C.FRONT, fronts=[RIGHT] * 4, p_tgt=(0, 0, -9), b6=("A", "B", "left"))
    cls, _, fb = A.b6_class(r, PROMPTS)
    assert (cls, fb) == ("right", True)                            # 3-way split -> nearest to expert (RIGHT)
    r = make_record("t", C.FRONT, fronts=[INTO] * 4, p_tgt=(0, 0, -9), b6=("zzz", "?", "none"))
    assert A.b6_class(r, PROMPTS)[0] == "away"                     # unparseable -> nearest
    r = make_record("t", C.FRONT, fronts=[INTO] * 4, p_tgt=(0, 0, -9), b6=("D", "D", "zz"))
    assert A.b6_class(r, PROMPTS)[0] == "right"
    assert A.b6(r, item_of(r), False, "B1", PROMPTS) == "behind"      # f = right, d along -z: d . f = 0
    assert A.b6(r, item_of(r), True, "B1", PROMPTS) == "in front of"  # B6 own swap


def test_b6_nearest_tie_goes_to_first_class():
    r = make_record("t", C.FRONT, fronts=[(1, 0, 1)] * 4, b6=(None, None, None))
    assert A.b6_class(r, PROMPTS)[0] == "toward"


def test_all_predictions_and_b0():
    recs = {"a": make_record("a", C.FRONT, b2_raw="front"), "b": make_record("b", C.VIEW, split="dev")}
    items = {k: item_of(v) for k, v in recs.items()}
    ch = {"swap": {c: False for c in C.CATEGORIES}, "b6_swap": {c: False for c in C.CATEGORIES},
          "s_star": 0.0, "tau": 0.5, "b0": {C.FRONT: "behind", C.LEFT: "on the left", C.VIEW: "back"}}
    preds, calls, infos = A.all_predictions(recs, items, ["a", "b"], ch, PROMPTS)
    assert preds["B0"] == {"a": "behind", "b": "back"}
    assert preds["B2a"]["a"] == "in front of" and preds["B2a"]["b"] is None   # B2 runs on test only
    assert set(preds) == set(C.ALL_ARMS) and set(calls) == {"a", "b"}

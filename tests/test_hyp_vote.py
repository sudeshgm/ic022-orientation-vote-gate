import numpy as np

from ic022 import constants as C
from ic022.hypotheses import argmax_hypothesis, hypotheses, single_estimate
from ic022.vote import margin, ordered, top
from synth import make_record


def test_eight_hypotheses_two_object():
    r = make_record("a", C.FRONT, fronts=[(0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 0, 1)], p_tgt=(1, 0, -10))
    H = hypotheses(r)
    assert len(H) == 8
    assert [k for k, *_ in H] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert np.allclose(H[0][3], [0.92, 0, -9.2]) and np.allclose(H[1][3], [1.08, 0, -10.8])
    assert np.allclose(H[2][1], [1, 0, 0])  # converted back to the section-3 frame


def test_viewpoint_hypotheses_doubled():
    r = make_record("v", C.VIEW, fronts=[(0, 0, 1), (1, 0, 0), (0, 0, -1), (-1, 0, 0)])
    H = hypotheses(r)
    assert len(H) == 8 and [k for k, *_ in H] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert all(h[3] is None for h in H)


def test_single_estimate_is_first_crop_unscaled():
    r = make_record("a", C.LEFT, fronts=[(1, 0, 0), (0, 0, 1), (0, 0, 1), (0, 0, 1)], p_tgt=(2, 0, -6))
    f, pr, pt = single_estimate(r)
    assert np.allclose(f, [1, 0, 0]) and np.allclose(pt, [2, 0, -6]) and np.allclose(pr, [0, 0, -5])


def test_argmax_confidence_ties_to_first():
    r = make_record("a", C.LEFT, conf=(0.2, 0.7, 0.7, 0.1))
    assert argmax_hypothesis(r)[0] == 1
    r = make_record("a", C.LEFT, conf=(0.5, 0.5, 0.5, 0.5))
    assert argmax_hypothesis(r)[0] == 0
    r = make_record("a", C.LEFT, conf=(0.1, 0.2, 0.3, 0.9))
    assert argmax_hypothesis(r)[0] == 3


def test_margin():
    assert margin(["a"] * 8) == 1.0
    assert margin(["a"] * 6 + ["b"] * 2) == 0.5
    assert margin(["a"] * 4 + ["b"] * 4) == 0.0
    assert margin(["a"] * 5 + ["b"] * 2 + ["c"]) == 3 / 8
    assert margin(["a"] * 3 + ["b"] * 3 + ["c"] * 2) == 0.0


def test_ordering_ties():
    ans = ["behind"] * 4 + ["in front of"] * 4
    assert top(ans, C.FRONT, "behind") == "behind"          # single estimate among tied
    assert top(ans, C.FRONT, "in front of") == "in front of"
    v = ["back"] * 3 + ["right"] * 3 + ["front"] * 2
    assert top(v, C.VIEW, "front") == "back"                # single not tied at top -> option order (back before right)
    assert ordered(v, C.VIEW, "front") == ["back", "right", "front"]
    assert ordered(v, C.VIEW, "right") == ["right", "back", "front"]

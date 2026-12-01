from fractions import Fraction

from ic022 import constants as C
from ic022.uga import choose_attribute, separation, uga_predict
from synth import make_record

INTO = (0, 0, -1)
CAM = (0, 0, 1)
RIGHT = (1, 0, 0)
LEFTV = (-1, 0, 0)


def test_expert_failure_takes_b1_and_counts_as_call():
    r = make_record("x", C.FRONT, expert_ok=False)
    ans, called, info = uga_predict(r, False, 0.5, "behind")
    assert ans == "behind" and called and info["route"] == "expert_fail"


def test_unanimous_vote_no_call():
    r = make_record("x", C.FRONT, fronts=[INTO] * 4, p_tgt=(0, 0, -9))
    ans, called, info = uga_predict(r, False, 0.75, "behind")
    assert ans == "in front of" and not called and info["margin"] == 1.0


def test_margin_above_tau_uses_top_without_call():
    # 3 of 4 orientations INTO (6 votes in front), one CAM (2 votes behind): m = 0.5
    r = make_record("x", C.FRONT, fronts=[INTO, INTO, INTO, CAM], p_tgt=(0, 0, -9))
    ans, called, info = uga_predict(r, False, 0.375, "behind")
    assert (ans, called, info["margin"]) == ("in front of", False, 0.5)
    ans, called, info = uga_predict(r, False, 0.5, "behind")   # m <= tau -> gated
    assert called and info["route"] == "gate"


def test_tau_minus_one_tie_break():
    r = make_record("x", C.FRONT, fronts=[CAM, CAM, INTO, INTO], p_tgt=(0, 0, -9))
    ans, called, info = uga_predict(r, False, -1.0, "x")
    assert info["margin"] == 0.0 and not called
    assert ans == "behind"  # single estimate (CAM -> behind) is among the tied answers
    r2 = make_record("x", C.FRONT, fronts=[INTO, CAM, CAM, INTO], p_tgt=(0, 0, -9))
    assert uga_predict(r2, False, -1.0, "x")[0] == "in front of"


def test_viewpoint_gate_yes_and_no():
    # 3 orientations face the camera (front x6), one faces image right (right x2): m = 0.5
    fronts = [CAM, CAM, CAM, RIGHT]
    r = make_record("v", C.VIEW, fronts=fronts, uga_view={"front": "Yes.", "left": "no", "back": "no", "right": "no"})
    ans, called, info = uga_predict(r, False, 0.5, "left")
    assert (ans, called, info["side"]) == ("front", True, "front")
    r = make_record("v", C.VIEW, fronts=fronts, uga_view={"front": "No", "left": "no", "back": "no", "right": "yes"})
    ans, called, info = uga_predict(r, False, 0.5, "left")
    assert ans == "right" and called   # no -> second-voted side


def test_viewpoint_query_side_follows_swap():
    r = make_record("v", C.VIEW, fronts=[RIGHT, RIGHT, RIGHT, CAM],
                    uga_view={"front": "no", "left": "yes", "back": "no", "right": "no"})
    ans, called, info = uga_predict(r, True, 0.5, "front")
    assert info["side"] == "left" and ans == "left"


def test_attribute_choice_and_separation():
    # in_front_of with target in front along -z: INTO -> in front of, CAM -> behind.
    # attribute 1 (f_z > 0) separates perfectly; attribute 0 (f_x > 0) is all false -> 0.
    answers = ["in front of"] * 4 + ["behind"] * 4
    attrs = [(False, False)] * 4 + [(False, True)] * 4
    assert separation(answers, attrs, 0, C.FRONT) == 0
    assert separation(answers, attrs, 1, C.FRONT) == Fraction(2)
    assert choose_attribute(answers, attrs, C.FRONT)[0] == 1


def test_attribute_tie_goes_to_j0():
    answers = ["in front of"] * 4 + ["behind"] * 4
    attrs = [(True, True)] * 4 + [(False, False)] * 4
    assert choose_attribute(answers, attrs, C.FRONT)[0] == 0


def test_gate_keeps_matching_hypotheses_and_revotes():
    r = make_record("x", C.FRONT, fronts=[INTO, INTO, CAM, CAM], p_tgt=(0, 0, -9),
                    uga_attr={"0_facing_image_right": "no", "1_facing_camera": "Yes"})
    ans, called, info = uga_predict(r, False, 0.0, "in front of")
    assert info["attribute"] == 1 and info["n_kept"] == 4 and ans == "behind" and called
    r = make_record("x", C.FRONT, fronts=[INTO, INTO, CAM, CAM], p_tgt=(0, 0, -9),
                    uga_attr={"0_facing_image_right": "no", "1_facing_camera": "no"})
    assert uga_predict(r, False, 0.0, "x")[0] == "in front of"


def test_gate_no_match_uses_single_estimate():
    # no hypothesis has f_x > 0 or f_z > 0, answers split 4/4; both separations are 0 -> j = 0; 'yes' keeps none
    fronts = [INTO, LEFTV, INTO, LEFTV]
    r = make_record("x", C.LEFT, fronts=fronts, p_tgt=(-2, 0, -9),
                    uga_attr={"0_facing_image_right": "yes", "1_facing_camera": "yes"})
    ans, called, info = uga_predict(r, False, 0.75, "x")
    assert info["route"] == "gate" and info["n_kept"] == 0 and info["attribute"] == 0
    assert info["margin"] == 0.0
    assert ans == info["single"] and called


def test_yes_parsing_in_gate():
    r = make_record("x", C.FRONT, fronts=[INTO, INTO, CAM, CAM], p_tgt=(0, 0, -9),
                    uga_attr={"0_facing_image_right": "no", "1_facing_camera": "YES, it is"})
    assert uga_predict(r, False, 0.0, "x")[0] == "behind"

import json
import os

from ic022 import constants as C
from ic022 import arms as A
from ic022 import tuning as T
from synth import item_of, make_record

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = json.load(open(os.path.join(ROOT, "prompts.json")))
INTO, CAM = (0, 0, -1), (0, 0, 1)


def _setup(recs, golds):
    cache = {r["index"]: r for r in recs}
    items = {k: item_of(v) for k, v in cache.items()}
    return cache, items, dict(zip([r["index"] for r in recs], golds)), [r["index"] for r in recs]


def test_swap_chosen_by_b3_and_ties_to_no_swap():
    recs = [make_record(f"f{i}", C.FRONT, split="dev", fronts=[INTO] * 4, p_tgt=(0, 0, -9)) for i in range(4)]
    cache, items, gold, dev = _setup(recs, ["behind"] * 3 + ["in front of"])   # rule says "in front of"
    sw, table = T.choose_swap(cache, items, gold, dev, A.b3)
    assert sw[C.FRONT] is True and table[C.FRONT]["swap"] == 75.0
    cache, items, gold, dev = _setup(recs, ["behind"] * 2 + ["in front of"] * 2)
    sw, _ = T.choose_swap(cache, items, gold, dev, A.b3)
    assert sw[C.FRONT] is False


def test_s_star_ties_to_smaller():
    recs = [make_record(f"l{i}", C.LEFT, split="dev", det_score=s, b1_reply="A", fronts=[INTO] * 4, p_tgt=(2, 0, -5))
            for i, s in enumerate([0.05, 0.15, 0.55])]
    # B4 (rule) says "on the right"; B1 says "on the left"
    cache, items, gold, dev = _setup(recs, ["on the left", "on the right", "on the right"])
    s, curve = T.choose_s_star(cache, items, gold, dev, {c: False for c in C.CATEGORIES})
    assert s == 0.1 and curve[0.1] == 100.0
    cache, items, gold, dev = _setup(recs, ["on the right"] * 3)
    s, _ = T.choose_s_star(cache, items, gold, dev, {c: False for c in C.CATEGORIES})
    assert s == 0.0


def _tau_recs():
    recs = []
    # 4 split items (m = 0): attribute query answers 'facing camera: yes' -> keep CAM hypotheses -> 'behind'
    for i in range(4):
        recs.append(make_record(f"s{i}", C.FRONT, split="dev", fronts=[INTO, INTO, CAM, CAM], p_tgt=(0, 0, -9),
                                uga_attr={"0_facing_image_right": "no", "1_facing_camera": "yes"}))
    # 6 unanimous items
    for i in range(6):
        recs.append(make_record(f"u{i}", C.FRONT, split="dev", fronts=[INTO] * 4, p_tgt=(0, 0, -9)))
    return recs


def test_tau_choice_and_call_rate_counting():
    recs = _tau_recs()
    cache, items, gold, dev = _setup(recs, ["behind"] * 4 + ["in front of"] * 6)
    tau, curve = T.choose_tau(cache, items, gold, dev, {c: False for c in C.CATEGORIES})
    assert curve[-1.0]["call_rate"] == 0.0
    assert curve[0.0]["call_rate"] == 40.0 and curve[0.0]["accuracy"] == 100.0
    assert tau == 0.0                                   # best accuracy at <= 40%, ties to the smaller tau
    # expert failures count as calls: add 2 failed items -> 6/12 = 50% > 40% at tau >= 0
    recs2 = recs + [make_record(f"x{i}", C.FRONT, split="dev", expert_ok=False) for i in range(2)]
    cache, items, gold, dev = _setup(recs2, ["behind"] * 4 + ["in front of"] * 6 + ["in front of"] * 2)
    tau, curve = T.choose_tau(cache, items, gold, dev, {c: False for c in C.CATEGORIES})
    assert abs(curve[-1.0]["call_rate"] - 100 * 2 / 12) < 1e-9
    assert curve[0.0]["call_rate"] == 50.0
    assert tau == -1.0


def test_tau_none_meets_cap_gives_minus_one():
    recs = [make_record(f"x{i}", C.FRONT, split="dev", expert_ok=False) for i in range(3)]
    cache, items, gold, dev = _setup(recs, ["in front of"] * 3)
    tau, curve = T.choose_tau(cache, items, gold, dev, {c: False for c in C.CATEGORIES})
    assert tau == -1.0 and curve[-1.0]["call_rate"] == 100.0


def test_b0_majority_ties_to_option_order():
    recs = [make_record("a", C.VIEW, split="dev"), make_record("b", C.VIEW, split="dev"),
            make_record("c", C.FRONT, split="dev")]
    cache, items, gold, dev = _setup(recs, ["back", "left", "behind"])
    b0 = T.choose_b0(cache, items, gold, dev)
    assert b0[C.VIEW] == "left" and b0[C.FRONT] == "behind" and b0[C.LEFT] == "on the left"


def test_tune_returns_all_choices():
    recs = _tau_recs()
    cache, items, gold, dev = _setup(recs, ["behind"] * 4 + ["in front of"] * 6)
    choices, curves = T.tune(cache, items, gold, dev, PROMPTS)
    assert set(choices) == {"swap", "b6_swap", "s_star", "tau", "b0"}
    assert set(curves) == {"swap_dev_accuracy_B3", "b6_swap_dev_accuracy", "s_star_dev_accuracy_B5b", "tau_dev"}

"""End-to-end tuning and scoring on a synthetic 525-item cache (no real perception)."""
import json
import os

import pytest

from ic022 import constants as C
from ic022.analysis import results_markdown, score_core
from ic022.data import load_split
from ic022.decision import GO, INC_INVALID, KILL
from ic022.tuning import tune
from synth import item_of, make_record

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = json.load(open(os.path.join(ROOT, "prompts.json")))
SPLIT = load_split(os.path.join(ROOT, "data", "split.csv"))
INTO, CAM, RIGHT = (0, 0, -1), (0, 0, 1), (1, 0, 0)


def build(query_helps=True, b2_raw=None):
    """b2_raw None: a parseable SymPL output equal to the unanimous-vote answer."""
    cache, items, gold = {}, {}, {}
    for pos, s in enumerate(SPLIT):
        i, cat, sp = s["index"], s["category"], s["split"]
        split_vote = (pos % 20) < 7  # 35% of items have a 4 / 4 vote
        raw = b2_raw if b2_raw is not None else {C.FRONT: "front", C.LEFT: "Left", C.VIEW: "front"}[cat]
        kw = dict(split=sp, position=pos, b1_reply="Z", b6=("?", "?", "?"), b2_raw=raw,
                  conf=(0.9, 0.1, 0.1, 0.1))
        if cat == C.FRONT:
            kw["p_tgt"] = (0, 0, -9)
            if split_vote:
                kw["fronts"] = [INTO, INTO, CAM, CAM]
                kw["uga_attr"] = {"0_facing_image_right": "no", "1_facing_camera": "yes" if query_helps else "no"}
                g = "behind"
            else:
                kw["fronts"] = [INTO] * 4
                g = "in front of"
        elif cat == C.LEFT:
            kw["p_tgt"] = (-2, 0, -5)
            if split_vote:
                kw["fronts"] = [INTO, INTO, CAM, CAM]
                kw["uga_attr"] = {"0_facing_image_right": "no", "1_facing_camera": "yes" if query_helps else "no"}
                g = "on the right"
            else:
                kw["fronts"] = [INTO] * 4
                g = "on the left"
        else:
            if split_vote:
                kw["fronts"] = [CAM, CAM, RIGHT, RIGHT]
                kw["uga_view"] = {"front": "no" if query_helps else "yes", "left": "no", "back": "no", "right": "yes"}
                g = "right"
            else:
                kw["fronts"] = [CAM] * 4
                g = "front"
        r = make_record(i, cat, **kw)
        cache[i], items[i], gold[i] = r, item_of(r), g
    dev_first = [s["index"] for s in SPLIT if s["split"] == "dev"][:10]
    meta = {"sessions": [{"smoke": True, "wall_s": 600.0, "status": "complete"},
                         {"smoke": False, "shard": 0, "n_shards": 1, "wall_s": 3 * 3600.0, "status": "complete"}],
            "v6": {"ids": dev_first, "replies": {i: "Z" for i in dev_first}}}
    return cache, items, gold, meta


def run(cache, items, gold, meta, **flags):
    dev = [s["index"] for s in SPLIT if s["split"] == "dev"]
    choices, curves = tune(cache, items, {i: gold[i] for i in dev}, dev, PROMPTS)
    f = dict(input_check={"ok": True}, blind_ok=True, cache_sha_ok=True, cache_committed=True)
    f.update(flags)
    return choices, score_core(cache, meta, items, gold, {}, SPLIT, choices, PROMPTS, **f)


def test_go_scenario():
    choices, res = run(*build(query_helps=True))
    assert choices["tau"] == 0.0 and choices["swap"] == {c: False for c in C.CATEGORIES}
    assert all(v["pass"] for v in res["validity"].values()), res["validity"]
    assert res["accuracy"]["UGA"] == 100.0
    assert res["arm_star"] == "B1" and res["accuracy"]["B1"] == res["accuracy"]["B3"]
    assert res["M"] == 100.0 - res["arm_star_accuracy"] and res["M"] > 30
    assert res["C"] == pytest.approx(100.0 * res["uga_calls"] / 400) and res["C"] <= 40.0
    assert res["ci95_uga_minus_arm_star"][0] > 0
    assert res["outcome"] == GO
    assert res["reported"]["gated_accuracy_after_query"] == 100.0
    assert res["reported"]["gated_accuracy_before_query"] == 0.0
    assert res["accuracy"]["B2a"] == res["accuracy"]["B3"]
    assert res["secondary_v7_waived"]["outcome"] == GO
    assert res["reported"]["vlm_use_rate_per_arm"]["UGA"]["all"] == res["C"]
    md = results_markdown(res)
    assert "Primary outcome" in md and "Secondary outcome" in md


def test_kill_when_query_does_not_help():
    _, res = run(*build(query_helps=False, b2_raw="Left"))
    assert res["validity"]["V5"]["pass"] and res["outcome"] == KILL
    assert res["M"] <= 0


def test_v7_fails_when_sympl_never_parses():
    _, res = run(*build(query_helps=True, b2_raw="fail : x"))
    assert res["validity"]["V7"]["pass"] is False and res["outcome"] == INC_INVALID
    assert res["secondary_v7_waived"]["outcome"] == GO     # only V7 waived; B2a / B2b stay binding


def test_v3_missing_test_item_and_missing_b2():
    cache, items, gold, meta = build(b2_raw="Left")
    t = [s["index"] for s in SPLIT if s["split"] == "test"]
    cache[t[0]]["b2"] = None
    _, res = run(cache, items, gold, meta)
    assert not res["validity"]["V3"]["pass"] and res["validity"]["V3"]["missing_predictions"]["B2a"] == 1
    del cache[t[1]]
    _, res = run(cache, items, gold, meta)
    assert res["validity"]["V3"]["missing_cache_items"] == 1 and res["outcome"] == INC_INVALID


def test_v4_expert_coverage():
    cache, items, gold, meta = build(b2_raw="Left")
    t = [s["index"] for s in SPLIT if s["split"] == "test"]
    for i in t[:161]:  # 239 / 400 = 59.75% < 60%
        cache[i] = make_record(i, cache[i]["category"], split="test", expert_ok=False, b2_raw="Left")
    _, res = run(cache, items, gold, meta)
    assert res["validity"]["V4"]["pass"] is False and res["outcome"] == INC_INVALID


def test_v6_v8_v1_v2():
    cache, items, gold, meta = build(b2_raw="Left")
    first = meta["v6"]["ids"]
    meta["v6"]["replies"][first[0]] = "B"
    _, res = run(cache, items, gold, meta)
    assert res["validity"]["V6"]["pass"] and res["validity"]["V6"]["identical"] == 9
    meta["v6"]["replies"][first[1]] = "B"
    _, res = run(cache, items, gold, meta)
    assert not res["validity"]["V6"]["pass"]
    cache, items, gold, meta = build(b2_raw="Left")
    meta["sessions"][1]["wall_s"] = 3.9 * 3600
    _, res = run(cache, items, gold, meta)
    assert not res["validity"]["V8"]["pass"] and "BLOCKED-ON compute" in res["clause"]
    cache, items, gold, meta = build(b2_raw="Left")
    meta["sessions"] += [{"smoke": False, "shard": k, "n_shards": 4, "wall_s": 1.0, "status": "complete"} for k in range(3)]
    _, res = run(cache, items, gold, meta)
    assert not res["validity"]["V8"]["pass"]           # more than 3 shard sessions
    cache, items, gold, meta = build(b2_raw="Left")
    for i in [s["index"] for s in SPLIT][:6]:
        cache[i]["image_source"] = "missing"
    _, res = run(cache, items, gold, meta)
    assert not res["validity"]["V1"]["pass"]
    cache, items, gold, meta = build(b2_raw="Left")
    _, res = run(cache, items, gold, meta, blind_ok=False)
    assert not res["validity"]["V2"]["pass"]
    _, res = run(cache, items, gold, meta, input_check={"ok": False})
    assert not res["validity"]["V1"]["pass"]


def test_v5_mechanism_absent():
    cache, items, gold, meta = build(b2_raw="Left")
    for i, r in cache.items():
        o = r["orient"]
        for k in range(4):
            o[k]["front"] = o[0]["front"]
    _, res = run(cache, items, gold, meta)
    assert res["validity"]["V5"]["pass"] is False and res["validity"]["V5"]["non_unanimous"] == 0

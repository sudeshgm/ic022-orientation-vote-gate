"""IC022b: SymPL category mapping (incl. the IC022 dev wordings, label-free), split, rules, UGA, power and
decision rule, and the blind GPU perception script with mocked experts."""
import ast
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BDIR = os.path.join(ROOT, "ic022b")
if BDIR not in sys.path:
    sys.path.insert(0, BDIR)

import gpu_perception as G  # noqa: E402
import gpu_perception_b as GB  # noqa: E402
from gpu_mocks_b import MockExpertsB  # noqa: E402
from ic022b import constants as C  # noqa: E402
from ic022b import decision as D  # noqa: E402
from ic022b import power as PW  # noqa: E402
from ic022b import questions as Q  # noqa: E402
from ic022b import rules as R  # noqa: E402
from ic022b import make_split as MS  # noqa: E402

REAL = os.environ.get("IC022_PARQUET", "/workspace/ic022_work/3dsrbench_v1-00000-of-00001.parquet")
IC022_SPLIT = os.path.join(ROOT, "data", "split.csv")
SPLIT_B = os.path.join(BDIR, "split.csv")
PROMPTS_B = json.load(open(os.path.join(BDIR, "prompts.json")))
MAPPING = Q.load_mapping()
PRE = "Consider the real-world 3D locations and orientations of the objects. "
PRE_O = "Consider the real-world 3D orientations of the objects. "

WORDINGS = {  # synthetic object names, 3DSRBench templates
    "orientation_on_the_left": (PRE + "If I stand at the grey dog's position facing where it is facing, is the brown dog on the left or right of me?", "left_right"),
    "orientation_in_front_of": (PRE + "If I stand at the man in red's position facing where it is facing, is the white board in front of me or behind me?", "front_behind"),
    "orientation_viewpoint": (PRE + "Which side of the green bus is facing the camera?", None),
    Q.FACING: (PRE + "Which object is the woman facing towards, the red chair or the lamp?", "facing"),
    Q.VTOWARD: (PRE + "Which side of the white truck is facing the stop sign?", None),
    Q.PARALLEL: (PRE_O + "What is the relationship between the orientations of the red car and the street sign, parallel of perpendicular to each other?", None),
    Q.SAME: (PRE_O + "Are the yellow sign and the brown menu board facing same or similar directions, or very different directions?", None),
}
OPTS = {Q.FACING: ["red chair", "lamp", None, None], Q.VTOWARD: ["front", "left", "back", "right"],
        Q.PARALLEL: ["parallel", "perpendicular", None, None],
        Q.SAME: ["same or similar directions", "very different directions", None, None]}


def no_answer_rows(path):
    cols = [c for c in pq.read_schema(path).names if c != "answer"]
    return pq.read_table(path, columns=cols).to_pylist()


# ---------------------------------------------------------------- mapping
@pytest.mark.parametrize("cat", sorted(WORDINGS))
def test_mapping_synthetic_wordings(cat):
    q, want = WORDINGS[cat]
    assert Q.sympl_category(q, cat, MAPPING) == want


def test_mapping_rejects_category_disagreement_and_unknown_wording():
    with pytest.raises(ValueError):
        Q.sympl_category(WORDINGS[Q.FACING][0], Q.VTOWARD, MAPPING)
    with pytest.raises(ValueError):
        Q.sympl_category("Is the cat bigger than the dog?", Q.FACING, MAPPING)


def test_mapping_categories_exist_in_released_sympl():
    defined = set(MAPPING["sympl_categories_defined_by_released_code"])
    assert {r["sympl_category"] for r in MAPPING["rules"]} - {None} <= defined
    # the camera-viewpoint rule must precede the object-viewpoint rule (its pattern also matches)
    ids = [r["id"] for r in MAPPING["rules"]]
    assert ids.index("R2_view_camera") < ids.index("R3_view_object")


@pytest.mark.skipif(not os.path.exists(REAL), reason="3DSRBench parquet not present")
def test_mapping_parses_every_ic022_dev_wording_label_free():
    rows = {str(r["index"]): r for r in no_answer_rows(REAL)}
    dev = [r for r in csv.DictReader(open(IC022_SPLIT)) if r["split"] == "dev"]
    assert len(dev) == 125
    want = {"orientation_on_the_left": "left_right", "orientation_in_front_of": "front_behind",
            "orientation_viewpoint": None}
    seen = {}
    for s in dev:
        r = rows[s["index"]]
        got = Q.sympl_category(r["question"], r["category"], MAPPING)
        assert got == want[r["category"]], r["question"]
        seen[r["category"]] = seen.get(r["category"], 0) + 1
    assert seen == {"orientation_in_front_of": 42, "orientation_on_the_left": 42, "orientation_viewpoint": 41}


@pytest.mark.skipif(not os.path.exists(REAL), reason="3DSRBench parquet not present")
def test_mapping_and_names_cover_the_ic022b_slice():
    rows = {str(r["index"]): r for r in no_answer_rows(REAL)}
    for s in csv.DictReader(open(SPLIT_B)):
        r = rows[s["index"]]
        cat = Q.sympl_category(r["question"], r["category"], MAPPING)
        assert cat == ("facing" if r["category"] == Q.FACING else None)
        ref, t1, t2 = Q.parse_names(r["question"], r["category"])
        assert ref and t1
        if r["category"] == Q.FACING:
            assert [t1, t2] == [r["A"], r["B"]]


def test_parse_sympl_answer():
    o = ["computer screen", "flower"]
    assert Q.parse_sympl_answer("computer screen", "facing", o) == "computer screen"
    assert Q.parse_sympl_answer("Flower", "facing", o) == "flower"
    assert Q.parse_sympl_answer("screen", "facing", o) == "computer screen"  # whole-word containment
    assert Q.parse_sympl_answer("the flower pot", "facing", o) == "flower"
    assert Q.parse_sympl_answer("fail", "facing", o) is None
    assert Q.parse_sympl_answer("fail : object detection fail", "facing", o) is None
    assert Q.parse_sympl_answer("tree", "facing", o) is None
    assert Q.parse_sympl_answer("dog", "facing", ["dog", "dog bowl"]) == "dog"  # unique exact match
    assert Q.parse_sympl_answer("Left", "left_right", ["on the left", "on the right"]) == "on the left"
    assert Q.parse_sympl_answer("Right", "left_right", ["on the left", "on the right"]) == "on the right"
    assert Q.parse_sympl_answer(MAPPING["unsupported_output"], None, ["front", "left"]) is None


# ---------------------------------------------------------------- split and inputs
def test_split_file_hash_counts_and_disjoint_from_ic022():
    sums = dict(reversed(l.split()) for l in open(os.path.join(BDIR, "INPUTS.sha256")) if l.strip())
    assert G.sha256_file(SPLIT_B) == sums["split.csv"] == open(os.path.join(BDIR, "split.sha256.txt")).read().split()[0]
    rows = list(csv.DictReader(open(SPLIT_B)))
    assert len(rows) == 685 and len({r["index"] for r in rows}) == 685
    dev = [r for r in rows if r["split"] == "dev"]
    assert len(dev) == 140 and all(sum(r["category"] == c for r in dev) == 35 for c in Q.CATEGORIES)
    test = {c: sum(r["category"] == c and r["split"] == "test" for r in rows) for c in Q.CATEGORIES}
    assert test == {Q.FACING: 140, Q.PARALLEL: 136, Q.SAME: 129, Q.VTOWARD: 140}
    ic = {r["index"] for r in csv.DictReader(open(IC022_SPLIT))}
    assert not ic & {r["index"] for r in rows}
    GB.check_inputs()


@pytest.mark.skipif(not os.path.exists(REAL), reason="3DSRBench parquet not present")
def test_split_rebuilds_from_parquet_without_answers():
    assert G.sha256_file(REAL) == C.PARQUET_SHA256
    split, excluded = MS.build(MS.read_rows_without_answer(REAL))
    assert MS.to_csv(split) == open(SPLIT_B).read()
    assert {c: len(v) for c, v in excluded.items()} == {Q.PARALLEL: 4, Q.SAME: 11}


def test_ic022_files_untouched():
    assert G.sha256_file(os.path.join(ROOT, "PREREG.md")) == "bac9045902fefbfb39ca2948d29996337042cce7d73bb3106f0803e1826e55cd"
    assert G.sha256_file(os.path.join(ROOT, "data", "split.csv")) == G.SPLIT_SHA256
    assert G.sha256_file(os.path.join(ROOT, "prompts.json")) == G.PROMPTS_SHA256


# ---------------------------------------------------------------- rules
def t2s(v):
    return [v[0], -v[1], -v[2]]  # inverse of s_to_t (an involution)


def rec_of(cat, f_ref, f_t1=None, P=None, confs=(0.5, 0.5, 0.5, 0.5), confs_t1=(0.5, 0.5, 0.5, 0.5), opts=None,
           bank=None, ok=True):
    def ors(fs, cs):
        return [{"front": t2s(f), "confidence": c} for f, c in zip(fs, cs)]
    fr = f_ref if isinstance(f_ref[0], (list, tuple)) else [f_ref] * 4
    o = {"ref": ors(fr, confs)}
    if f_t1 is not None:
        ft = f_t1 if isinstance(f_t1[0], (list, tuple)) else [f_t1] * 4
        o["t1"] = ors(ft, confs_t1)
    return {"category": cat, "options": opts or [x for x in OPTS[cat] if x], "orient": o, "P": P or {},
            "expert_ok": ok, "uga_bank": bank or {}}


def test_rule_facing():
    o = ["chair", "lamp"]
    P = {"ref": [0, 0, -5], "t1": [3, 0, -5], "t2": [-3, 0, -5]}
    assert R.rule(Q.FACING, o, [1, 0, 0], p_ref=P["ref"], p_t1=P["t1"], p_t2=P["t2"]) == "chair"
    assert R.rule(Q.FACING, o, [-1, 0, 0], p_ref=P["ref"], p_t1=P["t1"], p_t2=P["t2"]) == "lamp"
    assert R.rule(Q.FACING, o, [-1, 0, 0], p_ref=P["ref"], p_t1=P["t1"], p_t2=P["t2"], swap=True) == "chair"


def test_rule_viewpoint_toward_object():
    pr, pt = [0, 0, -5], [0, 0, -2]  # target nearer the camera: c = +z
    assert R.rule(Q.VTOWARD, None, [0, 0, 1], p_ref=pr, p_t1=pt) == "front"
    assert R.rule(Q.VTOWARD, None, [0, 0, -1], p_ref=pr, p_t1=pt) == "back"
    # f = +x (facing image right): left(f) = (0,0,-1); c = +z is on its right
    assert R.rule(Q.VTOWARD, None, [1, 0, 0], p_ref=pr, p_t1=pt) == "right"
    assert R.rule(Q.VTOWARD, None, [-1, 0, 0], p_ref=pr, p_t1=pt) == "left"
    assert R.rule(Q.VTOWARD, None, [-1, 0, 0], p_ref=pr, p_t1=pt, swap=True) == "right"


def test_rule_parallel_and_same_direction():
    assert R.rule(Q.PARALLEL, None, [1, 0, 0], [1, 0, 0.3]) == "parallel"
    assert R.rule(Q.PARALLEL, None, [1, 0, 0], [-1, 0, 0.2]) == "parallel"  # lines, sign-free
    assert R.rule(Q.PARALLEL, None, [1, 0, 0], [0.2, 0, 1]) == "perpendicular"
    assert R.rule(Q.SAME, None, [1, 0, 0], [1, 0, 0.9]) == "same or similar directions"
    assert R.rule(Q.SAME, None, [1, 0, 0], [-1, 0, 0.2]) == "very different directions"
    assert R.rule(Q.SAME, None, [1, 0, 0], [0, 0, 0]) == "very different directions"  # zero vector: 90 deg
    # parallel and same_direction: no swap by construction (a swap request is ignored)
    assert C.SWAP_CATEGORIES == (Q.FACING, Q.VTOWARD)
    assert R.rule(Q.PARALLEL, None, [1, 0, 0], [1, 0, 0], swap=True) == "parallel"
    assert R.rule(Q.SAME, None, [1, 0, 0], [1, 0, 0.1], swap=True) == "same or similar directions"
    assert R.swap_answer(Q.SAME, "very different directions", None) == "very different directions"
    r = rec_of(Q.PARALLEL, [[1, 0, -0.1], [-1, 0, -0.1], [0.1, 0, 1], [-0.1, 0, 1]], [1, 0, 0])
    assert R.uga_predict(r, True, -1.0, "x")[0] == R.uga_predict(r, False, -1.0, "x")[0]
    # same_direction threshold 45 deg; 90 deg is a reported sensitivity only
    assert C.SAME_DIR_DEG == 45.0 and C.SAME_DIR_DEG_SENSITIVITY == 90.0
    assert R.rule(Q.SAME, None, [1, 0, 0], [0.5, 0, 1]) == "very different directions"  # about 63 deg
    assert R.rule(Q.SAME, None, [1, 0, 0], [0.5, 0, 1], same_deg=90.0) == "same or similar directions"


def test_hypotheses_counts_and_order():
    P = {"ref": [0, 0, -5], "t1": [3, 0, -5], "t2": [-3, 0, -5]}
    H = R.hypotheses(rec_of(Q.FACING, [1, 0, 0], P=P, opts=["a", "b"]))
    assert len(H) == 8 and [h["s"] for h in H[:2]] == [0.92, 1.08] and H[0]["p_t2"][0] == pytest.approx(-3 * 0.92)
    H = R.hypotheses(rec_of(Q.PARALLEL, [1, 0, 0], [0, 0, 1]))
    assert len(H) == 16 and [(h["k_ref"], h["k_t1"]) for h in H[:5]] == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]


def test_argmax_per_object():
    fr = [[1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1]]
    r = rec_of(Q.SAME, fr, fr, confs=(0.1, 0.9, 0.9, 0.2), confs_t1=(0.3, 0.1, 0.2, 0.8))
    h = R.argmax_hypothesis(r)
    assert h["k_ref"] == 1 and h["k_t1"] == 3


def test_uga_vote_gate_and_queries():
    # parallel: ref crops disagree (two along x, two along z), target along x -> 8 parallel / 8 perpendicular;
    # "facing image right" splits each pair (no separation), "facing the camera" separates them fully
    fr = [[1, 0, -0.1], [-1, 0, -0.1], [0.1, 0, 1], [-0.1, 0, 1]]
    r = rec_of(Q.PARALLEL, fr, [1, 0, 0])
    ans, called, info = R.uga_predict(r, False, -1.0, "parallel")
    assert not called and info["margin"] == 0 and ans == "parallel"  # tie broken by the single estimate
    # gate: the separating attribute is the reference's "facing the camera" (f_z > 0)
    r["uga_bank"] = {"ref|0_facing_image_right": "yes", "ref|1_facing_camera": "Yes.",
                     "t1|0_facing_image_right": "yes", "t1|1_facing_camera": "no"}
    ans, called, info = R.uga_predict(r, False, 0.0, "parallel")
    assert called and info["attribute"] == "ref|1_facing_camera" and ans == "perpendicular"
    # viewpoint toward object: side query
    r = rec_of(Q.VTOWARD, [[0, 0, 1], [0, 0, 1], [1, 0, 0], [1, 0, 0]], P={"ref": [0, 0, -5], "t1": [0, 0, -2]},
               bank={"side|front": "no", "side|right": "yes", "side|left": "no", "side|back": "no"})
    ans, called, info = R.uga_predict(r, False, 0.0, "front")
    assert called and info["side"] == "front" and ans == "right"
    # expert failure: B1's answer, counts as a call
    assert R.uga_predict(rec_of(Q.SAME, [1, 0, 0], [1, 0, 0], ok=False), False, 0.5, "x")[:2] == ("x", True)
    # unanimous vote above tau: no call
    r = rec_of(Q.SAME, [1, 0, 0], [1, 0, 0])
    assert R.uga_predict(r, False, 0.75, "x") == ("same or similar directions", False, pytest.approx(
        R.uga_predict(r, False, 0.75, "x")[2]))


def test_b2_arms_bind_on_facing_only():
    f = {"category": Q.FACING, "options": ["chair", "lamp"], "b2": {"raw": "lamp", "sympl_category": "facing"}}
    assert R.b2_arms(f, "chair") == ("lamp", "lamp")
    f["b2"]["raw"] = "fail : object detection fail"
    assert R.b2_arms(f, "chair") == (R.B2_FAIL, "chair")
    o = {"category": Q.PARALLEL, "b2": {"raw": MAPPING["unsupported_output"], "sympl_category": None}}
    assert R.b2_arms(o, "parallel") == ("parallel", "parallel")


# ---------------------------------------------------------------- power and decision
def test_power_rule_operating_characteristics():
    assert C.DELTA == 5.0 and C.Z_POWER == 0.842 and not hasattr(C, "PD_PLAN")
    assert PW.se_points(0.12, 5.0) == pytest.approx(100 * np.sqrt((0.12 - 0.0025) / 545))
    for p in (0.06, 0.12, 0.18):  # P(GO | +5) about 0.80 at every assumed discordance; P(GO | 0) <= 2.5%
        assert PW.analytic_oc(5.0, p)["go"] == pytest.approx(0.80, abs=0.01)
        assert PW.analytic_oc(0.0, p)["go"] <= 0.025 + 1e-9
    mc = PW.simulate_oc(5.0, 0.12, sims=3000, seed=0)
    assert 0.77 < mc["go"] < 0.83 and mc["kill"] < 0.05
    assert PW.simulate_oc(0.0, 0.12, sims=3000, seed=0)["go"] < 0.02
    assert PW.classify(4.0, 1.2, 6.8, 1.3) == "go" and PW.classify(3.5, 1.0, 6.0, 1.3) == "noise"
    assert PW.classify(1.0, -1.5, 3.5, 1.3) == "kill"


def test_decision_branches():
    ok = {k: {"pass": True} for k in ("G0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8")}
    se = 1.4  # bar = 5.0 - 0.842 * 1.4 = 3.8212
    assert D.go_bar(se) == pytest.approx(3.8212)
    assert D.decide(ok, 3.83, 20.0, 1.1, 6.6, se)[0] == D.GO
    assert D.decide(ok, 3.80, 20.0, 1.1, 6.6, se)[0] == D.INC_NOISE  # M below the bar
    assert D.decide(ok, 3.90, 20.0, 0.0, 6.6, se)[0] == D.INC_NOISE  # lower end must be > 0
    assert D.decide(ok, 1.0, 20.0, -1.7, 4.9, se)[0] == D.KILL
    assert D.decide(ok, 6.0, 41.0, 3.0, 9.0, se)[0] == D.KILL
    assert D.decide(ok, 2.0, 20.0, -0.5, 5.0, se)[0] == D.INC_NOISE
    v, clause = D.decide(dict(ok, G0={"pass": False}), 6.0, 20.0, 3.0, 9.0, se)
    assert v == D.INC_INVALID and "SymPL gate" in clause
    v, clause = D.decide(dict(ok, V8={"pass": False}), 6.0, 20.0, 3.0, 9.0, se)
    assert v == D.INC_INVALID and "BLOCKED-ON compute" in clause


def test_overlap_list_hash_and_content():
    path = os.path.join(BDIR, "image_overlap_ids.csv")
    sha = G.sha256_file(path)
    assert sha == open(os.path.join(BDIR, "image_overlap_ids.sha256.txt")).read().split()[0]
    sums = dict(reversed(l.split()) for l in open(os.path.join(BDIR, "INPUTS.sha256")) if l.strip())
    assert sums["image_overlap_ids.csv"] == sha
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 21 and sum(r["split"] == "dev" for r in rows) == 6
    assert {r["index"] for r in rows if r["split"] == "test"} == set(
        "JWBBF0L5 OG0N0OH9 7XOCXGYA D6A19429 Y1K57348 4I696POP 8M8Q44KT 4893V7CA REQTJYNB Z8OQJ1A2 "
        "B7522WHP SF6F1EFP 274VVAGD LUZGWCH7 CKIE4S8Q".split())
    split = {r["index"]: r for r in csv.DictReader(open(SPLIT_B))}
    assert all(split[r["index"]]["split"] == r["split"] and split[r["index"]]["category"] == r["category"] for r in rows)


@pytest.mark.skipif(not os.path.exists(REAL), reason="3DSRBench parquet not present")
def test_overlap_list_rebuilds_from_image_urls():
    from ic022b import make_overlap as MO
    assert MO.to_csv(MO.build(REAL)) == open(os.path.join(BDIR, "image_overlap_ids.csv")).read()


# ---------------------------------------------------------------- GPU script: blindness and behaviour
def synthetic_parquet(path, with_answer):
    rows = list(csv.DictReader(open(SPLIT_B)))
    cols = {k: [] for k in ("index", "question", "A", "B", "C", "D", "category", "image_source", "image_url")}
    if with_answer:
        cols["answer"] = []
    for r in rows:
        c = r["category"]
        cols["index"].append(r["index"])
        cols["question"].append(WORDINGS[c][0])
        for k, v in zip("ABCD", OPTS[c]):
            cols[k].append(v)
        cols["category"].append(c)
        cols["image_source"].append("MS-COCO")
        cols["image_url"].append("http://images.cocodataset.org/train2017/000000410005.jpg")
        if with_answer:
            cols["answer"].append("A")
    pq.write_table(pa.table(cols), path)


@pytest.fixture(scope="module")
def items(tmp_path_factory):
    p = tmp_path_factory.mktemp("pqb") / "noanswer.parquet"
    synthetic_parquet(p, with_answer=False)
    return GB.load_items(str(p), expected_parquet_sha=None)


def test_loader_runs_without_answer_column(items):
    assert len(items) == 685 and all("answer" not in it for it in items)


def test_answer_column_is_projected_out(tmp_path, monkeypatch):
    p = tmp_path / "with_answer.parquet"
    synthetic_parquet(p, with_answer=True)
    seen = {}
    orig = pq.read_table

    def spy(path, columns=None, **kw):
        seen["columns"] = columns
        return orig(path, columns=columns, **kw)
    monkeypatch.setattr(pq, "read_table", spy)
    GB.load_items(str(p), expected_parquet_sha=None)
    assert seen["columns"] is not None and "answer" not in seen["columns"]


@pytest.mark.skipif(not os.path.exists(REAL), reason="3DSRBench parquet not present")
def test_loader_on_real_parquet_copy_without_answer(tmp_path):
    p = tmp_path / "real_noanswer.parquet"
    pq.write_table(pq.read_table(REAL).drop(["answer"]), p)
    its = GB.load_items(str(p), expected_parquet_sha=None)
    assert len(its) == 685 and all(Q.parse_names(it["question"], it["category"])[1] for it in its)
    assert all("answer" not in it for it in GB.load_items(REAL))


def test_script_has_no_answer_access():
    for name in ("gpu_perception_b.py", "questions.py", "make_split.py"):
        tree = ast.parse(open(os.path.join(BDIR, name)).read())
        lits = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "answer"]
        assert len(lits) <= 1, name  # only the name used to exclude the column
        for n in ast.walk(tree):
            if isinstance(n, ast.Subscript):
                assert not (isinstance(n.slice, ast.Name) and n.slice.id == "ANSWER_COL")
                assert not (isinstance(n.slice, ast.Constant) and n.slice.value == "answer")
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "pop", "column"):
                assert not any(isinstance(a, ast.Name) and a.id == "ANSWER_COL" for a in n.args)
                assert not any(isinstance(a, ast.Constant) and a.value == "answer" for a in n.args)


def test_import_pulls_no_heavy_dependency():
    code = ("import sys; sys.path.insert(0, %r); import gpu_perception_b; "
            "bad = [m for m in ('torch', 'transformers', 'numpy', 'PIL', 'pyarrow') if m in sys.modules]; "
            "assert not bad, bad" % BDIR)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_selection_smoke_gate_and_shards(items):
    sm = GB.smoke_items(items)
    assert len(sm) == 24 and all(it["split"] == "dev" for it in sm)
    assert all(sum(it["category"] == c for it in sm) == 6 for c in Q.CATEGORIES)
    g = GB.gate_items(items)
    assert len(g) == 20 and all(it["category"] == Q.FACING and it["split"] == "dev" for it in g)
    for n in (1, 2, 3):
        parts = [GB.select_items(items, n_shards=n, shard=k) for k in range(n)]
        assert sorted(i["index"] for p in parts for i in p) == sorted(i["index"] for i in items)
    with pytest.raises(ValueError):
        GB.select_items(items, n_shards=4, shard=0)
    assert GB.v6_ids(items) == [it["index"] for it in items if it["split"] == "dev"][:10]


@pytest.mark.parametrize("cat", sorted(Q.CATEGORIES))
def test_perceive_item_per_category_applies_mapping(items, cat):
    it = next(i for i in items if i["category"] == cat and i["split"] == "test")
    ex = MockExpertsB()
    rec = GB.perceive_item(it, ex, PROMPTS_B, MAPPING, run_sympl=True)
    assert "answer" not in rec and rec["expert_ok"], rec["expert_error"]
    assert len(rec["orient"]["ref"]) == 4
    if cat == Q.FACING:
        assert ex.calls["sympl"] == ["facing"] and rec["b2"]["sympl_category"] == "facing"
        assert Q.parse_sympl_answer(rec["b2"]["raw"], "facing", it["options"]) == it["options"][0]
        assert set(rec["P"]) == {"ref", "t1", "t2"} and set(rec["uga_bank"]) == {
            "ref|0_facing_image_right", "ref|1_facing_camera"}
    else:
        assert ex.calls["sympl"] == [] and rec["b2"]["raw"] == MAPPING["unsupported_output"]
    if cat in (Q.PARALLEL, Q.SAME):
        assert len(rec["orient"]["t1"]) == 4 and ex.calls["depth"] == 0 and set(rec["b6"]) == {"ref", "t1"}
        assert len(rec["uga_bank"]) == 4
    if cat == Q.VTOWARD:
        assert set(rec["uga_bank"]) == {f"side|{s}" for s in GB.VIEW_SIDES}
        assert "white truck" in json.dumps(rec["names"]) and rec["P"]["t1"] is not None
    # the record feeds the CPU rules directly
    R.uga_predict(rec, False, 0.25, "x")


def test_perceive_item_failures(items):
    it = next(i for i in items if i["category"] == Q.FACING and i["split"] == "test")
    rec = GB.perceive_item(it, MockExpertsB(undetected={(it["index"], "lamp")}), PROMPTS_B, MAPPING, run_sympl=False)
    assert not rec["expert_ok"] and "t2 not detected" in rec["expert_error"] and rec["det_score"] == 0.0
    rec = GB.perceive_item(it, MockExpertsB(missing={it["index"]}), PROMPTS_B, MAPPING, run_sympl=True)
    assert not rec["expert_ok"] and rec["b2"]["raw"] == "fail : no image"
    rec = GB.perceive_item(it, MockExpertsB(raise_depth={it["index"]}), PROMPTS_B, MAPPING, run_sympl=False)
    assert not rec["expert_ok"] and "depth" in rec["expert_error"]


def test_smoke_run_gate_projection_and_full_run_guard(items, tmp_path):
    out = tmp_path / "smoke"
    session = {"t0": 0.0, "smoke": True, "shard": None, "n_shards": None, "status": "started", "setup_s": 400.0}
    ex = MockExpertsB()
    v6_list = [it for it in items if it["index"] in set(GB.v6_ids(items))]
    v6, recs = GB.run_items(GB.smoke_items(items), ex, PROMPTS_B, MAPPING, str(out), session, v6_list=v6_list,
                            smoke=True, gate_list=GB.gate_items(items), log=lambda m: None)
    allrec = [json.loads(l) for l in open(out / "perception.jsonl")]
    assert len(allrec) == 24 + 14 and sum(r["gate_item"] for r in allrec) == 20
    assert sum(r["sympl_only"] for r in allrec) == 14 and all("answer" not in r for r in allrec)
    g = GB.gate_result(allrec, {it["index"]: it for it in items}, MAPPING)
    assert g == {"n": 20, "parseable": 20, "min": 10, "required_n": 20, "pass": True}
    session["status"] = "complete"
    meta = GB.finish(str(out), session, v6, {"gate_g0": g})
    assert G.check_sums(str(out)) and set(meta["projection"]) == {"1", "2", "3"}
    assert GB.check_gate(str(out / "run_meta.json"))["pass"]
    # failing gate: every SymPL output unparseable
    bad = [dict(r, b2=dict(r["b2"], raw="fail : object detection fail")) if r.get("b2") else r for r in allrec]
    assert not GB.gate_result(bad, {it["index"]: it for it in items}, MAPPING)["pass"]
    json.dump({"gate_g0": {"pass": False}}, open(tmp_path / "badmeta.json", "w"))
    with pytest.raises(RuntimeError):
        GB.check_gate(str(tmp_path / "badmeta.json"))
    with pytest.raises(RuntimeError):
        GB.check_gate(None)


def test_full_shards_then_merge(items, tmp_path):
    smoke = tmp_path / "smoke"
    s = {"t0": 0.0, "smoke": True, "shard": None, "n_shards": None, "status": "complete", "setup_s": 1.0}
    GB.run_items(GB.smoke_items(items)[:2], MockExpertsB(), PROMPTS_B, MAPPING, str(smoke), s, smoke=True,
                 gate_list=[], log=lambda m: None)
    GB.finish(str(smoke), s, None, {"gate_g0": {"pass": True}})
    sub = items[:9]  # a small fake slice: merge checks against the real split, so patch the split path
    split_small = tmp_path / "split_small.csv"
    with open(split_small, "w") as f:
        f.write("index,category,split\n" + "".join(f"{i['index']},{i['category']},{i['split']}\n" for i in sub))
    dirs = []
    for k in range(3):
        d = tmp_path / f"shard{k}"
        sess = {"t0": 0.0, "smoke": False, "shard": k, "n_shards": 3, "status": "complete", "setup_s": 1.0}
        part = [i for i in sub if i["position"] % 3 == k]
        GB.run_items(part, MockExpertsB(), PROMPTS_B, MAPPING, str(d), sess, log=lambda m: None)
        GB.finish(str(d), sess, None, None)
        dirs.append(str(d))
    meta = G.merge(str(tmp_path / "cache_b"), dirs, str(split_small), smoke_dir=str(smoke))
    recs = [json.loads(l) for l in open(tmp_path / "cache_b" / "perception.jsonl")]
    assert [r["index"] for r in recs] == [i["index"] for i in sub] and len(meta["sessions"]) == 4


def test_project_hours_formula():
    meta = {"timing_mean_by_category_s": {c: {"b1": 1.0, "depth": 1.0} for c in Q.CATEGORIES},
            "sympl_mean_s": 10.0, "setup_s": 400.0, "wall_s": 800.0, "v6_s": 5.0}
    p = GB.project_hours(meta)
    want = (685 * 2.0 + 1400.0 + 5.0 + 400.0 + 800.0) / 3600.0
    assert p["1"]["projected_t4_hours_incl_smoke"] == pytest.approx(want)
    assert p["3"]["projected_t4_hours_incl_smoke"] == pytest.approx(want + 800.0 / 3600.0)


def test_cli_parsing_and_guards(tmp_path):
    a = GB.build_parser().parse_args(["--smoke"])
    assert a.smoke and a.smoke_meta is None
    a = GB.build_parser().parse_args(["--n-shards", "3", "--shard", "2", "--smoke-meta", "m.json"])
    assert a.n_shards == 3 and a.shard == 2
    with pytest.raises(SystemExit):
        GB.build_parser().parse_args(["--smoke", "--n-shards", "2"])
    # the full run refuses to start without a passed gate, before any environment work
    rc = GB.main(["--n-shards", "1", "--shard", "0", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")])
    assert rc == 2 and "gate G0" in json.load(open(tmp_path / "o" / "run_meta.json"))["sessions"][0]["error"]
    assert not (tmp_path / "w").exists()


def test_frozen_prereg_pins_the_input_hashes():
    text = open(os.path.join(BDIR, "PREREG.md")).read()
    assert "(FROZEN, 2026-12-01" in text.splitlines()[0]
    for name in ("split.csv", "image_overlap_ids.csv", "sympl_mapping.json", "prompts.json"):
        assert f"`ic022b/{name}`: `{G.sha256_file(os.path.join(BDIR, name))}`" in text, name
    assert C.PARQUET_SHA256 in text
    assert open(os.path.join(BDIR, "PREREG_DRAFT.md")).readline().startswith("Superseded by `ic022b/PREREG.md`")


def test_githash_records_the_freeze_commit_and_prereg_sha():
    path = os.path.join(BDIR, "PREREG.githash")
    if not os.path.exists(path):
        pytest.skip("written after the freeze commit")
    rec = dict(l.split(None, 1) for l in open(path) if l.strip())
    commit, sha = rec["freeze_commit"].strip(), rec["prereg_sha256"].split()[0]
    assert len(commit) == 40 and sha == G.sha256_file(os.path.join(BDIR, "PREREG.md"))
    assert f"git checkout {commit}" in open(os.path.join(BDIR, "RUN.md")).read()

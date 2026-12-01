"""IC022c: parser, split, rules, blindness and the GPU script with mocked experts (no torch, weights or images)."""
import ast
import csv
import hashlib
import json
import os
import subprocess
import sys

from pathlib import Path

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CDIR = os.path.join(ROOT, "ic022c")
sys.path.insert(0, CDIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gpu_perception as G  # noqa: E402
import gpu_perception_c as GC  # noqa: E402
import synth_c as S  # noqa: E402
from gpu_mocks_c import MockExpertsC  # noqa: E402
from ic022c import constants as C  # noqa: E402
from ic022c import questions as Q  # noqa: E402
from ic022c import rules_c as R  # noqa: E402


TEST_TMP = os.environ.get("IC022C_TEST_TMP", os.path.join(os.path.dirname(ROOT), "ic022_work", "test_tmp_ic022c"))


def new_dir(tag):
    """A fresh working directory for one test (kept; nothing is removed)."""
    import tempfile
    os.makedirs(TEST_TMP, exist_ok=True)
    return tempfile.mkdtemp(prefix=tag + "_", dir=TEST_TMP)

META = "/workspace/ic022_work/ic022c_meta"
REAL = "/workspace/ic022_work/3dsrbench_v1-00000-of-00001.parquet"
HAVE_META = os.path.exists(os.path.join(META, "ViewSpatial-Bench.json")) and os.path.exists(REAL)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


@pytest.fixture(scope="module")
def items():
    its, _, _ = S.items(new_dir("meta"))
    return its


# ---------------------------------------------------------------- parser
@pytest.mark.parametrize("q,xy", [
    ("From the perspective of the man in white, where is the dog located?", ("man in white", "dog")),
    ("From the woman's perspective, where is the bus relative to her?", ("woman", "bus")),
    ("From this horse's perspective, in which direction is the carriage it is pulling?", ("horse", "carriage it is pulling")),
    ("From the perspective of the man in white clothes, the other man in blue clothes is in what position relative to him?",
     ("man in white clothes", "other man in blue clothes")),
    ("From the perspective of the girl, at what position is the kite?", ("girl", "kite")),
    ("From the perspective of the boy, where is the dog beside him?", ("boy", "dog")),
])
def test_v_parser_examples(q, xy):
    assert Q.parse_names_v(q) == xy
    assert Q.v_exclusion(q) is None


@pytest.mark.parametrize("q,reason", [
    ("Which hand is the man using to hold the bat?", "not_direction"),
    ("From the perspective of the man, where are the two dogs?", "plural_target"),
    ("From the perspective of the man, where should the dog go?", "counterfactual"),
    ("Where is the dog?", "unparsed"),
    ("From the perspective of the dog, where is the dog?", "unparsed"),
])
def test_v_exclusions(q, reason):
    assert Q.v_exclusion(q) == reason


def test_v_choices():
    assert Q.parse_v_choices("A. back\nB. front-right\nC. left\nD. front") == ["back", "front-right", "left", "front"]
    assert Q.parse_v_choices("A. up\nB. down") is None
    assert Q.parse_v_choices("B. left\nA. right") is None
    assert Q.parse_v_choices("") is None


def test_s_parser_every_category():
    for c in C.S_CATEGORIES:
        ref, t1, t2 = Q.parse_names_s(S.WORDING[c], c)
        assert ref and (t1 or c == C.VIEW) and (t2 or c != C.FACING)


# ---------------------------------------------------------------- split and pins
def test_split_counts_clusters_and_hash():
    rows = list(csv.DictReader(open(os.path.join(CDIR, "split.csv"))))
    assert len(rows) == 1012 and len({r["index"] for r in rows}) == 1012
    assert sum(r["source"] == "S" for r in rows) == 378 and sum(r["source"] == "V" for r in rows) == 634
    assert len({r["cluster"] for r in rows}) == 758
    assert len({r["cluster"] for r in rows if r["source"] == "S"}) == 124
    assert all(r["cluster"] == "V:" + r["index"] for r in rows if r["source"] == "V")
    assert all(r["cluster"] == "S:" + r["image"].split("_")[0] for r in rows if r["source"] == "S")
    assert open(os.path.join(CDIR, "split.sha256.txt")).read().split()[0] == sha(os.path.join(CDIR, "split.csv"))
    assert open(os.path.join(CDIR, "exclusions.sha256.txt")).read().split()[0] == sha(os.path.join(CDIR, "exclusions.csv"))
    excl = list(csv.DictReader(open(os.path.join(CDIR, "exclusions.csv"))))
    assert {r["index"] for r in excl}.isdisjoint({r["index"] for r in rows})


def test_inputs_sha256_and_fixed_choices():
    got = GC.check_inputs()
    assert len(got) == 5
    fc = json.load(open(os.path.join(CDIR, "fixed_choices.json")))
    assert fc["tau"] == -1.0 and fc["s_star"] == 0.0
    assert not any(fc["swap"].values()) and not any(fc["b6_swap"].values())
    assert set(fc["swap"]) == set(C.CATEGORIES)


@pytest.mark.skipif(not HAVE_META, reason="pinned metadata not on this machine")
def test_split_rebuilds_from_metadata_without_answers(monkeypatch):
    import make_split as MS
    import pyarrow.parquet as pq
    real_read = pq.read_table

    def guard(path, columns=None, **k):
        assert columns is not None and "answer" not in columns
        return real_read(path, columns=columns, **k)
    monkeypatch.setattr(pq, "read_table", guard)
    keep, excl = MS.build(os.path.join(META, "3dsrbench_synthetic_test.parquet"),
                          os.path.join(META, "ViewSpatial-Bench.json"), REAL)
    assert hashlib.sha256(MS.to_csv(keep, MS.FIELDS).encode()).hexdigest() == sha(os.path.join(CDIR, "split.csv"))
    assert hashlib.sha256(MS.to_csv(excl, ("index", "source", "reason")).encode()).hexdigest() == \
        sha(os.path.join(CDIR, "exclusions.csv"))


@pytest.mark.skipif(not HAVE_META, reason="pinned metadata not on this machine")
def test_v_images_in_zip_listing():
    names = set(open(os.path.join(META, "vs_val2017_zip_names.txt")).read().split("\n"))
    rows = list(csv.DictReader(open(os.path.join(CDIR, "split.csv"))))
    assert all(r["image"] in names for r in rows if r["source"] == "V")


@pytest.mark.skipif(not HAVE_META, reason="pinned metadata not on this machine")
def test_loader_on_pinned_metadata():
    its = GC.load_items(os.path.join(META, "3dsrbench_synthetic_test.parquet"), os.path.join(META, "ViewSpatial-Bench.json"))
    assert len(its) == 1012 and all(len(it["options"]) >= 2 for it in its)
    for it in its:
        ref, t1, t2 = Q.names(it)
        assert ref and (t1 or it["category"] == C.VIEW)
        if it["category"] not in (C.FACING, C.PRD):
            assert tuple(it["options"]) == C.OPTIONS[it["category"]]
        if it["category"] == C.FACING:
            assert set(it["options"]) == {t1, t2}
        if it["category"] in C.S_CATEGORIES:
            GC.sympl_category(it, S.MAPPING)  # every S wording maps without error


def test_frozen_prereg_and_githash():
    from ic022c import analysis_c as AC
    p = os.path.join(CDIR, "PREREG.md")
    assert sha(p) == AC.PREREG_SHA256
    rec = dict(l.split(None, 1) for l in open(os.path.join(CDIR, "PREREG.githash")) if l.strip())
    assert rec["prereg_sha256"].split()[0] == sha(p)
    r = subprocess.run(["git", "-C", ROOT, "cat-file", "-t", rec["freeze_commit"].strip()], capture_output=True, text=True)
    assert r.stdout.strip() == "commit"
    text = open(p).read()
    for h in (sha(os.path.join(CDIR, "split.csv")), sha(os.path.join(CDIR, "exclusions.csv")),
              sha(os.path.join(CDIR, "fixed_choices.json")), C.S_TSV_SHA256, C.V_ZIP_SHA256, C.V_JSON_SHA256,
              C.S_PARQUET_SHA256):
        assert h in text


def test_earlier_preregs_untouched():
    assert sha(os.path.join(ROOT, "PREREG.md")) == "bac9045902fefbfb39ca2948d29996337042cce7d73bb3106f0803e1826e55cd"
    assert sha(os.path.join(ROOT, "ic022b", "PREREG.md")) == \
        "2fdc6497d0995dcb64ec4fcad97cc5bcf38c4c07f09bd80a7a27297b31043a0a"


# ---------------------------------------------------------------- rules
def test_prd_sectors_and_nearest_option():
    f = np.array([0, 0, -1.0])  # X faces away from the camera: X's left is image left
    px = np.array([0, 0, -5.0])
    cases = {(0, -7): "front", (-2, -7): "front-left", (-2, -5): "left", (-2, -3): "back-left", (0, -3): "back",
             (2, -3): "back-right", (2, -5): "right", (2, -7): "front-right"}
    for (x, z), want in cases.items():
        assert R.rule(C.PRD, list(C.DIRECTIONS8), f, None, px, np.array([x, 0, z])) == want
    # X faces the camera: image left is X's right
    assert R.rule(C.PRD, ["left", "right", "front", "back"], np.array([0, 0, 1.0]), None, px, np.array([-2, 0, -5])) == "right"
    # nearest offered option and tie to the earlier option
    assert R.nearest_option(60.0, ["front", "left", "back", "right"]) == "left"
    assert R.nearest_option(45.0, ["left", "front", "back", "right"]) == "left"
    assert R.nearest_option(45.0, ["front", "left", "back", "right"]) == "front"
    assert R.nearest_option(-170.0, ["back-left", "back", "front", "left"]) == "back"
    assert R.circ_dist(179.0, -179.0) == pytest.approx(2.0)


def test_s_rules_match_ic022_and_ic022b():
    p0 = np.array([0, 0, -5.0])
    assert R.rule(C.FRONT, C.OPTIONS[C.FRONT], np.array([0, 0, 1.0]), None, p0, np.array([0, 0, -2.0])) == "in front of"
    assert R.rule(C.LEFT, C.OPTIONS[C.LEFT], np.array([0, 0, -1.0]), None, p0, np.array([-2, 0, -5.0])) == "on the left"
    assert R.rule(C.VIEW, C.OPTIONS[C.VIEW], np.array([0, 0, 1.0]), None, p0) == "front"
    assert R.rule(C.VIEW, C.OPTIONS[C.VIEW], np.array([1.0, 0, 0]), None, p0) == "right"
    assert R.rule(C.PARALLEL, C.OPTIONS[C.PARALLEL], np.array([1.0, 0, 0]), np.array([-1.0, 0, 0.2])) == "parallel"
    assert R.rule(C.SAME, C.OPTIONS[C.SAME], np.array([1.0, 0, 0]), np.array([-1.0, 0, 0.2])) == "very different directions"
    assert R.rule(C.FACING, ("a", "b"), np.array([1.0, 0, 0]), None, p0, np.array([3, 0, -5.0]),
                  np.array([-3, 0, -5.0])) == "a"


def test_hypotheses_k_and_synthetic_patterns(items):
    by = {}
    for it in items:
        by.setdefault(it["category"], it)
    for c, it in by.items():
        g = S.record(it, "G")
        assert len(R.hypotheses(g)) == C.K_HYP[c]
        _, ans, single = R.rule_answers(g)
        assert set(ans) == {it["options"][0]} and single == it["options"][0]
        x = S.record(it, "X")
        u, called, info = R.uga_predict(x, -1.0, "B1")
        assert u == it["options"][0] and not called and info["margin"] < 1
        assert R.apply(x, R.single_estimate(x)) != it["options"][0]
        assert R.apply(x, R.argmax_hypothesis(x)) != it["options"][0]
        y = S.record(it, "Y")
        assert R.uga_predict(y, -1.0, "B1")[0] != it["options"][0]
        assert R.apply(y, R.argmax_hypothesis(y)) == it["options"][0]
        f = S.record(it, "F")
        assert R.uga_predict(f, -1.0, "B1") == ("B1", True, {"route": "expert_fail"})


def test_uga_refuses_a_gate():
    r = {"expert_ok": True, "category": C.VIEW, "options": list(C.OPTIONS[C.VIEW]),
         "orient": {"ref": [{"front": [0, 0, -1], "confidence": 0.5}] * 4}, "P": {"ref": [0, 0, -5]}}
    assert R.uga_predict(r, -1.0, "left")[0] == "front"
    with pytest.raises(ValueError):
        R.uga_predict(r, 1.0, "left")


def test_b2_mapping_scope(items):
    by = {}
    for it in items:
        by.setdefault(it["category"], it)
    for c, it in by.items():
        rec = S.record(it, "G")
        a, b = R.b2_arms(rec, "B1ANS")
        if c in C.SYMPL_MAPPED:
            assert a == b and a != "B1ANS"
            rec = S.record(it, "G", sympl_fail=True)
            assert R.b2_arms(rec, "B1ANS") == (R.B2_FAIL, "B1ANS")
        else:
            assert (a, b) == ("B1ANS", "B1ANS")


# ---------------------------------------------------------------- blindness
def _answer_access(tree):
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            s = node.slice
            if isinstance(s, ast.Constant) and s.value == "answer":
                bad.append(node.lineno)
            if isinstance(s, ast.Name) and s.id == "S_ANSWER_COL":
                bad.append(node.lineno)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "pop"):
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "answer":
                bad.append(node.lineno)
    return bad


def test_gpu_script_has_no_answer_access():
    src = open(os.path.join(CDIR, "gpu_perception_c.py")).read()
    tree = ast.parse(src)
    assert _answer_access(tree) == []
    consts = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "answer"]
    assert len(consts) == 1  # the S_ANSWER_COL definition only
    assert "answer" not in GC.V_FIELDS and "answer" not in GC.TSV_FIELDS
    for f in ("make_split.py", "questions.py", "rules_c.py", "arms_c.py", "validity_c.py"):
        assert _answer_access(ast.parse(open(os.path.join(CDIR, f)).read())) == [], f


def test_answer_column_projected_out_of_s_parquet(monkeypatch):
    tmp_path = Path(new_dir("answer_column_projec"))
    import pyarrow.parquet as pq
    p = str(tmp_path / "s.parquet")
    S.write_s_parquet(p)
    real = pq.read_table

    def guard(path, columns=None, **k):
        assert columns is not None and "answer" not in columns
        return real(path, columns=columns, **k)
    monkeypatch.setattr(pq, "read_table", guard)
    rows = GC.s_rows_blind(p, expected_sha=None)
    assert all("answer" not in r for r in rows.values())


def test_answer_field_dropped_from_v_json():
    tmp_path = Path(new_dir("answer_field_dropped"))
    p = str(tmp_path / "v.json")
    S.write_v_json(p)
    rows = GC.v_rows_blind(p, expected_sha=None)
    assert rows and all(set(r) <= set(GC.V_FIELDS) for r in rows)


def test_loader_runs_without_answer_fields():
    tmp_path = Path(new_dir("loader_runs_without_"))
    sp, vj = str(tmp_path / "s.parquet"), str(tmp_path / "v.json")
    S.write_s_parquet(sp, drop_answer=True)
    S.write_v_json(vj, drop_answer=True)
    its = GC.load_items(sp, vj, s_sha=None, v_sha=None)
    assert len(its) == 1012 and its[-1]["options"] == S.V_OPTS


def test_loader_checks_metadata_sha():
    tmp_path = Path(new_dir("loader_checks_metada"))
    sp, vj = str(tmp_path / "s.parquet"), str(tmp_path / "v.json")
    S.write_s_parquet(sp)
    S.write_v_json(vj)
    with pytest.raises(RuntimeError):
        GC.load_items(sp, vj)


def test_tsv_images_by_render_name_and_reference():
    tmp_path = Path(new_dir("tsv_images_by_render"))
    import base64
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (1, 2, 3)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    p = tmp_path / "t.tsv"
    lines = ["index\tquestion\tA\tB\tC\tD\tanswer\tcategory\timage\timage_source\timage_url",
             f"0\tq\ta\tb\t\t\tA\tc\t{b64}\ts\tr1.png", "1\tq\ta\tb\t\t\tB\tc\t0\ts\tr2.png",
             f"2\tq\ta\tb\t\t\tA\tc\t{b64}\ts\tr3.png"]
    p.write_text("\n".join(lines) + "\n")
    out = GC.read_tsv_images(str(p), {"r1.png", "r2.png", "nope.png"})
    assert set(out) == {"r1.png", "r2.png"} and out["r1.png"] == out["r2.png"] == buf.getvalue()
    st = GC.ImageStore(str(p), None, wanted_s={"r1.png"})
    assert st.raw({"source": "S", "image": "r1.png"})[1] == "tsv"
    assert st.raw({"source": "S", "image": "r9.png"}) == (None, "not in tsv")
    assert st.raw({"source": "V", "image": "val2017/x.jpg"}) == (None, "not in zip")


def test_zip_images():
    tmp_path = Path(new_dir("zip_images"))
    import zipfile
    z = tmp_path / "val2017.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("val2017/000000000001.jpg", b"jpegbytes")
    st = GC.ImageStore(None, str(z))
    assert st.raw({"source": "V", "image": "val2017/000000000001.jpg"}) == (b"jpegbytes", "zip")


def test_import_pulls_no_heavy_dependency():
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import gpu_perception_c; "
            "import ic022c.analysis_c; bad = [m for m in ('torch', 'transformers', 'groundingdino') if m in sys.modules]; "
            "print(bad)") % (ROOT, CDIR, os.path.join(ROOT, "scripts"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stderr


# ---------------------------------------------------------------- GPU script with mocks
def test_detection_helpers():
    boxes = GC.all_boxes_from_gdino([[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]], [0.3, 0.6], 100, 100)
    assert boxes[0][1] == 0.6 and boxes[0][0] == pytest.approx([15.0, 15.0, 25.0, 25.0])
    assert GC.all_boxes_from_gdino(None, [], 10, 10) == []
    assert GC.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0 and GC.iou([0, 0, 1, 1], [5, 5, 6, 6]) == 0.0
    ref = [0, 0, 10, 10]
    assert GC.pick_distinct([([0, 0, 10, 9], 0.9), ([20, 0, 30, 10], 0.5)], ref) == ([20, 0, 30, 10], 0.5)
    assert GC.pick_distinct([([0, 0, 10, 9], 0.9)], ref) == (None, 0.0)


def test_selection_smoke_gate_v6_and_shards(items):
    sm = GC.select_items(items, smoke=True)
    assert len(sm) == 4 * 6 + 20
    gate = GC.gate_sympl_items(items)
    assert len(gate) == 20 and all(it["category"] == C.FACING for it in gate)
    gv = GC.gate_v_items(items)
    assert len(gv) == 20 and all(it["source"] == "V" for it in gv) and gv[0]["index"] == "VS3765"
    assert GC.v6_ids(items) == [it["index"] for it in items[:10]]
    shards = [GC.select_items(items, n_shards=3, shard=k) for k in range(3)]
    assert sum(map(len, shards)) == 1012 and not set(x["index"] for x in shards[0]) & set(x["index"] for x in shards[1])
    with pytest.raises(ValueError):
        GC.select_items(items, n_shards=4, shard=0)


@pytest.mark.parametrize("cat", list(C.CATEGORIES))
def test_perceive_item_per_category(items, cat):
    it = next(x for x in items if x["category"] == cat)
    ex = MockExpertsC()
    rec = GC.perceive_item(it, ex, S.PROMPTS, S.MAPPING, run_sympl=True)
    assert rec["expert_ok"], rec["expert_error"]
    assert set(rec["orient"]) == set(C.ORIENTED[cat]) and all(len(v) == 4 for v in rec["orient"].values())
    assert set(rec["P"]) == set(C.POSITIONED[cat])
    assert rec["image_sha256"] and rec["image_source"] in ("tsv", "zip")
    assert "uga_bank" not in rec
    assert rec["b1"]["prompt"].startswith(it["question"])
    assert ex.calls["sympl"] == ([GC.sympl_category(it, S.MAPPING)[0]] if cat in C.SYMPL_MAPPED else [])
    if cat not in C.SYMPL_MAPPED:
        assert rec["b2"]["raw"] == S.MAPPING["unsupported_output"]
    if cat == C.PRD:
        assert ex.calls["detect_all"] == [rec["names"]["t1"]]
        assert GC.iou(rec["det"]["ref"]["box"], rec["det"]["t1"]["box"]) < 0.5


def test_perceive_item_failures(items):
    v = next(x for x in items if x["category"] == C.PRD)
    rec = GC.perceive_item(v, MockExpertsC(missing={v["index"]}), S.PROMPTS, S.MAPPING, run_sympl=True)
    assert not rec["expert_ok"] and rec["image_source"] == "missing" and rec["b1"]["reply"] is None
    rec = GC.perceive_item(v, MockExpertsC(undetected={(v["index"], "dog")}), S.PROMPTS, S.MAPPING, run_sympl=True)
    assert not rec["expert_ok"] and "t1 not detected" in rec["expert_error"]
    rec = GC.perceive_item(v, MockExpertsC(raise_depth={v["index"]}), S.PROMPTS, S.MAPPING, run_sympl=True)
    assert not rec["expert_ok"] and "depth" in rec["expert_error"]
    p = next(x for x in items if x["category"] == C.PARALLEL)
    ex = MockExpertsC()
    rec = GC.perceive_item(p, ex, S.PROMPTS, S.MAPPING, run_sympl=True)
    assert rec["expert_ok"] and ex.calls["depth"] == 0


def test_smoke_run_gate_projection_and_full_run_guard(items):
    tmp_path = Path(new_dir("smoke_run_gate_proje"))
    out = str(tmp_path / "smoke")
    session = {"t0": 0.0, "smoke": True, "setup_s": 60.0}
    gl = GC.gate_sympl_items(items)
    v6_list = [it for it in items if it["index"] in set(GC.v6_ids(items))]
    ex = MockExpertsC()
    v6, recs = GC.run_items(GC.select_items(items, smoke=True), ex, S.PROMPTS, S.MAPPING, out, session,
                            v6_list=v6_list, smoke=True, gate_list=gl, log=lambda m: None)
    allrec = [json.loads(l) for l in open(os.path.join(out, "perception.jsonl"))]
    assert len(allrec) == 44 + 16  # 4 gate items are also smoke perception items
    g = GC.gate_result(allrec, {it["index"]: it for it in items})
    assert g["pass"] and g["G0a_sympl"]["n"] == 20 and g["G0b_viewspatial"]["expert_ok"] == 20
    assert sum(1 for r in allrec if r["b2"] is not None and r["b2"]["raw"] != S.MAPPING["unsupported_output"]) == 20
    meta = GC.finish(out, session, v6, {"gate_g0": g})
    assert set(meta["projection"]) == {"1", "2", "3"} and len(v6["replies"]) == 10
    assert G.check_sums(out)
    bad = GC.gate_result([dict(r, b2=dict(r["b2"], raw="fail")) if r.get("gate_item") else r for r in allrec],
                         {it["index"]: it for it in items})
    assert not bad["pass"] and not bad["G0a_sympl"]["pass"] and bad["G0b_viewspatial"]["pass"]
    with pytest.raises(RuntimeError):
        GC.check_gate(None)
    assert GC.check_gate(os.path.join(out, "run_meta.json"))["pass"]
    json.dump({"gate_g0": bad}, open(tmp_path / "bad.json", "w"))
    with pytest.raises(RuntimeError):
        GC.check_gate(str(tmp_path / "bad.json"))


def test_full_shards_then_merge(items):
    tmp_path = Path(new_dir("full_shards_then_mer"))
    sub = items[:6] + [it for it in items if it["source"] == "V"][:6]
    split = tmp_path / "split.csv"
    with open(split, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["index", "source", "category", "cluster", "image", "viewpoint"])
        w.writeheader()
        for it in sub:
            w.writerow({"index": it["index"], "source": it["source"], "category": it["category"],
                        "cluster": it["cluster"], "image": it["image"], "viewpoint": it["viewpoint"] or ""})
    sub = [dict(it, position=k) for k, it in enumerate(sub)]
    dirs = []
    for k in range(2):
        d = str(tmp_path / f"shard{k}")
        session = {"t0": 0.0, "smoke": False, "shard": k, "n_shards": 2, "status": "complete"}
        GC.run_items(GC.select_items(sub, n_shards=2, shard=k), MockExpertsC(), S.PROMPTS, S.MAPPING, d, session,
                     log=lambda m: None)
        GC.finish(d, session)
        dirs.append(d)
    recs = [json.loads(l) for l in open(os.path.join(dirs[0], "perception.jsonl"))]
    assert all(r["b2"] is not None for r in recs)  # SymPL (or the unsupported record) on every item
    meta = G.merge(str(tmp_path / "cache"), dirs, str(split))
    assert len(meta["sessions"]) == 2
    merged = [json.loads(l)["index"] for l in open(tmp_path / "cache" / "perception.jsonl")]
    assert merged == [it["index"] for it in sub]


def test_project_hours_formula():
    meta = {"timing_mean_by_category_s": {c: {"b1": 1.0, "orientation": 2.0, "sympl": 99.0} for c in C.CATEGORIES},
            "sympl_mean_s": 10.0, "setup_s": 360.0, "wall_s": 720.0, "v6_s": 5.0}
    h = GC.project_hours(meta)
    assert h["1"]["projected_t4_hours_incl_smoke"] == pytest.approx((3.0 * 1012 + 10.0 * 190 + 5 + 360 + 720) / 3600)
    assert sum(GC.COUNTS.values()) == 1012


def test_cli_guards():
    tmp_path = Path(new_dir("cli_guards"))
    out = str(tmp_path / "o")
    assert GC.main(["--n-shards", "1", "--shard", "0", "--out", out, "--work", str(tmp_path / "w")]) == 2
    meta = json.load(open(os.path.join(out, "run_meta.json")))
    assert meta["sessions"][0]["status"] == "env_error" and "smoke-meta" in meta["sessions"][0]["error"]
    with pytest.raises(SystemExit):
        GC.main(["--n-shards", "2", "--shard", "2", "--out", out])
    a = GC.build_parser().parse_args(["--smoke"])
    assert a.smoke and a.n_shards == 1

"""Static checks of scripts/gpu_perception.py with mocked experts (no GPU, no torch, no weights)."""
import ast
import json
import os
import shutil

import numpy as np
import pytest

import gpu_perception as G
from gpu_mocks import MockExperts
from test_gpu_blind import REAL, SPLIT, synthetic_parquet

from ic022 import arms as A
from ic022 import constants as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = json.load(open(os.path.join(ROOT, "prompts.json")))


@pytest.fixture(scope="module")
def items(tmp_path_factory):
    p = tmp_path_factory.mktemp("pq") / "noanswer.parquet"
    synthetic_parquet(p, with_answer=False)
    return G.load_items(str(p), SPLIT, expected_parquet_sha=None)


def test_pins_match_prereg():
    assert G.PARQUET_SHA256 == C.PARQUET_SHA256 and G.SPLIT_SHA256 == C.SPLIT_SHA256
    assert G.PROMPTS_SHA256 == C.PROMPTS_SHA256 and G.DATASET_REVISION == C.DATASET_REVISION
    assert G.SYMPL_COMMIT.startswith("384c75d") and G.GDINO_COMMIT.startswith("856dde2")
    assert G.ORIENT_COMMIT.startswith("759282c") and G.VLM_REVISION.startswith("66285546")
    assert G.CROPS == C.CROPS and G.DEPTH_SCALES == C.DEPTH_SCALES
    assert G.BOX_THRESHOLD == 0.03 and G.TEXT_THRESHOLD == 0.03 and G.MAX_NEW_TOKENS == PROMPTS["max_new_tokens"]


def test_arg_parsing():
    ap = G.build_parser()
    a = ap.parse_args(["--smoke"])
    assert a.smoke and a.n_shards == 1
    a = ap.parse_args(["--n-shards", "3", "--shard", "2", "--resume"])
    assert (a.n_shards, a.shard, a.resume, a.smoke) == (3, 2, True, False)
    with pytest.raises(SystemExit):
        ap.parse_args(["--n-shards", "4"])
    with pytest.raises(SystemExit):
        ap.parse_args(["--smoke", "--n-shards", "2"])
    with pytest.raises(SystemExit):
        G.main(["--n-shards", "2", "--shard", "2", "--out", "/nonexistent-should-not-be-created"])
    m = G.build_merge_parser().parse_args(["cache", "s0", "s1", "--smoke-dir", "sm"])
    assert m.shard_dirs == ["s0", "s1"] and m.smoke_dir == "sm"


def test_sharding_is_fixed_and_complete(items):
    for n in (1, 2, 3):
        parts = [G.select_items(items, n_shards=n, shard=k) for k in range(n)]
        ids = [it["index"] for p in parts for it in p]
        assert sorted(ids) == sorted(it["index"] for it in items) and len(ids) == len(set(ids)) == 525
        for k, p in enumerate(parts):
            assert all(it["position"] % n == k for it in p)
    with pytest.raises(ValueError):
        G.select_items(items, n_shards=4, shard=0)
    assert G.is_final_session(False, 3, 2) and not G.is_final_session(False, 3, 0) and G.is_final_session(True, 1, 0)
    assert G.is_final_session(False, 1, 0)


def test_smoke_and_v6_ids(items):
    sm = G.select_items(items, smoke=True)
    dev = [it["index"] for it in items if it["split"] == "dev"]
    assert [it["index"] for it in sm] == dev[:12]
    assert G.v6_ids(items) == dev[:10]


@pytest.mark.skipif(not os.path.exists(REAL), reason="real parquet not present")
def test_parse_names_on_every_real_question(tmp_path):
    import pyarrow.parquet as pq
    p = tmp_path / "x.parquet"
    pq.write_table(pq.read_table(REAL).drop(["answer"]), p)
    its = G.load_items(str(p), SPLIT, expected_parquet_sha=None)
    for it in its:
        ref, tgt = G.parse_names(it["question"], it["category"])
        assert ref and (tgt is None) == (it["category"] == G.VIEW)


def test_geometry_helpers():
    assert G.scaled_box([100, 100, 200, 300], 1.2, 640, 480) == [90.0, 80.0, 210.0, 320.0]
    assert G.scaled_box([0, 0, 640, 480], 1.2, 640, 480) == [0.0, 0.0, 640.0, 480.0]
    assert G.resize_long_side((100, 50)) == (512, 256) and G.resize_long_side((50, 100)) == (256, 512)
    d = np.full((480, 640), 4.0)
    d[200, 150] = 100.0  # outlier inside the patch does not move the median
    K = [[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1]]
    P = G.position_from_depth(d, K, [100, 100, 200, 300])
    assert P == pytest.approx([4.0 * (150 - 320) / 500, -4.0 * (200 - 240) / 500, -4.0])
    assert G.mirror_azimuth(30.0) == 330.0 and G.mirror_azimuth(0.0) == 0.0 and G.mirror_azimuth(360.0) == 0.0
    box, s = G.boxes_from_gdino([[0.5, 0.5, 0.2, 0.2], [0.25, 0.25, 0.1, 0.1]], [0.3, 0.6], 640, 480)
    assert s == 0.6 and box == pytest.approx([128.0, 96.0, 192.0, 144.0])
    assert G.boxes_from_gdino(None, [], 640, 480) == (None, 0.0)
    assert G.boxes_from_gdino([[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]], [0.5, 0.5], 640, 480)[0][0] == pytest.approx(256.0)


def test_b1_prompt_format(items):
    it = next(i for i in items if i["category"] == G.VIEW)
    p = G.b1_prompt(it, PROMPTS)
    assert p == it["question"] + "\nA. front\nB. left\nC. back\nD. right\nAnswer with the option's letter from the given choices directly."


def _rec(items, ex, cat, split="test", smoke=False):
    it = next(i for i in items if i["category"] == cat and i["split"] == split)
    return it, G.perceive_item(it, ex, PROMPTS, run_sympl=(split == "test" or smoke))


def test_record_schema_two_object(items):
    ex = MockExperts(vlm_reply="B")
    it, r = _rec(items, ex, G.CATEGORIES[0])
    assert r["expert_ok"] and r["expert_error"] is None and r["image_source"] == "zip"
    assert [o["crop"] for o in r["orient"]] == list(G.CROP_NAMES)
    assert r["orient"][3]["mirrored"] and r["orient"][3]["azimuth"] == 330.0 and r["orient"][3]["azimuth_raw"] == 30.0
    assert r["orient"][0]["azimuth"] == 30.0 and all(o["confidence"] == 0.8 for o in r["orient"])
    assert r["P_tgt_092"] == pytest.approx([0.92 * v for v in r["P_tgt"]])
    assert r["P_tgt_108"] == pytest.approx([1.08 * v for v in r["P_tgt"]])
    assert r["det_score"] == 0.42 and r["b1"]["letter"] == "B"
    assert len(r["b6"]["replies"]) == 3 and set(r["uga_attr"]) == {"0_facing_image_right", "1_facing_camera"}
    assert r["uga_view"] is None and r["b2"]["raw"] == "Left"
    assert ex.calls["vlm"] == 1 + 3 + 2 and ex.calls["orient"] == 4 and ex.calls["sympl"] == 1
    for k in ("image", "b1", "detection", "depth", "orientation", "b6", "uga_bank", "sympl"):
        assert k in r["timing"]
    json.dumps(r)


def test_record_schema_viewpoint_dev(items):
    ex = MockExperts()
    it, r = _rec(items, ex, G.VIEW, split="dev")
    assert r["expert_ok"] and r["tgt"] is None and r["P_tgt"] is None
    assert set(r["uga_view"]) == set(G.VIEW_SIDES) and r["uga_attr"] is None
    assert r["b2"] is None and ex.calls["sympl"] == 0          # B2 runs on test only
    assert ex.calls["vlm"] == 1 + 3 + 4
    _, r2 = _rec(items, MockExperts(), G.VIEW, split="dev", smoke=True)
    assert r2["b2"] is not None                                 # smoke times SymPL on dev items


def test_record_failures(items):
    it = next(i for i in items if i["category"] == G.CATEGORIES[1] and i["split"] == "test")
    r = G.perceive_item(it, MockExperts(missing=[it["index"]]), PROMPTS, True)
    assert r["image_source"] == "missing" and not r["expert_ok"] and r["b1"]["reply"] is None
    assert r["b2"]["raw"].startswith("fail")
    r = G.perceive_item(it, MockExperts(no_ref=[it["index"]]), PROMPTS, True)
    assert not r["expert_ok"] and "reference not detected" in r["expert_error"] and r["b6"] is None
    assert r["det_score"] == 0.0
    r = G.perceive_item(it, MockExperts(no_tgt=[it["index"]]), PROMPTS, True)
    assert not r["expert_ok"] and "target not detected" in r["expert_error"] and r["det_score"] == 0.0
    assert r["b6"] is not None                                  # reference crop exists, queries still recorded
    r = G.perceive_item(it, MockExperts(raise_depth=[it["index"]]), PROMPTS, True)
    assert not r["expert_ok"] and "depth" in r["expert_error"]


def test_records_are_read_by_the_cpu_analysis(items, tmp_path):
    ex = MockExperts(vlm_reply="yes", sympl_raw="Left")
    sel = G.select_items(items, n_shards=3, shard=1)[:30]
    out = tmp_path / "o"
    G.run_items(sel, ex, PROMPTS, str(out), {"t0": 0.0}, log=lambda m: None)
    from ic022.cache import load_cache
    G.finish(str(out), {"t0": 0.0, "status": "complete", "shard": 1, "n_shards": 3})
    cache, meta = load_cache(str(out))
    its = {i: {"category": r["category"], "split": r["split"], "options": list(C.OPTIONS[r["category"]])}
           for i, r in cache.items()}
    ch = {"swap": {c: False for c in C.CATEGORIES}, "b6_swap": {c: True for c in C.CATEGORIES}, "s_star": 0.3,
          "tau": 0.5, "b0": {c: C.OPTIONS[c][0] for c in C.CATEGORIES}}
    preds, calls, infos = A.all_predictions(cache, its, list(cache), ch, PROMPTS)
    for a in C.ALL_ARMS:
        for i in cache:
            if a.startswith("B2") and cache[i]["split"] == "dev":
                continue
            assert preds[a][i] is not None


def test_resume_and_no_overwrite(items, tmp_path):
    sel = G.select_items(items, smoke=True)
    out = tmp_path / "r"
    G.run_items(sel[:5], MockExperts(), PROMPTS, str(out), {"t0": 0.0}, log=lambda m: None)
    ex = MockExperts()
    G.run_items(sel, ex, PROMPTS, str(out), {"t0": 0.0}, resume=True, log=lambda m: None)
    lines = [json.loads(l)["index"] for l in open(out / "perception.jsonl")]
    assert lines == [it["index"] for it in sel] and ex.calls["orient"] == 4 * 7
    G.run_items(sel[:2], MockExperts(), PROMPTS, str(out), {"t0": 0.0}, log=lambda m: None)
    assert len(open(out / "perception.jsonl").readlines()) == 2
    assert any(n.startswith("perception.jsonl.previous.") for n in os.listdir(out))   # kept, not deleted


def _shard_run(items, base, n, k, final):
    out = base / f"shard{k}"
    sel = G.select_items(items, n_shards=n, shard=k)
    sess = {"t0": 0.0, "smoke": False, "shard": k, "n_shards": n, "status": "started", "setup_s": 1.0}
    v6l = [it for it in items if it["index"] in set(G.v6_ids(items))] if final else None
    v6 = G.run_items(sel, MockExperts(), PROMPTS, str(out), sess, v6_list=v6l, log=lambda m: None)
    sess["status"] = "complete"
    G.finish(str(out), sess, v6)
    return str(out)


def test_merge(items, tmp_path):
    dirs = [_shard_run(items, tmp_path, 3, k, k == 2) for k in range(3)]
    sm = tmp_path / "smoke"
    sess = {"t0": 0.0, "smoke": True, "shard": None, "n_shards": None, "status": "started", "setup_s": 1.0}
    G.run_items(G.select_items(items, smoke=True), MockExperts(), PROMPTS, str(sm), sess, smoke=True,
                log=lambda m: None)
    sess["status"] = "complete"
    meta_sm = G.finish(str(sm), sess)
    assert "projection" in meta_sm and set(meta_sm["projection"]) == {"1", "2", "3"}
    cache = tmp_path / "cache"
    meta = G.merge(str(cache), dirs, SPLIT, smoke_dir=str(sm))
    recs = [json.loads(l)["index"] for l in open(cache / "perception.jsonl")]
    assert recs == [r["index"] for r in G.read_split(SPLIT)]
    assert len(meta["sessions"]) == 4 and meta["sessions"][0]["smoke"] and meta["v6"]["ids"] == G.v6_ids(items)
    assert G.check_sums(str(cache))
    from ic022.cache import check_sha256sums
    assert check_sha256sums(str(cache))[0]
    with pytest.raises(RuntimeError):
        G.merge(str(tmp_path / "c2"), dirs[:2], SPLIT)                # incomplete shard set
    with pytest.raises(RuntimeError):
        G.merge(str(tmp_path / "c3"), dirs + [dirs[0]], SPLIT)        # duplicates
    with pytest.raises(RuntimeError):
        G.merge(str(tmp_path / "c4"), [str(sm)], SPLIT)               # smoke output is not a shard
    bad = tmp_path / "bad"
    shutil.copytree(dirs[0], bad)
    with open(bad / "perception.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(RuntimeError):
        G.merge(str(tmp_path / "c5"), [str(bad)] + dirs[1:], SPLIT)   # hash mismatch


def test_projection_math():
    meta = {"timing_mean_s": {"b1": 1.0, "detection": 1.0, "sympl": 10.0}, "setup_s": 600.0, "wall_s": 900.0,
            "v6_s": 10.0}
    pr = G.project_hours(meta)
    expect1 = (2.0 * 525 + 10.0 * 400 + 10.0 + 600.0 + 900.0) / 3600
    assert pr["1"]["projected_t4_hours_incl_smoke"] == pytest.approx(expect1)
    assert pr["3"]["projected_t4_hours_incl_smoke"] == pytest.approx(expect1 + 1200.0 / 3600)
    assert pr["1"]["within_4h_cap"] is True


def test_environment_patches(tmp_path):
    f = tmp_path / "detection.py"
    tq = "'" * 3
    f.write_text(f"x = 1\n{tq}\ncomment\n{tq}\ny = 2\n        {tq}\nz = 3\n")
    assert G.patch_unmatched_triple_quote(str(f)) == 6
    ast.parse(f.read_text())
    assert G.patch_unmatched_triple_quote(str(f)) is None
    g = tmp_path / "ms_deform_attn.py"
    g.write_text("def f(value):\n        if torch.cuda.is_available() and value.is_cuda:\n            pass\n")
    assert G.patch_gdino_pure_torch(str(g)) and "if False:" in g.read_text()
    with pytest.raises(RuntimeError):
        G.patch_gdino_pure_torch(str(g))
    ast.parse(G.P3D_SHIM)
    real = "/workspace/ic022_work/ref/sympl/sympl/vision_modules/detection.py"
    if os.path.exists(real):
        h = tmp_path / "real_detection.py"
        shutil.copy(real, h)
        with pytest.raises(SyntaxError):
            ast.parse(h.read_text())
        assert G.patch_unmatched_triple_quote(str(h)) == 367
        ast.parse(h.read_text())


def test_setup_commands_are_pinned():
    venv, vpy, cons, cmds = G.setup_commands("/w", "/usr/bin/python3")
    flat = [" ".join(c) for c in cmds]
    assert any("venv -p 3.10" in c for c in flat)
    assert any("--index-url https://download.pytorch.org/whl/cu121 torch==2.4.1 torchvision==0.19.1" in c for c in flat)
    joined = " ".join(flat)
    for pin in ("transformers==4.51.3", "accelerate==1.6.0", "qwen-vl-utils==0.0.10", "numpy==1.26.4", "-c /w/constraints.txt"):
        assert pin in joined
    assert "pytorch3d" not in joined and "detectron2" not in joined
    assert vpy == "/w/venv/bin/python"


def test_isolation_check():
    assert G.foreign_site_paths(["/w/venv/lib/python3.10/site-packages", "/w/SymPL"], ["/w/venv", "/w"]) == []
    assert G.foreign_site_paths(["/usr/local/lib/python3.11/dist-packages"], ["/w/venv"]) == \
        ["/usr/local/lib/python3.11/dist-packages"]

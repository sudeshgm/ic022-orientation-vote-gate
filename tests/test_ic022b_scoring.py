"""IC022b CPU scoring pipeline end to end on synthetic GPU outputs: merge -> label-free validation -> commit ->
dev tuning -> commit -> single test scoring, every outcome of the section 10 rule, and the step order."""
import json
import os
import subprocess
import sys

import pytest

import synth_b as S
from ic022b import analysis_b as AB
from ic022b import arms_b as A
from ic022b import constants as C
from ic022b import decision as D
from ic022b import questions as Q
from ic022b import rules as R
from ic022b import tuning_b as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(ROOT, "ic022b", "analyze_b.py")
N_TEST, N_DEV = 545, 140
FLIPS = [r["index"] for r in S.SPLIT_ROWS if r["split"] == "test" and r["category"] == Q.VTOWARD][:5]


@pytest.fixture(scope="module")
def parquet(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("pq") / "synthetic.parquet")
    S.write_parquet(p, flips=FLIPS)
    return p


@pytest.fixture(scope="module")
def items(parquet):
    import gpu_perception_b as GB
    return GB.load_items(parquet, expected_parquet_sha=None)


def setup(tmp, parquet, items, test_patterns=(), dev_patterns=(), **kw):
    tmp = str(tmp)
    repo = S.make_repo(tmp)
    pats = S.assign(S.SPLIT_ROWS, list(test_patterns), list(dev_patterns))
    shards, smoke = S.write_gpu_outputs(tmp, items, pats, **kw)
    return AB.Paths(repo, parquet, expected_parquet_sha=None), shards, smoke


def pipeline(paths, shards, smoke, monkeypatch, failed_smoke=None):
    monkeypatch.setattr(AB, "blind_test_passes", lambda: True)
    AB.merge(paths, shards, smoke, failed_smoke)
    v = AB.validate(paths)
    AB.commit_cache(paths)
    AB.tune_dev(paths)
    AB.commit_dev(paths)
    return v, AB.score_test(paths, oc_sims=200)


# ---------------------------------------------------------------- schema
def test_synthetic_records_match_the_gpu_record_schema(items):
    import gpu_perception_b as GB
    from gpu_mocks_b import MockExpertsB
    for cat in Q.CATEGORIES:
        for sp in ("dev", "test"):
            it = next(i for i in items if i["category"] == cat and i["split"] == sp)
            real = GB.perceive_item(it, MockExpertsB(), S.PROMPTS, S.MAPPING, run_sympl=(sp == "test"))
            syn = S.record(it, "X")
            assert set(syn) - {"gate_item"} == set(real), cat
            assert set(syn["orient"]) == set(real["orient"]) and set(syn["P"]) == set(real["P"])
            assert set(syn["orient"]["ref"][0]) == set(real["orient"]["ref"][0])
            assert set(syn["uga_bank"]) == set(real["uga_bank"]) and set(syn["b6"]) == set(real["b6"])
            assert (syn["b2"] is None) == (real["b2"] is None)


def test_synthetic_patterns_behave_as_designed(items):
    by = {}
    for it in items:
        by.setdefault(it["category"], it)
    for cat, it in by.items():
        g = S.GOLD[cat]
        rec = S.record(it, "X")
        assert R.uga_predict(rec, False, -1.0, "b1")[0] == g
        assert A.b3(rec, False, "b1") != g and A.b4(rec, False, "b1") != g
        rec = S.record(it, "Y")
        assert R.uga_predict(rec, False, -1.0, "b1")[0] != g and A.b4(rec, False, "b1") == g
        rec = S.record(it, "T")
        assert R.uga_predict(rec, False, -1.0, "b1")[0] != g
        ans, called, info = R.uga_predict(rec, False, 0.0, "b1")
        assert ans == g and called and info["route"] == "gate"
        rec = S.record(it, "G")
        for a in ("B3", "B4", "B5b", "B6"):
            pred, _, _ = A.predict_item(rec, it, {"swap": {}, "b6_swap": {}, "s_star": 0.0, "tau": -1.0,
                                                  "b0": {c: S.GOLD[c] if c != Q.FACING else "A"
                                                         for c in Q.CATEGORIES}}, S.PROMPTS)
            assert pred[a] == g, (cat, a)
        assert A.b1(rec, it) != g


# ---------------------------------------------------------------- arms and tuning units
def test_b6_majority_and_fallback(items):
    it = next(i for i in items if i["category"] == Q.FACING)
    rec = S.record(it, "G")
    assert A.b6_class(rec, "ref", S.PROMPTS) == ("right", [None, None, None], True)
    rec["b6"]["ref"] = ["C", "C", "toward"]
    assert A.b6_class(rec, "ref", S.PROMPTS)[:2] == ("left", ["left", "left", "toward"])
    assert A.b6(rec, False, "b1", S.PROMPTS) == "lamp"
    rec["expert_ok"] = False
    assert A.b6(rec, False, "b1", S.PROMPTS) == "b1"


def test_b2_and_b5_and_b0(items):
    fac = next(i for i in items if i["category"] == Q.FACING and i["split"] == "test")
    par = next(i for i in items if i["category"] == Q.PARALLEL and i["split"] == "test")
    ch = {"swap": {}, "b6_swap": {}, "s_star": 0.0, "tau": -1.0, "b0": {Q.FACING: "B", Q.VTOWARD: "back",
                                                                        Q.PARALLEL: "parallel", Q.SAME: "x"}}
    p, _, _ = A.predict_item(S.record(fac, "G", b2_raw="fail : no"), fac, ch, S.PROMPTS)
    assert p["B2a"] == R.B2_FAIL and p["B2b"] == p["B1"] == "lamp" and p["B0"] == "lamp"
    p, _, _ = A.predict_item(S.record(par, "G"), par, ch, S.PROMPTS)
    assert p["B2a"] == p["B2b"] == p["B1"] == p["B5a"] == "perpendicular" and p["B4"] == "parallel"
    p, _, _ = A.predict_item(S.record(par, "G"), par, dict(ch, s_star=0.6), S.PROMPTS)
    assert p["B5b"] == "perpendicular"  # det_score of the mocked detector < 0.6
    dev_fac = next(i for i in items if i["category"] == Q.FACING and i["split"] == "dev")
    p, _, _ = A.predict_item(S.record(dev_fac, "G"), dev_fac, ch, S.PROMPTS)
    assert p["B2a"] is None and p["B2b"] is None


def test_tuning_choices_on_dev(items):
    by = {i["index"]: i for i in items}
    dev = [r["index"] for r in S.SPLIT_ROWS if r["split"] == "dev"]
    gold = {i: S.GOLD[by[i]["category"]] for i in dev}
    cache = {i: S.record(by[i], "T" if k % 10 < 3 else "G") for k, i in enumerate(dev)}
    ch, curves = T.tune(cache, by, gold, dev, S.PROMPTS)
    assert ch["tau"] == 0.0 and curves["tau_dev"]["0.0"]["accuracy"] == 100.0
    assert ch["swap"] == {c: False for c in Q.CATEGORIES} and set(curves["swap_dev_accuracy_B3"]) == set(C.SWAP_CATEGORIES)
    assert ch["b0"][Q.FACING] == "A" and ch["b0"][Q.VTOWARD] == "front" and ch["s_star"] == 0.0
    # swapped geometry: B3 wrong unswapped, right swapped -> swap chosen for facing and viewpoint_towards_object
    # (viewpoint_towards_object swaps left and right: the fronts give "right", gold is "left")
    for i in dev:
        cat = by[i]["category"]
        if cat in C.SWAP_CATEGORIES:
            cache[i] = S.record(by[i], "G")
            v = S.WRONG[cat] if cat == Q.FACING else (1, 0, 0)
            for o in cache[i]["orient"]["ref"]:
                o["front"] = [float(x) for x in R.s_to_t(v)]
            if cat == Q.VTOWARD:
                gold[i] = "left"
    ch, _ = T.tune(cache, by, gold, dev, S.PROMPTS)
    assert ch["swap"][Q.FACING] and ch["swap"][Q.VTOWARD]
    assert not ch["swap"][Q.PARALLEL] and not ch["swap"][Q.SAME]
    # a call-rate cap that no tau above -1 meets
    cache = {i: S.record(by[i], "T") for i in dev}
    ch, _ = T.tune(cache, by, gold, dev, S.PROMPTS)
    assert ch["tau"] == -1.0


# ---------------------------------------------------------------- end to end, every decide() branch
def test_e2e_go(tmp_path, parquet, items, monkeypatch):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("X", 164)], [("X", 42)])
    v, r = pipeline(paths, shards, smoke, monkeypatch)
    assert v["label_free_pass"] and all(r["validity"][k]["pass"] for k in r["validity"])
    p = r["primary"]
    assert r["outcome"] == D.GO and p["n"] == N_TEST and p["arm_star"] == "B3"
    assert abs(p["M"] - 100 * 164 / N_TEST) < 1e-9 and p["C"] == 0.0 and p["ci95"][0] > 0
    assert p["se_hat"] > 0 and p["M"] >= 5.0 - 0.842 * p["se_hat"]
    assert r["choices"]["tau"] == -1.0
    # facing: UGA vs SymPL (parseable, wrong), B2b = SymPL where parseable
    f = r["facing_uga_vs_sympl"]
    assert f["n"] == 140 and f["B2a"]["accuracy"] == 0.0 and f["B2b"]["accuracy"] == 0.0
    # sensitivities
    so = r["sensitivity"]["without_overlap_test_items"]
    assert so["n"] == N_TEST - 15 and so["dropped_test_items"] == 15
    s90 = r["sensitivity"]["same_direction_90_degrees"]
    assert s90["n"] == N_TEST and set(s90["changed_predictions"]) == set(A.ALL_ARMS)
    oc = r["sensitivity"]["assumed_discordance_operating_characteristics"]
    assert set(oc["operating_characteristics_mc_by_assumed_discordance"]) == {f"{x:.2f}" for x in C.PD_ASSUMED}
    rep = r["reported"]
    assert rep["flip_twins"] == 5 and rep["flip_twin_accuracy"]["UGA"] == 100.0
    assert rep["oracle_headroom"]["fraction"] == 1.0 and rep["vlm_use_rate_per_arm"]["B1"]["all"] == 100.0
    # writers
    md = open(paths.results_md).read()
    assert "Outcome (ic022b/PREREG.md section 10): GO" in md and "multi_object_facing" in md
    js = json.load(open(paths.results_json))
    assert js["outcome"] == D.GO and len(js["predictions"]["UGA"]) == N_TEST
    dc = json.load(open(paths.dev_choices))
    assert dc["n_dev"] == N_DEV and dc["prereg_sha256"] == AB.PREREG_SHA256
    AB.commit_results(paths)
    assert AB.git_committed(paths.repo, paths.results_md)


def test_e2e_kill_upper_bound_below_delta(tmp_path, parquet, items, monkeypatch):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("Z", 82)], [])
    _, r = pipeline(paths, shards, smoke, monkeypatch)
    p = r["primary"]
    assert r["validity"]["V5"]["pass"] and p["M"] == 0.0 and p["ci95"][1] < 5.0
    assert r["outcome"] == D.KILL and "upper end" in r["clause"]


def test_e2e_kill_call_rate_above_cap(tmp_path, parquet, items, monkeypatch):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("T", 327)], [("T", 42)])
    _, r = pipeline(paths, shards, smoke, monkeypatch)
    p = r["primary"]
    assert r["choices"]["tau"] == 0.0 and p["C"] > C.CALL_RATE_CAP
    assert p["M"] > 5 and p["ci95"][0] > 0  # would be GO on accuracy alone
    assert r["outcome"] == D.KILL and "C > 40" in r["clause"]
    assert r["reported"]["gated_items"] == 327 and r["reported"]["gated_accuracy_after_query"] == 100.0
    assert r["reported"]["gated_accuracy_before_query"] == 0.0


def test_e2e_inconclusive_noise(tmp_path, parquet, items, monkeypatch):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("X", 49), ("Y", 33)], [])
    _, r = pipeline(paths, shards, smoke, monkeypatch)
    p = r["primary"]
    assert all(r["validity"][k]["pass"] for k in r["validity"])
    assert abs(p["M"] - 100 * 16 / N_TEST) < 1e-9 and p["M"] < 5.0 - 0.842 * p["se_hat"] and p["ci95"][1] >= 5.0
    assert r["outcome"] == D.INC_NOISE


def test_e2e_invalid_g0_recount(tmp_path, parquet, items, monkeypatch):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("X", 164)], [("X", 42)], smoke_raw="fail : no")
    v, r = pipeline(paths, shards, smoke, monkeypatch)
    assert not v["label_free_pass"] and not r["validity"]["G0"]["pass"]
    assert r["validity"]["G0"]["recorded"]["pass"] and r["validity"]["G0"]["recount"]["parseable"] == 0
    assert r["outcome"] == D.INC_INVALID and r["primary"]["M"] > 5


def test_e2e_invalid_v7_v6_v8(tmp_path, parquet, items, monkeypatch):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("X", 164)], [("X", 42)], b2_raw="fail : x",
                                 v6_same=8, shard_hours=1.5)
    _, r = pipeline(paths, shards, smoke, monkeypatch)
    va = r["validity"]
    assert not va["V7"]["pass"] and va["V7"]["parseable"] == 0
    assert not va["V6"]["pass"] and va["V6"]["identical"] == 8
    assert not va["V8"]["pass"] and va["V8"]["t4_hours"] > 4
    assert r["outcome"] == D.INC_INVALID
    assert r["facing_uga_vs_sympl"]["B2a"]["accuracy"] == 0.0


def test_invalid_v3_v2_and_v1_from_score_core(tmp_path, parquet, items, monkeypatch):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("X", 164)], [("X", 42)])
    monkeypatch.setattr(AB, "blind_test_passes", lambda: True)
    AB.merge(paths, shards, smoke)
    cache, meta, sm, srecs = AB.load_cache(paths.cache)
    by = {it["index"]: it for it in items}
    test = [r["index"] for r in S.SPLIT_ROWS if r["split"] == "test"]
    gold, flips = AB.load_gold(paths, test)
    choices = {"swap": {c: False for c in Q.CATEGORIES}, "b6_swap": {c: False for c in Q.CATEGORIES},
               "s_star": 0.0, "tau": -1.0, "b0": {Q.FACING: "A", Q.VTOWARD: "front", Q.PARALLEL: "parallel",
                                                  Q.SAME: "same or similar directions"}}
    inp = AB.check_inputs(paths)
    assert inp["ok"]
    args = (meta, sm, srecs, by, gold, flips, S.SPLIT_ROWS, choices, S.PROMPTS, S.MAPPING)
    ok = AB.score_core(cache, *args, inp, True, True, True, AB.overlap_test_ids(paths), oc_sims=50)
    assert ok["outcome"] == D.GO
    cut = dict(cache)
    del cut[test[3]]
    r = AB.score_core(cut, *args, inp, True, True, True, AB.overlap_test_ids(paths), oc_sims=50)
    assert not r["validity"]["V3"]["pass"] and r["outcome"] == D.INC_INVALID and r["primary"]["n"] == N_TEST - 1
    r = AB.score_core(cache, *args, inp, False, True, True, AB.overlap_test_ids(paths), oc_sims=50)
    assert not r["validity"]["V2"]["pass"] and r["outcome"] == D.INC_INVALID
    for i in test[:8]:
        cache[i] = dict(cache[i], image_source="missing", expert_ok=False)
    r = AB.score_core(cache, *args, inp, True, True, True, AB.overlap_test_ids(paths), oc_sims=50)
    assert not r["validity"]["V1"]["pass"] and r["validity"]["V1"]["missing_images"] == 8
    assert r["outcome"] == D.INC_INVALID
    r = AB.score_core(cache, *args, dict(inp, ok=False), True, True, True, AB.overlap_test_ids(paths), oc_sims=50)
    assert not r["validity"]["V1"]["inputs_ok"]


def test_v4_v5_thresholds(items):
    by = {it["index"]: it for it in items}
    test = [r["index"] for r in S.SPLIT_ROWS if r["split"] == "test"]
    cache = {i: S.record(by[i], "G") for i in test}
    assert not AB.V.v5(cache, test)["pass"]  # all unanimous
    for i in test[:55]:
        cache[i] = S.record(by[i], "Z")
    assert AB.V.v5(cache, test)["pass"] and AB.V.v4(cache, test)["pass"]
    for i in test[:219]:
        cache[i] = dict(cache[i], expert_ok=False)
    assert not AB.V.v4(cache, test)["pass"]


def test_merge_adds_failed_smoke_sessions_and_smoke_copies(tmp_path, parquet, items, monkeypatch):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("X", 164)], [("X", 42)])
    failed = os.path.join(str(tmp_path), "smoke_failed")
    os.makedirs(failed)
    open(os.path.join(failed, "perception.jsonl"), "w").close()
    json.dump({"sessions": [{"smoke": True, "status": "complete", "wall_s": 3600.0}], "gate_g0": {"pass": False}},
              open(os.path.join(failed, "run_meta.json"), "w"))
    AB.G.write_sums(failed)
    meta = AB.merge(paths, shards, smoke, failed)
    assert meta["sessions"][0]["failed_smoke_before_fix"] and len(meta["sessions"]) == 5
    assert AB.cache_sha_ok(paths.cache)
    names = [l.split()[1] for l in open(os.path.join(paths.cache, "SHA256SUMS.txt"))]
    assert names == list(AB.CACHE_FILES)
    v8 = AB.V.v8(json.load(open(os.path.join(paths.cache, "run_meta.json"))))
    assert v8["shard_sessions"] == 3 and v8["smoke_sessions"] == 2 and abs(v8["t4_hours"] - (2.4 + 1.5)) < 1e-9
    with pytest.raises(SystemExit):
        AB.merge(paths, shards, smoke)  # one merged cache only


def test_merge_refuses_failed_gate_and_incomplete_shards(tmp_path, parquet, items):
    paths, shards, smoke = setup(tmp_path, parquet, items, drop=(S.SPLIT_ROWS[0]["index"],))
    with pytest.raises(RuntimeError):
        AB.merge(paths, shards, smoke)
    m = json.load(open(os.path.join(smoke, "run_meta.json")))
    m["gate_g0"]["pass"] = False
    json.dump(m, open(os.path.join(smoke, "run_meta.json"), "w"))
    with pytest.raises(SystemExit):
        AB.merge(paths, shards[:1], smoke)


# ---------------------------------------------------------------- step order through the CLI
def cli(paths, *args, ok=True):
    r = subprocess.run([sys.executable, CLI, args[0], "--repo", paths.repo, "--parquet", paths.parquet,
                        "--expected-parquet-sha", "none", "--oc-sims", "50"] + list(args[1:]),
                       capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r


def test_cli_enforces_cache_then_dev_then_test(tmp_path, parquet, items):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("X", 164)], [("X", 42)])
    cli(paths, "tune-dev", ok=False)  # no cache
    cli(paths, "merge", "--shard-dirs", *shards, "--smoke-dir", smoke)
    v = json.loads(cli(paths, "validate").stdout)
    assert v["label_free_pass"] is True
    r = cli(paths, "tune-dev", ok=False)
    assert "committed before any accuracy" in r.stderr
    cli(paths, "score-test", ok=False)
    cli(paths, "commit-cache")
    cli(paths, "score-test", ok=False)  # dev choices absent
    cli(paths, "tune-dev")
    r = cli(paths, "score-test", ok=False)  # dev choices present but not committed
    assert "dev_choices.json must be committed" in r.stderr
    cli(paths, "tune-dev", ok=False)  # dev choices are made once
    cli(paths, "commit-dev")
    with open(paths.prereg, "a") as f:
        f.write("\n")
    assert "PREREG.md SHA-256" in cli(paths, "score-test", ok=False).stderr
    subprocess.run(["git", "-C", paths.repo, "checkout", "--", "ic022b/PREREG.md"], check=True)
    out = json.loads(cli(paths, "score-test").stdout)  # runs the real blind tests (V2)
    assert out["outcome"] == D.GO and out["arm_star"] == "B3"
    assert json.load(open(paths.results_json))["validity"]["V2"]["pass"]
    cli(paths, "score-test", ok=False)  # the test set is scored once
    cli(paths, "commit-results")
    log = subprocess.run(["git", "-C", paths.repo, "log", "--format=%s"], capture_output=True, text=True).stdout
    assert log.count("\n") == 4


def test_cli_dev_tuning_reads_dev_answers_only(tmp_path, parquet, items, monkeypatch):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("X", 164)], [("X", 42)])
    AB.merge(paths, shards, smoke)
    AB.validate(paths)
    AB.commit_cache(paths)
    seen = {}
    orig = AB.load_gold

    def spy(p, ids):
        seen["ids"] = list(ids)
        return orig(p, ids)
    monkeypatch.setattr(AB, "load_gold", spy)
    AB.tune_dev(paths)
    assert set(seen["ids"]) == {r["index"] for r in S.SPLIT_ROWS if r["split"] == "dev"}


def test_validate_is_label_free(tmp_path, parquet, items, monkeypatch):
    paths, shards, smoke = setup(tmp_path, parquet, items, [("X", 164)], [("X", 42)])
    AB.merge(paths, shards, smoke)
    monkeypatch.setattr(AB, "load_gold", lambda *a: (_ for _ in ()).throw(AssertionError("answers read")))
    import pyarrow.parquet as pq
    orig = pq.read_table

    def spy(path, columns=None, **kw):
        assert columns is not None and "answer" not in columns
        return orig(path, columns=columns, **kw)
    monkeypatch.setattr(pq, "read_table", spy)
    v = AB.validate(paths)
    assert v["label_free_pass"] and os.path.exists(paths.label_free)


def test_frozen_prereg_sha_pinned_in_scoring():
    assert AB.PREREG_SHA256 == AB.G.sha256_file(os.path.join(ROOT, "ic022b", "PREREG.md"))
    assert AB.prereg_ok(AB.Paths(ROOT, None))

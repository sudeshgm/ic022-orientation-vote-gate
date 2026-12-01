"""IC022c CPU scoring pipeline end to end on synthetic GPU outputs: every branch of PREREG.md section 10, the
validity checks, gold mapping, the cluster bootstrap and the enforced step order (ic022c/analyze_c.py)."""
import json
import os
import sys

from pathlib import Path

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ic022c"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gpu_perception as G  # noqa: E402
import synth_c as S  # noqa: E402
from ic022b.decision import decide  # noqa: E402
from ic022c import analysis_c as AC  # noqa: E402
from ic022c import analyze_c  # noqa: E402
from ic022c import arms_c as A  # noqa: E402
from ic022c import constants as C  # noqa: E402


TEST_TMP = os.environ.get("IC022C_TEST_TMP", os.path.join(os.path.dirname(ROOT), "ic022_work", "test_tmp_ic022c"))


def new_dir(tag):
    """A fresh working directory for one test (kept; nothing is removed)."""
    import tempfile
    os.makedirs(TEST_TMP, exist_ok=True)
    return tempfile.mkdtemp(prefix=tag + "_", dir=TEST_TMP)


@pytest.fixture(scope="module")
def meta():
    d = new_dir("meta")
    its, sp, vj = S.items(d)
    return its, sp, vj


def run(tmp, meta, patterns, answers=None, tamper_g0=False, **kw):
    """Repo copy + synthetic outputs; runs merge, validate, commit-cache, score-test. Returns (results, repo)."""
    its, sp, vj = meta
    tmp = str(tmp)
    os.makedirs(tmp, exist_ok=True)
    if answers is not None:
        vj = os.path.join(tmp, "v_answers.json")
        S.write_v_json(vj, answers=answers)
    repo = S.make_repo(tmp)
    smoke, shards, _ = S.make_outputs(tmp, its, patterns, **kw)
    if tamper_g0:  # recorded gate passes, the copied smoke records do not
        p = os.path.join(smoke, "perception.jsonl")
        recs = [json.loads(l) for l in open(p)]
        for r in recs:
            if r.get("gate_item"):
                r["b2"]["raw"] = "fail"
        S.write_dir(smoke, recs, json.load(open(os.path.join(smoke, "run_meta.json"))))
    common = ["--repo", repo, "--s-parquet", sp, "--v-json", vj, "--expected-s-sha", "none", "--expected-v-sha", "none"]
    assert analyze_c.main(["merge", "--shard-dirs"] + shards + ["--smoke-dir", smoke] + common) == 0
    assert analyze_c.main(["validate"] + common) == 0
    assert analyze_c.main(["commit-cache"] + common) == 0
    assert analyze_c.main(["score-test"] + common) == 0
    res = json.load(open(os.path.join(repo, "ic022c", "results", "results.json")))
    return res, repo, common


@pytest.fixture(autouse=True)
def no_recursive_pytest(monkeypatch):
    monkeypatch.setattr(AC, "blind_test_passes", lambda: True)


def ids(meta):
    return [it["index"] for it in meta[0]]


def test_synthetic_arms_behave_as_designed(meta):
    its = meta[0]
    by = {}
    for it in its:
        by.setdefault(it["category"], it)
    choices = json.load(open(os.path.join(ROOT, "ic022c", "fixed_choices.json")))
    for c, it in by.items():
        gold = it["options"][0]
        p, called, _ = A.predict_item(S.record(it, "X"), it, choices, S.PROMPTS)
        assert p["UGA"] == gold and p["B3"] != gold and p["B4"] != gold and p["B6"] == p["B3"] and not called
        assert p["B0"] == gold and p["B1"] != gold and p["B5b"] == p["B4"]
        assert p["B5a"] == (p["B1"] if c in C.B5A_TO_VLM else p["B4"])
        p, called, _ = A.predict_item(S.record(it, "F", b1_right=True), it, choices, S.PROMPTS)
        assert called and p["UGA"] == p["B3"] == p["B1"] == gold


def test_b6_majority_vote(meta):
    it = next(x for x in meta[0] if x["category"] == C.FRONT)
    rec = S.record(it, "Y")  # crop 0 good: the fallback would be right
    rec["b6"] = {"ref": ["B", "(B)", "away"]}  # majority 'away' = (0, 0, -1): behind
    assert A.b6(rec, "x", S.PROMPTS) == "behind"
    with pytest.raises(ValueError):
        A.predict_item(rec, it, {"swap": {C.FRONT: True}, "b6_swap": {}, "s_star": 0.0, "tau": -1.0}, S.PROMPTS)


def test_gold_option_mapping():
    o = ["left", "front", "back", "right"]
    assert AC.gold_option("A", o) == "left" and AC.gold_option("B. front", o) == "front"
    assert AC.gold_option("(C) back", o) == "back" and AC.gold_option("Right", o) == "right"
    assert AC.gold_option("E", o) is None and AC.gold_option("", o) is None and AC.gold_option(None, o) is None
    assert AC.gold_option("D", ["a", "b"]) is None


def test_cluster_bootstrap_properties():
    rng = np.random.default_rng(1)
    cu, cs = rng.integers(0, 2, 400), rng.integers(0, 2, 400)
    lo, hi, d = AC.cluster_bootstrap_diff(cu, cs, [str(i) for i in range(400)])
    lo2, hi2, d2 = AC.cluster_bootstrap_diff(cu, cs, [str(i) for i in range(400)])
    assert (lo, hi) == (lo2, hi2) and len(d) == C.BOOT_DRAWS
    m = 100 * (cu.mean() - cs.mean())
    assert lo < m < hi and abs(np.mean(d) - m) < 0.5
    # perfectly correlated pairs of items: the clustered SD exceeds the singleton SD
    cu2, cs2 = np.repeat(cu, 2), np.repeat(cs, 2)
    _, _, dc = AC.cluster_bootstrap_diff(cu2, cs2, [str(i // 2) for i in range(800)])
    _, _, di = AC.cluster_bootstrap_diff(cu2, cs2, [str(i) for i in range(800)])
    assert np.std(dc) > 1.3 * np.std(di)


def test_decide_branches_delta3():
    ok = {k: {"pass": True} for k in ("G0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8")}
    assert decide(ok, 4.0, 10.0, 1.0, 7.0, 1.5, delta=3.0)[0] == "GO"
    assert decide(ok, 2.0, 10.0, 0.1, 3.9, 1.0, delta=3.0)[0] == "INCONCLUSIVE (noise)"  # bar 2.16 > M
    assert decide(ok, 2.2, 10.0, 0.1, 4.3, 1.0, delta=3.0)[0] == "GO"
    assert decide(ok, 0.0, 10.0, -2.0, 2.9, 1.0, delta=3.0)[0] == "KILL"
    assert decide(ok, 8.0, 41.0, 5.0, 11.0, 1.0, delta=3.0)[0] == "KILL"
    bad = dict(ok, V7={"pass": False})
    assert decide(bad, 8.0, 10.0, 5.0, 11.0, 1.0, delta=3.0)[0] == "INCONCLUSIVE (invalid)"


def test_e2e_go(meta):
    tmp_path = Path(new_dir("e2e_go"))
    res, repo, common = run(tmp_path, meta, S.spread(ids(meta), 121, 40))
    p = res["primary"]
    assert res["outcome"] == "GO", res["clause"]
    assert p["arm_star"] == "B3" and p["M"] == pytest.approx(100 * 81 / 1012) and p["C"] == 0.0
    assert p["clustered_bootstrap"] and p["ci95"][0] > 0
    assert all(v["pass"] for v in res["validity"].values()), res["validity"]
    assert res["n_scored"] == 1012 and set(res["sensitivity"]) == {
        "S", "V", "S_common", "S_uncommon", "item_level_bootstrap", "same_direction_90_degrees"}
    assert res["sympl_mapped_uga_vs_sympl"]["n"] == 190
    assert analyze_c.main(["commit-results"] + common) == 0
    with pytest.raises(SystemExit):
        analyze_c.main(["score-test"] + common)  # scored once
    md = open(os.path.join(repo, "ic022c", "RESULTS.md")).read()
    assert "**Outcome (ic022c/PREREG.md section 10): GO.**" in md


def test_e2e_kill_upper_end_below_delta(meta):
    tmp_path = Path(new_dir("e2e_kill_upper_end_b"))
    res, _, _ = run(tmp_path, meta, S.spread(ids(meta), 51, 51))
    assert res["outcome"] == "KILL" and res["primary"]["ci95"][1] < 3.0, res["clause"]


def test_e2e_inconclusive_noise(meta):
    tmp_path = Path(new_dir("e2e_inconclusive_noi"))
    res, _, _ = run(tmp_path, meta, S.spread(ids(meta), 70, 51))
    p = res["primary"]
    assert res["outcome"] == "INCONCLUSIVE (noise)", res["clause"]
    assert p["ci95"][1] >= 3.0 and p["M"] < p["go_bar_on_M"]


def test_e2e_invalid_g0_recount(meta):
    tmp_path = Path(new_dir("e2e_invalid_g0_recou"))
    res, _, _ = run(tmp_path, meta, S.spread(ids(meta), 121, 40), tamper_g0=True)
    assert res["outcome"] == "INCONCLUSIVE (invalid)" and not res["validity"]["G0"]["pass"]
    assert res["validity"]["G0"]["recorded"]["pass"]


def test_e2e_invalid_v6_v7_v8(meta):
    tmp_path = Path(new_dir("e2e_invalid_v6_v7_v8"))
    res, _, _ = run(tmp_path, meta, S.spread(ids(meta), 121, 40), sympl_fail=True, v6_same=False, hours=5.0)
    v = res["validity"]
    assert res["outcome"] == "INCONCLUSIVE (invalid)"
    assert not v["V6"]["pass"] and not v["V7"]["pass"] and not v["V8"]["pass"]
    assert "BLOCKED-ON compute" in res["clause"]


def test_e2e_invalid_v4_when_expert_failures_exceed_40_percent(meta):
    tmp_path = Path(new_dir("e2e_invalid_v4_when_"))
    res, _, _ = run(tmp_path, meta, S.spread(ids(meta), 121, 40, 420))
    assert res["outcome"] == "INCONCLUSIVE (invalid)" and not res["validity"]["V4"]["pass"]
    assert res["primary"]["C"] > 40.0


def test_e2e_gold_unmapped_and_missing_images(meta):
    tmp_path = Path(new_dir("e2e_gold_unmapped_an"))
    v_ids = [i for i in ids(meta) if i.startswith("VS")]
    res, _, _ = run(tmp_path / "a", meta, S.spread(ids(meta), 121, 40), answers={i: "Z" for i in v_ids[:5]})
    assert res["n_scored"] == 1007 and len(res["gold_unmapped"]) == 5 and res["validity"]["V1"]["pass"]
    assert res["outcome"] == "GO"
    res, _, _ = run(tmp_path / "b", meta, S.spread(ids(meta), 121, 40), answers={i: "Z" for i in v_ids[:11]})
    assert not res["validity"]["V1"]["pass"] and res["outcome"] == "INCONCLUSIVE (invalid)"
    res, _, _ = run(tmp_path / "c", meta, S.spread(ids(meta), 121, 40), missing=set(v_ids[:11]))
    assert res["validity"]["V1"]["missing_images"] == 11 and not res["validity"]["V1"]["pass"]


def test_cli_enforces_order(meta):
    tmp_path = Path(new_dir("cli_enforces_order"))
    its, sp, vj = meta
    repo = S.make_repo(str(tmp_path))
    smoke, shards, _ = S.make_outputs(str(tmp_path), its, S.spread(ids(meta), 121, 40))
    common = ["--repo", repo, "--s-parquet", sp, "--v-json", vj, "--expected-s-sha", "none", "--expected-v-sha", "none"]
    with pytest.raises(SystemExit):
        analyze_c.main(["score-test"] + common)  # PREREG ok, but no cache committed
    with pytest.raises(SystemExit):
        analyze_c.main(["merge", "--smoke-dir", smoke] + common)  # no shard dirs
    assert analyze_c.main(["merge", "--shard-dirs"] + shards + ["--smoke-dir", smoke] + common) == 0
    with pytest.raises(SystemExit):
        analyze_c.main(["merge", "--shard-dirs"] + shards + ["--smoke-dir", smoke] + common)  # merged once
    with pytest.raises(SystemExit):
        analyze_c.main(["commit-cache"] + common)  # validate first
    with pytest.raises(SystemExit):
        analyze_c.main(["validate", "--repo", repo])  # metadata required
    assert analyze_c.main(["validate"] + common) == 0
    with pytest.raises(SystemExit):
        analyze_c.main(["score-test"] + common)  # cache not committed yet
    with pytest.raises(SystemExit):
        analyze_c.main(["commit-results"] + common)
    # a changed PREREG blocks scoring
    assert analyze_c.main(["commit-cache"] + common) == 0
    with open(os.path.join(repo, "ic022c", "PREREG.md"), "a") as f:
        f.write("\nedit\n")
    with pytest.raises(SystemExit):
        analyze_c.main(["score-test"] + common)


def test_merge_refuses_failed_gate(meta):
    tmp_path = Path(new_dir("merge_refuses_failed"))
    its, sp, vj = meta
    repo = S.make_repo(str(tmp_path))
    smoke, shards, _ = S.make_outputs(str(tmp_path), its, {}, g0_sympl_ok=False)
    common = ["--repo", repo, "--s-parquet", sp, "--v-json", vj, "--expected-s-sha", "none", "--expected-v-sha", "none"]
    with pytest.raises(SystemExit):
        analyze_c.main(["merge", "--shard-dirs"] + shards + ["--smoke-dir", smoke] + common)


def test_merge_three_shards_and_failed_smoke(meta):
    tmp_path = Path(new_dir("merge_three_shards_a"))
    its, sp, vj = meta
    repo = S.make_repo(str(tmp_path / "r"))
    smoke, shards, _ = S.make_outputs(str(tmp_path / "o"), its, {}, n_shards=3)
    failed, _, _ = S.make_outputs(str(tmp_path / "f"), its, {}, g0_sympl_ok=False)
    paths = AC.Paths(repo, sp, vj, s_sha=None, v_sha=None)
    m = AC.merge(paths, shards, smoke, failed_smoke_dir=failed)
    assert sum(1 for s in m["sessions"] if s.get("failed_smoke_before_fix")) == 1
    assert len([s for s in m["sessions"] if not s.get("smoke")]) == 3
    assert G.check_sums(paths.cache) and AC.cache_sha_ok(paths.cache)


def test_validate_is_label_free(meta, monkeypatch):
    tmp_path = Path(new_dir("validate_is_label_fr"))
    its, sp, vj = meta
    repo = S.make_repo(str(tmp_path))
    smoke, shards, _ = S.make_outputs(str(tmp_path), its, S.spread(ids(meta), 121, 40))
    paths = AC.Paths(repo, sp, vj, s_sha=None, v_sha=None)
    AC.merge(paths, shards, smoke)
    import pyarrow.parquet as pq
    real = pq.read_table

    def guard(path, columns=None, **k):
        assert columns is not None and "answer" not in columns
        return real(path, columns=columns, **k)
    monkeypatch.setattr(pq, "read_table", guard)
    monkeypatch.setattr(AC, "load_gold", lambda *a, **k: (_ for _ in ()).throw(AssertionError("gold read")))
    v = AC.validate(paths)
    assert v["label_free_pass"] and v["inputs"]["counts_ok"]


def test_scoring_pins_the_frozen_prereg():
    import hashlib
    p = os.path.join(ROOT, "ic022c", "PREREG.md")
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == AC.PREREG_SHA256

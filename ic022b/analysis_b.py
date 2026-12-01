"""IC022b CPU pipeline: merge -> label-free validation -> dev tuning -> single test scoring
(PREREG.md sections 7-11; addendum A1). Entry point: ic022b/analyze_b.py."""
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.dirname(HERE)
for _p in (CODE_ROOT, HERE, os.path.join(CODE_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gpu_perception as G  # noqa: E402
import gpu_perception_b as GB  # noqa: E402
from ic022.analysis import git_committed  # noqa: E402
from ic022.stats import bootstrap_diff, correct_vector  # noqa: E402

from . import arms_b as A  # noqa: E402
from . import constants as C  # noqa: E402
from . import power as PW  # noqa: E402
from . import rules as R  # noqa: E402
from . import validity_b as V  # noqa: E402
from .decision import decide  # noqa: E402
from .questions import CATEGORIES, FACING, VTOWARD, load_mapping  # noqa: E402
from .tuning_b import tune  # noqa: E402

PREREG_SHA256 = "2fdc6497d0995dcb64ec4fcad97cc5bcf38c4c07f09bd80a7a27297b31043a0a"
CACHE_FILES = ("perception.jsonl", "run_meta.json", "smoke_run_meta.json", "smoke_perception.jsonl")
N_TOTAL, N_DEV, N_TEST = 685, 140, 545
FLIP = {VTOWARD: {"left": "right", "right": "left"}}  # addendum A1.6; other answers unchanged


class Paths:
    def __init__(self, repo, parquet, expected_parquet_sha=C.PARQUET_SHA256):
        self.repo = os.path.abspath(repo)
        self.b = os.path.join(self.repo, "ic022b")
        self.parquet = parquet
        self.expected_parquet_sha = expected_parquet_sha
        self.split = os.path.join(self.b, "split.csv")
        self.prompts = os.path.join(self.b, "prompts.json")
        self.mapping = os.path.join(self.b, "sympl_mapping.json")
        self.overlap = os.path.join(self.b, "image_overlap_ids.csv")
        self.inputs = os.path.join(self.b, "INPUTS.sha256")
        self.prereg = os.path.join(self.b, "PREREG.md")
        self.githash = os.path.join(self.b, "PREREG.githash")
        self.cache = os.path.join(self.b, "cache")
        self.results = os.path.join(self.b, "results")
        self.label_free = os.path.join(self.results, "label_free_checks.json")
        self.dev_choices = os.path.join(self.results, "dev_choices.json")
        self.results_json = os.path.join(self.results, "results.json")
        self.results_md = os.path.join(self.b, "RESULTS.md")


# ---------------------------------------------------------------- inputs
def prereg_ok(paths):
    sha = G.sha256_file(paths.prereg)
    rec = dict(l.split(None, 1) for l in open(paths.githash) if l.strip()) if os.path.exists(paths.githash) else {}
    return sha == PREREG_SHA256 and rec.get("prereg_sha256", "").split()[:1] == [sha]


def check_inputs(paths):
    """Hashes (parquet, INPUTS.sha256 entries) and split counts; label-free."""
    out = {"parquet_sha256": G.sha256_file(paths.parquet)}
    out["parquet_sha_ok"] = paths.expected_parquet_sha is None or out["parquet_sha256"] == paths.expected_parquet_sha
    want = dict(reversed(l.split()) for l in open(paths.inputs) if l.strip())
    out["files"] = {n: {"want": h, "got": G.sha256_file(os.path.join(paths.b, n))} for n, h in want.items()}
    out["files_ok"] = set(want) == {"split.csv", "prompts.json", "sympl_mapping.json", "image_overlap_ids.csv"} and all(
        v["want"] == v["got"] for v in out["files"].values())
    rows = list(csv.DictReader(open(paths.split)))
    out["n_total"] = len(rows)
    out["n_dev"] = sum(r["split"] == "dev" for r in rows)
    out["n_test"] = sum(r["split"] == "test" for r in rows)
    out["per_category"] = {c: {s: sum(r["category"] == c and r["split"] == s for r in rows) for s in ("dev", "test")}
                           for c in CATEGORIES}
    out["counts_ok"] = (out["n_total"], out["n_dev"], out["n_test"]) == (N_TOTAL, N_DEV, N_TEST)
    out["ok"] = out["parquet_sha_ok"] and out["files_ok"] and out["counts_ok"]
    return out


def load_items_blind(paths):
    """Items without answers (for the label-free steps)."""
    its = GB.load_items(paths.parquet, paths.split, expected_parquet_sha=paths.expected_parquet_sha)
    return {it["index"]: it for it in its}, list(csv.DictReader(open(paths.split)))


def load_gold(paths, ids):
    """Gold option text for ids only (dev ids at tuning, test ids at scoring), and flip-twin gold."""
    import pyarrow.parquet as pq
    rows = {str(r["index"]): r for r in pq.read_table(paths.parquet).to_pylist()}
    gold, flips = {}, {}
    for i in ids:
        r = rows[i]
        opts = [r[k] for k in "ABCD" if isinstance(r.get(k), str) and r[k] and r[k].lower() != "nan"]
        gold[i] = opts["ABCD".index(r["answer"])]
        f = rows.get(i + "-flip")
        if f is not None:
            fo = [f[k] for k in "ABCD" if isinstance(f.get(k), str) and f[k] and f[k].lower() != "nan"]
            flips[i] = fo["ABCD".index(f["answer"])]
    return gold, flips


def load_cache(cache_dir):
    recs = {}
    for line in open(os.path.join(cache_dir, "perception.jsonl")):
        if line.strip():
            r = json.loads(line)
            recs[r["index"]] = r
    meta = json.load(open(os.path.join(cache_dir, "run_meta.json")))
    sm_path = os.path.join(cache_dir, "smoke_run_meta.json")
    sp_path = os.path.join(cache_dir, "smoke_perception.jsonl")
    smoke_meta = json.load(open(sm_path)) if os.path.exists(sm_path) else None
    smoke_recs = [json.loads(l) for l in open(sp_path) if l.strip()] if os.path.exists(sp_path) else None
    return recs, meta, smoke_meta, smoke_recs


def cache_sha_ok(cache_dir):
    p = os.path.join(cache_dir, "SHA256SUMS.txt")
    if not os.path.exists(p):
        return False
    listed = {l.split()[1]: l.split()[0] for l in open(p) if len(l.split()) == 2}
    return all(n in listed for n in CACHE_FILES) and all(
        os.path.exists(os.path.join(cache_dir, n)) and G.sha256_file(os.path.join(cache_dir, n)) == h
        for n, h in listed.items())


def cache_committed(paths):
    return all(git_committed(paths.repo, os.path.join(paths.cache, n)) for n in CACHE_FILES + ("SHA256SUMS.txt",))


def blind_test_passes():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        os.path.join(CODE_ROOT, "tests", "test_ic022b.py"), "-k", "answer"],
                       cwd=CODE_ROOT, capture_output=True, text=True)
    return r.returncode == 0


def overlap_test_ids(paths):
    return [r["index"] for r in csv.DictReader(open(paths.overlap)) if r["split"] == "test"]


# ---------------------------------------------------------------- step 1: merge (label-free)
def merge(paths, shard_dirs, smoke_dir, failed_smoke_dir=None):
    sm = json.load(open(os.path.join(smoke_dir, "run_meta.json")))
    if not (sm.get("gate_g0") or {}).get("pass"):
        raise SystemExit(f"gate G0 not passed in {smoke_dir}: {sm.get('gate_g0')}")
    if os.path.exists(os.path.join(paths.cache, "perception.jsonl")):
        raise SystemExit(f"{paths.cache} already holds a merged cache")
    meta = G.merge(paths.cache, shard_dirs, paths.split, smoke_dir=smoke_dir)
    if failed_smoke_dir:
        if not G.check_sums(failed_smoke_dir):
            raise SystemExit("SHA256SUMS mismatch in the failed smoke output")
        fm = json.load(open(os.path.join(failed_smoke_dir, "run_meta.json")))
        meta["sessions"] = [dict(s, smoke=True, failed_smoke_before_fix=True) for s in fm["sessions"]] + meta["sessions"]
        meta["total_wall_s"] = sum(float(s.get("wall_s", 0)) for s in meta["sessions"])
        with open(os.path.join(paths.cache, "run_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True, default=str)
    shutil.copyfile(os.path.join(smoke_dir, "run_meta.json"), os.path.join(paths.cache, "smoke_run_meta.json"))
    shutil.copyfile(os.path.join(smoke_dir, "perception.jsonl"), os.path.join(paths.cache, "smoke_perception.jsonl"))
    G.write_sums(paths.cache, names=CACHE_FILES)
    return meta


# ---------------------------------------------------------------- step 2: label-free validation
def validate(paths, write=True):
    items, split_rows = load_items_blind(paths)
    cache, meta, smoke_meta, smoke_recs = load_cache(paths.cache)
    ids_all = [r["index"] for r in split_rows]
    test = [r["index"] for r in split_rows if r["split"] == "test"]
    inp = check_inputs(paths)
    out = {"prereg_ok": prereg_ok(paths), "inputs": inp, "cache_sha256_ok": cache_sha_ok(paths.cache),
           "cache_sha256": {n: G.sha256_file(os.path.join(paths.cache, n)) for n in CACHE_FILES
                            if os.path.exists(os.path.join(paths.cache, n))},
           "records": len(cache), "all_items_present": all(i in cache for i in ids_all),
           "G0": V.g0(smoke_meta, smoke_recs, items, load_mapping(paths.mapping)),
           "V1": V.v1(inp, cache, ids_all), "V8": V.v8(meta)}
    if all(i in cache for i in test):
        out["V4"], out["V5"] = V.v4(cache, test), V.v5(cache, test)
        out["V6"], out["V7"] = V.v6(cache, meta, items, split_rows), V.v7(cache, test, items)
    checks = ("G0", "V1", "V4", "V5", "V6", "V7", "V8")
    out["label_free_pass"] = (out["prereg_ok"] and out["cache_sha256_ok"] and out["all_items_present"]
                              and all(out.get(k, {}).get("pass") for k in checks))
    if write:
        os.makedirs(paths.results, exist_ok=True)
        with open(paths.label_free, "w") as f:
            json.dump(out, f, indent=2, sort_keys=True, default=str)
    return out


def git_commit(paths, files, message):
    rel = [os.path.relpath(p, paths.repo) for p in files]
    subprocess.run(["git", "-C", paths.repo, "add", "--"] + rel, check=True)
    subprocess.run(["git", "-C", paths.repo, "commit", "-q", "-m", message, "--"] + rel, check=True)
    return subprocess.run(["git", "-C", paths.repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def commit_cache(paths):
    if not os.path.exists(paths.label_free):
        raise SystemExit("run validate first")
    if not cache_sha_ok(paths.cache):
        raise SystemExit("cache SHA256SUMS mismatch")
    files = [os.path.join(paths.cache, n) for n in CACHE_FILES + ("SHA256SUMS.txt",)] + [paths.label_free]
    return git_commit(paths, files, "Add the IC022b perception cache with SHA-256 and the label-free validity checks, "
                                    "before any accuracy is computed.")


# ---------------------------------------------------------------- step 3: dev tuning
def _require(cond, msg):
    if not cond:
        raise SystemExit(msg)


def tune_dev(paths):
    _require(prereg_ok(paths), "ic022b/PREREG.md SHA-256 does not match ic022b/PREREG.githash and the frozen value")
    _require(check_inputs(paths)["ok"], "input check failed")
    _require(not os.path.exists(paths.dev_choices), "dev_choices.json exists; dev choices are made once")
    _require(cache_sha_ok(paths.cache), "cache SHA256SUMS mismatch")
    _require(cache_committed(paths) and git_committed(paths.repo, paths.label_free),
             "the cache and label_free_checks.json must be committed before any accuracy is computed")
    items, split_rows = load_items_blind(paths)
    cache, _, _, _ = load_cache(paths.cache)
    dev = [r["index"] for r in split_rows if r["split"] == "dev"]
    gold_dev, _ = load_gold(paths, dev)  # dev answers only
    choices, curves = tune(cache, items, gold_dev, dev, json.load(open(paths.prompts)))
    doc = {"choices": choices, "dev_curves": curves, "n_dev": len(dev), "prereg_sha256": PREREG_SHA256,
           "cache_sha256": G.sha256_file(os.path.join(paths.cache, "perception.jsonl"))}
    os.makedirs(paths.results, exist_ok=True)
    with open(paths.dev_choices, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
    return doc


def commit_dev(paths):
    _require(os.path.exists(paths.dev_choices), "run tune-dev first")
    return git_commit(paths, [paths.dev_choices], "Add IC022b dev choices (swaps, B6 swaps, s*, tau, B0 classes), "
                                                  "chosen on dev only, before any test number is computed.")


# ---------------------------------------------------------------- step 4: test scoring
def contrast(preds, calls, gold, ids, validity):
    """arm* (one over ids), M, C, [lo, hi], SE_hat and the section 10 outcome on ids."""
    n = len(ids)
    nc = {a: int(correct_vector(preds[a], gold, ids).sum()) for a in A.ALL_ARMS}
    arm_star = max(C.BINDING_ARMS, key=lambda a: (nc[a], -C.BINDING_ARMS.index(a)))
    M = 100.0 * (nc["UGA"] - nc[arm_star]) / n
    C_rate = 100.0 * sum(1 for i in ids if calls[i]) / n
    cu, cs = correct_vector(preds["UGA"], gold, ids), correct_vector(preds[arm_star], gold, ids)
    lo, hi, draws = bootstrap_diff(cu, cs, draws=C.BOOT_DRAWS, seed=C.BOOT_SEED)
    se = float(np.std(draws))  # addendum A1.3
    outcome, clause = decide(validity, M, C_rate, lo, hi, se)
    disc = float(np.mean(cu != cs))
    return {"n": n, "n_correct": nc, "accuracy": {a: 100.0 * nc[a] / n for a in A.ALL_ARMS}, "arm_star": arm_star,
            "M": M, "C": C_rate, "ci95": [lo, hi], "se_hat": se, "go_bar_on_M": C.DELTA - C.Z_POWER * se,
            "observed_discordance": disc, "outcome": outcome, "clause": clause}


def _per_cat(fn, ids, cache):
    return {c: fn([i for i in ids if cache[i]["category"] == c]) for c in CATEGORIES}


def score_core(cache, meta, smoke_meta, smoke_recs, items, gold, flips, split_rows, choices, prompts, mapping,
               input_check, blind_ok, sha_ok, committed, overlap_test, oc_sims=20000):
    test = [r["index"] for r in split_rows if r["split"] == "test"]
    ids_all = [r["index"] for r in split_rows]
    present = [i for i in test if i in cache]
    preds, calls, infos = A.all_predictions(cache, items, present, choices, prompts)
    validity = {"G0": V.g0(smoke_meta, smoke_recs, items, mapping), "V1": V.v1(input_check, cache, ids_all),
                "V2": V.v2(blind_ok, sha_ok, committed), "V3": V.v3(preds, test, cache, A.ALL_ARMS)}
    if len(present) == len(test):
        validity["V4"], validity["V5"] = V.v4(cache, test), V.v5(cache, test)
        validity["V6"], validity["V7"] = V.v6(cache, meta, items, split_rows), V.v7(cache, test, items)
    else:
        for k in ("V4", "V5", "V6", "V7"):
            validity[k] = {"pass": False, "reason": "test items missing from the cache"}
    validity["V8"] = V.v8(meta)
    ids = present if present else test
    if not present:
        raise SystemExit("no test item in the cache")
    prim = contrast(preds, calls, gold, ids, validity)
    acc_fn = lambda a: (lambda sub: 100.0 * int(correct_vector(preds[a], gold, sub).sum()) / len(sub) if sub else None)  # noqa: E731
    per_cat = {a: _per_cat(acc_fn(a), ids, cache) for a in A.ALL_ARMS}
    call_cat = _per_cat(lambda sub: 100.0 * sum(calls[i] for i in sub) / len(sub) if sub else None, ids, cache)
    cu = correct_vector(preds["UGA"], gold, ids)
    diffs = {}
    for a in A.ALL_ARMS:
        if a != "UGA":
            lo2, hi2, _ = bootstrap_diff(cu, correct_vector(preds[a], gold, ids))
            diffs[a] = {"diff": prim["accuracy"]["UGA"] - prim["accuracy"][a], "ci95": [lo2, hi2]}
    # UGA vs B2a / B2b on facing
    fac = [i for i in ids if cache[i]["category"] == FACING]
    facing = {"n": len(fac)}
    if fac:
        cuf = correct_vector(preds["UGA"], gold, fac)
        facing["UGA_accuracy"] = 100.0 * cuf.mean()
        for a in ("B2a", "B2b"):
            ca = correct_vector(preds[a], gold, fac)
            lo2, hi2, d = bootstrap_diff(cuf, ca)
            facing[a] = {"accuracy": 100.0 * ca.mean(), "uga_minus": 100.0 * (cuf.mean() - ca.mean()),
                         "ci95": [lo2, hi2], "se_hat": float(np.std(d))}
    # sensitivities (addendum A1.4)
    keep = [i for i in ids if i not in set(overlap_test)]
    sens_overlap = contrast(preds, calls, gold, keep, validity)
    sens_overlap["dropped_test_items"] = len(ids) - len(keep)
    p90, c90, _ = A.all_predictions(cache, items, ids, choices, prompts, same_deg=C.SAME_DIR_DEG_SENSITIVITY)
    sens_90 = contrast(p90, c90, gold, ids, validity)
    sens_90["changed_predictions"] = {a: sum(p90[a][i] != preds[a][i] for i in ids) for a in A.ALL_ARMS}
    oc = PW.report(oc_sims)
    # reported only
    hist, oracle, n_ok = Counter(), 0, 0
    for i in ids:
        r = cache[i]
        if r.get("expert_ok"):
            n_ok += 1
            _, answers, _ = R.rule_answers(r, bool(choices["swap"].get(r["category"], False)))
            hist[f"{r['category']}:{R.margin(answers, C.K_HYP[r['category']]):.4f}"] += 1
            oracle += gold[i] in answers
    gated = [i for i in ids if infos[i].get("route") == "gate"]
    flip_ids = [i for i in ids if i in flips]
    flip_acc = {}
    for a in A.ALL_ARMS:
        ok = sum(1 for i in flip_ids if preds[a][i] is not None and
                 FLIP.get(cache[i]["category"], {}).get(preds[a][i], preds[a][i]) == flips[i])
        flip_acc[a] = 100.0 * ok / len(flip_ids) if flip_ids else None

    def uses(a, i):
        r = cache[i]
        ok = bool(r.get("expert_ok"))
        if a == "B0":
            return False
        if a in ("B1", "B2a", "B2b", "B6"):
            return True
        if a in ("B3", "B4"):
            return not ok
        if a == "B5a":
            return (not ok) or r["category"] in C.B5A_TO_VLM
        if a == "B5b":
            return (not ok) or A.det_score(r) < choices["s_star"]
        return bool(calls[i])
    use_rate = {a: dict(all=100.0 * sum(uses(a, i) for i in ids) / len(ids),
                        **_per_cat(lambda sub, a=a: 100.0 * sum(uses(a, i) for i in sub) / len(sub) if sub else None,
                                   ids, cache)) for a in A.ALL_ARMS}
    stage = Counter()
    for r in cache.values():
        for k, v in (r.get("timing") or {}).items():
            stage[k] += float(v)
    return {
        "outcome": prim["outcome"], "clause": prim["clause"], "primary": prim, "validity": validity,
        "choices": choices, "per_category_accuracy": per_cat, "uga_call_rate_per_category": call_cat,
        "facing_uga_vs_sympl": facing,
        "sensitivity": {"without_overlap_test_items": sens_overlap, "same_direction_90_degrees": sens_90,
                        "assumed_discordance_operating_characteristics": oc},
        "reported": {"uga_minus_arm": diffs, "margin_histogram_expert_ok_test": dict(sorted(hist.items())),
                     "oracle_headroom": {"expert_ok": n_ok, "gold_among_hypotheses": oracle,
                                         "fraction": oracle / n_ok if n_ok else None},
                     "gated_items": len(gated),
                     "gated_accuracy_before_query": 100.0 * sum(infos[i]["pre_query"] == gold[i] for i in gated) / len(gated) if gated else None,
                     "gated_accuracy_after_query": 100.0 * sum(preds["UGA"][i] == gold[i] for i in gated) / len(gated) if gated else None,
                     "flip_twins": len(flip_ids), "flip_twin_accuracy": flip_acc,
                     "vlm_use_rate_per_arm": use_rate, "gpu_seconds_per_stage": dict(stage)},
        "n_test": len(test), "predictions": {a: {i: preds[a][i] for i in ids} for a in A.ALL_ARMS},
    }


def score_test(paths, oc_sims=20000):
    _require(prereg_ok(paths), "ic022b/PREREG.md SHA-256 does not match ic022b/PREREG.githash and the frozen value")
    _require(not os.path.exists(paths.results_json), "results.json exists; the test set is scored once")
    _require(os.path.exists(paths.dev_choices) and git_committed(paths.repo, paths.dev_choices),
             "ic022b/results/dev_choices.json must be committed before any test number is computed")
    _require(cache_committed(paths), "the cache must be committed before any accuracy is computed")
    dev_doc = json.load(open(paths.dev_choices))
    choices = dev_doc["choices"]
    inp = check_inputs(paths)
    items, split_rows = load_items_blind(paths)
    cache, meta, smoke_meta, smoke_recs = load_cache(paths.cache)
    test = [r["index"] for r in split_rows if r["split"] == "test"]
    gold, flips = load_gold(paths, test)
    res = score_core(cache, meta, smoke_meta, smoke_recs, items, gold, flips, split_rows, choices,
                     json.load(open(paths.prompts)), load_mapping(paths.mapping), inp, blind_test_passes(),
                     cache_sha_ok(paths.cache), cache_committed(paths), overlap_test_ids(paths), oc_sims=oc_sims)
    res["inputs"], res["prereg_sha256"], res["dev_curves"] = inp, PREREG_SHA256, dev_doc["dev_curves"]
    os.makedirs(paths.results, exist_ok=True)
    with open(paths.results_json, "w") as f:
        json.dump(res, f, indent=2, sort_keys=True, default=str)
    with open(paths.results_md, "w") as f:
        f.write(results_markdown(res))
    return res


def commit_results(paths):
    _require(os.path.exists(paths.results_json) and os.path.exists(paths.results_md), "run score-test first")
    return git_commit(paths, [paths.results_json, paths.results_md],
                      "Add IC022b RESULTS.md and results/results.json: single test scoring under PREREG.md section 10.")


# ---------------------------------------------------------------- writers
def _fmt(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def results_markdown(res):
    p = res["primary"]
    lo, hi = p["ci95"]
    L = ["# IC022b results", "", f"**Outcome (ic022b/PREREG.md section 10): {p['outcome']}.** Clause: {p['clause']}.", "",
         f"- UGA test accuracy {p['accuracy']['UGA']:.2f}%; arm* = {p['arm_star']} {p['accuracy'][p['arm_star']]:.2f}% "
         f"(one arm* over all {p['n']} test items); M = {p['M']:+.2f} points.",
         f"- Paired bootstrap (10,000 draws, seed 0): 95% interval [{lo:+.2f}, {hi:+.2f}] points; SE_hat = {p['se_hat']:.3f}; "
         f"GO bar on M = 5.0 - 0.842 x SE_hat = {p['go_bar_on_M']:+.2f}.",
         f"- UGA VLM call rate C = {p['C']:.2f}%. Observed discordance with arm* = {p['observed_discordance']:.4f}.",
         f"- Dev choices: tau = {res['choices']['tau']}, s* = {res['choices']['s_star']}, swaps {res['choices']['swap']}, "
         f"B6 swaps {res['choices']['b6_swap']}, B0 {res['choices']['b0']}.",
         "", "## Validity checks", "", "| Check | Pass | Detail |", "|---|---|---|"]
    for k in sorted(res["validity"]):
        v = res["validity"][k]
        d = {x: y for x, y in v.items() if x not in ("pass", "ids", "recorded", "recount")}
        L.append(f"| {k} | {'yes' if v['pass'] else 'no'} | {json.dumps(d, sort_keys=True, default=str)} |")
    L += ["", "## Test accuracy by arm (%)", "", "| Arm | All | " + " | ".join(CATEGORIES) + " |",
          "|---|---|" + "---|" * len(CATEGORIES)]
    for a in A.ALL_ARMS:
        pc = res["per_category_accuracy"][a]
        L.append(f"| {a} | {p['accuracy'][a]:.2f} | " + " | ".join(_fmt(pc[c]) for c in CATEGORIES) + " |")
    L.append("| UGA call rate | " + _fmt(p["C"]) + " | " + " | ".join(_fmt(res["uga_call_rate_per_category"][c])
                                                            for c in CATEGORIES) + " |")
    f = res["facing_uga_vs_sympl"]
    L += ["", f"## UGA versus released SymPL on multi_object_facing ({f['n']} test items)", ""]
    for a in ("B2a", "B2b"):
        if a in f:
            L.append(f"- UGA {f['UGA_accuracy']:.2f}% vs {a} {f[a]['accuracy']:.2f}%: {f[a]['uga_minus']:+.2f} points, "
                     f"95% interval [{f[a]['ci95'][0]:+.2f}, {f[a]['ci95'][1]:+.2f}].")
    L += ["", "## Sensitivity analyses (not decisive)", ""]
    for name, s in (("Without the 15 image-overlap test items", res["sensitivity"]["without_overlap_test_items"]),
                    ("same_direction at 90 degrees", res["sensitivity"]["same_direction_90_degrees"])):
        L.append(f"- {name}: n = {s['n']}, arm* = {s['arm_star']}, M = {s['M']:+.2f}, C = {s['C']:.2f}%, interval "
                 f"[{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}], SE_hat = {s['se_hat']:.3f}; outcome {s['outcome']}.")
    oc = res["sensitivity"]["assumed_discordance_operating_characteristics"]
    L += ["", "Operating characteristics of the rule by assumed discordance (P(GO) / P(KILL) / P(noise)):", "",
          "| true gain | " + " | ".join(oc["operating_characteristics_mc_by_assumed_discordance"]) + " |",
          "|---|" + "---|" * len(oc["operating_characteristics_mc_by_assumed_discordance"])]
    tab = oc["operating_characteristics_mc_by_assumed_discordance"]
    for g in PW.TRUE_GAINS:
        k = f"{g:+.1f}"
        L.append(f"| {k} | " + " | ".join(
            (f"{tab[p][k]['go']:.3f} / {tab[p][k]['kill']:.3f} / {tab[p][k]['noise']:.3f}" if k in tab[p] else "n/a")
            for p in tab) + " |")
    L += ["", "Reported, not decisive: `ic022b/results/results.json` (`reported`, per-arm intervals, flip twins, "
          "VLM-use rates, oracle headroom, margins, GPU time).", ""]
    return "\n".join(L)

"""IC022c CPU pipeline: merge -> label-free validation -> single test scoring (ic022c/PREREG.md sections 2, 8-11).
There is no dev step: the choices are fixed in ic022c/fixed_choices.json. Entry point: ic022c/analyze_c.py."""
import csv
import json
import os
import re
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
import gpu_perception_c as GC  # noqa: E402
from ic022.analysis import git_committed  # noqa: E402
from ic022.stats import bootstrap_diff, correct_vector  # noqa: E402
from ic022b.decision import decide  # noqa: E402

from . import arms_c as A  # noqa: E402
from . import constants as C  # noqa: E402
from . import rules_c as R  # noqa: E402
from . import validity_c as V  # noqa: E402

PREREG_SHA256 = "76eccd89f32dd1f62578e0de5b37a3e4a654ddce6cfe32370702343836ccb818"
CACHE_FILES = ("perception.jsonl", "run_meta.json", "smoke_run_meta.json", "smoke_perception.jsonl")
N_TOTAL, N_S, N_V, N_CLUSTERS = 1012, 378, 634, 758


class Paths:
    def __init__(self, repo, s_parquet=None, v_json=None, s_sha=C.S_PARQUET_SHA256, v_sha=C.V_JSON_SHA256):
        self.repo = os.path.abspath(repo)
        self.c = os.path.join(self.repo, "ic022c")
        self.s_parquet, self.v_json, self.s_sha, self.v_sha = s_parquet, v_json, s_sha, v_sha
        self.split = os.path.join(self.c, "split.csv")
        self.inputs = os.path.join(self.c, "INPUTS.sha256")
        self.fixed = os.path.join(self.c, "fixed_choices.json")
        self.prompts = os.path.join(self.repo, "ic022b", "prompts.json")
        self.prereg = os.path.join(self.c, "PREREG.md")
        self.githash = os.path.join(self.c, "PREREG.githash")
        self.cache = os.path.join(self.c, "cache")
        self.results = os.path.join(self.c, "results")
        self.label_free = os.path.join(self.results, "label_free_checks.json")
        self.results_json = os.path.join(self.results, "results.json")
        self.results_md = os.path.join(self.c, "RESULTS.md")


def _require(cond, msg):
    if not cond:
        raise SystemExit(msg)


# ---------------------------------------------------------------- inputs (label-free)
def prereg_ok(paths):
    sha = G.sha256_file(paths.prereg)
    rec = dict(l.split(None, 1) for l in open(paths.githash) if l.strip()) if os.path.exists(paths.githash) else {}
    return sha == PREREG_SHA256 and rec.get("prereg_sha256", "").split()[:1] == [sha]


def check_inputs(paths):
    out = {"s_parquet_sha256": G.sha256_file(paths.s_parquet), "v_json_sha256": G.sha256_file(paths.v_json)}
    out["metadata_sha_ok"] = ((paths.s_sha is None or out["s_parquet_sha256"] == paths.s_sha)
                              and (paths.v_sha is None or out["v_json_sha256"] == paths.v_sha))
    try:
        out["files"] = GC.check_inputs(paths.inputs, paths.repo)
        out["files_ok"] = True
    except RuntimeError as e:
        out["files"], out["files_ok"] = repr(e), False
    rows = list(csv.DictReader(open(paths.split)))
    out["n_total"] = len(rows)
    out["per_source"] = dict(Counter(r["source"] for r in rows))
    out["per_category"] = dict(Counter(r["category"] for r in rows))
    out["n_clusters"] = len({r["cluster"] for r in rows})
    out["counts_ok"] = (len(rows), out["per_source"].get(C.SRC_S), out["per_source"].get(C.SRC_V),
                        out["n_clusters"]) == (N_TOTAL, N_S, N_V, N_CLUSTERS)
    out["ok"] = out["metadata_sha_ok"] and out["files_ok"] and out["counts_ok"]
    return out


def load_items_blind(paths):
    its = GC.load_items(paths.s_parquet, paths.v_json, paths.split, s_sha=paths.s_sha, v_sha=paths.v_sha)
    return {it["index"]: it for it in its}, list(csv.DictReader(open(paths.split)))


_LETTER = re.compile(r"^\(?([A-D])(?:[.):]|\s|$)")


def gold_option(answer, options):
    """Gold option text from a letter (optionally followed by '.', ')' or ':') or an exact option text, else None."""
    s = str(answer if answer is not None else "").strip()
    m = _LETTER.match(s)
    if m and "ABCD".index(m.group(1)) < len(options):
        return options["ABCD".index(m.group(1))]
    low = [o.lower() for o in options]
    return options[low.index(s.lower())] if low.count(s.lower()) == 1 else None


def load_gold(paths, items, ids):
    """Gold option text for ids (read at scoring only) and the ids whose gold cannot be mapped."""
    import pyarrow.parquet as pq
    srows = {str(r["qid"]): r for r in pq.read_table(paths.s_parquet, columns=["qid", "answer"]).to_pylist()}
    vrows = json.load(open(paths.v_json))
    gold, unmapped = {}, []
    for i in ids:
        it = items[i]
        ans = srows[i]["answer"] if it["source"] == C.SRC_S else vrows[int(i[2:])].get("answer")
        g = gold_option(ans, it["options"])
        if g is None:
            unmapped.append(i)
        else:
            gold[i] = g
    return gold, unmapped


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
                        os.path.join(CODE_ROOT, "tests", "test_ic022c.py"), "-k", "answer"],
                       cwd=CODE_ROOT, capture_output=True, text=True)
    return r.returncode == 0


# ---------------------------------------------------------------- step 1: merge (label-free)
def merge(paths, shard_dirs, smoke_dir, failed_smoke_dir=None):
    sm = json.load(open(os.path.join(smoke_dir, "run_meta.json")))
    _require((sm.get("gate_g0") or {}).get("pass"), f"gate G0 not passed in {smoke_dir}: {sm.get('gate_g0')}")
    _require(not os.path.exists(os.path.join(paths.cache, "perception.jsonl")),
             f"{paths.cache} already holds a merged cache")
    meta = G.merge(paths.cache, shard_dirs, paths.split, smoke_dir=smoke_dir)
    if failed_smoke_dir:
        _require(G.check_sums(failed_smoke_dir), "SHA256SUMS mismatch in the failed smoke output")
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
    ids = [r["index"] for r in split_rows]
    inp = check_inputs(paths)
    out = {"prereg_ok": prereg_ok(paths), "inputs": inp, "cache_sha256_ok": cache_sha_ok(paths.cache),
           "cache_sha256": {n: G.sha256_file(os.path.join(paths.cache, n)) for n in CACHE_FILES
                            if os.path.exists(os.path.join(paths.cache, n))},
           "records": len(cache), "all_items_present": all(i in cache for i in ids),
           "image_sources": dict(Counter(str(r.get("image_source")) for r in cache.values())),
           "G0": V.g0(smoke_meta, smoke_recs, items), "V1": V.v1(inp, cache, ids), "V8": V.v8(meta)}
    if out["all_items_present"]:
        out["V4"], out["V5"] = V.v4(cache, ids), V.v5(cache, ids)
        out["V6"], out["V7"] = V.v6(cache, meta, items, split_rows), V.v7(cache, ids, items)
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
    _require(os.path.exists(paths.label_free), "run validate first")
    _require(cache_sha_ok(paths.cache), "cache SHA256SUMS mismatch")
    files = [os.path.join(paths.cache, n) for n in CACHE_FILES + ("SHA256SUMS.txt",)] + [paths.label_free]
    return git_commit(paths, files, "Add the IC022c perception cache with SHA-256 and the label-free validity checks, "
                                    "before any accuracy is computed.")


# ---------------------------------------------------------------- step 3: test scoring
def cluster_bootstrap_diff(cu, cs, clusters, draws=C.BOOT_DRAWS, seed=C.BOOT_SEED):
    """Percentile 95% interval and draws of 100 x (mean(cu) - mean(cs)), resampling clusters with replacement."""
    keys = list(dict.fromkeys(clusters))
    pos = {k: j for j, k in enumerate(keys)}
    cid = np.array([pos[c] for c in clusters])
    d = np.asarray(cu, dtype=float) - np.asarray(cs, dtype=float)
    dsum = np.bincount(cid, weights=d, minlength=len(keys))
    nsum = np.bincount(cid, minlength=len(keys)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(draws, len(keys)))
    vals = 100.0 * dsum[idx].sum(axis=1) / nsum[idx].sum(axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi), vals


def contrast(preds, calls, gold, ids, validity, clusters, clustered=True):
    """arm* (one over ids), M, C, [lo, hi], SE_hat and the section 10 outcome on ids."""
    n = len(ids)
    nc = {a: int(correct_vector(preds[a], gold, ids).sum()) for a in A.ALL_ARMS}
    arm_star = max(C.BINDING_ARMS, key=lambda a: (nc[a], -C.BINDING_ARMS.index(a)))
    M = 100.0 * (nc["UGA"] - nc[arm_star]) / n
    C_rate = 100.0 * sum(1 for i in ids if calls[i]) / n
    cu, cs = correct_vector(preds["UGA"], gold, ids), correct_vector(preds[arm_star], gold, ids)
    if clustered:
        lo, hi, draws = cluster_bootstrap_diff(cu, cs, [clusters[i] for i in ids])
    else:
        lo, hi, draws = bootstrap_diff(cu, cs, draws=C.BOOT_DRAWS, seed=C.BOOT_SEED)
    se = float(np.std(draws))
    outcome, clause = decide(validity, M, C_rate, lo, hi, se, delta=C.DELTA)
    return {"n": n, "n_correct": nc, "accuracy": {a: 100.0 * nc[a] / n for a in A.ALL_ARMS}, "arm_star": arm_star,
            "M": M, "C": C_rate, "ci95": [lo, hi], "se_hat": se, "go_bar_on_M": C.DELTA - C.Z_POWER * se,
            "observed_discordance": float(np.mean(cu != cs)), "clustered_bootstrap": clustered,
            "outcome": outcome, "clause": clause}


def _acc(preds, gold, a, sub):
    return 100.0 * int(correct_vector(preds[a], gold, sub).sum()) / len(sub) if sub else None


def score_core(cache, meta, smoke_meta, smoke_recs, items, gold, unmapped, split_rows, choices, prompts,
               input_check, blind_ok, sha_ok, committed):
    ids_all = [r["index"] for r in split_rows]
    clusters = {r["index"]: r["cluster"] for r in split_rows}
    present = [i for i in ids_all if i in cache]
    _require(present, "no item in the cache")
    scored = [i for i in present if i in gold]
    preds, calls, infos = A.all_predictions(cache, items, scored, choices, prompts)
    validity = {"G0": V.g0(smoke_meta, smoke_recs, items), "V1": V.v1(input_check, cache, ids_all, unmapped),
                "V2": V.v2(blind_ok, sha_ok, committed),
                "V3": V.v3(preds, [i for i in ids_all if i in gold], cache, A.ALL_ARMS)}
    if len(present) == len(ids_all):
        validity["V4"], validity["V5"] = V.v4(cache, ids_all), V.v5(cache, ids_all)
        validity["V6"], validity["V7"] = V.v6(cache, meta, items, split_rows), V.v7(cache, ids_all, items)
    else:
        for k in ("V4", "V5", "V6", "V7"):
            validity[k] = {"pass": False, "reason": "items missing from the cache"}
    validity["V8"] = V.v8(meta)
    prim = contrast(preds, calls, gold, scored, validity, clusters)
    sub = {"S": [i for i in scored if items[i]["source"] == C.SRC_S],
           "V": [i for i in scored if items[i]["source"] == C.SRC_V]}
    sub["S_common"] = [i for i in sub["S"] if items[i]["viewpoint"] == "common"]
    sub["S_uncommon"] = [i for i in sub["S"] if items[i]["viewpoint"] == "uncommon"]
    sens = {k: contrast(preds, calls, gold, v, validity, clusters) for k, v in sub.items() if v}
    sens["item_level_bootstrap"] = contrast(preds, calls, gold, scored, validity, clusters, clustered=False)
    p90, c90, _ = A.all_predictions(cache, items, scored, choices, prompts, same_deg=C.SAME_DIR_DEG_SENSITIVITY)
    sens["same_direction_90_degrees"] = contrast(p90, c90, gold, scored, validity, clusters)
    sens["same_direction_90_degrees"]["changed_predictions"] = {a: sum(p90[a][i] != preds[a][i] for i in scored)
                                                               for a in A.ALL_ARMS}
    per_cat = {a: {c: _acc(preds, gold, a, [i for i in scored if items[i]["category"] == c]) for c in C.CATEGORIES}
               for a in A.ALL_ARMS}
    per_src = {a: {s: _acc(preds, gold, a, sub[s]) for s in ("S", "V")} for a in A.ALL_ARMS}
    cu = correct_vector(preds["UGA"], gold, scored)
    diffs = {}
    for a in A.ALL_ARMS:
        if a != "UGA":
            lo2, hi2, _ = cluster_bootstrap_diff(cu, correct_vector(preds[a], gold, scored), [clusters[i] for i in scored])
            diffs[a] = {"diff": prim["accuracy"]["UGA"] - prim["accuracy"][a], "ci95": [lo2, hi2]}
    mapped = [i for i in scored if items[i]["category"] in C.SYMPL_MAPPED]
    sympl = {"n": len(mapped)}
    if mapped:
        cum = correct_vector(preds["UGA"], gold, mapped)
        sympl["UGA_accuracy"] = 100.0 * cum.mean()
        for a in ("B2a", "B2b"):
            ca = correct_vector(preds[a], gold, mapped)
            lo2, hi2, d = cluster_bootstrap_diff(cum, ca, [clusters[i] for i in mapped])
            sympl[a] = {"accuracy": 100.0 * ca.mean(), "uga_minus": 100.0 * (cum.mean() - ca.mean()),
                        "ci95": [lo2, hi2], "se_hat": float(np.std(d))}
    hist, oracle, n_ok = Counter(), 0, 0
    for i in scored:
        r = cache[i]
        if r.get("expert_ok"):
            n_ok += 1
            _, answers, _ = R.rule_answers(r)
            hist[f"{r['category']}:{R.margin(answers, C.K_HYP[r['category']]):.4f}"] += 1
            oracle += gold[i] in answers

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
    use_rate = {a: {"all": 100.0 * sum(uses(a, i) for i in scored) / len(scored),
                    **{s: (100.0 * sum(uses(a, i) for i in sub[s]) / len(sub[s]) if sub[s] else None)
                       for s in ("S", "V")}} for a in A.ALL_ARMS}
    stage = Counter()
    for r in cache.values():
        for k, v in (r.get("timing") or {}).items():
            stage[k] += float(v)
    return {
        "outcome": prim["outcome"], "clause": prim["clause"], "primary": prim, "validity": validity,
        "choices": choices, "n_items": len(ids_all), "n_scored": len(scored), "gold_unmapped": unmapped,
        "per_category_accuracy": per_cat, "per_source_accuracy": per_src,
        "uga_call_rate_per_source": {s: (100.0 * sum(calls[i] for i in sub[s]) / len(sub[s]) if sub[s] else None)
                                     for s in ("S", "V")},
        "sympl_mapped_uga_vs_sympl": sympl, "sensitivity": sens,
        "reported": {"uga_minus_arm": diffs, "margin_histogram_expert_ok": dict(sorted(hist.items())),
                     "oracle_headroom": {"expert_ok": n_ok, "gold_among_hypotheses": oracle,
                                         "fraction": oracle / n_ok if n_ok else None},
                     "vlm_use_rate_per_arm": use_rate, "gpu_seconds_per_stage": dict(stage),
                     "image_sources": dict(Counter(str(cache[i].get("image_source")) for i in present))},
        "predictions": {a: {i: preds[a][i] for i in scored} for a in A.ALL_ARMS},
    }


def score_test(paths):
    _require(prereg_ok(paths), "ic022c/PREREG.md SHA-256 does not match ic022c/PREREG.githash and the frozen value")
    _require(not os.path.exists(paths.results_json), "results.json exists; the test set is scored once")
    _require(cache_committed(paths) and git_committed(paths.repo, paths.label_free),
             "the cache and label_free_checks.json must be committed before any accuracy is computed")
    _require(git_committed(paths.repo, paths.fixed), "fixed_choices.json must be committed")
    choices = json.load(open(paths.fixed))
    inp = check_inputs(paths)
    items, split_rows = load_items_blind(paths)
    cache, meta, smoke_meta, smoke_recs = load_cache(paths.cache)
    gold, unmapped = load_gold(paths, items, [r["index"] for r in split_rows])
    res = score_core(cache, meta, smoke_meta, smoke_recs, items, gold, unmapped, split_rows, choices,
                     json.load(open(paths.prompts)), inp, blind_test_passes(), cache_sha_ok(paths.cache),
                     cache_committed(paths))
    res["inputs"], res["prereg_sha256"] = inp, PREREG_SHA256
    os.makedirs(paths.results, exist_ok=True)
    with open(paths.results_json, "w") as f:
        json.dump(res, f, indent=2, sort_keys=True, default=str)
    with open(paths.results_md, "w") as f:
        f.write(results_markdown(res))
    return res


def commit_results(paths):
    _require(os.path.exists(paths.results_json) and os.path.exists(paths.results_md), "run score-test first")
    return git_commit(paths, [paths.results_json, paths.results_md],
                      "Add IC022c RESULTS.md and results/results.json: single test scoring under PREREG.md section 10.")


# ---------------------------------------------------------------- writer
def _fmt(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def results_markdown(res):
    p = res["primary"]
    lo, hi = p["ci95"]
    L = ["# IC022c results", "", f"**Outcome (ic022c/PREREG.md section 10): {p['outcome']}.** Clause: {p['clause']}.", "",
         f"- Scored items: {res['n_scored']} of {res['n_items']} (gold not mappable: {len(res['gold_unmapped'])}).",
         f"- UGA accuracy {p['accuracy']['UGA']:.2f}%; arm* = {p['arm_star']} {p['accuracy'][p['arm_star']]:.2f}% "
         f"(one arm* over the pooled set); M = {p['M']:+.2f} points.",
         f"- Cluster bootstrap (10,000 draws, seed 0): 95% interval [{lo:+.2f}, {hi:+.2f}] points; SE_hat = "
         f"{p['se_hat']:.3f}; GO bar on M = 3.0 - 0.842 x SE_hat = {p['go_bar_on_M']:+.2f}.",
         f"- UGA VLM call rate C = {p['C']:.2f}% (expert-failure fallbacks; tau = -1). Observed discordance with arm* = "
         f"{p['observed_discordance']:.4f}.",
         "", "## Validity checks", "", "| Check | Pass | Detail |", "|---|---|---|"]
    for k in sorted(res["validity"]):
        v = res["validity"][k]
        d = {x: y for x, y in v.items() if x not in ("pass", "ids", "recorded", "recount")}
        L.append(f"| {k} | {'yes' if v['pass'] else 'no'} | {json.dumps(d, sort_keys=True, default=str)} |")
    L += ["", "## Accuracy by arm (%)", "", "| Arm | All | S | V | " + " | ".join(C.CATEGORIES) + " |",
          "|---|---|---|---|" + "---|" * len(C.CATEGORIES)]
    for a in A.ALL_ARMS:
        pc, ps = res["per_category_accuracy"][a], res["per_source_accuracy"][a]
        L.append(f"| {a} | {p['accuracy'][a]:.2f} | {_fmt(ps['S'])} | {_fmt(ps['V'])} | "
                 + " | ".join(_fmt(pc[c]) for c in C.CATEGORIES) + " |")
    f = res["sympl_mapped_uga_vs_sympl"]
    L += ["", f"## UGA versus released SymPL on the {f['n']} SymPL-mapped items", ""]
    for a in ("B2a", "B2b"):
        if a in f:
            L.append(f"- UGA {f['UGA_accuracy']:.2f}% vs {a} {f[a]['accuracy']:.2f}%: {f[a]['uga_minus']:+.2f} points, "
                     f"95% interval [{f[a]['ci95'][0]:+.2f}, {f[a]['ci95'][1]:+.2f}].")
    L += ["", "## Sensitivity analyses (not decisive)", "", "| Subset | n | arm* | M | interval | SE_hat | outcome |",
          "|---|---|---|---|---|---|---|"]
    for name, s in res["sensitivity"].items():
        L.append(f"| {name} | {s['n']} | {s['arm_star']} | {s['M']:+.2f} | [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}] | "
                 f"{s['se_hat']:.3f} | {s['outcome']} |")
    L += ["", "Reported, not decisive: `ic022c/results/results.json` (`reported`: UGA minus each arm, margins, oracle "
          "headroom, VLM-use rates, GPU time, image sources).", ""]
    return "\n".join(L)

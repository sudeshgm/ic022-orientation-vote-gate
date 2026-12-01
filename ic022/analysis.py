"""Tuning on dev and the single test scoring (PREP_STEPS steps 6-7)."""
import json
import os
import subprocess
import sys
from collections import Counter

from . import constants as C
from . import arms as A
from .cache import check_sha256sums, load_cache
from .data import check_inputs, gold_of, load_parquet_rows, load_prompts, load_split, options_of, sha256_file
from .decision import decide, decide_secondary
from .stats import accuracy, bootstrap_diff, call_rate, correct_vector, n_correct
from .tuning import tune
from .uga import rule_answers
from .vote import margin
from . import validity as V

FLIP = {
    C.FRONT: {"in front of": "in front of", "behind": "behind"},
    C.LEFT: {"on the left": "on the right", "on the right": "on the left"},
    C.VIEW: {"front": "front", "back": "back", "left": "right", "right": "left"},
}


class Paths:
    def __init__(self, repo, parquet, cache_dir=None, results_dir=None):
        self.repo = repo
        self.parquet = parquet
        self.split = os.path.join(repo, "data", "split.csv")
        self.prompts = os.path.join(repo, "prompts.json")
        self.prereg = os.path.join(repo, "PREREG.md")
        self.cache = cache_dir or os.path.join(repo, "cache")
        self.results = results_dir or os.path.join(repo, "results")


def prereg_ok(paths):
    return sha256_file(paths.prereg) == C.PREREG_SHA256


def git_committed(repo, path):
    """Tracked and identical to HEAD."""
    rel = os.path.relpath(path, repo)
    try:
        r1 = subprocess.run(["git", "-C", repo, "ls-files", "--error-unmatch", rel], capture_output=True)
        r2 = subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD", "--", rel], capture_output=True)
        return r1.returncode == 0 and r2.returncode == 0
    except OSError:
        return False


def blind_test_passes(repo):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", os.path.join(repo, "tests", "test_gpu_blind.py")],
                       cwd=repo, capture_output=True, text=True)
    return r.returncode == 0


def load_items(paths):
    rows = load_parquet_rows(paths.parquet)
    by_id = {str(r["index"]): r for r in rows}
    split_rows = load_split(paths.split)
    items, gold = {}, {}
    for s in split_rows:
        r = by_id[s["index"]]
        items[s["index"]] = {"category": s["category"], "split": s["split"], "options": options_of(r)}
        gold[s["index"]] = gold_of(r)
    flips = {}
    for s in split_rows:
        f = by_id.get(s["index"] + "-flip")
        if f is not None:
            flips[s["index"]] = gold_of(f)
    return split_rows, items, gold, flips


def cache_checks(paths, cache, meta, items, split_rows, check_git=True):
    """Checks that need no answer and no accuracy: V2 (partly), completeness, V4-V8 on the cache."""
    ids_all = [r["index"] for r in split_rows]
    test = [r["index"] for r in split_rows if r["split"] == "test"]
    sha_ok, sha_detail = check_sha256sums(paths.cache)
    committed = all(git_committed(paths.repo, os.path.join(paths.cache, n))
                    for n in ("perception.jsonl", "run_meta.json", "SHA256SUMS.txt")) if check_git else None
    out = {"cache_sha256_ok": sha_ok, "cache_sha256": sha_detail, "cache_committed": committed,
           "records": len(cache), "all_525_present": all(i in cache for i in ids_all),
           "missing_images": sum(1 for i in ids_all if cache.get(i, {}).get("image_source") == "missing")}
    if all(i in cache for i in test):
        no_swap = {c: False for c in C.CATEGORIES}
        out["V4"] = V.v4(cache, test)
        out["V5"] = V.v5(cache, test, no_swap)  # margin does not depend on the swap
        out["V6"] = V.v6(cache, meta, items, split_rows)
        out["V7"] = V.v7(cache, test)
    out["V8"] = V.v8(meta)
    return out


def run_tune(paths, out_path=None):
    if not prereg_ok(paths):
        raise SystemExit("PREREG.md SHA-256 mismatch")
    inp = check_inputs(paths.parquet, paths.split, paths.prompts)
    if not inp["ok"]:
        raise SystemExit("input check failed: " + json.dumps(inp))
    out_path = out_path or os.path.join(paths.results, "dev_choices.json")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; dev choices are made once")
    sha_ok, _ = check_sha256sums(paths.cache)
    if not sha_ok:
        raise SystemExit("cache SHA256SUMS mismatch")
    for n in ("perception.jsonl", "run_meta.json", "SHA256SUMS.txt"):
        if not git_committed(paths.repo, os.path.join(paths.cache, n)):
            raise SystemExit(f"cache/{n} is not committed; commit the cache before any accuracy is computed")
    split_rows, items, gold, _ = load_items(paths)
    cache, meta = load_cache(paths.cache)
    prompts = load_prompts(paths.prompts)
    dev = [r["index"] for r in split_rows if r["split"] == "dev"]
    gold_dev = {i: gold[i] for i in dev}  # only dev answers are used here
    choices, curves = tune(cache, items, gold_dev, dev, prompts)
    doc = {"choices": choices, "dev_curves": curves, "n_dev": len(dev),
           "prereg_sha256": C.PREREG_SHA256, "cache_sha256": sha256_file(os.path.join(paths.cache, "perception.jsonl"))}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
    return doc


def _per_category(pred, gold, ids, cache):
    return {c: accuracy(pred, gold, [i for i in ids if cache[i]["category"] == c]) for c in C.CATEGORIES}


def score_core(cache, meta, items, gold, flips, split_rows, choices, prompts, input_check,
               blind_ok, cache_sha_ok, cache_committed):
    """Everything of sections 8-11 from in-memory inputs (used by run_score and by the tests)."""
    test = [r["index"] for r in split_rows if r["split"] == "test"]
    ids_all = [r["index"] for r in split_rows]
    present = [i for i in test if i in cache]
    preds, calls, infos = A.all_predictions(cache, items, present, choices, prompts)
    validity = {
        "V1": V.v1(input_check, cache, ids_all),
        "V2": V.v2(blind_ok, cache_sha_ok, cache_committed),
        "V3": V.v3(preds, test, cache),
    }
    if len(present) == len(test):
        validity["V4"] = V.v4(cache, test)
        validity["V5"] = V.v5(cache, test, choices["swap"])
        validity["V6"] = V.v6(cache, meta, items, split_rows)
        validity["V7"] = V.v7(cache, test)
    else:
        for k in ("V4", "V5", "V6", "V7"):
            validity[k] = {"pass": False, "reason": "test items missing from the cache"}
    validity["V8"] = V.v8(meta)
    ids = present
    nc = {a: n_correct(preds[a], gold, ids) for a in C.ALL_ARMS}
    acc = {a: 100.0 * nc[a] / len(test) for a in C.ALL_ARMS}
    per_cat = {a: _per_category(preds[a], gold, ids, cache) for a in C.ALL_ARMS}
    arm_star = max(C.BINDING_ARMS, key=lambda a: (nc[a], -C.BINDING_ARMS.index(a)))
    M = 100.0 * (nc["UGA"] - nc[arm_star]) / len(test)
    n_calls = sum(1 for i in ids if calls[i])
    C_rate = 100.0 * n_calls / len(test)
    cu = correct_vector(preds["UGA"], gold, ids)
    lo, hi, _ = bootstrap_diff(cu, correct_vector(preds[arm_star], gold, ids))
    outcome, clause = decide(validity, M, C_rate, lo)
    sec_outcome, sec_clause = decide_secondary(validity, M, C_rate, lo)
    # reported, not decisive (section 11)
    diffs = {}
    for a in C.ALL_ARMS:
        if a == "UGA":
            continue
        l2, h2, _ = bootstrap_diff(cu, correct_vector(preds[a], gold, ids))
        diffs[a] = {"diff": acc["UGA"] - acc[a], "ci95": [l2, h2]}
    hist = Counter()
    for i in ids:
        if cache[i].get("expert_ok"):
            _, answers, _ = rule_answers(cache[i], choices["swap"][cache[i]["category"]])
            hist[margin(answers)] += 1
    gated = [i for i in ids if infos[i].get("route") == "gate"]
    gated_before = 100.0 * sum(infos[i]["pre_query"] == gold[i] for i in gated) / len(gated) if gated else None
    gated_after = 100.0 * sum(preds["UGA"][i] == gold[i] for i in gated) / len(gated) if gated else None
    flip_ids = [i for i in ids if i in flips]
    flip_acc = {}
    for a in C.ALL_ARMS:
        ok = 0
        for i in flip_ids:
            p = preds[a][i]
            ok += int(p is not None and FLIP[cache[i]["category"]].get(p) == flips[i])
        flip_acc[a] = 100.0 * ok / len(flip_ids) if flip_ids else None
    # VLM-use rate per arm (reported only; C of section 8 is the UGA entry): share of test items whose answer
    # used a VLM call (B1-type query, SymPL, B6 prompts, the gated query, or a fallback to B1)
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
            return (not ok) or r["category"] == C.VIEW
        if a == "B5b":
            return (not ok) or A.det_score(r) < choices["s_star"]
        return bool(calls[i])
    use_rate = {}
    for a in C.ALL_ARMS:
        use_rate[a] = {"all": 100.0 * sum(uses(a, i) for i in ids) / len(test)}
        for c in C.CATEGORIES:
            ci = [i for i in ids if cache[i]["category"] == c]
            use_rate[a][c] = 100.0 * sum(uses(a, i) for i in ci) / len(ci) if ci else None
    stage = Counter()
    for r in cache.values():
        for k, v in (r.get("timing") or {}).items():
            stage[k] += float(v)
    return {
        "outcome": outcome, "clause": clause,
        "primary": {"outcome": outcome, "clause": clause},
        "secondary_v7_waived": {"outcome": sec_outcome, "clause": sec_clause,
                                "note": "declared deviation (PREREG_ADDENDA A4): section 10 unchanged with only V7 waived"},
        "M": M, "C": C_rate, "arm_star": arm_star, "arm_star_accuracy": acc[arm_star],
        "uga_accuracy": acc["UGA"], "ci95_uga_minus_arm_star": [lo, hi],
        "accuracy": acc, "n_correct": nc, "per_category_accuracy": per_cat,
        "uga_calls": n_calls, "uga_call_rate_per_category": {
            c: call_rate(calls, [i for i in ids if cache[i]["category"] == c]) for c in C.CATEGORIES},
        "validity": validity, "choices": choices,
        "reported": {
            "uga_minus_arm": diffs,
            "margin_histogram_expert_ok_test": {str(k): v for k, v in sorted(hist.items())},
            "gated_items": len(gated), "gated_accuracy_before_query": gated_before,
            "gated_accuracy_after_query": gated_after,
            "flip_twins": len(flip_ids), "flip_twin_accuracy": flip_acc,
            "gpu_seconds_per_stage": dict(stage),
            "vlm_use_rate_per_arm": use_rate,
        },
        "n_test": len(test),
    }


def run_score(paths, choices_path=None):
    if not prereg_ok(paths):
        raise SystemExit("PREREG.md SHA-256 mismatch")
    out_json = os.path.join(paths.results, "results.json")
    if os.path.exists(out_json):
        raise SystemExit("results/results.json exists; the test set is scored once")
    choices_path = choices_path or os.path.join(paths.results, "dev_choices.json")
    if not git_committed(paths.repo, choices_path):
        raise SystemExit("results/dev_choices.json must be committed before any test number is computed")
    with open(choices_path) as f:
        choices = json.load(f)["choices"]
    choices["swap"] = {k: bool(v) for k, v in choices["swap"].items()}
    choices["b6_swap"] = {k: bool(v) for k, v in choices["b6_swap"].items()}
    inp = check_inputs(paths.parquet, paths.split, paths.prompts)
    split_rows, items, gold, flips = load_items(paths)
    cache, meta = load_cache(paths.cache)
    prompts = load_prompts(paths.prompts)
    sha_ok, _ = check_sha256sums(paths.cache)
    committed = all(git_committed(paths.repo, os.path.join(paths.cache, n))
                    for n in ("perception.jsonl", "run_meta.json", "SHA256SUMS.txt"))
    res = score_core(cache, meta, items, gold, flips, split_rows, choices, prompts, inp,
                     blind_test_passes(paths.repo), sha_ok, committed)
    res["inputs"] = inp
    res["prereg_sha256"] = C.PREREG_SHA256
    os.makedirs(paths.results, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2, sort_keys=True)
    with open(os.path.join(paths.repo, "RESULTS.md"), "w") as f:
        f.write(results_markdown(res))
    return res


def results_markdown(res):
    sec = res["secondary_v7_waived"]
    L = ["# Results", "",
         f"**Primary outcome (PREREG.md section 10 as frozen): {res['outcome']}.** Clause: {res['clause']}.", "",
         f"**Secondary outcome (declared deviation, PREREG_ADDENDA A4: section 10 unchanged with only V7 waived): "
         f"{sec['outcome']}.** Clause: {sec['clause']}.", ""]
    L.append(f"- UGA test accuracy {res['uga_accuracy']:.2f}%; best binding arm {res['arm_star']} "
             f"{res['arm_star_accuracy']:.2f}%; M = {res['M']:+.2f} points.")
    lo, hi = res["ci95_uga_minus_arm_star"]
    L.append(f"- Paired bootstrap 95% interval of UGA - {res['arm_star']}: [{lo:+.2f}, {hi:+.2f}] points "
             f"(10,000 draws, seed 0).")
    L.append(f"- UGA VLM call rate C = {res['C']:.2f}% ({res['uga_calls']} of {res['n_test']} test items).")
    ch = res["choices"]
    L.append(f"- Dev choices: tau = {ch['tau']}, s* = {ch['s_star']}, swaps {ch['swap']}, B6 swaps {ch['b6_swap']}.")
    L += ["", "## Validity checks", "", "| Check | Pass | Detail |", "|---|---|---|"]
    for k in sorted(res["validity"]):
        v = res["validity"][k]
        d = {x: y for x, y in v.items() if x not in ("pass", "sessions", "ids")}
        L.append(f"| {k} | {'yes' if v['pass'] else 'no'} | {json.dumps(d, sort_keys=True)} |")
    L += ["", "## Test accuracy by arm (%)", "", "| Arm | All | " + " | ".join(C.CATEGORIES) + " |",
          "|---|---|" + "---|" * len(C.CATEGORIES)]
    for a in C.ALL_ARMS:
        pc = res["per_category_accuracy"][a]
        L.append(f"| {a} | {res['accuracy'][a]:.2f} | " + " | ".join(f"{pc[c]:.2f}" for c in C.CATEGORIES) + " |")
    L += ["", "## VLM-use rate by arm on test (%, reported only; C is the UGA row)", "",
          "| Arm | All | " + " | ".join(C.CATEGORIES) + " |", "|---|---|" + "---|" * len(C.CATEGORIES)]
    ur = res["reported"]["vlm_use_rate_per_arm"]
    for a in C.ALL_ARMS:
        L.append(f"| {a} | {ur[a]['all']:.2f} | " + " | ".join(f"{ur[a][c]:.2f}" for c in C.CATEGORIES) + " |")
    L += ["", "Reported, not decisive: see `results/results.json` (`reported`).", ""]
    return "\n".join(L)

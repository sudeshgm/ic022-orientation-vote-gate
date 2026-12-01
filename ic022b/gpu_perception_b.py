"""IC022b GPU perception (PREREG_DRAFT.md sections 3, 5, 6 and 12). Blind: the parquet is read with the answer
column projected out. Reuses the IC022 environment and expert wrappers of scripts/gpu_perception.py unchanged
(isolated uv environment, pinned code, logged patches, Orient-Anything confidence hook) and adds:
  * the four multi-object categories (up to three objects per question, two oriented objects for parallel and
    same_direction);
  * the SymPL reasoning-category mapping (ic022b/sympl_mapping.json), passed to run_sympl, so SymPL's own
    category detector is not used; question types without a SymPL category are recorded as unsupported and
    SymPL is not run on them;
  * gate G0 in the smoke run (SymPL parseable on at least 10 of the first 20 dev facing items), which the full
    run checks before it starts (--smoke-meta).

Usage (host Python; see ic022b/RUN.md):
  python ic022b/gpu_perception_b.py --smoke --work W --out OUT_SMOKE
  python ic022b/gpu_perception_b.py --n-shards 1 --shard 0 --smoke-meta OUT_SMOKE/run_meta.json --work W --out OUT0
  python ic022b/gpu_perception_b.py merge cache_b OUT0 [OUT1 OUT2] --smoke-dir OUT_SMOKE
"""
import argparse
import json
import os
import random
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, os.path.join(REPO, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gpu_perception as G  # noqa: E402  (IC022 helpers, unchanged)
from ic022b import constants as C  # noqa: E402
from ic022b.questions import (FACING, PARALLEL, SAME, VTOWARD, CATEGORIES, parse_names,  # noqa: E402
                              parse_sympl_answer, rule_id, sympl_category, load_mapping)

ANSWER_COL = "answer"  # never read
SPLIT_PATH = os.path.join(HERE, "split.csv")
PROMPTS_PATH = os.path.join(HERE, "prompts.json")
MAPPING_PATH = os.path.join(HERE, "sympl_mapping.json")
INPUT_SUMS = os.path.join(HERE, "INPUTS.sha256")
VIEW_SIDES = ("front", "left", "back", "right")
SLOTS = ("ref", "t1", "t2")
N_TEST_SYMPL = 140  # test items of the facing category (the only mapped category in the slice)


# ----------------------------------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------------------------------
def check_inputs(paths=(SPLIT_PATH, PROMPTS_PATH, MAPPING_PATH), sums_path=INPUT_SUMS):
    """Every input file's SHA-256 against ic022b/INPUTS.sha256. Returns {name: sha}; raises on mismatch."""
    want = {}
    for line in open(sums_path):
        parts = line.split()
        if len(parts) == 2:
            want[parts[1]] = parts[0]
    got = {}
    for p in paths:
        n = os.path.basename(p)
        got[n] = G.sha256_file(p)
        if want.get(n) != got[n]:
            raise RuntimeError(f"{n} SHA-256 {got[n]} != {want.get(n)}")
    return got


def load_items(parquet_path, split_path=SPLIT_PATH, expected_parquet_sha=C.PARQUET_SHA256):
    """Items in split order; the parquet is read with the answer column projected out."""
    if expected_parquet_sha is not None and G.sha256_file(parquet_path) != expected_parquet_sha:
        raise RuntimeError("parquet SHA-256 mismatch")
    import pyarrow.parquet as pq
    cols = [c for c in pq.read_schema(parquet_path).names if c != ANSWER_COL]
    table = pq.read_table(parquet_path, columns=cols)
    assert ANSWER_COL not in table.column_names
    rows = {str(r["index"]): r for r in table.to_pylist()}
    items = []
    for pos, s in enumerate(G.read_split(split_path)):
        r = rows[s["index"]]
        if r["category"] != s["category"]:
            raise RuntimeError(f"category mismatch for {s['index']}")
        opts = [r[k] for k in "ABCD" if isinstance(r.get(k), str) and r[k] and r[k].lower() != "nan"]
        items.append({"position": pos, "index": s["index"], "category": s["category"], "split": s["split"],
                      "question": r["question"], "options": opts, "image_url": r.get("image_url")})
    return items


def smoke_items(items):
    """First SMOKE_PER_CATEGORY dev ids of each category, in split order."""
    out = []
    for c in sorted(CATEGORIES):
        out += [it for it in items if it["split"] == "dev" and it["category"] == c][:C.SMOKE_PER_CATEGORY]
    return sorted(out, key=lambda it: it["position"])


def gate_items(items):
    """Gate G0: first SMOKE_SYMPL_N dev ids of the facing category (the mapped category), in split order."""
    return [it for it in items if it["split"] == "dev" and it["category"] == FACING][:C.SMOKE_SYMPL_N]


def select_items(items, smoke=False, n_shards=1, shard=0):
    if smoke:
        return smoke_items(items)
    if not (1 <= n_shards <= 3) or not (0 <= shard < n_shards):
        raise ValueError("need 1 <= n_shards <= 3 and 0 <= shard < n_shards")
    return [it for it in items if it["position"] % n_shards == shard]


def v6_ids(items):
    return [it["index"] for it in items if it["split"] == "dev"][:C.V6_N]


def gate_result(records, items_by_id, mapping):
    """G0 from smoke records (label-free): parseable SymPL outputs among the gate items."""
    n = ok = 0
    for r in records:
        if r.get("gate_item"):
            n += 1
            it = items_by_id[r["index"]]
            ok += parse_sympl_answer(r["b2"]["raw"], r["b2"]["sympl_category"], it["options"]) is not None
    return {"n": n, "parseable": ok, "min": C.SMOKE_SYMPL_MIN, "required_n": C.SMOKE_SYMPL_N,
            "pass": n == C.SMOKE_SYMPL_N and ok >= C.SMOKE_SYMPL_MIN}


def check_gate(smoke_meta_path):
    if not smoke_meta_path or not os.path.exists(smoke_meta_path):
        raise RuntimeError("full run needs --smoke-meta pointing to the smoke run_meta.json (gate G0)")
    sm = json.load(open(smoke_meta_path))
    g = sm.get("gate_g0") or {}
    if not g.get("pass"):
        raise RuntimeError(f"gate G0 not passed in {smoke_meta_path}: {g}")
    return g


def project_hours(meta, counts=None, n_test_sympl=N_TEST_SYMPL):
    """Projected T4-hours from smoke timing (smoke session included), for 1-3 sessions."""
    counts = counts or {FACING: 175, PARALLEL: 171, SAME: 164, VTOWARD: 175}
    by = meta["timing_mean_by_category_s"]
    items_s = sum(sum(v for k, v in by[c].items() if k != "sympl") * n for c, n in counts.items() if c in by)
    items_s += meta.get("sympl_mean_s", 0.0) * n_test_sympl + meta.get("v6_s", 0.0)
    out = {}
    for n in (1, 2, 3):
        tot = (items_s + meta["setup_s"] * n + meta["wall_s"]) / 3600.0
        out[str(n)] = {"projected_t4_hours_incl_smoke": tot, "within_4h_cap": tot <= C.V8_MAX_T4_HOURS,
                       "within_budget": tot <= C.BUDGET_T4_HOURS}
    return out


# ----------------------------------------------------------------------------------------------
# Per-item perception (experts passed in; runs with mocks in the unit tests)
# ----------------------------------------------------------------------------------------------
def _sympl(rec, item, ex, img, mapping, tm):
    cat = sympl_category(item["question"], item["category"], mapping)
    rec["b2"] = {"sympl_category": cat, "rule": rule_id(item["question"], mapping), "raw": None, "wall_s": 0.0}
    if cat is None:
        rec["b2"]["raw"] = mapping["unsupported_output"]
        return
    if img is None:
        rec["b2"]["raw"] = "fail : no image"
        return
    t0 = time.time()
    try:
        raw = str(ex.sympl(img, item["question"], cat))
    except Exception as e:
        raw = "fail : exception " + repr(e)[:300]
    rec["b2"]["raw"], rec["b2"]["wall_s"] = raw, time.time() - t0
    tm.t["sympl"] = rec["b2"]["wall_s"]


def perceive_item(item, ex, prompts, mapping, run_sympl, sympl_only=False):
    """One cache record. ex: image, prepare_detection, detect, depth, mirror, orient, front, vlm,
    sympl(img, question, sympl_category)."""
    tm = G.Timer()
    cat = item["category"]
    ref, t1, t2 = parse_names(item["question"], cat)
    names = {"ref": ref, "t1": t1, "t2": t2}
    slots = [s for s in SLOTS if names[s]]
    rec = {"index": item["index"], "category": cat, "split": item["split"], "position": item["position"],
           "names": names, "options": list(item["options"]), "image_source": None, "image_size": None,
           "det": {s: None for s in slots}, "det_score": 0.0, "expert_ok": False, "expert_error": None,
           "K": None, "depth_shape": None, "P": {s: None for s in C.POSITIONED[cat]},
           "orient": {s: [] for s in C.ORIENTED[cat]},
           "front_frame": "sympl_source (x right, y down, z away from viewer)",
           "b1": None, "b6": None, "uga_bank": None, "b2": None, "timing": None, "sympl_only": bool(sympl_only)}
    img, src, err = tm.run("image", ex.image, item)
    rec["image_source"] = src
    if sympl_only:
        _sympl(rec, item, ex, img, mapping, tm)
        rec["timing"] = tm.t
        return rec
    if img is None:
        rec["expert_error"] = f"image: {err}"
        rec["b1"] = {"prompt": G.b1_prompt(item, prompts), "reply": None, "letter": None, "error": "no image"}
        if run_sympl:
            _sympl(rec, item, ex, None, mapping, tm)
        rec["timing"] = tm.t
        return rec
    W, H = img.size
    rec["image_size"] = [W, H]
    p = G.b1_prompt(item, prompts)
    try:
        reply = tm.run("b1", ex.vlm, img, p)
        rec["b1"] = {"prompt": p, "reply": reply, "letter": G.first_letter(reply)}
    except Exception as e:
        rec["b1"] = {"prompt": p, "reply": None, "letter": None, "error": repr(e)[:300]}
    errors = []
    try:
        det_in = tm.run("detection", ex.prepare_detection, img)
        for s in slots:
            b, sc = tm.run("detection", ex.detect, det_in, names[s], W, H)
            rec["det"][s] = None if b is None else {"box": b, "score": sc}
        rec["det_score"] = min((rec["det"][s]["score"] if rec["det"][s] else 0.0) for s in slots) if slots else 0.0
    except Exception as e:
        errors.append("detection: " + repr(e)[:300])
    depth = K = None
    if C.NEEDS_DEPTH[cat]:
        try:
            depth, K = tm.run("depth", ex.depth, img)
            rec["K"] = [[float(v) for v in row] for row in K]
            rec["depth_shape"] = list(depth.shape[:2])
        except Exception as e:
            errors.append("depth: " + repr(e)[:300])
    crop1 = {}
    for s in C.ORIENTED[cat]:
        if rec["det"].get(s) is None:
            continue
        box = rec["det"][s]["box"]
        try:
            for (scale, mirrored), cname in zip(G.CROPS, G.CROP_NAMES):
                bb = G.scaled_box(box, scale, W, H)
                crop = img.crop(tuple(bb))
                if mirrored:
                    crop = ex.mirror(crop)
                crop = crop.resize(G.resize_long_side(crop.size))
                if cname == "s1.0":
                    crop1[s] = crop
                o = tm.run("orientation", ex.orient, crop)
                az = G.mirror_azimuth(o["azimuth"]) if mirrored else float(o["azimuth"])
                front = [float(v) for v in ex.front(az, o["polar"])]
                rec["orient"][s].append({"crop": cname, "scale": scale, "mirrored": mirrored, "crop_box": bb,
                                         "azimuth_raw": float(o["azimuth"]), "polar": float(o["polar"]),
                                         "rotation": float(o["rotation"]), "azimuth": az,
                                         "confidence": float(o["confidence"]), "front": front})
        except Exception as e:
            errors.append(f"orientation {s}: " + repr(e)[:300])
    if depth is not None:
        try:
            for s in C.POSITIONED[cat]:
                if rec["det"].get(s) is not None:
                    rec["P"][s] = G.position_from_depth(depth, K, rec["det"][s]["box"])
        except Exception as e:
            errors.append("position: " + repr(e)[:300])
    # VLM queries on scale-1.0 crops: B6 and the UGA query bank (all candidates recorded)
    try:
        rec["b6"] = {s: [tm.run("b6", ex.vlm, crop1[s], t.format(object=names[s]))
                         for t in prompts["B6_orientation_prompts"]] for s in C.ORIENTED[cat] if s in crop1}
    except Exception as e:
        errors.append("b6: " + repr(e)[:300])
    try:
        bank = {}
        if cat == VTOWARD and "ref" in crop1:
            for side in VIEW_SIDES:
                bank[f"side|{side}"] = tm.run("uga_bank", ex.vlm, crop1["ref"], prompts["UGA_side_toward_query"].format(
                    side=side, object=ref, target=t1))
        elif cat != VTOWARD:
            for s in C.ORIENTED[cat]:
                if s in crop1:
                    for k, t in sorted(prompts["UGA_attribute_queries"].items()):
                        bank[f"{s}|{k}"] = tm.run("uga_bank", ex.vlm, crop1[s], t.format(object=names[s]))
        rec["uga_bank"] = bank
    except Exception as e:
        errors.append("uga_bank: " + repr(e)[:300])
    ok = all(rec["det"].get(s) is not None for s in slots) and len(slots) == len(
        [s for s in SLOTS if s in set(C.ORIENTED[cat]) | set(C.POSITIONED[cat])])
    ok = ok and all(len(rec["orient"][s]) == 4 and all(G.finite(o["front"]) for o in rec["orient"][s])
                    for s in C.ORIENTED[cat])
    if C.NEEDS_DEPTH[cat]:
        ok = ok and rec["K"] is not None and all(rec["P"][s] is not None and G.finite(rec["P"][s])
                                                 for s in C.POSITIONED[cat])
    if not ok and not errors:
        miss = [f"{s} not detected" for s in slots if rec["det"].get(s) is None]
        errors.append("; ".join(miss) or "incomplete expert output")
    rec["expert_ok"] = bool(ok)
    rec["expert_error"] = " | ".join(errors) if errors else None
    if run_sympl:
        _sympl(rec, item, ex, img, mapping, tm)
    rec["timing"] = tm.t
    return rec


def run_items(items, ex, prompts, mapping, out_dir, session, v6_list=None, resume=False, smoke=False,
              gate_list=None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    pj = os.path.join(out_dir, "perception.jsonl")
    done = set()
    if resume and os.path.exists(pj):
        for line in open(pj):
            if line.strip():
                r = json.loads(line)
                done.add((r["index"], bool(r.get("sympl_only"))))
    elif os.path.exists(pj):
        os.replace(pj, pj + f".previous.{int(time.time())}")
    gate_ids = {it["index"] for it in (gate_list or [])}
    sel_ids = {it["index"] for it in items}
    t_items = time.time()
    by_cat, sympl_t, records = {}, [], []
    with open(pj, "a") as f:
        work = [(it, False) for it in items] + [(it, True) for it in (gate_list or []) if it["index"] not in sel_ids]
        for n, (it, only) in enumerate(work):
            if (it["index"], only) in done:
                continue
            rs = (it["split"] == "test") or (smoke and it["index"] in gate_ids)
            rec = perceive_item(it, ex, prompts, mapping, run_sympl=rs, sympl_only=only)
            rec["gate_item"] = bool(smoke and it["index"] in gate_ids)
            G.write_jsonl_line(f, rec)
            records.append(rec)
            if not only:
                d = by_cat.setdefault(it["category"], {})
                for k, v in rec["timing"].items():
                    if k != "sympl":
                        d.setdefault(k, []).append(v)
            if "sympl" in rec["timing"]:
                sympl_t.append(rec["timing"]["sympl"])
            if n % 25 == 0:
                log(f"item {n + 1}/{len(work)} {it['index']} {it['category']} expert_ok={rec['expert_ok']}")
    session["items_s"] = time.time() - t_items
    session["n_items"] = len(items)
    session["timing_mean_by_category_s"] = {c: {k: sum(v) / len(v) for k, v in d.items()} for c, d in by_cat.items()}
    session["sympl_mean_s"] = sum(sympl_t) / len(sympl_t) if sympl_t else 0.0
    session["n_sympl_run"] = len(sympl_t)
    v6 = None
    if v6_list:
        t0 = time.time()
        v6 = {"ids": [it["index"] for it in v6_list], "replies": {}}
        for it in v6_list:
            img, _, _ = ex.image(it)
            v6["replies"][it["index"]] = ex.vlm(img, G.b1_prompt(it, prompts)) if img is not None else None
        session["v6_s"] = time.time() - t0
    return v6, records


def finish(out_dir, session, v6=None, extra=None):
    session["wall_s"] = time.time() - session["t0"]
    meta = {"study": "IC022b", "sessions": [session], "v6": v6}
    if extra:
        meta.update(extra)
    if session.get("smoke") and "timing_mean_by_category_s" in session and "setup_s" in session:
        meta["projection"] = project_hours(session)
    with open(os.path.join(out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True, default=str)
    G.write_sums(out_dir)
    return meta


# ----------------------------------------------------------------------------------------------
# GPU session
# ----------------------------------------------------------------------------------------------
def make_experts(work, log):
    class RealExpertsB(G.RealExperts):
        def sympl(self, img, question, category):
            res, _ = self.sp.run_sympl(img, question, reasoning_category=category, trace_save_dir=self.trace,
                                       visualize_trace=False, return_conv_history=False)
            return res
    return RealExpertsB(work, log)


def run_in_venv(args, log):
    session = {"t0": float(os.environ.get("IC022_T0", args._t0)), "smoke": bool(args.smoke),
               "shard": None if args.smoke else args.shard, "n_shards": None if args.smoke else args.n_shards,
               "status": "started"}
    out, work = os.path.abspath(args.out), os.path.abspath(args.work)
    os.makedirs(out, exist_ok=True)
    extra = {}
    try:
        extra["inputs_sha256"] = check_inputs()
        if not args.smoke:
            extra["gate_g0_from_smoke"] = check_gate(args.smoke_meta)
        ready = json.load(open(os.path.join(work, "env_ready.json")))
        extra["code"], extra["patches"], extra["pip_freeze"] = ready["code"], list(ready["patches"]), ready["pip_freeze"]
        random.seed(0)
        import numpy as np
        import torch
        np.random.seed(0)
        torch.manual_seed(0)
        session.update(G.env_record(log, work))
        prompts, mapping = json.load(open(PROMPTS_PATH)), load_mapping(MAPPING_PATH)
        from huggingface_hub import hf_hub_download
        pq_path = hf_hub_download(C.DATASET_REPO, C.PARQUET_NAME, repo_type="dataset", revision=C.DATASET_REVISION)
        items = load_items(pq_path)
        zip_path = hf_hub_download(C.DATASET_REPO, G.ZIP_NAME, repo_type="dataset", revision=C.DATASET_REVISION)
        extra["data"] = {"parquet_sha256": C.PARQUET_SHA256, "zip_sha256": G.sha256_file(zip_path),
                         "zip_size": os.path.getsize(zip_path)}
        ex = make_experts(work, log)
        ex.open_zip(zip_path)
        extra["patches"] += ex.patches + [{"file": "sympl/sympl_pipeline.py (call site)",
                                          "patch": "reasoning_category passed from ic022b/sympl_mapping.json"}]
        session["setup_s"] = time.time() - session["t0"]
        sel = select_items(items, smoke=args.smoke, n_shards=args.n_shards, shard=args.shard)
        final = bool(args.smoke) or args.shard == args.n_shards - 1
        v6_list = sorted([it for it in items if it["index"] in set(v6_ids(items))], key=lambda it: it["position"]) \
            if final else None
        gl = gate_items(items) if args.smoke else None
        v6, records = run_items(sel, ex, prompts, mapping, out, session, v6_list=v6_list, resume=args.resume,
                                smoke=args.smoke, gate_list=gl, log=log)
        if args.smoke:
            allrec = [json.loads(l) for l in open(os.path.join(out, "perception.jsonl")) if l.strip()]
            extra["gate_g0"] = gate_result(allrec, {it["index"]: it for it in items}, mapping)
            log("gate G0: " + json.dumps(extra["gate_g0"]))
        session["status"] = "complete"
        meta = finish(out, session, v6, extra)
        if args.smoke:
            log("projection: " + json.dumps(meta.get("projection")))
        return 0
    except Exception as e:
        session["status"] = "error"
        session["error"] = repr(e)[:2000]
        session["traceback"] = traceback.format_exc()[-6000:]
        log(session["traceback"])
        finish(out, session, None, extra)
        return 2


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="/kaggle/temp/ic022", help="temporary disk for env, code, weights, data")
    ap.add_argument("--out", default="/kaggle/working/ic022b_out")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true", help="6 dev ids per category + SymPL gate G0 on 20 dev facing ids")
    g.add_argument("--n-shards", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--smoke-meta", default=None, help="smoke run_meta.json; the full run starts only if G0 passed")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--in-venv", action="store_true", help=argparse.SUPPRESS)
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "merge":
        ap = argparse.ArgumentParser()
        ap.add_argument("out")
        ap.add_argument("shard_dirs", nargs="+")
        ap.add_argument("--smoke-dir", required=True)
        a = ap.parse_args(argv[1:])
        g = json.load(open(os.path.join(a.smoke_dir, "run_meta.json"))).get("gate_g0") or {}
        if not g.get("pass"):
            raise SystemExit(f"gate G0 not passed in the smoke output: {g}")
        meta = G.merge(a.out, a.shard_dirs, SPLIT_PATH, smoke_dir=a.smoke_dir)
        print(json.dumps({"sessions": len(meta["sessions"]), "total_wall_s": meta["total_wall_s"]}))
        return 0
    args = build_parser().parse_args(argv)
    if not args.smoke and not (0 <= args.shard < args.n_shards):
        raise SystemExit("--shard must be in [0, n_shards)")
    args._t0 = time.time()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(msg):
        s = time.strftime("%H:%M:%S") + " " + str(msg)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
    if args.in_venv:
        return run_in_venv(args, log)
    try:
        check_inputs()
        if not args.smoke:
            check_gate(args.smoke_meta)
        G.__file__ = os.path.abspath(__file__)  # G.bootstrap re-executes this script inside the environment
        G.bootstrap(args, log)  # does not return on success (execve)
    except Exception as e:
        session = {"t0": args._t0, "smoke": bool(args.smoke), "shard": None if args.smoke else args.shard,
                   "n_shards": None if args.smoke else args.n_shards, "status": "env_error", "error": repr(e)[:4000]}
        log(traceback.format_exc())
        finish(out, session, None, None)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

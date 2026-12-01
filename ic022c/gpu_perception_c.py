"""IC022c GPU perception (ic022c/PREREG.md sections 2, 3, 5, 6, 9 and 12). Blind: the 3DSRBench synthetic parquet is
read with the answer column projected out, the ViewSpatial JSON is parsed with the answer field dropped at parse
time, and the TSV image file is read through its header without accessing the answer column. Reuses the IC022
environment and expert wrappers of scripts/gpu_perception.py unchanged (isolated uv environment, pinned code, logged
patches, Orient-Anything confidence hook) and the IC022b SymPL category mapping, and adds:
  * two image sources: base64 images of the 3DSRBench synthetic TSV (matched by render file name) and
    ViewSpatial's val2017.zip; each image's SHA-256 is recorded;
  * the person_relative_direction category (X oriented, X and Y positioned; Y's box is the best box with
    IoU < 0.5 to X's box);
  * gate G0 in the smoke run (G0a SymPL parseable on >= 10 of the first 20 mapped items; G0b expert-ok on >= 14 of
    the first 20 ViewSpatial items), which the full run checks before it starts (--smoke-meta).
No UGA query bank is recorded (tau = -1).

Usage (host Python; see ic022c/RUN.md):
  python ic022c/gpu_perception_c.py --smoke --work W --out OUT_SMOKE
  python ic022c/gpu_perception_c.py --n-shards 1 --shard 0 --smoke-meta OUT_SMOKE/run_meta.json --work W --out OUT0
  python ic022c/gpu_perception_c.py merge CACHE OUT0 [OUT1 OUT2] --smoke-dir OUT_SMOKE
"""
import argparse
import base64
import csv
import hashlib
import io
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
from ic022b import questions as QB  # noqa: E402
from ic022c import constants as C  # noqa: E402
from ic022c import questions as Q  # noqa: E402

S_ANSWER_COL = "answer"  # never read
V_FIELDS = ("question_type", "image_path", "question", "choices")  # the only ViewSpatial fields kept
TSV_FIELDS = ("index", "image", "image_url")  # the only TSV columns accessed
SPLIT_PATH = os.path.join(HERE, "split.csv")
PROMPTS_PATH = os.path.join(REPO, "ic022b", "prompts.json")
MAPPING_PATH = os.path.join(REPO, "ic022b", "sympl_mapping.json")
FIXED_PATH = os.path.join(HERE, "fixed_choices.json")
EXCL_PATH = os.path.join(HERE, "exclusions.csv")
INPUT_SUMS = os.path.join(HERE, "INPUTS.sha256")
SLOTS = ("ref", "t1", "t2")
N_ITEMS, N_SYMPL = 1012, 190
COUNTS = {C.FACING: 76, C.PARALLEL: 62, C.SAME: 76, C.FRONT: 54, C.LEFT: 60, C.VIEW: 50, C.PRD: 634}


# ----------------------------------------------------------------------------------------------
# Inputs (label-free)
# ----------------------------------------------------------------------------------------------
def check_inputs(sums_path=INPUT_SUMS, repo=REPO):
    """Every file listed in ic022c/INPUTS.sha256 (paths relative to the repository) against its SHA-256."""
    got = {}
    for line in open(sums_path):
        parts = line.split()
        if len(parts) != 2:
            continue
        h = G.sha256_file(os.path.join(repo, parts[1]))
        if h != parts[0]:
            raise RuntimeError(f"{parts[1]} SHA-256 {h} != {parts[0]}")
        got[parts[1]] = h
    need = {"ic022c/split.csv", "ic022c/exclusions.csv", "ic022c/fixed_choices.json", "ic022b/prompts.json",
            "ic022b/sympl_mapping.json"}
    if set(got) != need:
        raise RuntimeError(f"INPUTS.sha256 lists {sorted(got)}, expected {sorted(need)}")
    return got


def _check_sha(path, want, what):
    if want is not None and G.sha256_file(path) != want:
        raise RuntimeError(f"{what} SHA-256 mismatch")


def s_rows_blind(path, expected_sha=C.S_PARQUET_SHA256):
    """3DSRBench synthetic metadata without the answer column: {qid: row}."""
    _check_sha(path, expected_sha, "3DSRBench synthetic parquet")
    import pyarrow.parquet as pq
    cols = [c for c in pq.read_schema(path).names if c != S_ANSWER_COL]
    table = pq.read_table(path, columns=cols)
    assert S_ANSWER_COL not in table.column_names
    return {str(r["qid"]): r for r in table.to_pylist()}


def _keep_v_fields(pairs):
    return {k: v for k, v in pairs if k in V_FIELDS}


def v_rows_blind(path, expected_sha=C.V_JSON_SHA256):
    """ViewSpatial rows with only question_type, image_path, question and choices (others dropped at parse)."""
    _check_sha(path, expected_sha, "ViewSpatial-Bench.json")
    with open(path) as f:
        rows = json.load(f, object_pairs_hook=_keep_v_fields)
    return rows


def load_items(s_parquet, v_json, split_path=SPLIT_PATH, s_sha=C.S_PARQUET_SHA256, v_sha=C.V_JSON_SHA256):
    """Items in split order: position, index, source, category, cluster, image, viewpoint, question, options."""
    srows, vrows = s_rows_blind(s_parquet, s_sha), v_rows_blind(v_json, v_sha)
    items = []
    for pos, s in enumerate(G.read_split(split_path)):
        it = {"position": pos, "index": s["index"], "source": s["source"], "category": s["category"],
              "cluster": s["cluster"], "image": s["image"], "viewpoint": s["viewpoint"] or None}
        if s["source"] == C.SRC_S:
            r = srows[s["index"]]
            if r["category"] != s["category"] or str(r["image_url"]) != s["image"]:
                raise RuntimeError(f"split row disagrees with the metadata for {s['index']}")
            it["question"] = r["question"]
            it["options"] = [r[k] for k in "ABCD" if isinstance(r.get(k), str) and r[k] and r[k].lower() != "nan"]
        else:
            r = vrows[int(s["index"][2:])]
            img = r["image_path"][0] if isinstance(r["image_path"], list) else r["image_path"]
            if r["question_type"] != C.V_TASK or img.split("ViewSpatial-Bench/", 1)[-1] != s["image"]:
                raise RuntimeError(f"split row disagrees with the metadata for {s['index']}")
            it["question"] = r["question"]
            it["options"] = Q.parse_v_choices(r["choices"])
            if it["options"] is None:
                raise RuntimeError(f"options of {s['index']} do not parse")
        items.append(it)
    return items


# ----------------------------------------------------------------------------------------------
# Item selection, gate, projection
# ----------------------------------------------------------------------------------------------
def gate_sympl_items(items):
    """G0a: first SMOKE_SYMPL_N SymPL-mapped S items in split order."""
    return [it for it in items if it["category"] in C.SYMPL_MAPPED][:C.SMOKE_SYMPL_N]


def gate_v_items(items):
    """G0b: first SMOKE_V_N ViewSpatial items in split order."""
    return [it for it in items if it["source"] == C.SRC_V][:C.SMOKE_V_N]


def smoke_items(items):
    """Perception in the smoke run: first SMOKE_PER_CATEGORY items of every category plus the G0b items."""
    ids = {it["index"] for it in gate_v_items(items)}
    for c in C.CATEGORIES:
        ids |= {it["index"] for it in [x for x in items if x["category"] == c][:C.SMOKE_PER_CATEGORY]}
    return [it for it in items if it["index"] in ids]


def select_items(items, smoke=False, n_shards=1, shard=0):
    if smoke:
        return smoke_items(items)
    if not (1 <= n_shards <= 3) or not (0 <= shard < n_shards):
        raise ValueError("need 1 <= n_shards <= 3 and 0 <= shard < n_shards")
    return [it for it in items if it["position"] % n_shards == shard]


def v6_ids(items):
    return [it["index"] for it in items][:C.V6_N]


def gate_result(records, items_by_id):
    """G0 from smoke records (label-free)."""
    na = oka = 0
    for r in records:
        if r.get("gate_item"):
            na += 1
            b2 = r.get("b2") or {}
            oka += QB.parse_sympl_answer(b2.get("raw"), b2.get("sympl_category"),
                                         items_by_id[r["index"]]["options"]) is not None
    want_v = [it["index"] for it in gate_v_items(list(sorted(items_by_id.values(), key=lambda x: x["position"])))]
    by = {r["index"]: r for r in records if not r.get("sympl_only")}
    nb = sum(1 for i in want_v if i in by)
    okb = sum(1 for i in want_v if i in by and by[i].get("expert_ok"))
    g0a = {"n": na, "parseable": oka, "min": C.SMOKE_SYMPL_MIN, "required_n": C.SMOKE_SYMPL_N,
           "pass": na == C.SMOKE_SYMPL_N and oka >= C.SMOKE_SYMPL_MIN}
    g0b = {"n": nb, "expert_ok": okb, "min": C.SMOKE_V_MIN, "required_n": C.SMOKE_V_N,
           "pass": nb == C.SMOKE_V_N and okb >= C.SMOKE_V_MIN}
    return {"G0a_sympl": g0a, "G0b_viewspatial": g0b, "pass": g0a["pass"] and g0b["pass"]}


def check_gate(smoke_meta_path):
    if not smoke_meta_path or not os.path.exists(smoke_meta_path):
        raise RuntimeError("full run needs --smoke-meta pointing to the smoke run_meta.json (gate G0)")
    g = json.load(open(smoke_meta_path)).get("gate_g0") or {}
    if not g.get("pass"):
        raise RuntimeError(f"gate G0 not passed in {smoke_meta_path}: {g}")
    return g


def project_hours(meta, counts=None, n_sympl=N_SYMPL):
    """Projected T4-hours from smoke timing (smoke session included), for 1-3 sessions."""
    counts = counts or COUNTS
    by = meta["timing_mean_by_category_s"]
    items_s = sum(sum(v for k, v in by[c].items() if k != "sympl") * n for c, n in counts.items() if c in by)
    items_s += meta.get("sympl_mean_s", 0.0) * n_sympl + meta.get("v6_s", 0.0)
    out = {}
    for n in (1, 2, 3):
        tot = (items_s + meta["setup_s"] * n + meta["wall_s"]) / 3600.0
        out[str(n)] = {"projected_t4_hours_incl_smoke": tot, "within_4h_cap": tot <= C.V8_MAX_T4_HOURS}
    return out


# ----------------------------------------------------------------------------------------------
# Detection helpers (pure)
# ----------------------------------------------------------------------------------------------
def all_boxes_from_gdino(boxes_cxcywh, scores, width, height):
    """Every box in pixel xyxy (clipped) with its score, highest score first (ties in output order)."""
    if boxes_cxcywh is None or len(scores) == 0:
        return []
    out = []
    for k, (b, s) in enumerate(zip(boxes_cxcywh, scores)):
        cx, cy, w, h = [float(v) for v in b]
        box = [max(0.0, (cx - w / 2) * width), max(0.0, (cy - h / 2) * height),
               min(float(width), (cx + w / 2) * width), min(float(height), (cy + h / 2) * height)]
        out.append((float(s), -k, box))
    out.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [(box, s) for s, _, box in out]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def pick_distinct(boxes, ref_box, thr=C.PRD_DISTINCT_IOU):
    """Highest-scoring (box, score) with IoU < thr to ref_box, or (None, 0.0)."""
    for b, s in boxes:
        if ref_box is None or iou(b, ref_box) < thr:
            return b, s
    return None, 0.0


# ----------------------------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------------------------
class ImageStore:
    """S images from the TSV (base64, matched by render file name), V images from val2017.zip."""

    def __init__(self, tsv_path=None, zip_path=None, wanted_s=()):
        self.s, self.zip, self.zip_names = {}, None, set()
        if tsv_path:
            self.s = read_tsv_images(tsv_path, set(wanted_s))
        if zip_path:
            import zipfile
            self.zip = zipfile.ZipFile(zip_path)
            self.zip_names = set(self.zip.namelist())

    def raw(self, item):
        """(bytes, source) or (None, error)."""
        if item["source"] == C.SRC_S:
            b = self.s.get(item["image"])
            return (b, "tsv") if b is not None else (None, "not in tsv")
        key = item["image"]
        if self.zip is not None and key in self.zip_names:
            return self.zip.read(key), "zip"
        return None, "not in zip"


def read_tsv_images(path, wanted):
    """{image_url: jpeg/png bytes} for the wanted render file names. Columns are located through the header and
    only index, image and image_url are accessed. A short image field is a reference to the row with that index."""
    csv.field_size_limit(1 << 31)
    by_index, url_field = {}, {}
    with open(path, newline="") as f:
        rd = csv.reader(f, delimiter="\t")
        head = next(rd)
        ci = {n: head.index(n) for n in TSV_FIELDS}
        for row in rd:
            idx, img, url = row[ci["index"]], row[ci["image"]], row[ci["image_url"]]
            if len(img) > 64:
                by_index[idx] = img
            if url in wanted and url not in url_field:
                url_field[url] = img
    out = {}
    for url, img in url_field.items():
        seen = 0
        while len(img) <= 64 and seen < 8:
            img = by_index.get(img.strip(), "")
            seen += 1
        if len(img) > 64:
            out[url] = base64.b64decode(img)
    return out


# ----------------------------------------------------------------------------------------------
# Per-item perception (experts passed in; runs with mocks in the unit tests)
# ----------------------------------------------------------------------------------------------
def sympl_category(item, mapping):
    if item["category"] not in C.S_CATEGORIES:
        return None, None
    return QB.sympl_category(item["question"], item["category"], mapping), QB.rule_id(item["question"], mapping)


def _sympl(rec, item, ex, img, mapping, tm):
    cat, rid = sympl_category(item, mapping)
    rec["b2"] = {"sympl_category": cat, "rule": rid, "raw": None, "wall_s": 0.0}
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
    """One cache record. ex: image -> (img, source, error, sha256), prepare_detection, detect, detect_all, depth,
    mirror, orient, front, vlm, sympl(img, question, sympl_category)."""
    tm = G.Timer()
    cat = item["category"]
    ref, t1, t2 = Q.names(item)
    names = {"ref": ref, "t1": t1, "t2": t2}
    slots = [s for s in SLOTS if names[s]]
    rec = {"index": item["index"], "source": item["source"], "category": cat, "position": item["position"],
           "names": names, "options": list(item["options"]), "image_source": None, "image_sha256": None,
           "image_size": None, "det": {s: None for s in slots}, "det_score": 0.0, "expert_ok": False,
           "expert_error": None, "K": None, "depth_shape": None, "P": {s: None for s in C.POSITIONED[cat]},
           "orient": {s: [] for s in C.ORIENTED[cat]},
           "front_frame": "sympl_source (x right, y down, z away from viewer)",
           "b1": None, "b6": None, "b2": None, "timing": None, "sympl_only": bool(sympl_only)}
    img, src, err, sha = tm.run("image", ex.image, item)
    rec["image_source"], rec["image_sha256"] = src, sha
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
            if cat == C.PRD and s == "t1":
                xb = rec["det"]["ref"]["box"] if rec["det"].get("ref") else None
                b, sc = pick_distinct(tm.run("detection", ex.detect_all, det_in, names[s], W, H), xb)
            else:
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
    try:
        rec["b6"] = {s: [tm.run("b6", ex.vlm, crop1[s], t.format(object=names[s]))
                         for t in prompts["B6_orientation_prompts"]] for s in C.ORIENTED[cat] if s in crop1}
    except Exception as e:
        errors.append("b6: " + repr(e)[:300])
    needed = set(C.ORIENTED[cat]) | set(C.POSITIONED[cat])
    ok = all(names.get(s) for s in needed) and all(rec["det"].get(s) is not None for s in needed)
    ok = ok and all(len(rec["orient"][s]) == 4 and all(G.finite(o["front"]) for o in rec["orient"][s])
                    for s in C.ORIENTED[cat])
    if C.NEEDS_DEPTH[cat]:
        ok = ok and rec["K"] is not None and all(rec["P"][s] is not None and G.finite(rec["P"][s])
                                                 for s in C.POSITIONED[cat])
    if not ok and not errors:
        miss = [f"{s} not detected" for s in sorted(needed) if rec["det"].get(s) is None]
        errors.append("; ".join(miss) or "incomplete expert output")
    rec["expert_ok"] = bool(ok)
    rec["expert_error"] = " | ".join(errors) if errors else None
    if run_sympl:
        _sympl(rec, item, ex, img, mapping, tm)
    rec["timing"] = tm.t
    return rec


def run_items(items, ex, prompts, mapping, out_dir, session, v6_list=None, resume=False, smoke=False,
              gate_list=None, log=print):
    """Perception of items (SymPL on mapped categories in the full run, on the G0a items in the smoke run)."""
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
            rs = (it["index"] in gate_ids) if smoke else True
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
            img = ex.image(it)[0]
            v6["replies"][it["index"]] = ex.vlm(img, G.b1_prompt(it, prompts)) if img is not None else None
        session["v6_s"] = time.time() - t0
    return v6, records


def finish(out_dir, session, v6=None, extra=None):
    session["wall_s"] = time.time() - session["t0"]
    meta = {"study": "IC022c", "sessions": [session], "v6": v6}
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
def make_experts(work, log, store):
    class RealExpertsC(G.RealExperts):
        def image(self, item):
            data, src = store.raw(item)
            if data is None:
                return None, "missing", src, None
            try:
                return self.Image.open(io.BytesIO(data)).convert("RGB"), src, None, hashlib.sha256(data).hexdigest()
            except Exception as e:
                return None, "missing", repr(e)[:200], hashlib.sha256(data).hexdigest()

        def detect_all(self, det_in, name, W, H):
            from groundingdino.util.inference import predict
            boxes, scores, _ = predict(model=self.det.detection_model, image=det_in, caption=name,
                                       box_threshold=G.BOX_THRESHOLD, text_threshold=G.TEXT_THRESHOLD)
            return all_boxes_from_gdino(boxes.tolist() if len(boxes) else None, scores.tolist(), W, H)

        def sympl(self, img, question, category):
            res, _ = self.sp.run_sympl(img, question, reasoning_category=category, trace_save_dir=self.trace,
                                       visualize_trace=False, return_conv_history=False)
            return res
    return RealExpertsC(work, log)


def download_data(extra):
    from huggingface_hub import hf_hub_download
    p = {"s_parquet": hf_hub_download(C.S_REPO, C.S_PARQUET, repo_type="dataset", revision=C.S_REVISION),
         "s_tsv": hf_hub_download(C.S_REPO, C.S_TSV, repo_type="dataset", revision=C.S_REVISION),
         "v_json": hf_hub_download(C.V_REPO, C.V_JSON, repo_type="dataset", revision=C.V_REVISION),
         "v_zip": hf_hub_download(C.V_REPO, C.V_ZIP, repo_type="dataset", revision=C.V_REVISION)}
    want = {"s_parquet": C.S_PARQUET_SHA256, "s_tsv": C.S_TSV_SHA256, "v_json": C.V_JSON_SHA256,
            "v_zip": C.V_ZIP_SHA256}
    extra["data"] = {}
    for k, path in p.items():
        h = G.sha256_file(path)
        extra["data"][k] = {"sha256": h, "size": os.path.getsize(path), "ok": h == want[k]}
        if h != want[k]:
            raise RuntimeError(f"{k} SHA-256 {h} != {want[k]}")
    return p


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
        prompts, mapping = json.load(open(PROMPTS_PATH)), QB.load_mapping(MAPPING_PATH)
        paths = download_data(extra)
        items = load_items(paths["s_parquet"], paths["v_json"])
        sel = select_items(items, smoke=args.smoke, n_shards=args.n_shards, shard=args.shard)
        final = bool(args.smoke) or args.shard == args.n_shards - 1
        v6_list = [it for it in items if it["index"] in set(v6_ids(items))] if final else None
        gl = gate_sympl_items(items) if args.smoke else None
        need = sel + (gl or []) + (v6_list or [])
        store = ImageStore(paths["s_tsv"], paths["v_zip"], wanted_s={it["image"] for it in need
                                                                       if it["source"] == C.SRC_S})
        ex = make_experts(work, log, store)
        extra["patches"] += ex.patches + [{"file": "sympl/sympl_pipeline.py (call site)",
                                          "patch": "reasoning_category passed from ic022b/sympl_mapping.json"}]
        session["setup_s"] = time.time() - session["t0"]
        v6, records = run_items(sel, ex, prompts, mapping, out, session, v6_list=v6_list, resume=args.resume,
                                smoke=args.smoke, gate_list=gl, log=log)
        if args.smoke:
            allrec = [json.loads(l) for l in open(os.path.join(out, "perception.jsonl")) if l.strip()]
            extra["gate_g0"] = gate_result(allrec, {it["index"]: it for it in items})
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
    ap.add_argument("--out", default="/kaggle/working/ic022c_out")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true",
                   help="4 items per category + the first 20 ViewSpatial items; SymPL on the first 20 mapped items")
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

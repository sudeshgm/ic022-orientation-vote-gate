#!/usr/bin/env python3
"""Blind GPU perception pass (PREREG.md sections 3, 5, 6; gpu_jobs/perception_job.md).

Runs the shared perception once per item and writes a per-item cache. It never reads the
`answer` column of the benchmark (the parquet is read with that column projected out) and
computes no accuracy.

Run modes (see gpu_jobs/perception_job.md for the run commands):
  --smoke                      first 12 dev ids of data/split.csv (timing + projection; never scored)
  --n-shards N --shard K       items at positions i with i mod N == K in data/split.csv order
  merge OUT_DIR SHARD_DIR...   combine shard outputs (and optionally the smoke output) into one cache

Outputs per session in --out: perception.jsonl, run_meta.json, SHA256SUMS.txt.

The first call (system Python) builds an isolated Python 3.10 environment with uv, installs the
pinned stack, clones the pinned code, applies the logged environment patches, downloads the
checkpoints, and re-executes this file inside that environment. The module imports only the
standard library at top level.
"""
import argparse
import hashlib
import io
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
import traceback

# ----------------------------------------------------------------------------------------------
# Pins (PREREG.md section 3, PREP_STEPS.md)
# ----------------------------------------------------------------------------------------------
DATASET_REPO = "ccvl/3DSRBench"
DATASET_REVISION = "5c90e422b68d0484d50a3ff06b3096ea7d288026"
PARQUET_NAME = "3dsrbench_v1-00000-of-00001.parquet"
PARQUET_SHA256 = "e304521774dacfa9ed61a07af859f9997cff9265409c9a8d03da5f89bb0a217c"
ZIP_NAME = "coco_images.zip"
ZIP_SIZE = 303448788
SPLIT_SHA256 = "5bb39c574b93474c614e42161e6f44c2dd3236d28ead627c3dcbbb5394a54ac5"
PROMPTS_SHA256 = "0934d437f561a85851b4c5c506e075579f7e7b824e214aa0ce3fe5c9179c6fd6"

SYMPL_URL = "https://github.com/AIRLABkhu/SymPL"
SYMPL_COMMIT = "384c75d0219dfaaf33280e01ebe5f0d2e19eeed3"
GDINO_URL = "https://github.com/IDEA-Research/GroundingDINO.git"
GDINO_COMMIT = "856dde20aee659246248e20734ef9ba5214f5e44"
DEPTHPRO_URL = "https://github.com/apple/ml-depth-pro.git"  # latest at run time; commit recorded
ORIENT_URL = "https://github.com/SpatialVision/Orient-Anything.git"
ORIENT_COMMIT = "759282c26e924988c952d6d33212c48349dc9aff"
VLM_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
VLM_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
CKPT_URLS = {
    "groundingdino_swint_ogc.pth": "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth",
    "depth_pro.pt": "https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt",
    "sam_vit_h_4b8939.pth": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
}
TORCH_INDEX = "https://download.pytorch.org/whl/cu121"
PINS = ["torch==2.4.1", "torchvision==0.19.1", "transformers==4.51.3", "accelerate==1.6.0",
        "qwen-vl-utils==0.0.10", "numpy==1.26.4"]
# SymPL setup/requirements.txt without pytorch3d and detectron2 (its numpy==1.23.4 is replaced by
# the numpy pin above; opencv-python is held below 4.12, whose wheels require numpy>=2),
# plus Grounding DINO's run-time requirements (it is used from source, not built).
SYMPL_REQS = ["python-box", "trimesh==4.7.4", "open3d==0.18.0",
              "segment-anything @ git+https://github.com/facebookresearch/segment-anything.git",
              "pyglet==1.5.27", "opencv-python==4.10.0.84"]
EXTRA_REQS = ["addict", "yapf", "timm", "supervision>=0.22.0", "pycocotools", "scipy", "matplotlib", "pyyaml",
              "huggingface_hub", "pandas", "pyarrow", "pillow"]

CATEGORIES = ("orientation_in_front_of", "orientation_on_the_left", "orientation_viewpoint")
VIEW = "orientation_viewpoint"
ANSWER_COL = "answer"  # never read
CROPS = ((1.0, False), (1.2, False), (0.9, False), (1.0, True))  # (scale, mirrored)
CROP_NAMES = ("s1.0", "s1.2", "s0.9", "s1.0_mirror")
DEPTH_SCALES = (0.92, 1.08)
VIEW_SIDES = ("front", "left", "back", "right")
SMOKE_N = 12
V6_N = 10
MAX_NEW_TOKENS = 16
BOX_THRESHOLD = 0.03
TEXT_THRESHOLD = 0.03

_Q_TWO = re.compile(r"If I stand at the (.+?)'s position facing where it is facing, is the (.+?) "
                    r"(?:on the left or right of me|in front of me or behind me)\?")
_Q_VIEW = re.compile(r"Which side of the (.+?) is facing the camera\?")


# ----------------------------------------------------------------------------------------------
# Pure helpers (standard library only; unit-tested without a GPU)
# ----------------------------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_split(path):
    import csv
    with open(path, newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def load_items(parquet_path, split_path, expected_parquet_sha=PARQUET_SHA256):
    """Items in data/split.csv order. The parquet is read with the answer column projected out."""
    if expected_parquet_sha is not None:
        got = sha256_file(parquet_path)
        if got != expected_parquet_sha:
            raise RuntimeError(f"parquet SHA-256 {got} != {expected_parquet_sha}")
    import pyarrow.parquet as pq
    names = pq.read_schema(parquet_path).names
    cols = [c for c in names if c != ANSWER_COL]
    table = pq.read_table(parquet_path, columns=cols)
    assert ANSWER_COL not in table.column_names
    rows = {str(r["index"]): r for r in table.to_pylist()}
    items = []
    for pos, s in enumerate(read_split(split_path)):
        r = rows[s["index"]]
        if r["category"] != s["category"]:
            raise RuntimeError(f"category mismatch for {s['index']}")
        opts = [r[k] for k in "ABCD" if isinstance(r.get(k), str) and r[k] and r[k].lower() != "nan"]
        items.append({"position": pos, "index": s["index"], "category": s["category"], "split": s["split"],
                      "question": r["question"], "options": opts, "image_url": r.get("image_url")})
    return items


def parse_names(question, category):
    """(ref, tgt) object names; tgt is None for viewpoint."""
    if category == VIEW:
        m = _Q_VIEW.search(question)
        return (m.group(1), None) if m else (None, None)
    m = _Q_TWO.search(question)
    return (m.group(1), m.group(2)) if m else (None, None)


def select_items(items, smoke=False, n_shards=1, shard=0):
    if smoke:
        return [it for it in items if it["split"] == "dev"][:SMOKE_N]
    if not (1 <= n_shards <= 3) or not (0 <= shard < n_shards):
        raise ValueError("need 1 <= n_shards <= 3 and 0 <= shard < n_shards")
    return [it for it in items if it["position"] % n_shards == shard]


def v6_ids(items):
    return [it["index"] for it in items if it["split"] == "dev"][:V6_N]


def is_final_session(smoke, n_shards, shard):
    """The V6 re-query runs in the final session: the smoke run, or shard n_shards - 1 (run it last)."""
    return bool(smoke) or shard == n_shards - 1


def lettered_options(options):
    return "\n".join(f"{l}. {o}" for l, o in zip("ABCD", options))


def b1_prompt(item, prompts):
    return prompts["B1_mcq_format"].format(question=item["question"], lettered_options=lettered_options(item["options"]),
                                           suffix=prompts["B1_mcq_suffix"])


def first_letter(reply):
    m = re.search(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", reply or "")
    return m.group(1) if m else None


def scaled_box(box, scale, width, height):
    x0, y0, x1, y1 = box
    cx, cy, w, h = (x0 + x1) / 2.0, (y0 + y1) / 2.0, (x1 - x0), (y1 - y0)
    return [max(0.0, cx - scale * w / 2.0), max(0.0, cy - scale * h / 2.0),
            min(float(width), cx + scale * w / 2.0), min(float(height), cy + scale * h / 2.0)]


def resize_long_side(size, long_side=512):
    w, h = size
    if w > h:
        return (long_side, max(1, int(long_side * h / w)))
    return (max(1, int(long_side * w / h)), long_side)


def position_from_depth(depth, K, box):
    """P = (X, -Y, -Z), Z = median depth over the central patch (half-width w/4, half-height h/4)."""
    import numpy as np
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = (x1 - x0) / 4.0, (y1 - y0) / 4.0
    H, W = depth.shape[:2]
    r0, r1 = int(max(0, cy - hh)), min(H, int(cy + hh) + 1)
    c0, c1 = int(max(0, cx - hw)), min(W, int(cx + hw) + 1)
    patch = np.asarray(depth[r0:r1, c0:c1], dtype=float)
    Z = float(np.median(patch))
    X = Z * (cx - K[0][2]) / K[0][0]
    Y = Z * (cy - K[1][2]) / K[1][1]
    return [X, -Y, -Z]


def mirror_azimuth(az):
    return (360.0 - az) % 360.0


def finite(v):
    import math
    try:
        return all(math.isfinite(float(x)) for x in v)
    except (TypeError, ValueError):
        return False


def boxes_from_gdino(boxes_cxcywh, scores, width, height):
    """Highest-scoring box in pixel xyxy (clipped) and its score, or (None, 0.0)."""
    if boxes_cxcywh is None or len(scores) == 0:
        return None, 0.0
    sc = [float(s) for s in scores]
    i = max(range(len(sc)), key=lambda k: (sc[k], -k))
    cx, cy, w, h = [float(v) for v in boxes_cxcywh[i]]
    box = [max(0.0, (cx - w / 2) * width), max(0.0, (cy - h / 2) * height),
           min(float(width), (cx + w / 2) * width), min(float(height), (cy + h / 2) * height)]
    return box, sc[i]


def write_jsonl_line(f, rec):
    f.write(json.dumps(rec, sort_keys=True) + "\n")
    f.flush()


def write_sums(out_dir, names=("perception.jsonl", "run_meta.json")):
    with open(os.path.join(out_dir, "SHA256SUMS.txt"), "w") as f:
        for n in names:
            p = os.path.join(out_dir, n)
            if os.path.exists(p):
                f.write(f"{sha256_file(p)}  {n}\n")


def check_sums(out_dir):
    p = os.path.join(out_dir, "SHA256SUMS.txt")
    ok = os.path.exists(p)
    if ok:
        for line in open(p):
            parts = line.split()
            if len(parts) == 2:
                ok = ok and sha256_file(os.path.join(out_dir, parts[1])) == parts[0]
    return ok


def project_hours(meta, n_items=525, n_test=400):
    """Projected T4-hours from the smoke timing, for 1-3 sessions."""
    t = meta["timing_mean_s"]
    per_item = sum(v for k, v in t.items() if k != "sympl")
    items_s = per_item * n_items + t.get("sympl", 0.0) * n_test + meta.get("v6_s", 0.0)
    setup = meta["setup_s"]
    out = {}
    for n in (1, 2, 3):
        total = (items_s + setup * n + meta["wall_s"]) / 3600.0  # includes the smoke session itself
        out[str(n)] = {"projected_t4_hours_incl_smoke": total, "within_4h_cap": total <= 4.0}
    return out


# ----------------------------------------------------------------------------------------------
# Per-item perception (experts are passed in, so this runs with mocks in the unit tests)
# ----------------------------------------------------------------------------------------------
class Timer:
    def __init__(self):
        self.t = {}

    def run(self, name, fn, *a, **k):
        t0 = time.time()
        try:
            return fn(*a, **k)
        finally:
            self.t[name] = self.t.get(name, 0.0) + (time.time() - t0)


def perceive_item(item, ex, prompts, run_sympl):
    """One cache record. `ex` provides: image(item) -> (PIL image or None, source, error);
    detect(det_input, name, W, H) -> (box, score); prepare_detection(img); depth(img) -> (depth, K);
    orient(crop) -> dict(azimuth, polar, rotation, confidence); front(az, pol) -> list;
    vlm(img, text) -> str; sympl(img, question) -> str; Image ops crop/mirror/resize via PIL."""
    tm = Timer()
    ref, tgt = parse_names(item["question"], item["category"])
    rec = {"index": item["index"], "category": item["category"], "split": item["split"],
           "position": item["position"], "ref": ref, "tgt": tgt, "image_source": None, "image_size": None,
           "det": {"ref": None, "tgt": None}, "det_score": 0.0, "expert_ok": False, "expert_error": None,
           "K": None, "depth_shape": None, "P_ref": None, "P_tgt": None, "P_tgt_092": None, "P_tgt_108": None,
           "orient": [], "front_frame": "sympl_source (x right, y down, z away from viewer)",
           "b1": None, "b6": None, "uga_view": None, "uga_attr": None, "b2": None, "timing": None}
    img, src, err = tm.run("image", ex.image, item)
    rec["image_source"] = src
    if img is None:
        rec["expert_error"] = f"image: {err}"
        rec["b1"] = {"prompt": b1_prompt(item, prompts), "reply": None, "letter": None, "error": "no image"}
        if run_sympl:
            rec["b2"] = {"raw": "fail : no image", "wall_s": 0.0}
        rec["timing"] = tm.t
        return rec
    W, H = img.size
    rec["image_size"] = [W, H]
    # B1 (full image)
    p = b1_prompt(item, prompts)
    try:
        reply = tm.run("b1", ex.vlm, img, p)
        rec["b1"] = {"prompt": p, "reply": reply, "letter": first_letter(reply)}
    except Exception as e:  # recorded; unparseable B1 gives option A downstream
        rec["b1"] = {"prompt": p, "reply": None, "letter": None, "error": repr(e)[:300]}
    errors = []
    crop1 = None
    try:
        det_in = tm.run("detection", ex.prepare_detection, img)
        if ref:
            b, s = tm.run("detection", ex.detect, det_in, ref, W, H)
            rec["det"]["ref"] = None if b is None else {"box": b, "score": s}
        if tgt:
            b, s = tm.run("detection", ex.detect, det_in, tgt, W, H)
            rec["det"]["tgt"] = None if b is None else {"box": b, "score": s}
        sr = rec["det"]["ref"]["score"] if rec["det"]["ref"] else 0.0
        if item["category"] == VIEW:
            rec["det_score"] = sr
        else:
            st = rec["det"]["tgt"]["score"] if rec["det"]["tgt"] else 0.0
            rec["det_score"] = min(sr, st)
    except Exception as e:
        errors.append("detection: " + repr(e)[:300])
    depth = K = None
    try:
        depth, K = tm.run("depth", ex.depth, img)
        rec["K"] = [[float(v) for v in row] for row in K]
        rec["depth_shape"] = list(depth.shape[:2])
    except Exception as e:
        errors.append("depth: " + repr(e)[:300])
    if rec["det"]["ref"] is not None:
        rbox = rec["det"]["ref"]["box"]
        try:
            for (scale, mirrored), name in zip(CROPS, CROP_NAMES):
                bb = scaled_box(rbox, scale, W, H)
                crop = img.crop(tuple(bb))
                if mirrored:
                    crop = ex.mirror(crop)
                crop = crop.resize(resize_long_side(crop.size))
                if name == "s1.0":
                    crop1 = crop
                o = tm.run("orientation", ex.orient, crop)
                az_used = mirror_azimuth(o["azimuth"]) if mirrored else float(o["azimuth"])
                front = [float(v) for v in ex.front(az_used, o["polar"])]
                rec["orient"].append({"crop": name, "scale": scale, "mirrored": mirrored, "crop_box": bb,
                                      "azimuth_raw": float(o["azimuth"]), "polar": float(o["polar"]),
                                      "rotation": float(o["rotation"]), "azimuth": az_used,
                                      "confidence": float(o["confidence"]), "front": front})
        except Exception as e:
            errors.append("orientation: " + repr(e)[:300])
        if depth is not None:
            try:
                rec["P_ref"] = position_from_depth(depth, K, rbox)
                if tgt and rec["det"]["tgt"] is not None:
                    pt = position_from_depth(depth, K, rec["det"]["tgt"]["box"])
                    rec["P_tgt"] = pt
                    rec["P_tgt_092"] = [v * DEPTH_SCALES[0] for v in pt]
                    rec["P_tgt_108"] = [v * DEPTH_SCALES[1] for v in pt]
            except Exception as e:
                errors.append("position: " + repr(e)[:300])
    # VLM queries on the scale-1.0 reference crop (B6 and the UGA query bank)
    if crop1 is not None:
        try:
            rec["b6"] = {"replies": [tm.run("b6", ex.vlm, crop1, t.format(object=ref))
                                     for t in prompts["B6_orientation_prompts"]]}
        except Exception as e:
            errors.append("b6: " + repr(e)[:300])
        try:
            if item["category"] == VIEW:
                rec["uga_view"] = {s: tm.run("uga_bank", ex.vlm, crop1,
                                             prompts["UGA_viewpoint_query"].format(side=s, object=ref))
                                   for s in VIEW_SIDES}
            else:
                rec["uga_attr"] = {k: tm.run("uga_bank", ex.vlm, crop1, t.format(object=ref))
                                   for k, t in sorted(prompts["UGA_attribute_queries"].items())}
        except Exception as e:
            errors.append("uga_bank: " + repr(e)[:300])
    two = item["category"] != VIEW
    ok = (rec["det"]["ref"] is not None and (not two or rec["det"]["tgt"] is not None)
          and rec["K"] is not None and len(rec["orient"]) == 4
          and all(finite(o["front"]) for o in rec["orient"])
          and rec["P_ref"] is not None and finite(rec["P_ref"])
          and (not two or (rec["P_tgt"] is not None and finite(rec["P_tgt"]))))
    if not ok and not errors:
        missing = []
        if rec["det"]["ref"] is None:
            missing.append("reference not detected")
        if two and rec["det"]["tgt"] is None:
            missing.append("target not detected")
        errors.append("; ".join(missing) or "incomplete expert output")
    rec["expert_ok"] = bool(ok)
    rec["expert_error"] = " | ".join(errors) if errors else None
    if run_sympl:
        t0 = time.time()
        try:
            raw = str(ex.sympl(img, item["question"]))
        except Exception as e:
            raw = "fail : exception " + repr(e)[:300]
        rec["b2"] = {"raw": raw, "wall_s": time.time() - t0}
        tm.t["sympl"] = rec["b2"]["wall_s"]
    rec["timing"] = tm.t
    return rec


def run_items(items, ex, prompts, out_dir, session, v6_list=None, resume=False, smoke=False, log=print):
    """Loop over items, append to perception.jsonl, then write run_meta.json and SHA256SUMS.txt."""
    os.makedirs(out_dir, exist_ok=True)
    pj = os.path.join(out_dir, "perception.jsonl")
    done = set()
    if resume and os.path.exists(pj):
        for line in open(pj):
            if line.strip():
                done.add(json.loads(line)["index"])
    elif os.path.exists(pj):
        os.replace(pj, pj + f".previous.{int(time.time())}")
    t_items = time.time()
    sums = {}
    with open(pj, "a") as f:
        for n, it in enumerate(items):
            if it["index"] in done:
                continue
            rec = perceive_item(it, ex, prompts, run_sympl=(it["split"] == "test" or smoke))
            write_jsonl_line(f, rec)
            for k, v in rec["timing"].items():
                sums.setdefault(k, []).append(v)
            if n % 25 == 0:
                log(f"item {n + 1}/{len(items)} {it['index']} expert_ok={rec['expert_ok']} "
                    f"{sum(rec['timing'].values()):.1f}s")
    session["items_s"] = time.time() - t_items
    session["n_items"] = len(items)
    session["timing_mean_s"] = {k: sum(v) / len(v) for k, v in sums.items()}
    session["timing_total_s"] = {k: sum(v) for k, v in sums.items()}
    v6 = None
    if v6_list:
        t0 = time.time()
        v6 = {"ids": [it["index"] for it in v6_list], "replies": {}}
        for it in v6_list:
            img, _, _ = ex.image(it)
            v6["replies"][it["index"]] = ex.vlm(img, b1_prompt(it, prompts)) if img is not None else None
        session["v6_s"] = time.time() - t0
    return v6


def finish(out_dir, session, v6=None, extra=None):
    session["wall_s"] = time.time() - session["t0"]
    meta = {"sessions": [session], "v6": v6}
    if extra:
        meta.update(extra)
    if session.get("smoke") and "timing_mean_s" in session and "setup_s" in session:
        meta["projection"] = project_hours({**session, "wall_s": session["wall_s"]})
    with open(os.path.join(out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True, default=str)
    write_sums(out_dir)
    return meta


def merge(out_dir, shard_dirs, split_path, smoke_dir=None):
    """Combine shard outputs into one cache (perception.jsonl in split order, run_meta.json, SHA256SUMS.txt)."""
    split = read_split(split_path)
    order = {r["index"]: k for k, r in enumerate(split)}
    recs, sessions, v6, metas = {}, [], None, []
    shards = set()
    n_set = set()
    for d in shard_dirs:
        if not check_sums(d):
            raise RuntimeError(f"SHA256SUMS mismatch in {d}")
        meta = json.load(open(os.path.join(d, "run_meta.json")))
        for s in meta["sessions"]:
            if s.get("smoke"):
                raise RuntimeError(f"{d} is a smoke output")
            shards.add(s["shard"])
            n_set.add(s["n_shards"])
            sessions.append(s)
        if meta.get("v6"):
            v6 = meta["v6"]
        metas.append({k: v for k, v in meta.items() if k not in ("sessions", "v6")})
        for line in open(os.path.join(d, "perception.jsonl")):
            if line.strip():
                r = json.loads(line)
                if r["index"] in recs:
                    raise RuntimeError(f"duplicate item {r['index']}")
                recs[r["index"]] = r
    if len(n_set) != 1 or shards != set(range(next(iter(n_set)))):
        raise RuntimeError(f"incomplete shard set {sorted(shards)} of {sorted(n_set)}")
    missing = [i for i in order if i not in recs]
    if missing:
        raise RuntimeError(f"{len(missing)} items missing, e.g. {missing[:3]}")
    if smoke_dir:
        if not check_sums(smoke_dir):
            raise RuntimeError("SHA256SUMS mismatch in smoke output")
        sm = json.load(open(os.path.join(smoke_dir, "run_meta.json")))
        sessions = [s for s in sm["sessions"] if s.get("smoke")] + sessions
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "perception.jsonl"), "w") as f:
        for i in sorted(recs, key=lambda x: order[x]):
            write_jsonl_line(f, recs[i])
    meta = {"sessions": sessions, "v6": v6, "session_meta": metas,
            "total_wall_s": sum(float(s.get("wall_s", 0)) for s in sessions)}
    with open(os.path.join(out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True, default=str)
    write_sums(out_dir)
    return meta


# ----------------------------------------------------------------------------------------------
# Environment (isolated uv venv, pinned code, logged patches)
# ----------------------------------------------------------------------------------------------
P3D_SHIM = '''"""pytorch3d.renderer.look_at_view_transform in pure torch, same math as pytorch3d
(look_at_rotation, then T = -R^T C); only the functions SymPL uses."""
import math
import torch
import torch.nn.functional as F


def camera_position_from_spherical_angles(distance, elevation, azimuth, degrees=True, device="cpu"):
    dist, elev, azim = [torch.as_tensor(x, dtype=torch.float32, device=device).reshape(-1) for x in (distance, elevation, azimuth)]
    if degrees:
        elev = math.pi / 180.0 * elev
        azim = math.pi / 180.0 * azim
    x = dist * torch.cos(elev) * torch.sin(azim)
    y = dist * torch.sin(elev)
    z = dist * torch.cos(elev) * torch.cos(azim)
    return torch.stack([x, y, z], dim=1)


def look_at_rotation(camera_position, at=((0, 0, 0),), up=((0, 1, 0),), device="cpu"):
    camera_position, at, up = [torch.as_tensor(x, dtype=torch.float32, device=device).reshape(-1, 3) for x in (camera_position, at, up)]
    z_axis = F.normalize(at - camera_position, eps=1e-5)
    x_axis = F.normalize(torch.cross(up.expand_as(z_axis), z_axis, dim=1), eps=1e-5)
    y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=1), eps=1e-5)
    is_close = torch.isclose(x_axis, torch.tensor(0.0, device=x_axis.device), atol=5e-3).all(dim=1, keepdim=True)
    if is_close.any():
        replacement = F.normalize(torch.cross(y_axis, z_axis, dim=1), eps=1e-5)
        x_axis = torch.where(is_close, replacement, x_axis)
    R = torch.cat((x_axis[:, None, :], y_axis[:, None, :], z_axis[:, None, :]), dim=1)
    return R.transpose(1, 2)


def look_at_view_transform(dist=1.0, elev=0.0, azim=0.0, degrees=True, eye=None, at=((0, 0, 0),), up=((0, 1, 0),), device="cpu"):
    if eye is not None:
        C = torch.as_tensor(eye, dtype=torch.float32, device=device).reshape(-1, 3)
    else:
        C = camera_position_from_spherical_angles(dist, elev, azim, degrees=degrees, device=device)
        C = C + torch.as_tensor(at, dtype=torch.float32, device=device).reshape(-1, 3)
    R = look_at_rotation(C, at, up, device=device)
    T = -torch.bmm(R.transpose(1, 2), C[:, :, None])[:, :, 0]
    return R, T
'''


def patch_unmatched_triple_quote(path):
    """Drop the last line that is only a triple quote when the count is odd. Returns the dropped line number."""
    tq = "'" * 3
    lines = open(path).read().split("\n")
    idx = [i for i, l in enumerate(lines) if l.strip() == tq]
    if len(idx) % 2 == 1:
        del lines[idx[-1]]
        open(path, "w").write("\n".join(lines))
        return idx[-1] + 1
    return None


def patch_gdino_pure_torch(path):
    s = open(path).read()
    old = "if torch.cuda.is_available() and value.is_cuda:"
    if old not in s:
        raise RuntimeError("Grounding DINO deformable-attention dispatch line not found")
    open(path, "w").write(s.replace(old, "if False:  # pure-PyTorch multi-scale deformable attention", 1))
    return True


def setup_commands(work, py):
    """Pinned install commands (uv) run with the system Python."""
    venv = os.path.join(work, "venv")
    vpy = os.path.join(venv, "bin", "python")
    cons = os.path.join(work, "constraints.txt")
    return venv, vpy, cons, [
        [py, "-m", "pip", "install", "-q", "uv"],
        [py, "-m", "uv", "venv", "-p", "3.10", venv],
        [py, "-m", "uv", "pip", "install", "--python", vpy, "--index-url", TORCH_INDEX,
         "torch==2.4.1", "torchvision==0.19.1"],
        [py, "-m", "uv", "pip", "install", "--python", vpy, "-c", cons] + PINS[2:] + SYMPL_REQS + EXTRA_REQS,
    ]


def sh(cmd, log, cwd=None, env=None):
    log("$ " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
    return r.stdout


def git_checkout(url, dest, commit, log):
    if not os.path.isdir(os.path.join(dest, ".git")):
        sh(["git", "clone", "-q", url, dest], log)
    if commit:
        sh(["git", "-C", dest, "checkout", "-q", commit], log)
    return sh(["git", "-C", dest, "rev-parse", "HEAD"], log).strip()


def bootstrap(args, log):
    """System-Python stage: build the environment, then re-execute inside it."""
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    env_info = {"patches": [], "code": {}}
    venv, vpy, cons, cmds = setup_commands(work, sys.executable)
    with open(cons, "w") as f:
        f.write("\n".join(PINS) + "\n")
    ready = os.path.join(work, "env_ready.json")
    if not os.path.exists(ready):
        for c in cmds:
            sh(c, log)
        sroot = os.path.join(work, "SymPL")
        src = os.path.join(sroot, "sympl", "vision_modules", "src")
        env_info["code"]["SymPL"] = git_checkout(SYMPL_URL, sroot, SYMPL_COMMIT, log)
        os.makedirs(os.path.join(src, "checkpoints"), exist_ok=True)
        env_info["code"]["GroundingDINO"] = git_checkout(GDINO_URL, os.path.join(src, "GroundingDINO"), GDINO_COMMIT, log)
        env_info["code"]["ml-depth-pro"] = git_checkout(DEPTHPRO_URL, os.path.join(src, "ml-depth-pro"), None, log)
        env_info["code"]["Orient-Anything"] = git_checkout(ORIENT_URL, os.path.join(src, "orient_anything"), ORIENT_COMMIT, log)
        sh([sys.executable, "-m", "uv", "pip", "install", "--python", vpy, "-c", cons, "-e",
            os.path.join(src, "ml-depth-pro")], log)
        # logged environment patches (PREREG.md section 3; none changes any computation)
        line = patch_unmatched_triple_quote(os.path.join(sroot, "sympl", "vision_modules", "detection.py"))
        env_info["patches"].append({"file": "sympl/vision_modules/detection.py",
                                    "patch": "drop unmatched triple-quote line", "line": line})
        patch_gdino_pure_torch(os.path.join(src, "GroundingDINO", "groundingdino", "models", "GroundingDINO",
                                            "ms_deform_attn.py"))
        env_info["patches"].append({"file": "GroundingDINO/groundingdino/models/GroundingDINO/ms_deform_attn.py",
                                    "patch": "pure-PyTorch deformable attention (CUDA extension not built)"})
        shim = os.path.join(work, "shim", "pytorch3d")
        os.makedirs(shim, exist_ok=True)
        open(os.path.join(shim, "__init__.py"), "w").write("")
        open(os.path.join(shim, "renderer.py"), "w").write(P3D_SHIM)
        sp = sh([vpy, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], log).strip()
        with open(os.path.join(sp, "ic022_paths.pth"), "w") as f:
            f.write(os.path.join(work, "shim") + "\n" + sroot + "\n" + os.path.join(sroot, "sympl", "vision_modules") + "\n"
                    + os.path.join(src, "GroundingDINO") + "\n")
        env_info["patches"].append({"file": "pytorch3d.renderer",
                                    "patch": "pure-torch look_at_view_transform with identical math (shim package)"})
        ck = os.path.join(src, "checkpoints")
        for name, url in CKPT_URLS.items():
            dst = os.path.join(ck, name)
            if not os.path.exists(dst):
                sh(["curl", "-sSL", "--fail", "-o", dst + ".part", url], log)
                os.replace(dst + ".part", dst)
        sh([vpy, os.path.join(sroot, "setup", "download_orient_anything.py"), "--cache_dir", ck], log, cwd=sroot)
        env_info["pip_freeze"] = sh([sys.executable, "-m", "uv", "pip", "freeze", "--python", vpy], log)
        with open(ready, "w") as f:
            json.dump(env_info, f, indent=2)
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
        env.pop(k, None)
    env["IC022_T0"] = str(args._t0)
    env["HF_HOME"] = os.path.join(work, "hf")
    argv = [vpy, os.path.abspath(__file__)] + sys.argv[1:] + ["--in-venv"]
    log("re-executing inside the isolated environment")
    os.execve(vpy, argv, env)


class RealExperts:
    """Loads released SymPL (and through it Grounding DINO, Depth Pro, Orient-Anything, Qwen2.5-VL-3B)."""

    def __init__(self, work, log):
        import numpy as np
        import torch
        from PIL import Image, ImageOps
        self.np, self.torch, self.Image, self.ImageOps = np, torch, Image, ImageOps
        self.work = work
        sroot = os.path.join(work, "SymPL")
        os.chdir(sroot)
        import yaml
        from box import Box
        from huggingface_hub import snapshot_download
        vlm_path = snapshot_download(VLM_ID, revision=VLM_REVISION)
        import sympl.vlms.vlm_qwenvl2_5 as vq
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        def load_model_fp16(self_, config, device="cuda"):
            self_.vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                config.pretrained_model, torch_dtype=torch.float16, device_map=device)
            self_.processor = AutoProcessor.from_pretrained(config.pretrained_model)
        vq.ModelQwenVL2_5.load_model = load_model_fp16
        self.patches = [{"file": "sympl/vlms/vlm_qwenvl2_5.py",
                         "patch": f"VLM loaded from {VLM_ID}@{VLM_REVISION} in float16 (T4 has no bfloat16)"}]
        cfg = Box(yaml.load(open(os.path.join(sroot, "sympl", "configs", "qwenvl2_5_7b_instruct.yaml")),
                            Loader=yaml.FullLoader))
        cfg.vlm.pretrained_model = vlm_path
        from sympl.sympl_pipeline import SymPL
        self.sp = SymPL(cfg, device_vlm="cuda:0", device_vision="cuda:0")
        self.det, self.dep, self.ori, self.vlm_model = (self.sp.detection_module, self.sp.depth_module,
                                                         self.sp.orientation_module, self.sp.vlm_model)
        self._last_logits = None
        self.ori.orientation_model.register_forward_hook(self._hook)
        self.trace = os.path.join(work, "trace")
        os.makedirs(self.trace, exist_ok=True)
        self.zip = None
        self.zip_names = set()

    def _hook(self, module, inputs, output):
        self._last_logits = output.detach().float().cpu()

    def open_zip(self, path):
        import zipfile
        self.zip = zipfile.ZipFile(path)
        self.zip_names = set(self.zip.namelist())

    def image(self, item):
        url = str(item.get("image_url") or "")
        key = "coco_images/" + url.split("cocodataset.org/", 1)[-1] if "cocodataset.org/" in url else None
        try:
            if key and key in self.zip_names:
                return self.Image.open(io.BytesIO(self.zip.read(key))).convert("RGB"), "zip", None
        except Exception as e:
            zerr = repr(e)
        else:
            zerr = "not in zip"
        try:
            import urllib.request
            data = urllib.request.urlopen(url, timeout=60).read()
            return self.Image.open(io.BytesIO(data)).convert("RGB"), "url", None
        except Exception as e:
            return None, "missing", f"{zerr}; url: {repr(e)[:200]}"

    def prepare_detection(self, img):
        return self.det.detection_process_image(img)[1]

    def detect(self, det_in, name, W, H):
        from groundingdino.util.inference import predict
        boxes, scores, _ = predict(model=self.det.detection_model, image=det_in, caption=name,
                                   box_threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD)
        return boxes_from_gdino(boxes.tolist() if len(boxes) else None, scores.tolist(), W, H)

    def depth(self, img):
        return self.dep.run_depth_intrinsic_estimation(img)

    def mirror(self, crop):
        return self.ImageOps.mirror(crop)

    def orient(self, crop):
        self._last_logits = None
        a = self.ori.get_3angle(crop)  # SymPL wrapper, unchanged
        conf = self.torch.softmax(self._last_logits[:, -2:], dim=-1)[0][0].item()  # PREREG_ADDENDA A2
        return {"azimuth": float(a[0]), "polar": float(a[1]), "rotation": float(a[2]), "confidence": conf}

    def front(self, az, pol):
        return self.ori.orientation_to_front_direction(az, pol).tolist()

    def vlm(self, img, text):
        with self.torch.no_grad():
            return self.vlm_model.process_messages(
                [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": text}]}],
                max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=0.0)

    def sympl(self, img, question):
        res, _ = self.sp.run_sympl(img, question, trace_save_dir=self.trace, visualize_trace=False,
                                   return_conv_history=False)
        return res


def foreign_site_paths(path_list, allowed_roots):
    """sys.path entries that are site/dist-packages outside the isolated environment."""
    bad = []
    for p in path_list:
        if ("site-packages" in p or "dist-packages" in p) and not any(
                os.path.abspath(p).startswith(os.path.abspath(r)) for r in allowed_roots):
            bad.append(p)
    return bad


def env_record(log, work):
    bad = foreign_site_paths(sys.path, [sys.prefix, work])
    if bad or sys.prefix == sys.base_prefix:
        raise RuntimeError(f"not isolated: prefix={sys.prefix} foreign={bad}")
    import torch
    import transformers
    import accelerate
    info = {"python": platform.python_version(), "sys_prefix": sys.prefix, "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "accelerate": accelerate.__version__,
            "cuda_available": torch.cuda.is_available()}
    info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    from transformers import BertModel, Qwen2_5_VLForConditionalGeneration  # noqa: F401  (required by the spec)
    info["import_check"] = "from transformers import BertModel, Qwen2_5_VLForConditionalGeneration: ok"
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device")
    log(json.dumps(info))
    return info


def run_in_venv(args, log):
    session = {"t0": float(os.environ.get("IC022_T0", args._t0)), "smoke": bool(args.smoke),
               "shard": None if args.smoke else args.shard, "n_shards": None if args.smoke else args.n_shards,
               "status": "started"}
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    work = os.path.abspath(args.work)
    extra = {}
    try:
        ready = json.load(open(os.path.join(work, "env_ready.json")))
        extra["code"], extra["patches"], extra["pip_freeze"] = ready["code"], list(ready["patches"]), ready["pip_freeze"]
        random.seed(0)
        import numpy as np
        import torch
        np.random.seed(0)
        torch.manual_seed(0)
        session.update(env_record(log, work))
        repo = os.path.abspath(args.repo)
        split_path, prompts_path = os.path.join(repo, "data", "split.csv"), os.path.join(repo, "prompts.json")
        for p, h in ((split_path, SPLIT_SHA256), (prompts_path, PROMPTS_SHA256)):
            if sha256_file(p) != h:
                raise RuntimeError(f"{p} SHA-256 mismatch")
        prompts = json.load(open(prompts_path))
        from huggingface_hub import hf_hub_download
        pq_path = hf_hub_download(DATASET_REPO, PARQUET_NAME, repo_type="dataset", revision=DATASET_REVISION)
        items = load_items(pq_path, split_path)  # SHA-256 checked; answer column never read
        zip_path = hf_hub_download(DATASET_REPO, ZIP_NAME, repo_type="dataset", revision=DATASET_REVISION)
        extra["data"] = {"parquet_sha256": PARQUET_SHA256, "zip_sha256": sha256_file(zip_path),
                         "zip_size": os.path.getsize(zip_path)}
        ex = RealExperts(work, log)
        ex.open_zip(zip_path)
        extra["patches"] += ex.patches
        ck = os.path.join(work, "SymPL", "sympl", "vision_modules", "src", "checkpoints")
        extra["checkpoints_sha256"] = {n: sha256_file(os.path.join(ck, n)) for n in CKPT_URLS}
        oa = [os.path.join(r, f) for r, _, fs in os.walk(ck) for f in fs if f == "dino_weight.pt"]
        extra["checkpoints_sha256"]["orient_anything_dino_weight.pt"] = sha256_file(oa[0]) if oa else None
        session["setup_s"] = time.time() - session["t0"]
        sel = select_items(items, smoke=args.smoke, n_shards=args.n_shards, shard=args.shard)
        final = is_final_session(args.smoke, args.n_shards, args.shard)
        v6_list = [it for it in items if it["index"] in set(v6_ids(items))] if final else None
        v6_list = sorted(v6_list, key=lambda it: it["position"]) if v6_list else None
        v6 = run_items(sel, ex, prompts, out, session, v6_list=v6_list, resume=args.resume, smoke=args.smoke, log=log)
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
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="repository root (data/split.csv, prompts.json)")
    ap.add_argument("--work", default="/kaggle/temp/ic022", help="temporary disk for env, code, weights, data")
    ap.add_argument("--out", default="/kaggle/working/ic022_out", help="output directory (three small files)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true", help="first 12 dev ids only (timing + projection)")
    g.add_argument("--n-shards", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="skip items already in --out/perception.jsonl")
    ap.add_argument("--in-venv", action="store_true", help=argparse.SUPPRESS)
    return ap


def build_merge_parser():
    ap = argparse.ArgumentParser(prog="gpu_perception.py merge")
    ap.add_argument("out")
    ap.add_argument("shard_dirs", nargs="+")
    ap.add_argument("--smoke-dir", default=None)
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "merge":
        a = build_merge_parser().parse_args(argv[1:])
        meta = merge(a.out, a.shard_dirs, os.path.join(a.repo, "data", "split.csv"), smoke_dir=a.smoke_dir)
        print(json.dumps({"sessions": len(meta["sessions"]), "total_wall_s": meta["total_wall_s"]}))
        return 0
    args = build_parser().parse_args(argv)
    if not args.smoke and not (0 <= args.shard < args.n_shards):
        raise SystemExit("--shard must be in [0, n_shards)")
    args._t0 = time.time()
    os.makedirs(os.path.abspath(args.out), exist_ok=True)
    logf = open(os.path.join(os.path.abspath(args.out), "log.txt"), "a")

    def log(msg):
        s = time.strftime("%H:%M:%S") + " " + str(msg)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
    if args.in_venv:
        return run_in_venv(args, log)
    try:
        bootstrap(args, log)  # does not return on success (execve)
    except Exception as e:
        session = {"t0": args._t0, "smoke": bool(args.smoke), "shard": None if args.smoke else args.shard,
                   "n_shards": None if args.smoke else args.n_shards, "status": "env_error",
                   "error": repr(e)[:4000]}
        log(traceback.format_exc())
        finish(os.path.abspath(args.out), session, None, None)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

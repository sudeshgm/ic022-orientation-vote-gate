"""Synthetic IC022c metadata, repository copy and GPU outputs (smoke, shards) for CPU pipeline tests.
Records are copies of ic022c/gpu_perception_c.perceive_item output (mocked experts) with geometry and VLM replies
set per item, so they carry the GPU output schema exactly."""
import copy
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CDIR = os.path.join(ROOT, "ic022c")
for _p in (ROOT, CDIR, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gpu_perception as G  # noqa: E402
import gpu_perception_c as GC  # noqa: E402
from gpu_mocks_c import MockExpertsC  # noqa: E402
from ic022b import questions as QB  # noqa: E402
from ic022c import constants as C  # noqa: E402

PROMPTS = json.load(open(os.path.join(ROOT, "ic022b", "prompts.json")))
MAPPING = QB.load_mapping(os.path.join(ROOT, "ic022b", "sympl_mapping.json"))
SPLIT_ROWS = list(csv.DictReader(open(os.path.join(CDIR, "split.csv"))))
PRE = "Consider the real-world 3D locations and orientations of the objects. "
PRE_O = "Consider the real-world 3D orientations of the objects. "
WORDING = {
    C.FACING: PRE + "Which object is the woman facing towards, the red chair or the lamp?",
    C.PARALLEL: PRE_O + "What is the relationship between the orientations of the red car and the street sign, "
                        "parallel of perpendicular to each other?",
    C.SAME: PRE_O + "Are the yellow sign and the brown menu board facing same or similar directions, or very "
                    "different directions?",
    C.FRONT: PRE + "If I stand at the sofa's position facing where it is facing, is the lamp in front of me or behind me?",
    C.LEFT: PRE + "If I stand at the sofa's position facing where it is facing, is the lamp on the left or right of me?",
    C.VIEW: PRE + "Which side of the sofa is facing the camera?",
}
V_QUESTION = "From the perspective of the man in white, where is the dog located?"
V_OPTS = ["left", "front", "back", "right"]
OPTS = {C.FACING: ["red chair", "lamp"], C.PARALLEL: ["parallel", "perpendicular"],
        C.SAME: ["same or similar directions", "very different directions"], C.FRONT: ["in front of", "behind"],
        C.LEFT: ["on the left", "on the right"], C.VIEW: ["front", "left", "back", "right"], C.PRD: V_OPTS}
# section-3 frame vectors: GOOD gives option A (the gold), WRONG another option
GOOD = {C.FACING: (1, 0, 0), C.PARALLEL: (1, 0, 0.1), C.SAME: (1, 0, 0.1), C.FRONT: (0, 0, 1),
        C.LEFT: (0, 0, -1), C.VIEW: (0, 0, 1), C.PRD: (0, 0, -1)}
WRONG = {C.FACING: (-1, 0, 0), C.PARALLEL: (-0.1, 0, 1), C.SAME: (-1, 0, 0.1), C.FRONT: (0, 0, -1),
         C.LEFT: (0, 0, 1), C.VIEW: (0, 0, -1), C.PRD: (0, 0, 1)}
POS = {C.FACING: {"ref": [0, 0, -5], "t1": [3, 0, -5], "t2": [-3, 0, -5]}, C.PARALLEL: {}, C.SAME: {},
       C.FRONT: {"ref": [0, 0, -5], "t1": [0, 0, -2]}, C.LEFT: {"ref": [0, 0, -5], "t1": [-2, 0, -5]},
       C.VIEW: {"ref": [0, 0, -5]}, C.PRD: {"ref": [0, 0, -5], "t1": [-2, 0, -5]}}
PATTERNS = {"G": "gggg", "X": "wggg", "Y": "gwww"}  # crop 0 has the highest confidence
SYMPL_RAW = {C.FACING: ("red chair", "lamp"), C.LEFT: ("Left", "Right"), C.FRONT: ("in front of", "behind")}


def write_s_parquet(path, drop_answer=False):
    cols = {k: [] for k in ("index", "qid", "question", "A", "B", "C", "D", "answer", "category", "image_source",
                            "image_url", "viewpoint")}
    for k, r in enumerate(x for x in SPLIT_ROWS if x["source"] == "S"):
        c = r["category"]
        o = OPTS[c] + [None] * (4 - len(OPTS[c]))
        vals = {"index": k, "qid": r["index"], "question": WORDING[c], "answer": "A", "category": c,
                "image_source": "MS-COCO", "image_url": r["image"], "viewpoint": r["viewpoint"]}
        vals.update(zip("ABCD", o))
        for key in cols:
            cols[key].append(vals[key])
    if drop_answer:
        cols.pop("answer")
    pq.write_table(pa.table(cols), path)


def write_v_json(path, answers=None, drop_answer=False):
    vpos = {int(r["index"][2:]): r for r in SPLIT_ROWS if r["source"] == "V"}
    rows = []
    for k in range(max(vpos) + 1):
        if k in vpos:
            row = {"question_type": C.V_TASK, "image_path": ["ViewSpatial-Bench/" + vpos[k]["image"]],
                   "question": V_QUESTION, "choices": "\n".join(f"{l}. {o}" for l, o in zip("ABCD", V_OPTS)),
                   "answer": (answers or {}).get(vpos[k]["index"], "A. left")}
        else:
            row = {"question_type": "Other task", "image_path": ["x.jpg"], "question": "q?", "choices": "",
                   "answer": "A"}
        if drop_answer:
            row.pop("answer")
        rows.append(row)
    json.dump(rows, open(path, "w"))


def make_repo(tmp):
    """A git repo holding a copy of the IC022c inputs (PREREG, githash, split, exclusions, choices, prompts)."""
    repo = os.path.join(tmp, "repo")
    for rel in ("ic022c/PREREG.md", "ic022c/PREREG.githash", "ic022c/split.csv", "ic022c/exclusions.csv",
                "ic022c/fixed_choices.json", "ic022c/INPUTS.sha256", "ic022b/prompts.json",
                "ic022b/sympl_mapping.json"):
        os.makedirs(os.path.dirname(os.path.join(repo, rel)), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, rel), os.path.join(repo, rel))
    for cmd in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"], ["add", "."],
                ["commit", "-q", "-m", "inputs"]):
        subprocess.run(["git", "-C", repo] + cmd, check=True, capture_output=True)
    return repo


def items(tmp):
    sp, vj = os.path.join(tmp, "s.parquet"), os.path.join(tmp, "v.json")
    if not os.path.exists(sp):
        write_s_parquet(sp)
        write_v_json(vj)
    return GC.load_items(sp, vj, s_sha=None, v_sha=None), sp, vj


_TEMPLATES = {}


def template(item):
    c = item["category"]
    if c not in _TEMPLATES:
        _TEMPLATES[c] = GC.perceive_item(item, MockExpertsC(), PROMPTS, MAPPING, run_sympl=True)
    rec = copy.deepcopy(_TEMPLATES[c])
    rec.update(index=item["index"], position=item["position"], source=item["source"])
    return rec


def _src(v):
    v = np.asarray(v, dtype=float)
    v = v / np.linalg.norm(v)
    return [float(v[0]), float(-v[1]), float(-v[2])]  # section-3 frame -> SymPL source frame


def record(item, pattern="G", b1_right=False, sympl_right=False, sympl_fail=False):
    c = item["category"]
    rec = template(item)
    if pattern == "F":
        rec["expert_ok"], rec["expert_error"] = False, "ref not detected"
    else:
        rec["expert_ok"], rec["expert_error"] = True, None
        for k, ch in enumerate(PATTERNS[pattern]):
            o = rec["orient"]["ref"][k]
            o["front"], o["confidence"] = _src(GOOD[c] if ch == "g" else WRONG[c]), 0.9 if k == 0 else 0.5
        if "t1" in rec["orient"]:
            for o in rec["orient"]["t1"]:
                o["front"], o["confidence"] = _src(GOOD[c]), 0.7
        for s, p in POS[c].items():
            rec["P"][s] = list(map(float, p))
    rec["b1"]["reply"] = "A" if b1_right else "B"
    rec["b6"] = {s: ["zzz", "zzz", "zzz"] for s in C.ORIENTED[c]}
    if c in SYMPL_RAW:
        rec["b2"]["raw"] = "fail" if sympl_fail else SYMPL_RAW[c][0 if sympl_right else 1]
    return rec


def assign(ids, n_x, n_y, n_f=0):
    pat = {}
    for k, i in enumerate(ids):
        pat[i] = "X" if k < n_x else "Y" if k < n_x + n_y else "F" if k < n_x + n_y + n_f else "G"
    return pat


def spread(ids, n_x, n_y, n_f=0):
    """Patterns spread evenly over the split order (every source and category gets some)."""
    order = sorted(ids, key=lambda i: (int(hashlib.md5(i.encode()).hexdigest(), 16) % 1009, i))
    return assign(order, n_x, n_y, n_f)


def write_dir(d, recs, meta):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "perception.jsonl"), "w") as f:
        for r in recs:
            G.write_jsonl_line(f, r)
    json.dump(meta, open(os.path.join(d, "run_meta.json"), "w"), indent=2, sort_keys=True)
    G.write_sums(d)


def make_outputs(tmp, its, patterns, n_shards=1, v6_same=True, hours=1.0, g0_sympl_ok=True, sympl_fail=False,
                 missing=()):
    """Smoke dir and shard dirs. B1 is right on every other item with pattern G; SymPL wrong unless failing."""
    by = {it["index"]: it for it in its}
    recs = {}
    for k, it in enumerate(its):
        r = record(it, patterns.get(it["index"], "G"), b1_right=(k % 2 == 0 and patterns.get(it["index"]) == "G"),
                   sympl_fail=sympl_fail)
        if it["index"] in missing:
            r["image_source"] = "missing"
        recs[it["index"]] = r
    # smoke
    srecs = []
    gate = GC.gate_sympl_items(its)
    for it in GC.smoke_items(its):
        r = record(it, "G")
        r["b2"], r["gate_item"] = None, False
        srecs.append(r)
    for it in gate:
        r = record(it, "G", sympl_fail=not g0_sympl_ok)
        r["sympl_only"], r["gate_item"] = True, True
        srecs.append(r)
    smoke = os.path.join(tmp, "smoke")
    write_dir(smoke, srecs, {"study": "IC022c", "sessions": [{"smoke": True, "status": "complete", "wall_s": 600.0}],
                             "v6": None, "gate_g0": GC.gate_result(srecs, by)})
    shard_dirs = []
    first = GC.v6_ids(its)
    for s in range(n_shards):
        d = os.path.join(tmp, f"shard{s}")
        rs = [recs[it["index"]] for it in its if it["position"] % n_shards == s]
        v6 = None
        if s == n_shards - 1:
            v6 = {"ids": first, "replies": {i: (recs[i]["b1"]["reply"] if v6_same else
                                                ("A" if recs[i]["b1"]["reply"] == "B" else "B")) for i in first}}
        write_dir(d, rs, {"study": "IC022c", "v6": v6, "sessions": [
            {"smoke": False, "shard": s, "n_shards": n_shards, "status": "complete",
             "wall_s": hours * 3600.0 / n_shards - 600.0 / n_shards}]})
        shard_dirs.append(d)
    return smoke, shard_dirs, recs

"""Synthetic IC022b data repo, parquet and GPU outputs (shards, smoke) for CPU pipeline tests.
Records are copies of ic022b/gpu_perception_b.perceive_item output (mocked experts) with the geometry and the
VLM replies set per item, so they carry the GPU output schema exactly."""
import copy
import csv
import json
import os
import shutil
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BDIR = os.path.join(ROOT, "ic022b")
if BDIR not in sys.path:
    sys.path.insert(0, BDIR)

import gpu_perception as G  # noqa: E402
import gpu_perception_b as GB  # noqa: E402
from gpu_mocks_b import MockExpertsB  # noqa: E402
from ic022b import questions as Q  # noqa: E402
from ic022b import rules as R  # noqa: E402

PROMPTS = json.load(open(os.path.join(BDIR, "prompts.json")))
MAPPING = Q.load_mapping()
SPLIT_ROWS = list(csv.DictReader(open(os.path.join(BDIR, "split.csv"))))
PRE = "Consider the real-world 3D locations and orientations of the objects. "
PRE_O = "Consider the real-world 3D orientations of the objects. "
WORDING = {
    Q.FACING: PRE + "Which object is the woman facing towards, the red chair or the lamp?",
    Q.VTOWARD: PRE + "Which side of the white truck is facing the stop sign?",
    Q.PARALLEL: PRE_O + "What is the relationship between the orientations of the red car and the street sign, "
                        "parallel of perpendicular to each other?",
    Q.SAME: PRE_O + "Are the yellow sign and the brown menu board facing same or similar directions, or very "
                    "different directions?",
}
OPTS = {Q.FACING: ["red chair", "lamp"], Q.VTOWARD: ["front", "left", "back", "right"],
        Q.PARALLEL: ["parallel", "perpendicular"], Q.SAME: ["same or similar directions", "very different directions"]}
GOLD = {Q.FACING: "red chair", Q.VTOWARD: "front", Q.PARALLEL: "parallel", Q.SAME: "same or similar directions"}
# section-3 frame vectors: g gives the gold answer, w a wrong one
GOOD = {Q.FACING: (1, 0, 0), Q.VTOWARD: (0, 0, 1), Q.PARALLEL: (1, 0, 0.1), Q.SAME: (1, 0, 0.1)}
WRONG = {Q.FACING: (-1, 0, 0), Q.VTOWARD: (0, 0, -1), Q.PARALLEL: (-0.1, 0, 1), Q.SAME: (-1, 0, 0.1)}
POS = {Q.FACING: {"ref": [0, 0, -5], "t1": [3, 0, -5], "t2": [-3, 0, -5]},
       Q.VTOWARD: {"ref": [0, 0, -5], "t1": [0, 0, -2]}, Q.PARALLEL: {}, Q.SAME: {}}
PATTERNS = {  # reference-object crops (crop 0 has the highest confidence)
    "G": "gggg",  # unanimous, everyone right
    "X": "wggg",  # vote right, single estimate / argmax wrong
    "Y": "gwww",  # vote wrong, single estimate / argmax right
    "Z": "gggw",  # non-unanimous, everyone right
    "T": "wgwg",  # 4 / 4 tie, the query resolves it
}
WRONG_LETTER = {Q.FACING: "B", Q.VTOWARD: "D", Q.PARALLEL: "B", Q.SAME: "B"}


def write_parquet(path, flips=()):
    cols = {k: [] for k in ("index", "question", "A", "B", "C", "D", "category", "image_source", "image_url",
                            "answer")}

    def add(idx, c, ans):
        cols["index"].append(idx)
        cols["question"].append(WORDING[c])
        o = OPTS[c] + [None] * (4 - len(OPTS[c]))
        for k, v in zip("ABCD", o):
            cols[k].append(v)
        cols["category"].append(c)
        cols["image_source"].append("MS-COCO")
        cols["image_url"].append("http://images.cocodataset.org/train2017/000000410005.jpg")
        cols["answer"].append("ABCD"[OPTS[c].index(ans)])
    for r in SPLIT_ROWS:
        add(r["index"], r["category"], GOLD[r["category"]])
    for i in flips:
        c = next(r["category"] for r in SPLIT_ROWS if r["index"] == i)
        add(i + "-flip", c, GOLD[c])
    pq.write_table(pa.table(cols), path)


def make_repo(tmp):
    """A git repo holding a copy of the ic022b inputs (PREREG, githash, split, prompts, mapping, overlap)."""
    repo = os.path.join(tmp, "repo")
    os.makedirs(os.path.join(repo, "ic022b"))
    for n in ("PREREG.md", "PREREG.githash", "split.csv", "prompts.json", "sympl_mapping.json",
              "image_overlap_ids.csv", "INPUTS.sha256"):
        shutil.copyfile(os.path.join(BDIR, n), os.path.join(repo, "ic022b", n))
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    for cmd in (["init", "-q"], ["config", "user.name", "t"], ["config", "user.email", "t@t"],
                ["add", "ic022b"], ["commit", "-q", "-m", "inputs"]):
        subprocess.run(["git", "-C", repo] + cmd, check=True, env=env, capture_output=True)
    return repo


_TEMPLATES = {}


def template(items_by_id, cat, with_b2):
    key = (cat, with_b2)
    if key not in _TEMPLATES:
        it = next(i for i in items_by_id.values() if i["category"] == cat)
        _TEMPLATES[key] = GB.perceive_item(it, MockExpertsB(), PROMPTS, MAPPING, run_sympl=with_b2)
        assert _TEMPLATES[key]["expert_ok"]
    return _TEMPLATES[key]


def record(item, pattern, b2_raw=None, b1_letter=None):
    """One cache record for item (a GB.load_items dict). b2_raw: SymPL raw output on facing test items
    (default: the wrong option, parseable)."""
    cat, test = item["category"], item["split"] == "test"
    rec = copy.deepcopy(template({item["index"]: item}, cat, test))
    rec.update(index=item["index"], split=item["split"], position=item["position"], options=list(item["options"]),
               gate_item=False)
    rec["P"] = {k: list(map(float, v)) for k, v in POS[cat].items()}
    vec = {"g": GOOD[cat], "w": WRONG[cat]}
    for k, (o, ch) in enumerate(zip(rec["orient"]["ref"], PATTERNS[pattern])):
        o["front"] = [float(v) for v in R.s_to_t(vec[ch])]
        o["confidence"] = 0.9 if k == 0 else 0.5
    if "t1" in rec["orient"]:
        for o in rec["orient"]["t1"]:
            o["front"], o["confidence"] = [float(v) for v in R.s_to_t((1, 0, 0))], 0.8
    letter = b1_letter or WRONG_LETTER[cat]
    rec["b1"] = dict(rec["b1"], reply=letter, letter=letter)
    rec["b6"] = {s: ["?", "?", "?"] for s in rec["b6"]}
    if cat == Q.VTOWARD:
        rec["uga_bank"] = {f"side|{s}": ("yes" if s == GOLD[cat] else "no") for s in GB.VIEW_SIDES}
    else:
        rec["uga_bank"] = {k: ("yes" if k.endswith("0_facing_image_right") and k.startswith("ref") else "no")
                           for k in rec["uga_bank"]}
    if test and cat == Q.FACING:
        rec["b2"] = dict(rec["b2"], raw=b2_raw if b2_raw is not None else OPTS[cat][1])
    return rec


def assign(split_rows, test_patterns, dev_patterns):
    """{index: pattern}: test_patterns / dev_patterns are lists of (pattern, count) applied in split order within
    the split (the rest is "G")."""
    out = {}
    for sp, pats in (("test", test_patterns), ("dev", dev_patterns)):
        seq = [p for p, n in pats for _ in range(n)]
        rows = [r for r in split_rows if r["split"] == sp]
        rank, seen = {}, {}
        for r in rows:  # spread over categories: k-th item of each category, categories in turn
            rank[r["index"]] = (seen.get(r["category"], 0), r["category"])
            seen[r["category"]] = seen.get(r["category"], 0) + 1
        ids = sorted(rank, key=lambda i: rank[i])
        for k, i in enumerate(ids):
            out[i] = seq[k] if k < len(seq) else "G"
    return out


def write_gpu_outputs(tmp, items, patterns, n_shards=3, smoke_raw=None, b2_raw=None, drop=(), shard_hours=0.8,
                      v6_same=10):
    """Shard dirs and a smoke dir in the GPU output layout; returns (shard_dirs, smoke_dir)."""
    by_id = {it["index"]: it for it in items}
    dirs = []
    v6ids = GB.v6_ids(items)
    recs = {it["index"]: record(it, patterns[it["index"]], b2_raw=b2_raw) for it in items}
    for k in range(n_shards):
        d = os.path.join(tmp, f"shard{k}")
        os.makedirs(d)
        with open(os.path.join(d, "perception.jsonl"), "w") as f:
            for it in items:
                if it["position"] % n_shards == k and it["index"] not in drop:
                    G.write_jsonl_line(f, recs[it["index"]])
        sess = {"t0": 0.0, "smoke": False, "shard": k, "n_shards": n_shards, "status": "complete",
                "wall_s": shard_hours * 3600}
        v6 = None
        if k == n_shards - 1:
            v6 = {"ids": v6ids, "replies": {i: (recs[i]["b1"]["reply"] if n < v6_same else "Q")
                                            for n, i in enumerate(v6ids)}}
        json.dump({"study": "IC022b", "sessions": [sess], "v6": v6}, open(os.path.join(d, "run_meta.json"), "w"))
        G.write_sums(d)
        dirs.append(d)
    sm = os.path.join(tmp, "smoke")
    os.makedirs(sm)
    srecs = []
    for it in GB.gate_items(items):
        r = record(dict(it, split="test"), "G", b2_raw=smoke_raw)  # a facing record with the SymPL output
        r.update(split="dev", gate_item=True)
        srecs.append(r)
    with open(os.path.join(sm, "perception.jsonl"), "w") as f:
        for r in srecs:
            G.write_jsonl_line(f, r)
    g = GB.gate_result(srecs, by_id, MAPPING)
    json.dump({"study": "IC022b", "sessions": [{"t0": 0.0, "smoke": True, "shard": None, "n_shards": None,
                                                "status": "complete", "wall_s": 1800.0}],
               "v6": None, "gate_g0": dict(g, **{"pass": True}) if smoke_raw is not None else g},
              open(os.path.join(sm, "run_meta.json"), "w"))
    G.write_sums(sm)
    return dirs, sm

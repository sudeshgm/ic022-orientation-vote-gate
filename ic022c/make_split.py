"""Build ic022c/split.csv and ic022c/exclusions.csv from the pinned metadata, label-free: the 3DSRBench synthetic
parquet is read with the answer column projected out; from ViewSpatial-Bench.json only question_type,
image_path, question and choices are used; 3DSRBench real is read for its image URLs only (image overlap).

  python ic022c/make_split.py --s-parquet S.parquet --v-json ViewSpatial-Bench.json --real-parquet REAL.parquet
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from ic022c import constants as C  # noqa: E402
from ic022c import questions as Q  # noqa: E402

SPLIT_PATH = os.path.join(HERE, "split.csv")
EXCL_PATH = os.path.join(HERE, "exclusions.csv")
V_KEYS = ("question_type", "image_path", "question", "choices")  # the only ViewSpatial fields read
S_COLS = ("qid", "question", "A", "B", "C", "D", "category", "image_url", "viewpoint")
FIELDS = ("index", "source", "category", "cluster", "image", "viewpoint")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def s_rows(path):
    import pyarrow.parquet as pq
    if sha256_file(path) != C.S_PARQUET_SHA256:
        raise RuntimeError("3DSRBench synthetic parquet SHA-256 mismatch")
    return pq.read_table(path, columns=list(S_COLS)).to_pylist()


def v_rows(path):
    if sha256_file(path) != C.V_JSON_SHA256:
        raise RuntimeError("ViewSpatial-Bench.json SHA-256 mismatch")
    return [{k: r.get(k) for k in V_KEYS} for r in json.load(open(path))]


def real_images(path):
    import pyarrow.parquet as pq
    if sha256_file(path) != C.REAL_PARQUET_SHA256:
        raise RuntimeError("3DSRBench real parquet SHA-256 mismatch")
    return {str(u).rsplit("/", 1)[-1] for u in pq.read_table(path, columns=["image_url"]).column(0).to_pylist()}


def s_cluster(image_url):
    """HSSD house id: the first numeric part of the render file name."""
    return "S:" + str(image_url).split("_")[0]


def v_image(r):
    p = r["image_path"][0] if isinstance(r["image_path"], list) else r["image_path"]
    return p.split("ViewSpatial-Bench/", 1)[-1]


def build(s_path, v_path, real_path):
    keep, excl = [], []
    for r in sorted(s_rows(s_path), key=lambda r: (r["category"], r["qid"])):
        if not re.fullmatch(r"[A-Z0-9]{8}", r["qid"]) or r["category"] not in C.S_CATEGORIES:
            continue
        ref, t1, t2 = Q.parse_names_s(r["question"], r["category"])
        if not ref or (r["category"] != C.VIEW and not t1):
            excl.append({"index": r["qid"], "source": C.SRC_S, "reason": "unparsed"})
            continue
        keep.append({"index": r["qid"], "source": C.SRC_S, "category": r["category"],
                     "cluster": s_cluster(r["image_url"]), "image": r["image_url"], "viewpoint": r["viewpoint"]})
    real = real_images(real_path)
    for k, r in enumerate(v_rows(v_path)):
        if r["question_type"] != C.V_TASK:
            continue
        idx, img = f"VS{k:04d}", v_image(r)
        reason = Q.v_exclusion(r["question"])
        if reason is None and Q.parse_v_choices(r["choices"]) is None:
            reason = "options"
        if reason is None and img.rsplit("/", 1)[-1] in real:
            reason = "image_in_3dsrbench_real"
        if reason:
            excl.append({"index": idx, "source": C.SRC_V, "reason": reason})
            continue
        keep.append({"index": idx, "source": C.SRC_V, "category": C.PRD, "cluster": "V:" + idx, "image": img,
                     "viewpoint": ""})
    return keep, excl


def to_csv(rows, fields):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()


def read_split(path=SPLIT_PATH):
    return list(csv.DictReader(open(path)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s-parquet", required=True)
    ap.add_argument("--v-json", required=True)
    ap.add_argument("--real-parquet", required=True)
    a = ap.parse_args(argv)
    keep, excl = build(a.s_parquet, a.v_json, a.real_parquet)
    open(SPLIT_PATH, "w").write(to_csv(keep, FIELDS))
    open(EXCL_PATH, "w").write(to_csv(excl, ("index", "source", "reason")))
    for p in (SPLIT_PATH, EXCL_PATH):
        open(p.replace(".csv", ".sha256.txt"), "w").write(f"{sha256_file(p)}  {os.path.basename(p)}\n")
    from collections import Counter
    print(json.dumps({"n": len(keep), "by_source": Counter(r["source"] for r in keep),
                      "by_category": Counter(r["category"] for r in keep),
                      "clusters": len({r["cluster"] for r in keep}),
                      "excluded": Counter(f"{r['source']}:{r['reason']}" for r in excl)}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()

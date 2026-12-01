"""Build ic022b/split.csv from the parquet, label-free (ids, categories and question wording only).

Slice: base items (index not ending in -flip) of the four multi-object orientation categories whose question
names two distinct objects (questions.parse_names finds a reference and a first target). Within each category
(sorted order), ids are sorted, shuffled with one random.Random(0) shared across categories, and the first 35
go to dev, the rest to test.

    python ic022b/make_split.py --parquet PATH/3dsrbench_v1-00000-of-00001.parquet [--write]
"""
import argparse
import csv
import hashlib
import io
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ic022b import constants as C  # noqa: E402
from ic022b.questions import CATEGORIES, parse_names  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_PATH = os.path.join(HERE, "split.csv")


def read_rows_without_answer(parquet_path):
    import pyarrow.parquet as pq
    cols = [c for c in pq.read_schema(parquet_path).names if c != "answer"]
    return pq.read_table(parquet_path, columns=cols).to_pylist()


def eligible(row):
    return (row["category"] in CATEGORIES and not str(row["index"]).endswith("-flip")
            and parse_names(row["question"], row["category"])[1] is not None)


def build(rows):
    base, excluded = {}, {}
    for r in rows:
        if r["category"] in CATEGORIES and not str(r["index"]).endswith("-flip"):
            (base if eligible(r) else excluded).setdefault(r["category"], []).append(str(r["index"]))
    rng = random.Random(C.SPLIT_SEED)
    out = []
    for c in sorted(CATEGORIES):
        ids = sorted(base.get(c, []))
        rng.shuffle(ids)
        out += [(i, c, "dev") for i in ids[:C.DEV_PER_CATEGORY]] + [(i, c, "test") for i in ids[C.DEV_PER_CATEGORY:]]
    return out, {c: sorted(v) for c, v in excluded.items()}


def to_csv(split):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["index", "category", "split"])
    w.writerows(split)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    split, excluded = build(read_rows_without_answer(a.parquet))
    text = to_csv(split)
    print("sha256", hashlib.sha256(text.encode()).hexdigest())
    for c in sorted(CATEGORIES):
        d = sum(1 for s in split if s[1] == c and s[2] == "dev")
        t = sum(1 for s in split if s[1] == c and s[2] == "test")
        print(c, "dev", d, "test", t, "excluded", len(excluded.get(c, [])))
    if a.write:
        with open(SPLIT_PATH, "w", newline="") as f:
            f.write(text)


if __name__ == "__main__":
    main()

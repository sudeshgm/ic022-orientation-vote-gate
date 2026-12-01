"""List the IC022b items whose MS-COCO image also appears in an IC022 item (label-free: ids, categories and
image URLs only; images are compared by the path after 'cocodataset.org/').

    python ic022b/make_overlap.py --parquet PATH/3dsrbench_v1-00000-of-00001.parquet [--write]
"""
import argparse
import csv
import hashlib
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OVERLAP_PATH = os.path.join(HERE, "image_overlap_ids.csv")


def image_key(url):
    return str(url or "").split("cocodataset.org/", 1)[-1]


def build(parquet_path, split_b=os.path.join(HERE, "split.csv"), split_a=os.path.join(REPO, "data", "split.csv")):
    import pyarrow.parquet as pq
    rows = {str(r["index"]): r for r in pq.read_table(parquet_path, columns=["index", "image_url"]).to_pylist()}
    ic022_images = {image_key(rows[r["index"]]["image_url"]) for r in csv.DictReader(open(split_a))}
    return [(r["index"], r["category"], r["split"]) for r in csv.DictReader(open(split_b))
            if image_key(rows[r["index"]]["image_url"]) in ic022_images]


def to_csv(rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["index", "category", "split"])
    w.writerows(rows)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = build(a.parquet)
    text = to_csv(rows)
    print("sha256", hashlib.sha256(text.encode()).hexdigest(), "n", len(rows),
          "dev", sum(r[2] == "dev" for r in rows), "test", sum(r[2] == "test" for r in rows))
    if a.write:
        with open(OVERLAP_PATH, "w", newline="") as f:
            f.write(text)


if __name__ == "__main__":
    main()

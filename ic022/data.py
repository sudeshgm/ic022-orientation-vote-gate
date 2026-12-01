"""Fixed inputs: hashes, split, prompts, parquet (CPU side may read answers)."""
import csv
import hashlib
import json
import random

from . import constants as C


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(path):
    """Rows of data/split.csv in file order: dicts with index, category, split."""
    with open(path, newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def load_prompts(path):
    with open(path) as f:
        return json.load(f)


def load_parquet_rows(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    return t.to_pylist()


def options_of(row):
    out = []
    for k in "ABCD":
        v = row.get(k)
        if isinstance(v, str) and v and v.lower() != "nan":
            out.append(v)
    return out


def gold_of(row):
    """Gold option text (section 8)."""
    return options_of(row)["ABCD".index(row["answer"])]


def rebuild_split(parquet_rows):
    """Rebuild the split of section 2 from the parquet (ids only)."""
    base = {}
    for r in parquet_rows:
        if r["category"] in C.CATEGORIES and not str(r["index"]).endswith("-flip"):
            base.setdefault(r["category"], []).append(str(r["index"]))
    rng = random.Random(0)
    out = {}
    for c in sorted(C.CATEGORIES):
        ids = sorted(base.get(c, []))
        rng.shuffle(ids)
        n = C.DEV_PER_CATEGORY[c]
        for i in ids[:n]:
            out[i] = (c, "dev")
        for i in ids[n:]:
            out[i] = (c, "test")
    return out


def check_inputs(parquet_path, split_path, prompts_path):
    """Step 1 / V1 data checks. Returns a dict; ok is True only if every check passes."""
    res = {}
    res["parquet_sha256"] = sha256_file(parquet_path)
    res["split_sha256"] = sha256_file(split_path)
    res["prompts_sha256"] = sha256_file(prompts_path)
    res["parquet_sha_ok"] = res["parquet_sha256"] == C.PARQUET_SHA256
    res["split_sha_ok"] = res["split_sha256"] == C.SPLIT_SHA256
    res["prompts_sha_ok"] = res["prompts_sha256"] == C.PROMPTS_SHA256
    rows = load_parquet_rows(parquet_path)
    split = load_split(split_path)
    by_id = {str(r["index"]): r for r in rows}
    res["n_total"] = len(split)
    res["n_dev"] = sum(r["split"] == "dev" for r in split)
    res["n_test"] = sum(r["split"] == "test" for r in split)
    per = {}
    for r in split:
        per.setdefault(r["category"], {"dev": 0, "test": 0})
        per[r["category"]][r["split"]] += 1
    res["per_category"] = per
    base_counts = {}
    for r in rows:
        if r["category"] in C.CATEGORIES and not str(r["index"]).endswith("-flip"):
            base_counts[r["category"]] = base_counts.get(r["category"], 0) + 1
    res["parquet_base_per_category"] = base_counts
    res["ids_in_parquet"] = all(r["index"] in by_id and by_id[r["index"]]["category"] == r["category"] for r in split)
    rebuilt = rebuild_split(rows)
    res["split_rebuild_matches"] = (len(rebuilt) == len(split)) and all(
        rebuilt.get(r["index"]) == (r["category"], r["split"]) for r in split)
    counts_ok = (res["n_total"] == C.N_TOTAL and res["n_dev"] == C.N_DEV and res["n_test"] == C.N_TEST
                 and all(per.get(c, {}).get("dev") == C.DEV_PER_CATEGORY[c] and per.get(c, {}).get("test") == C.TEST_PER_CATEGORY[c]
                         for c in C.CATEGORIES)
                 and all(base_counts.get(c) == C.PER_CATEGORY[c] for c in C.CATEGORIES))
    res["counts_ok"] = counts_ok
    res["ok"] = all(res[k] for k in ("parquet_sha_ok", "split_sha_ok", "prompts_sha_ok", "counts_ok",
                                     "ids_in_parquet", "split_rebuild_matches"))
    return res

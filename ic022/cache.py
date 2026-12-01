"""Perception cache I/O (format written by scripts/gpu_perception.py)."""
import json
import os

from .data import sha256_file

CACHE_FILES = ("perception.jsonl", "run_meta.json")


def load_cache(cache_dir):
    recs = {}
    with open(os.path.join(cache_dir, "perception.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                recs[r["index"]] = r
    with open(os.path.join(cache_dir, "run_meta.json")) as f:
        meta = json.load(f)
    return recs, meta


def check_sha256sums(cache_dir):
    """True when every file listed in SHA256SUMS.txt matches and both cache files are listed."""
    p = os.path.join(cache_dir, "SHA256SUMS.txt")
    if not os.path.exists(p):
        return False, {"error": "SHA256SUMS.txt missing"}
    listed = {}
    with open(p) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                listed[parts[1].lstrip("*")] = parts[0]
    detail = {}
    ok = all(n in listed for n in CACHE_FILES)
    for n, h in listed.items():
        fp = os.path.join(cache_dir, n)
        actual = sha256_file(fp) if os.path.exists(fp) else None
        detail[n] = {"listed": h, "actual": actual}
        ok = ok and (actual == h)
    return ok, detail

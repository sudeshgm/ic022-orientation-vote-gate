#!/usr/bin/env python3
"""CPU analysis entry point.

  check-inputs  PREREG / parquet / split / prompts hashes and counts (no answers used)
  check-cache   cache hashes and the validity checks that need no answer (no accuracy computed)
  tune          dev-only choices -> results/dev_choices.json (refuses unless the cache is committed)
  score         single test scoring -> results/results.json, RESULTS.md (refuses unless dev_choices.json is committed)
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ic022 import constants as C  # noqa: E402
from ic022.analysis import Paths, cache_checks, load_items, prereg_ok, run_score, run_tune  # noqa: E402
from ic022.cache import load_cache  # noqa: E402
from ic022.data import check_inputs, sha256_file  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check-inputs", "check-cache", "tune", "score"])
    ap.add_argument("--parquet", required=True, help=f"path to {C.PARQUET_NAME} (revision {C.DATASET_REVISION[:7]})")
    ap.add_argument("--repo", default=ROOT)
    ap.add_argument("--cache", default=None, help="cache directory (default: <repo>/cache)")
    a = ap.parse_args(argv)
    paths = Paths(a.repo, a.parquet, a.cache)
    if a.command == "check-inputs":
        out = {"prereg_sha256": sha256_file(paths.prereg), "prereg_ok": prereg_ok(paths)}
        out.update(check_inputs(paths.parquet, paths.split, paths.prompts))
        out["ok"] = out["ok"] and out["prereg_ok"]
    elif a.command == "check-cache":
        split_rows, items, _, _ = load_items(paths)
        cache, meta = load_cache(paths.cache)
        out = cache_checks(paths, cache, meta, items, split_rows)
    elif a.command == "tune":
        out = run_tune(paths)
    else:
        res = run_score(paths)
        out = {k: res[k] for k in ("outcome", "clause", "secondary_v7_waived", "M", "C", "arm_star", "arm_star_accuracy", "uga_accuracy",
                                   "ci95_uga_minus_arm_star")}
    print(json.dumps(out, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""IC022b CPU pipeline, one step per subcommand, in this order:

  merge          shard outputs + passing smoke output -> ic022b/cache/ (label-free)
  validate       hashes, counts, G0, V1, V4-V8 on the cache, without answers -> results/label_free_checks.json
  commit-cache   git commit of the cache and label_free_checks.json (before any accuracy)
  tune-dev       dev-only choices -> results/dev_choices.json (refuses unless the cache is committed)
  commit-dev     git commit of dev_choices.json
  score-test     single test scoring -> results/results.json, ic022b/RESULTS.md
                 (refuses unless dev_choices.json is committed; refuses a second run)
  commit-results git commit of the results
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from ic022b import analysis_b as AB  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["merge", "validate", "commit-cache", "tune-dev", "commit-dev", "score-test",
                                        "commit-results"])
    ap.add_argument("--parquet", default=None, help="3dsrbench_v1-00000-of-00001.parquet (pinned revision)")
    ap.add_argument("--repo", default=ROOT)
    ap.add_argument("--shard-dirs", nargs="+", default=None)
    ap.add_argument("--smoke-dir", default=None)
    ap.add_argument("--failed-smoke-dir", default=None, help="earlier smoke output before the single G0 fix")
    ap.add_argument("--oc-sims", type=int, default=20000, help=argparse.SUPPRESS)
    ap.add_argument("--expected-parquet-sha", default=AB.C.PARQUET_SHA256, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.command in ("validate", "tune-dev", "score-test") and not a.parquet:
        ap.error("--parquet is required")
    paths = AB.Paths(a.repo, a.parquet, expected_parquet_sha=(None if a.expected_parquet_sha == "none"
                                                              else a.expected_parquet_sha))
    if a.command == "merge":
        if not (a.shard_dirs and a.smoke_dir):
            ap.error("merge needs --shard-dirs and --smoke-dir")
        meta = AB.merge(paths, a.shard_dirs, a.smoke_dir, a.failed_smoke_dir)
        out = {"sessions": len(meta["sessions"]), "total_wall_s": meta["total_wall_s"]}
    elif a.command == "validate":
        v = AB.validate(paths)
        out = {k: (v[k]["pass"] if isinstance(v.get(k), dict) and "pass" in v[k] else v.get(k))
               for k in ("prereg_ok", "cache_sha256_ok", "all_items_present", "G0", "V1", "V4", "V5", "V6", "V7", "V8",
                         "label_free_pass")}
    elif a.command == "commit-cache":
        out = {"commit": AB.commit_cache(paths)}
    elif a.command == "tune-dev":
        out = AB.tune_dev(paths)["choices"]
    elif a.command == "commit-dev":
        out = {"commit": AB.commit_dev(paths)}
    elif a.command == "score-test":
        r = AB.score_test(paths, oc_sims=a.oc_sims)
        p = r["primary"]
        out = {"outcome": r["outcome"], "clause": r["clause"], "M": p["M"], "C": p["C"], "ci95": p["ci95"],
               "se_hat": p["se_hat"], "arm_star": p["arm_star"]}
    else:
        out = {"commit": AB.commit_results(paths)}
    print(json.dumps(out, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

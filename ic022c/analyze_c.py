#!/usr/bin/env python3
"""IC022c CPU pipeline, one step per subcommand, in this order:

  merge          shard outputs + passing smoke output -> ic022c/cache/ (label-free)
  validate       hashes, counts, G0, V1, V4-V8 on the cache, without answers -> results/label_free_checks.json
  commit-cache   git commit of the cache and label_free_checks.json (before any accuracy)
  score-test     single scoring with the fixed choices -> results/results.json, ic022c/RESULTS.md
                 (refuses unless the cache is committed and the frozen PREREG matches; refuses a second run)
  commit-results git commit of the results
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from ic022c import analysis_c as AC  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["merge", "validate", "commit-cache", "score-test", "commit-results"])
    ap.add_argument("--s-parquet", default=None, help="3DSRBench synthetic data/test-00000-of-00001.parquet (pinned)")
    ap.add_argument("--v-json", default=None, help="ViewSpatial-Bench.json (pinned)")
    ap.add_argument("--repo", default=ROOT)
    ap.add_argument("--shard-dirs", nargs="+", default=None)
    ap.add_argument("--smoke-dir", default=None)
    ap.add_argument("--failed-smoke-dir", default=None, help="earlier smoke output before the single G0 fix")
    ap.add_argument("--expected-s-sha", default=AC.C.S_PARQUET_SHA256, help=argparse.SUPPRESS)
    ap.add_argument("--expected-v-sha", default=AC.C.V_JSON_SHA256, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.command in ("validate", "score-test") and not (a.s_parquet and a.v_json):
        ap.error("--s-parquet and --v-json are required")
    none = lambda x: None if x == "none" else x  # noqa: E731
    paths = AC.Paths(a.repo, a.s_parquet, a.v_json, s_sha=none(a.expected_s_sha), v_sha=none(a.expected_v_sha))
    if a.command == "merge":
        if not (a.shard_dirs and a.smoke_dir):
            ap.error("merge needs --shard-dirs and --smoke-dir")
        meta = AC.merge(paths, a.shard_dirs, a.smoke_dir, a.failed_smoke_dir)
        out = {"sessions": len(meta["sessions"]), "total_wall_s": meta["total_wall_s"]}
    elif a.command == "validate":
        v = AC.validate(paths)
        out = {k: (v[k]["pass"] if isinstance(v.get(k), dict) and "pass" in v[k] else v.get(k))
               for k in ("prereg_ok", "cache_sha256_ok", "all_items_present", "G0", "V1", "V4", "V5", "V6", "V7", "V8",
                         "label_free_pass")}
    elif a.command == "commit-cache":
        out = {"commit": AC.commit_cache(paths)}
    elif a.command == "score-test":
        r = AC.score_test(paths)
        p = r["primary"]
        out = {"outcome": r["outcome"], "clause": r["clause"], "M": p["M"], "C": p["C"], "ci95": p["ci95"],
               "se_hat": p["se_hat"], "arm_star": p["arm_star"]}
    else:
        out = {"commit": AC.commit_results(paths)}
    print(json.dumps(out, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Validity checks V1-V8 (section 9)."""
from . import constants as C
from .parsing import b1_letter
from .vote import margin
from .uga import rule_answers
from .arms import b2_parseable


def v1(input_check, cache, ids_all):
    missing = sum(1 for i in ids_all if cache.get(i, {}).get("image_source") == "missing")
    ok = bool(input_check.get("ok")) and missing <= C.V1_MAX_MISSING_IMAGES
    return {"pass": ok, "inputs_ok": bool(input_check.get("ok")), "missing_images": missing}


def v2(blind_test_passed, cache_sha_ok, cache_committed):
    ok = bool(blind_test_passed and cache_sha_ok and cache_committed)
    return {"pass": ok, "blind_test_passed": bool(blind_test_passed), "cache_sha256_ok": bool(cache_sha_ok),
            "cache_committed_before_accuracy": bool(cache_committed)}


def v3(preds, test, cache, arms=C.ALL_ARMS):
    missing_items = [i for i in test if i not in cache]
    per_arm = {a: sum(1 for i in test if preds[a].get(i) is None) for a in arms}
    ok = not missing_items and all(v == 0 for v in per_arm.values())
    return {"pass": ok, "missing_cache_items": len(missing_items), "missing_predictions": per_arm}


def v4(cache, test):
    n_ok = sum(1 for i in test if cache[i].get("expert_ok"))
    frac = n_ok / len(test)
    return {"pass": frac >= C.V4_MIN_EXPERT_OK, "expert_ok": n_ok, "fraction": frac}


def v5(cache, test, swap):
    ok_ids = [i for i in test if cache[i].get("expert_ok")]
    split = 0
    for i in ok_ids:
        _, answers, _ = rule_answers(cache[i], swap[cache[i]["category"]])
        if margin(answers) < 1:
            split += 1
    frac = split / len(ok_ids) if ok_ids else 0.0
    return {"pass": bool(ok_ids) and frac >= C.V5_MIN_SPLIT, "non_unanimous": split, "expert_ok": len(ok_ids),
            "fraction": frac}


def v6(cache, meta, items, split_rows):
    first = [r["index"] for r in split_rows if r["split"] == "dev"][:C.V6_N]
    re = (meta.get("v6") or {}).get("replies") or {}
    same, compared = 0, 0
    for i in first:
        if i in re and i in cache:
            n = len(items[i]["options"])
            compared += 1
            if b1_letter(re[i], n) == b1_letter((cache[i].get("b1") or {}).get("reply"), n):
                same += 1
    ok = compared == C.V6_N and same >= C.V6_MIN_SAME
    return {"pass": ok, "ids": first, "compared": compared, "identical": same}


def v7(cache, test):
    n = sum(1 for i in test if cache[i].get("b2") is not None and b2_parseable(cache[i]))
    frac = n / len(test)
    return {"pass": frac >= C.V7_MIN_PARSEABLE, "parseable": n, "fraction": frac}


def v8(meta):
    sessions = meta.get("sessions") or []
    total_s = sum(float(s.get("wall_s", 0.0)) for s in sessions)
    shard_sessions = [s for s in sessions if not s.get("smoke")]
    complete = bool(shard_sessions) and all(s.get("status") == "complete" for s in shard_sessions)
    hours = total_s / 3600.0
    ok = complete and hours <= C.V8_MAX_T4_HOURS and len(shard_sessions) <= C.V8_MAX_SESSIONS
    return {"pass": ok, "t4_hours": hours, "shard_sessions": len(shard_sessions), "all_complete": complete,
            "sessions": [{k: s.get(k) for k in ("shard", "n_shards", "smoke", "wall_s", "status", "gpu")} for s in sessions]}

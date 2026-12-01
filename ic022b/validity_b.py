"""Validity checks G0 and V1-V8 (PREREG.md section 9; addendum A1.2)."""
from ic022.parsing import b1_letter

from . import constants as C
from . import rules as R
from .questions import FACING, parse_sympl_answer


def g0(smoke_meta, smoke_records, items_by_id, mapping):
    """Recorded gate and a recount from the copied smoke records must both pass."""
    import gpu_perception_b as GB
    rec = (smoke_meta or {}).get("gate_g0") or {}
    recount = GB.gate_result(smoke_records or [], items_by_id, mapping) if smoke_records is not None else {"pass": False}
    return {"pass": bool(rec.get("pass")) and bool(recount.get("pass")), "recorded": rec, "recount": recount}


def v1(input_check, cache, ids_all):
    missing = sum(1 for i in ids_all if cache.get(i, {}).get("image_source") == "missing")
    ok = bool(input_check.get("ok")) and missing <= C.V1_MAX_MISSING_IMAGES
    return {"pass": ok, "inputs_ok": bool(input_check.get("ok")), "missing_images": missing}


def v2(blind_ok, cache_sha_ok, cache_committed):
    return {"pass": bool(blind_ok and cache_sha_ok and cache_committed), "blind_test_passed": bool(blind_ok),
            "cache_sha256_ok": bool(cache_sha_ok), "cache_committed_before_accuracy": bool(cache_committed)}


def v3(preds, test, cache, arms):
    missing = [i for i in test if i not in cache]
    per_arm = {a: sum(1 for i in test if preds[a].get(i) is None) for a in arms}
    return {"pass": not missing and all(v == 0 for v in per_arm.values()), "missing_cache_items": len(missing),
            "missing_predictions": per_arm}


def v4(cache, test):
    n = sum(1 for i in test if cache[i].get("expert_ok"))
    return {"pass": n / len(test) >= C.V4_MIN_EXPERT_OK, "expert_ok": n, "fraction": n / len(test)}


def v5(cache, test):
    ok_ids = [i for i in test if cache[i].get("expert_ok")]
    split = 0
    for i in ok_ids:
        _, answers, _ = R.rule_answers(cache[i], False)  # the margin does not depend on a swap
        split += R.margin(answers, C.K_HYP[cache[i]["category"]]) < 1
    frac = split / len(ok_ids) if ok_ids else 0.0
    return {"pass": bool(ok_ids) and frac >= C.V5_MIN_NONUNANIMOUS, "non_unanimous": split,
            "expert_ok": len(ok_ids), "fraction": frac}


def v6(cache, meta, items, split_rows):
    first = [r["index"] for r in split_rows if r["split"] == "dev"][:C.V6_N]
    rep = (meta.get("v6") or {}).get("replies") or {}
    same = compared = 0
    for i in first:
        if i in rep and i in cache:
            n = len(items[i]["options"])
            compared += 1
            same += b1_letter(rep[i], n) == b1_letter((cache[i].get("b1") or {}).get("reply"), n)
    return {"pass": compared == C.V6_N and same >= C.V6_MIN_SAME, "ids": first, "compared": compared,
            "identical": same}


def v7(cache, test, items):
    fac = [i for i in test if cache[i]["category"] == FACING]
    n = 0
    for i in fac:
        b2 = cache[i].get("b2") or {}
        n += parse_sympl_answer(b2.get("raw"), b2.get("sympl_category"), items[i]["options"]) is not None
    frac = n / len(fac) if fac else 0.0
    return {"pass": bool(fac) and frac >= C.V7_MIN_PARSEABLE, "parseable": n, "facing_test_items": len(fac),
            "fraction": frac}


def v8(meta):
    sessions = meta.get("sessions") or []
    hours = sum(float(s.get("wall_s", 0.0)) for s in sessions) / 3600.0
    shards = [s for s in sessions if not s.get("smoke")]
    complete = bool(shards) and all(s.get("status") == "complete" for s in shards)
    return {"pass": complete and hours <= C.V8_MAX_T4_HOURS and len(shards) <= 3, "t4_hours": hours,
            "shard_sessions": len(shards), "smoke_sessions": len(sessions) - len(shards), "all_complete": complete}

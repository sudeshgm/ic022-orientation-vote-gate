"""IC022b decision rule (PREREG_DRAFT.md section 10)."""
from . import constants as C

GO = "GO"
KILL = "KILL"
INC_INVALID = "INCONCLUSIVE (invalid)"
INC_NOISE = "INCONCLUSIVE (noise)"
L0 = 0.89  # from power.lower_bar() with the section 8 inputs; fixed at the freeze


def go_bar(l0=L0):
    return max(0.0, l0)


def decide(validity, C_rate, ci_low, ci_high, l0=L0, delta=C.DELTA):
    """validity: name -> {"pass": bool} (G0 and V1-V8). C_rate percent; ci_low, ci_high points (95% paired
    bootstrap interval of accuracy(UGA) - accuracy(arm*))."""
    failed = [k for k, v in sorted(validity.items()) if not v["pass"]]
    if failed:
        clause = "INCONCLUSIVE (invalid): a check of section 9 fails (" + ", ".join(failed) + ")"
        if "V8" in failed:
            clause += "; BLOCKED-ON compute"
        if "G0" in failed:
            clause += "; full run not started (SymPL gate)"
        return INC_INVALID, clause
    bar = go_bar(l0)
    if C_rate > C.CALL_RATE_CAP:
        return KILL, f"KILL: all checks pass and C > {C.CALL_RATE_CAP:.1f}%"
    if ci_low > bar:
        return GO, f"GO: all checks pass, C <= {C.CALL_RATE_CAP:.1f}%, and the lower end of the 95% interval is > {bar:+.2f}"
    if ci_high < delta:
        return KILL, (f"KILL: all checks pass, the lower end of the 95% interval is <= {bar:+.2f} and its upper end "
                      f"is < +{delta:.1f} (the meaningful gain is excluded)")
    return INC_NOISE, (f"INCONCLUSIVE (noise): all checks pass, C <= {C.CALL_RATE_CAP:.1f}%, lower end <= {bar:+.2f}, "
                       f"upper end >= +{delta:.1f}")

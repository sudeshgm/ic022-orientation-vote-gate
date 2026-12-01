"""Decision rules of section 10, applied as written."""
from . import constants as C

GO = "GO"
KILL = "KILL"
INC_INVALID = "INCONCLUSIVE (invalid)"
INC_NOISE = "INCONCLUSIVE (noise)"


def decide(validity, M, C_rate, ci_low):
    """validity: dict name -> {"pass": bool}. M, C_rate in points / percent; ci_low in points."""
    failed = [k for k, v in sorted(validity.items()) if not v["pass"]]
    if failed:
        clause = "INCONCLUSIVE (invalid): any check in section 9 fails (" + ", ".join(failed) + ")"
        if "V8" in failed:
            clause += "; BLOCKED-ON compute"
        return INC_INVALID, clause
    bars = (M >= C.GO_MARGIN) and (C_rate <= C.CALL_RATE_CAP)
    if bars and ci_low > 0:
        return GO, "GO: all checks pass, M >= +5.0 points, C <= 40.0%, and the lower end of the 95% bootstrap interval is > 0"
    if bars:
        return INC_NOISE, "INCONCLUSIVE (noise): all checks pass, M >= +5.0, C <= 40.0%, but that lower end is <= 0"
    return KILL, "KILL: all checks pass and (M < +5.0 or C > 40.0%)"


def decide_secondary(validity, M, C_rate, ci_low, waived=("V7",)):
    """PREREG_ADDENDA A4: section 10 unchanged with only the listed checks waived (declared deviation)."""
    kept = {k: v for k, v in validity.items() if k not in waived}
    return decide(kept, M, C_rate, ci_low)

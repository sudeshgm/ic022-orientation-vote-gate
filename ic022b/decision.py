"""IC022b decision rule (PREREG_DRAFT.md section 10): SE-adaptive GO bar."""
from . import constants as C

GO = "GO"
KILL = "KILL"
INC_INVALID = "INCONCLUSIVE (invalid)"
INC_NOISE = "INCONCLUSIVE (noise)"


def go_bar(se_hat, delta=C.DELTA, z_power=C.Z_POWER):
    """Point-estimate bar for GO: delta - z_{0.80} * SE_hat (points)."""
    return delta - z_power * se_hat


def decide(validity, M, C_rate, ci_low, ci_high, se_hat, delta=C.DELTA):
    """validity: name -> {"pass": bool} (G0, V1-V8). M, ci_low, ci_high, se_hat in points (paired bootstrap of
    accuracy(UGA) - accuracy(arm*): percentile 95% interval and the SD of the 10,000 draws); C_rate in percent."""
    failed = [k for k, v in sorted(validity.items()) if not v["pass"]]
    if failed:
        clause = "INCONCLUSIVE (invalid): a check of section 9 fails (" + ", ".join(failed) + ")"
        if "V8" in failed:
            clause += "; BLOCKED-ON compute"
        if "G0" in failed:
            clause += "; full run not started (SymPL gate)"
        return INC_INVALID, clause
    bar = go_bar(se_hat, delta)
    if C_rate > C.CALL_RATE_CAP:
        return KILL, f"KILL: all checks pass and C > {C.CALL_RATE_CAP:.1f}%"
    if ci_low > 0 and M >= bar:
        return GO, (f"GO: all checks pass, C <= {C.CALL_RATE_CAP:.1f}%, the lower end of the 95% interval is > 0 "
                    f"and M >= {delta:.1f} - {C.Z_POWER} x SE_hat = {bar:+.2f}")
    if ci_high < delta:
        return KILL, (f"KILL: all checks pass, GO not met and the upper end of the 95% interval is < +{delta:.1f} "
                      f"(the meaningful gain is excluded)")
    return INC_NOISE, (f"INCONCLUSIVE (noise): all checks pass, C <= {C.CALL_RATE_CAP:.1f}%, GO not met "
                       f"(lower end > 0 and M >= {bar:+.2f}) and the upper end is >= +{delta:.1f}")

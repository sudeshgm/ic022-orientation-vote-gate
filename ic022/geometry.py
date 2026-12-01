"""Geometric rule (section 4) in the section-3 frame (x right, y up, z toward the viewer)."""
import math

import numpy as np

from . import constants as C


def sympl_s_to_t(v):
    """SymPL's vec_S_to_T: (x, y, z) -> (x, -y, -z). Applied to expert front vectors (PREREG_ADDENDA A1)."""
    v = np.asarray(v, dtype=float).reshape(3)
    return np.array([v[0], -v[1], -v[2]])


def xz(v):
    v = np.asarray(v, dtype=float).reshape(3)
    return np.array([v[0], 0.0, v[2]])


def left_of(f):
    f = np.asarray(f, dtype=float)
    return np.array([f[2], 0.0, -f[0]])


def angle_deg(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 90.0  # A3.5
    c = float(np.dot(a, b) / (na * nb))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def rule(category, f, p_ref, p_tgt=None, swap=False):
    """Answer text for one (f, P_ref, P_tgt). f, P in the section-3 frame; y is ignored."""
    f = xz(f)
    p_ref = xz(p_ref)
    if category == C.VIEW:
        c = -p_ref
        ang = angle_deg(f, c)
        if ang < 45.0:
            ans = "front"
        elif ang > 135.0:
            ans = "back"
        else:
            ans = "left" if float(np.dot(c, left_of(f))) > 0 else "right"
    else:
        d = xz(p_tgt) - p_ref
        if category == C.FRONT:
            ans = "in front of" if float(np.dot(d, f)) > 0 else "behind"
        elif category == C.LEFT:
            ans = "on the left" if float(np.dot(d, left_of(f))) > 0 else "on the right"
        else:
            raise ValueError(category)
    return C.SWAP[category][ans] if swap else ans

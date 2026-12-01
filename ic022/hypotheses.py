"""Joint hypotheses (section 5), from one perception record."""
import numpy as np

from . import constants as C
from .geometry import sympl_s_to_t


def front_vectors(rec):
    """Four expert front vectors in the section-3 frame, crop order of section 5."""
    return [sympl_s_to_t(o["front"]) for o in rec["orient"]]


def confidences(rec):
    return [float(o["confidence"]) for o in rec["orient"]]


def hypotheses(rec):
    """K = 8 tuples (orientation index k, f, P_ref, P_tgt); orientation-major order."""
    fs = front_vectors(rec)
    p_ref = np.asarray(rec["P_ref"], dtype=float)
    out = []
    for k, f in enumerate(fs):
        if rec["category"] == C.VIEW:
            out += [(k, f, p_ref, None), (k, f, p_ref, None)]
        else:
            for key in ("P_tgt_092", "P_tgt_108"):
                out.append((k, f, p_ref, np.asarray(rec[key], dtype=float)))
    assert len(out) == C.K_HYP
    return out


def single_estimate(rec):
    """Scale-1.0 unmirrored orientation with unscaled positions."""
    f = front_vectors(rec)[0]
    p_tgt = None if rec["category"] == C.VIEW else np.asarray(rec["P_tgt"], dtype=float)
    return f, np.asarray(rec["P_ref"], dtype=float), p_tgt


def argmax_hypothesis(rec):
    """B4: orientation hypothesis with the highest confidence (ties to the first), unscaled positions."""
    conf = confidences(rec)
    k = max(range(len(conf)), key=lambda i: (conf[i], -i))
    f = front_vectors(rec)[k]
    p_tgt = None if rec["category"] == C.VIEW else np.asarray(rec["P_tgt"], dtype=float)
    return k, f, np.asarray(rec["P_ref"], dtype=float), p_tgt

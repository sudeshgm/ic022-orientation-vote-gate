"""Synthetic perception records in the cache format of scripts/gpu_perception.py."""
import numpy as np

from ic022 import constants as C


def to_s(f_t):
    """Section-3 frame -> SymPL source frame (inverse of vec_S_to_T is itself)."""
    f = np.asarray(f_t, dtype=float)
    return [float(f[0]), float(-f[1]), float(-f[2])]


def make_record(index, category, split="test", fronts=None, p_ref=(0.0, 0.0, -5.0), p_tgt=(1.0, 0.0, -5.0),
                conf=(0.9, 0.5, 0.5, 0.5), b1_reply="A", b6=("A", "A", "toward"), uga_view=None, uga_attr=None,
                b2_raw=None, expert_ok=True, det_score=0.8, image_source="zip", position=0):
    """fronts: four facing vectors in the section-3 frame (x right, y up, z toward the viewer)."""
    fronts = fronts or [(0, 0, -1)] * 4
    two = category != C.VIEW
    rec = {"index": index, "category": category, "split": split, "position": position,
           "ref": "dog", "tgt": "cat" if two else None, "image_source": image_source, "image_size": [640, 480],
           "det": {"ref": {"box": [10, 10, 100, 100], "score": det_score},
                   "tgt": ({"box": [200, 10, 300, 100], "score": det_score} if two else None)},
           "det_score": det_score, "expert_ok": expert_ok, "expert_error": None if expert_ok else "reference not detected",
           "K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]], "depth_shape": [480, 640],
           "P_ref": list(p_ref), "P_tgt": list(p_tgt) if two else None,
           "P_tgt_092": [0.92 * v for v in p_tgt] if two else None,
           "P_tgt_108": [1.08 * v for v in p_tgt] if two else None,
           "orient": [{"crop": n, "confidence": c, "front": to_s(f), "azimuth": 0.0, "azimuth_raw": 0.0,
                       "polar": 0.0, "rotation": 0.0, "scale": s, "mirrored": m, "crop_box": [0, 0, 1, 1]}
                      for n, c, f, (s, m) in zip(("s1.0", "s1.2", "s0.9", "s1.0_mirror"), conf, fronts, C.CROPS)],
           "b1": {"reply": b1_reply}, "b6": {"replies": list(b6)},
           "uga_view": uga_view if not two else None,
           "uga_attr": uga_attr if two else None,
           "b2": ({"raw": b2_raw, "wall_s": 1.0} if split == "test" else None),
           "timing": {"b1": 0.1, "detection": 0.2}}
    if not two and rec["uga_view"] is None:
        rec["uga_view"] = {s: "no" for s in ("front", "left", "back", "right")}
    if two and rec["uga_attr"] is None:
        rec["uga_attr"] = {"0_facing_image_right": "no", "1_facing_camera": "no"}
    if not expert_ok:
        rec["orient"] = []
        rec["P_ref"] = None
    return rec


def item_of(rec):
    return {"category": rec["category"], "split": rec["split"], "options": list(C.OPTIONS[rec["category"]])}

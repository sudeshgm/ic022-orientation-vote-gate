"""CPU stand-ins for the GPU experts used by scripts/gpu_perception.py (no torch, no weights)."""
import math

import numpy as np
from PIL import Image, ImageOps


class MockExperts:
    def __init__(self, missing=(), no_ref=(), no_tgt=(), vlm_reply="A", sympl_raw="Left", raise_depth=()):
        self.missing, self.no_ref, self.no_tgt = set(missing), set(no_ref), set(no_tgt)
        self.vlm_reply, self.sympl_raw, self.raise_depth = vlm_reply, sympl_raw, set(raise_depth)
        self.calls = {"vlm": 0, "sympl": 0, "orient": 0}
        self._item = None

    def image(self, item):
        self._item = item
        if item["index"] in self.missing:
            return None, "missing", "not in zip; url: 404"
        return Image.new("RGB", (640, 480), (120, 80, 40)), "zip", None

    def prepare_detection(self, img):
        return "tensor"

    def detect(self, det_in, name, W, H):
        it = self._item["index"]
        if it in self.no_ref and name == self._ref:
            return None, 0.0
        if it in self.no_tgt and name != self._ref:
            return None, 0.0
        return ([100.0, 100.0, 200.0, 300.0] if name == self._ref else [400.0, 120.0, 500.0, 260.0]), 0.42

    @property
    def _ref(self):
        from gpu_perception import parse_names
        return parse_names(self._item["question"], self._item["category"])[0]

    def depth(self, img):
        if self._item["index"] in self.raise_depth:
            raise RuntimeError("depth failed")
        d = np.full((img.size[1], img.size[0]), 5.0, dtype=np.float32)
        K = np.array([[500.0, 0, img.size[0] / 2], [0, 500.0, img.size[1] / 2], [0, 0, 1]])
        return d, K

    def mirror(self, crop):
        return ImageOps.mirror(crop)

    def orient(self, crop):
        self.calls["orient"] += 1
        assert max(crop.size) == 512
        return {"azimuth": 30.0, "polar": 10.0, "rotation": 0.0, "confidence": 0.8}

    def front(self, az, pol):
        a, p = math.radians(az), math.radians(pol)
        v = np.array([-math.sin(a), math.sin(p) * math.cos(a), -math.cos(p) * math.cos(a)])
        return (v / np.linalg.norm(v)).tolist()

    def vlm(self, img, text):
        self.calls["vlm"] += 1
        return self.vlm_reply

    def sympl(self, img, question):
        self.calls["sympl"] += 1
        return self.sympl_raw

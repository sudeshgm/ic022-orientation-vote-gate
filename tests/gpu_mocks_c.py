"""CPU stand-ins for the GPU experts used by ic022c/gpu_perception_c.py (no torch, no weights)."""
import hashlib
import math

import numpy as np
from PIL import Image, ImageOps


class MockExpertsC:
    def __init__(self, missing=(), undetected=(), vlm_reply="A", sympl_raw=None, raise_depth=()):
        self.missing, self.undetected = set(missing), set(undetected)  # undetected: {(index, name)}
        self.vlm_reply, self.sympl_raw, self.raise_depth = vlm_reply, sympl_raw, set(raise_depth)
        self.calls = {"vlm": 0, "sympl": [], "orient": 0, "depth": 0, "detect": [], "detect_all": []}
        self._item = None
        self._k = 0

    def image(self, item):
        self._item = item
        if item["index"] in self.missing:
            return None, "missing", "not in zip", None
        img = Image.new("RGB", (640, 480), (120, 80, 40))
        return img, ("tsv" if item["source"] == "S" else "zip"), None, hashlib.sha256(img.tobytes()).hexdigest()

    def prepare_detection(self, img):
        return "tensor"

    def _box(self, n):
        return [100.0 + 150 * n, 100.0, 200.0 + 150 * n, 300.0]

    def detect(self, det_in, name, W, H):
        self.calls["detect"].append(name)
        if (self._item["index"], name) in self.undetected:
            return None, 0.0
        n = len(self.calls["detect"]) % 3
        return self._box(n), 0.40 + 0.01 * n

    def detect_all(self, det_in, name, W, H):
        """Top box equal to the last detect() box (the same entity), then a distinct box."""
        self.calls["detect_all"].append(name)
        if (self._item["index"], name) in self.undetected:
            return []
        n = len(self.calls["detect"]) % 3
        return [(self._box(n), 0.6), (self._box((n + 1) % 3), 0.5)]

    def depth(self, img):
        self.calls["depth"] += 1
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
        self._k += 1
        return {"azimuth": 30.0 + 10 * (self._k % 4), "polar": 10.0, "rotation": 0.0, "confidence": 0.8}

    def front(self, az, pol):
        a, p = math.radians(az), math.radians(pol)
        v = np.array([-math.sin(a), math.sin(p) * math.cos(a), -math.cos(p) * math.cos(a)])
        return (v / np.linalg.norm(v)).tolist()

    def vlm(self, img, text):
        self.calls["vlm"] += 1
        return self.vlm_reply

    def sympl(self, img, question, category):
        self.calls["sympl"].append(category)
        if self.sympl_raw is not None:
            return self.sympl_raw
        return self._item["options"][0]

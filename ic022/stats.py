"""Accuracy, call rate, and the paired item bootstrap of section 8."""
import numpy as np

from . import constants as C


def correct_vector(pred, gold, ids):
    return np.array([1 if (pred.get(i) is not None and pred.get(i) == gold[i]) else 0 for i in ids], dtype=np.int64)


def n_correct(pred, gold, ids):
    return int(correct_vector(pred, gold, ids).sum())


def accuracy(pred, gold, ids):
    """Percent."""
    return 100.0 * n_correct(pred, gold, ids) / len(ids) if ids else float("nan")


def call_rate(calls, ids):
    """Percent of ids on which UGA issues a VLM query (gated query or expert-failure fallback)."""
    return 100.0 * sum(1 for i in ids if calls[i]) / len(ids) if ids else float("nan")


def bootstrap_diff(correct_a, correct_b, draws=C.BOOT_DRAWS, seed=C.BOOT_SEED):
    """Percentile 95% interval of mean(a) - mean(b) in points, paired over items (A3.8)."""
    a = np.asarray(correct_a, dtype=np.float64)
    b = np.asarray(correct_b, dtype=np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    d = 100.0 * (a[idx].mean(axis=1) - b[idx].mean(axis=1))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi), d

import numpy as np
import pytest

from ic022 import constants as C
from ic022.decision import GO, INC_INVALID, INC_NOISE, KILL, decide, decide_secondary
from ic022.stats import accuracy, bootstrap_diff, call_rate


def test_accuracy_and_call_rate():
    assert accuracy({"a": "x", "b": "y"}, {"a": "x", "b": "z"}, ["a", "b"]) == 50.0
    assert accuracy({"a": None}, {"a": "x"}, ["a"]) == 0.0
    assert call_rate({"a": True, "b": False, "c": True, "d": False}, ["a", "b", "c", "d"]) == 50.0


def test_bootstrap_draws_seed_and_percentiles():
    rng = np.random.default_rng(123)
    a = rng.integers(0, 2, 400)
    b = rng.integers(0, 2, 400)
    lo, hi, d = bootstrap_diff(a, b)
    assert d.shape == (C.BOOT_DRAWS,)
    idx = np.random.default_rng(0).integers(0, 400, size=(10000, 400))
    ref = 100.0 * (a[idx].mean(axis=1) - b[idx].mean(axis=1))
    assert np.allclose(d, ref)
    assert (lo, hi) == tuple(np.percentile(ref, [2.5, 97.5]))
    lo2, hi2, _ = bootstrap_diff(a, b)
    assert (lo, hi) == (lo2, hi2)                       # deterministic


def test_bootstrap_identical_is_zero():
    a = np.ones(400)
    lo, hi, _ = bootstrap_diff(a, a)
    assert lo == 0.0 and hi == 0.0


def _valid(**fail):
    v = {f"V{k}": {"pass": True} for k in range(1, 9)}
    for k in fail:
        v[k]["pass"] = False
    return v


@pytest.mark.parametrize("k", [f"V{i}" for i in range(1, 9)])
def test_any_validity_failure_is_inconclusive(k):
    out, clause = decide(_valid(**{k: True}), 20.0, 10.0, 5.0)
    assert out == INC_INVALID and k in clause
    assert ("BLOCKED-ON compute" in clause) == (k == "V8")


def test_go():
    assert decide(_valid(), 5.0, 40.0, 0.25)[0] == GO
    assert decide(_valid(), 12.5, 10.0, 3.0)[0] == GO


def test_noise():
    assert decide(_valid(), 6.0, 30.0, 0.0)[0] == INC_NOISE
    assert decide(_valid(), 6.0, 30.0, -1.0)[0] == INC_NOISE


def test_kill_by_margin_and_by_call_rate():
    assert decide(_valid(), 4.75, 10.0, 1.0)[0] == KILL
    assert decide(_valid(), -3.0, 10.0, -8.0)[0] == KILL
    assert decide(_valid(), 8.0, 40.25, 2.0)[0] == KILL
    assert decide(_valid(), 4.0, 41.0, -1.0)[0] == KILL


def test_invalid_takes_precedence_over_go():
    assert decide(_valid(V5=True), 30.0, 0.0, 20.0)[0] == INC_INVALID


def test_secondary_waives_only_v7():
    assert decide_secondary(_valid(V7=True), 6.0, 30.0, 1.0)[0] == GO
    assert decide_secondary(_valid(V7=True), 2.0, 30.0, -1.0)[0] == KILL
    assert decide_secondary(_valid(V7=True), 6.0, 30.0, -1.0)[0] == INC_NOISE
    out, clause = decide_secondary(_valid(V7=True, V4=True), 6.0, 30.0, 1.0)
    assert out == INC_INVALID and "V4" in clause and "V7" not in clause
    assert decide(_valid(V7=True), 6.0, 30.0, 1.0)[0] == INC_INVALID

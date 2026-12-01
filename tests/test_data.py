import os
import shutil

import pytest

from ic022 import constants as C
from ic022.analysis import FLIP, Paths, run_score, run_tune
from ic022.data import check_inputs, sha256_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = os.environ.get("IC022_PARQUET", "/workspace/ic022_work/3dsrbench_v1-00000-of-00001.parquet")
SPLIT = os.path.join(ROOT, "data", "split.csv")
PROMPTS = os.path.join(ROOT, "prompts.json")


def test_committed_hashes():
    assert sha256_file(SPLIT) == C.SPLIT_SHA256
    assert sha256_file(PROMPTS) == C.PROMPTS_SHA256
    assert sha256_file(os.path.join(ROOT, "PREREG.md")) == C.PREREG_SHA256


@pytest.mark.skipif(not os.path.exists(REAL), reason="real parquet not present")
def test_check_inputs_real(tmp_path):
    r = check_inputs(REAL, SPLIT, PROMPTS)
    assert r["ok"] and r["n_total"] == 525 and r["n_dev"] == 125 and r["n_test"] == 400
    assert r["per_category"] == {c: {"dev": C.DEV_PER_CATEGORY[c], "test": C.TEST_PER_CATEGORY[c]} for c in C.CATEGORIES}
    assert r["split_rebuild_matches"]
    bad = tmp_path / "split.csv"
    lines = open(SPLIT).read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.endswith(",dev"))
    lines[i] = lines[i][:-4] + ",test"
    bad.write_text("\n".join(lines) + "\n")
    r = check_inputs(REAL, str(bad), PROMPTS)
    assert not r["ok"] and not r["split_sha_ok"] and not r["split_rebuild_matches"]


def test_flip_mapping():
    assert FLIP[C.LEFT]["on the left"] == "on the right" and FLIP[C.FRONT]["behind"] == "behind"
    assert FLIP[C.VIEW]["left"] == "right" and FLIP[C.VIEW]["back"] == "back"


@pytest.mark.skipif(not os.path.exists(REAL), reason="real parquet not present")
def test_tune_and_score_refuse_without_committed_cache(tmp_path):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    shutil.copy(SPLIT, repo / "data" / "split.csv")
    shutil.copy(PROMPTS, repo / "prompts.json")
    shutil.copy(os.path.join(ROOT, "PREREG.md"), repo / "PREREG.md")
    (repo / "cache").mkdir()
    p = Paths(str(repo), REAL)
    with pytest.raises(SystemExit):
        run_tune(p)          # no cache / SHA256SUMS
    with pytest.raises(SystemExit):
        run_score(p)         # dev_choices.json not committed

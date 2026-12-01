"""V2 blindness: the GPU perception script loads and runs on a parquet copy without the answer column."""
import ast
import json
import os
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpu_perception as G
from gpu_mocks import MockExperts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(ROOT, "data", "split.csv")
PROMPTS = json.load(open(os.path.join(ROOT, "prompts.json")))
REAL = os.environ.get("IC022_PARQUET", "/workspace/ic022_work/3dsrbench_v1-00000-of-00001.parquet")

QUESTIONS = {
    "orientation_in_front_of": "Consider the real-world 3D locations and orientations of the objects. If I stand at the dog's position facing where it is facing, is the white board in front of me or behind me?",
    "orientation_on_the_left": "Consider the real-world 3D locations and orientations of the objects. If I stand at the grey dog's position facing where it is facing, is the brown dog on the left or right of me?",
    "orientation_viewpoint": "Consider the real-world 3D locations and orientations of the objects. Which side of the green bus is facing the camera?",
}
OPTS = {"orientation_in_front_of": ["in front of", "behind", None, None],
        "orientation_on_the_left": ["on the left", "on the right", None, None],
        "orientation_viewpoint": ["front", "left", "back", "right"]}


def synthetic_parquet(path, with_answer):
    rows = G.read_split(SPLIT)
    cols = {"index": [], "question": [], "A": [], "B": [], "C": [], "D": [], "category": [], "image_source": [],
            "image_url": []}
    if with_answer:
        cols["answer"] = []
    for r in rows:
        cols["index"].append(r["index"])
        cols["question"].append(QUESTIONS[r["category"]])
        for k, v in zip("ABCD", OPTS[r["category"]]):
            cols[k].append(v)
        cols["category"].append(r["category"])
        cols["image_source"].append("MS-COCO")
        cols["image_url"].append("http://images.cocodataset.org/train2017/000000410005.jpg")
        if with_answer:
            cols["answer"].append("A")
    pq.write_table(pa.table(cols), path)


def drop_answer_copy(src, dst):
    t = pq.read_table(src)
    pq.write_table(t.drop(["answer"]), dst)


def test_loader_runs_without_answer_column(tmp_path):
    p = tmp_path / "noanswer.parquet"
    synthetic_parquet(p, with_answer=False)
    items = G.load_items(str(p), SPLIT, expected_parquet_sha=None)
    assert len(items) == 525 and all("answer" not in it for it in items)
    assert [it["index"] for it in items] == [r["index"] for r in G.read_split(SPLIT)]


@pytest.mark.skipif(not os.path.exists(REAL), reason="real parquet not present")
def test_loader_runs_on_real_parquet_copy_without_answer(tmp_path):
    p = tmp_path / "real_noanswer.parquet"
    drop_answer_copy(REAL, p)
    assert "answer" not in pq.read_schema(p).names
    items = G.load_items(str(p), SPLIT, expected_parquet_sha=None)
    assert len(items) == 525
    assert sum(it["split"] == "dev" for it in items) == 125
    assert all(G.parse_names(it["question"], it["category"])[0] for it in items)
    # with the pinned hash check on the original file, the answer column is still never materialised
    items2 = G.load_items(REAL, SPLIT)
    assert all("answer" not in it for it in items2)


def test_answer_column_is_projected_out(tmp_path, monkeypatch):
    p = tmp_path / "with_answer.parquet"
    synthetic_parquet(p, with_answer=True)
    seen = {}
    orig = pq.read_table

    def spy(path, columns=None, **kw):
        seen["columns"] = columns
        return orig(path, columns=columns, **kw)
    monkeypatch.setattr(pq, "read_table", spy)
    G.load_items(str(p), SPLIT, expected_parquet_sha=None)
    assert seen["columns"] is not None and "answer" not in seen["columns"]


def test_pipeline_runs_without_answer_column(tmp_path):
    p = tmp_path / "noanswer.parquet"
    synthetic_parquet(p, with_answer=False)
    items = G.load_items(str(p), SPLIT, expected_parquet_sha=None)
    sel = G.select_items(items, smoke=True)
    out = tmp_path / "out"
    session = {"t0": 0.0, "smoke": True, "shard": None, "n_shards": None, "status": "started", "setup_s": 1.0}
    ex = MockExperts()
    v6_list = [it for it in items if it["index"] in set(G.v6_ids(items))]
    v6 = G.run_items(sel, ex, PROMPTS, str(out), session, v6_list=v6_list, smoke=True, log=lambda m: None)
    session["status"] = "complete"
    G.finish(str(out), session, v6)
    for n in ("perception.jsonl", "run_meta.json", "SHA256SUMS.txt"):
        assert (out / n).exists()
    recs = [json.loads(l) for l in open(out / "perception.jsonl")]
    assert len(recs) == 12 and all("answer" not in r and "gold" not in r for r in recs)
    assert G.check_sums(str(out))


def test_script_has_no_answer_access():
    src = open(os.path.join(ROOT, "scripts", "gpu_perception.py")).read()
    tree = ast.parse(src)
    lits = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "answer"]
    assert len(lits) == 1  # only ANSWER_COL = "answer", used to exclude the column
    for n in ast.walk(tree):  # never indexed or fetched by key
        if isinstance(n, ast.Subscript):
            assert not (isinstance(n.slice, ast.Name) and n.slice.id == "ANSWER_COL")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "pop", "column"):
            assert not any(isinstance(a, ast.Name) and a.id == "ANSWER_COL" for a in n.args)


def test_import_pulls_no_heavy_dependency():
    code = ("import sys; sys.path.insert(0, %r); import gpu_perception; "
            "bad = [m for m in ('torch', 'transformers', 'numpy', 'PIL', 'pyarrow') if m in sys.modules]; "
            "assert not bad, bad" % os.path.join(ROOT, "scripts"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

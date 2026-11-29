"""Paired comparison of runs: cluster bootstrap, exact McNemar, comparability checks and compare_runs --strict (offline)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import BENCH, make_args, mock_cfg

from surgir_bench.common import read_json, write_json
from surgir_bench.evaluation.paired import cluster_key, comparability, mcnemar_exact, paired_bootstrap, strict_failures

SCRIPT = BENCH / "scripts/compare_runs.py"


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(2 / 32) and mcnemar_exact(5, 0) == mcnemar_exact(0, 5)
    assert mcnemar_exact(1, 9) == pytest.approx(2 * (1 + 10) / 1024)
    assert 0 < mcnemar_exact(10, 600) < 1e-100                     # large counts: no overflow


def test_cluster_keys():
    row = {"sample_id": "s1", "class_id": "c1", "duplicate_group": None}
    assert cluster_key(row, "duplicate_group") == "s1" and cluster_key(row, "class") == "c1" and cluster_key(row, "sample") == "s1"
    assert cluster_key({**row, "duplicate_group": "s0"}, "duplicate_group") == "s0"
    with pytest.raises(ValueError):
        cluster_key(row, "tray")


def test_paired_bootstrap_properties():
    same = [True, False, True, True]
    r = paired_bootstrap(same, same, ["a", "b", "c", "d"], 500, seed=1)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0 and r["n_clusters"] == 4
    rng = np.random.default_rng(0)
    ref = list(rng.random(400) < 0.3)
    oth = [x or (rng.random() < 0.2) for x in ref]                   # other run is better on some samples
    by_sample = paired_bootstrap(ref, oth, [str(i) for i in range(400)], 2000, seed=3)
    assert by_sample == paired_bootstrap(ref, oth, [str(i) for i in range(400)], 2000, seed=3)      # deterministic for a seed
    assert by_sample["diff"] == pytest.approx((sum(oth) - sum(ref)) / 400)
    assert by_sample["ci_low"] < by_sample["diff"] < by_sample["ci_high"] and by_sample["ci_low"] > 0
    # clusters whose samples move together: the CI must widen when they are resampled as units
    cl_ref = [i < 200 for i in range(400)]
    cl_oth = [i < 260 for i in range(400)]
    groups = [str(i // 20) for i in range(400)]                       # 20 clusters of 20 identical outcomes
    w_sample = paired_bootstrap(cl_ref, cl_oth, [str(i) for i in range(400)], 2000, seed=0)
    w_group = paired_bootstrap(cl_ref, cl_oth, groups, 2000, seed=0)
    assert w_group["n_clusters"] == 20
    assert (w_group["ci_high"] - w_group["ci_low"]) > 2 * (w_sample["ci_high"] - w_sample["ci_low"])
    one = paired_bootstrap(cl_ref, cl_oth, ["x"] * 400, 100)          # a single cluster: degenerate CI at the difference
    assert one["ci_low"] == pytest.approx(one["diff"]) and one["ci_high"] == pytest.approx(one["diff"])
    with pytest.raises(ValueError):
        paired_bootstrap([], [], [], 10)


def _fake_run(**meta) -> dict:
    base = {"runtime": {"packages": {"transformers": "5.24.1", "torch": "2.15.0"}, "python_env": {"kind": "venv", "name": ".venv"}},
            "model": {"backend": "local", "name": "Qwen3.5-9B", "torch_dtype": "bfloat16", "thinking": {"effective": False},
                      "checkpoint": {"config_sha256": "c", "weights_index_sha256": "w", "weight_shards": [{"file": "a", "bytes": 1}]}},
            "generation": {"do_sample": False, "max_new_tokens": 512, "batch_size": 1}, "image_preprocessing": {"max_side": None},
            "benchmark": {"questions_sha256": "q", "content_hash": "h"}, "ground_truth_version": {"ground_truth_sha256": "g"},
            "sample_ids": ["s1", "s2"]}
    for k, v in meta.items():
        base[k] = v
    return {"meta": base, "metrics": {"parser_version": "parser_v1", "aliases_version": "aliases_v2", "aliases_sha256": "a",
                                      "scoring_rules": {"unknown": "never correct"}}}


def test_comparability_checks_and_old_runs():
    a, b = _fake_run(), _fake_run()
    checks = comparability([a, b], ["A", "B"])
    assert all(c["status"] == "same" for c in checks) and not strict_failures(checks)
    b2 = _fake_run(generation={"do_sample": False, "max_new_tokens": 512, "temperature": None})       # unset == None
    assert not strict_failures(comparability([a, b2], ["A", "B"]))
    c = _fake_run(runtime={"packages": {"transformers": "5.2.0", "torch": "2.10.0"}}, sample_ids=["s2", "s1"],
                  generation={"do_sample": False, "max_new_tokens": 256})
    fails = {x["check"]: x for x in strict_failures(comparability([a, c], ["A", "C"]))}
    assert {"transformers version", "torch version", "generation max_new_tokens", "ordered sample list"} <= set(fails)
    assert "(same set, other order)" in fails["ordered sample list"]["values"]["C"]
    assert "python env" not in fails                                   # optional: missing in one run is not a failure
    old = _fake_run()
    del old["meta"]["benchmark"]["questions_sha256"], old["meta"]["sample_ids"], old["meta"]["runtime"]["packages"]
    del old["metrics"]["aliases_sha256"]
    res = {x["check"]: x for x in comparability([a, old], ["A", "OLD"])}
    assert res["benchmark questions sha256"]["status"] == "unknown" and res["benchmark questions sha256"]["values"]["OLD"] == "unknown"
    assert res["ordered sample list"]["status"] == "unknown" and res["alias dictionary sha256"]["status"] == "unknown"
    assert {"benchmark questions sha256", "transformers version", "ordered sample list"} <= {x["check"] for x in strict_failures(res.values())}
    api = _fake_run(model={"backend": "api", "name": "x"})
    st = {x["check"]: x["status"] for x in comparability([api, _fake_run(model={"backend": "api", "name": "x"})], ["A", "B"])}
    assert st["checkpoint config sha256"] == "not_recorded"                 # nothing to compare: not a strict failure


def _evaluated_run(built, out: Path, responses=None):
    from surgir_bench.evaluation.evaluate import evaluate_run
    from surgir_bench.runner import Runner
    cfg = mock_cfg(built, out, responses=responses)
    r = Runner(cfg, make_args(no_eval=True))
    r.prepare()
    d = r.run()
    evaluate_run(d, built.benchmark, Path(cfg["evaluation"]["aliases"]))
    return d


def _compare(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


def test_compare_runs_bootstrap_and_strict(built, tmp_path):
    d1 = _evaluated_run(built, tmp_path / "res")
    d2 = _evaluated_run(built, tmp_path / "res", responses=['{"L1": "Clamps", "L2": "Kelly Clamp", "L3": "Unknown"}'])
    assert d1 != d2
    md = tmp_path / "cmp.md"
    p = _compare("--runs", d1, d2, "--strict", "--bootstrap", 500, "--out", md)
    assert p.returncode == 0, p.stderr
    t = md.read_text()
    assert "strict mode: all" in t and "## Comparability" in t and "## Paired differences vs E1" in t
    assert "| E1-2 | L2 |" in t and "95% CI" in t and "500 resamples" in t and "Transitions E1 -> E1-2" in t   # duplicate labels made unique
    n_rows = sum(1 for _ in open(d1 / "evaluated_results.jsonl"))
    assert f"from {n_rows} samples" in t
    assert "unit GT class" in _compare("--runs", d1, d2, "--cluster", "class", "--bootstrap", 200).stdout
    assert "Bootstrap disabled" in _compare("--runs", d1, d2, "--bootstrap", 0).stdout
    # a run from another environment: strict refuses, the default prints a warning
    meta = read_json(d2 / "experiment_metadata.json")
    meta["runtime"]["packages"]["transformers"] = "0.0.1"
    write_json(d2 / "experiment_metadata.json", meta)
    p = _compare("--runs", d1, d2, "--strict", "--out", tmp_path / "refused.md")
    assert p.returncode == 2 and "transformers version (differs)" in p.stderr and not (tmp_path / "refused.md").exists()
    p = _compare("--runs", d1, d2, "--bootstrap", 100)
    assert p.returncode == 0 and "diagnostic comparison only" in p.stdout and "| transformers version | differs |" in p.stdout
    # an old run without recorded fields stays readable
    del meta["sample_ids"], meta["benchmark"]["questions_sha256"]
    write_json(d2 / "experiment_metadata.json", meta)
    p = _compare("--runs", d1, d2, "--bootstrap", 100)
    assert p.returncode == 0 and "| ordered sample list | unknown |" in p.stdout
    assert json.loads(json.dumps(meta))                                  # metadata still valid JSON


def test_compare_runs_restricted_to_a_split(built, tmp_path):
    from surgir_bench.evaluation.evaluate import evaluate_run
    from surgir_bench.runner import Runner
    full_a = _evaluated_run(built, tmp_path / "res")
    full_b = _evaluated_run(built, tmp_path / "res", responses=['{"L1": "Clamps", "L2": "Kelly Clamp", "L3": "Unknown"}'])
    ids = sorted(json.loads(line)["sample_id"] for line in open(full_a / "evaluated_results.jsonl"))
    split = tmp_path / "split.json"
    write_json(split, {"name": "test_x", "sample_ids": ids[1::2]})
    cfg = mock_cfg(built, tmp_path / "res", responses=['{"L1": "Scissors", "L2": "Mayo Scissors", "L3": "Unknown"}'])
    r = Runner(cfg, make_args(no_eval=True, sample_list=str(split)))
    r.prepare()
    on_split = r.run()
    evaluate_run(on_split, built.benchmark, Path(cfg["evaluation"]["aliases"]))
    md = tmp_path / "cmp.md"
    p = _compare("--runs", full_a, full_b, on_split, "--sample-list", split, "--strict", "--bootstrap", 200, "--out", md)
    assert p.returncode == 0, p.stderr
    t = md.read_text()
    assert f"# Run comparison ({len(ids[1::2])} common samples)" in t and "split: `" in t and "lacks" not in t
    # a run that does not cover the whole split is refused in strict mode
    write_json(split, {"name": "test_y", "sample_ids": ids})
    p = _compare("--runs", full_a, on_split, "--sample-list", split, "--strict", "--out", tmp_path / "no.md")
    assert p.returncode == 2 and "ordered sample list (on the split) (differs)" in p.stderr
    p = _compare("--runs", full_a, on_split, "--sample-list", split, "--bootstrap", 0)
    assert p.returncode == 0 and "lacks" in p.stdout

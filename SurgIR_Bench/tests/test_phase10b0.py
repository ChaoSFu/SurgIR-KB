"""Phase 10B.0 (docs/phase10b0_frozen_test_protocol.md): split registration, GT isolation, frozen fusion rules, candidate
containment, single-view isolation, KB protection, and (when the local outputs exist) the dev_v2 regression gate."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

from surgir_bench.local_visual_matching import candidates as CA
from surgir_bench.retrieval import diag, views

BENCH = Path(__file__).resolve().parents[1]
RUNNER = BENCH / "scripts" / "run_phase10b0_test.py"
EVAL = BENCH / "scripts" / "eval_phase10b0_test.py"
OUT = BENCH / "retrieval" / "phase10b0_test_v2"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runner():
    return _load(RUNNER, "run_phase10b0_test")


def test_only_registered_splits(runner, tmp_path, monkeypatch):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"name": "test_v2", "sample_ids": ["a", "b"]}))
    cfg = {"splits": {"test": {"path": str(p), "name": "test_v2", "sha256": "0" * 64, "n": 2}}}
    monkeypatch.setattr(runner, "resolve_path", lambda x: Path(x))
    with pytest.raises(SystemExit, match="sha256"):
        runner.load_split(cfg, "test")
    with pytest.raises(SystemExit, match="unknown split"):
        runner.load_split(cfg, "hospi_g1")
    cfg2 = {"splits": {"test": {"path": str(p), "name": "dev_v2", "n": 2}}}
    with pytest.raises(SystemExit, match="registered"):
        runner.load_split(cfg2, "test")
    cfg3 = {"splits": {"test": {"path": str(p), "name": "test_v2", "n": 3}}}
    with pytest.raises(SystemExit, match="expected"):
        runner.load_split(cfg3, "test")


def test_gt_independent_inference_and_gt_checked_evaluation():
    src = RUNNER.read_text()
    stripped = re.sub(r'"ground_truth_read": False', "", src)
    assert "ground_truth" not in stripped and "dev_v2_ground_truth" not in stripped
    ev = EVAL.read_text()
    assert "benchmark_manifest.json" in ev and "dev_v2_ground_truth.manifest.json" in ev
    assert "changed after inference" in ev                       # rankings re-hashed before scoring


def test_frozen_kb_protection():
    src = RUNNER.read_text()
    assert src.count("kb_hash()") >= 4 and "KB v1 hash changed" in src
    assert "np.save(c.p10" not in src and "write_json(c.p10" not in src   # Phase 10A / 10A+ caches are read only


def test_nested_rrf_matches_phase8_and_r14_rule(runner):
    types = ["a", "b", "c", "d"]
    ra, rb = ["a", "b", "c", "d"], ["c", "a", "d", "b"]
    s = runner.MG.rrf(ra, rb, types, 60)
    assert np.allclose(s, views.rrf(ra, rb, types, 60))
    assert diag.order(s, types)[0] == "a"


def test_top10_containment_and_recall_invariance():
    rng = np.random.default_rng(0)
    types = [f"t{i:02d}" for i in range(94)]
    for _ in range(20):
        ranking = list(rng.permutation(types))
        score = dict(zip(types, rng.random(94)))
        new = CA.rrf_topk(ranking, score)
        assert set(new[:10]) == set(ranking[:10]) and new[10:] == ranking[10:]
        for k in (10, 20):
            assert set(new[:k]) == set(ranking[:k])                  # R@10 / R@20 cannot change


def test_single_view_isolation():
    src = RUNNER.read_text()
    assert 'R[f"T05@{tag}"] = rrf_rows(R[f"T01@{tag}"], R[f"T04@{tag}"], c)' in src
    assert 'R[f"T07@{tag}"] = fuse(R[f"T05@{tag}"], loc["P02"][lv])' in src
    assert "S.text_scores([Qg[v]], E, c.types, arm)" in src


def test_deterministic_ranking_ties_by_type_id():
    s = np.array([[0.5, 0.5, 0.1]])
    assert diag.rankings(s, ["b", "a", "c"], ["x"])[0]["ranking"] == ["a", "b", "c"]


@pytest.mark.skipif(not (OUT / "dev" / "rank_manifest.json").exists(), reason="dev regression outputs not present (local run only)")
def test_dev_regression_gate_outputs():
    man = json.loads((OUT / "dev" / "rank_manifest.json").read_text())
    for k in ("T05_equals_phase8_F-T02", "T04_equals_phase8_T02", "T07_equals_phase10aplus_A05-FT02", "T06_equals_phase10aplus_P02-U",
              "T08_equals_phase10aplus_C01-U", "P02_query_tokens_equal_phase10aplus", "P02_local_scores_max_abs_diff_le_1e-6",
              "candidate_sets_and_tails_unchanged"):
        assert man["checks"][k], k
    ev = BENCH / "reports" / "phase10b0_dev_eval.json"
    if ev.exists():
        assert json.loads(ev.read_text())["pass"]


@pytest.mark.skipif(not (OUT / "audit" / "audit.json").exists(), reason="audit outputs not present (local run only)")
def test_reference_cache_compatibility():
    au = json.loads((OUT / "audit" / "audit.json").read_text())
    assert au["checks"]["p02_reference_cache_reencodes_within_1e-5"] and au["checks"]["kb_v1_unchanged"]

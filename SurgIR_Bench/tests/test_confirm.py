"""test_v2 confirmation gate and statistics (offline): a test split needs the approved, committed, unmodified protocol;
recorded protocols must still verify; Holm adjustment and the bootstrap p used for the interaction hypothesis; the
confirmation scripts never read ground truth on the ranking side and evaluate once."""
from __future__ import annotations

import importlib.util

import pytest
from conftest import BENCH

from surgir_bench import protocol

PLAN = "docs/test_v2_confirmation_plan.md"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_protocol_gate():
    v = protocol.verify(PLAN)
    assert v["path"].endswith(PLAN) and len(v["sha256"]) == 64 and len(v["commit"]) == 40
    assert protocol.verify(v["path"]) == v                                   # repository-relative path, as manifests record it
    assert protocol.require("dev_v2", "benchmark/splits/dev_v2_seed42.json", None) is None
    with pytest.raises(SystemExit, match="test split"):
        protocol.require("test_v2", "benchmark/splits/test_v2_seed42.json", None)
    with pytest.raises(SystemExit, match="test split"):
        protocol.require(None, "benchmark/splits/test_v2_seed42.json", None)
    with pytest.raises(SystemExit, match="not an approved protocol"):
        protocol.verify("docs/retrieval_p3_dev_v2.md")
    assert protocol.check_recorded({"path": v["path"], "sha256": v["sha256"]}, "x") == v
    with pytest.raises(SystemExit, match="another version"):
        protocol.check_recorded({"path": v["path"], "sha256": "0" * 64}, "x")
    with pytest.raises(SystemExit, match="records no approved protocol"):
        protocol.check_recorded(None, "x")


def test_holm_and_bootstrap_p():
    ev = _script("confirm_test_v2_eval")
    adj = ev.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})          # 3 x 0.01, max(2 x 0.03, 0.03), max(1 x 0.04, 0.06)
    p, lo, hi = ev.bootstrap_p([1.0] * 30 + [0.0] * 10, n_resamples=2000)
    assert p < 0.01 and 0 < lo < hi <= 1
    p0, lo0, hi0 = ev.bootstrap_p([1.0, -1.0] * 20, n_resamples=2000)
    assert p0 > 0.5 and lo0 < 0 < hi0


def test_confirmation_scripts_isolation():
    src = (BENCH / "scripts/confirm_test_v2_retrieval.py").read_text()
    assert "ground_truth" not in src.replace("ground_truth_read", "") and "evaluated_results" not in src
    assert "protocol.require" in src and "protocol.require" in (BENCH / "scripts/confirm_test_v2_eval.py").read_text()
    assert "rerun_reason" in (BENCH / "scripts/confirm_test_v2_eval.py").read_text()


def test_evaluator_stops_without_a_complete_set_of_runs(tmp_path, monkeypatch):
    """A missing arm stops the evaluation before anything is written (it must not leave a partial, one-shot report)."""
    import json
    import sys
    ev = _script("confirm_test_v2_eval")
    sl = tmp_path / "dev_tmp.json"
    sl.write_text(json.dumps({"name": "dev_tmp", "sample_ids": ["s1", "s2"]}))
    cdir = tmp_path / "confirm"
    (cdir / "candidates").mkdir(parents=True)
    for p in (cdir / "manifest.json", cdir / "candidates" / "manifest.json"):
        p.write_text(json.dumps({"protocol": None, "sample_list": {"name": "dev_tmp"}}))
    out = tmp_path / "report.md"
    monkeypatch.setattr(sys, "argv", ["x", "--sample-list", str(sl), "--confirm-dir", str(cdir), "--results-root", str(tmp_path / "results"),
                                      "--out", str(out)])
    with pytest.raises(SystemExit, match="not evaluated, every arm needs a completed run"):
        ev.main()
    assert not out.exists() and not out.with_suffix(".json").exists()
    assert "evaluate_run(" in (BENCH / "scripts/confirm_test_v2_eval.py").read_text()

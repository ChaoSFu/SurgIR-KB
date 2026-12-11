"""SurgIR Experiment Registry: identity, dedup, conflicts, leaderboard rules, standardized import, and (when the real
artifacts are present) a full deterministic build that passes every validation check."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from surgir_bench.experiment_registry import build as B
from surgir_bench.experiment_registry.common import cand, ds, finalize_ids, kb, make_record, train, view
from surgir_bench.experiment_registry.ctx import Ctx
from surgir_bench.experiment_registry.schema import FIELD_NAMES, validate_record
from surgir_bench.experiment_registry.sources import Locator

REPO = Path(__file__).resolve().parents[2]


def _rec(arm="X1", phase="P10B1", vw="top", dsname="dev_v2", subset="all", kbv="v1_r14", space="kb94_eval", l2=0.4, mrr=0.5,
         canon="Name + Alias Global RRF (F-T02)", status="COMPLETED", role="BASELINE", **kw):
    r = make_record(ds(dsname, subset_name=subset), view(vw, ("i2i", "i2t")), kb(kbv), train("free"), cand(space),
                    canonical_method_name=canon, original_method_id=arm, phase=phase, phase_order=34, status=status,
                    experiment_role=role, l2_accuracy=l2, mrr=mrr, metric_level="RECORD", metric_type_basis="EVAL_TYPE",
                    evaluation_protocol="unified", verification_status="VERIFIED_ARTIFACT", is_oracle=role == "ORACLE",
                    record_id=None, sources=[], **kw)
    finalize_ids(r)
    return r


class _Ctx:
    discrepancies: list = []


def test_identity_separates_view_subset_kb_space_and_config():
    base = _rec()
    others = [_rec(vw="dual"), _rec(subset="GS"), _rec(kbv="g3ext"), _rec(space="dev24"), _rec(canon="SurgIR-R (R14)"),
              _rec(dsname="test_v2")]
    for o in others:
        assert o["run_identity_key"] != base["run_identity_key"]


def test_same_condition_same_metrics_is_one_duplicate_group():
    a, b = _rec(arm="B-FT02@top", phase="P10B1"), _rec(arm="B04@top", phase="P10B2")
    a["phase_order"], b["phase_order"] = 34, 35
    conflicts = B.dedup_and_conflicts([a, b], _Ctx())
    assert a["duplicate_group_id"] == b["duplicate_group_id"] is not None
    assert [a["is_primary_in_duplicate_group"], b["is_primary_in_duplicate_group"]].count(True) == 1
    assert not [c for c in conflicts if c["kind"] == "SAME_CONDITION_DIFFERENT_VALUES"]


def test_same_condition_different_values_is_a_conflict_not_an_overwrite():
    a, b = _rec(arm="X@top", phase="P10B1"), _rec(arm="Y@top", phase="P10B2", l2=0.3)
    conflicts = B.dedup_and_conflicts([a, b], _Ctx())
    kinds = [c["kind"] for c in conflicts]
    assert "SAME_CONDITION_DIFFERENT_VALUES" in kinds
    assert a["l2_accuracy"] == 0.4 and b["l2_accuracy"] == 0.3          # both values kept
    assert a["verification_status"] == b["verification_status"] == "CONFLICT"


def test_different_views_are_never_merged():
    a, b = _rec(vw="top"), _rec(vw="side")
    B.dedup_and_conflicts([a, b], _Ctx())
    assert a["duplicate_group_id"] is None and b["duplicate_group_id"] is None


def test_leaderboard_excludes_oracle_running_and_duplicates():
    o = _rec(arm="ORACLE", role="ORACLE")
    run = _rec(arm="R1", status="RUNNING", l2=None, mrr=None)
    a, b = _rec(arm="A1", phase="P10B1"), _rec(arm="A2", phase="P10B2")
    B.dedup_and_conflicts([o, run, a, b], _Ctx())
    B.set_leaderboard([o, run, a, b])
    assert o["leaderboard_eligible"] is False and run["leaderboard_eligible"] is False
    assert [a["leaderboard_eligible"], b["leaderboard_eligible"]].count(True) == 1


def test_topcam_rule_rejects_non_strict_records():
    r = _rec()
    assert not validate_record(r)
    r["is_strict_single_view"] = False
    assert any("TOPCAM_ONLY" in e for e in validate_record(r))


def test_placeholder_keeps_metrics_null():
    ctx = Ctx(Locator(REPO))
    r = ctx.placeholder("G3", "B99", ds("hospi_g3"), view("single"), status="SERVER_RESULT_NOT_SYNCED", why="test")
    from surgir_bench.experiment_registry.schema import METRIC_FIELDS
    assert all(r[f] is None for f in METRIC_FIELDS)
    assert r["leaderboard_eligible"] is False and r["verification_status"] == "NOT_AVAILABLE"
    assert set(r) == set(FIELD_NAMES)


def test_standardized_summary_import(tmp_path):
    rep = tmp_path / "SurgIR_Bench" / "reports"
    rep.mkdir(parents=True)
    doc = {"schema": "surgir-experiment-result/v1",
           "phase": {"code": "PTEST", "order": 99, "label": "test phase", "results_commit": None},
           "records": [{"original_method_id": "Z1@top", "canonical_method_name": "zz", "status": "RUNNING",
                        "dataset": "UFG-SIC", "dataset_group": "dev_v2", "input_view": "TOPCAM_ONLY", "is_strict_single_view": True,
                        "experiment_role": "MAIN_METHOD", "l2_accuracy": None}]}
    (rep / "ptest_registry_summary.json").write_text(json.dumps(doc))
    L = Locator(REPO)
    L.worktrees = {"fake": tmp_path}
    ctx = Ctx(L)
    found = B.import_standard_summaries(ctx)
    assert found == ["wt:fake:SurgIR_Bench/reports/ptest_registry_summary.json"]
    (r,) = ctx.records
    assert r["experiment_id"] == "PTEST:Z1@top" and r["status"] == "RUNNING" and r["verification_status"] == "RUNNING"
    assert r["l2_accuracy"] is None


def test_summary_copies_and_catalogued_phase(tmp_path, monkeypatch):
    """One summary per phase code (the copy on the phase's own branch wins); a catalogued phase takes the summary's facts."""
    from surgir_bench.experiment_registry.phases import PHASES
    monkeypatch.setitem(PHASES, "P10B1", dict(PHASES["P10B1"]))   # restored after the test
    label = PHASES["P10B1"]["label"]
    doc = {"schema": "surgir-experiment-result/v1",
           "phase": {"code": "P10B1", "branch": "research/own", "results_commit": "abc1234", "outcome": "final outcome", "label": ""},
           "records": [{"original_method_id": "Z9@top", "canonical_method_name": "zz9", "status": "COMPLETED",
                        "dataset": "UFG-SIC", "dataset_group": "dev_v2", "input_view": "TOPCAM_ONLY", "is_strict_single_view": True,
                        "experiment_role": "MAIN_METHOD", "l2_accuracy": 0.5}]}
    for name in ("copy", "own"):
        d = tmp_path / name / "reports"
        d.mkdir(parents=True)
        (d / "p_registry_summary.json").write_text(json.dumps(doc))
    L = Locator(REPO)
    L.worktrees = {"copy": tmp_path / "copy", "own": tmp_path / "own"}
    L.worktree_branch = {"copy": "research/other", "own": "research/own"}
    ctx = Ctx(L)
    assert B.import_standard_summaries(ctx) == ["wt:own:reports/p_registry_summary.json"]
    (r,) = ctx.records
    assert r["git_commit"] == "abc1234" and r["git_branch"] == "research/own"
    assert PHASES["P10B1"]["outcome"] == "final outcome" and PHASES["P10B1"]["label"] == label   # empty fields keep the catalogue
    assert any("identical copy" in n["note"] for n in ctx.notes)


def _real_sources_available() -> bool:
    L = Locator(REPO)
    return L.exists("main:SurgIR_Bench/reports/benchmark_phase1_results.json")


@pytest.mark.skipif(not _real_sources_available(), reason="frozen experiment artifacts are not on this machine")
def test_full_build_is_deterministic_and_valid(tmp_path):
    from surgir_bench.experiment_registry import dashboard, reports_md
    from surgir_bench.experiment_registry.validate import run_checks
    outs = []
    for name in ("a", "b"):
        out = tmp_path / name
        res = B.build(out, REPO)
        summ = B.write_outputs(res, out)
        reports_md.write_all(res, summ, out)
        dashboard.write(out)
        outs.append(out)
    for f in ("experiment_registry.json", "experiment_registry.csv", "method_registry.yaml", "source_manifest.json",
              "registry_summary.json", "topcam_only_results.md", "comparable_leaderboards.md", "index.html"):
        assert (outs[0] / f).read_bytes() == (outs[1] / f).read_bytes(), f
    # rebuilding over an existing registry with unchanged sources is a fixed point (no duplicates, nothing carried over);
    # a placeholder of the previous build that no adapter emits any more is resolved, not carried over
    prev = json.loads((outs[0] / "experiment_registry.json").read_text())
    ph = dict(next(r for r in prev["records"] if r["status"] != "COMPLETED" and not r["source_file"]))
    ph["record_id"] = "G3:B99|resolved-placeholder-test"
    prev["records"].append(ph)
    (outs[0] / "experiment_registry.json").write_text(json.dumps(prev))
    res = B.build(outs[0], REPO)
    assert not res["carried_over"] and not res["changed"]
    assert res["resolved_placeholders"] == ["G3:B99|resolved-placeholder-test"]
    ids = [r["record_id"] for r in res["records"]]
    assert len(ids) == len(set(ids))
    checks = run_checks(outs[1], REPO)
    failed = [c for c in checks if not c["ok"]]
    assert not failed, failed
    recs = json.loads((outs[1] / "experiment_registry.json").read_text())["records"]
    top = [r for r in recs if r["input_view"] == "TOPCAM_ONLY"]
    assert top and all(r["is_strict_single_view"] for r in top)
    assert all(r["candidate_generation_view"] in (None, "TopCam") for r in top)
    assert not any(r["is_oracle"] and r["leaderboard_eligible"] for r in recs)

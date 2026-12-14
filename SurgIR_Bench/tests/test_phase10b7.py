"""Phase 10B.7 (offline): unique TopCam images, Top-10 re-ranking structure, near-tie tolerance, verdict mapping with the
registered practical target, complementarity helpers, split-list registration and GT isolation of the inference side."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RUN = load("run_phase10b7")
EV = load("eval_phase10b7")


def test_unique_images_and_structure():
    top = [{"sha256": "a"}, {"sha256": "b"}, {"sha256": "a"}, {"sha256": "c"}]
    uniq, r2u = RUN.unique_images(top)
    assert [u["sha256"] for u in uniq] == ["a", "b", "c"] and r2u.tolist() == [0, 1, 0, 2]
    base = [f"t{i}" for i in range(15)]
    ok = base[:10][::-1] + base[10:]
    assert RUN.top10_structure_ok(base, ok)
    assert not RUN.top10_structure_ok(base, base[:9] + ["t10", "t9"] + base[11:])       # a tail type entered the Top-10
    assert not RUN.top10_structure_ok(base, base[:10] + base[10:][::-1])                  # tail order changed


def test_consistent_within_tolerance():
    s = {"a": 0.5, "b": 0.5 + 1e-7, "c": 0.1}
    assert RUN.consistent_within(["a", "b", "c"], s, 1e-5)                               # near-tie swap accepted
    assert not RUN.consistent_within(["c", "a", "b"], s, 1e-5)
    assert not RUN.consistent_within(["a", "b", "c"], s, 0.0)


def test_verdict_mapping_with_practical_target():
    t = 0.03
    assert EV.verdict(0.05, [0.01, 0.09], 0.01, t) == "established, practically meaningful"
    assert EV.verdict(0.02, [0.005, 0.04], 0.01, t) == "established, small effect"
    assert EV.verdict(0.05, [-0.01, 0.10], 0.20, t) == "practically meaningful trend, not established"
    assert EV.verdict(0.05, [0.01, 0.09], 0.06, t) == "practically meaningful trend, not established"     # Holm p >= 0.05
    assert EV.verdict(0.01, [-0.02, 0.04], 0.5, t) == "small positive trend, not established"
    assert EV.verdict(0.0, [-0.02, 0.02], 1.0, t) == "no improvement" and EV.verdict(-0.02, [-0.05, 0.01], 1.0, t) == "no improvement"


def test_complementarity_helpers():
    ev = {"k1": "A", "k2": "A", "k3": "B", "k4": "C"}
    assert EV.first_rank(["k3", "k2", "k1"], "A", ev) == 2 and EV.first_rank(["k3", "k4"], "A", ev) is None
    hit, n = EV.union_recall(["k3", "k4", "k1"], ["k4", "k2", "k3"], "A", ev, 2)
    assert hit and n == 3                                                                  # {k3, k4} u {k4, k2}
    assert EV.union_recall(["k3"], ["k4"], "A", ev, 1) == (False, 2)
    c = EV.concentration(["A", "A", "B", "C"])
    assert c["distinct_predicted"] == 3 and c["top5"][0] == ["A", 2] and 0 < c["normalized_entropy"] < 1
    assert EV.concentration(["A", "A"])["normalized_entropy"] == 0.0


def test_split_registration_refuses_other_lists(tmp_path):
    AU = load("phase10b7_audit")
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"name": "test_v2", "sample_ids": ["a", "b"]}))
    with pytest.raises(SystemExit):
        AU.load_split({"path": str(p), "name": "test_v2", "sha256": "0" * 64, "n": 2})       # sha256 differs
    with pytest.raises(SystemExit):
        AU.load_split({"path": str(p), "name": "dev_v2", "n": 2})                           # wrong name
    with pytest.raises(SystemExit):
        AU.load_split({"path": str(p), "name": "test_v2", "n": 3})                          # wrong size
    assert AU.load_split({"path": str(p), "name": "test_v2", "n": 2}) == ["a", "b"]


def test_frozen_config_and_gt_isolation():
    import yaml
    cfg = yaml.safe_load((BENCH / "configs/phase10b7.yaml").read_text())
    assert cfg["evaluation"]["primary"] == ["C10-vs-C07", "C11-vs-C07"] and cfg["evaluation"]["practical_target_pp"] == 3.0
    assert cfg["splits"]["test"]["sha256"].startswith("177712d3") and cfg["view"] == "topCam"
    assert cfg["methods"]["C10"]["rule"].startswith("RRF(C05, C01") and "C05 scores" in cfg["methods"]["C11"]["rule"]
    for f in ("run_phase10b7.py", "phase10b7_audit.py"):
        src = (BENCH / "scripts" / f).read_text()
        for s in ("ground_truth.jsonl", "gt_labels", "eval_type"):
            assert s not in src, (f, s)
    assert "hospi" not in (BENCH / "scripts/run_phase10b7.py").read_text().lower()

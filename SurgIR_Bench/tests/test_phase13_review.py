"""Phase 13 stage A description / knowledge review page (scripts/phase13_description_review.py): the review flags, the
cross-candidate table and the pairwise contributions; end to end on a mock run: raw responses copied verbatim, every prompt
rebuilt and matched to its cache key, no web resource, relative image links, aggregate report free of sample ids."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import phase13_description_review as R  # noqa: E402

from test_phase13 import KN, VI, VI2  # noqa: E402

CARD = {"expected": {"working_end.tip_teeth": {"present": 1.0}, "working_end.jaw_surface": {"serrated": 1.0, "smooth": 0.5}},
        "expected_type_level": {"working_end.tip_teeth": ["present"], "working_end.jaw_surface": ["serrated"]}}
TOP1 = {"expected": {}, "expected_type_level": {"working_end.tip_teeth": ["absent"], "working_end.jaw_surface": ["serrated"]}}


def test_align_flags():
    a2 = {"working_end.tip_teeth": {"q": "unknown", "r": "absent", "used": "unknown"},
          "working_end.jaw_surface": {"q": "smooth", "r": "smooth", "used": "match"},
          "working_end.fenestration": {"q": "absent", "r": "absent", "used": "different"}}
    a3 = {"working_end.tip_teeth": {"q": "present", "r": "present", "used": "match"},
          "working_end.jaw_surface": {"q": "serrated", "r": "smooth", "used": "unknown"},
          "working_end.fenestration": {"q": "absent", "r": "absent", "used": "match"}}
    al = R.align(a2, a3, CARD, TOP1, is_top1=False)
    t = al["working_end.tip_teeth"]["flags"]
    assert {"q_changed", "unknown_to_definite", "toward_knowledge", "c03_q_in_knowledge", "r_changed", "knowledge_disjoint_vs_top1"} <= set(t)
    j = al["working_end.jaw_surface"]["flags"]
    assert "definite_to_other" in j and "toward_knowledge" not in j          # smooth is a variant value: already in the knowledge
    assert "knowledge_disjoint_vs_top1" not in j                           # both document serrated
    assert al["working_end.fenestration"]["flags"] == ["different_used"]
    assert set(al) == set(R.KEYS) and al["working_end.tip_teeth"]["knowledge"]["type_level"] == ["present"]
    assert "knowledge_disjoint_vs_top1" not in R.align(a2, a3, CARD, TOP1, is_top1=True)["working_end.tip_teeth"]["flags"]


def test_cross_candidate_and_contributions():
    x = R.cross_candidate({"a": {"working_end.tip_teeth": "present"}, "b": {"working_end.tip_teeth": "absent"},
                           "c": {"working_end.tip_teeth": "unknown"}})
    tt = x["working_end.tip_teeth"]
    assert tt["contradiction"] and tt["distinct"] == ["absent", "present"] and tt["unknown"] == 1
    assert not x["handle.ratchet"]["contradiction"] and x["handle.ratchet"]["unknown"] == 3
    pc = R.pair_contrib({"k1": 1, "k2": 1, "k3": -1}, {"k1": 1, "k2": -1, "k4": 1})
    assert pc == {"d": 1.0, "attrs": {"k1": 0.0, "k2": 1.0}, "shared": 2, "discriminative": 1}


def test_review_page_end_to_end(tmp_path):
    mock = tmp_path / "mock.json"
    mock.write_text(json.dumps({"knowledge": [KN], "visual": [VI, VI2], "mode": "hash_cycle"}))
    tag = "pytest_review"
    out = ROOT / "results/phase13" / tag
    env = {**os.environ, "SURGIR_PHASE13_CACHE": str(tmp_path / "cache")}
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True, env=env)  # noqa: E731
    try:
        r = run("scripts/run_phase13_compare.py", "smoke", "--mock", str(mock), "--tag", tag)
        assert r.returncode == 0, r.stdout + r.stderr
        r = run("scripts/run_phase13_compare.py", "run", "--mock", str(mock), "--tag", tag, "--stage", "A", "--modes", "C02,C03", "--limit", "60")
        assert r.returncode == 0, r.stdout + r.stderr
        r = run("scripts/phase13_score.py", "--results", str(out))
        assert r.returncode == 0, r.stdout + r.stderr
        html, pub, loc = tmp_path / "page" / "review.html", tmp_path / "pub" / "review.json", tmp_path / "local.md"
        r = run("scripts/phase13_description_review.py", "--results", str(out), "--out", str(html), "--out-public", str(pub), "--out-local", str(loc))
        assert r.returncode == 0, r.stdout + r.stderr
        page = html.read_text(encoding="utf-8")
        m = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
        data = json.loads(m.group(1))
        assert "__DATA__" not in page and "__DATA_SHA256__" not in page
        assert not re.search(r"(src|href)=[\"']https?://", page) and "fetch(" not in page   # nothing is loaded from the web
        rows = {(x["mode"], x["top"], x["candidate"]): x for x in map(json.loads, open(out / "compare.jsonl")) if not x.get("control")}
        man = json.loads((ROOT / "retrieval/phase13/manifest.json").read_text())
        n = 0
        for S in data["samples"]:
            top = man["records"][S["id"]]["top"]
            assert not S["top"]["src"].startswith(("/", "file:")) and (html.parent / S["top"]["src"].replace("%20", " ")).exists()
            for C in S["cands"]:
                for mode, x in C["modes"].items():
                    row = rows[(mode, top, C["id"])]
                    assert x["raw"] == row["raw_response"] and x["key"] == row["key"]           # verbatim, not regenerated
                    assert x["prompt_verified"] and x["parse_verified"] and x["prompt"] in data["prompts"]
                    n += 1
        assert n == data["checks"]["calls"] == data["checks"]["prompt_verified"] > 0
        assert data["checks"]["scoring_reproduced"] == data["checks"]["scoring_checked"]
        agg = json.loads(pub.read_text())
        txt = pub.read_text() + pub.with_suffix(".md").read_text()
        assert not any(S["id"] in txt for S in data["samples"])                                  # aggregate only
        assert agg["checks"]["calls"] == n and set(agg["cross_candidate_consistency"]) == {"C02", "C03"}
        assert loc.read_text().startswith("# Phase 13 Stage A V01")
    finally:
        shutil.rmtree(out, ignore_errors=True)

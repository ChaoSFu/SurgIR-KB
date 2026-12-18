"""Phase 12 (V2K): vocabulary, knowledge index, description parse / merge, matching, re-ranking, pipeline, and a mock end to end."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surgir_bench.v2k import describe as D  # noqa: E402
from surgir_bench.v2k import knowledge_index as KI  # noqa: E402
from surgir_bench.v2k import match as MT  # noqa: E402
from surgir_bench.v2k import pipeline as PL  # noqa: E402
from surgir_bench.v2k import rerank as RR  # noqa: E402
from surgir_bench.v2k import vocab as V  # noqa: E402


def test_norm_kb3_rules_and_polarity():
    assert V.norm_kb3("working_end_curvature", "slightly curved jaws", "present") == ("working_end", "curvature", "curved")
    assert V.norm_kb3("working_end_curvature", "right-angled", "present")[2] == "angled"
    assert V.norm_kb3("tooth_presence", "teeth", "absent") == ("working_end", "tip_teeth", "absent")
    assert V.norm_kb3("locking_mechanism", "ratchet", "absent")[2] == "absent"
    assert V.norm_kb3("clinical_function", "clamping", "present") is None
    assert V.norm_kb3("overall_morphology", "long and slender", "present") == ("overall", None, None)


def test_kb1_levels_and_maps():
    rows = [{"type_id": "type:x", "attribute": "curvature", "values": ["curved"], "scope": "TYPE_STATEMENT", "fact_ids": ["f1"]},
            {"type_id": "type:x", "attribute": "toothed", "values": ["true"], "scope": "VARIANT", "fact_ids": ["f2"]},
            {"type_id": "type:x", "attribute": "overall_length", "values": ["140.0"], "scope": "PRODUCT_CONSENSUS", "fact_ids": []},
            {"type_id": "type:x", "attribute": "tungsten_carbide_inserts", "values": ["true"], "scope": "MANUFACTURER", "fact_ids": []}]
    f = {(x["attribute"], x["level"]): x for x in KI.from_kb1(rows)}
    assert f[("curvature", "type")]["value"] == "curved" and f[("curvature", "type")]["vocab"]
    assert f[("tip_teeth", "variant")]["value"] == "present" and f[("tip_teeth", "variant")]["text"].endswith("(some variants)")
    assert ("overall_length", "non_visual") in f and ("tungsten_carbide_inserts", "manufacturer") in f


def _index():
    facts = KI.dedupe(KI.from_kb1([{"type_id": "type:a", "attribute": "curvature", "values": ["curved"], "scope": "TYPE_STATEMENT", "fact_ids": []},
                                   {"type_id": "type:a", "attribute": "handle_design", "values": ["ring_handle"], "scope": "PRODUCT_CONSENSUS", "fact_ids": []},
                                   {"type_id": "type:b", "attribute": "curvature", "values": ["straight"], "scope": "TYPE_STATEMENT", "fact_ids": []},
                                   {"type_id": "type:b", "attribute": "handle_design", "values": ["ring_handle"], "scope": "PRODUCT_CONSENSUS", "fact_ids": []},
                                   {"type_id": "type:b", "attribute": "jaw_surface", "values": ["smooth"], "scope": "MANUFACTURER", "fact_ids": []}]))
    return {"types": {t: {"type_id": t, "name": t.split(":")[1].upper(), "aliases": [], "family": "Clamps", "functions": ["clamping"],
                          "facts": [f for f in facts if f["type_id"] == t]} for t in ("type:a", "type:b")}}


def test_texts_and_structured():
    idx = _index()
    ka, kb = KI.eval_knowledge(idx, "type:a", ["type:a"]), KI.eval_knowledge(idx, "type:b", ["type:b"])
    ta = KI.texts(ka)
    assert ta["K00"] == "a" and "A" not in ta["K02"] and "a clamps" in ta["K01"]
    assert "working end curvature: curved" in ta["K02"] and set(ta["K03"]) == {"working_end", "handle"}
    assert "smooth" not in KI.texts(kb)["K02"]                    # manufacturer-specific: indexed, never matched
    assert KI.structured(ka)[("working_end", "curvature")] == {"curved": 1.0}


TOP = json.dumps({"overall": {"description": "Long instrument.", "attributes": {"jaw_state": "open", "symmetry": "symmetric", "overall_curvature": "straight"}},
                  "working_end": {"description": "Curved jaws.", "attributes": {"type": "jaws", "curvature": "curved", "jaw_surface": "serrated",
                                                                               "serration_extent": "unknown", "tip_teeth": "maybe", "fenestration": "absent", "tip_shape": "blunt"}},
                  "joint": {"description": "", "attributes": {"present": "present", "type": "unknown"}},
                  "shank": {"description": "", "attributes": {"relative_length": "long", "curvature": "straight", "thickness": "slender"}},
                  "handle": {"description": "Rings.", "attributes": {"ring_handle": "yes", "ratchet": "present", "spring": "n/a"}},
                  "unknown_reasons": {"working_end.serration_extent": "resolution_insufficient", "x": "whatever"}})
CLOSE = json.dumps({"working_end": {"description": "Close-up.", "attributes": {"type": "jaws", "curvature": "straight", "jaw_surface": "serrated",
                                                                              "serration_extent": "full_length", "tip_teeth": "absent", "fenestration": "unknown", "tip_shape": "blunt"}}})


def test_prompt_is_name_blind():
    for call in ("top", "crop", "side"):
        p = D.prompt(call)
        assert "Do not name the instrument" in p and "candidate" not in p.lower() and "kelly" not in p.lower()
    assert "joint" not in D.prompt("side").split("Allowed values:")[1]


def test_parse_normalises_and_flags_invalid():
    p = D.parse("top", TOP)
    w = p["parts"]["working_end"]["attributes"]
    assert p["ok"] and w["tip_teeth"] == "unknown" and "working_end.tip_teeth=maybe" in p["invalid"]
    assert p["parts"]["handle"]["attributes"] == {"ring_handle": "present", "ratchet": "present", "spring": "not_applicable"}
    assert p["unknown_reasons"]["x"] == "other"
    assert not D.parse("top", "no json here")["ok"]


def test_merge_conflict_and_sources():
    calls = {"top": D.parse("top", TOP), "crop": D.parse("crop", CLOSE)}
    m = D.merge("V02", calls)
    we = m["working_end"]["attributes"]
    assert we["curvature"]["conflict"] == {"top": "curved", "crop": "straight"} and we["curvature"]["value"] == "unknown"
    assert we["serration_extent"] == {"value": "full_length", "source": "crop", "conflict": None}
    assert we["fenestration"]["value"] == "absent" and we["fenestration"]["source"] == "top"
    obs = D.observed(m)
    assert ("working_end", "curvature") not in obs and obs[("working_end", "tip_teeth")] == "absent"
    assert D.merge("V01", calls)["working_end"]["attributes"]["curvature"]["value"] == "curved"
    assert "working end serration extent: full length" in D.query_texts(m)["parts"]["working_end"]


ENC = MT.TextEncoder("mock", {}, None)


def test_s02_comparable_parts_and_median_fill():
    q = {"working_end": "working end curvature: curved", "handle": "handle ring handle: yes"}
    cands = [{"working_end": "working end curvature: curved"}, {"working_end": "working end curvature: straight"}, {}]
    r = MT.s02(ENC, q, cands)
    assert r["comparable_parts"] == ["working_end"] and r["signal"]
    assert r["raw"][2] is None and r["scores"][2] == pytest.approx(sorted(r["raw"][:2])[0] + (r["raw"][0] - r["raw"][1]) / 2 if r["raw"][0] > r["raw"][1] else r["scores"][2])
    assert r["scores"][0] > r["scores"][1]
    assert not MT.s02(ENC, q, [{"working_end": "x"}, {}, {}])["signal"]


def test_s03_support_only_and_discriminability():
    st = [{("working_end", "curvature"): {"curved": 1.0}}, {("working_end", "curvature"): {"straight": 1.0}},
          {("working_end", "curvature"): {"curved": 0.5}}, {}]
    r = MT.s03({("working_end", "curvature"): "curved"}, st)
    assert r["evidence"][0]["discriminability"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["scores"] == pytest.approx([2 / 3, 0.0, 1 / 3, 0.0]) and min(r["scores"]) >= 0
    same = MT.s03({("working_end", "curvature"): "curved"}, [{("working_end", "curvature"): {"curved": 1.0}}] * 3)
    assert not same["signal"] and same["scores"] == [0.0, 0.0, 0.0]


def test_rerank_rules():
    c = ["a", "b", "c", "d"]
    assert RR.semantic_order(c, [0.1, None, 0.9, 0.1]) == ["c", "a", "d", "b"]
    assert RR.semantic_order(c, [None] * 4) == c
    assert RR.rrf(c, ["d", "c", "b", "a"]) == ["a", "d", "b", "c"]            # 1/61 + 1/64 > 1/62 + 1/63; ties keep the first-stage order
    o, info = RR.selective(c, [0.0, 0.0, 1.0, 0.2], ["c", "d", "a", "b"], tau=0.5, margin=0.25)
    assert info["applied"] and o[0] in ("a", "c")
    o2, info2 = RR.selective(c, [0.4, 0.0, 0.3, 0.0], ["a", "c", "b", "d"], tau=0.5, margin=0.25)
    assert not info2["applied"] and o2 == c
    assert RR.full(["b", "a"], ["a", "b", "x", "y"], 2) == ["b", "a", "x", "y"]


def test_pipeline_keeps_candidate_set():
    idx = _index()
    kn = {e: KI.eval_knowledge(idx, e, [e]) for e in ("type:a", "type:b")}
    m = D.merge("V01", {"top": D.parse("top", TOP)})
    r = PL.record(["type:b", "type:a"], kn, m, ENC, {"rrf_k": 60, "selective": {"tau": 0.5, "margin": 0.25}})
    assert r["orders"]["M00"] == ["type:b", "type:a"]
    assert all(sorted(o) == ["type:a", "type:b"] for o in r["orders"].values())
    assert r["orders"]["M05"][0] == "type:a"                                  # observed curved = type:a's documented value
    assert r["trace"]["s03_evidence"][0]["attribute"] == "working_end.curvature"


LOCAL = [ROOT / "retrieval/phase12v2k/inference_manifest.json", ROOT / "retrieval/phase12v2k/candidates.json", ROOT / "retrieval/phase12v2k/knowledge_index.json"]


@pytest.mark.skipif(not all(p.exists() for p in LOCAL), reason="local manifest / index not built (scripts/phase12v2k_prepare.py all)")
def test_mock_end_to_end(tmp_path):
    mock = tmp_path / "mock.json"
    mock.write_text(json.dumps({"top": TOP, "working_end": CLOSE}))
    tag = "pytest_mock"
    out = ROOT / "results/phase12v2k" / tag
    py = sys.executable
    try:
        for cmd in (["smoke"], ["run", "--stage", "B", "--limit", "12"]):
            r = subprocess.run([py, "scripts/run_phase12v2k_describe.py", *cmd, "--mock", str(mock), "--tag", tag], cwd=ROOT, capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-1500:]
        rows = [json.loads(l) for l in open(out / "descriptions.jsonl")]
        assert rows and all(x["parsed"]["ok"] for x in rows)
        assert all(p not in json.dumps([x.get("input") for x in rows]) for p in ("CLAMP", "topCam/", ".png"))   # no path reaches the rows' inputs
        r = subprocess.run([py, "scripts/phase12v2k_match.py", "--results", str(out), "--encoders", "mock", "--modes", "V01,V02", "--mock-encoder"],
                           cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        tr = [json.loads(l) for l in open(out / "match/mock/V01/traces.jsonl")]
        assert tr and all(sorted(t["orders"]["M09"]) == sorted(t["candidates"]) for t in tr)
    finally:
        shutil.rmtree(out, ignore_errors=True)

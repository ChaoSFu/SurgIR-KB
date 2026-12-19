"""Phase 13 (CCEM): reference selection, anonymous cards, prompts and parser, relation rules, consistency, pairwise scoring,
selective re-ranking with fallback, and a mock end to end (prepare -> run -> score -> evaluate -> case page)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surgir_bench.ccem import cards as K  # noqa: E402
from surgir_bench.ccem import evidence as E  # noqa: E402
from surgir_bench.ccem import prompts as P  # noqa: E402

CFG = {"consistency": {"min_definitive": 2, "modal_share": 0.8},
       "s02_pair_weights": {"documented_disjoint": 2.0, "documented_overlapping": 0.5, "otherwise": 1.0}, "selective": {"margin": 2.0}}


def test_select_reference_max_over_angles_and_ties():
    R = np.zeros((3 * 4, 2), dtype=np.float32)
    R[0 * 4 + 1] = [0.5, 0]          # ref 0, angle 1
    R[2 * 4 + 3] = [0.9, 0]          # ref 2, angle 3 (best)
    q = np.array([1, 0], dtype=np.float32)
    s = K.select_reference(q, R, [0, 2], 4)
    assert s["ref_index"] == 2 and s["best_angle_index"] == 3
    R2 = np.zeros((2 * 4, 2), dtype=np.float32)
    assert K.select_reference(q, R2, [1, 0], 4)["ref_index"] == 0     # tie -> lower index


def _k(facts):
    return {"facts": [{"type_id": "type:x", "part": p, "attribute": a, "kb_attribute": a, "value": v, "vocab": voc, "level": lvl, "source": "kb1",
                       "ids": ["f1"], "visual": True, "text": t, "note": None} for p, a, v, voc, lvl, t in facts]}


def test_card_hides_names_and_products_and_marks_disagreement():
    k = _k([("working_end", "tip_teeth", "present", True, "type", "working end tip teeth: yes"),
            ("working_end", "tip_teeth", "absent", True, "type", "working end tip teeth: no"),
            ("working_end", "teeth_pattern", "like a kelly clamp", False, "variant", "working end teeth pattern: like a Kelly clamp (some variants)"),
            ("working_end", "jaw_surface", "smooth", True, "product", "working end jaw surface: smooth"),
            ("working_end", "geometry", "x", False, "type", "working end working end geometry: x")])
    cd = K.card(k, ["Kelly", "Kelly Hemostatic Forceps"])
    txt = K.card_text(cd)
    assert "kelly" not in txt.lower() and "[instrument]" in txt
    assert "smooth" not in txt                                         # product-level facts are never shown
    assert "working end geometry: x" in txt and "working end working end" not in txt
    assert "sources disagree" in txt and cd["expected"]["working_end.tip_teeth"] == {"present": 1.0, "absent": 1.0}
    assert cd["n_hidden_product_or_nonvisual"] == 1 and len(cd["sha256"]) == 64


def test_layout_is_name_blind_and_orders_images():
    lay = P.layout("C03", ["top", "side"], "- working end tip teeth: yes [typical]")
    assert [v for k, v in lay if k == "image"] == ["top", "side", "reference"]
    t = P.prompt_text(lay)
    assert "Do not name any instrument" in t and "<image:reference>" in t and "CANDIDATE KNOWLEDGE" in t and '"v": "top|side"' in t
    assert "REFERENCE" not in P.prompt_text(P.layout("C01", ["top"], "x")).split("Rules:")[0]
    assert "CANDIDATE KNOWLEDGE" not in P.prompt_text(P.layout("C02", ["top"], None))
    assert P.prompt_text(P.layout("C02", ["top"], None)) != P.prompt_text(P.layout("C03", ["top"], "x"))   # C02 / C03 never share a cache key


def test_parse_normalises_and_fills_missing():
    raw = json.dumps({"working_end.tip_teeth": {"q": "yes", "r": "Present", "rel": "Same", "cmp": "comparable"},
                      "working_end.curvature": {"q": "wavy", "r": "curved", "rel": "different", "cmp": "occluded"}})
    p = P.parse("C02", "```json\n" + raw + "\n```", ["top"])
    by = {f"{c['part']}.{c['attribute']}": c for c in p["comparisons"]}
    assert p["ok"] and len(p["comparisons"]) == len(P.KEYS)
    assert by["working_end.tip_teeth"]["query_observation"] == "present" and by["working_end.tip_teeth"]["relation_model"] == "match"
    assert by["working_end.curvature"]["query_observation"] == "unknown" and "working_end.curvature.q=wavy" in p["invalid"]
    assert by["handle.ratchet"]["relation_model"] == "unknown" and not by["handle.ratchet"]["present_in_response"]
    assert not P.parse("C02", "no json", ["top"])["ok"]


def _comp(a, q, r=None, rel="unknown", cmp_="comparable"):
    p, at = a.split(".")
    return {"part": p, "attribute": at, "query_observation": q, "reference_observation": r, "relation_model": rel, "comparability": cmp_}


CARD = {"expected": {"working_end.tip_teeth": {"present": 1.0}, "working_end.curvature": {"curved": 0.5}},
        "expected_type_level": {"working_end.tip_teeth": ["present"]}, "n_facts": 2}


def test_relation_rules():
    assert E.relation_used("C02", _comp("working_end.tip_teeth", "present", "present", "match"), CARD) == ("match", None)
    assert E.relation_used("C02", _comp("working_end.tip_teeth", "present", "absent", "match"), CARD) == ("unknown", "inconsistent")
    assert E.relation_used("C02", _comp("working_end.tip_teeth", "present", "absent", "different", "view_differs"), CARD) == ("unknown", "inconsistent")
    assert E.relation_used("C03", _comp("working_end.tip_teeth", "present", "absent", "different"), CARD) == ("different", None)
    assert E.relation_used("C01", _comp("working_end.tip_teeth", "present"), CARD) == ("match", None)
    assert E.relation_used("C01", _comp("working_end.tip_teeth", "absent"), CARD) == ("different", None)
    assert E.relation_used("C01", _comp("working_end.curvature", "straight"), CARD) == ("unknown", "variant_only_knowledge")
    assert E.relation_used("C01", _comp("working_end.tip_teeth", "unknown"), CARD) == ("unknown", None)


def test_consistency_voids_conflicts_and_outliers():
    qv = {f"c{i}": {"a": v} for i, v in enumerate(["present"] * 8 + ["absent", "unknown"])}
    st = E.consistency(qv, 2, 0.8)["a"]
    assert st["status"] == "reliable" and st["modal"] == "present" and st["n_def"] == 9
    qv2 = {f"c{i}": {"a": v} for i, v in enumerate(["present"] * 5 + ["absent"] * 5)}
    assert E.consistency(qv2, 2, 0.8)["a"]["status"] == "unreliable"
    cands = ["c0", "c1"]
    cards = {c: CARD for c in cands}
    parsed = {"c0": {"comparisons": [_comp("working_end.tip_teeth", "present", "present", "match")]},
              "c1": {"comparisons": [_comp("working_end.tip_teeth", "absent", "absent", "match")]}}
    ev = E.evidence("C02", cands, parsed, cards, CFG)
    assert ev["v"] == {"c0": {}, "c1": {}} and ev["relations"]["c0"]["working_end.tip_teeth"] == ("unknown", "query_conflict")


def test_pairwise_copeland_and_common_attributes_cancel():
    cards = {c: {"expected_type_level": {}} for c in "abc"}
    v = {"a": {"x": 1, "y": 1}, "b": {"x": 1, "y": -1}, "c": {"x": 1}}
    d = E.pairwise(list("abc"), v, "S01", cards, CFG["s02_pair_weights"])
    assert d[("a", "b")] == 1.0 and d[("a", "c")] == 0.0 and d[("b", "a")] == -1.0
    assert E.copeland(list("abc"), d) == {"a": 1, "b": -1, "c": 0}
    cards2 = {"a": {"expected_type_level": {"y": ["present"]}}, "b": {"expected_type_level": {"y": ["absent"]}}, "c": {"expected_type_level": {}}}
    d2 = E.pairwise(list("abc"), v, "S02", cards2, CFG["s02_pair_weights"])
    assert d2[("a", "b")] == 2.0                                      # disjoint type-level knowledge doubles the weight


def test_rerank_selective_and_fallbacks():
    cards = {c: {"expected_type_level": {}} for c in "abc"}
    r = E.rerank(list("abc"), {}, "S01", cards, CFG)
    assert r["R02"] == list("abc") and r["fallback"] == "no_comparable_attributes" and r["R01"] == list("abc")
    r = E.rerank(list("abc"), {"a": {"x": 1}, "b": {"x": 1}, "c": {"x": 1}}, "S01", cards, CFG)
    assert r["fallback"] == "only_common_attributes"
    small = {"a": {"x": -1}, "b": {"x": 1}, "c": {}}
    r = E.rerank(list("abc"), small, "S01", cards, CFG)
    assert r["R01"][0] == "b" and r["R02"] == list("abc") and r["fallback"] == "below_margin"   # d = 1 < margin 2
    big = {"a": {"x": -1, "y": -1}, "b": {"x": 1, "y": 1}, "c": {}}
    r = E.rerank(list("abc"), big, "S01", cards, CFG)
    assert r["R02"] == ["b", "a", "c"] and r["fallback"] is None and r["d_challenger_top1"] == 2.0


LOCAL = [ROOT / "retrieval/phase13/manifest.json"]
KN = json.dumps({k: {"q": "present" if "teeth" in k else "unknown", "rel": "unknown", "cmp": "comparable"} for k in P.KEYS})
VI = json.dumps({k: {"q": "present", "r": "present", "rel": "match", "cmp": "comparable"} if "teeth" in k else {"q": "curved", "r": "straight", "rel": "different", "cmp": "comparable"}
                 if k == "working_end.curvature" else {"q": "unknown", "r": "unknown", "rel": "unknown", "cmp": "not_visible"} for k in P.KEYS})
VI2 = json.dumps({k: {"q": "present", "r": "absent", "rel": "different", "cmp": "comparable"} if "teeth" in k else {"q": "unknown", "r": "unknown", "rel": "unknown", "cmp": "not_visible"} for k in P.KEYS})


@pytest.mark.skipif(not all(p.exists() for p in LOCAL), reason="local manifest not built (scripts/phase13_prepare.py)")
def test_mock_end_to_end(tmp_path):
    mock = tmp_path / "mock.json"
    mock.write_text(json.dumps({"knowledge": [KN], "visual": [VI, VI2], "mode": "hash_cycle"}))
    tag = "pytest_mock"
    out = ROOT / "results/phase13" / tag
    py = sys.executable
    run = lambda *a: subprocess.run([py, *a], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    try:
        r = run("scripts/run_phase13_compare.py", "smoke", "--mock", str(mock), "--tag", tag)
        assert r.returncode == 0, r.stdout + r.stderr
        sm = json.loads((out / "smoke.json").read_text())
        assert [x["layout"] for x in sm["rows"]] == ["1 image", "2 images", "2 images", "3 images"] and sm["three_image_ok"]
        r = run("scripts/run_phase13_compare.py", "run", "--mock", str(mock), "--tag", tag, "--stage", "A", "--limit", "60")
        assert r.returncode == 0, r.stdout + r.stderr
        r = run("scripts/run_phase13_compare.py", "run", "--mock", str(mock), "--tag", tag, "--stage", "A", "--modes", "", "--controls", "--limit", "20")
        assert r.returncode == 0, r.stdout + r.stderr
        rows = [json.loads(x) for x in open(out / "compare.jsonl")]
        assert len({x["key"] for x in rows if x["mode"] == "C02" and not x["control"]} & {x["key"] for x in rows if x["mode"] == "C03" and not x["control"]}) == 0
        assert any(x["control"] for x in rows) and all(x["parsed"]["ok"] for x in rows)
        r = run("scripts/run_phase13_compare.py", "run", "--mock", str(mock), "--tag", tag, "--stage", "A", "--limit", "60")
        assert "hit=" in r.stdout or r.returncode == 0                  # resume: nothing re-run
        assert len([json.loads(x) for x in open(out / "compare.jsonl")]) == len(rows)
        r = run("scripts/phase13_score.py", "--results", str(out))
        assert r.returncode == 0, r.stdout + r.stderr
        tr = [json.loads(x) for x in open(out / "score/V01/traces.jsonl")]
        assert tr and all(sorted(t["orders"]["M07"]) == sorted(t["candidates"]) for t in tr)
        assert any(t["modes"]["C02"]["complete"] for t in tr)
        r = run("scripts/eval_phase13.py", "--results", str(out), "--out-public", str(tmp_path / "res.json"), "--out-local", str(tmp_path / "local.json"))
        assert r.returncode == 0, r.stdout + r.stderr
        res = json.loads((tmp_path / "res.json").read_text())
        assert "A" in res["views"]["V01"]["recognition"] and "C02" in res["views"]["V01"]["mechanism"] and res["controls"]
        r = run("scripts/phase13_cases_html.py", "--results", str(out), "--out", str(tmp_path / "cases.html"))
        assert r.returncode == 0, r.stdout + r.stderr
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(ROOT / "retrieval/phase13/cache/mock", ignore_errors=True)


def test_eval_comparison_counts_belong_to_named_methods():
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_phase13 as EP
    c = {"evaluation": {"primary_comparisons": [["M03", "M04"]], "secondary_comparisons": [["M00", "M05"]]}}
    cor = {"M00": {"a": True, "b": False, "c": False}, "M03": {"a": True, "b": False, "c": False},
           "M04": {"a": True, "b": True, "c": True}, "M05": {"a": False, "b": True, "c": False}}
    comps = EP.comparisons(c, cor)
    x = comps["M04 vs M03 (primary)"]
    assert (x["a"], x["b"], x["a_only_correct"], x["b_only_correct"]) == ("M04", "M03", 2, 0)
    y = comps["M05 vs M00 (secondary)"]
    assert (y["a"], y["b"], y["a_only_correct"], y["b_only_correct"]) == ("M05", "M00", 1, 1)
    md = EP.md({"label": "t", "views": {"V01": {"recognition": {"A": {"methods": {}, "subsets": {}, "comparisons": comps}}, "mechanism": {}}}})
    assert "| M04 vs M03 (primary) | 3 | 2 (M04) | 0 (M03) |" in md

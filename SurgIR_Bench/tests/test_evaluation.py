"""Response parsing, answer normalisation, L3 attributes, scoring and metrics."""
from __future__ import annotations

from pathlib import Path

import pytest

from surgir_bench.evaluation.metrics import macro_f1
from surgir_bench.evaluation.normalization import (compare_l3, is_unknown, l1_family, l2_canonical, l2_match, l2_to_vocab,
                                                   load_aliases, parse_l3)
from surgir_bench.evaluation.scoring import class_signature, score_sample
from surgir_bench.methods.parsing import parse_response

BENCH = Path(__file__).resolve().parents[1]
AL = load_aliases(BENCH / "configs/answer_aliases.json")


# ------------------------------------------------------------------ parsing
@pytest.mark.parametrize("text,status,compliant", [
    ('{"L1": "Scissors", "L2": "Metzenbaum Scissors", "L3": "Curved"}', "ok", True),
    ('```json\n{"L1": "Scissors", "L2": "Metz", "L3": "Curved"}\n```', "ok", True),
    ('Sure! {"L1": "Scissors", "L2": "Metz", "L3": "Curved"} hope it helps', "ok", False),
    ('<think>looks curved</think>\n{"L1": "Scissors", "L2": "Metz", "L3": "Curved"}', "ok", True),
    ('{"L1": "Scissors", "L2": "Metz"}', "partial", True),
    ("Metzenbaum scissors, curved", "failed", False),
    ('{"L1": "Scissors", "L2": "Metz", "L3": "Curved",}', "failed", False),
    (None, "failed", False),
])
def test_parse_response(text, status, compliant):
    r = parse_response(text)
    assert r["status"] == status and r["format_compliant"] == compliant


def test_parse_keys_with_descriptions():
    r = parse_response('{"L1 (Instrument Family)": "Forceps", "l2": "Adson", "L3": ["Toothed", "4.75 inch"]}')
    assert r["prediction"] == {"L1": "Forceps", "L2": "Adson", "L3": "Toothed, 4.75 inch"}


# ------------------------------------------------------------------ L1 / L2 synonyms
def test_l1_families():
    assert l1_family("Scissors", AL) == "Scissors"
    assert l1_family("surgical scissor", AL) == "Scissors"
    assert l1_family("Needle Driver", AL) == "Needle Holders"
    assert l1_family("Tissue Forceps", AL) == "Forceps"
    assert l1_family("Hemostatic forceps", AL) == "Clamps"           # approved alias (UFG-SIC hemostats are Clamps)
    assert l1_family("Towel clamp", AL) == "Clamps"
    assert l1_family("Self-retaining retractor", AL) == "Retractors"
    assert l1_family("Knife handle", AL) == "Scalpel Handles"
    assert l1_family("Ophthalmic instrument", AL) is None
    assert l1_family("Unknown", AL) is None


@pytest.mark.parametrize("pred,gt", [
    ("Metz scissors", "Metzenbaum Scissors"), ("Metzenbaum scissors", "Metzenbaum Scissors"),
    ("Metzenbaum Scissors", "Metzenbaum Scissors"), ("Curved Metzenbaum Dissecting Scissors", "Metzenbaum Scissors"),
    ("Mayo-Hegar needle driver", "Mayo-Hegar Needle Holder"), ("Mayo Hegar Needle Holder", "Mayo-Hegar Needle Holder"),
    ("Kelly hemostat", "Kelly Clamp"), ("Kelly Hemostatic Forceps", "Kelly Clamp"), ("Kelly artery forceps", "Kelly Clamp"),
    ("Bipolar McPherson Forceps", "McPherson Bipolar Forceps"), ("Castroviejo suture forceps 0.12 mm", "Castroviejo Suturing Forceps"),
    ("Weitlaner self-retaining retractor", "Weitlaner Retractor"), ("Barraquer lid speculum", "Barraquer Eye Speculum"),
    ("O'Connor Scleral Marker", "O'Connor Scleral Marker"), ("Westcott tenotomy scissors", "Westcott Tenotomy Scissors"),
    ("Halsted mosquito forceps", "Mosquito Clamp"), ("Bard-Parker handle #3", "Scalpel Handle"),
])
def test_l2_verified_synonyms(pred, gt):
    assert l2_match(pred, l1_family("x", AL), gt, AL)


def test_l2_head_completion_from_predicted_l1():
    assert l2_match("Metzenbaum", "Scissors", "Metzenbaum Scissors", AL)
    assert not l2_match("Metzenbaum", None, "Metzenbaum Scissors", AL)


@pytest.mark.parametrize("pred,gt", [
    ("Mayo scissors", "Metzenbaum Scissors"), ("Westcott scissors", "Westcott Tenotomy Scissors"),
    ("Westcott scissors", "Westcott Stitch Scissors"), ("Metzenbaum forceps", "Metzenbaum Scissors"),
    ("Crile clamp", "Kelly Clamp"), ("Tonsil clamp", "Adson Tonsil Clamp"), ("Adson forceps", "Adson Tonsil Clamp"),
    ("McPherson forceps", "McPherson Tying Forceps"), ("Metzenbaum Scisors", "Metzenbaum Scissors"),
    ("Forceps", "DeBakey Forceps"), ("Hemostatic forceps", "Kelly Clamp"),
])
def test_l2_no_fuzzy_or_wrong_merges(pred, gt):
    assert not l2_match(pred, None, gt, AL)


def test_alias_canonical_forms_unique_across_gt_types():
    seen = {}
    for name, forms in AL.l2_types.items():
        for f in forms:
            assert seen.setdefault(f, name) == name, f"{f} maps to {seen[f]} and {name}"
    assert l2_to_vocab("Westcott scissors", "Scissors", AL) is None


def test_unknown_values():
    for v in ("Unknown", "unknown", "N/A", "Not determinable", "Unknown (possibly curved)", ""):
        assert is_unknown(v)
    assert not is_unknown(None) and not is_unknown("Curved")
    assert l2_canonical("Unknown", AL) is None


# ------------------------------------------------------------------ L3 attributes and units
GT7 = parse_l3("Curved, 7 inch")


@pytest.mark.parametrize("pred", ["7-inch curved", "Curved, 7 inches", 'curved 7"', "curved, 177.8 mm", "curved 18 cm",
                                  "Curved; 7 in", "curved (7 inch / 18 cm)"])
def test_l3_units_and_order(pred):
    assert compare_l3(GT7, parse_l3(pred), AL.l3_policy)["strict"], pred


@pytest.mark.parametrize("pred", ["curved 19 cm", "curved 7.5 inch", "straight 7 inch", "curved and straight, 7 inch",
                                  "curved, 9 1/4 inch"])
def test_l3_wrong_values(pred):
    assert not compare_l3(GT7, parse_l3(pred), AL.l3_policy)["strict"], pred


def test_l3_partial_specification():
    r = compare_l3(GT7, parse_l3("Curved"), AL.l3_policy)
    assert r["per_attribute"] == {"curvature": "correct", "length_mm": "missing"} and not r["strict"]


def test_l3_fractions_and_other_attributes():
    assert parse_l3("5 1/4 inch")["attributes"]["length_mm"] == pytest.approx(133.35)
    assert parse_l3("5¼\"")["attributes"]["length_mm"] == pytest.approx(133.35)
    assert parse_l3("5-1/2 in")["attributes"]["length_mm"] == pytest.approx(139.7)
    a = parse_l3("Non-locking, extra-delicate, straight")["attributes"]
    assert a == {"locking": "non_locking", "delicacy": "extra_delicate", "curvature": "straight"}
    assert parse_l3("1x2 teeth")["attributes"]["tooth_pattern"] == "toothed"
    assert parse_l3("four-pronged blunt rake")["attributes"]["prong_count"] == 4
    assert parse_l3("25G, 5mm tip")["attributes"] == {"gauge": 25, "tip_size_mm": 5.0}
    assert parse_l3(".12mm")["attributes"]["tip_size_mm"] == pytest.approx(0.12)
    assert parse_l3("45° angled")["attributes"] == {"angle_deg": 45.0, "curvature": "angled"}


def test_l3_unknown_and_null():
    assert parse_l3("Unknown")["unknown"]
    assert parse_l3(None)["empty"]
    assert not compare_l3(GT7, parse_l3("Unknown"), AL.l3_policy)["strict"]


def test_every_gt_variant_string_parses_completely():
    ann = BENCH / "annotations/UFG_SIC_hierarchical_answers.json"
    if not ann.exists():
        pytest.skip("answer mapping not present on this machine (kept out of Git)")
    import json
    for c in json.loads(ann.read_text())["classes"]:
        l3 = c["answer"]["L3"]
        if l3:
            p = parse_l3(l3)
            assert p["attributes"] and not p["unparsed"], (l3, p)
            assert compare_l3(p, parse_l3(l3), AL.l3_policy)["strict"]
        assert l1_family(c["answer"]["L1"], AL) == c["answer"]["L1"]
        assert l2_match(c["answer"]["L2"], c["answer"]["L1"], c["answer"]["L2"], AL)


# ------------------------------------------------------------------ scoring / metrics
def _gt(**kw):
    g = {"sample_id": "s1", "tray": "minor", "class_id": "ufg_074", "original_label": "SCISSORS METZ CURVED 7", "L1": "Scissors",
         "L2": "Metzenbaum Scissors", "L3": "Curved, 7 inch", "variant_status": "specified", "review_status": "draft_normalized",
         "l3_evaluable": True, "duplicate_group": None}
    g.update(kw)
    return g


def _rec(text, status="success"):
    return {"status": status, "raw_response": text, "latency_ms": 10.0, "input_tokens": None, "output_tokens": None,
            "reasoning_tokens": None, "cost_usd": None}


CLASSES = class_signature([_gt(), _gt(class_id="ufg_075", L3="Curved, 9.25 inch"), _gt(class_id="ufg_071", L2="Mayo Scissors")])


def test_score_correct_partial_unknown_invalid():
    ok = score_sample(_gt(), _rec('{"L1": "Scissors", "L2": "Metz scissors", "L3": "7-inch curved"}'), AL, CLASSES)
    assert ok["hierarchical_exact"] and ok["identity_correct"] and ok["error_type"] == "correct" and ok["pred_class"] == "ufg_074"
    part = score_sample(_gt(), _rec('{"L1": "Scissors", "L2": "Metzenbaum", "L3": "Curved"}'), AL, CLASSES)
    assert part["L2"]["correct"] and part["L3"]["per_attribute"]["curvature"] == "correct"
    assert part["L3"]["strict"] is False and part["error_type"] == "missing_variant_attribute"
    size = score_sample(_gt(), _rec('{"L1": "Scissors", "L2": "Metzenbaum", "L3": "Curved, 9 1/4 inch"}'), AL, CLASSES)
    assert size["error_type"] == "incorrect_size" and size["pred_class"] == "ufg_075"
    unk = score_sample(_gt(), _rec('{"L1": "Scissors", "L2": "Unknown", "L3": "Unknown"}'), AL, CLASSES)
    assert unk["error_type"] == "unknown_prediction" and not unk["L2"]["correct"]
    bad = score_sample(_gt(), _rec("I cannot tell", "parse_error"), AL, CLASSES)
    assert bad["error_type"] == "invalid_response" and not bad["valid"]
    miss = score_sample(_gt(), None, AL, CLASSES)
    assert miss["status"] == "missing" and not miss["hierarchical_exact"]


def test_l3_null_is_not_evaluated():
    g = _gt(L2="Army-Navy Retractor", L1="Retractors", L3=None, l3_evaluable=False, variant_status="not_specified")
    s = score_sample(g, _rec('{"L1": "Retractor", "L2": "Army Navy retractor", "L3": "Unknown"}'), AL, CLASSES)
    assert s["L3"]["strict"] is None and s["hierarchical_exact"] and s["error_type"] == "correct"


def test_macro_f1():
    assert macro_f1(["a", "a", "b", "b"], ["a", "a", "b", "b"])["macro_f1"] == 1.0
    # a: P=1 R=.5 F1=2/3 ; b: P=.5 R=.5 F1=.5
    assert macro_f1(["a", "a", "b", "b"], ["a", "b", "__invalid__", "b"])["macro_f1"] == pytest.approx((2 / 3 + 0.5) / 2, abs=1e-4)


def test_aliases_v2_tweezers_is_l1_forceps_only():
    assert AL.version == "aliases_v2"
    assert l1_family("Tweezers", AL) == "Forceps" and l1_family("tweezer", AL) == "Forceps"
    assert not l2_match("Tweezers", "Forceps", "DeBakey Forceps", AL) and not l2_match("Tweezers", "Forceps", "General Forceps", AL)

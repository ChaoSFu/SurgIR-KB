"""Phase 10B.3 KDVER (offline, synthetic inputs): knowledge index scope / exclusion rules, unknown != absent, synonym
de-duplication, deterministic knowledge selection with ambiguity, PCA axial parts and square affine crops, two-template roles,
pairwise antisymmetry, missing evidence never scoring, exact random / shuffled expectations, isolation of the inference side."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from surgir_bench.kdver import knowledge as K
from surgir_bench.kdver import matching as M
from surgir_bench.kdver import parts as PT

BENCH = Path(__file__).resolve().parents[1]
OBS = {"attribute_part": {"jaw_surface": "jaws", "serration_pattern": "jaws", "curvature": "working_end", "handle_design": "handles",
                          "locking_mechanism": "ratchet", "pattern_weight": "whole_instrument", "overall_length": "whole_instrument",
                          "jaw_to_shank_length_ratio": "jaws_and_shanks"}}
CFG = {"non_visual": ["overall_length"], "min_products_for_consensus": 2,
       "slot_region": {"working_end": "WORKING_END", "tips": "WORKING_END", "jaws": "WORKING_END", "handles": "HANDLE", "ratchet": "HANDLE",
                       "jaws_and_shanks": "FULL_INSTRUMENT", "whole_instrument": "FULL_INSTRUMENT"},
       "dimensions": {"gripping_surface": ["jaw_surface", "serration_pattern"], "working_end_geometry": ["curvature"], "handle": ["handle_design"]}}


def card(common=(), variable=(), manuf=()):
    return {"common_attributes": list(common), "variable_attributes": list(variable), "manufacturer_specific_attributes": list(manuf)}


def ca(attr, value, n=2, statement=False, fids=("f1",)):
    sup = {"manufacturer_type_statement": True} if statement else {"n_with_value": n}
    return {"attribute": attr, "value": value, "evidence_status": "explicitly_documented", "fact_ids": list(fids), "support": sup}


def index(cards, facts=None):
    return K.build_index(cards, list(cards), facts or {}, OBS, CFG)


# ----------------------------------------------------------------------------- knowledge
def test_scope_and_exclusions():
    cards = {"t:a": card([ca("jaw_surface", "serrated", n=3), ca("curvature", "curved", n=1), ca("overall_length", 120.0, n=5),
                          ca("pattern_weight", "delicate", statement=True), ca("handle_design", "ring_handle", fids=("bad",))],
                         variable=[{"attribute": "curvature", "values": {"curved": 3, "straight": 1}}],
                         manuf=[{"attribute": "jaw_surface", "values": ["smooth"]}])}
    idx = index(cards, {"bad": {"conflicts_with": ["x"]}})
    ex = {(e["attribute"], e["scope"]): e["exclusion"] for e in idx}
    assert ex[("jaw_surface", "PRODUCT_CONSENSUS")] is None
    assert ex[("pattern_weight", "TYPE_STATEMENT")] is None
    assert ex[("curvature", "PRODUCT_SINGLE")] == "scope:PRODUCT_SINGLE"            # one product never becomes a type fact
    assert ex[("curvature", "VARIANT")] == "scope:VARIANT"
    assert ex[("jaw_surface", "MANUFACTURER")] == "scope:MANUFACTURER"
    assert ex[("overall_length", "PRODUCT_CONSENSUS")] == "not_visually_observable"
    assert ex[("handle_design", "PRODUCT_CONSENSUS")] == "conflict"


def test_internal_conflict_excludes_the_attribute():
    idx = index({"t:a": card([ca("jaw_surface", "serrated"), ca("jaw_surface", "smooth", statement=True)])})
    assert all(not e["usable"] and e["exclusion"] == "internal_conflict" for e in idx)


def test_unknown_is_not_absent_and_synonyms_count_once():
    cards = {"t:a": card([ca("jaw_surface", "serrated"), ca("serration_pattern", "transverse"), ca("curvature", "curved")]),
             "t:b": card([ca("jaw_surface", "smooth"), ca("serration_pattern", "longitudinal")]),
             "t:c": card([ca("handle_design", "ring_handle")])}
    idx = index(cards)
    u, reg = K.usable_values(idx), K.attr_regions(idx)
    d = K.pair_differences(u, "t:a", "t:b", CFG["dimensions"], reg)
    assert set(d) == {"gripping_surface"} and len(d["gripping_surface"]["attributes"]) == 2      # curvature unknown for b: not compared
    assert K.region_counts(d) == {"WORKING_END": 1}                                               # two synonymous attributes, one dimension
    assert K.pair_differences(u, "t:a", "t:c", CFG["dimensions"], reg) == {}                     # nothing comparable -> no knowledge
    assert K.pair_differences(u, "t:b", "t:a", CFG["dimensions"], reg).keys() == d.keys()        # symmetric


def test_selection_is_deterministic_and_never_resolves_ties_visually():
    d_we = {"g": {"region": "WORKING_END"}}
    d_tie = {"g": {"region": "WORKING_END"}, "h": {"region": "HANDLE"}}
    d_full = {"p": {"region": "FULL_INSTRUMENT"}}
    assert K.select(d_we, {"WORKING_END", "HANDLE"}) == ("SELECTED", "WORKING_END")
    assert K.select(d_tie, {"WORKING_END", "HANDLE"}) == ("KNOWLEDGE_AMBIGUOUS", None)
    assert K.select(d_tie, {"HANDLE"}) == ("SELECTED", "HANDLE")
    assert K.select(d_full, {"WORKING_END"}) == ("FULL_ONLY", None)
    assert K.select({}, {"WORKING_END"}) == ("NO_KNOWLEDGE", None)
    assert K.select(d_we, {"HANDLE"}) == ("NO_AVAILABLE_PART", None)


# ----------------------------------------------------------------------------- parts
def bar_mask(h=100, w=200, angle=0.0):
    yy, xx = np.mgrid[0:h, 0:w]
    c = np.array([w / 2, h / 2])
    u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    p = np.stack([xx + 0.5 - c[0], yy + 0.5 - c[1]], -1)
    return (np.abs(p @ u) < 70) & (np.abs(p @ np.array([-u[1], u[0]])) < 8)


def test_pca_axis_regions_and_instability():
    ax = PT.pca_axis(bar_mask(angle=30), 1.0, 1.0, 50, 0.25)
    assert ax["status"] == "OK" and abs(abs(ax["angle_deg"]) - 30) < 1.0 and ax["u"][0] > 0                    # sign fixed
    reg = PT.region_squares(ax, {"END_A": [0, 0.45], "CENTER": [0.275, 0.725], "END_B": [0.55, 1.0]}, 0.05)
    L = ax["t_max"] - ax["t_min"]
    assert abs(reg["END_A"]["side"] - 0.55 * L) < 1e-6 and reg["END_A"]["t0"] < reg["CENTER"]["t0"] < reg["END_B"]["t0"]
    disk = np.hypot(*np.mgrid[-30:30, -30:30]) < 25
    assert PT.pca_axis(disk, 1.0, 1.0, 50, 0.25)["status"] == "AXIS_UNSTABLE"
    assert PT.pca_axis(np.zeros((10, 10), bool), 1.0, 1.0, 50, 0.25)["status"] == "LOCALIZATION_FAILED"


def test_affine_crop_is_a_rotation_not_a_mirror():
    a = np.zeros((60, 60, 3), np.uint8)
    a[10:20, 40:50] = (255, 0, 0)                      # red marker upper right
    im = Image.fromarray(a)
    same = np.asarray(PT.affine_crop(im, [30, 30], [1.0, 0.0], 60, (0, 0, 0)))
    assert same[15, 45, 0] == 255                       # identity
    rot = np.asarray(PT.affine_crop(im, [30, 30], [-1.0, 0.0], 60, (0, 0, 0)))
    assert rot[44, 14, 0] == 255                        # u reversed = 180-degree rotation: marker moves to lower left (no mirror)


def test_roles_need_two_agreeing_template_sets():
    e = np.eye(4)
    we, h = e[0], e[1]
    t = {"A": (we, h), "B": (we, h)}
    assert PT.roles(e[0], e[1], t)["working_end"] == "END_A"
    assert PT.roles(e[1], e[0], t)["working_end"] == "END_B"
    t2 = {"A": (we, h), "B": (h, we)}
    assert PT.roles(e[0], e[1], t2)["status"] == "PART_ROLE_AMBIGUOUS"
    assert PT.semantic_map({"status": "PART_ROLE_AMBIGUOUS"}) == {"CENTRAL_REGION": "CENTER"}


# ----------------------------------------------------------------------------- matching
def test_pairwise_antisymmetry_and_missing_evidence():
    q = np.array([1.0, 0.0])
    Ra, Rb = np.array([[0.8, 0.6]]), np.array([[0.6, 0.8], [0.0, 1.0]])
    sa, sb = M.max_cos(q, Ra), M.max_cos(q, Rb)
    assert M.delta(sa, sb) == -M.delta(sb, sa)
    assert M.win(M.delta(sa, sb)) + M.win(M.delta(sb, sa)) == 1.0
    assert M.max_cos(q, None) is None and M.delta(sa, None) is None and M.win(None) is None        # missing, never a negative score


def ev(parts, knowledge=None, shuffle=None):
    return {"M00": 0.1, "geo": {"M01": [0.1, None, -0.2], "M02": [None, None, None]}, "parts": parts,
            "knowledge": knowledge or {"status": "NO_KNOWLEDGE", "region": None}, "shuffle": shuffle}


def test_methods_exact_expectations():
    e = ev({"WORKING_END": 0.2, "CENTRAL_REGION": -0.1, "HANDLE": None}, {"status": "SELECTED", "region": "CENTRAL_REGION"},
           {"WORKING_END": 0.25, "CENTRAL_REGION": 0.75})
    assert M.method_value("M04", e) == 1.0 and M.method_value("M06", e) == 0.0
    assert M.method_value("M05", e) == 0.5                                       # exact mean over the available parts
    assert M.method_value("M03", e) == 1.0                                       # mean delta 0.05 > 0
    assert M.method_value("M06-shuffled", e) == 0.25
    assert M.method_value("M01", e) == 0.0 and M.method_value("M02", e) is None
    assert M.method_value("M06", ev({"WORKING_END": 0.2}, {"status": "KNOWLEDGE_AMBIGUOUS", "region": None})) is None
    assert M.shuffle_distribution(["WORKING_END", "HANDLE"], ["HANDLE", "HANDLE", "CENTRAL_REGION"]) == {"HANDLE": 1.0}
    assert M.shuffle_distribution(["WORKING_END"], ["HANDLE"]) is None


def test_part_scores_ties_and_missing_are_zero():
    d = {("a", "b"): 0.3, ("a", "c"): None, ("b", "c"): 0.0}
    s, n = M.part_scores(["a", "b", "c"], lambda x, y: d[(x, y)])
    assert s == {"a": 0.5, "b": -0.5, "c": 0.0} and n == {"a": 1, "b": 2, "c": 1}


# ----------------------------------------------------------------------------- isolation
def test_inference_side_never_reads_ground_truth_or_test_lists(tmp_path):
    src = (BENCH / "scripts" / "run_phase10b3.py").read_text().replace('"ground_truth_read": False', "")
    assert "ground_truth" not in src and "gtl" not in src and "test_v2" not in src and "unified" not in src
    from surgir_bench.local_visual_matching import inputs as IN
    p = tmp_path / "test_v2_seed42.json"
    p.write_text('{"name": "test_v2", "sample_ids": ["x"]}')
    with pytest.raises(SystemExit):
        IN.dev_ids(p)

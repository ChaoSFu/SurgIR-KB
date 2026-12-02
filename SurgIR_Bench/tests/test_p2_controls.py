"""Phase-2 knowledge-contribution controls (offline, synthetic cards and claims): name-repetition and split controls
match K1 in text count and name occurrences, the K3 shuffle keeps names, attribute sets and groups and rotates values
inside (family, attribute), KB v3 additions pass only checked visual type-level claims and drop what K1 states, and the
ranking / audit scripts never read ground truth or test splits."""
from __future__ import annotations

from conftest import BENCH

from surgir_bench.retrieval import knowledge_controls as kc
from surgir_bench.retrieval import multigranular as mg


def card(t, name, fam, common=(), variable=()):
    return {"instrument_type_id": t, "canonical_name": name, "family_name": f"{fam} family", "family": fam,
            "common_attributes": [{"attribute": a, "value": v} for a, v in common],
            "variable_attributes": [{"attribute": a, "values": v} for a, v in variable]}


CARDS = {"type:a": card("type:a", "Alpha Clamp", "clamps", [("jaw_surface", "serrated"), ("handle_design", "ring_handle")]),
         "type:b": card("type:b", "Beta Clamp", "clamps", [("jaw_surface", "smooth")], [("curvature", {"curved": 3, "straight": 1})]),
         "type:c": card("type:c", "Gamma Clamp", "clamps", [("jaw_surface", "atraumatic"), ("handle_design", "ring_handle")]),
         "type:d": card("type:d", "Delta Scissors", "scissors", [("tip_profile", "blunt/blunt")]),
         "type:e": card("type:e", "Plain Probe", "probes")}
TYPES = sorted(CARDS)


def test_matched_controls_keep_counts_and_names():
    c, al = CARDS["type:a"], ["Alpha Forceps"]
    k1, n = kc.k1_texts(c, al), kc.namerep_texts(c, al)
    assert len(k1) == len(n) == 5                                            # name, alias, family + 2 attribute slots
    assert sum("Alpha Clamp" in s for s in k1) == sum("Alpha Clamp" in s for s in n) == 4
    assert not any("serrated" in s or "ring handle" in s for s in n)          # N carries no structure
    slots = kc.split_slots(c)
    assert len(slots) == 2 and all(x == kc.name_text("Alpha Clamp") for x, _ in slots)
    assert [y for _, y in slots] == ["a photo of a surgical instrument with jaw surface: serrated.",
                                     "a photo of a surgical instrument with handle design: ring handle."]
    assert kc.identity_texts(c, al) == k1[:3]


def test_shuffle_rotates_values_inside_family_and_attribute():
    sh, log = kc.shuffle_morphology(CARDS, TYPES)
    for t in TYPES:
        assert [x["attribute"] for x in sh[t]] == [x["attribute"] for x in mg.attribute_values(CARDS[t])]    # same slots and groups
    js = {t: sh[t][0]["values"][0] for t in ("type:a", "type:b", "type:c")}
    assert sorted(js.values()) == ["atraumatic", "serrated", "smooth"] and all(js[t] != CARDS[t]["common_attributes"][0]["value"] for t in js)
    assert all(x["from_type"] != t for t in ("type:a", "type:b", "type:c") for x in sh[t] if x["attribute"] == "jaw_surface")
    hd = {t: x for t in ("type:a", "type:c") for x in sh[t] if x["attribute"] == "handle_design"}
    assert not any(x["changed"] for x in hd.values())                        # identical values: rotated, nothing changes
    assert {"family": "clamps", "attribute": "curvature", "type": "type:b"} in log["single_holder"]
    assert {"family": "scissors", "attribute": "tip_profile", "type": "type:d"} in log["single_holder"]
    assert "type:d" in log["types_unchanged_with_morphology"] and sh["type:e"] == []
    texts = kc.k3_texts(CARDS["type:a"], [], sh["type:a"])
    assert texts[2].startswith("a photo of a Alpha Clamp with jaw surface: ") and "Alpha Clamp" in texts[3]
    assert kc.shuffle_morphology(CARDS, TYPES) == (sh, log)                   # deterministic


def test_kb_v3_additions_filter_and_dedup():
    lm = {"curvature": {"attribute": "working_end_curvature"}, "jaw_surface": {"attribute": "jaw_surface"}}
    base = {"origin": "education", "evidence_tier": "llm_verified", "visual_granularity": "meso", "scope": "type_typical", "polarity": "present"}
    claims = [{**base, "claim_id": "1", "instrument_type_id": "b", "attribute": "working_end_curvature", "value": "curved"},   # known (variant)
              {**base, "claim_id": "2", "instrument_type_id": "b", "attribute": "overall_morphology", "value": "long_jaws"},
              {**base, "claim_id": "3", "instrument_type_id": "b", "attribute": "jaw_surface", "value": "serrated"},               # differs from K1
              {**base, "claim_id": "4", "instrument_type_id": "b", "attribute": "jaw_surface", "value": "smooth", "polarity": "absent"},
              {**base, "claim_id": "5", "instrument_type_id": "a", "attribute": "tooth_presence", "value": "non_toothed", "polarity": "absent"},
              {**base, "claim_id": "6", "instrument_type_id": "a", "attribute": "retention_mode", "value": "x", "evidence_tier": "pending"},
              {**base, "claim_id": "7", "instrument_type_id": "a", "attribute": "ends", "value": "x", "visual_granularity": "non_visual"},
              {**base, "claim_id": "8", "instrument_type_id": "a", "attribute": "ends", "value": "x", "scope": "sku_specific"},
              {**base, "claim_id": "9", "instrument_type_id": "a", "attribute": "ends", "value": "x", "origin": "kb_v1"},
              {**base, "claim_id": "10", "instrument_type_id": "z", "attribute": "ends", "value": "x"}]
    adds, log = kc.kb_v3_additions(claims, CARDS, TYPES, lm, {})
    assert log["selected"] == 5 and log["dropped_known"] == 1
    assert {x["attribute"]: x["values"] for x in adds["type:b"]} == {"jaw_surface": ["no smooth", "serrated"], "overall_morphology": ["long jaws"]}
    assert adds["type:a"] == [{"attribute": "tooth_presence", "values": ["non toothed"], "claim_ids": ["5"]}]
    assert [d["contradiction"] for d in log["differs_from_k1"]] == [False, True]
    k2 = kc.k2_texts(CARDS["type:b"], [], adds["type:b"])
    assert k2[: len(kc.k1_texts(CARDS["type:b"], []))] == kc.k1_texts(CARDS["type:b"], [])
    assert k2[-1] == "a photo of a Beta Clamp with overall morphology: long jaws."


def test_scripts_never_read_ground_truth():
    src = "".join((BENCH / p).read_text() for p in ("scripts/retrieval_p2_text.py", "src/surgir_bench/retrieval/knowledge_controls.py",
                                                     "scripts/kb_quality_audit_p2.py"))
    assert "ground_truth" not in src.replace("ground_truth_read", "") and "evaluated_results" not in src and "test_v2" not in src

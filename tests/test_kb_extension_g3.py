"""G3 knowledge-base extension: regression, isolation and compatibility tests (synthetic data where possible)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from surgir_kb.common.core import PROJECT_ROOT, load_yaml
from surgir_kb.kb_extension_g3 import BENCH, CONFIG_DIR, DATA_DIR

sys.path.insert(0, str(BENCH / "src"))

KB_V1_SHA = "7ffc2306b2d328a30b3b55e8762a4669c428a6091d9171e64542018b1ecad190"
HAVE_DATA = (PROJECT_ROOT / "data" / "knowledge_cards" / "instrument_type_cards.jsonl").exists()
HAVE_HOSPI = (BENCH / "data" / "manifests" / "hospi_freeze.json").exists()


def defs():
    return load_yaml(CONFIG_DIR / "g3_type_definitions.yaml")


# ------------------------------------------------------------------------------------------------ frozen base
@pytest.mark.skipif(not HAVE_DATA, reason="KB v1 data not present")
def test_kb_v1_hash_unchanged():
    from surgir_kb.kb_v2.registry import kb_v1_hash
    h = kb_v1_hash()
    assert h == {"n_files": 133, "sha256": KB_V1_SHA}


@pytest.mark.skipif(not (BENCH / "knowledge" / "fineg_kb_v1" / "fineg_kb_manifest.json").exists(), reason="FineG KB v1 not present")
def test_fineg_base_files_match_manifest():
    from surgir_kb.kb_extension_g3.build import base_identity
    b = base_identity()
    assert b["fineg_kb_v1"]["n_types"] == 94 and b["fineg_kb_v1"]["n_representatives"] == 373
    assert b["fineg_kb_v1"]["content_hash"].startswith("51316b15")


# ------------------------------------------------------------------------------------------------ ids, aliases, taxonomy
def test_extension_ids_namespace_and_no_collision():
    ids = [t["id"] for t in defs()["types"]]
    assert len(ids) == len(set(ids)) and all(i.startswith("g3:") for i in ids)
    tax = json.loads((BENCH / "benchmark" / "phase1_taxonomy_v1.json").read_text())
    assert not set(ids) & {t["type_id"] for t in tax["types"]}
    assert not set(ids) & {f"type:{t['id']}" for t in load_yaml(PROJECT_ROOT / "configs" / "taxonomy.yaml")["types"]}


def test_taxonomy_compatibility():
    d = defs()
    lm = load_yaml(BENCH / "configs" / "hospi_external" / "label_mapping.yaml")["l1_extension"]
    allowed_l1 = set(lm["benchmark_l1"]) | set(lm["new_l1"])
    kb_fam = set(load_yaml(PROJECT_ROOT / "configs" / "taxonomy.yaml")["families"]) | set(d["families_g3"])
    for t in d["types"]:
        assert t["benchmark_l1"] in allowed_l1, t["id"]
        assert t["kb_family"] in kb_fam, t["id"]
        assert t["kb_family"] not in allowed_l1          # a KB-internal family is never an L1


def test_alias_candidates_do_not_hit_kb_v1_name_index():
    from surgir_bench.evaluation.normalization import l2_canonical, load_aliases
    al = load_aliases(BENCH / "configs" / "answer_aliases.json")
    idx = json.loads((BENCH / "benchmark" / "phase1_taxonomy_v1.json").read_text())["name_index"]
    hits = {}
    for t in defs()["types"]:
        for a in [t["canonical_name"]] + (t.get("alias_candidates") or []):
            c = l2_canonical(a, al)
            if c in idx:
                hits[a] = idx[c]
    assert hits == {}


# ------------------------------------------------------------------------------------------------ product rules
@pytest.mark.parametrize("name,expected", [
    ("Sklar Screw Depth Gauge 6 1/4\" Small Graduated to 50mm", "g3:depth_gauge"),
    ("Steinmann Pin Trocar 4.0mm x 6\"", None),                       # a pin with a trocar point is not the trocar instrument
    ("Double dissector, acc. to Watson-Cheyne, length 18 cm", "g3:watson_cheyne_probe"),
    ("Bone holding forceps, acc. to Lane, with ratchet", None),        # KB v1 type, not G3
    ("Wire bending iron 120 mm", None),
    ("Sklar Lane Bone Plate Holding Forceps", "g3:plate_holding_forceps"),
    ("Sklar Oval Window Pick", None),
    ("Twist drill, figure 1, 2.5 mm x 81 mm", "g3:drill_bit"),
    ("L1 MI Orthognathics, BI-TAP, mallet", None),
    ("Sklar Aufranc Cobra Retractor", "g3:cobra_retractor"),
    ("Morris Atraumata aorta clamp", None),
])
def test_g3_product_rules(name, expected):
    from surgir_kb.kb_extension_g3.discovery import g3_rules, map_g3
    g3_rules.cache_clear()
    m = map_g3(name)
    assert (m["type_id"] if m else None) == expected


def test_permission_filter():
    from surgir_kb.kb_extension_g3.sources import load_registry, processing_allowed
    reg = load_registry()
    ok = {sid for sid, s in reg["sources"].items() if processing_allowed(s)}
    assert {"G3-S01", "G3-S02", "G3-S03"} <= ok
    assert not ok & {"G3-S04", "G3-S05", "G3-S06", "G3-S07", "G3-S08", "G3-T01", "G3-T02", "G3-T03", "G3-T04", "G3-T05"}
    assert reg["sources"]["G3-S04"]["automated_extraction_status"] == "not_allowed"
    assert all(s["redistribution_status"].startswith(("not_allowed", "allowed_with_attribution")) for s in reg["sources"].values())


def test_fetch_storage_is_isolated_from_kb_v1():
    from surgir_kb.kb_extension_g3.sources import g3_config
    cfg = g3_config()
    for k in ("raw", "processed", "images", "manifests", "cards", "parts"):
        assert Path(cfg["paths"][k]).resolve().is_relative_to(DATA_DIR.resolve()), k


# ------------------------------------------------------------------------------------------------ images
def _ref(**kw):
    r = {"canonical_type_id": "g3:x", "review_status": "assistant_visual_review", "object_scope": "whole_instrument", "type_match": "yes",
         "identity_review": False, "quality_status": "ok", "license_status": "allowed_local_research", "image_sha256": "a" * 64}
    r.update(kw)
    return r


def test_main_pool_eligibility():
    from surgir_kb.kb_extension_g3.visual import eligible
    assert eligible(_ref(), set())[0]
    assert not eligible(_ref(review_status="not_reviewed"), set())[0]
    assert not eligible(_ref(object_scope="working_end"), set())[0]
    assert not eligible(_ref(object_scope="damaged_instrument"), set())[0]
    assert not eligible(_ref(type_match="no"), set())[0]
    assert not eligible(_ref(identity_review=True), set())[0]
    assert eligible(_ref(identity_review=True, identity_confirmed=True), set())[0]
    assert not eligible(_ref(license_status="pending_permission"), set())[0]
    assert not eligible(_ref(), {"a" * 64})[0]
    assert not eligible(_ref(canonical_type_id=None), set())[0]


def test_representatives_reproducible_and_near_duplicates_collapsed():
    from surgir_kb.kb_extension_g3.visual import representatives
    rng = np.random.default_rng(0)
    rows, vecs = [], []
    for t in ("g3:a", "g3:b"):
        for i in range(8):
            rows.append({"image_id": f"img:{t[-1]}{i:02d}", "canonical_type_id": t, "image_type": "photograph" if i % 2 else "technical_illustration",
                         "near_duplicate_of": [f"img:{t[-1]}00"] if i == 1 else [], "image_sha256": f"{t}{i}", "local_path": "x",
                         "product_ids": [], "extraction_method": "official_web_image"})
            v = rng.normal(size=16)
            vecs.append(v / np.linalg.norm(v))
    V = np.stack(vecs).astype(np.float32)
    a, b = representatives(rows, V), representatives(rows, V)
    assert [(r["type_id"], r["image_id"]) for r in a] == [(r["type_id"], r["image_id"]) for r in b]
    assert all(sum(r["type_id"] == t for r in a) == 5 for t in ("g3:a", "g3:b"))
    assert not {"img:a00", "img:a01"} <= {r["image_id"] for r in a}       # near duplicates: at most one of the pair


# ------------------------------------------------------------------------------------------------ coverage, aliases
def test_coverage_status_rules():
    from surgir_kb.kb_extension_g3.build import coverage_status, pending_sources
    card = {"product_ids": ["p"]}
    assert coverage_status(3, card, True, 5, False, []) == "FULL"
    assert coverage_status(3, card, False, 5, False, []) == "IMAGE_ONLY"
    assert coverage_status(0, card, True, 0, False, []) == "TEXT_ONLY"
    assert coverage_status(0, card, True, 4, False, []) == "PARTIAL"
    assert coverage_status(0, card, True, 4, True, []) == "AMBIGUOUS"
    assert coverage_status(0, None, False, 0, False, ["G3-S04"]) == "PERMISSION_BLOCKED"
    assert coverage_status(0, None, False, 0, False, []) == "MISSING"
    assert pending_sources(["Orthopaedics/Trimed_Wrist_Fixation_System/x/y", "Orthopaedics/AO_Universal_Spinal_System/z"]) == ["G3-S04", "G3-S06"]


def test_alias_verified_only_from_official_names():
    from surgir_kb.kb_extension_g3.semantic import verified_aliases
    d = {"types": {"g3:depth_gauge": {"canonical_name": "Depth Gauge", "alias_candidates": ["Depth Measure", "Screw Depth Gauge"]}}}
    norm = [{"g3_type_id": "g3:depth_gauge", "product_id": "s:1", "normalized_name": "screw depth gauge 6 1/4 small"}]
    out = verified_aliases(norm, d)
    assert [a["alias"] for a in out["g3:depth_gauge"]] == ["Screw Depth Gauge"]
    norm[0]["type_mapping"] = {"status": "identity_review"}
    assert "g3:depth_gauge" not in verified_aliases(norm, d)


# ------------------------------------------------------------------------------------------------ R14 expanded vocabulary
def _assets(n_base=4, dim=8, angles=(0, 90, 180, 270)):
    rng = np.random.default_rng(1)
    types = [f"type:b{i}" for i in range(n_base)]
    ref_types = [t for t in types for _ in range(2)]
    nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
    return {"types": types, "ref_types": ref_types, "angles": list(angles), "R": nrm(rng.normal(size=(len(ref_types) * len(angles), dim))),
            "G": nrm(rng.normal(size=(len(ref_types), dim))), "T0": nrm(rng.normal(size=(n_base, dim))),
            "identity": {"fineg_kb": {"content_hash": "base"}}}


def _ext(dim=8, angles=4, base="base"):
    rng = np.random.default_rng(2)
    nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
    reps = [{"type_id": t, "image_id": f"{t}:{i}"} for t in ("g3:x", "g3:y") for i in range(2)]
    flat = [(t, f"a photo of {t}") for t in ("g3:x", "g3:y") for _ in range(3)]
    return {"manifest": {"base": {"fineg_kb_v1": {"content_hash": base}}, "encoders": {"angles": [0, 90, 180, 270]}, "formal_types": ["g3:x", "g3:y"],
                         "version": "t", "content_hash": "c", "status": "s"},
            "reps": reps, "R": nrm(rng.normal(size=(len(reps) * angles, dim))), "G": nrm(rng.normal(size=(len(reps), dim))),
            "E": nrm(rng.normal(size=(len(flat), dim))), "flat": flat}


def test_r14_expanded_vocabulary_keeps_base_scores():
    from surgir_bench.retrieval import diag, views
    from surgir_bench.retrieval.kb_extension import merge
    A, X = _assets(), _ext()
    M = merge(A, X)
    assert M["types"] == sorted(A["types"] + ["g3:x", "g3:y"]) and len(M["ref_types"]) == len(A["ref_types"]) + 4
    q = np.random.default_rng(3).normal(size=(5, 8))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    proto = views.HOSPI_VIEW_PROTOCOL
    s_base = views.r12b_scores([q], [proto], A["R"], A["angles"], A["ref_types"], A["types"])
    s_ext = views.r12b_scores([q], [proto], M["R"], M["angles"], M["ref_types"], M["types"])
    col = {t: j for j, t in enumerate(M["types"])}
    assert np.allclose(s_base, s_ext[:, [col[t] for t in A["types"]]])          # base type scores unchanged
    t_base, t_ext = views.r13_scores([q], A["T0"]), views.r13_scores([q], M["T0"])
    assert np.allclose(t_base, t_ext[:, [col[t] for t in A["types"]]])
    ids = [f"q{i}" for i in range(5)]
    r14 = views.r14_rows(diag.rankings(s_ext, M["types"], ids), diag.rankings(t_ext, M["types"], ids), M["types"])
    assert all(sorted(r["ranking"]) == sorted(M["types"]) for r in r14)        # every ranking covers the whole space
    assert all(np.isfinite(s_ext).all(axis=1))                                    # every type has references


def test_merge_refuses_wrong_base_and_collisions():
    from surgir_bench.retrieval.kb_extension import merge
    with pytest.raises(SystemExit):
        merge(_assets(), _ext(base="other"))
    X = _ext()
    X["reps"][0]["type_id"] = "type:b0"
    with pytest.raises(SystemExit):
        merge(_assets(), X)


@pytest.mark.skipif(not HAVE_HOSPI, reason="frozen HOSPI manifests not present")
def test_gap_audit_reads_only_frozen_manifests(tmp_path):
    from surgir_kb.kb_extension_g3 import gap_audit as G
    I = G.load_inputs()
    rows, review, extra = G.build_targets(I)
    assert len(rows) == 31 and all(r["proposed_type_id"].startswith("g3:") for r in rows)
    assert not any(r["in_kb_v1"] or r["in_all_ufg"] for r in rows)
    assert {r["hospi_l2"] for r in rows} == {f["canonical_l2"] for f in I["folders"] if f["mapping_status"] == "novel_type"}


EXT_DIR = BENCH / "knowledge" / "kb_v1_extended_g3"


@pytest.mark.skipif(not (EXT_DIR / "kb_extension_manifest.json").exists(), reason="extension not built on this machine")
def test_built_extension_reproducible_and_isolated():
    from surgir_kb.common.core import read_jsonl
    from surgir_kb.kb_extension_g3.visual import representatives
    from surgir_bench.retrieval import frozen_r14
    from surgir_bench.retrieval.kb_extension import load_extension
    X = load_extension(EXT_DIR)                                   # checksums verified inside
    rows = read_jsonl(EXT_DIR / "modules" / "g3_visual.jsonl")
    V = np.load(EXT_DIR / "modules" / "g3_visual_dinov2.npy")
    recs = [{"image_id": f"img:{r['image_sha256'][:20]}", "canonical_type_id": r["type_id"], "image_type": r["image_type"],
             "near_duplicate_of": [], "image_sha256": r["image_sha256"], "local_path": r["local_path"], "product_ids": r["product_ids"],
             "extraction_method": None} for r in rows]
    # near-duplicate links are part of the selection input: take them from the stored reference records
    nd = {r["image_id"]: r.get("near_duplicate_of") or [] for r in read_jsonl(DATA_DIR / "visual" / "reference_records.jsonl")}
    for r in recs:
        r["near_duplicate_of"] = nd.get(r["image_id"], [])
    again = representatives(recs, V)
    assert sorted((r["type_id"], r["image_id"]) for r in again) == sorted((r["type_id"], r["image_id"]) for r in X["reps"])
    frozen = [(BENCH / c).resolve() for c in frozen_r14.FROZEN_CACHES]
    assert not any(EXT_DIR.resolve().is_relative_to(c) or c.is_relative_to(EXT_DIR.resolve()) for c in frozen)
    assert X["manifest"]["base"]["kb_v1_hash"]["sha256"] == KB_V1_SHA

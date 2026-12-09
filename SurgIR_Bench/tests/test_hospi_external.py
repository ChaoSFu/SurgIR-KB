"""HOSPI external validation phases 0-2: inventory and path parsing, label-free ids, image checks and duplicate search,
the mapping table and experiment groups, GT isolation of the inference side, the any-view retrievers (exact dual-view
arithmetic, single view, RRF), the frozen feature-cache key scheme, the HOSPI evaluator and its scripts end to end
(synthetic data), and - where the local frozen data exist - the UFG-SIC dual-view regression and the real mapping table."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from surgir_bench.common import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from surgir_bench.dataset import hospi
from surgir_bench.dataset import hospi_taxonomy as ht
from surgir_bench.evaluation import hospi_eval as E
from surgir_bench.retrieval import diag, stage2, views
from surgir_bench.retrieval.frozen_r14 import FeatureCache

BENCH = Path(__file__).resolve().parents[1]
MAPPING = BENCH / "configs/hospi_external/label_mapping.yaml"
TAX = BENCH / "benchmark/phase1_taxonomy_v1.json"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jpeg(path: Path, seed: int, size=(60, 40), exif_orientation: int | None = None) -> None:
    from PIL import Image
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    path.parent.mkdir(parents=True, exist_ok=True)
    if exif_orientation:
        ex = Image.Exif()
        ex[0x0112] = exif_orientation
        im.save(path, format="JPEG", exif=ex)
    else:
        im.save(path, format="JPEG")


# ------------------------------------------------------------------------------------------------ phase 0: data layer
def test_parse_path_levels_and_label_free_ids():
    p = hospi.parse_path("General_Surgery/General_Major/38_Deaver_Retractor/38_Deaver_Retractor12.jpg")
    assert (p["speciality"], p["pack"], p["set"], p["raw_label"], p["file_seq"], p["file_prefix"]) == \
        ("General_Surgery", "General_Major", None, "38_Deaver_Retractor", 12, "38_Deaver_Retractor")
    q = hospi.parse_path("Orthopaedics/AO_Modular_Hand_System/2.0mm_Hand_Module_Case/2.0mm_Drill_Bit/2.0mm_Drill_Bit7.jpg")
    assert (q["pack"], q["set"], q["raw_label"], q["depth"]) == ("AO_Modular_Hand_System", "2.0mm_Hand_Module_Case", "2.0mm_Drill_Bit", 4)
    r = hospi.parse_path("General_Surgery/General_Major/IMG_1700.jpg")          # image stored above the tool folders
    assert (r["pack"], r["raw_label"], r["raw_label_path"], r["file_prefix"]) == ("General_Major", "General_Major", "General_Surgery/General_Major", "IMG_")
    sid = hospi.sample_id("General_Surgery/General_Major/38_Deaver_Retractor/38_Deaver_Retractor12.jpg")
    assert sid.startswith("hospi-") and len(sid) == 22 and "deaver" not in sid.lower()
    assert sid == hospi.sample_id("General_Surgery/General_Major/38_Deaver_Retractor/38_Deaver_Retractor12.jpg")


def test_scan_tree_records_and_image_checks(tmp_path):
    root = tmp_path / "H"
    jpeg(root / "Spec/Pack/ToolA/ToolA1.jpg", 1)
    jpeg(root / "Spec/Pack/ToolA/ToolA2.jpg", 2, exif_orientation=6)
    jpeg(root / "Spec/Pack/direct.jpg", 3)                                  # image above the tool level
    (root / "Spec/Pack/Empty").mkdir(parents=True)
    (root / "Spec/Pack/.DS_Store").write_bytes(b"x")
    bad = root / "Spec/Pack/ToolB/broken1.jpg"
    bad.parent.mkdir(parents=True)
    bad.write_bytes((root / "Spec/Pack/ToolA/ToolA1.jpg").read_bytes()[:300])  # truncated JPEG
    dirs, imgs, others = hospi.scan_tree(root)
    by = {d["path"]: d for d in dirs}
    assert by["Spec/Pack/Empty"]["empty"] and by["Spec/Pack"]["n_images"] == 1 and not by["Spec/Pack"]["leaf"]
    assert len(imgs) == 4 and others == ["Spec/Pack/.DS_Store"]
    ok = hospi.image_record(root / "Spec/Pack/ToolA/ToolA2.jpg")
    assert ok["valid"] and ok["exif_orientation"] == 6 and (ok["width"], ok["height"]) == (60, 40) and len(ok["phash"]) == 16
    br = hospi.image_record(bad)
    assert not br["valid"] and br["error"] and br["image_sha256"] == sha256_file(bad)


def test_near_pairs_groups_and_component_ids():
    h = hospi.hex_to_u64(["0000000000000000", "0000000000000003", "ffffffffffffffff", "0000000000000001"])
    pairs = hospi.near_pairs(h, None, 1)
    assert sorted((i, j) for i, j, _ in pairs) == [(0, 3), (1, 3)]
    cross = hospi.near_pairs(h[:1], h[2:], 1)
    assert cross == [(0, 1, 1)]
    comp = hospi.groups(4, pairs)
    ids = hospi.component_ids(["a", "b", "c", "d"], comp, "g-")
    assert ids[0] == ids[1] == ids[3] and ids[2] is None


def test_inference_rows_are_label_free():
    row = {"sample_id": "hospi-x", "image_path": "Spec/Pack/Tool/Tool1.jpg", "width": 600, "height": 400, "image_sha256": "s",
           "raw_label": "Tool", "canonical_l2": "Tool", "canonical_l1": "F", "experiment_group": "G1", "kb_type_id": "type:t"}
    out = hospi.inference_rows([row])[0]
    assert tuple(sorted(out)) == tuple(sorted(hospi.INFERENCE_FIELDS)) and out["query_view_count"] == 1
    assert not {"raw_label", "canonical_l2", "canonical_l1", "experiment_group", "kb_type_id"} & set(out)


# ------------------------------------------------------------------------------------------------ phase 0: mapping
def mini_tax():
    types = [{"type_id": "type:a", "canonical_name": "Alpha Forceps", "L1": "Forceps", "kb_family": "f"},
             {"type_id": "type:b", "canonical_name": "Beta Retractor", "L1": "Retractors", "kb_family": "r"},
             {"type_id": "type:c", "canonical_name": "Gamma Elevator", "L1": None, "kb_family": "e"}]
    return {"types": types, "type_l1": {t["type_id"]: t["L1"] for t in types}, "eval_type": {t["type_id"]: t["type_id"] for t in types},
            "dev_seen_types": ["type:a"], "classes": {"u1": {"type_id": "type:a"}}, "merged_eval_types": []}


def mini_mapping():
    return {"l1_extension": {"benchmark_l1": ["Forceps", "Retractors"], "new_l1": ["Elevators", "Drills"], "kb_type_l1": {"type:c": "Elevators"}},
            "folders": [{"path": "S/P/AlphaF", "object_kind": "surgical_instrument", "status": "exact_match", "kb_type": "type:a"},
                        {"path": "S/P/BetaR", "object_kind": "surgical_instrument", "status": "verified_alias", "kb_type": "type:b", "review": True},
                        {"path": "S/P/GammaE", "object_kind": "surgical_instrument", "status": "exact_match", "kb_type": "type:c"},
                        {"path": "S/P/Odd", "object_kind": "surgical_instrument", "status": "family_only", "l1": "Forceps"},
                        {"path": "S/P/Plate_Holder", "object_kind": "surgical_instrument", "status": "novel_type", "l2": "Plate Holder", "l1": "Drills"}],
            "rules": [{"pattern": "drill_bit", "object_kind": "surgical_instrument", "status": "novel_type", "l2": "Drill Bit", "l1": "Drills"},
                      {"pattern": "plate", "object_kind": "implant", "status": "excluded", "reason": "implant"}]}


def test_folder_records_groups_and_l1():
    tax, m = mini_tax(), mini_mapping()
    rec = {p: ht.folder_record(p, 3, m, tax, {"x"}, set(), set()) for p in
           ("S/P/AlphaF", "S/P/BetaR", "S/P/GammaE", "S/P/Odd", "S/P/Plate_Holder", "S/P/2mm_drill_bit", "S/P/LCP_plate")}
    assert [rec[p]["experiment_group"] for p in rec] == ["G1", "G2", "G2", "G4", "G3", "G3", "Excluded"]
    assert rec["S/P/GammaE"]["canonical_l1"] == "Elevators" and rec["S/P/AlphaF"]["canonical_l2"] == "Alpha Forceps"
    assert rec["S/P/Plate_Holder"]["mapping_source"] == "explicit"                     # explicit entry beats the 'plate' rule
    assert rec["S/P/2mm_drill_bit"]["canonical_type_id"] == "hospi:drill_bit" and rec["S/P/BetaR"]["review_required"]
    assert rec["S/P/AlphaF"]["in_ufg_dev"] and rec["S/P/AlphaF"]["in_all_ufg"] and not rec["S/P/BetaR"]["in_all_ufg"]
    with pytest.raises(SystemExit):
        ht.folder_record("S/P/unknown_thing", 1, m, tax, set(), set(), set())
    bad = mini_mapping()
    bad["folders"].append({"path": "S/P/Wrong", "object_kind": "surgical_instrument", "status": "exact_match", "kb_type": "type:zzz"})
    with pytest.raises(SystemExit):
        ht.folder_record("S/P/Wrong", 1, bad, tax, set(), set(), set())
    assert ht.eval_l1_map(tax, m) == {"type:a": "Forceps", "type:b": "Retractors", "type:c": "Elevators"}


def test_image_groups_overrides_and_exclusivity():
    tax, m = mini_tax(), mini_mapping()
    folders = {p: ht.folder_record(p, 2, m, tax, set(), set(), set()) for p in ("S/P/AlphaF", "S/P/BetaR", "S/P/LCP_plate")}
    rows = [{"sample_id": "s1", "raw_label_path": "S/P/AlphaF", "image_sha256": "h1", "valid": True, "previously_exposed": False, "exposure_evidence": []},
            {"sample_id": "s2", "raw_label_path": "S/P/AlphaF", "image_sha256": "h2", "valid": True, "previously_exposed": True,
             "exposure_evidence": ["hospi_retrieval_pilot_query"]},
            {"sample_id": "s3", "raw_label_path": "S/P/BetaR", "image_sha256": "h3", "valid": False, "error": "OSError", "previously_exposed": False,
             "exposure_evidence": []},
            {"sample_id": "s4", "raw_label_path": "S/P/BetaR", "image_sha256": "dup", "valid": True, "previously_exposed": False, "exposure_evidence": []},
            {"sample_id": "s5", "raw_label_path": "S/P/LCP_plate", "image_sha256": "dup", "valid": True, "previously_exposed": False, "exposure_evidence": []},
            {"sample_id": "s6", "raw_label_path": "S/P/BetaR", "image_sha256": "h6", "valid": True, "previously_exposed": False, "exposure_evidence": []}]
    g = ht.image_groups(rows, folders, {"s6": "other_type_visible"})
    assert [x["experiment_group"] for x in g] == ["G1", "Excluded", "Excluded", "Excluded", "Excluded", "Excluded"]
    assert g[1]["exclusion_reason"].startswith("previously_exposed") and g[2]["exclusion_reason"].startswith("invalid")
    assert g[3]["exclusion_reason"].startswith("label_conflict") and g[5]["exclusion_reason"] == "image_review: other_type_visible"
    assert all((x["exclusion_reason"] is None) == (x["experiment_group"] != "Excluded") for x in g)


def test_real_mapping_table_rules():
    m = yaml.safe_load(open(MAPPING, encoding="utf-8"))
    assert m["status"] in ("proposed", "approved")
    cases = {"Orthopaedics/X/Y/Plate_Holder_Forcep_Type": ("novel_type", "Plate Holding Forceps"),
             "Orthopaedics/X/Y/Countersink_for_13.-1.5mm_Screws": ("novel_type", "Countersink"),
             "Orthopaedics/X/Y/2.0mm_Titanium_LC-DCP_4_Hole_24mm": ("excluded", None),
             "Orthopaedics/X/Y/Screwdriver_Sleeve": ("excluded", None),
             "Orthopaedics/X/Y/1.0mm_Cruciform_Screwdriver_Blade_with_H-Sleeve": ("novel_type", "Screwdriver"),
             "Orthopaedics/X/Y/Depth Gauge": ("novel_type", "Depth Gauge"),
             "Orthopaedics/X/Y/2.0mm_Drill_Bit_with_Depth": ("novel_type", "Drill Bit"),
             "Orthopaedics/X/hoffman-compact-top-tray": ("excluded", None),
             "Orthopaedics/X/Hoffman_Set": ("excluded", None),
             "Orthopaedics/X/USS_clamp": ("excluded", None),
             "Orthopaedics/X/Rod_11mmx150mm": ("excluded", None),
             "Orthopaedics/X/Y/Threaded_Drill_Guide_for_2.4mm_Condylar_Plate": ("novel_type", "Drill Guide / Sleeve"),
             "Orthopaedics/X/Y/T-handle_for_schanz_screws": ("excluded", None)}
    for path, (status, l2) in cases.items():
        e, _ = ht.resolve(path, m)
        assert (e["status"], e.get("l2")) == (status, l2), path
    kinds = {ht.resolve("Orthopaedics/X/hoffman-compact-top-tray", m)[0]["object_kind"], ht.resolve("Orthopaedics/X/USS_clamp", m)[0]["object_kind"],
             ht.resolve("Orthopaedics/X/Y/2.0mm_Titanium_LC-DCP_4_Hole_24mm", m)[0]["object_kind"]}
    assert kinds == {"tray", "fixation_component", "implant"}
    allowed = set(m["l1_extension"]["benchmark_l1"]) | set(m["l1_extension"]["new_l1"])
    assert all(x.get("l1") in allowed for x in m["folders"] + m["rules"] if x.get("l1"))
    assert all(x["status"] in ht.STATUSES and x["object_kind"] in ht.KINDS for x in m["folders"] + m["rules"])


@pytest.mark.skipif(not TAX.exists(), reason="frozen taxonomy not available (local data)")
def test_real_mapping_kb_types_exist_and_never_force_uncovered_types():
    from surgir_bench.bp1 import taxonomy as T
    tax = T.load(TAX)
    m = yaml.safe_load(open(MAPPING, encoding="utf-8"))
    kb = {t["type_id"] for t in tax["types"]}
    for f in m["folders"]:
        if f["status"] in ht.MAIN:
            assert f["kb_type"] in kb, f["path"]
        if f.get("kb_taxonomy_type"):
            assert f["kb_taxonomy_type"] not in kb, f["path"]
    assert set(m["l1_extension"]["kb_type_l1"]) == {t["type_id"] for t in tax["types"] if t["L1"] is None}


# ------------------------------------------------------------------------------------------------ GT isolation
def test_inference_scripts_never_touch_labels():
    src = (BENCH / "scripts/run_hospi_retrieval.py").read_text().replace("ground_truth_read", "")
    for banned in ("hospi_g1.jsonl", "hospi_g2.jsonl", "hospi_inventory.jsonl", "label_mapping.jsonl", "canonical_l", "raw_label",
                   "experiment_group", "ground_truth", "parse_path"):
        assert banned not in src, banned
    vsrc = (BENCH / "scripts/run_view_ablation.py").read_text()
    rank_part = vsrc.split("def evaluate(")[0].replace("ground_truth_read", "")
    assert "ground_truth" not in rank_part and "gt_labels" not in rank_part


def test_run_gate_refuses_unapproved_and_changed_manifests(tmp_path):
    run = load_script("run_hospi_retrieval")
    man = tmp_path / "m"
    write_jsonl(man / "hospi_inference_g12.jsonl", [{"sample_id": "a"}])
    write_jsonl(man / "hospi_inference_smoke.jsonl", [{"sample_id": "a"}])
    fr = {"approved": False, "image_review_done": False, "inputs": {"mapping_table": {"sha256": "x"}},
          "outputs": {"hospi_inference_g12.jsonl": sha256_file(man / "hospi_inference_g12.jsonl"),
                      "hospi_inference_smoke.jsonl": sha256_file(man / "hospi_inference_smoke.jsonl")}}
    write_json(man / "hospi_freeze.json", fr)
    proto = {"taxonomy": {"mapping_table": str(MAPPING)}}
    assert run.check_freeze(man, "smoke", False, proto)["approved"] is False             # smoke is allowed before approval
    with pytest.raises(SystemExit, match="not approved"):
        run.check_freeze(man, "run", False, proto)
    fr.update(approved=True, inputs={"mapping_table": {"sha256": sha256_file(MAPPING)}})
    write_json(man / "hospi_freeze.json", fr)
    with pytest.raises(SystemExit, match="image-level review"):
        run.check_freeze(man, "run", False, proto)
    assert run.check_freeze(man, "run", True, proto)["folder_labels_only"] is True
    write_jsonl(man / "hospi_inference_g12.jsonl", [{"sample_id": "b"}])
    with pytest.raises(SystemExit, match="changed after the freeze"):
        run.check_freeze(man, "run", True, proto)


# ------------------------------------------------------------------------------------------------ phase 1: any-view retrievers
def gallery(seed=0, n_refs=6, n_types=3, d=8, angles=(0, 90, 180, 270)):
    rng = np.random.default_rng(seed)
    R = rng.normal(size=(n_refs * len(angles), d)).astype(np.float32)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    ref_types = [f"type:t{i % n_types}" for i in range(n_refs)]
    return R, list(angles), ref_types, sorted(set(ref_types))


def test_dual_view_equals_frozen_arithmetic_and_single_view():
    R, angles, ref_types, types = gallery()
    rng = np.random.default_rng(1)
    qt, qs = rng.normal(size=(5, 8)).astype(np.float32), rng.normal(size=(5, 8)).astype(np.float32)
    # frozen dual-view R12b (scripts/confirm_test_v2_retrieval.py)
    S_top, _ = stage2.rotation_max((qt @ R.T).reshape(5, 6, 4))
    _, T_top = diag.type_max(S_top, ref_types, types)
    _, T_side = diag.type_max(qs @ R.reshape(6, 4, -1)[:, angles.index(0)].T, ref_types, types)
    frozen = (T_top + T_side) / 2.0
    mine = views.r12b_scores([qt, qs], ["rotated_refs", "upright_refs"], R, angles, ref_types, types)
    assert np.array_equal(frozen, mine)
    assert np.array_equal(views.r12b_scores([qt], ["rotated_refs"], R, angles, ref_types, types), T_top)
    # R13 and R2
    T0 = rng.normal(size=(3, 8)).astype(np.float32)
    assert np.array_equal(views.r13_scores([qt, qs], T0), (qt @ T0.T + qs @ T0.T) / 2.0)
    assert np.array_equal(views.r13_scores([qt], T0), qt @ T0.T)
    G = rng.normal(size=(6, 8)).astype(np.float32)
    assert np.array_equal(views.r2_scores([qt, qs], G, ref_types, types), diag.fuse_views(qt @ G.T, qs @ G.T, ref_types, "type_mean", 60, types)[1])
    with pytest.raises(ValueError):
        views.r12b_scores([qt], ["sideways"], R, angles, ref_types, types)
    assert views.HOSPI_VIEW_PROTOCOL == views.UFG_VIEW_PROTOCOL["topCam"] == "rotated_refs"


def test_rotated_protocol_is_invariant_to_reference_rotation_order():
    """A query that equals a reference at 90 degrees scores that reference as 1 under rotated_refs, not under upright_refs."""
    R, angles, ref_types, types = gallery(seed=3)
    q = R[1:2].copy()                                         # reference 0 at angle index 1 (90 degrees)
    rot = views.r12b_view(q, R, angles, ref_types, types, "rotated_refs")
    up = views.r12b_view(q, R, angles, ref_types, types, "upright_refs")
    assert rot[0, types.index(ref_types[0])] == pytest.approx(1.0, abs=1e-5) and up[0].max() < 0.999


def test_rrf_matches_frozen_script_and_r14_rows():
    s3 = load_script("retrieval_stage3")
    types = ["a", "b", "c", "d"]
    ra, rb = ["b", "a", "d", "c"], ["a", "c", "b"]
    assert np.array_equal(views.rrf(ra, rb, types, 60), s3.rrf(ra, rb, types, 60))
    rows = views.r14_rows([{"sample_id": "x", "ranking": ra}], [{"sample_id": "x", "ranking": rb}], types)
    assert rows[0]["ranking"][0] == "a" and len(rows[0]["ranking"]) == 4
    with pytest.raises(ValueError):
        views.r14_rows([{"sample_id": "x", "ranking": ra}], [{"sample_id": "y", "ranking": rb}], types)


def test_feature_cache_key_scheme_matches_frozen_cache(tmp_path):
    mg = load_script("retrieval_mg")
    key = {"encoder": "siglip2", "cfg": {"a": 1}, "images": "h"}
    fc = FeatureCache(tmp_path / "own", [])
    V, meta = fc.get("siglip2_hospi_q", key, lambda: (np.ones((2, 3), np.float32), {"what": "t"}))
    assert meta["cache_hit"] is None
    W, m2 = mg.Cache(tmp_path / "other", [tmp_path / "own"]).get("siglip2_hospi_q", key, lambda: (_ for _ in ()).throw(AssertionError("rebuilt")))
    assert np.array_equal(V, W) and m2["cache_hit"]
    with pytest.raises(SystemExit):
        FeatureCache(None, [tmp_path / "own"]).get("missing", key)


# ------------------------------------------------------------------------------------------------ phase 2: evaluator
def test_eval_metrics_units_and_sign_flip():
    tax, m = mini_tax(), mini_mapping()
    l1map = ht.eval_l1_map(tax, m)
    rows = {"s1": {"sample_id": "s1", "canonical_type_id": "type:a", "canonical_l1": "Forceps", "image_sha256": "h1"},
            "s2": {"sample_id": "s2", "canonical_type_id": "type:b", "canonical_l1": "Retractors", "image_sha256": "h1"},
            "s3": {"sample_id": "s3", "canonical_type_id": "type:c", "canonical_l1": "Elevators", "image_sha256": "h3"}}
    gtl = {s: E.gt_label(r, tax, l1map) for s, r in rows.items()}
    rk = {"s1": ["type:a", "type:b", "type:c"], "s2": ["type:a", "type:b", "type:c"], "s3": ["type:b", "type:a", "type:c"]}
    out = E.population(sorted(rows), rk, gtl, tax, l1map, {"s1": "f1", "s2": "f2", "s3": "f2"})
    assert out["L2_acc"] == pytest.approx(1 / 3, abs=1e-6) and out["eval_type"]["R@1"] == out["L2_acc"]
    assert out["eval_type"]["MRR"] == pytest.approx((1 + 0.5 + 1 / 3) / 3, abs=1e-6) and out["folder_macro_L2_acc"] == pytest.approx(0.5)
    assert E.unique_ids(list(rows.values())) == ["s1", "s3"]
    with pytest.raises(SystemExit):
        E.gt_label({**rows["s3"], "canonical_l1": "Forceps"}, tax, l1map)
    assert E.sign_flip([0.1] * 5)["p"] == pytest.approx(2 / 32)
    mc = E.sign_flip([0.1] * 25, n_perm=20000)
    assert mc["method"].startswith("monte_carlo") and mc["p"] < 0.001
    c = E.compare([0, 0, 1, 1], [1, 1, 1, 0], ["f1", "f1", "f2", "f2"], ["a", "a", "b", "b"], 200, 0)
    assert c["diff"] == pytest.approx(0.25) and (c["gained"], c["lost"]) == (2, 1) and c["n_folders"] == 2


def synthetic_phase2(tmp_path: Path, mode: str = "run"):
    """Protocol, mapping, taxonomy, manifests, freeze, phase-0 summary and a run directory, all synthetic."""
    tax = {"version": "bp1_taxonomy_v1", "types": mini_tax()["types"], "eval_type": {t: t for t in ("type:a", "type:b", "type:c")},
           "merged_eval_types": [], "dev_seen_types": ["type:a"], "classes": {}}
    write_json(tmp_path / "tax.json", tax)
    m = mini_mapping()
    m["status"] = "approved"
    (tmp_path / "mapping.yaml").write_text(yaml.safe_dump(m), encoding="utf-8")
    man, rep = tmp_path / "man", tmp_path / "rep"
    rows = []
    for i, (t, l1, g, sp) in enumerate([("type:a", "Forceps", "G1", "General_Surgery")] * 3 + [("type:b", "Retractors", "G2", "Orthopaedics")] * 3
                                       + [("type:c", "Elevators", "G2", "General_Surgery")] * 2):
        rows.append({"sample_id": f"s{i}", "image_path": f"x/{i}.jpg", "canonical_type_id": t, "canonical_l1": l1, "canonical_l2": t, "raw_label": t,
                     "experiment_group": g, "speciality": sp, "collection_group_id": f"f{i % 4}", "image_sha256": f"h{i}", "type_in_hospi_pilot": i % 2 == 0})
    write_jsonl(man / "hospi_g1.jsonl", [r for r in rows if r["experiment_group"] == "G1"])
    write_jsonl(man / "hospi_g2.jsonl", [r for r in rows if r["experiment_group"] == "G2"])
    write_json(man / "hospi_freeze.json", {"approved": True, "inputs": {"frozen_taxonomy": {"sha256": sha256_file(tmp_path / "tax.json")},
                                                                         "mapping_table": {"sha256": sha256_file(tmp_path / "mapping.yaml")}},
                                            "outputs": {fn: sha256_file(man / fn) for fn in ("hospi_g1.jsonl", "hospi_g2.jsonl")}})
    cov = {"eligible_L2_types": 3, "kb_covered_L2_types": 3, "type_coverage": 1.0, "eligible_images": 8, "kb_covered_images": 8, "image_coverage": 1.0}
    write_json(rep / "hospi_phase0_summary.json", {"coverage": {"total": cov, "General_Surgery": cov, "Orthopaedics": cov}, "groups": {}})
    proto = {"dataset": {"root": str(tmp_path / "data")}, "outputs": {"manifests": str(man), "reports": str(rep)},
             "taxonomy": {"mapping_table": str(tmp_path / "mapping.yaml"), "frozen_taxonomy": str(tmp_path / "tax.json")}}
    (tmp_path / "proto.yaml").write_text(yaml.safe_dump(proto), encoding="utf-8")
    run = tmp_path / "run"
    rng = np.random.default_rng(0)
    meths = {}
    for mth in ("H01", "H02", "H03", "H04"):
        rs = []
        for r in rows:
            order = ["type:a", "type:b", "type:c"]
            rng.shuffle(order)
            if mth == "H04":
                order = [r["canonical_type_id"]] + [t for t in order if t != r["canonical_type_id"]]
            rs.append({"sample_id": r["sample_id"], "ranking": order})
        write_jsonl(run / mth / "rankings.jsonl", rs)
        meths[mth] = {"sha256": sha256_file(run / mth / "rankings.jsonl")}
    write_json(run / "manifest.json", {"mode": mode, "created_at": "t", "git": {}, "timing": {}, "methods": meths,
                                       "freeze_gate": {"approved": mode == "run", "freeze_sha256": sha256_file(man / "hospi_freeze.json"),
                                                       "folder_labels_only": True}})
    return tmp_path / "proto.yaml", run, rep


def test_eval_script_end_to_end_synthetic(tmp_path, monkeypatch):
    ev = load_script("eval_hospi_retrieval")
    proto, run, rep = synthetic_phase2(tmp_path)
    monkeypatch.setattr("sys.argv", ["eval", "--protocol", str(proto), "--run", str(run), "--report", str(rep / "out"), "--no-html"])
    assert ev.main() == 0
    r = read_json(rep / "out.json")
    assert r["results"]["G1+G2"]["all"]["H04"]["L2_acc"] == 1.0 and r["results"]["G1"]["all"]["H04"]["n"] == 3
    assert set(r["paired"]["G1+G2"]["comparisons"]) == {"H04 - H02", "H04 - H03", "H04 - H01"}
    assert all("p_holm" in c for c in r["paired"]["G1+G2"]["comparisons"].values())
    md = (rep / "out.md").read_text()
    assert "Table B" in md and "Table E" in md and "SurgIR-R" in md
    assert (rep / "out.csv").read_text().startswith("population,unit,method")


def test_eval_script_exclusion_list(tmp_path, monkeypatch):
    ev = load_script("eval_hospi_retrieval")
    proto, run, rep = synthetic_phase2(tmp_path)
    ex = tmp_path / "ex.json"
    write_json(ex, {"version": "t", "criterion": "multi", "excluded": [{"sample_id": "s0", "reason": "multiple_instruments"},
                                                                       {"sample_id": "s5", "reason": "multiple_instruments"}]})
    monkeypatch.setattr("sys.argv", ["eval", "--protocol", str(proto), "--run", str(run), "--report", str(rep / "amended"), "--no-html",
                                     "--exclude", str(ex)])
    assert ev.main() == 0
    r = read_json(rep / "amended.json")
    assert r["n_images"] == 6 and r["amendment"]["n_excluded"] == 2 and r["results"]["G1"]["all"]["H04"]["n"] == 2
    assert "Amendment" in (rep / "amended.md").read_text()
    write_json(ex, {"excluded": [{"sample_id": "nope"}]})
    with pytest.raises(SystemExit, match="not G1"):
        ev.main()


def test_eval_script_refuses_smoke_runs(tmp_path, monkeypatch):
    ev = load_script("eval_hospi_retrieval")
    proto, run, rep = synthetic_phase2(tmp_path, mode="smoke")
    monkeypatch.setattr("sys.argv", ["eval", "--protocol", str(proto), "--run", str(run), "--report", str(rep / "out"), "--no-html"])
    with pytest.raises(SystemExit, match="smoke"):
        ev.main()


# ------------------------------------------------------------------------------------------------ phase 0 scripts end to end
def test_audit_and_build_scripts_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("imagehash")
    if not TAX.exists():
        pytest.skip("frozen taxonomy not available (local data)")
    data = tmp_path / "HOSPI"
    jpeg(data / "General_Surgery/General_Major/Allis_Tissue_Forceps/Allis_Tissue_Forceps1.jpg", 1)
    jpeg(data / "General_Surgery/General_Major/Allis_Tissue_Forceps/Allis_Tissue_Forceps2.jpg", 2)
    jpeg(data / "General_Surgery/General_Major/38_Deaver_Retractor/38_Deaver_Retractor1.jpg", 3)
    jpeg(data / "General_Surgery/General_Major/IMG_1.jpg", 4)
    jpeg(data / "Orthopaedics/Hoffman_Compact/drill-bit-2mm/drill-bit-2mm1.jpg", 5)
    jpeg(data / "Orthopaedics/Hoffman_Compact/wrench/wrench1.jpg", 5)              # byte-identical to the drill bit: label conflict
    jpeg(data / "Orthopaedics/Hoffman_Compact/connecting-rods/connecting-rods1.jpg", 6)
    jpeg(tmp_path / "kb/x.jpg", 7)
    pilot = tmp_path / "pilot.jsonl"
    write_jsonl(pilot, [{"path": "SurgIR_Bench/HOSPI/General_Surgery/General_Major/Allis_Tissue_Forceps/Allis_Tissue_Forceps2.jpg"}])
    m = yaml.safe_load(open(MAPPING, encoding="utf-8"))
    m["folders"] = [f for f in m["folders"] if f["path"] in ("General_Surgery/General_Major", "General_Surgery/General_Major/Allis_Tissue_Forceps",
                                                             "General_Surgery/General_Major/38_Deaver_Retractor")]
    (tmp_path / "mapping.yaml").write_text(yaml.safe_dump(m), encoding="utf-8")
    proto = {"dataset": {"root": str(data)}, "audit": {"hash_bits": 64, "near_duplicate_max_hamming": 4, "cross_dataset_max_hamming": 4,
             "comparison_sets": {"kb_v1_images": str(tmp_path / "kb"), "kb_later_versions": str(tmp_path / "kb2"), "fineg_kb_v1_references": str(tmp_path / "kb3"),
                                 "ufg_sic": str(tmp_path / "ufg")},
             "previous_exposure": {"pilot_predictions": [str(pilot)], "text_search_roots": [str(tmp_path / "kb")], "text_search_patterns": ["hospitools"]}},
             "taxonomy": {"mapping_table": str(tmp_path / "mapping.yaml"), "frozen_taxonomy": str(TAX), "image_exclusions": str(tmp_path / "ex.json")},
             "outputs": {"manifests": str(tmp_path / "man"), "audit_cache": str(tmp_path / "cache"), "reports": str(tmp_path / "rep")}}
    (tmp_path / "proto.yaml").write_text(yaml.safe_dump(proto), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["audit", "--protocol", str(tmp_path / "proto.yaml"), "--workers", "1"])
    assert load_script("audit_hospi_dataset").main() == 0
    monkeypatch.setattr("sys.argv", ["build", "--protocol", str(tmp_path / "proto.yaml")])
    assert load_script("build_hospi_taxonomy").main() == 0
    inv = {r["image_path"].rsplit("/", 1)[-1]: r for r in read_jsonl(tmp_path / "man/hospi_inventory.jsonl")}
    assert inv["Allis_Tissue_Forceps1.jpg"]["experiment_group"] == "G1" and inv["38_Deaver_Retractor1.jpg"]["experiment_group"] == "G2"
    assert inv["Allis_Tissue_Forceps2.jpg"]["exclusion_reason"].startswith("previously_exposed")
    assert inv["drill-bit-2mm1.jpg"]["exclusion_reason"].startswith("label_conflict") and inv["wrench1.jpg"]["experiment_group"] == "Excluded"
    assert inv["IMG_1.jpg"]["experiment_group"] == "Excluded" and inv["connecting-rods1.jpg"]["object_kind"] == "fixation_component"
    infer = read_jsonl(tmp_path / "man/hospi_inference_g12.jsonl")
    assert len(infer) == 2 and all(set(r) == set(hospi.INFERENCE_FIELDS) for r in infer)
    fr = read_json(tmp_path / "man/hospi_freeze.json")
    assert fr["approved"] is (m["status"] == "approved") and fr["image_review_done"] is False
    assert (tmp_path / "rep/hospi_phase0_mapping_review.html").exists() and (tmp_path / "rep/hospi_phase0_data_audit.md").exists()


# ------------------------------------------------------------------------------------------------ local regression
@pytest.mark.skipif(not (BENCH / "retrieval/view_ablation_test_v2/manifest.json").exists(), reason="local phase-1 outputs not available")
def test_view_ablation_regression_gates_recorded():
    man = read_json(BENCH / "retrieval/view_ablation_test_v2/manifest.json")
    assert man["ground_truth_read"] is False and all(g["identical"] for g in man["regression_gates"].values())
    assert {"V03 = B13", "V06 = B14", "V09 = B15", "D03 = B12 (R2)", "KB v1 hash unchanged"} <= set(man["regression_gates"])
    for c, info in man["conditions"].items():
        assert sha256_file(BENCH / "retrieval/view_ablation_test_v2" / c / "rankings.jsonl") == info["sha256"]

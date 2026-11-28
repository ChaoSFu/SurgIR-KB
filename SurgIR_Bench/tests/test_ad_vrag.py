"""E4 AD-VRAG: evidence package, candidate ranking, trigger, observation parsing, runner paths, controls,
isolation, integrity and resume (offline: mock VLM, mock part encoder, synthetic SurgIR-KB world)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from conftest import BENCH, make_args, mock_cfg

from surgir_bench.common import load_yaml, read_json, read_jsonl, write_jsonl
from surgir_bench.knowledge.e4_kb import build_e4_kb, load_e4_kb, norm_type, pair_key
from surgir_bench.knowledge.fineg_kb import build_fineg_kb
from surgir_bench.methods.ad_vrag import check_bbox, parse_observations
from surgir_bench.retrieval.candidates import rank_types
from surgir_bench.retrieval.part_encoder import MockPartEncoder, make_part_encoder
from surgir_bench.retrieval.visual import load_fineg_kb

KB_ROOT = BENCH.parent
TYPES = {"type:kelly_hemostatic_forceps": ("Kelly Hemostatic Forceps", "hemostatic_forceps", "Hemostatic Forceps", ["Kelly Clamp"]),
         "type:crile_hemostatic_forceps": ("Crile Hemostatic Forceps", "hemostatic_forceps", "Hemostatic Forceps", []),
         "type:mayo_scissors": ("Mayo Dissecting Scissors", "scissors", "Scissors", []),
         "type:metzenbaum_scissors": ("Metzenbaum Dissecting Scissors", "scissors", "Scissors", ["Metzenbaum Scissors"]),
         "type:army_navy": ("Army-Navy Retractor", "retractors_handheld", "Hand-held Retractors", [])}
OBS_RULE = "Inspect the instrument for the features listed below"


def _img(path: Path, colour):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 40), colour).save(path)


def _fact(fid, pid, attr, value, conflicts=()):
    return {"fact_id": fid, "product_id": pid, "attribute": attr, "value": value, "conflicts_with": list(conflicts), "source_ref_id": "src:x"}


@pytest.fixture
def world(tmp_path) -> Path:
    """Synthetic SurgIR-KB: 5 types, Kelly/Crile card with one usable attribute (serration_extent) and scale /
    one-sided / overlapping attributes; Mayo/Metzenbaum card without differences; part images incl. bad rows."""
    root = tmp_path / "kb"
    rng = np.random.default_rng(0)
    rows, vecs = [], []
    for k, t in enumerate(TYPES):
        centre = rng.normal(size=16)
        for i in range(2):
            iid = f"img:{t.split(':')[1][:5]}{i}"
            rows.append({"view_id": iid, "image_id": iid, "local_path": f"data/images/{iid[4:]}.png", "type_ids": [t], "product_ids": [f"sklar:{iid[4:]}"],
                         "modality": "photo", "source_type": "official_web_image", "near_duplicate_of": []})
            vecs.append(centre + 0.05 * rng.normal(size=16))
            _img(root / rows[-1]["local_path"], (40 * k, 20 * i, 100))
    V = np.asarray(vecs, dtype=np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    vis = root / "data/processed/vision"
    vis.mkdir(parents=True)
    write_jsonl(vis / "global_rows.jsonl", rows)
    np.save(vis / "global_vectors.npy", V)
    (vis / "meta.json").write_text(json.dumps({"model_id": "test-encoder", "revision": "r0", "image_size": 448,
                                               "preprocess_version": "pad_square_bgmedian_v1", "feature": "cls+meanpatch"}))
    kc = root / "data/knowledge_cards"
    kc.mkdir(parents=True)
    write_jsonl(kc / "instrument_type_cards.jsonl", [
        {"instrument_type_id": t, "canonical_name": n, "aliases": al, "family": f, "family_name": fn, "specialties": [], "observed_names": [],
         "common_attributes": [], "variable_attributes": [], "manufacturer_specific_attributes": []} for t, (n, f, fn, al) in TYPES.items()])
    K, C = "type:kelly_hemostatic_forceps", "type:crile_hemostatic_forceps"
    write_jsonl(kc / "discriminative_cards.jsonl", [
        {"discrimination_id": "disc:kc", "level": "type_vs_type", "candidate_type_ids": [C, K], "unresolved_ambiguities": [],
         "discriminative_attributes": [
             {"attribute_id": "dattr:1", "attribute": "serration_extent", "part": "jaws", "comparison": "different",
              "candidate_values": [{"candidate": C, "values": ["full_jaw"], "fact_ids": ["f:c1"], "n_products_documented": 1, "n_products": 2},
                                   {"candidate": K, "values": ["half_of_jaw"], "fact_ids": ["f:k1", "f:k_missing"], "n_products_documented": 1, "n_products": 4}],
              "observation_requirements": [{"requirement": "entire jaw length visible", "rule_id": "obs.ext.1"}]},
             {"attribute_id": "dattr:2", "attribute": "overall_length", "part": "whole_instrument", "comparison": "different",
              "candidate_values": [{"candidate": C, "values": [140], "fact_ids": ["f:c2"]}, {"candidate": K, "values": [160], "fact_ids": ["f:k2"]}],
              "measurement_caveat": "Size-only distinctions are not decidable from a single unscaled image"},
             {"attribute_id": "dattr:3", "attribute": "jaw_surface", "part": "jaws", "comparison": "different",
              "candidate_values": [{"candidate": C, "values": ["serrated"], "fact_ids": ["f:c3"]}, {"candidate": K, "values": ["smooth"], "fact_ids": ["f:k3c"]}]},
             {"attribute_id": "dattr:4", "attribute": "curvature", "part": "jaws", "comparison": "different",
              "candidate_values": [{"candidate": C, "values": ["curved"], "fact_ids": ["f:c4"]}, {"candidate": K, "values": ["curved", "straight"], "fact_ids": ["f:k4", "f:k5"]}]}]},
        {"discrimination_id": "disc:mm", "level": "type_vs_type", "candidate_type_ids": ["type:mayo_scissors", "type:metzenbaum_scissors"],
         "discriminative_attributes": []},
        {"discrimination_id": "disc:v", "level": "variant_vs_variant", "candidate_type_ids": [K, K], "discriminative_attributes": []}])
    proc = root / "data/processed"
    write_jsonl(proc / "facts.jsonl", [
        _fact("f:c1", "sklar:crile0", "serration_extent", "full_jaw"), _fact("f:k1", "sklar:kelly0", "serration_extent", "half_of_jaw"),
        _fact("f:c2", "sklar:crile0", "overall_length", 140.0), _fact("f:k2", "sklar:kelly0", "overall_length", 160.0),
        _fact("f:c3", "sklar:crile0", "jaw_surface", "serrated"), _fact("f:k3c", "sklar:kelly1", "jaw_surface", "smooth", conflicts=["f:other"]),
        _fact("f:c4", "sklar:crile0", "curvature", "curved"), _fact("f:k4", "sklar:kelly0", "curvature", "curved"),
        _fact("f:k5", "sklar:kelly1", "curvature", "straight")])
    (root / "configs").mkdir()
    shutil.copy(KB_ROOT / "configs/observability.yaml", root / "configs/observability.yaml")
    parts = [("img:pk0", [K], ["jaws"], ["sklar:kelly0"], (200, 0, 0)), ("img:pk1", [K], ["blades"], ["sklar:kelly1"], (0, 200, 0)),
             ("img:pc0", [C], ["jaws"], ["sklar:crile0"], (10, 10, 200)), ("img:pmulti", [K, C], ["jaws"], ["sklar:kelly0"], (5, 5, 5)),
             ("img:pnone", [], ["jaws"], ["sklar:x"], (9, 9, 9)), ("img:pbad", [C], ["jaws"], ["sklar:crile0"], (7, 7, 7))]
    prow, links = [], []
    for iid, ts, pn, pids, col in parts:
        lp = f"data/images/parts/{iid[4:]}.png"
        _img(root / lp, col)
        prow.append({"view_id": iid, "image_id": iid, "local_path": lp, "type_ids": ts, "part_names": pn, "product_ids": pids,
                     "modality": "photo", "image_role": "part_photo", "source_type": "official_web_rendition", "sha256": "x"})
        for t in ts or ["type:x"]:
            links.append({"reference_image_id": iid, "product_id": pids[0],
                          "instrument_type_id": ("type.army_navy" if iid == "img:pbad" else t.replace("type:", "type."))})
    from PIL import Image
    pv = MockPartEncoder.encode([Image.open(root / r["local_path"]) for r in prow])
    write_jsonl(vis / "part_rows.jsonl", prow)
    np.save(vis / "part_vectors.npy", pv)
    tk = root / "data/text_knowledge"
    tk.mkdir(parents=True)
    write_jsonl(tk / "image_text_links.jsonl", links)
    return root


def _pkgs(world: Path, tmp_path: Path):
    fineg, e4 = tmp_path / "fineg", tmp_path / "e4kb"
    if not (fineg / "fineg_kb_manifest.json").exists():
        build_fineg_kb(world, fineg, k=2, seed=42)
        build_e4_kb(world, e4)
    return fineg, e4


def _qvec(built, fineg: Path, out: Path):
    """Kelly-class samples: top view ~ Kelly, side view ~ Crile (same family -> trigger); Metz: Mayo / Metzenbaum;
    others: Army-Navy. Written like scripts/retrieve_fineg.py's cache."""
    kb = load_fineg_kb(fineg)
    qs = read_jsonl(built.benchmark / "questions.jsonl")
    bm = read_json(built.benchmark / "benchmark_manifest.json")
    rep = {}
    for r, v in zip(kb.reps, kb.vectors):
        rep.setdefault(r["type_id"], v)
    rng = np.random.default_rng(5)
    top, side = [], []
    for q in qs:
        p = q["images"][0]["path"]
        a, b = (("type:kelly_hemostatic_forceps", "type:crile_hemostatic_forceps") if "KELLY" in p else
                ("type:mayo_scissors", "type:metzenbaum_scissors") if "METZ" in p else ("type:army_navy", "type:army_navy"))
        for lst, t in ((top, a), (side, b)):
            v = rep[t] + 0.01 * rng.normal(size=rep[t].shape)
            lst.append(v / np.linalg.norm(v))
    np.savez(out, topCam=np.asarray(top, np.float32), sideView=np.asarray(side, np.float32), sample_ids=np.array([q["sample_id"] for q in qs]),
             questions_sha256=np.array(bm["files"]["questions.jsonl"]["sha256"]), encoder=np.array(json.dumps(kb.manifest["encoder"], sort_keys=True)))
    return out


OBS_OK = '{"observations": [{"feature": 1, "image": 2, "bbox": [100, 100, 900, 800], "visible": true, "issues": [], "value": "half_of_jaw"}]}'


def _cfg(built, world, tmp_path, obs=OBS_OK, answers=None, fail_first=0, **ad):
    fineg, e4 = _pkgs(world, tmp_path)
    qv = tmp_path / "qv.npz"
    if not qv.exists():
        _qvec(built, fineg, qv)
    cfg = mock_cfg(built, tmp_path / "res", responses=answers or ['{"L1": "Clamps", "L2": "Kelly Clamp", "L3": "Curved"}'], fail_first=fail_first,
                   prompt_rules=[{"contains": OBS_RULE, "responses": [obs]},
                                 {"contains": "Describe the visible features", "responses": ['{"overall_shape": "ring handles", "tip": "blunt"}']}])
    cfg["experiment"].update(id="E4", method="ad_vrag", prompt=str(BENCH / "prompts/e4_answer_v1.yaml"), prompt_version="ad_vrag_v1")
    cfg["ad_vrag"] = {"fineg_knowledge_root": str(fineg), "query_vectors": str(qv), "e4_knowledge_root": str(e4),
                      "observe_prompt": str(BENCH / "prompts/e4_observe_v1.yaml"), "part_encoder": {"backend": "mock"},
                      "trigger": {"policy": "adaptive", "view_disagreement": False, "cosine_margin_below": None, "same_family_top2": True}, **ad}
    cfg["knowledge_base_root"] = str(KB_ROOT)
    return cfg


def _run(cfg, **args):
    from surgir_bench.runner import Runner
    r = Runner(cfg, make_args(**args))
    r.prepare()
    return r, r.run()


def _by_class(built, d):
    qs = {q["sample_id"]: q["images"][0]["path"] for q in read_jsonl(built.benchmark / "questions.jsonl")}
    return {s: r for s, r in ((r["sample_id"], r) for r in read_jsonl(d / "predictions.jsonl"))}, qs


# ---------------------------------------------------------------------------------------------- package
def test_e4_package_eligibility_namespaces_and_integrity(world, tmp_path):
    out = tmp_path / "e4kb"
    m = build_e4_kb(world, out)
    e4 = load_e4_kb(out)
    kc = e4.pairs[pair_key("type:kelly_hemostatic_forceps", "type:crile_hemostatic_forceps")]
    assert [a["attribute"] for a in kc["attributes"]] == ["serration_extent"]
    reasons = {x["attribute"]: x["reason"] for x in kc["excluded_attributes"]}
    assert reasons == {"overall_length": "needs_metric_scale", "jaw_surface": "one_sided_after_fact_check", "curvature": "values_overlap"}
    k_side = next(c for c in kc["attributes"][0]["candidates"] if c["type_id"] == "type:kelly_hemostatic_forceps")
    assert k_side["fact_ids"] == ["f:k1"] and k_side["n_fact_ids_missing"] == 1 and k_side["manufacturers"] == ["Sklar"]
    assert e4.pairs[pair_key("type:mayo_scissors", "type:metzenbaum_scissors")]["attributes"] == []
    assert e4.vocab["serration_extent"] == ["full_jaw", "half_of_jaw"]
    assert {r["image_id"] for r in e4.part_refs} == {"img:pk0", "img:pk1", "img:pc0"}
    assert m["counts"]["part_rows_skipped"] == {"multi_type": 1, "no_type": 1, "link_not_verified": 1}
    assert next(r for r in e4.part_refs if r["image_id"] == "img:pk0")["documents_attributes"] == ["serration_extent"]
    assert norm_type("type.kelly") == norm_type("type:kelly") == "type:kelly"
    (out / "pair_evidence.jsonl").write_text((out / "pair_evidence.jsonl").read_text() + "\n")
    with pytest.raises(RuntimeError, match="does not match"):
        load_e4_kb(out)


def test_real_e4_package_regressions():
    root = BENCH / "knowledge/e4_kb_v1"
    if not (root / "e4_kb_manifest.json").exists():
        pytest.skip("real E4 package not built here (scripts/build_e4_kb.py)")
    e4 = load_e4_kb(root)
    kc = e4.pairs[pair_key("type:kelly_hemostatic_forceps", "type:crile_hemostatic_forceps")]
    assert "serration_extent" in {a["attribute"] for a in kc["attributes"]}
    assert e4.pairs[pair_key("type:mayo_scissors", "type:metzenbaum_scissors")]["attributes"] == []
    sizes = {"overall_length", "jaw_or_blade_width", "jaw_or_blade_depth", "tip_width", "pattern_weight", "figure_size", "gauge", "teeth_size"}
    assert not sizes & {a["attribute"] for p in e4.pairs.values() for a in p["attributes"]}


# ---------------------------------------------------------------------------------------------- ranking / parsing
def test_rank_types_views_fusion_and_stable_ties():
    V = np.eye(4, dtype=np.float32)
    types = ["type:b", "type:a", "type:c", "type:c"]
    q_top, q_side = np.array([1, 1, 0, 0], np.float32), np.array([0, 0, 1, 0], np.float32)
    rk = rank_types(q_top, q_side, V, types, "mean")
    assert [e["type_id"] for e in rk["fused"]][:2] == ["type:a", "type:b"]          # tie (0.5 / 0.5) broken by type id
    assert rk["view_top1"] == {"top": "type:a", "side": "type:c"} and rk["cosine_margin"] == 0.0
    rr = rank_types(q_top, q_side, V, types, "rank")
    assert len({e["type_id"] for e in rr["fused"]}) == 3 and rr["fusion"] == "rank"
    with pytest.raises(ValueError):
        rank_types(q_top, q_side, V, types, "max")


def test_observation_parsing_branches():
    feats = [{"attribute": a, "vocab_norm": {"full_jaw", "half_of_jaw"}} for a in "abcdefghi"]
    obs = [{"feature": 1, "image": 2, "bbox": [100, 100, 500, 500], "visible": True, "issues": [], "value": "Full_Jaw"},
           {"feature": 2, "image": 1, "bbox": [100, 100, 500, 500], "visible": False, "issues": [], "value": "full_jaw"},
           {"feature": 3, "image": 1, "bbox": [100, 100, 500, 500], "visible": True, "issues": ["reflection"], "value": "full_jaw"},
           {"feature": 4, "image": 1, "bbox": [100, 100, 500, 500], "visible": True, "issues": [], "value": "cannot_determine"},
           {"feature": 5, "image": 1, "bbox": [100, 100, 500, 500], "visible": True, "issues": [], "value": "120 mm"},
           {"feature": 6, "image": 3, "bbox": [100, 100, 500, 500], "visible": True, "issues": [], "value": "full_jaw"},
           {"feature": 7, "image": 1, "bbox": [500, 100, 100, 1200], "visible": "true", "issues": "none", "value": "full_jaw"},
           {"feature": 8, "image": 1, "bbox": [100, 100, 101, 101], "visible": True, "issues": [], "value": "full_jaw"}]
    entries, js = parse_observations("```json\n" + json.dumps({"observations": obs}) + "\n```", feats, 1000, 0.0005)
    assert js == "ok"
    assert [e["status"] for e in entries] == ["observed", "not_visible", "issue:reflection", "not_determined", "invalid_value",
                                              "invalid_view", "invalid_bbox", "bbox_too_small", "missing"]
    assert entries[0]["value"] == "full_jaw" and entries[0]["bbox"] == [0.1, 0.1, 0.5, 0.5] and entries[0]["image"] == 2
    e, js = parse_observations("no json here", feats[:1], 1000, 0.0005)
    assert js == "no_json" and e[0]["status"] == "missing"
    assert check_bbox([0, 0, 1000, 1000], 1000, 0.1) == ([0.0, 0.0, 1.0, 1.0], None)


# ---------------------------------------------------------------------------------------------- runner paths
def test_e4_evidence_path_isolation_and_diagnostics(built, world, tmp_path):
    cfg = _cfg(built, world, tmp_path)
    gt_file = built.benchmark / "ground_truth.jsonl"
    hidden = tmp_path / "gt_hidden.jsonl"
    gt_file.rename(hidden)
    try:
        r, d = _run(cfg, no_eval=True)
    finally:
        hidden.rename(gt_file)
    recs, paths = _by_class(built, d)
    kelly = [s for s, p in paths.items() if "KELLY" in p and s in recs]
    metz = [s for s, p in paths.items() if "METZ" in p and s in recs]
    assert kelly and metz
    for s in kelly:
        t = recs[s]["ad_vrag"]
        assert t["path"] == "evidence" and t["n_calls"] == 2 and t["shown_attributes"] == ["serration_extent"]
        assert t["trigger"]["conditions"]["same_family_top2"] and t["fallback_reason"] is None
        assert t["observations"][0]["status"] == "observed" and t["support"]["type:kelly_hemostatic_forceps"] == 1
    for s in metz:
        t = recs[s]["ad_vrag"]
        assert t["path"] == "global" and t["n_calls"] == 1 and t["fallback_reason"] == "no_usable_attribute"
    gt = read_jsonl(gt_file)
    forbidden = {g["original_label"] for g in gt} | {g["sample_id"] for g in gt} | {"fgvc12", ".png", "topCam/", "sideView/", "Kelly Clamp"}
    observe = [c for c in r.client.received if OBS_RULE in c["prompt"]]
    assert len(observe) == len(kelly)
    for c in observe:                                    # first call: query images only, no candidate information
        assert c["n_images"] == 2 and c["layout"] == ["image", "image", "text"]
        for w in ("Kelly", "Crile", "Candidate", "catalogue", "Sklar"):
            assert w not in c["prompt"]
        assert "Possible values: full_jaw" in c["prompt"]
    answers = [c for c in r.client.received if OBS_RULE not in c["prompt"]]
    assert len(answers) == len(recs)
    for c in r.client.received:
        for w in forbidden:
            assert w not in c["prompt"]
        for im in c["image_attrs"]:
            assert im["info"] == {} and not im["filename"]
    ev = [c for c in answers if "Documented differences" in c["prompt"]]
    assert len(ev) == len(kelly) and all("half_of_jaw" in c["prompt"] and "(seen in Query Image 2)" in c["prompt"] for c in ev)
    assert all(c["n_images"] == 2 + 5 for c in answers)                  # card mode: no part images
    assert ev[0]["prompt"].rstrip().endswith("}")
    meta = read_json(d / "experiment_metadata.json")
    assert meta["method"] == "ad_vrag" and meta["ad_vrag"]["mode_label"].startswith("card mode") and meta["method_params"]["candidates_k"] == 5
    from surgir_bench.evaluation.evaluate import evaluate_run
    m = evaluate_run(d, built.benchmark, Path(cfg["evaluation"]["aliases"]))
    rd = m["retrieval_diagnostics"]
    assert rd["samples_with_trace"] == len(recs) and rd["paths"]["evidence"] == len(kelly)
    assert set(rd["evidence_funnel"]) >= {"mappable", "kb_has_reference", "pool_hit", "card_available", "feature_observed", "final_L2_correct"}
    assert rd["calls_per_sample"]["two_calls"] == len(kelly)
    assert "## 12. E4 AD-VRAG diagnostics" in (d / "report.md").read_text()


@pytest.mark.parametrize("obs,status", [
    ('{"observations": [{"feature": 1, "image": 1, "bbox": [0, 0, 10, 10], "visible": false, "issues": [], "value": "cannot_determine"}]}', "not_visible"),
    ('{"observations": [{"feature": 1, "image": 1, "bbox": [900, 0, 100, 10], "visible": true, "issues": [], "value": "full_jaw"}]}', "invalid_bbox"),
    ('{"observations": [{"feature": 1, "image": 1, "bbox": [0, 0, 500, 500], "visible": true, "issues": ["occluded"], "value": "full_jaw"}]}', "issue:occluded"),
    ("I cannot tell.", "missing")])
def test_unobservable_evidence_falls_back_to_global_answer(built, world, tmp_path, obs, status):
    r, d = _run(_cfg(built, world, tmp_path, obs=obs), no_eval=True)
    recs, paths = _by_class(built, d)
    for s, p in paths.items():
        if "KELLY" in p and s in recs:
            t = recs[s]["ad_vrag"]
            assert t["path"] == "observed_no_evidence" and t["n_calls"] == 2 and t["fallback_reason"] == "no_observable_evidence"
            assert t["observations"][0]["status"] == status
    assert not [c for c in r.client.received if "Documented differences" in c["prompt"]]


def test_cards_parts_crops_and_same_part_references(built, world, tmp_path):
    r, d = _run(_cfg(built, world, tmp_path, evidence="cards_parts", save_crops=True), no_eval=True)
    recs, paths = _by_class(built, d)
    s = next(s for s, p in paths.items() if "KELLY" in p and s in recs)
    t = recs[s]["ad_vrag"]
    c = t["crops"]["serration_extent"]
    assert c["status"] == "ok" and c["view"] == "sideView" and c["crop_box_px"][2] > c["crop_box_px"][0] and (d / c["file"]).exists()
    refs = c["part_references"]
    assert refs["type:kelly_hemostatic_forceps"]["image_id"] == "img:pk0"      # the product that documents the attribute
    assert refs["type:kelly_hemostatic_forceps"]["documents_attribute"] is True
    assert refs["type:crile_hemostatic_forceps"]["image_id"] == "img:pc0" and refs["type:crile_hemostatic_forceps"]["n_compatible"] == 1
    assert [x["view"] for x in recs[s]["images_sent"]].count("part_reference") == 2
    assert t["part_encoder_selfcheck"]["min_cosine"] == pytest.approx(1.0)
    call = next(x for x in r.client.received if "Official close-ups of the jaws" in x["prompt"])
    assert call["n_images"] == 2 + 5 + 2
    m = r.method
    assert m.part_references(np.ones(48, np.float32) / np.sqrt(48), {"attribute": "serration_extent", "part_image_names": ["jaws"],
                             "candidates": [{"type_id": "type:mayo_scissors"}]})["type:mayo_scissors"]["status"] == "missing_part_reference"
    assert read_json(d / "experiment_metadata.json")["ad_vrag"]["part_encoder"]["backend"] == "mock"


def test_global_control_and_equal_call_control(built, world, tmp_path):
    r, d = _run(_cfg(built, world, tmp_path, mode="global"), no_eval=True)
    recs, _ = _by_class(built, d)
    assert all(x["ad_vrag"]["n_calls"] == 1 and x["ad_vrag"]["fallback_reason"] == "mode_global" for x in recs.values())
    assert len(r.client.received) == len(recs) and not any(OBS_RULE in c["prompt"] for c in r.client.received)
    r2, d2 = _run(_cfg(built, world, tmp_path, mode="generic_observe", evidence="cards_parts"), no_eval=True)
    recs2, paths = _by_class(built, d2)
    kelly = [s for s, p in paths.items() if "KELLY" in p and s in recs2]
    assert all(recs2[s]["ad_vrag"]["path"] == "control" and recs2[s]["ad_vrag"]["n_calls"] == 2 for s in kelly)
    gen = [c for c in r2.client.received if "Describe the visible features" in c["prompt"]]
    assert len(gen) == len(kelly) and all(c["n_images"] == 2 for c in gen)
    final = [c for c in r2.client.received if "Your description of the query images" in c["prompt"]]
    assert len(final) == len(kelly)
    for c in final:
        assert "Documented differences" not in c["prompt"] and "another catalogue image" in c["prompt"]
        assert c["n_images"] == 2 + 5 + 2                                    # same image budget as cards_parts (1 attribute x 2)


def test_integrity_resume_and_fingerprint(built, world, tmp_path):
    cfg = _cfg(built, world, tmp_path)
    r, d = _run(cfg, no_eval=True)
    n = len(read_jsonl(d / "predictions.jsonl"))
    r2, d2 = _run(_cfg(built, world, tmp_path), no_eval=True)                  # identical -> continued, no new calls
    assert d2 == d and r2.client.received == [] and len(read_jsonl(d / "predictions.jsonl")) == n
    with pytest.raises(SystemExit, match="max_attributes"):
        _run(_cfg(built, world, tmp_path, max_attributes=1), resume=True, no_eval=True)
    z = dict(np.load(tmp_path / "qv.npz"))
    z["questions_sha256"] = np.array("0" * 64)
    np.savez(tmp_path / "qv_bad.npz", **z)
    bad = _cfg(built, world, tmp_path)
    bad["ad_vrag"]["query_vectors"] = str(tmp_path / "qv_bad.npz")
    with pytest.raises(RuntimeError, match="different benchmark"):
        _run(bad, no_eval=True)


def test_observe_service_error_skips_answer_and_resume_retries(built, world, tmp_path):
    cfg = _cfg(built, world, tmp_path, fail_first=1)
    cfg["generation"]["batch_size"] = 50
    r, d = _run(cfg, no_eval=True)
    failed = [x for x in read_jsonl(d / "predictions.jsonl") if x["status"] == "inference_error"]
    assert len(failed) == 1 and failed[0]["stage_failed"] == "observe" and failed[0]["ad_vrag"]["n_calls"] == 2
    cfg2 = _cfg(built, world, tmp_path)
    cfg2["generation"]["batch_size"] = 50
    r2, d2 = _run(cfg2, resume=True, no_eval=True)
    from surgir_bench.runner import latest_records
    assert d2 == d and all(v["status"] == "success" for v in latest_records(d / "predictions.jsonl").values())


def test_guards_prompts_and_mock_encoder():
    with pytest.raises(SystemExit, match="only allowed with the mock VLM"):
        make_part_encoder({"backend": "mock"}, KB_ROOT, {}, "local")
    a, e = load_yaml(BENCH / "prompts/e4_answer_v1.yaml"), load_yaml(BENCH / "prompts/fineg_rag_v1.yaml")
    assert a["task"] == e["task"] and "Answer directly" in a["instruction"]
    o = load_yaml(BENCH / "prompts/e4_observe_v1.yaml")
    assert "0 to 1000" in o["targeted"] and "{values}" in o["feature_line"]

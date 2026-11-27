"""E3 FineG-RAG: knowledge-database construction, retrieval, prompt layout, isolation and runner (offline, no torch)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import BENCH, make_args, mock_cfg

from surgir_bench.common import read_json, read_jsonl, write_jsonl
from surgir_bench.knowledge.fineg_kb import build_fineg_kb, describe_type, kmeans_pp, select_representatives
from surgir_bench.retrieval.visual import fuse, load_fineg_kb, retrieve, write_retrieval

KB_ROOT = BENCH.parent              # SurgIR-KB repo (audit label rules for evaluation-side diagnostics)


def _png(path: Path, seed: int):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (40, 60, 4), dtype=np.uint8), "RGBA").save(path)


@pytest.fixture
def tiny_kb(tmp_path) -> Path:
    """Synthetic SurgIR-KB layout: 3 types (8, 2 and 3 images), one multi-type image, one near-duplicate."""
    root = tmp_path / "kb"
    rng = np.random.default_rng(0)
    rows, vecs = [], []
    plan = [("type:metzenbaum_scissors", 8), ("type:kelly_hemostatic_forceps", 2), ("type:army_navy", 3)]
    for t, n in plan:
        centre = rng.normal(size=16)
        for i in range(n):
            iid = f"img:{t.split(':')[1][:6]}{i:02d}"
            rows.append({"view_id": iid, "image_id": iid, "local_path": f"data/images/{iid[4:]}.png", "type_ids": [t],
                         "product_ids": [f"p:{iid}"], "modality": "photo" if i % 2 else "illustration", "source_type": "official_web_image",
                         "near_duplicate_of": []})
            vecs.append(centre + 0.05 * rng.normal(size=16))
    rows[1]["near_duplicate_of"] = [rows[0]["image_id"]]                        # near-duplicate pair -> one kept
    rows.append({**rows[0], "image_id": "img:multi", "view_id": "img:multi", "type_ids": ["type:metzenbaum_scissors", "type:army_navy"],
                 "local_path": "data/images/multi.png", "near_duplicate_of": []})
    vecs.append(rng.normal(size=16))
    V = np.asarray(vecs, dtype=np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    vis = root / "data/processed/vision"
    vis.mkdir(parents=True)
    write_jsonl(vis / "global_rows.jsonl", rows)
    np.save(vis / "global_vectors.npy", V)
    (vis / "meta.json").write_text(json.dumps({"model_id": "test-encoder", "revision": "r0", "image_size": 448,
                                               "preprocess_version": "pad_square_bgmedian_v1", "feature": "cls+meanpatch"}))
    for r in rows:
        _png(root / r["local_path"], hash(r["image_id"]) % 1000)
    cards = [
        {"instrument_type_id": "type:metzenbaum_scissors", "canonical_name": "Metzenbaum Dissecting Scissors", "aliases": ["Metzenbaum Scissors"],
         "family": "scissors", "family_name": "Scissors", "specialties": ["general_surgery"], "observed_names": ["Dissecting Scissors, Metzenbaum"],
         "common_attributes": [{"attribute": "tip_profile", "value": "blunt/blunt"}, {"attribute": "tip_profile", "value": "blunt/blunt"}],
         "variable_attributes": [{"attribute": "curvature", "values": {"curved": 5, "straight": 2}},
                                 {"attribute": "overall_length", "values": {"145.0": 2, "230.0": 1}}],
         "manufacturer_specific_attributes": [{"attribute": "tungsten_carbide_inserts", "manufacturer": "Aesculap", "values": ["True"]}],
         "review_status": "auto_extracted_unreviewed"},
        {"instrument_type_id": "type:kelly_hemostatic_forceps", "canonical_name": "Kelly Hemostatic Forceps", "aliases": ["Kelly Clamp"],
         "family": "hemostatic_forceps", "family_name": "Hemostatic Forceps", "specialties": ["general_surgery"], "observed_names": [],
         "common_attributes": [{"attribute": "locking_mechanism", "value": "ratchet"}], "variable_attributes": [],
         "manufacturer_specific_attributes": []},
        {"instrument_type_id": "type:army_navy", "canonical_name": "Army-Navy Retractor", "aliases": [], "family": "retractors_handheld",
         "family_name": "Hand-held Retractors", "specialties": ["general_surgery"], "observed_names": [], "common_attributes": [],
         "variable_attributes": [], "manufacturer_specific_attributes": []},
    ]
    kc = root / "data/knowledge_cards"
    kc.mkdir(parents=True)
    write_jsonl(kc / "instrument_type_cards.jsonl", cards)
    write_jsonl(kc / "discriminative_cards.jsonl", [
        {"discrimination_id": "disc:1", "level": "type_vs_type", "candidate_type_ids": ["type:metzenbaum_scissors", "type:kelly_hemostatic_forceps"],
         "generation_reasons": ["visual_similarity:dinov2"], "discriminative_attributes": [
             {"attribute": "overall_length", "candidate_values": [{"candidate": "type:metzenbaum_scissors", "values": [145]},
                                                                {"candidate": "type:kelly_hemostatic_forceps", "values": [140]}]},
             {"attribute": "jaw_surface", "candidate_values": [{"candidate": "type:metzenbaum_scissors", "values": ["smooth"]},
                                                             {"candidate": "type:kelly_hemostatic_forceps", "values": ["serrated"]}]}]}])
    return root


def test_kmeans_pp_deterministic_and_nearest_to_centre():
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(0, .05, (10, 4)), rng.normal(3, .05, (10, 4))])
    l1, c1 = kmeans_pp(X, 2, seed=7)
    l2, c2 = kmeans_pp(X, 2, seed=7)
    assert (l1 == l2).all() and np.allclose(c1, c2)
    assert len(set(l1[:10])) == 1 and len(set(l1[10:])) == 1 and l1[0] != l1[10]


def test_representative_selection_rules(tiny_kb):
    rows = read_jsonl(tiny_kb / "data/processed/vision/global_rows.jsonl")
    V = np.load(tiny_kb / "data/processed/vision/global_vectors.npy")
    reps = select_representatives(rows, V, k=3, seed=42, modalities=None)
    by = {}
    for r in reps:
        by.setdefault(r["type_id"], []).append(r)
    assert len(by["type:metzenbaum_scissors"]) == 3                 # 8 images (7 after near-dup removal) -> K=3
    assert len(by["type:kelly_hemostatic_forceps"]) == 2             # <= K: all kept
    assert "img:multi" not in {r["image_id"] for r in reps}          # multi-type image excluded
    assert not ({rows[0]["image_id"], rows[1]["image_id"]} <= {r["image_id"] for r in reps})   # one of the near-dup pair
    photo = select_representatives(rows, V, k=3, seed=42, modalities=["photo"])
    assert all(r["modality"] == "photo" for r in photo)


def test_descriptions_use_kb_facts_only(tiny_kb):
    cards = {c["instrument_type_id"]: c for c in read_jsonl(tiny_kb / "data/knowledge_cards/instrument_type_cards.jsonl")}
    names = {k: v["canonical_name"] for k, v in cards.items()}
    disc = read_jsonl(tiny_kb / "data/knowledge_cards/discriminative_cards.jsonl")
    d = describe_type(cards["type:metzenbaum_scissors"], names, disc)
    assert d["hierarchical"].startswith("Family: Scissors. Type: Metzenbaum Dissecting Scissors (also called Metzenbaum Scissors).")
    assert "jaw surface smooth (vs serrated)" in d["hierarchical"] and "overall length" not in d["hierarchical"]
    assert d["appearance"].count("tip profile") == 1                 # duplicate attribute removed
    assert "145-230 mm (5.7-9.1 in)" in d["appearance"] and "curved or straight" in d["appearance"]
    assert "tungsten carbide inserts yes" in d["category_specific"] and "general surgery" in d["category_specific"]
    empty = describe_type(cards["type:army_navy"], names, [])
    assert "no structured appearance attributes" in empty["appearance"]


def test_build_and_integrity(tiny_kb, tmp_path):
    out = tmp_path / "fineg"
    m = build_fineg_kb(tiny_kb, out, k=3, seed=42)
    assert m["counts"]["representative_images"] == 3 + 2 + 3 and m["encoder"]["model_id"] == "test-encoder"
    kb = load_fineg_kb(out)
    assert kb.vectors.shape == (8, 16) and all((out / r["file"]).exists() for r in kb.reps)
    (out / "descriptions.jsonl").write_text((out / "descriptions.jsonl").read_text() + "\n")
    with pytest.raises(RuntimeError, match="does not match"):
        load_fineg_kb(out)


def test_retrieval_fusion_and_ranking(tiny_kb, tmp_path):
    kb = load_fineg_kb(_built(tiny_kb, tmp_path))
    q = {"topCam": kb.vectors[:2].copy(), "sideView": kb.vectors[[5, 1]].copy()}
    r = retrieve(q, kb, "top_only", top_n=4)
    assert r[0]["images"][0]["image_id"] == kb.reps[0]["image_id"] and r[0]["images"][0]["score"] == pytest.approx(1.0, abs=1e-5)
    assert [t["rank"] for t in r[0]["types"]] == list(range(1, len(r[0]["types"]) + 1))
    assert len({t["type_id"] for t in r[0]["types"]}) == len(r[0]["types"])
    a, b = np.array([0.2, 0.9]), np.array([0.6, 0.1])
    assert fuse(a, b, "mean").tolist() == pytest.approx([0.4, 0.5]) and fuse(a, b, "max").tolist() == [0.6, 0.9]


def _built(tiny_kb, tmp_path):
    out = tmp_path / "fineg"
    if not (out / "fineg_kb_manifest.json").exists():
        build_fineg_kb(tiny_kb, out, k=3, seed=42)
    return out


def _fineg_setup(built, tiny_kb, tmp_path, top_m=1, **fineg):
    kb_dir = _built(tiny_kb, tmp_path)
    kb = load_fineg_kb(kb_dir)
    qs = read_jsonl(built.benchmark / "questions.jsonl")
    bm = read_json(built.benchmark / "benchmark_manifest.json")
    rng = np.random.default_rng(3)
    qv = {v: rng.normal(size=(len(qs), kb.vectors.shape[1])).astype(np.float32) for v in ("topCam", "sideView")}
    ret_dir = tmp_path / "retrieval"
    write_retrieval(ret_dir, [q["sample_id"] for q in qs], retrieve(qv, kb, "mean", 20), kb, bm, "mean", 20)
    cfg = mock_cfg(built, tmp_path / "res")
    cfg["experiment"].update(id="E3", method="fineg_rag", prompt=str(BENCH / "prompts/fineg_rag_v1.yaml"), prompt_version="fineg_rag_v1")
    cfg["fineg"] = {"knowledge_root": str(kb_dir), "retrieval_root": str(ret_dir), "top_m": top_m, **fineg}
    cfg["knowledge_base_root"] = str(KB_ROOT)
    return cfg


def _run(cfg, **args):
    from surgir_bench.runner import Runner
    r = Runner(cfg, make_args(**args))
    r.prepare()
    return r, r.run()


def test_fineg_prompt_layout_and_no_label_leakage(built, tiny_kb, tmp_path):
    r, d = _run(_fineg_setup(built, tiny_kb, tmp_path, top_m=2), no_eval=True)
    gt = read_jsonl(built.benchmark / "ground_truth.jsonl")
    forbidden = {g["original_label"] for g in gt} | {g["sample_id"] for g in gt} | {"fgvc12", ".png", "topCam/", "sideView/"}
    for call in r.client.received:
        lay = call["layout"]
        assert lay[:4] == ["text", "image", "text", "image"]        # query top + side first
        assert call["n_images"] in (3, 4) and lay[-1] == "text"     # 2 query + 1-2 retrieved references
        assert "Query Image 1: Top view." in call["texts"][0] and "Group 1:" in call["prompt"] and "Description 1:" in call["prompt"]
        assert call["prompt"].rstrip().endswith("}") and "Return only a valid JSON object" in call["prompt"]
        for w in forbidden:
            assert w not in call["prompt"]
        for im in call["image_attrs"]:
            assert im["info"] == {} and not im["filename"]
    rec = read_jsonl(d / "predictions.jsonl")[0]
    assert rec["method"] == "fineg_rag" and rec["retrieval"]["top_m"] == 2 and rec["retrieval"]["groups"]
    assert [x["view"] for x in rec["images_sent"]][:2] == ["topCam", "sideView"] and rec["images_sent"][2]["view"] == "reference"
    assert "/E3/mock/" in d.as_posix()
    meta = read_json(d / "experiment_metadata.json")
    assert meta["method"] == "fineg_rag" and meta["method_params"]["top_m"] == 2 and meta["fineg"]["fineg_kb"]["content_hash"]


def test_description_only_variant_sends_query_images_only(built, tiny_kb, tmp_path):
    r, _ = _run(_fineg_setup(built, tiny_kb, tmp_path, augmentation="description_only"), no_eval=True)
    for call in r.client.received:
        assert call["n_images"] == 2 and "Group 1:" not in call["prompt"] and "Description 1:" in call["prompt"]


def test_fineg_runs_without_ground_truth_and_evaluates_with_diagnostics(built, tiny_kb, tmp_path):
    cfg = _fineg_setup(built, tiny_kb, tmp_path)
    gt_file = built.benchmark / "ground_truth.jsonl"
    hidden = tmp_path / "gt_hidden.jsonl"
    gt_file.rename(hidden)
    try:
        r, d = _run(cfg, no_eval=True)
    finally:
        hidden.rename(gt_file)
    from surgir_bench.evaluation.evaluate import evaluate_run
    m = evaluate_run(d, built.benchmark, Path(cfg["evaluation"]["aliases"]))
    rd = m["retrieval_diagnostics"]
    assert rd["samples_with_retrieval"] == len(r.samples) and "type_hit_group1" in rd
    assert "## 12. FineG-RAG retrieval diagnostics" in (d / "report.md").read_text()


def test_changing_fineg_settings_changes_the_fingerprint(built, tiny_kb, tmp_path):
    _run(_fineg_setup(built, tiny_kb, tmp_path, top_m=1), no_eval=True)
    with pytest.raises(SystemExit, match="top_m"):
        _run(_fineg_setup(built, tiny_kb, tmp_path, top_m=3), resume=True, no_eval=True)


def test_retrieval_for_another_benchmark_is_refused(built, tiny_kb, tmp_path):
    cfg = _fineg_setup(built, tiny_kb, tmp_path)
    mp = Path(cfg["fineg"]["retrieval_root"]) / "retrieval_manifest.json"
    m = read_json(mp)
    m["benchmark"]["questions_sha256"] = "0" * 64
    mp.write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="different benchmark"):
        _run(cfg, no_eval=True)


def test_transparent_reference_images_get_white_background(tmp_path):
    from PIL import Image
    from surgir_bench.models.base import prepare_image
    p = tmp_path / "t.png"
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(p)
    assert prepare_image(p).image.getpixel((0, 0)) == (255, 255, 255)


# ------------------------------------------------------------------ dev30 follow-ups: v2 descriptions, retrieval reuse, diagnostics, --set, compare
def test_no_catalogue_examples_keeps_visual_part(tiny_kb, tmp_path):
    m1 = build_fineg_kb(tiny_kb, tmp_path / "v1", k=3, seed=42)
    m2 = build_fineg_kb(tiny_kb, tmp_path / "v2", k=3, seed=42, catalogue_examples=False)
    d1 = {d["type_id"]: d for d in read_jsonl(tmp_path / "v1/descriptions.jsonl")}
    d2 = {d["type_id"]: d for d in read_jsonl(tmp_path / "v2/descriptions.jsonl")}
    assert "Example catalogue names" in d1["type:metzenbaum_scissors"]["perspectives"]["category_specific"]
    assert all("Example catalogue names" not in d["perspectives"]["category_specific"] for d in d2.values())
    assert m1["visual_hash"] == m2["visual_hash"] and m1["content_hash"] != m2["content_hash"]
    assert m2["params"]["catalogue_example_names"] is False


def test_retrieval_reuses_query_vectors_without_encoder(built, tiny_kb, tmp_path, monkeypatch):
    from surgir_bench.retrieval import visual
    kb1 = load_fineg_kb(_built(tiny_kb, tmp_path))
    build_fineg_kb(tiny_kb, tmp_path / "v2", k=3, seed=42, catalogue_examples=False)
    kb2 = load_fineg_kb(tmp_path / "v2")
    qs = read_jsonl(built.benchmark / "questions.jsonl")
    bm = read_json(built.benchmark / "benchmark_manifest.json")
    rng = np.random.default_rng(5)
    cache = tmp_path / "q.npz"
    np.savez(cache, topCam=rng.normal(size=(len(qs), 16)).astype("float32"), sideView=rng.normal(size=(len(qs), 16)).astype("float32"),
             sample_ids=np.array([q["sample_id"] for q in qs]), questions_sha256=np.array(bm["files"]["questions.jsonl"]["sha256"]),
             encoder=np.array(json.dumps(kb1.manifest["encoder"], sort_keys=True)))
    monkeypatch.setattr(visual, "kb_encoder", lambda *a, **k: (_ for _ in ()).throw(AssertionError("encoder must not be loaded")))
    m1 = visual.run_retrieval(qs, bm, built.root, kb1, tiny_kb, tmp_path / "r1", query_vectors_from=cache)
    m2 = visual.run_retrieval(qs, bm, built.root, kb2, tiny_kb, tmp_path / "r2", query_vectors_from=cache)
    assert (tmp_path / "r1/retrieval.jsonl").read_text().replace('"fusion":"mean"', "") == (tmp_path / "r2/retrieval.jsonl").read_text().replace('"fusion":"mean"', "")
    assert m1["content_hash"] != m2["content_hash"]                              # bound to its own knowledge database
    visual.load_retrieval(tmp_path / "r1", kb2, bm["files"]["questions.jsonl"]["sha256"])    # same images/vectors -> accepted
    build_fineg_kb(tiny_kb, tmp_path / "k2", k=2, seed=42)
    with pytest.raises(RuntimeError, match="different representative images"):
        visual.load_retrieval(tmp_path / "r1", load_fineg_kb(tmp_path / "k2"), bm["files"]["questions.jsonl"]["sha256"])


def test_new_retrieval_diagnostics_and_number_parser(built, tiny_kb, tmp_path):
    from surgir_bench.evaluation.retrieval_diagnostics import numbers
    assert numbers('Curved, 5-1/2 inch (approx. 139.7 mm), 3 prongs, 110 mm (4 1/4")') == {5.5, 139.7, 110.0, 4.25}
    cfg = _fineg_setup(built, tiny_kb, tmp_path)
    cfg["model"]["responses"] = ['{"L1": "Scissors", "L2": "Metzenbaum Scissors", "L3": "Curved, 145 mm"}']
    r, d = _run(cfg, no_eval=True)
    from surgir_bench.evaluation.evaluate import evaluate_run
    rd = evaluate_run(d, built.benchmark, Path(cfg["evaluation"]["aliases"]))["retrieval_diagnostics"]
    for k in ("kb_family_hit_group1", "kb_group_hit_group1", "copied_family_would_score_L1", "L3_numbers_found_in_reference"):
        assert k in rd
    assert rd["L3_numbers_found_in_reference"]["of_valid_with_L3_numbers"] == len(r.samples)


def test_set_overrides_change_the_run(built, tiny_kb, tmp_path):
    from surgir_bench.runner import apply_sets
    c = apply_sets({"fineg": {"top_m": 1}}, ["fineg.top_m=3", "fineg.perspectives=[hierarchical]", "model.enable_thinking=false"])
    assert c["fineg"]["top_m"] == 3 and c["fineg"]["perspectives"] == ["hierarchical"] and c["model"]["enable_thinking"] is False
    r1, d1 = _run(_fineg_setup(built, tiny_kb, tmp_path), no_eval=True)
    cfg = apply_sets(_fineg_setup(built, tiny_kb, tmp_path), ["fineg.top_m=2"])
    r2, d2 = _run(cfg, no_eval=True)
    assert d1 != d2 and r2.method.cfg["top_m"] == 2


def test_compare_runs_script(built, tiny_kb, tmp_path):
    import subprocess
    import sys
    from surgir_bench.evaluation.evaluate import evaluate_run
    out = tmp_path / "res"
    e1 = mock_cfg(built, out)
    _, d1 = _run(e1, no_eval=True)
    evaluate_run(d1, built.benchmark, Path(e1["evaluation"]["aliases"]))
    e3 = _fineg_setup(built, tiny_kb, tmp_path)
    _, d3 = _run(e3, no_eval=True)
    evaluate_run(d3, built.benchmark, Path(e3["evaluation"]["aliases"]))
    md = tmp_path / "cmp.md"
    p = subprocess.run([sys.executable, str(BENCH / "scripts/compare_runs.py"), "--runs", str(d1), str(d3), "--samples", "--out", str(md)],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    t = md.read_text()
    assert "## Overall" in t and "## Per ground-truth family" in t and "Transitions E1 -> E3" in t and "retrieved:" in t

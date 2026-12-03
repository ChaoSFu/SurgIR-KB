"""E4-New candidate-assisted recognition (phase 2; offline: mock VLM, synthetic benchmark and packages): the candidate
knowledge package, the three conditions differ only in candidate knowledge, candidate order and top-K, the inference
cache (identical inputs are sent once), runner integrity checks, frozen candidates of a dev split only, and no
ground truth on the inference side."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from conftest import BENCH, make_args, mock_cfg

from surgir_bench.common import read_jsonl, sha256_file, write_json, write_jsonl
from surgir_bench.knowledge import candidate_kb
from surgir_bench.methods.candidate_rec import KNOWLEDGE, input_key
from surgir_bench.retrieval import multigranular as mg

P2 = ("names", "names_text", "names_text_image")                               # the phase-2 conditions A, B, C
TYPES = ["type:kelly", "type:metz", "type:army", "type:plain", "type:crile", "type:mayo"]
CARDS = [{"instrument_type_id": t, "canonical_name": n, "family_name": f, "family": f.lower(),
          "common_attributes": a, "variable_attributes": v}
         for t, n, f, a, v in [
             ("type:kelly", "Kelly Hemostatic Forceps", "Hemostatic Forceps (ring)", [{"attribute": "jaw_surface", "value": "serrated"}],
              [{"attribute": "curvature", "values": {"curved": 5, "straight": 2}}]),
             ("type:metz", "Metzenbaum Dissecting Scissors", "Scissors", [{"attribute": "tip_profile", "value": "blunt/blunt"}], []),
             ("type:army", "Army-Navy Retractor", "Hand-held Retractors", [], []),
             ("type:plain", "Plain Probe", "Probes", [], []),
             ("type:crile", "Crile Hemostatic Forceps", "Hemostatic Forceps (ring)", [{"attribute": "handle_design", "value": "ring_handle"}], []),
             ("type:mayo", "Mayo Dissecting Scissors", "Scissors", [], [])]]
NAMES = [{"instrument_type_id": "type.kelly", "verified_aliases": ["Kelly Clamp", "kelly clamp", "Kelly Hemostatic Forceps"]},
         {"instrument_type_id": "type.metz", "verified_aliases": ["Metzenbaum Scissors"]}]


def _img(path: Path, colour):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (60, 30), colour).save(path)


def _packages(built, tmp: Path, split: str = "dev_v2"):
    fineg = tmp / "fineg"
    reps = []
    for i, t in enumerate(TYPES):
        for rank in (1, 0):                                   # rank 0 must win whatever the file order
            f = f"images/{t.split(':')[1]}_{rank}.png"
            _img(fineg / f, (30 * i, 10 * rank, 200))
            reps.append({"type_id": t, "image_id": f"img:{t}:{rank}", "rank_in_type": rank, "file": f, "sha256": sha256_file(fineg / f),
                         "modality": "photo", "source_type": "official", "product_ids": [f"p:{t}"]})
    write_json(fineg / "fineg_kb_manifest.json", {"content_hash": "fineg-hash", "files": {}})
    rows, cov = candidate_kb.build(CARDS, NAMES, reps, TYPES)
    kroot = tmp / "ckb"
    kroot.mkdir()
    write_jsonl(kroot / "types.jsonl", rows)
    write_json(kroot / "manifest.json", {"candidate_kb_version": "candidate_kb_v1", "content_hash": "ckb-hash", "kb_v1_hash": None,
                                         "reference_rule": "rank 0", "coverage": cov, "inputs": {"fineg_kb": {"content_hash": "fineg-hash"}},
                                         "files": {"types.jsonl": sha256_file(kroot / "types.jsonl")}})
    croot = tmp / "cands"
    ids = [q["sample_id"] for q in read_jsonl(built.benchmark / "questions.jsonl")]
    man = {"sample_list": {"name": split}, "generators": {}}
    for g, order in (("B0", TYPES), ("B1", TYPES[::-1])):
        write_jsonl(croot / g / "candidates.jsonl", [{"sample_id": s, "ranking": order} for s in ids])
        man["generators"][g] = {"name": f"gen-{g}", "rule": "x", "origin": "test", "exploratory": g != "B0",
                                "output": {"sha256": sha256_file(croot / g / "candidates.jsonl")}}
    write_json(croot / "manifest.json", man)
    return croot, kroot, fineg


def _cfg(built, tmp, knowledge="names", generator="B0", top_k=5, split="dev_v2", cache=True):
    croot, kroot, fineg = _packages(built, tmp, split) if not (tmp / "cands").exists() else (tmp / "cands", tmp / "ckb", tmp / "fineg")
    cfg = mock_cfg(built, tmp / "res", responses=['{"L1": "Clamps", "L2": "Kelly Clamp", "L3": "Curved"}'])
    cfg["experiment"].update(id="E4New", method="candidate_rec", prompt=str(BENCH / "prompts/e4new_candidates_v1.yaml"),
                             prompt_version="e4new_candidates_v1")
    cfg["candidate_rec"] = {"candidates_root": str(croot), "generator": generator, "candidate_kb_root": str(kroot),
                            "fineg_knowledge_root": str(fineg), "knowledge": knowledge, "top_k": top_k,
                            "inference_cache": str(tmp / "cache") if cache else None}
    return cfg


def _runner(cfg, **args):
    from surgir_bench.runner import Runner
    r = Runner(cfg, make_args(**args))
    r.prepare()
    return r


def test_candidate_package_layers():
    reps = [{"type_id": "type:kelly", "image_id": "a", "rank_in_type": 2, "file": "a.png", "sha256": "x"},
            {"type_id": "type:kelly", "image_id": "b", "rank_in_type": 0, "file": "b.png", "sha256": "y"}]
    rows, cov = candidate_kb.build(CARDS, NAMES, reps, ["type:kelly", "type:plain", "type:none"])
    k = rows[0]
    assert k["verified_aliases"] == ["Kelly Clamp"]                          # duplicates and the canonical name dropped
    assert k["family_name"] == "Hemostatic Forceps" and k["reference"]["image_id"] == "b"
    assert [m["text"] for m in k["morphology"]] == ["jaw surface: serrated", "curvature: curved or straight"]
    assert [m["attribute"] for m in k["morphology"]] == [a["attribute"] for a in mg.attribute_values(CARDS[0])]   # R13 inventory
    assert cov["missing"] == {"card": ["type:none"], "reference": ["type:plain"]} and cov["without_morphology"] == ["type:plain"]


def test_conditions_differ_only_in_candidate_knowledge(built, tmp_path):
    texts, images = {}, {}
    for kn in P2:
        r = _runner(_cfg(built, tmp_path, knowledge=kn))
        q = r.samples[0]
        parts, roles, shown = r.method.build_parts(q)
        texts[kn] = "\n".join(p for p in parts if isinstance(p, str))
        images[kn] = roles
        assert [s["type_id"] for s in shown] == TYPES[:5]                       # generator order, top 5
    assert "Documented visual features" not in texts["names"] and "Catalogue image" not in texts["names"]
    assert "jaw surface: serrated; curvature: curved or straight" in texts["names_text"]
    assert "Documented visual features: none in the knowledge base." in texts["names_text"]        # coverage stays visible
    assert "Catalogue image" not in texts["names_text"] and texts["names_text_image"].count("Catalogue image:") == 5
    assert [len(images[k]) for k in P2] == [2, 2, 7]
    assert all(r["view"] == "reference" and r["image_id"].endswith(":0") for r in images["names_text_image"][2:])   # rank-0 image
    strip = lambda s: "\n".join(x for x in s.replace("\n" + "Candidate", "\nCandidate").split("\n") if not x.startswith("Candidate "))  # noqa: E731
    assert strip(texts["names"]) == strip(texts["names_text"]) == strip(texts["names_text_image"])
    assert "Also called: Kelly Clamp." in texts["names"] and "family: Hemostatic Forceps" in texts["names"]
    for forbidden in ("ufg_", "SCISSORS", "CLAMP KELLY", "Metzenbaum Scissors\", \"L3"):
        assert forbidden not in texts["names_text_image"]


def test_inference_cache_and_duplicates(built, tmp_path):
    r = _runner(_cfg(built, tmp_path, knowledge="names_text_image"))
    d = r.run()
    recs = read_jsonl(d / "predictions.jsonl")
    sent = r.client.calls
    keys = [x["inference_cache"]["key"] for x in recs if x["status"] == "success"]
    assert sent == len(set(keys)) < len(recs)                                  # byte-identical Metz pairs share one call
    assert sum(x["vlm_call"] for x in recs if x["status"] == "success") == sent
    cfg2 = _cfg(built, tmp_path, knowledge="names_text_image")
    cfg2["output"]["root"] = str(tmp_path / "res2")                            # a fresh run that shares only the cache
    r2 = _runner(cfg2)
    d2 = r2.run()
    assert r2.client.calls == 0 and all(x["inference_cache"]["hit"] for x in read_jsonl(d2 / "predictions.jsonl") if x["status"] == "success")
    r3 = _runner(_cfg(built, tmp_path, knowledge="names_text_image", generator="B1"))
    r3.run()
    assert r3.client.calls == sent                                             # other candidate order -> other input -> new calls
    rec = recs[0]
    assert rec["candidates"]["condition"] == "C" and rec["candidates"]["protocol"].startswith("candidate-assisted open")
    assert r.fingerprint["method_params"]["generator"] == "B0" and r3.fingerprint["method_params"]["generator"] == "B1"


def test_input_key_covers_model_generation_text_and_pixels():
    from PIL import Image

    from surgir_bench.models.base import PreparedImage

    class C:
        gen_cfg = {"max_new_tokens": 8, "batch_size": 1}

        def fingerprint(self):
            return {"backend": "mock", "name": "m"}

    def im(c):
        x = Image.new("RGB", (4, 4), c)
        return PreparedImage(image=x, original_size=(4, 4), sent_size=(4, 4))
    c = C()
    k = input_key(c, ["a", im((1, 2, 3))])
    assert k == input_key(c, ["a", im((1, 2, 3))]) and k != input_key(c, ["a", im((1, 2, 4))]) and k != input_key(c, ["b", im((1, 2, 3))])
    c.gen_cfg = {"max_new_tokens": 8, "batch_size": 4}
    assert input_key(c, ["a", im((1, 2, 3))]) == k                             # batch size does not change outputs
    c.gen_cfg = {"max_new_tokens": 9}
    assert input_key(c, ["a", im((1, 2, 3))]) != k


def test_integrity_and_isolation(built, tmp_path):
    cfg = _cfg(built, tmp_path)
    (tmp_path / "cands" / "B0" / "candidates.jsonl").write_text((tmp_path / "cands" / "B0" / "candidates.jsonl").read_text() + "\n")
    with pytest.raises(SystemExit, match="does not match its manifest"):
        _runner(cfg)
    test_dir = tmp_path / "t"
    test_dir.mkdir()
    with pytest.raises(SystemExit, match="records no approved protocol"):
        _runner(_cfg(built, test_dir, split="test_v2"))
    other = tmp_path / "u"
    other.mkdir()
    with pytest.raises(SystemExit, match="generator B9"):
        _runner(_cfg(built, other, generator="B9"))
    with pytest.raises(ValueError, match="knowledge"):
        _runner(_cfg(built, other, knowledge="names_plus"))
    src = "".join((BENCH / p).read_text() for p in ("src/surgir_bench/methods/candidate_rec.py", "src/surgir_bench/knowledge/candidate_kb.py",
                                                     "scripts/freeze_candidates_p2.py", "scripts/build_candidate_kb.py"))
    assert "ground_truth" not in src.replace("ground_truth_read", "") and "evaluated_results" not in src and "test_v2" not in src
    assert hashlib.sha256((BENCH / "prompts/e4new_candidates_v1.yaml").read_bytes()).hexdigest()
    assert json.dumps(KNOWLEDGE) == '{"names": "A", "names_text": "B", "names_text_image": "C", "names_image": "D"}'


def test_evaluator_uses_only_runs_from_the_required_environment(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_e4new", BENCH / "scripts/eval_e4new.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = tmp_path / "E4NewC/local/m"
    for name, kind, env, torch_v, status in (("20261202-1_a", "venv", ".venv", "2.15.0", "completed"),
                                             ("20261202-2_b", "conda", "base", "2.10.0", "completed"),
                                             ("20261202-3_c", "venv", ".venv", "2.15.0", "interrupted")):
        d = root / name
        d.mkdir(parents=True)
        write_json(d / "experiment_metadata.json", {"status": status, "method_params": {"condition": "C", "generator": "B0"},
                                                    "runtime": {"python": "3.13", "python_env": {"kind": kind, "name": env},
                                                                "packages": {"torch": torch_v, "transformers": "5"}}})
        (d / "evaluated_results.jsonl").write_text("")
    best, excluded = mod.find_run(root, "C", "B0", "venv", ".venv")
    assert best.name == "20261202-1_a"                                         # the later conda run and the unfinished run are not used
    why = {x["run"].rsplit("/", 1)[-1]: x["excluded_because"] for x in excluded}
    assert why["20261202-2_b"].startswith("python environment conda:base") and why["20261202-3_c"] == "status interrupted"
    assert mod.find_run(root, "C", "B1", "venv", ".venv")[0] is None


def _refsel(built, tmp: Path, missing_type: str | None = None):
    """A frozen query-conditioned selection that picks the rank-1 image of every type (rank 0 is the fixed one)."""
    from surgir_bench.common import read_json as rj
    root = tmp / "refsel"
    rows = []
    for q in read_jsonl(built.benchmark / "questions.jsonl"):
        refs = {}
        for t in TYPES:
            if t == missing_type:
                refs[t] = {"fallback": "no FineG reference of this type"}
                continue
            f = f"images/{t.split(':')[1]}_1.png"
            refs[t] = {"reference_image_id": f"img:{t}:1", "file": f, "sha256": sha256_file(tmp / "fineg" / f), "rank_in_type": 1,
                       "product_ids": [f"p:{t}"], "source_ids": ["p"], "image_type": "photo", "topCam_similarity": 0.5,
                       "sideView_similarity": 0.4, "matched_rotation": 90, "reference_score": 0.45, "differs_from_fixed": True}
        rows.append({"sample_id": q["sample_id"], "references": refs})
    write_jsonl(root / "refsel.jsonl", rows)
    write_json(root / "manifest.json", {"version": "refsel_v1", "rule": "test", "sample_list": {"name": "dev_v2"},
                                        "fineg_kb": {"content_hash": rj(tmp / "fineg" / "fineg_kb_manifest.json")["content_hash"]},
                                        "files": {"refsel.jsonl": sha256_file(root / "refsel.jsonl")}})
    return root


def test_d0_d1_and_top_k(built, tmp_path):
    texts, roles, params = {}, {}, {}
    for name, extra in (("A", {"knowledge": "names"}), ("D0", {"knowledge": "names_image"}),
                        ("D1", {"knowledge": "names_image", "reference_selection": "query"})):
        cfg = _cfg(built, tmp_path)
        if name == "D1":
            cfg["candidate_rec"]["reference_selection_root"] = str(_refsel(built, tmp_path, missing_type="type:metz"))
        cfg["candidate_rec"].update(extra)
        r = _runner(cfg)
        parts, rl, shown = r.method.build_parts(r.samples[0])
        texts[name] = "\n".join(p for p in parts if isinstance(p, str))
        roles[name], params[name] = rl, r.fingerprint["method_params"]
        if name == "D1":
            sel = {s["type_id"]: s["reference_selection"] for s in shown}
            assert sel["type:metz"].startswith("fixed_fallback") and sel["type:kelly"] == "query"
            assert next(s for s in shown if s["type_id"] == "type:kelly")["reference_scores"]["matched_rotation"] == 90
    assert "Documented visual features" not in texts["D0"] and texts["D0"].count("Catalogue image:") == 5
    assert texts["D0"] == texts["D1"]                                           # D1 changes only the pixels of the catalogue images
    assert texts["D0"].replace(" Catalogue image:", "") == texts["A"]           # D0 = A + images, nothing else
    assert [x.get("image_id") for x in roles["D0"][2:]] == [f"img:{t}:0" for t in TYPES[:5]]
    assert [x.get("image_id") for x in roles["D1"][2:]] == [f"img:{t}:1" if t != "type:metz" else "img:type:metz:0" for t in TYPES[:5]]
    assert params["D0"]["condition"] == "D0" and "reference_selection" not in params["D0"]
    assert params["D1"]["condition"] == "D1" and params["D1"]["reference_selection"] == "query" and params["D1"]["refsel_sha256"]
    assert "reference_selection" not in params["A"] and params["A"]["condition"] == "A"
    cfg = _cfg(built, tmp_path, top_k=6)
    r = _runner(cfg)
    assert len(r.method.build_parts(r.samples[0])[2]) == 6 and r.fingerprint["method_params"]["top_k"] == 6
    bad = _cfg(built, tmp_path, knowledge="names_image")
    bad["candidate_rec"].update(reference_selection="query", reference_selection_root=str(tmp_path / "refsel"))
    (tmp_path / "refsel" / "refsel.jsonl").write_text((tmp_path / "refsel" / "refsel.jsonl").read_text() + "\n")
    with pytest.raises(SystemExit, match="does not match its manifest"):
        _runner(bad)


def test_reference_selection_rule():
    import numpy as np

    from surgir_bench.retrieval import refsel
    refs = [{"type_id": "t1", "image_id": "a", "rank_in_type": 0, "file": "a", "sha256": "1", "product_ids": ["x:1"], "modality": "illustration"},
            {"type_id": "t1", "image_id": "b", "rank_in_type": 1, "file": "b", "sha256": "2", "product_ids": ["y:2"], "modality": "photo"},
            {"type_id": "t1", "image_id": "c", "rank_in_type": 2, "file": "c", "sha256": "3", "product_ids": [], "modality": "photo"},
            {"type_id": "t2", "image_id": "d", "rank_in_type": 0, "file": "d", "sha256": "4", "product_ids": [], "modality": "photo"}]
    # query 0: b has the best top view only at 90 degrees, c the best side view; b wins on the same-reference mean
    S_rot = np.zeros((2, 4, 4))
    S_rot[0, 0] = [0.5, 0.5, 0.5, 0.5]
    S_rot[0, 1] = [0.1, 0.9, 0.2, 0.2]
    S_rot[0, 2] = [0.3, 0.3, 0.3, 0.3]
    S_side = np.array([[0.4, 0.5, 0.8, 0.1], [0.5, 0.5, 0.5, 0.5]])
    sc = refsel.reference_scores(S_rot, S_side, [0, 90, 180, 270])
    out = refsel.select_all(sc, refs, ["t1", "t2", "t3"])
    s = out[0]["t1"]
    assert s["reference_image_id"] == "b" and s["matched_rotation"] == 90 and s["reference_score"] == pytest.approx(0.7)
    assert s["topCam_similarity"] == pytest.approx(0.9) and s["sideView_similarity"] == pytest.approx(0.5) and s["source_ids"] == ["y"]
    assert s["fixed_reference_image_id"] == "a" and s["differs_from_fixed"] and s["image_type"] == "photo"
    assert out[1]["t1"]["reference_image_id"] == "a"                           # all tied -> lowest rank_in_type
    assert out[0]["t2"]["n_references_of_type"] == 1 and not out[0]["t2"]["differs_from_fixed"]
    assert out[0]["t3"] == {"fallback": "no FineG reference of this type"}


def test_phase3_evaluator_devices_and_attribution():
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_p3", BENCH / "scripts/eval_p3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    multi = {"model": {"runtime": {"device": "cuda:0", "hf_device_map": {"a": 0, "b": 1, "c": 2}}}, "gpu": [{"name": "A100"}] * 4}
    one = {"model": {"runtime": {"device": "cuda:0", "hf_device_map": None}}, "gpu": [{"name": "A100"}]}
    assert not mod.devices(multi)["single_device"] and mod.devices(multi)["devices"] == ["0", "1", "2"]
    assert mod.devices(one) == {"devices": ["cuda:0"], "single_device": True, "gpus_visible": 1, "gpu_names": ["A100"]}
    ids = ["s1", "s2", "s3", "s4", "s5", "s6"]
    gtt = {s: "t:gt" for s in ids}
    cand = {"s1": ["t:x"], "s2": ["t:gt", "t:x"], "s3": ["t:gt", "t:x"], "s4": ["t:gt", "t:x"], "s5": ["t:gt", "t:x"], "s6": ["t:gt"]}
    right = {("D1", "s6"), ("A1", "s4")}
    ptype = {"s2": "t:gt", "s3": None, "s4": "t:x", "s5": "t:x", "s1": "t:x"}
    att = mod.attribute("D1", ids, gtt, lambda k, s: cand[s], lambda k, s, lvl: (k, s) in right, lambda k, s: ptype.get(s),
                        lambda k, s: s == "s2", {"A1": 1, "D1": 1})
    assert att == {"candidate recall: GT not among the candidates": 1,
                   "output expression: names the GT type, not accepted by the benchmark aliases": 1,
                   "output expression: generic or unresolvable name": 1,
                   "visual knowledge mismatch: names-only A1 right, the image misled": 1,
                   "VLM discrimination: another candidate chosen (also wrong in A1)": 1}

    att20 = mod.attribute("A20", ["s1", "s2"], {"s1": "t:gt", "s2": "t:gt"}, lambda k, s: ["t:gt", "t:a", "t:b", "t:c", "t:d", "t:e"],
                          lambda k, s, lvl: k == "A1", lambda k, s: {"s1": "t:e", "s2": "t:a"}[s], lambda k, s: False, {"A1": 1, "A20": 1})
    assert att20 == {"candidate interference: A1 (top 5) right, A20 now names a rank 6-20 candidate": 1,
                     "candidate interference: A1 (top 5) right, A20 now names another top-5 candidate": 1}


def test_runner_records_the_test_protocol(built, tmp_path):
    from surgir_bench import protocol
    v = protocol.verify("docs/test_v2_confirmation_plan.md")
    cfg = _cfg(built, tmp_path, split="test_v2")
    man = json.loads((tmp_path / "cands" / "manifest.json").read_text())
    man["protocol"] = {"path": v["path"], "sha256": v["sha256"]}
    (tmp_path / "cands" / "manifest.json").write_text(json.dumps(man))
    r = _runner(cfg)
    assert r.candidate_rec_info["test_protocol"] == v and r.candidate_rec_info["split"] == "test_v2"
    assert r.candidate_rec_info["protocol"].startswith("candidate-assisted open recognition")

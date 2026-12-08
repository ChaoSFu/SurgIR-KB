"""Controlled comparison C0-C4 (RAR ranking vs SurgIR recognition): frozen candidates, the reuse of B16's prompt and of
SurgIR's condition-A knowledge (byte-identical reconstruction), prompt construction, candidate coverage denominators,
correction / corruption matrices, cache and GT isolation, the inference script end to end (tiny random Qwen3.5) and the
evaluation end to end (offline)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from surgir_bench.bp1 import controlled as C
from surgir_bench.common import load_yaml, read_json, read_jsonl, sha256_file, write_json, write_jsonl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bp1_rar_g2d import tiny_qwen  # noqa: E402,F401  (the tiny random Qwen3.5 fixture)

BENCH = Path(__file__).resolve().parents[1]
CTL = BENCH / "configs/benchmark_phase1/controlled_rar_surgir.yaml"
LOCAL = all((BENCH / p).exists() for p in ("benchmark/phase1_taxonomy_v1.json", "knowledge/candidate_kb_v1/types.jsonl", "FGVC12_CVPR2025_Datasets",
                                            "results/P3A/local/Qwen3.5-9B/20261202-133050_8d1ffa2a/run_fingerprint.json",
                                            "retrieval/candidates_p2_dev_v2/B0/candidates.jsonl"))
LOCAL_TEST = LOCAL and all((BENCH / p).exists() for p in ("results/TV2A/local/Qwen3.5-9B/20261203-133652_2a519a30/predictions.jsonl",
                                                          "retrieval/bp1_test_v2/B15/rankings.jsonl", "results/BP1/BP1B16/test", "benchmark/ground_truth.jsonl"))


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------- frozen inputs
def test_frozen_candidates_are_manifest_checked_and_ground_truth_free(tmp_path):
    root = tmp_path / "cands"
    (root / "B0").mkdir(parents=True)
    write_jsonl(root / "B0" / "candidates.jsonl", [{"sample_id": "s1", "generator": "B0", "ranking": ["t:a", "t:b"], "scores": [0.1, 0.05]}])
    man = {"generators": {"B0": {"name": "R14", "output": {"sha256": sha256_file(root / "B0" / "candidates.jsonl")}}}, "sample_list": {"name": "test_v2"},
           "ground_truth_read": False}
    write_json(root / "manifest.json", man)
    ranks, info = C.load_frozen_candidates(root)
    assert ranks == {"s1": ["t:a", "t:b"]} and info["name"] == "R14"
    write_jsonl(root / "B0" / "candidates.jsonl", [{"sample_id": "s1", "generator": "B0", "ranking": ["t:a"], "gt_rank": 1}])
    write_json(root / "manifest.json", {**man, "generators": {"B0": {"name": "R14", "output": {"sha256": sha256_file(root / "B0" / "candidates.jsonl")}}}})
    with pytest.raises(SystemExit, match="unexpected fields"):
        C.load_frozen_candidates(root)
    write_json(root / "manifest.json", {**man, "ground_truth_read": None})
    with pytest.raises(SystemExit):
        C.load_frozen_candidates(root)


def test_c2_reuses_the_b16_prompt_and_config_files():
    c2 = load_yaml(BENCH / "configs/benchmark_phase1/rar_r14.yaml")
    run = load_script("run_controlled_rar_surgir")
    assert c2["prompt"] == run.RAR_PROMPT == "prompts/bp1_rar_rank_icl_v1.yaml" and c2["base_config"] == "configs/benchmark_phase1/rar.yaml"
    assert sha256_file(BENCH / c2["prompt"]).startswith("575ead687c63")              # the B16 prompt as recorded by the B16 runs
    from surgir_bench.methods.rar import build_prompt
    tpl = load_yaml(BENCH / c2["prompt"])
    names = ["Mayo-Hegar Needle Holder", "Eye (Lid) Speculum, other designs"]
    assert C.c2_prompt(tpl, names) == build_prompt(tpl["template"], names)


def test_c3_inserts_one_knowledge_block_and_nothing_else():
    rar = load_yaml(BENCH / "prompts/bp1_rar_rank_icl_v1.yaml")
    cp = load_yaml(BENCH / "prompts/bp1_rar_rank_icl_compact_v1.yaml")
    names = ["Kelly Scissors", "Mayo Scissors"]
    lines = ["Candidate 1: Kelly Scissors (family: Scissors).", "Candidate 2: Mayo Scissors (family: Scissors). Also called: Mayo Dissecting Scissors."]
    p3, p2 = C.c3_prompt(rar, cp, names, lines), C.c2_prompt(rar, names)
    block = cp["knowledge_block"].format(knowledge="\n".join(lines))
    assert p3.replace(block, "", 1) == p2 and p3.count(block) == 1
    assert p3.index("categories:['Kelly Scissors', 'Mayo Scissors'].") < p3.index(lines[0]) < p3.index(lines[1]) < p3.index("Your answer should follow")
    assert "{" not in p3.replace("{classname}", "") and cp["base_prompt"] == "prompts/bp1_rar_rank_icl_v1.yaml"


@pytest.mark.skipif(not LOCAL, reason="needs the local KB, dataset, P3A run and dev candidates")
def test_c3_knowledge_is_surgirs_own_request_byte_for_byte_on_the_smoke_pairs():
    run = load_script("run_controlled_rar_surgir")
    ctl = load_yaml(CTL)
    ranks, _ = C.load_frozen_candidates(BENCH / ctl["sources"]["r14_candidates"]["smoke"]["root"])
    p3a = BENCH / ctl["sources"]["surgir_run"]["smoke"]
    qs = {q["sample_id"]: q for q in read_jsonl(BENCH / "benchmark/questions.jsonl")}
    ids = run.B16.smoke_ids(read_json(BENCH / "benchmark/splits/dev_v2_seed42.json")["sample_ids"], qs)
    method, fp = C.surgir_condition_a(p3a, ranks, BENCH / "FGVC12_CVPR2025_Datasets", BENCH / "knowledge/candidate_kb_v1", BENCH / "knowledge/fineg_kb_v1")
    rows = {r["sample_id"]: r for r in read_jsonl(p3a / "predictions.jsonl")}
    tax = read_json(BENCH / "benchmark/phase1_taxonomy_v1.json")
    names = {t["type_id"]: t["canonical_name"] for t in tax["types"]}
    inputs = run.build_inputs("C3", ids, qs, {s: ranks[s][:5] for s in ids}, names, load_yaml(BENCH / run.RAR_PROMPT),
                              load_yaml(BENCH / "prompts/bp1_rar_rank_icl_compact_v1.yaml"), (method, {s: rows[s]["inference_cache"]["key"] for s in ids}))
    for s in ids:
        x = inputs[s]
        assert x["surgir_key_matches"] and x["candidates"] == rows[s]["candidates"]["types"] and len(x["lines"]) == 5
        assert all(line in x["prompt"] for line in x["lines"]) and all(f"Candidate {i}: {n} (family: " in ln for i, (n, ln) in enumerate(zip(x["names"], x["lines"]), 1))
    c2 = run.build_inputs("C2", ids, qs, {s: ranks[s][:5] for s in ids}, names, load_yaml(BENCH / run.RAR_PROMPT), None, None)
    assert all(c2[s]["candidates"] == inputs[s]["candidates"] and "Candidate 1:" not in c2[s]["prompt"] for s in ids)


# ----------------------------------------------------------------------------------------------- evaluation pieces
def test_transition_matrix_and_net_gain_identity():
    ev = load_script("eval_controlled_rar_surgir")
    direct = [True, True, True, False, False, False, False, False]
    final = [True, False, True, True, False, True, False, False]
    t = ev.transitions(direct, final)
    assert (t["retained"], t["corrupted"], t["corrected"], t["unresolved"]) == (2, 1, 2, 3)
    assert t["correction_rate"] == pytest.approx(2 / 5) and t["corruption_rate"] == pytest.approx(1 / 3)
    assert t["net_gain"] == pytest.approx((2 - 1) / 8) and t["identity_holds"] and t["final_acc"] - t["direct_acc"] == pytest.approx(t["net_gain"])


def test_candidate_utilisation_uses_the_shown_kb_types_read_as_evaluation_types():
    ev = load_script("eval_controlled_rar_surgir")
    tax = {"eval_type": {"t:a": "m:ab", "t:b": "m:ab", "t:c": "t:c", "t:d": "t:d", "t:e": "t:e", "t:f": "t:f"}}
    gtl = {"s1": {"type": "m:ab"}, "s2": {"type": "t:c"}, "s3": {"type": "t:f"}}
    shown = {"s1": ["t:c", "t:b", "t:d", "t:e", "t:a"], "s2": ["t:d", "t:e", "t:a", "t:b", "t:c"], "s3": ["t:a", "t:c", "t:d", "t:e", "t:b"]}
    pred = {"s1": {"pred_type": "m:ab"}, "s2": {"pred_type": "t:d"}, "s3": {"pred_type": "t:f"}}
    u = ev.utilisation(shown, pred, gtl, ["s1", "s2", "s3"], tax)
    assert (u["n_in"], u["n_out"], u["correct_in"], u["correct_out"]) == (2, 1, 1, 1)
    assert u["by_gt_rank"][2] == {"n": 1, "correct": 1, "acc": 1.0}          # the merged type counts at its first member
    assert u["by_gt_rank"][5]["n"] == 1 and u["by_gt_rank"][5]["correct"] == 0
    assert u["out_of_candidate_answers"] == 1 and u["out_of_candidate_correct"] == 1 and u["coverage"] == pytest.approx(2 / 3)


def test_primary_comparisons_and_isolated_cache_are_frozen():
    ctl = load_yaml(CTL)
    assert ctl["evaluation"]["primary"] == [["C2", "C1"], ["C3", "C2"], ["C3", "C4"], ["C2", "C0"], ["C3", "C0"]]
    assert ctl["evaluation"]["bootstrap"] == {"n_resamples": 10000, "seed": 0, "cluster": "duplicate_group", "sensitivity_cluster": "class"}
    cache = ctl["run"]["inference_cache"]
    others = {load_yaml(BENCH / "configs/benchmark_phase1/amendment_2_rar_g2d.yaml")["rar_g2d"]["inference_cache"],
              load_yaml(BENCH / "configs/benchmark_phase1/amendment_3_siglip2_encoder.yaml")["encoder_ablation"]["inference_cache"]}
    for p in list((BENCH / "configs").glob("*.yaml")) + list((BENCH / "results").glob("*/*/*/*/experiment_config.json")):
        others |= {w.strip("\"',") for w in p.read_text(errors="ignore").split() if "_vlm_input_cache" in w}
    assert cache not in others and cache == "results/_vlm_input_cache_bp1_controlled"


def test_inference_side_never_reads_ground_truth():
    for f in ("scripts/run_controlled_rar_surgir.py", "src/surgir_bench/bp1/controlled.py"):
        src = (BENCH / f).read_text().replace("ground_truth_read", "")     # the manifests' own "no ground truth read" flag is checked
        assert "ground_truth" not in src and "gtl" not in src and "evaluated_results" not in src, f


def test_earlier_frozen_files_are_untouched():
    pins = {"configs/benchmark_phase1/protocol.yaml": "0e20bdfae8cc", "configs/benchmark_phase1/amendment_2_rar_g2d.yaml": "1a89c5ef172a",
            "configs/benchmark_phase1/rar.yaml": "33b96ea0bb54", "prompts/bp1_rar_rank_icl_v1.yaml": "575ead687c63",
            "configs/benchmark_phase1/amendment_3_siglip2_encoder.yaml": "02dc64651bc0", "prompts/e4new_candidates_v1.yaml": "bca60add9d55"}
    for f, prefix in pins.items():
        assert sha256_file(BENCH / f).startswith(prefix), f


# ----------------------------------------------------------------------------------------------- inference script end to end
@pytest.mark.skipif(not LOCAL, reason="needs the local KB, dataset, P3A run and dev candidates")
@pytest.mark.parametrize("condition", ["C2", "C3"])
def test_run_script_smoke_end_to_end_with_a_tiny_qwen(condition, tmp_path, monkeypatch, tiny_qwen):
    import yaml
    run = load_script("run_controlled_rar_surgir")
    real = run.resolve_path
    redirect = ("results/BP1", "results/_vlm_input_cache")
    monkeypatch.setattr(run, "resolve_path", lambda p, *a, **k: (tmp_path / str(p)) if str(p).startswith(redirect) else real(p, *a, **k))
    cfg = yaml.safe_load((BENCH / "configs/e4new_qwen35_9b_local.example.yaml").read_text())
    cfg["dataset"]["root"] = "FGVC12_CVPR2025_Datasets"
    cfg["model"].update(model_path=str(tiny_qwen), device="cpu", device_map=None, torch_dtype="float32")
    cfg["generation"]["max_new_tokens"] = 8
    rc = tmp_path / "run.yaml"
    rc.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["x", "--condition", condition, "--split", "smoke", "--run-config", str(rc)])
    assert run.main() == 0
    d = next((tmp_path / "results/BP1" / f"BP1{condition}" / "smoke").iterdir())
    meta, rows, audit = read_json(d / "metadata.json"), read_jsonl(d / "predictions.jsonl"), read_jsonl(d / "input_audit.jsonl")
    assert meta["status"] == "completed" and len(rows) == len(audit) == 3 and meta["frozen_files"] == run.frozen_files(condition)
    assert meta["smoke_checks"]["second_pass_all_cache_hits"] and meta["smoke_checks"]["predictions_in_vocabulary"]
    assert all(r["pred_source"] in ("vlm_rank1", "format_error_fallback_retrieval_top1") for r in rows)
    assert all(r["pred_type"] == r["retrieval"]["top1"] for r in rows if r["pred_source"] != "vlm_rank1")    # official fallback = R14 top 1
    if condition == "C3":
        assert meta["surgir_reconstruction"]["keys_matching"] == 3 and all(a_["surgir_key_matches"] and len(a_["aliases"]) == 5 for a_ in audit)
    assert all(set(a_["query_image_sha256"]) == {"topCam", "sideView"} and a_["decoding_config_sha256"] for a_ in audit)
    assert (tmp_path / "results/_vlm_input_cache_bp1_controlled").is_dir()


# ----------------------------------------------------------------------------------------------- evaluation end to end
@pytest.mark.skipif(not LOCAL_TEST, reason="needs the local test_v2 runs, rankings and ground truth")
def test_evaluation_end_to_end_with_fake_c2_c3_runs(tmp_path, monkeypatch):
    import random
    ev = load_script("eval_controlled_rar_surgir")
    run = load_script("run_controlled_rar_surgir")
    real = ev.resolve_path
    (tmp_path / "results/BP1").mkdir(parents=True)
    (tmp_path / "results/BP1/BP1B16").symlink_to(BENCH / "results/BP1/BP1B16")
    monkeypatch.setattr(ev, "resolve_path", lambda p, *a, **k: (tmp_path / str(p)) if str(p).startswith("results/BP1") else real(p, *a, **k))
    test = read_json(BENCH / "benchmark/splits/test_v2_seed42.json")["sample_ids"]
    tv2a = {r["sample_id"]: r for r in read_jsonl(BENCH / "results/TV2A/local/Qwen3.5-9B/20261203-133652_2a519a30/predictions.jsonl")}
    fp = read_json(BENCH / "results/TV2A/local/Qwen3.5-9B/20261203-133652_2a519a30/run_fingerprint.json")["fingerprint"]
    b16 = read_json(sorted((BENCH / "results/BP1/BP1B16/test").glob("*/metadata.json"))[-1])
    qs = {q["sample_id"]: q for q in read_jsonl(BENCH / "benchmark/questions.jsonl")}
    rng = random.Random(0)
    for cond in ("C2", "C3"):
        d = tmp_path / "results/BP1" / f"BP1{cond}" / "test" / "r"
        d.mkdir(parents=True)
        meta = {"status": "completed", "condition": cond, "frozen_files": run.frozen_files(cond), "taxonomy_sha256": sha256_file(BENCH / "benchmark/phase1_taxonomy_v1.json"),
                "candidates": {"sha256": load_yaml(CTL)["sources"]["r14_candidates"]["test"]["sha256"]}, "model_checkpoint": fp["model"]["checkpoint"],
                "decoding": b16["model"]["effective_generation_config"], "timing": {"inference_seconds": 1.0}, "peak_gpu_memory_mb": 1.0}
        if cond == "C3":
            meta["surgir_reconstruction"] = {"keys_matching": len(test)}
        write_json(d / "metadata.json", meta)
        rows, audit = [], []
        for s in test:
            cands = tv2a[s]["candidates"]["types"]
            ok = rng.random() < 0.9
            order = rng.sample(cands, 5)
            rows.append({"sample_id": s, "retrieval": {"source": "R14", "top1": cands[0], "candidates": cands}, "prompt_sha256": "x",
                         "parse": {"status": "ok", "type_ids": order, "complete_permutation": True} if ok else {"status": "format_error", "reason": "no [...] list"},
                         "pred_type": order[0] if ok else cands[0], "pred_source": "vlm_rank1" if ok else "format_error_fallback_retrieval_top1",
                         "vlm": {"vlm_call": True, "latency_ms": 10.0, "input_tokens": 5, "output_tokens": 2, "cache": {"hit": False}}, "vlm_calls": 1})
            audit.append({"sample_id": s, "query_image_sha256": {im["view"]: im["sha256"] for im in qs[s]["images"]}})
        write_jsonl(d / "predictions.jsonl", rows)
        write_jsonl(d / "input_audit.jsonl", audit)
    out = tmp_path / "reports" / "controlled"
    monkeypatch.setattr(sys, "argv", ["x", "evaluate", "--out", str(out)])
    assert ev.main() == 0
    r = read_json(out.with_suffix(".json"))
    assert set(r["primary"]) == {"C2 - C1", "C3 - C2", "C3 - C4", "C2 - C0", "C3 - C0"} and all("p_holm" in c for c in r["primary"].values())
    h = r["consistency"]["historical"]
    assert round(100 * h["C0"]["L2"], 1) == 30.8 and round(100 * h["C1"]["L2"], 1) == 8.3 and round(100 * h["C4"]["L2"], 1) == 30.8
    assert r["consistency"]["c2_c3_same_candidates_and_order"] == 516 == r["consistency"]["c3_candidates_equal_c4_shown"]
    assert r["consistency"]["c0_is_r14_top1_and_c4_first_candidate"] == 516
    for c in ("C2", "C3", "C4"):
        t = r["transitions"][c]
        assert t["identity_holds"] and t["retained"] + t["corrupted"] + t["corrected"] + t["unresolved"] == 516
        assert t["direct_acc"] == pytest.approx(r["conditions"]["C0"]["all"]["L2"]["accuracy"], abs=1e-5)
    u = r["utilisation"]["C4"]
    assert u["n_in"] + u["n_out"] == 516 and sum(v["n"] for v in u["by_gt_rank"].values()) == u["n_in"]
    assert r["utilisation"]["C2"]["coverage"] == r["utilisation"]["C4"]["coverage"]           # identical shown candidates
    assert sum(v["n"] for v in r["c2_vs_c1"].values()) == 516
    text = out.with_suffix(".md").read_text()
    assert "## Table D" in text and "| C3 - C4 |" in text and (out.parent / "controlled_cases.html").exists()
    meta = read_json(tmp_path / "results/BP1/BP1C3/test/r/metadata.json")
    meta["surgir_reconstruction"]["keys_matching"] = 515
    write_json(tmp_path / "results/BP1/BP1C3/test/r/metadata.json", meta)
    with pytest.raises(SystemExit, match="does not match SurgIR"):
        ev.main()
    assert np.isfinite(r["primary"]["C3 - C4"]["diff"])

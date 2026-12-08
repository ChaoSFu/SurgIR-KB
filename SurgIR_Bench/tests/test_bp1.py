"""Benchmark phase 1 (UFG-SIC comparative evaluation): taxonomy, unified mapping and metrics, statistics, supervised
dual-view model (sharing, freezing, folds), zero-shot fusion, and the guards of the scripts (offline, random weights)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from surgir_bench.bp1 import supervised as S
from surgir_bench.bp1 import unified as U
from surgir_bench.bp1 import zeroshot as Z
from surgir_bench.bp1.taxonomy import AMBIGUOUS, unit_of
from surgir_bench.common import load_yaml, sha256_file

BENCH = Path(__file__).resolve().parents[1]
REAL = all((BENCH / p).exists() for p in ("benchmark/splits/splits_v2_seed42_manifest.json", "knowledge/candidate_kb_v1/types.jsonl"))


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- taxonomy
@pytest.mark.skipif(not REAL, reason="needs the local split manifest and candidate KB")
def test_taxonomy_is_deterministic_and_matches_the_frozen_protocol(tmp_path):
    from surgir_bench.bp1 import taxonomy as T
    proto = load_yaml(BENCH / "configs/benchmark_phase1/protocol.yaml")
    args = (BENCH / "benchmark/splits/splits_v2_seed42_manifest.json", BENCH / "knowledge/candidate_kb_v1", BENCH.parent / "configs/taxonomy.yaml",
            BENCH / "configs/answer_aliases.json")
    shas = []
    for i in range(2):
        tax = T.build(*args)
        tax["created_at"] = None
        shas.append(T.save(tax, tmp_path / f"t{i}.json"))
    assert shas[0] == shas[1] == proto["taxonomy"]["sha256"]
    c = tax["counts"]
    assert (c["types"], c["split_types"], c["dev_seen_types"], c["eval_types"], c["split_eval_types"], c["ambiguous_forms"]) == (94, 24, 24, 93, 23, 0)
    m = tax["merged_eval_types"][0]
    assert m["members"] == ["type:standard_dressing_forceps", "type:standard_tissue_forceps_toothed"] and m["L1"] == "Forceps"
    assert all(t["L1"] is None for t in tax["types"] if t["l1_source"] == "none")


# ----------------------------------------------------------------------------- unified mapping
@pytest.fixture()
def tax_al():
    from surgir_bench.evaluation.normalization import load_aliases
    al = load_aliases(BENCH / "configs/answer_aliases.json")
    from surgir_bench.evaluation.normalization import l2_canonical
    tax = {"name_index": {l2_canonical("Kelly Clamp", al): "type:kelly", l2_canonical("Mayo Scissors", al): "type:mayo",
                          l2_canonical("Pickups", al): AMBIGUOUS},
           "type_l1": {"type:kelly": "Clamps", "type:mayo": "Scissors", "type:other": None, "type:a": "Forceps", "type:b": "Forceps", "merged:a+b": "Forceps"},
           "eval_type": {"type:kelly": "type:kelly", "type:mayo": "type:mayo", "type:other": "type:other", "type:a": "merged:a+b", "type:b": "merged:a+b"},
           "classes": {"c1": {"type_id": "type:kelly"}, "c2": {"type_id": "type:a"}}}
    return tax, al


def rec(l1, l2):
    return {"status": "success", "raw_response": json.dumps({"L1": l1, "L2": l2, "L3": "Unknown"})}


def test_generative_answers_map_to_types_without_ground_truth(tax_al):
    tax, al = tax_al
    p = U.generative_prediction(rec("Clamps", "Kelly Clamp"), tax, al)
    assert (p["map_status"], p["pred_type"], p["pred_L1"]) == ("mapped", "type:kelly", "Clamps")
    assert U.generative_prediction(rec("Clamps", "Unknown"), tax, al)["map_status"] == "unknown"
    q = U.generative_prediction(rec("Scissors", "Totally New Shears"), tax, al)
    assert q["map_status"] == "unmapped" and q["pred_type"] is None and q["pred_L1"] is None and q["raw_L1"] == "Scissors"
    assert U.generative_prediction(rec("Forceps", "Pickups"), tax, al)["map_status"] == "ambiguous"
    assert U.generative_prediction({"status": "success", "raw_response": "no json here"}, tax, al)["map_status"] == "invalid"
    assert U.generative_prediction(None, tax, al)["map_status"] == "invalid"


def test_classifier_ids_are_scored_as_evaluation_types(tax_al):
    tax, _ = tax_al
    assert U.classifier_prediction("type:b", tax)["pred_type"] == "merged:a+b"
    assert U.classifier_prediction("type:other", tax)["pred_L1"] is None              # outside the benchmark families
    assert U.classifier_prediction("type:missing", tax)["map_status"] == "invalid"
    g = U.gt_labels({"sample_id": "s", "class_id": "c2", "L1": "Forceps"}, tax)
    assert g == {"type": "merged:a+b", "kb_type": "type:a", "L1": "Forceps"}
    with pytest.raises(SystemExit):
        U.gt_labels({"sample_id": "s", "class_id": "c1", "L1": "Forceps"}, tax)       # GT L1 must agree with the taxonomy


# ----------------------------------------------------------------------------- metrics and statistics
def test_macro_f1_counts_outside_predictions_as_misses():
    gt = ["a", "a", "b", "b"]
    pred = ["a", None, "b", "z"]
    m = U.metrics(gt, pred, ["a", "b", "c"])
    assert m["accuracy"] == 0.5 and m["n_labels"] == 2                                 # c has no support: not averaged
    assert m["per_class"]["a"] == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(2 / 3, abs=1e-6), "support": 2, "predicted": 1}
    assert m["macro_f1"] == pytest.approx(2 / 3, abs=1e-6) and m["predicted_outside_labels"] == 2
    c = U.confusion(gt, pred, ["a", "b"])
    assert c["matrix"] == [[1, 0, 1], [0, 1, 1]]


def test_holm_and_unique_pair_mcnemar():
    h = U.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert h == {"x": 0.03, "z": 0.06, "y": 0.06}
    ref, new = [0, 0, 0, 1], [1, 1, 1, 1]
    c = U.compare(ref, new, ["u1", "u1", "u2", "u3"], ["k", "k", "k", "k"], ["u1", "u1", "u2", "u3"], n_resamples=200)
    assert (c["unique_gained"], c["unique_lost"]) == (2, 0) and c["diff"] == 0.75        # duplicates counted once in McNemar
    f = U.compare([0.0, 1 / 3], [1.0, 1.0], ["a", "b"], ["k", "k"], ["a", "b"], n_resamples=100)
    assert "p_mcnemar" not in f                                                          # seed means: interval only
    reps = U.representatives([{"sample_id": "s2", "duplicate_group": "g"}, {"sample_id": "s1", "duplicate_group": "g"},
                              {"sample_id": "s3", "duplicate_group": None}], unit_of)
    assert [r["sample_id"] for r in reps] == ["s1", "s3"]


# ----------------------------------------------------------------------------- supervised model
CFG = {"batch_size": 4, "warmup_epochs": 1, "weight_decay": 1e-4, "precision": "fp32", "workers": 0, "augmentation": {},
       "lr": {"linear_probe": {"head": 1e-3}, "finetune": {"head": 1e-3, "backbone": 1e-4}}}


def pairs(n=6, size=32):
    return [{"sample_id": f"s{i}", "unit": f"u{i}", "label": i % 3,
             "images": [S.letterbox(Image.new("RGB", (60, 40), (20 * i, 80, 120)), size), S.letterbox(Image.new("RGB", (50, 50), (90, 15 * i, 40)), size)]}
            for i in range(n)]


def test_dual_view_model_shares_one_backbone_and_sums_views():
    torch.manual_seed(0)
    bb, dim, info = S.make_backbone("vit_b_16", False, 32)
    m = S.DualViewClassifier(bb, dim, 3).eval()
    t, s = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(m.fused(t, s), bb(t) + bb(s), atol=1e-5)
        assert m(t, s).shape == (2, 3) and m.forward_single(t).shape == (2, 3)
    assert not hasattr(m, "l1_head") and dim == 768 and info["pretrained"] is False
    im = S.letterbox(Image.new("RGB", (200, 100), (255, 255, 255)), 64)
    assert im.size == (64, 64) and im.getpixel((0, 0)) == tuple(round(255 * x) for x in S.MEAN)     # aspect kept, mean fill


def test_linear_probe_freezes_backbone_and_batchnorm_finetune_trains_everything():
    bb, dim, _ = S.make_backbone("efficientnet_b7", False, 32)
    m = S.DualViewClassifier(bb, dim, 3)
    before = {k: v.clone() for k, v in m.backbone.state_dict().items()}
    r = S.fit(m, "linear_probe", pairs(), CFG, 2, 42, "cpu", val_pairs=pairs()[:2])
    assert all(torch.equal(before[k], v) for k, v in m.backbone.state_dict().items())   # weights and BN running stats
    assert r["trainable_params"] == dim * 3 + 3 and not m.backbone.training
    r = S.fit(m, "finetune", pairs(), CFG, 1, 42, "cpu")
    assert r["trainable_params"] == r["total_params"]
    assert any(not torch.equal(before[k], v) for k, v in m.backbone.state_dict().items())


def test_same_seed_gives_the_same_linear_probe():
    outs = []
    for _ in range(2):
        torch.manual_seed(0)
        bb, dim, _ = S.make_backbone("vit_b_16", False, 32)
        m = S.DualViewClassifier(bb, dim, 3)
        S.fit(m, "linear_probe", pairs(), CFG, 2, 123, "cpu")
        outs.append(m.head.weight.detach().clone())
    assert torch.allclose(outs[0], outs[1])


def test_grouped_folds_hold_out_one_unit_per_class_and_keep_duplicates_together():
    rows = [{"sample_id": f"s{i}", "class_id": c, "duplicate_group": g} for i, (c, g) in
            enumerate([("A", "g1"), ("A", "g1"), ("A", None), ("B", None), ("B", None)])]
    f = S.grouped_folds(rows, unit_of, 2)
    assert f[0] == {"g1", "s3"} and f[1] == {"s2", "s4"}
    with pytest.raises(ValueError):
        S.grouped_folds(rows[:3] + [{"sample_id": "s9", "class_id": "C", "duplicate_group": None}], unit_of, 2)


# ----------------------------------------------------------------------------- zero-shot
class StubEncoder:
    def __init__(self):
        self.T = {"a photo of a surgical instrument called Kelly.": [1, 0, 0], "a photo of a surgical instrument called Mayo.": [0, 1, 0],
                  "a photo of a surgical instrument called Deaver.": [0, 0, 1]}

    def encode_texts(self, texts):
        return Z.l2n(np.array([self.T[t] for t in texts], dtype=float))

    def encode_images(self, ims):
        return Z.l2n(np.array([im.getpixel((0, 0)) for im in ims], dtype=float))


def test_zero_shot_averages_both_views_and_restricts_to_seen_types():
    vocab = [{"type_id": "t:kelly", "canonical_name": "Kelly"}, {"type_id": "t:mayo", "canonical_name": "Mayo"}, {"type_id": "t:deaver", "canonical_name": "Deaver"}]
    top, side = Image.new("RGB", (4, 4), (10, 0, 9)), Image.new("RGB", (4, 4), (0, 10, 9))     # views alone: Kelly / Mayo
    out, tm = Z.classify(StubEncoder(), [{"sample_id": "s", "images": [top, side]}], vocab, ["t:kelly", "t:mayo"])
    assert out[0]["pred_type"] == "t:deaver"                     # equal-weight average of the two views' cosines
    assert out[0]["pred_type_seen"] in ("t:kelly", "t:mayo") and tm["templates"] == 3
    assert Z.TEMPLATE == load_yaml(BENCH / "configs/benchmark_phase1/protocol.yaml")["zero_shot"]["template"]


# ----------------------------------------------------------------------------- script guards
def test_training_side_never_opens_the_full_ground_truth():
    src = (BENCH / "scripts/train_supervised.py").read_text() + (BENCH / "src/surgir_bench/bp1/supervised.py").read_text()
    assert "ground_truth.jsonl" not in src.replace("dev_v2_ground_truth.jsonl", "")
    src = (BENCH / "scripts/run_discriminative_baseline.py").read_text() + (BENCH / "src/surgir_bench/bp1/zeroshot.py").read_text()
    assert "ground_truth" not in src


def test_protocol_runs_need_cuda_and_evaluation_rejects_test_mode_runs(monkeypatch, tmp_path):
    tr = load_script("train_supervised")
    monkeypatch.setattr(sys, "argv", ["x", "--method", "B01", "--stage", "smoke", "--device", "cpu"])
    with pytest.raises(SystemExit, match="need CUDA"):
        tr.main()
    ev = load_script("eval_benchmark_phase1")
    with pytest.raises(SystemExit, match="not a protocol run"):
        ev.check_protocol_run({"protocol": {"is_protocol_run": False, "sha256": "p"}, "taxonomy_sha256": "t"}, "p", "t", tmp_path)
    ev.check_protocol_run({"protocol": {"is_protocol_run": True, "sha256": "p"}, "taxonomy_sha256": "t"}, "p", "t", tmp_path)


def test_protocol_freezes_splits_seeds_and_primary_comparisons():
    p = load_yaml(BENCH / "configs/benchmark_phase1/protocol.yaml")
    assert p["supervised"]["seeds"] == [42, 123, 2026] and p["supervised"]["image_size"] == 384 and p["supervised"]["max_epochs"] == 50
    assert max(p["supervised"]["epoch_candidates"]) <= p["supervised"]["max_epochs"]
    assert p["evaluation"]["primary"] == [["B11", "B07"], ["B11", "B09"], ["B11", "B10"], ["B11", "B05"], ["B11", "B06"]]
    assert p["evaluation"]["bootstrap"] == {"n_resamples": 10000, "seed": 0, "cluster": "duplicate_group", "sensitivity_cluster": "class"}
    assert p["methods"]["B06"]["weights"]["revision"] == "f775b65a79762255128c981547af89addcfe0f88"
    if (BENCH / p["data"]["dev"]["sample_list"]).exists():
        assert sha256_file(BENCH / p["data"]["dev"]["sample_list"]) == p["data"]["dev"]["sha256"]


# ----------------------------------------------------------------------------- evaluation end to end (dev records stand in for test)
@pytest.mark.skipif(not (REAL and (BENCH / "results/E1/local/Qwen3.5-9B/20261127-085629_627c80eb").exists()), reason="needs local runs")
def test_evaluation_end_to_end_on_dev_records(tmp_path, monkeypatch):
    import random

    import yaml

    from surgir_bench.common import read_json, read_jsonl, write_json, write_jsonl
    p = load_yaml(BENCH / "configs/benchmark_phase1/protocol.yaml")
    dev = p["data"]["dev"]
    p["data"]["test"] = {"sample_list": dev["sample_list"], "sha256": dev["sha256"], "expected_records": 124}
    p["methods"] = {k: p["methods"][k] for k in ("B01", "B05", "B07")}
    p["methods"]["B11"] = {"name": "SurgIR", "kind": "generative", "training": "none", "external_kb": True,
                           "runs": {"main": "results/P3A/local/Qwen3.5-9B/*"}}
    p["evaluation"]["primary"] = [["B11", "B07"], ["B11", "B05"]]
    proto = tmp_path / "protocol.yaml"
    proto.write_text(yaml.safe_dump(p))
    amend = load_yaml(BENCH / "configs/benchmark_phase1/amendment_1_retrieval.yaml")
    amend["methods"] = {"B15": amend["methods"]["B15"]}
    amend["retrieval"]["timing"] = str(tmp_path / "timing.json")
    (tmp_path / "amend.yaml").write_text(yaml.safe_dump(amend))
    rroot = tmp_path / "rank"
    (rroot / "B15").mkdir(parents=True)
    write_jsonl(rroot / "B15" / "rankings.jsonl", [{"sample_id": r["sample_id"], "ranking": r["ranking"]}
                                                   for r in read_jsonl(BENCH / "retrieval/candidates_ng6_dev_v2/B0/candidates.jsonl")])
    write_json(rroot / "manifest.json", {"test_split_sha256": dev["sha256"], "methods": {"B15": {"sha256": sha256_file(rroot / "B15" / "rankings.jsonl")}}})
    psha = sha256_file(proto)
    tsha = p["taxonomy"]["sha256"]
    ids = read_json(BENCH / dev["sample_list"])["sample_ids"]
    tax = read_json(BENCH / p["taxonomy"]["path"])
    rng = random.Random(0)
    meta = {"status": "completed", "protocol": {"is_protocol_run": True, "sha256": psha}, "taxonomy_sha256": tsha, "total_params": 10,
            "trainable_params": 5, "n_train_pairs": 94, "train_seconds": 1.0, "peak_gpu_memory_mb": 1.0, "gpu": "x",
            "inference": {"latency_ms_per_pair_mean": 2.0}}
    root = tmp_path / "bp1"
    for seed in (42, 123, 2026):
        d = root / "BP1B01" / "final" / f"r{seed}"
        d.mkdir(parents=True)
        write_json(d / "metadata.json", {**meta, "seed": seed})
        write_jsonl(d / "predictions.jsonl", [{"sample_id": s, "split": "test", "pred_type": rng.choice(tax["dev_seen_types"])} for s in ids])
        write_json(d / "curve.json", [{"epoch": 1, "train_loss": 1.0}])
    d = root / "BP1B01" / "select" / "r"
    d.mkdir(parents=True)
    write_json(d / "selection.json", {"status": "completed", "chosen_epochs": 20, "mean_val_acc_by_epochs": {"20": 0.5}, "runs": [{"train_seconds": 3}]})
    d = root / "BP1B05" / "test" / "r"
    d.mkdir(parents=True)
    write_json(d / "metadata.json", {**meta, "encoder": {"n_params": 7}, "timing": {"latency_ms_per_pair": 3.0}})
    write_jsonl(d / "predictions.jsonl", [{"sample_id": s, "pred_type": rng.choice([t["type_id"] for t in tax["types"]]),
                                           "pred_type_seen": rng.choice(tax["dev_seen_types"])} for s in ids])
    ev = load_script("eval_benchmark_phase1")
    out = tmp_path / "reports" / "benchmark_phase1_results"
    monkeypatch.setattr(sys, "argv", ["x", "--protocol", str(proto), "--bp1-root", str(root), "--out", str(out),
                                      "--amendments", str(tmp_path / "amend.yaml"), "--retrieval-root", str(rroot)])
    assert ev.main() == 0
    r = read_json(out.with_suffix(".json"))
    assert r["n_records"] == 124 and r["n_unique_pairs"] == 94 and r["dev_unseen_test_records"] == 0
    b07 = r["methods"]["B07"]["arms"]["main"]
    assert b07["generative"]["strict_L2"] == pytest.approx(3 / 124)               # the historical strict score is reproduced
    assert b07["all"]["L2"]["accuracy"] == pytest.approx(3 / 124, abs=1e-5) and sum(b07["map_status"].values()) == 124
    assert len(r["methods"]["B01"]["arms"]) == 3 and r["methods"]["B01"]["seed_summary"]["L2_accuracy"]["sd"] is not None
    assert set(r["primary"]) == {"B11 - B07", "B11 - B05"} and all("p_holm" in c for c in r["primary"].values())
    assert "B11 - B01" in r["secondary"] and len(r["secondary"]["B11 - B01"]["per_seed_diff"]) == 3
    assert (out.parent / "benchmark_phase1_cases.html").exists() and (out.parent / "benchmark_phase1_figures" / "curve_B01.png").exists()
    b15 = r["methods"]["B15"]["arms"]["main"]
    assert b15["retrieval"]["all"]["eval_type"]["R@1"] == pytest.approx(b15["all"]["L2"]["accuracy"], abs=1e-6)     # R@1 = top-1 L2
    assert b15["retrieval"]["all"]["eval_type"]["R@5"] >= b15["retrieval"]["all"]["kb_type"]["R@5"] - 1e-9
    ab = r["ablation"]["B11 - B15"]
    assert {"L1", "L2", "by_retrieval_outcome"} <= set(ab) and sum(v["n"] for v in ab["by_retrieval_outcome"].values()) == 124
    assert r["protocol"]["amendments"][0]["version"] == "bp1_amendment_1_retrieval"


# ----------------------------------------------------------------------------- amendment 1: direct retrieval B12-B15
def test_retrieval_metrics_read_rankings_as_evaluation_types():
    tax = {"eval_type": {"t:a": "m:ab", "t:b": "m:ab", "t:c": "t:c", "t:d": "t:d"}}
    gtl = {"s1": {"type": "m:ab", "kb_type": "t:b"}, "s2": {"type": "t:c", "kb_type": "t:c"}}
    rk = {"s1": ["t:a", "t:b", "t:c"], "s2": ["t:d", "t:a", "t:b", "t:c"]}
    m = U.retrieval_metrics(rk, gtl, ["s1", "s2"], tax, (1, 3))
    assert m["eval_type"]["R@1"] == 0.5 and m["kb_type"]["R@1"] == 0.0              # the merged sibling counts at the type level
    assert m["eval_type"]["MRR"] == pytest.approx((1 + 1 / 3) / 2) and m["kb_type"]["MRR"] == pytest.approx((1 / 2 + 1 / 4) / 2)
    assert m["eval_type"]["R@3"] == 1.0                                               # s2 over evaluation types: [t:d, m:ab, t:c]
    split = U.retrieval_outcome_split(rk, [1.0, 1.0], [1.0, 0.0], gtl, ["s1", "s2"], tax, k=2)
    assert split["top-1 correct"]["n"] == 1 and split["GT outside top 2"]["n"] == 1


def test_amendment_leaves_the_protocol_file_untouched_and_adds_b12_to_b15():
    ev = load_script("eval_benchmark_phase1")
    proto, sha, applied = ev.load_protocol(BENCH / "configs/benchmark_phase1/protocol.yaml", ev.AMENDMENTS[:1])   # amendment 1 alone
    assert sha == "0e20bdfae8cc24d34838023edc647c2a90a96bdc0e325181f637374f3b235f48"     # as committed in a5b6cb7: earlier runs stay valid
    assert [k for k in proto["methods"]][-4:] == ["B12", "B13", "B14", "B15"] and len(proto["methods"]) == 15
    assert {proto["methods"][b]["config"] for b in ("B12", "B13", "B14", "B15")} == {"R2", "R12b", "R13", "R14"}
    assert proto["evaluation"]["ablation"] == [["B11", "B15"]] and len(proto["evaluation"]["primary"]) == 5
    assert applied[0]["version"] == "bp1_amendment_1_retrieval"


@pytest.mark.skipif(not (BENCH / "retrieval/diag_dev_v2/R2/rankings.jsonl").exists(), reason="needs the local frozen R2 rankings")
def test_r2_recomputation_reproduces_the_frozen_dev_rankings():
    from surgir_bench.common import read_json, read_jsonl
    from surgir_bench.retrieval.candidates import load_query_vectors
    from surgir_bench.retrieval.visual import load_fineg_kb
    dr = load_script("bp1_direct_retrieval")
    fkb = load_fineg_kb(BENCH / "knowledge/fineg_kb_v1")
    bm = read_json(BENCH / "benchmark/benchmark_manifest.json")
    qv, idx, _ = load_query_vectors(BENCH / "retrieval/fineg_kb_v1__mean/query_vectors.npz", fkb.manifest, bm["files"]["questions.jsonl"]["sha256"])
    stored = {r["sample_id"]: r["ranking"] for r in read_jsonl(BENCH / "retrieval/diag_dev_v2/R2/rankings.jsonl")}
    rows = dr.r2_rows(sorted(stored), qv, idx, fkb)
    assert all(r["ranking"] == stored[r["sample_id"]] for r in rows) and len(rows) == 124

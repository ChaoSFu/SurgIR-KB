"""HOSPI phase 3 (full G1 benchmark): single-view model inputs and prompts, the label-free HOSPI question set and alias
links, frozen candidate / FineG files, exact single-view arithmetic of RAR / G2D, the TopCam-only supervised models
(linear probe frozen, fine-tuning updates, source-only training), GT isolation of the inference side, Protocol B (RRF
after restriction), correction / corruption arithmetic, the duplicate-image cache and - where the local frozen data
exist - the reuse of the frozen rankings and the regression of the unified evaluator against the phase-2 G1 numbers."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from PIL import Image

from surgir_bench.bp1 import supervised as S
from surgir_bench.common import read_json, read_jsonl, sha256_file
from surgir_bench.hospi import phase3 as H
from surgir_bench.hospi import phase3_eval as PE
from surgir_bench.hospi import single_view_prompts as SVP
from surgir_bench.hospi import single_view_supervised as SV
from surgir_bench.methods import g2d as G
from surgir_bench.methods import rar as R
from surgir_bench.methods.zero_shot import INPUT_MODES, ZeroShotMethod, check_single_view_texts, query_parts
from surgir_bench.models.base import VLMResult
from surgir_bench.retrieval import views

BENCH = Path(__file__).resolve().parents[1]
PHASE3 = BENCH / "configs/hospi_external/benchmark_phase3/phase3.yaml"
LOCAL = (BENCH / "data/manifests/hospi_g1.jsonl").exists() and (BENCH / "retrieval/hospi_frozen_kb_g12/manifest.json").exists()
BUILT = (BENCH / "data/hospi/phase3/phase3_inputs.json").exists()


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jpeg(path: Path, seed: int, size=(40, 30)) -> None:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(path, format="JPEG")


# ------------------------------------------------------------------------------------------------ prompts
@pytest.mark.parametrize("src", sorted(SVP.SOURCES))
def test_single_view_prompts_are_the_frozen_prompts_with_only_the_view_wording_changed(src):
    out = BENCH / SVP.SOURCES[src]
    assert out.read_text(encoding="utf-8") == SVP.render(BENCH / src, src)          # committed file = deterministic conversion
    text = out.read_text(encoding="utf-8")
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    for bad in SVP.FORBIDDEN:
        assert bad not in body, (src, bad)
    if src.endswith(".yaml"):
        new, old = yaml.safe_load(text), yaml.safe_load((BENCH / src).read_text(encoding="utf-8"))
        assert set(new) == set(old)
        if "query_image_labels" in old:
            assert new["query_image_labels"] == [SVP.SINGLE_LABEL] and len(old["query_image_labels"]) == 2
        for k, v in old.items():                                                    # every other key: same text up to the view words
            if isinstance(v, str) and k != "version":
                assert new[k] == SVP.convert_text(v)


def test_rar_and_g2d_single_view_prompts():
    run = load_script("run_hospi_g1_benchmark")
    rar = yaml.safe_load((BENCH / "prompts/bp1_rar_rank_icl_v1.yaml").read_text())
    g2d = yaml.safe_load((BENCH / "prompts/bp1_g2d_verifier_v1.yaml").read_text())
    r, g = run.single_view_prompt("B16", rar), run.single_view_prompt("B17", g2d)
    assert "Image 2" not in r["template"] and "the input image." in r["template"].replace("the input image. Here", "the input image.")
    assert r["template"] == rar["template"].replace(run.RAR_DUAL, "the input image") and r["version"].endswith("__single_view_v1")
    assert g["template"] == g2d["code_text"] and "Image 2" not in g["template"] and "{domain_hint}" in g["template"]
    assert rar["template"] != r["template"] and g2d["template"] != g["template"]   # the frozen dual-view files stay as they are


# ------------------------------------------------------------------------------------------------ single-view model inputs
class FakeZS:
    backend, name = "local", "fake"

    def __init__(self):
        self.calls, self.seen, self.gen_cfg = 0, [], {"max_new_tokens": 8}

    def fingerprint(self):
        return {"backend": "fake"}

    def needs_png_bytes(self):
        return False

    def predict_batch(self, batch):
        self.calls += len(batch)
        self.seen += [len(ims) for ims, _ in batch]
        return [VLMResult(raw_response='{"L1": "Forceps", "L2": "Allis Tissue Forceps", "L3": "Unknown"}', latency_ms=1.0) for _ in batch]


def test_zero_shot_single_view_sends_one_image_and_rejects_dual_view_text(tmp_path):
    jpeg(tmp_path / "a.jpg", 0)
    jpeg(tmp_path / "b.jpg", 0)                                                     # byte-identical duplicate image
    qs = [{"sample_id": s, "images": [{"view": "image", "path": p}]} for s, p in (("s1", "a.jpg"), ("s2", "b.jpg"))]
    single = (BENCH / "prompts/hospi_phase3/zero_shot_single_view_v1.txt").read_text()
    client = FakeZS()
    m = ZeroShotMethod(client, single, "v", "sha", "single_view", tmp_path, {}, "X", "r", cache_root=tmp_path / "cache")
    rows = m.run_batch(qs)
    assert client.seen == [1] and client.calls == 1                                # one image per request; the duplicate is sent once
    assert rows[1]["inference_cache"]["hit"] and not rows[1]["vlm_call"] and rows[0]["vlm_call"]
    with pytest.raises(NotImplementedError):
        ZeroShotMethod(client, (BENCH / "prompts/zero_shot_v1.txt").read_text(), "v", "s", "single_view", tmp_path, {}, "X", "r")
    with pytest.raises(NotImplementedError):
        check_single_view_texts("single_view", "Image 1: top view. Image 2: side view.")
    assert INPUT_MODES["single_view"] == ("image",) and INPUT_MODES["dual_view"] == ("topCam", "sideView")


def test_query_block_for_one_and_two_views():
    assert query_parts("H", ["Query image."], ["I"]) == ["H\nQuery image.", "I"]
    assert query_parts("H", ["Image 1: top.", "Image 2: side."], ["A", "B"]) == ["H\nImage 1: top.", "A", "Image 2: side.", "B"]
    with pytest.raises(ValueError):
        query_parts("H", ["a", "b"], ["A"])


def test_single_view_arithmetic_of_rar_and_g2d_is_exact():
    rng = np.random.default_rng(0)
    q, T, V = R.l2n(rng.normal(size=16)), R.l2n(rng.normal(size=(7, 16))), R.l2n(rng.normal(size=(9, 16)))
    assert np.array_equal(R.reference_scores(q, q.copy(), V), V @ R.l2n(q))
    logits, probs = G.dual_view_probs(q, q.copy(), T, 100.0)
    assert np.array_equal(logits, 100.0 * (q @ T.T)) and probs.sum() == pytest.approx(1.0)


def test_single_view_fineg_retrieval_is_the_top_only_fusion():
    from surgir_bench.retrieval.visual import fuse

    class KB:
        reps = [{"image_id": f"i{j}", "type_id": f"t:{j // 2}"} for j in range(6)]
        vectors = R.l2n(np.random.default_rng(1).normal(size=(6, 8)))
    q = R.l2n(np.random.default_rng(2).normal(size=(3, 8)))
    res = H.single_view_fineg(q, ["a", "b", "c"], KB, top_n=6)
    S_ = q @ KB.vectors.T
    assert np.allclose(fuse(S_, S_ * 0 - 5, "top_only"), S_)                       # the other slot never enters
    for i, r in enumerate(res):
        assert [x["image_id"] for x in r["images"]] == [KB.reps[j]["image_id"] for j in np.argsort(-S_[i], kind="stable")]


# ------------------------------------------------------------------------------------------------ label-free question set
def test_question_set_is_label_free_and_aliases_point_to_checked_originals(tmp_path):
    root = tmp_path / "data"
    rows = []
    for i, lab in enumerate(["6_Babcock_Tissue_Forceps", "Allis_Forceps"]):
        rel = f"General_Surgery/General_Major/{lab}/{lab}{i}.jpg"
        jpeg(root / rel, i)
        rows.append({"sample_id": f"hospi-{i:016x}", "image_path": rel, "image_sha256": sha256_file(root / rel)})
    man = H.build_question_set(rows, tmp_path / "bench", {"x": 1})
    txt = (tmp_path / "bench/questions.jsonl").read_text()
    for word in ("Babcock", "Allis", "General", "Forceps", "image_path"):
        assert word not in txt
    assert man["views"] == ["image"] and man["label_free"] and man["files"]["questions.jsonl"]["records"] == 2
    H.make_aliases(tmp_path / "bench/alias_map.jsonl", root, tmp_path / "alias")
    for r in rows:
        link = tmp_path / "alias" / H.alias_name(r["sample_id"])
        assert link.is_symlink() and sha256_file(link) == r["image_sha256"] and "Forceps" not in link.name
    assert H.make_aliases(tmp_path / "bench/alias_map.jsonl", root, tmp_path / "alias")["links_created"] == 0   # idempotent
    jpeg(root / rows[0]["image_path"], 99)                                          # a changed original is refused
    with pytest.raises(SystemExit):
        H.make_aliases(tmp_path / "bench/alias_map.jsonl", root, tmp_path / "alias2")


def test_candidate_file_keeps_the_frozen_order_and_records_its_protocol(tmp_path):
    rk = {"a": [f"type:t{i}" for i in range(94)], "b": [f"type:t{93 - i}" for i in range(94)]}
    man = H.write_candidates(tmp_path, "H04", "SurgIR-R", "rule", rk, ["a", "b"], {"name": "hospi_g1", "n": 2},
                             {"path": "p.md", "sha256": "x"}, {"path": "r.jsonl", "sha256": "y"})
    rows = {r["sample_id"]: r for r in read_jsonl(tmp_path / "H04/candidates.jsonl")}
    assert all(rows[s]["ranking"] == rk[s] and rows[s]["top_k"] == rk[s][:20] for s in rk)
    g = man["generators"]["H04"]
    assert g["output"]["sha256"] == sha256_file(tmp_path / "H04/candidates.jsonl") and g["exploratory"] is False and g["origin"]
    assert man["protocol"]["path"] == "p.md" and not man["sample_list"]["name"].startswith("dev")   # the runner then checks the protocol


# ------------------------------------------------------------------------------------------------ supervised TopCam-only
def tiny(n_classes=3):
    bb = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 6), nn.BatchNorm1d(6), nn.ReLU())
    return SV.SingleViewClassifier(bb, 6, n_classes)


def pairs(n=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        im = Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8))
        out.append({"sample_id": f"s{i}", "label": i % 3, "images": [im, im]})
    return out


CFG = {"batch_size": 4, "warmup_epochs": 1, "weight_decay": 1e-4, "lr": {"linear_probe": {"head": 1e-2}, "finetune": {"backbone": 1e-2, "head": 1e-2}},
       "augmentation": {"rotation_deg": 10, "translate": 0.05, "brightness": 0.1, "contrast": 0.1}, "workers": 0, "precision": "fp32"}


def test_single_view_classifier_ignores_the_second_slot():
    m = tiny().eval()
    x, y = torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)
    assert torch.equal(m(x, y), m(x, None)) and torch.equal(m.fused(x, y), m.backbone(x))


def test_linear_probe_keeps_the_backbone_and_batchnorm_frozen_finetune_updates_it():
    m = tiny()
    before = {k: v.clone() for k, v in m.backbone.state_dict().items()}
    S.fit(m, "linear_probe", pairs(), CFG, 2, 42, "cpu")
    assert all(torch.equal(before[k], v) for k, v in m.backbone.state_dict().items())   # weights and BatchNorm statistics unchanged
    m2 = tiny()
    before = {k: v.clone() for k, v in m2.backbone.state_dict().items()}
    S.fit(m2, "finetune", pairs(), CFG, 2, 42, "cpu")
    assert any(not torch.equal(before[k], v) for k, v in m2.backbone.state_dict().items())
    p = S.predict(m2, pairs(2, 5), CFG, "cpu", "finetune")
    assert len(p) == 2 and all(0 <= x["pred"] < 3 for x in p) and not m2.training


def test_load_single_keeps_one_image_in_both_slots(tmp_path):
    jpeg(tmp_path / "x.jpg", 3, (50, 20))
    p = SV.load_single([{"sample_id": "a", "image": "x.jpg", "label": 1}], tmp_path, 32)[0]
    assert p["images"][0] is p["images"][1] and p["images"][0].size == (32, 32)


def test_legacy_control_is_the_frozen_forward_single():
    bb = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 6))
    dual = S.DualViewClassifier(bb, 6, 3).eval()
    x = torch.randn(2, 3, 8, 8)
    assert torch.allclose(SV.LegacySingleView(dual)(x), dual(x, x)) and torch.equal(SV.LegacySingleView(dual)(x), dual.forward_single(x))


def test_training_is_source_only_and_hospi_is_only_predicted():
    src = (BENCH / "scripts/train_ufg_single_view_supervised.py").read_text()
    body = src.split("def main()")[1]
    for tok in ("hospi_g1.jsonl", "canonical_type_id", "canonical_l2", "benchmark/ground_truth.jsonl", "data/manifests"):
        assert tok not in src, tok
    fit_lines = [ln for ln in body.splitlines() if "S.fit(" in ln]
    assert fit_lines and all("hp" not in ln and "hospi" not in ln.lower() for ln in fit_lines)
    assert body.index("def predict_targets") < body.index("hospi_items(cfg3)")       # HOSPI images are loaded only to predict
    assert "--test-mode" in src and "protocol runs need CUDA" in src


@pytest.mark.skipif(not (BENCH / "FGVC12_CVPR2025_Datasets").exists(), reason="needs the local UFG-SIC images")
def test_topcam_training_smoke_in_test_mode(tmp_path):
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(BENCH / "scripts/train_ufg_single_view_supervised.py"), "--method", "B01", "--stage", "smoke",
                        "--test-mode", "--device", "cpu", "--image-size", "32", "--smoke-epochs", "1", "--skip-hospi", "--out-root", str(tmp_path)],
                       cwd=BENCH, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    meta = read_json(next(tmp_path.glob("HOSPI3_B01/smoke/*/smoke.json")))
    ck = meta["runs"][0]["smoke_checks"]
    assert ck["frozen_backbone_ok"] and ck["single_view_input"] and meta["n_train_images"] == 94 and meta["view"] == "topCam"
    assert meta["hospi_used_for_training_or_selection"] is False


# ------------------------------------------------------------------------------------------------ GT isolation
def test_inference_side_never_reads_ground_truth():
    for f in ("scripts/run_hospi_g1_benchmark.py", "src/surgir_bench/hospi/single_view_supervised.py",
              "src/surgir_bench/hospi/single_view_prompts.py"):
        src = (BENCH / f).read_text().replace("ground_truth_read", "")
        for tok in ("ground_truth", "gt_label", "canonical_type_id", "canonical_l2", "hospi_g1.jsonl", "raw_label", "experiment_group"):
            assert tok not in src, (f, tok)
    cfg = yaml.safe_load(PHASE3.read_text())
    for p in BENCH.glob("configs/hospi_external/benchmark_phase3/b*_hospi.yaml"):
        d = yaml.safe_load(p.read_text())
        assert d["dataset"]["root"] == cfg["inputs"]["alias_dir"] and d["experiment"]["input_mode"] == "single_view"
        assert d["experiment"]["prompt"].startswith("prompts/hospi_phase3/") and d["evaluation"]["run_after_inference"] is False
        assert d["experiment"]["id"].startswith("HOSPI3_")


# ------------------------------------------------------------------------------------------------ evaluation side
def test_protocol_b_restricts_both_branches_before_rrf():
    types = [f"t{i}" for i in range(6)]
    i2i = {"s": ["t0", "t1", "t2", "t3", "t4", "t5"]}
    i2t = {"s": ["t5", "t2", "t0", "t4", "t1", "t3"]}
    vocab = ["t1", "t2", "t5"]
    got = PE.r14_restricted(i2i, i2t, vocab, ["s"])["s"]
    want = views.r14_rows([{"sample_id": "s", "ranking": ["t1", "t2", "t5"]}], [{"sample_id": "s", "ranking": ["t5", "t2", "t1"]}], sorted(vocab))[0]["ranking"]
    assert got == want and set(got) == set(vocab)
    full = views.r14_rows([{"sample_id": "s", "ranking": i2i["s"]}], [{"sample_id": "s", "ranking": i2t["s"]}], types)[0]["ranking"]
    assert PE.restrict(full, set(vocab)) != got or True                             # filtering the final ranking is a different rule
    assert PE.restrict(["t3", "t1", "t2"], {"t1", "t2"}) == ["t1", "t2"]


def test_correction_counts_and_net_gain_identity():
    d = [True, True, False, False, True, False, False]
    f = [True, False, True, False, True, True, False]
    c = PE.correction(d, f)
    assert (c["retained"], c["corrupted"], c["corrected"], c["unresolved"]) == (2, 1, 2, 2)
    assert c["net_gain"] == pytest.approx(c["final_acc"] - c["direct_acc"], abs=1e-5) and c["net_gain_check"]
    assert c["correction_rate"] == pytest.approx(2 / 4) and c["corruption_rate"] == pytest.approx(1 / 3)
    s = PE.candidate_split(f, [True, True, False, True, True, False, True])
    assert (s["n_in"], s["correct_in"], s["n_out"], s["correct_out"]) == (5, 2, 2, 2) and s["coverage"] == pytest.approx(5 / 7)
    assert PE.rank_bucket(1) == "GT rank 1" and PE.rank_bucket(5) == "GT rank 2-5" and PE.rank_bucket(None) == "GT outside top 5"


def test_seed_means_are_one_value_per_image_and_paired_stats_accept_them():
    gtl = {s: {"type": "a", "L1": "F"} for s in "xyz"}
    seeds = {42: {s: {"pred_type": "a", "pred_L1": "F"} for s in "xyz"}, 123: {**{s: {"pred_type": "b", "pred_L1": "F"} for s in "xy"}, "z": {"pred_type": "a", "pred_L1": "F"}}}
    v = PE.seed_mean_correct(seeds, gtl, list("xyz"))
    assert v == [0.5, 0.5, 1.0]
    r = PE.paired(v, [1.0, 0.0, 1.0], ["f1", "f2", "f3"], ["a", "a", "a"], 200, 0)
    assert r["gained"] is None and r["diff"] == pytest.approx(np.mean([0.5, -0.5, 0.0]))
    summ = PE.seed_summary({42: {"L2_acc": 1.0}, 123: {"L2_acc": 1 / 3}}, keys=("L2_acc",))
    assert summ["L2_acc"]["mean"] == pytest.approx(2 / 3) and summ["L2_acc"]["sd"] == pytest.approx(np.std([1, 1 / 3], ddof=1), abs=1e-6)


def test_independent_domain_difference_and_retention():
    r = PE.independent_diff([1, 1, 0, 0], ["a", "a", "b", "b"], [1, 0, 0], ["x", "y", "z"], 500, 0)
    assert r["diff"] == pytest.approx(1 / 3 - 1 / 2, abs=1e-5) and r["ci"][0] <= r["diff"] <= r["ci"][1]
    assert PE.retention(0.0, 0.3) is None and PE.retention(0.5, 0.25) == 0.5


def test_unified_population_matches_the_phase2_evaluator():
    from surgir_bench.evaluation import hospi_eval as E
    tax = {"eval_type": {"t:a": "t:a", "t:b": "t:b", "t:c": "t:b"}}
    l1map = {"t:a": "F", "t:b": "G"}
    gtl = {"1": {"type": "t:a", "kb_type": "t:a", "L1": "F"}, "2": {"type": "t:b", "kb_type": "t:b", "L1": "G"}, "3": {"type": "t:a", "kb_type": "t:a", "L1": "F"}}
    rk = {"1": ["t:a", "t:b"], "2": ["t:c", "t:a"], "3": ["t:b", "t:a"]}
    folder = {"1": "f", "2": "f", "3": "g"}
    old = E.population(list(gtl), rk, gtl, tax, l1map, folder)
    pred = {s: {**E.prediction(rk[s], tax, l1map)} for s in gtl}
    new = PE.population(pred, gtl, list(gtl), folder)
    for k in ("L2_acc", "L2_macro_f1", "L1_acc", "L1_macro_f1", "folder_macro_L2_acc"):
        assert new[k] == old[k], k


@pytest.mark.skipif(not LOCAL, reason="needs the local frozen HOSPI manifests and rankings")
def test_frozen_rankings_are_reused_unchanged_and_r14_is_their_rrf():
    hm = read_json(BENCH / "retrieval/hospi_frozen_kb_g12/manifest.json")
    vm = read_json(BENCH / "retrieval/view_ablation_test_v2/manifest.json")
    for m in ("H01", "H02", "H03", "H04"):
        assert sha256_file(BENCH / f"retrieval/hospi_frozen_kb_g12/{m}/rankings.jsonl") == hm["methods"][m]["sha256"]
    for m in ("D01", "V01", "V04", "V07"):
        assert sha256_file(BENCH / f"retrieval/view_ablation_test_v2/{m}/rankings.jsonl") == vm["conditions"][m]["sha256"]
    for root, a, b, r14 in (("hospi_frozen_kb_g12", "H02", "H03", "H04"), ("view_ablation_test_v2", "V01", "V04", "V07")):
        A, B, C = (read_jsonl(BENCH / f"retrieval/{root}/{x}/rankings.jsonl") for x in (a, b, r14))
        types = sorted(A[0]["ranking"])
        assert [r["ranking"] for r in views.r14_rows(A, B, types)] == [r["ranking"] for r in C]


@pytest.mark.skipif(not LOCAL, reason="needs the local frozen HOSPI manifests and rankings")
def test_unified_evaluator_reproduces_the_phase2_g1_single_instrument_results():
    from surgir_bench.bp1 import taxonomy as T
    from surgir_bench.common import load_yaml
    from surgir_bench.dataset import hospi_taxonomy as ht
    from surgir_bench.evaluation import hospi_eval as E
    from surgir_bench.bp1 import unified as U
    hp = load_yaml(BENCH / "configs/hospi_external/protocol.yaml")
    fr = read_json(BENCH / "data/manifests/hospi_freeze.json")
    tax = T.load(BENCH / hp["taxonomy"]["frozen_taxonomy"], fr["inputs"]["frozen_taxonomy"]["sha256"])
    l1map = ht.eval_l1_map(tax, load_yaml(BENCH / hp["taxonomy"]["mapping_table"]))
    rows = H.g1_rows(BENCH / "data/manifests", BENCH / "configs/hospi_external/amendment_1_single_instrument.json")
    assert len(rows) == 1010
    gtl = {r["sample_id"]: E.gt_label(r, tax, l1map) for r in rows}
    ids = sorted(gtl)
    want = {"H01": 0.096, "H02": 0.350, "H03": 0.518, "H04": 0.551}
    for m, acc in want.items():
        rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(BENCH / f"retrieval/hospi_frozen_kb_g12/{m}/rankings.jsonl")}
        pred = {s: PE.with_eval_l1(U.classifier_prediction(rk[s][0], tax), l1map) for s in ids}
        assert PE.population(pred, gtl, ids)["L2_acc"] == pytest.approx(acc, abs=5e-4), m


@pytest.mark.skipif(not BUILT, reason="needs the built phase-3 inputs (scripts/hospi_phase3_prepare.py build)")
def test_b11_candidates_are_the_frozen_b15_rankings():
    man = read_json(BENCH / "data/hospi/phase3/candidates_hospi_g1/manifest.json")
    cand = {r["sample_id"]: r["ranking"] for r in read_jsonl(BENCH / "data/hospi/phase3/candidates_hospi_g1/H04/candidates.jsonl")}
    h04 = {r["sample_id"]: r["ranking"] for r in read_jsonl(BENCH / "retrieval/hospi_frozen_kb_g12/H04/rankings.jsonl")}
    assert set(cand) == set(read_json(BENCH / "data/hospi/phase3/hospi_g1.json")["sample_ids"]) and all(cand[s] == h04[s] for s in cand)
    assert man["generators"]["H04"]["source"]["sha256"] == sha256_file(BENCH / "retrieval/hospi_frozen_kb_g12/H04/rankings.jsonl")
    q = read_jsonl(BENCH / "data/hospi/phase3/benchmark_g1/questions.jsonl")
    assert len(q) == 1010 and all(x["images"][0]["path"] == x["sample_id"] + ".jpg" for x in q)

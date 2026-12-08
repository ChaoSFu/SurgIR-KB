"""Next Generation phase 6: cache keys of thinking / replicates, reference-image gate, dev GT, freeze, smoke check, effects."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from surgir_bench.methods.candidate_rec import input_key
from surgir_bench.models.api_client import APIVLMClient

BENCH = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def api(thinking: bool, seed: int, send_seed: bool = True) -> APIVLMClient:
    return APIVLMClient({"provider": "openai_compatible", "name": "m", "base_url": "https://example.invalid/v1", "image_detail": "high",
                         "extra_body": {"enable_thinking": thinking}, "send_seed": send_seed},
                        {"temperature": 0, "max_output_tokens": 8192, "seed": seed, "timeout": 600})


# ----------------------------------------------------------------------------- cache keys and requests
def test_cache_key_separates_thinking_and_replicate_seeds():
    parts = ["prompt with candidates A, B, C"]
    k_off, k_on = input_key(api(False, 1001), parts), input_key(api(True, 1001), parts)
    assert k_off != k_on                                                 # thinking on / off never share a prediction
    assert input_key(api(False, 1001), parts) != input_key(api(False, 2002), parts)     # replicates never share one
    assert input_key(api(False, 1001), parts) == k_off                   # identical configuration and input: one call


def test_off_and_on_requests_differ_only_in_enable_thinking():
    off, on = api(False, 1001)._payload_parts(["x"]), api(True, 1001)._payload_parts(["x"])
    assert off["seed"] == on["seed"] == 1001 and off["temperature"] == on["temperature"] == 0
    assert {k: v for k, v in off.items() if k != "enable_thinking"} == {k: v for k, v in on.items() if k != "enable_thinking"}
    assert off["enable_thinking"] is False and on["enable_thinking"] is True
    old = APIVLMClient({"provider": "openai_compatible", "name": "m", "base_url": "https://example.invalid/v1"}, {"seed": 42})
    assert "send_seed" not in old.fingerprint() and "seed" not in old._payload_parts(["x"])   # phase-5 requests unchanged


def test_runs_started_together_send_an_identical_input_once(built, tmp_path):
    """The conditions of one replicate run at the same time over one cache: a shared input (T0 / T2 with equal top 5) is one call."""
    import threading
    import time

    from test_e4new import _cfg, _runner

    from surgir_bench.common import read_jsonl
    runners = []
    for i in range(2):
        cfg = _cfg(built, tmp_path)
        cfg["output"]["root"] = str(tmp_path / f"res{i}")
        r = _runner(cfg)
        slow = r.client.predict_parts

        def predict(parts, slow=slow):
            time.sleep(0.2)                                                 # both runs reach the same input before either stores it
            return slow(parts)
        r.client.predict_parts = predict
        runners.append(r)
    dirs = [None, None]
    threads = [threading.Thread(target=lambda i=i: dirs.__setitem__(i, runners[i].run())) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    recs = [read_jsonl(d / "predictions.jsonl") for d in dirs]
    keys = {x["inference_cache"]["key"] for rs in recs for x in rs if x["status"] == "success"}
    assert sum(r.client.calls for r in runners) == len(keys)                # without the lock: up to twice as many calls
    assert sum(x["vlm_call"] for rs in recs for x in rs) == len(keys)


# ----------------------------------------------------------------------------- reference-image gate
def test_reference_images_are_blocked_for_api_without_an_authorization_record(tmp_path):
    from surgir_bench.runner import check_reference_image_authorization as gate
    assert gate("local", {"knowledge": "names_image"}) is None and gate("mock", {}) is None
    with pytest.raises(SystemExit, match="blocked"):
        gate("api", {"knowledge": "names_image"})
    bad = tmp_path / "auth.yaml"
    bad.write_text("authorized_by: x\ndate: 2026-12-08\nscope: [vendor_reference_images]\nstatement: ok\n")
    with pytest.raises(SystemExit, match="not a complete authorization record"):
        gate("api", {"reference_image_authorization": str(bad)})
    good = tmp_path / "auth_ok.yaml"
    good.write_text("authorized_by: owner\ndate: 2026-12-08\nscope: [vendor_reference_images, external_api]\nstatement: rights obtained\n")
    info = gate("api", {"reference_image_authorization": str(good)})
    assert info["authorized_by"] == "owner" and len(info["sha256"]) == 64


# ----------------------------------------------------------------------------- dev ground truth
def test_dev_gt_is_dev_only_and_tamper_checked(tmp_path):
    from surgir_bench.common import sha256_file
    from surgir_bench.evaluation.dev_gt import load_dev_gt, make_dev_gt
    bench = tmp_path / "bench"
    bench.mkdir()
    rows = [{"sample_id": f"s{i}", "class_id": "c", "L1": "F", "L2": "X", "L3": None} for i in range(4)]
    (bench / "ground_truth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (bench / "benchmark_manifest.json").write_text(json.dumps({"content_hash": "h", "files": {"ground_truth.jsonl": {"sha256": sha256_file(bench / "ground_truth.jsonl")}}}))
    dev, test = tmp_path / "dev.json", tmp_path / "test_v2.json"
    dev.write_text(json.dumps({"name": "dev_v2", "sample_ids": ["s0", "s2"]}))
    test.write_text(json.dumps({"name": "test_v2", "sample_ids": ["s1"]}))
    with pytest.raises(SystemExit, match="not a dev split"):
        make_dev_gt(bench, test, tmp_path / "x.jsonl")
    man = make_dev_gt(bench, dev, tmp_path / "dev_gt.jsonl")
    gt, _ = load_dev_gt(tmp_path / "dev_gt.jsonl", ["s0", "s2"])
    assert man["n"] == 2 and set(gt) == {"s0", "s2"}
    (tmp_path / "dev_gt.jsonl").write_text((tmp_path / "dev_gt.jsonl").read_text() + "\n")
    with pytest.raises(SystemExit, match="does not match"):
        load_dev_gt(tmp_path / "dev_gt.jsonl")


# ----------------------------------------------------------------------------- smoke check
def write_run(d: Path, think: bool, rows: list[dict], generation=None):
    d.mkdir(parents=True)
    meta = {"status": "completed", "generation": generation or {"temperature": 0, "max_output_tokens": 8192, "seed": 1001},
            "model": {"provider": "p", "name": "m", "image_detail": "high", "extra_body": {"enable_thinking": think}, "send_seed": True},
            "prompt": {"sha256": "abc"}, "method_params": {"knowledge": "names", "top_k": 5},
            "candidate_rec": {"inference_cache": "results/_vlm_input_cache_ng6_r1"}}
    (d / "experiment_metadata.json").write_text(json.dumps(meta))
    (d / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_smoke_check_detects_thinking_truncation_and_order(tmp_path):
    sc = load_script("ng6_smoke_check")
    cand = {"B0": {"s1": ["a", "b", "c", "d", "e", "f"]}, "H4": {"s1": ["b", "a", "c", "d", "e"]}}
    ok = {"sample_id": "s1", "status": "success", "parse": {"status": "ok"}, "candidates": {"types": ["a", "b", "c", "d", "e"]},
          "extra": {"finish_reason": "stop", "reasoning_content_present": False}, "reasoning_tokens": 0, "output_tokens": 40}
    write_run(tmp_path / "off", False, [ok])
    assert sc.check("T0", tmp_path / "off", cand)["issues"] == []
    write_run(tmp_path / "on_no_reasoning", True, [ok])
    assert any("no reasoning" in x for x in sc.check("T1", tmp_path / "on_no_reasoning", cand)["issues"])
    cut = dict(ok, extra={"finish_reason": "length", "reasoning_content_present": True}, reasoning_tokens=9000, output_tokens=8192)
    write_run(tmp_path / "on_cut", True, [cut])
    assert any("output limit" in x for x in sc.check("T1", tmp_path / "on_cut", cand)["issues"])
    write_run(tmp_path / "h4_wrong_order", False, [ok])
    assert any("differ from the frozen H4" in x for x in sc.check("T2", tmp_path / "h4_wrong_order", cand)["issues"])
    assert sc.request_view(json.loads((tmp_path / "off" / "experiment_metadata.json").read_text())) == \
        sc.request_view(json.loads((tmp_path / "on_cut" / "experiment_metadata.json").read_text()))    # only enable_thinking differs


# ----------------------------------------------------------------------------- effects on replicate means
def test_interaction_is_a_difference_of_paired_effects():
    e = load_script("eval_ng6")
    mean = {"T0": {"s": 1 / 3}, "T1": {"s": 2 / 3}, "T2": {"s": 0.0}, "T3": {"s": 1.0}}
    terms = e.EFFECTS["reasoning_x_hierarchy ((T3-T1)-(T2-T0))"]
    assert e.effect_values(mean, terms, ["s"])[0] == pytest.approx((1.0 - 2 / 3) - (0.0 - 1 / 3))
    assert e.PRIMARY["6B"] == ("hierarchy_on (T3-T1)", "reasoning_x_hierarchy ((T3-T1)-(T2-T0))")


def test_phase6_scripts_refuse_test_splits(tmp_path, monkeypatch):
    sl = tmp_path / "test_v2_seed42.json"
    sl.write_text(json.dumps({"name": "test_v2", "sample_ids": ["x"]}))
    for name in ("eval_ng6a", "eval_ng6", "ng6_prepare"):
        mod = load_script(name)
        monkeypatch.setattr(sys, "argv", ["x", "--sample-list", str(sl)])
        with pytest.raises(SystemExit, match="dev_v2 only"):
            mod.main()

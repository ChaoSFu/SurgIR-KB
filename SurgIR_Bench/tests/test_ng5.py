"""Next Generation phase 5 (cross-VLM): zero-shot input cache, config builder, smoke list, statistics (offline)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from surgir_bench.methods.zero_shot import ZeroShotMethod
from surgir_bench.models.base import VLMResult

BENCH = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- zero-shot input cache (M0)
class CountingClient:
    backend, name = "mock", "counting"
    gen_cfg = {"temperature": 0, "max_output_tokens": 512, "timeout": 5}

    def __init__(self):
        self.requests = []

    def needs_png_bytes(self):
        return False

    def fingerprint(self):
        return {"provider": "test", "name": self.name}

    def predict_batch(self, batch):
        self.requests += batch
        return [VLMResult(raw_response=json.dumps({"L1": "Scissors", "L2": f"answer {len(self.requests)}", "L3": "Unknown"})) for _ in batch]


@pytest.fixture()
def pairs(tmp_path):
    for name, colour in (("a_top", (10, 10, 10)), ("a_side", (20, 20, 20)), ("b_top", (30, 30, 30)), ("b_side", (40, 40, 40))):
        Image.new("RGB", (8, 8), colour).save(tmp_path / f"{name}.png")
    q = lambda sid, p: {"sample_id": sid, "images": [{"view": "topCam", "path": f"{p}_top.png"}, {"view": "sideView", "path": f"{p}_side.png"}]}  # noqa: E731
    return tmp_path, [q("s1", "a"), q("s2", "a"), q("s3", "b")]          # s1 and s2: the same image pair


def test_zero_shot_cache_sends_identical_inputs_once(pairs, tmp_path):
    root, qs = pairs
    client = CountingClient()
    m = ZeroShotMethod(client, "Identify the instrument.", "v1", "sha", "dual_view", root, {}, "NG5M0", "run1", cache_root=tmp_path / "cache")
    recs = m.run_batch(qs)
    assert len(client.requests) == 2                                   # duplicate pair sent once
    assert [r["vlm_call"] for r in recs] == [True, False, True]
    assert recs[0]["prediction"] == recs[1]["prediction"]
    assert client.requests[0][1] == "Identify the instrument."         # request unchanged: images then the prompt
    again = ZeroShotMethod(client, "Identify the instrument.", "v1", "sha", "dual_view", root, {}, "NG5M0", "run2", cache_root=tmp_path / "cache").run_batch(qs)
    assert len(client.requests) == 2 and all(r["inference_cache"]["hit"] for r in again)    # a later run reuses the cache
    assert again[0]["inference_cache"]["source_run"] == "run1"


def test_zero_shot_without_cache_is_unchanged(pairs):
    root, qs = pairs
    client = CountingClient()
    recs = ZeroShotMethod(client, "Identify.", "v1", "sha", "dual_view", root, {}, "E1", "run").run_batch(qs)
    assert len(client.requests) == 3 and all("inference_cache" not in r for r in recs)


def test_cache_key_separates_models(pairs, tmp_path):
    root, qs = pairs
    c1, c2 = CountingClient(), CountingClient()
    c2.name = "other-model"
    c2.fingerprint = lambda: {"provider": "test", "name": "other-model"}
    ZeroShotMethod(c1, "p", "v1", "sha", "dual_view", root, {}, "X", "r1", cache_root=tmp_path / "c").run_batch(qs[:1])
    recs = ZeroShotMethod(c2, "p", "v1", "sha", "dual_view", root, {}, "X", "r2", cache_root=tmp_path / "c").run_batch(qs[:1])
    assert len(c2.requests) == 1 and recs[0]["vlm_call"]                # never another model's prediction


# ----------------------------------------------------------------------------- config builder, smoke list
def test_api_model_block_is_copied_not_guessed():
    g = load_script("ng5_make_api_configs")
    meta = {"model": {"backend": "api", "provider": "openai_compatible", "name": "model-x", "base_url": "https://example.invalid/v1",
                      "api_key_env": "VLM_API_KEY", "api_key_set": True, "image_detail": "high", "max_tokens_param": "max_tokens", "pricing": {"input_per_1m_tokens": 1}}}
    b = g.model_block(meta)
    assert b["name"] == "model-x" and b["base_url"] == "https://example.invalid/v1" and b["api_key_env"] == "VLM_API_KEY"
    assert "api_key_set" not in b and b["extra_body"] == {} and b["reasoning"] is None
    with pytest.raises(SystemExit):
        g.model_block({"model": {"backend": "local", "name": "Qwen"}})


def test_smoke_pairs_are_fixed_label_free_and_unique():
    p = load_script("ng5_prepare")
    q = lambda sid, t, s: {"sample_id": sid, "images": [{"view": "topCam", "sha256": t}, {"view": "sideView", "sha256": s}]}  # noqa: E731
    qs = [q(f"s{i}", f"t{i % 5}", f"x{i % 5}") for i in range(12)]   # 5 unique pairs, duplicated
    a, b = p.smoke_pairs(qs), p.smoke_pairs(list(reversed(qs)))
    assert a == b and len(a) == 3 and len({p.pair_key(next(x for x in qs if x["sample_id"] == s)) for s in a}) == 3
    with pytest.raises(SystemExit, match="dev_v2 only"):
        p.refuse_test(Path("test_v2_seed42.json"), {"name": "test_v2"})


# ----------------------------------------------------------------------------- statistics
def test_holm_adjustment():
    e = load_script("eval_ng5")
    h = e.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h == {"a": 0.03, "c": 0.06, "b": 0.06}                     # 3 x 0.01, max(2 x 0.03, .), max(1 x 0.04, 0.06)
    assert e.holm({"x": 0.6, "y": 0.9}) == {"x": 1.0, "y": 1.0}            # capped at 1 and kept monotone


def test_interaction_bootstrap_on_paired_records():
    e = load_script("eval_ng5")
    # model A gains on records 0-3 and model B on none: interaction -4/8 per record
    dA = np.array([1, 1, 1, 1, 0, 0, 0, 0], float)
    dB = np.zeros(8)
    r = e.cluster_bootstrap(list(dB - dA), [f"g{i}" for i in range(8)], n_resamples=2000)
    assert r["mean"] == -0.5 and r["ci95"][1] < 0 and r["p_boot"] >= 1 / 2000
    same = e.cluster_bootstrap([0.0] * 8, ["g"] * 8, n_resamples=500)
    assert same["mean"] == 0 and same["p_boot"] == 1.0


def test_evaluator_refuses_test_splits(tmp_path, monkeypatch):
    import sys
    e = load_script("eval_ng5")
    sl = tmp_path / "test_v2_seed42.json"
    sl.write_text(json.dumps({"name": "test_v2", "sample_ids": ["x"]}))
    monkeypatch.setattr(sys, "argv", ["x", "--sample-list", str(sl)])
    with pytest.raises(SystemExit, match="dev_v2 only"):
        e.main()

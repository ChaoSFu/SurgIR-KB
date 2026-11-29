"""Mock end-to-end runs: label-leakage isolation, ground-truth isolation, resume, selection, config guards."""
from __future__ import annotations

import io

import pytest
from conftest import BENCH, make_args, mock_cfg

from surgir_bench.common import read_json, read_jsonl
from surgir_bench.dataset.questions import select
from surgir_bench.evaluation.evaluate import evaluate_run
from surgir_bench.runner import Runner

METZ = '{"L1": "Scissors", "L2": "Metzenbaum Scissors", "L3": "Curved, 7 inch"}'


def _run(cfg, **args):
    r = Runner(cfg, make_args(**args))
    r.prepare()
    return r, r.run()


def test_no_label_or_path_reaches_the_model(built, tmp_path):
    r, run_dir = _run(mock_cfg(built, tmp_path / "res"))
    gt = read_jsonl(built.benchmark / "ground_truth.jsonl")
    forbidden = {g["original_label"] for g in gt} | {g["L2"] for g in gt} | {g["sample_id"] for g in gt} | {"topCam", "sideView", ".png", "fgvc12"}
    prompt = (r.prompt_path).read_text()
    for call in r.client.received:
        assert call["prompt"] == prompt and call["n_images"] == 2
        for word in forbidden:
            assert word.lower() not in call["prompt"].lower()
        for im in call["image_attrs"]:
            assert im["info"] == {} and not im["filename"]
    # API-style payload: clean PNG re-encoding without text / EXIF chunks
    from surgir_bench.models.base import prepare_image
    from PIL import Image, PngImagePlugin
    src = built.root / gt[0]["tray"].join(["", ""]) if False else built.root / read_jsonl(built.benchmark / "questions.jsonl")[0]["images"][0]["path"]
    meta = PngImagePlugin.PngInfo()
    meta.add_text("label", "SCISSORS METZ CURVED 7")
    tagged = tmp_path / "tagged.png"
    Image.open(src).save(tagged, pnginfo=meta)
    p = prepare_image(tagged, encode_png=True)
    assert b"SCISSORS" not in p.png_bytes and b"tEXt" not in p.png_bytes and Image.open(io.BytesIO(p.png_bytes)).info.get("label") is None


def test_inference_runs_without_ground_truth_file(built, tmp_path):
    gt_file = built.benchmark / "ground_truth.jsonl"
    hidden = tmp_path / "gt_hidden.jsonl"
    gt_file.rename(hidden)
    try:
        cfg = mock_cfg(built, tmp_path / "res")
        r, run_dir = _run(cfg, no_eval=True)
        assert len(read_jsonl(run_dir / "predictions.jsonl")) == len(r.samples)
    finally:
        hidden.rename(gt_file)
    m = evaluate_run(run_dir, built.benchmark, r.cfg["evaluation"]["aliases"] and __import__("pathlib").Path(cfg["evaluation"]["aliases"]))
    assert m["n_samples"] == len(r.samples)


def test_smoke_metz_sample_fully_correct(built, tmp_path):
    cfg = mock_cfg(built, tmp_path / "res", responses=[METZ])
    q = [x for x in read_jsonl(built.benchmark / "questions.jsonl")
         if x["images"][0]["path"] == "minor_tray_images_fgvc12/SCISSORS METZ CURVED 7/topCam/09_topCam.png"]
    r, run_dir = _run(cfg, sample_id=[q[0]["sample_id"]])
    from pathlib import Path
    m = evaluate_run(run_dir, built.benchmark, Path(cfg["evaluation"]["aliases"]))
    o = m["overall"]
    assert o["L1_accuracy"]["e2e"] == o["L2_accuracy"]["e2e"] == o["L3_strict_accuracy"]["e2e"] == o["hierarchical_exact_match"]["e2e"] == 1.0
    rec = read_jsonl(run_dir / "predictions.jsonl")[0]
    assert rec["images_sent"][0]["view"] == "topCam" and rec["images_sent"][1]["view"] == "sideView"
    for f in ("experiment_config.json", "experiment_metadata.json", "metrics.json", "metrics_by_tray.csv", "metrics_by_family.csv",
              "metrics_by_class.csv", "attribute_metrics.csv", "confusion_pairs.csv", "error_cases.jsonl", "evaluated_results.jsonl",
              "confusion_matrix_L1.png", "confusion_matrix_L2.png", "report.md"):
        assert (run_dir / f).exists(), f
    assert "MOCK BACKEND" in (run_dir / "report.md").read_text()


def test_resume_reruns_only_service_errors(built, tmp_path):
    out = tmp_path / "res"
    r1, d1 = _run(mock_cfg(built, out, responses=["not json at all"], fail_first=2), no_eval=True)
    recs = {x["sample_id"]: x for x in read_jsonl(d1 / "predictions.jsonl")}
    n = len(r1.samples)
    assert sum(x["status"] == "inference_error" for x in recs.values()) == 2
    assert sum(x["status"] == "parse_error" for x in recs.values()) == n - 2
    r2, d2 = _run(mock_cfg(built, out, responses=["not json at all"]), resume=True, no_eval=True)
    assert d2 == d1
    assert r2.client.calls == 2                     # parse errors are never re-asked, only the 2 service errors
    meta = read_json(d2 / "experiment_metadata.json")
    assert meta["counts"]["inference_error"] == 0 and len(meta["sessions"]) == 2
    # default (no --resume): an identical complete run is reused, nothing is sent again
    r3, d3 = _run(mock_cfg(built, out, responses=["not json at all"]), no_eval=True)
    assert d3 == d1 and r3.client.calls == 0
    # --new-run forces a fresh directory
    r4, d4 = _run(mock_cfg(built, out, responses=["not json at all"]), new_run=True, no_eval=True)
    assert d4 != d1 and r4.client.calls == n


def test_resume_refuses_changed_configuration(built, tmp_path):
    out = tmp_path / "res"
    _run(mock_cfg(built, out, responses=[METZ]), no_eval=True)
    cfg = mock_cfg(built, out, responses=[METZ])
    cfg["generation"]["max_new_tokens"] = 7
    with pytest.raises(SystemExit, match="max_new_tokens"):
        _run(cfg, resume=True, no_eval=True)
    cfg2 = mock_cfg(built, out, responses=["other"])
    with pytest.raises(SystemExit, match="responses_sha256"):
        _run(cfg2, resume=True, no_eval=True)


def test_image_hash_mismatch_stops_the_run(built, tmp_path):
    q = read_jsonl(built.benchmark / "questions.jsonl")[0]
    p = built.root / q["images"][1]["path"]
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="verification FAILED"):
        _run(mock_cfg(built, tmp_path / "res"))


def test_seeded_selection_is_deterministic_and_spread(built):
    qs = read_jsonl(built.benchmark / "questions.jsonl")
    a = select(qs, limit=4, seed=42)
    b = select(list(reversed(qs)), limit=4, seed=42)
    assert [x["sample_id"] for x in a] == [x["sample_id"] for x in b]
    assert {x["sample_id"].split("_")[1] for x in a} == {"major", "minor"}
    folders = [tuple(x["images"][0]["path"].split("/")[:2]) for x in a]
    assert len(set(folders)) == len(folders)
    pairs = [tuple(im["sha256"] for im in x["images"]) for x in a]
    assert len(set(pairs)) == len(pairs)                    # byte-identical major/minor duplicates are not both drawn
    assert select(qs, trays=["major"]) and all(x["sample_id"].startswith("ufg_major") for x in select(qs, trays=["major"]))
    assert all("CLAMP KELLY 6" in x["images"][0]["path"] for x in select(qs, class_names=["clamp kelly 6"]))


def test_api_client_requires_env_key_and_never_stores_it(built, tmp_path, monkeypatch):
    from surgir_bench.models.api_client import APIConfigError, APIVLMClient
    monkeypatch.delenv("TEST_VLM_KEY", raising=False)
    c = APIVLMClient({"backend": "api", "name": "m", "base_url": "https://example.invalid/v1", "api_key_env": "TEST_VLM_KEY"}, {})
    with pytest.raises(APIConfigError, match="TEST_VLM_KEY"):
        c.load()
    monkeypatch.setenv("TEST_VLM_KEY", "sk-secret-123")
    assert "sk-secret-123" not in str(c.describe()) and "sk-secret-123" not in str(c.fingerprint())
    from surgir_bench.models.base import prepare_image
    q = read_jsonl(built.benchmark / "questions.jsonl")[0]
    ims = [prepare_image(built.root / im["path"], encode_png=True) for im in q["images"]]
    body = c.request_preview(ims, "PROMPT")
    content = body["messages"][0]["content"]
    assert [p["type"] for p in content] == ["image_url", "image_url", "text"] and "sk-secret" not in str(body)
    assert "tools" not in body and body["model"] == "m"


def test_api_retries_only_transport_errors(monkeypatch):
    from surgir_bench.models.api_client import APIVLMClient
    from surgir_bench.models.base import PreparedImage

    class Resp:
        def __init__(self, code, payload=None):
            self.status_code, self._p, self.text = code, payload, str(payload)

        def json(self):
            return self._p

    calls = []

    class Sess:
        def __init__(self, seq):
            self.seq = seq

        def post(self, *a, **k):
            calls.append(1)
            return self.seq.pop(0)

    monkeypatch.setenv("K", "x")
    monkeypatch.setattr("time.sleep", lambda s: None)
    ok = {"choices": [{"message": {"content": "garbage answer"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 3}, "model": "m-2026"}
    c = APIVLMClient({"name": "m", "base_url": "https://x/v1", "api_key_env": "K"}, {"max_retries": 3})
    img = PreparedImage(image=None, original_size=(1, 1), sent_size=(1, 1), png_bytes=b"\x89PNG")
    c._session = Sess([Resp(503), Resp(429), Resp(200, ok)])
    r = c.predict([img, img], "p")
    assert r.status == "success" and r.attempts == 3 and r.raw_response == "garbage answer" and len(calls) == 3
    assert r.input_tokens == 10 and r.output_tokens == 3 and r.cost_usd is None and r.model_version == "m-2026"
    calls.clear()
    c._session = Sess([Resp(401, {"error": "bad key"})])
    r = c.predict([img, img], "p")
    assert r.status == "inference_error" and len(calls) == 1          # auth error: no retry


def test_local_client_rejects_placeholder_and_text_only_checkpoints(tmp_path):
    import json
    from surgir_bench.models.local_qwen import LocalModelError, inspect_checkpoint
    with pytest.raises(LocalModelError, match="does not exist"):
        inspect_checkpoint(tmp_path / "nope")
    d = tmp_path / "text_only"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text", "architectures": ["Qwen3_5ForCausalLM"]}))
    with pytest.raises(LocalModelError, match="not a multimodal"):
        inspect_checkpoint(d)


def test_decoding_overlays_merge_and_are_recorded(built, tmp_path):
    from surgir_bench.common import read_json
    from surgir_bench.runner import Runner, load_config
    base = BENCH / "configs/e1_mock.yaml"
    cfg = load_config(base, {"dataset_root": str(built.root), "benchmark_root": str(built.benchmark), "output_dir": str(tmp_path / "res")},
                      ["generation.seed=2"], ["configs/decoding/thinking_local_qwen.yaml"])
    assert cfg["model"]["enable_thinking"] is True and cfg["generation"]["do_sample"] is True
    assert cfg["generation"]["max_new_tokens"] == 8192 and cfg["generation"]["seed"] == 2               # --set after the overlay
    assert cfg["model"]["backend"] == "mock" and cfg["_overlays"][0]["path"] == "configs/decoding/thinking_local_qwen.yaml"
    api = load_config(BENCH / "configs/e1_closed_vlm_api.example.yaml", {}, None, ["configs/decoding/api_provider_default.yaml"])
    assert api["generation"]["temperature"] is None and api["generation"]["max_output_tokens"] == 8192 and api["generation"]["timeout"] == 600
    with pytest.raises(SystemExit, match="overlay not found"):
        load_config(base, {}, None, ["configs/decoding/nope.yaml"])
    r = Runner(cfg, make_args(smoke=True))
    r.prepare()
    d = r.run()
    meta = read_json(d / "experiment_metadata.json")
    assert meta["config_overlays"][0]["sha256"] == cfg["_overlays"][0]["sha256"]
    assert read_json(d / "experiment_config.json")["overlays"] == cfg["_overlays"]
    plain = load_config(base, {"dataset_root": str(built.root), "benchmark_root": str(built.benchmark), "output_dir": str(tmp_path / "res")})
    r2 = Runner(plain, make_args(smoke=True))
    r2.prepare()
    assert r2.run_dir != d                                                 # different decoding -> its own run directory


def test_list_runs_script(built, tmp_path):
    import subprocess
    import sys
    out = tmp_path / "res"
    r = Runner(mock_cfg(built, out), make_args(smoke=True, no_eval=True))
    r.prepare()
    d = r.run()
    (out / "E1" / "mock" / "mock-test" / "20990101-000000_empty").mkdir()
    p = subprocess.run([sys.executable, str(BENCH / "scripts/list_runs.py"), "--root", str(out)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert d.name in p.stdout and "1 samples" in p.stdout and "NOT evaluated" in p.stdout and "(no metadata" in p.stdout
    assert "failed 0" in p.stdout and "prompt=v1" in p.stdout
    p = subprocess.run([sys.executable, str(BENCH / "scripts/list_runs.py"), "--root", str(out), "--exp", "E4"], capture_output=True, text=True)
    assert "no runs" in p.stdout

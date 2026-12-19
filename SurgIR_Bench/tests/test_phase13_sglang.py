"""Phase 13 amendment S1 (SGLang backend): request body (explicit greedy, max_tokens, thinking off, lossless images), fingerprint
and server checks, retries, the runner against a fake SGLang server (concurrency, resume, batch-invariance smoke, tag guard),
concurrent = sequential on the mock, the local backend refusing --workers > 1, and the parity gates."""
from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from surgir_bench.ccem import prompts as P  # noqa: E402
from surgir_bench.models.base import PreparedImage  # noqa: E402
from surgir_bench.models.factory import make_client  # noqa: E402
from surgir_bench.models.sglang_client import REQUEST_SAMPLING, SGLangError  # noqa: E402

from test_phase13 import KN, LOCAL, VI  # noqa: E402

ARGS = {"attention_backend": "flashinfer", "enable_deterministic_inference": True, "disable_radix_cache": True, "dtype": "bfloat16",
        "mem_fraction_static": 0.85, "api_key": "should-not-appear", "version_irrelevant": 1}


def fake_ckpt(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "vision_config": {}}))
    (d / "model.safetensors").write_bytes(b"0")
    (d / "preprocessor_config.json").write_text("{}")
    return d


class Fake:
    """A minimal SGLang-like server: /health, /server_info, /model_info, /v1/chat/completions (CCEM answers by prompt)."""

    def __init__(self, model_path: Path, args: dict | None = None, batch_dependent: bool = False, fail_first: int = 0, status: int = 503):
        self.model_path, self.args, self.batch_dependent = str(model_path), dict(ARGS if args is None else args), batch_dependent
        self.fail_first, self.status = fail_first, status
        self.bodies, self.inflight, self.lock, self.n = [], 0, threading.Lock(), 0
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/health":
                    return self._send(200, {})
                if self.path == "/server_info":
                    return self._send(200, {**fake.args, "model_path": fake.model_path, "served_model_name": "qwen-test", "version": "0.test",
                                            "internal_states": [{"x": 1}]})
                if self.path == "/model_info":
                    return self._send(200, {"model_path": fake.model_path, "is_generation": True})
                return self._send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake.lock:
                    fake.n += 1
                    n = fake.n
                    fake.bodies.append(body)
                    fake.inflight += 1
                if n <= fake.fail_first:
                    with fake.lock:
                        fake.inflight -= 1
                    return self._send(fake.status, {"error": "busy"})
                time.sleep(0.03)
                with fake.lock:
                    crowded = fake.inflight > 1
                    fake.inflight -= 1
                parts = body["messages"][0]["content"]
                prompt = "\n".join(p["text"] for p in parts if p["type"] == "text")
                ans = VI if "REFERENCE image:" in prompt else KN
                if fake.batch_dependent and crowded:
                    ans = ans + " "
                n_img = sum(p["type"] == "image_url" for p in parts)
                self._send(200, {"id": f"r{n}", "model": body["model"], "choices": [{"index": 0, "message": {"role": "assistant", "content": ans},
                                                                                     "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": len(prompt) // 4 + 100 * n_img, "completion_tokens": len(ans) // 4}})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def img(color=(10, 20, 30)):
    from PIL import Image
    im = Image.new("RGB", (8, 6), color)
    im.putpixel((1, 1), (200, 0, 0))
    return PreparedImage(image=im, original_size=im.size, sent_size=im.size)


def client(model_path, url, **kw):
    mc = {"backend": "sglang", "name": "Qwen3.5-9B", "model_path": str(model_path), "base_url": url, "enable_thinking": False, "max_retries": 2, **kw}
    return make_client(mc, {"do_sample": False, "max_new_tokens": 1024, "batch_size": 1})


def test_client_request_fingerprint_and_checks(tmp_path, monkeypatch):
    import surgir_bench.models.sglang_client as S
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    ck = fake_ckpt(tmp_path / "ckpt")
    f = Fake(ck)
    try:
        cl = client(ck, f.url)
        a, b = img(), img((0, 0, 0))
        r = cl.predict_parts([a, "between", b, "end"])
        body = f.bodies[-1]
        assert {k: body[k] for k in REQUEST_SAMPLING} == {"temperature": 0.0, "top_p": 1.0, "top_k": 1} and body["max_tokens"] == 1024
        assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["model"] == "qwen-test" and body["stream"] is False
        kinds = [p["type"] for p in body["messages"][0]["content"]]
        assert kinds == ["image_url", "text", "image_url", "text"]
        from PIL import Image
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        back = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
        assert back.tobytes() == a.image.tobytes()                       # lossless: the same pixels as the local backend
        assert r.status == "success" and r.raw_response == KN and r.extra["finish_reason"] == "stop" and r.input_tokens and r.output_tokens
        fp = cl.fingerprint()
        assert fp["backend"] == "sglang" and fp["request_sampling"] == REQUEST_SAMPLING and fp["sglang_version"] == "0.test"
        assert fp["server_args"] == {"attention_backend": "flashinfer", "enable_deterministic_inference": True, "disable_radix_cache": True, "dtype": "bfloat16"}
        assert "base_url" not in json.dumps(fp) and fp["checkpoint"]["config_sha256"]
        d = cl.describe()
        assert d["server_info"]["api_key"] == "<redacted>" and "internal_states" not in d["server_info"]
        with pytest.raises(SGLangError, match="serves"):
            client(tmp_path / "other", f.url).probe()
        with pytest.raises(SGLangError, match="greedy"):
            make_client({"backend": "sglang", "model_path": str(ck), "base_url": f.url}, {"do_sample": True}).probe()
        with pytest.raises(SGLangError, match="not reachable"):
            client(ck, "http://127.0.0.1:9").probe()
    finally:
        f.close()
    f = Fake(ck, fail_first=2)                                             # 503 twice, then the answer
    try:
        r = client(ck, f.url).predict_parts([img(), "x"])
        assert r.status == "success" and r.attempts == 3
    finally:
        f.close()
    f = Fake(ck, fail_first=1, status=400)                                 # a bad request is never retried
    try:
        r = client(ck, f.url).predict_parts([img(), "x"])
        assert r.status == "inference_error" and r.attempts == 1 and len(f.bodies) == 1
    finally:
        f.close()


def _run(*a, env=None):
    import os
    return subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True, env={**os.environ, **(env or {})})


def _cfg(tmp_path, ck, url, backend="sglang") -> Path:
    p = tmp_path / f"{backend}.server.yaml"
    p.write_text(json.dumps({"dataset": {"root": str(ROOT / "FGVC12_CVPR2025_Datasets")},
                             "model": {"backend": backend, "name": "Qwen3.5-9B", "model_path": str(ck), "base_url": url}}))
    return p


@pytest.mark.skipif(not all(p.exists() for p in LOCAL), reason="local manifest not built (scripts/phase13_prepare.py)")
def test_runner_against_fake_sglang(tmp_path):
    ck = fake_ckpt(tmp_path / "ckpt")
    env = {"SURGIR_PHASE13_CACHE": str(tmp_path / "cache")}
    tags = ["pytest_sgl", "pytest_sgl_bad", "pytest_sgl_args"]
    f = Fake(ck)
    try:
        sc = _cfg(tmp_path, ck, f.url)
        r = _run("scripts/run_phase13_compare.py", "preflight", "--server-config", str(sc), "--tag", tags[0], env=env)
        pf = json.loads((ROOT / "results/phase13" / tags[0] / "preflight.json").read_text())
        assert pf["checks"]["SGLang server serves model_path with the required arguments"] and "CUDA available" not in pf["checks"]
        r = _run("scripts/run_phase13_compare.py", "smoke", "--server-config", str(sc), "--tag", tags[0], "--workers", "4", env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        sm = json.loads((ROOT / "results/phase13" / tags[0] / "smoke.json").read_text())
        bi = sm["batch_invariance"]
        assert sm["decision"] == "PASS" and sm["backend"] == "sglang" and bi["ok"] and bi["copies"] == 12 and bi["fillers"] == 12
        assert all(x["solo_repeat_equal"] for x in sm["rows"]) and "head_full" not in sm["rows"][0]
        n0 = len(f.bodies)
        r = _run("scripts/run_phase13_compare.py", "run", "--server-config", str(sc), "--tag", tags[0], "--stage", "A", "--limit", "40", "--workers", "4", env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        rows = [json.loads(x) for x in open(ROOT / "results/phase13" / tags[0] / "compare.jsonl")]
        assert len(rows) == 40 and len({x["job"] for x in rows}) == 40 and all(x["status"] == "success" and x["parsed"]["ok"] for x in rows)
        assert len(f.bodies) - n0 <= 40                                   # smoke calls were cached; nothing sent twice
        meta = json.loads((ROOT / "results/phase13" / tags[0] / "run_meta.json").read_text())
        assert meta["backend"] == "sglang" and meta["workers"] == 4 and meta["amendment"] == "phase13_sglang_s1"
        n1 = len(f.bodies)
        r = _run("scripts/run_phase13_compare.py", "run", "--server-config", str(sc), "--tag", tags[0], "--stage", "A", "--limit", "40", "--workers", "4", env=env)
        assert r.returncode == 0 and len(f.bodies) == n1                  # resume: nothing re-sent
        assert len(open(ROOT / "results/phase13" / tags[0] / "compare.jsonl").readlines()) == 40
        st = json.loads((ROOT / "results/phase13" / tags[0] / "status.json").read_text())
        assert st["backend"] == "sglang"
        mock = tmp_path / "mock.json"
        mock.write_text(json.dumps({"knowledge": [KN], "visual": [VI], "mode": "constant"}))
        r = _run("scripts/run_phase13_compare.py", "smoke", "--mock", str(mock), "--tag", tags[0], env=env)
        assert r.returncode != 0 and "another model fingerprint" in (r.stdout + r.stderr)   # a tag never mixes backends
    finally:
        f.close()
    f = Fake(ck, batch_dependent=True)                                     # answers change when requests share a batch
    try:
        r = _run("scripts/run_phase13_compare.py", "smoke", "--server-config", str(_cfg(tmp_path, ck, f.url)), "--tag", tags[1], "--workers", "4", env=env)
        sm = json.loads((ROOT / "results/phase13" / tags[1] / "smoke.json").read_text())
        assert r.returncode == 1 and sm["decision"] == "FAIL" and not sm["batch_invariance"]["ok"] and sm["batch_invariance"]["mismatches"]
        r = _run("scripts/run_phase13_compare.py", "run", "--server-config", str(_cfg(tmp_path, ck, f.url)), "--tag", tags[1], "--limit", "5", env=env)
        assert r.returncode != 0 and "not PASS" in (r.stdout + r.stderr)
    finally:
        f.close()
    f = Fake(ck, args={**ARGS, "disable_radix_cache": False})              # the amendment requires the radix cache off
    try:
        r = _run("scripts/run_phase13_compare.py", "smoke", "--server-config", str(_cfg(tmp_path, ck, f.url)), "--tag", tags[2], env=env)
        assert r.returncode != 0 and "must run with" in (r.stdout + r.stderr)
    finally:
        f.close()
        for t in tags:
            shutil.rmtree(ROOT / "results/phase13" / t, ignore_errors=True)


@pytest.mark.skipif(not all(p.exists() for p in LOCAL), reason="local manifest not built (scripts/phase13_prepare.py)")
def test_concurrent_mock_equals_sequential_and_local_refuses_workers(tmp_path):
    mock = tmp_path / "mock.json"
    from test_phase13 import VI2
    mock.write_text(json.dumps({"knowledge": [KN], "visual": [VI, VI2], "mode": "hash_cycle"}))
    out = {}
    try:
        for tag, w in (("pytest_seq", "1"), ("pytest_conc", "4")):
            env = {"SURGIR_PHASE13_CACHE": str(tmp_path / f"cache_{tag}")}           # separate caches: the concurrent run really calls
            assert _run("scripts/run_phase13_compare.py", "smoke", "--mock", str(mock), "--tag", tag, "--workers", w, env=env).returncode == 0
            r = _run("scripts/run_phase13_compare.py", "run", "--mock", str(mock), "--tag", tag, "--stage", "A", "--limit", "50", "--workers", w, env=env)
            assert r.returncode == 0, r.stdout + r.stderr
            rows = [json.loads(x) for x in open(ROOT / "results/phase13" / tag / "compare.jsonl")]
            out[tag] = {x["job"]: (x["raw_response"], x["key"]) for x in rows}
        assert len(out["pytest_conc"]) == 50 and out["pytest_conc"] == out["pytest_seq"]
        sm = json.loads((ROOT / "results/phase13/pytest_conc/smoke.json").read_text())
        assert sm["batch_invariance"]["checked"] and sm["batch_invariance"]["ok"]
        ck = fake_ckpt(tmp_path / "ckpt")
        r = _run("scripts/run_phase13_compare.py", "smoke", "--server-config", str(_cfg(tmp_path, ck, "", backend="local")), "--tag", "pytest_local", "--workers", "2")
        assert r.returncode != 0 and "--workers must be 1" in (r.stdout + r.stderr)
    finally:
        for t in ("pytest_seq", "pytest_conc", "pytest_local"):
            shutil.rmtree(ROOT / "results/phase13" / t, ignore_errors=True)


@pytest.mark.skipif(not all(p.exists() for p in LOCAL), reason="local manifest not built (scripts/phase13_prepare.py)")
def test_parity_gates(tmp_path):
    import phase13_backend_parity as BP
    import phase13_prepare as PR
    import run_phase13_compare as RC
    from surgir_bench.common import load_yaml, read_json, resolve_path
    c = load_yaml(resolve_path(RC.CONFIG))
    g = load_yaml(resolve_path(RC.SGL_CONFIG))["parity"]["gates"]
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    jobs = PR.jobs(man, c, "A", ["V01"], ["C01", "C02", "C03"])

    def row(j, text, tok=1000):
        return {"job": RC.job_id(j), "status": "success", "mode": j["mode"], "card_of": j["candidate"], "input_tokens": tok, "output_tokens": 400,
                "finish_reason": "stop", "raw_response": text, "parsed": P.parse(j["mode"], text, ["top"])}
    A = {RC.job_id(j): row(j, KN if j["mode"] == "C01" else VI) for j in jobs}
    res, local = BP.call_level(jobs, A, dict(A), man, g)
    assert res["decision"] == "PASS" and res["identical_raw_response_all"] == 1.0
    assert all(v["attribute_agreement"]["relation_used"] == 1.0 for v in res["by_mode"].values())
    B = dict(A)
    j0 = next(j for j in jobs if j["mode"] == "C01")
    B[RC.job_id(j0)] = row(j0, KN, tok=999)                                         # one prompt token count differs
    bad = [j for j in jobs if j["mode"] == "C03"][:20]
    for j in bad:
        B[RC.job_id(j)] = row(j, "not json")                                        # 20 parse failures > 0 + 1 % of 837
    del B[RC.job_id([j for j in jobs if j["mode"] == "C02"][-1])]                   # one job missing on b
    res, local = BP.call_level(jobs, A, B, man, g)
    gt = res["gates"]
    assert res["decision"] == "FAIL" and not gt["input_tokens_equal"]["value"] and not gt["parse_failures"]["value"]
    assert not gt["all_jobs_succeeded_on_both"]["value"] and gt["all_jobs_succeeded_on_both"]["missing_or_failed_b"] == 1 and gt["truncated"]["value"]
    assert len(local["input_tokens_mismatch"]) == 1 and len(local["missing_or_failed_b"]) == 1
    assert res["by_mode"]["C03"]["both_parsed"] == res["by_mode"]["C03"]["calls"] - 20


# ---------------------------------------------------------------------------------------------- environment check script
ENVCHECK = ROOT / "scripts" / "phase13_sglang_envcheck.py"


def envcheck(*args, env=None):
    p = subprocess.run([sys.executable, str(ENVCHECK), *args], capture_output=True, text=True, timeout=300, env=env)
    rep = json.loads(p.stdout)
    return p.returncode, rep, {c["check"]: c for c in rep["checks"]}


def test_envcheck_constants_match_backend_and_amendment():
    import phase13_sglang_envcheck as EC
    import yaml
    import surgir_bench.models.sglang_client as S
    s = yaml.safe_load((ROOT / "configs" / "phase13_sglang.yaml").read_text())
    assert EC.REQUEST_SAMPLING == S.REQUEST_SAMPLING == s["client"]["request_sampling"]
    assert EC.OUTPUT_ARGS == S.OUTPUT_ARGS
    assert EC.REQUIRE == s["server"]["require"] and EC.RECOMMEND == s["server"]["recommend"]
    png = EC.gradient_png(16, 8)
    from PIL import Image
    im = Image.open(io.BytesIO(png))
    assert im.size == (16, 8) and im.mode == "RGB" and im.getpixel((15, 7)) == (255, 255, 128)


def test_envcheck_live_against_fake(tmp_path):
    ck = fake_ckpt(tmp_path / "ckpt")
    f = Fake(ck)
    try:
        code, rep, by = envcheck("live", "--url", f.url, "--model", str(ck))
        assert code == 0 and rep["decision"] == "PASS" and not rep["warnings"]
        body = f.bodies[0]
        assert {k: body[k] for k in REQUEST_SAMPLING} == REQUEST_SAMPLING and body["chat_template_kwargs"] == {"enable_thinking": False}
        assert len(f.bodies) == 2 + 3 + 3                                   # solo, repeat, 3 copies + 3 fillers
        c = by["concurrent copies equal the solo answer (preview of the smoke check)"]["detail"]
        assert c["equal"] == 3 and c["all_http_200"]
        assert "should-not-appear" not in json.dumps(rep)                   # the api_key argument is never printed
        code, rep, by = envcheck("live", "--url", f.url, "--model", str(tmp_path / "other"))
        assert code == 1 and "serves model_path" in rep["failed_required"]
    finally:
        f.close()
    f = Fake(ck, args={k: v for k, v in ARGS.items() if k != "disable_radix_cache"}, batch_dependent=True)
    try:
        code, rep, by = envcheck("live", "--url", f.url, "--model", str(ck))
        assert code == 1 and set(rep["failed_required"]) == {"required: disable_radix_cache = True",
                                                             "concurrent copies equal the solo answer (preview of the smoke check)"}
    finally:
        f.close()
    code, rep, _ = envcheck("live", "--url", "http://127.0.0.1:9", "--model", str(ck))
    assert code == 1 and rep["failed_required"] == ["/health"]


def test_envcheck_env_with_fake_sglang_package(tmp_path):
    site = tmp_path / "site"
    (site / "sglang" / "srt" / "models").mkdir(parents=True)
    (site / "sglang" / "__init__.py").write_text("__version__ = '0.fake'\n")
    (site / "sglang" / "srt" / "__init__.py").write_text("")
    (site / "sglang" / "srt" / "models" / "qwen3_5.py").write_text("class Qwen3_5ForConditionalGeneration(object):\n    pass\n")
    (site / "sglang" / "srt" / "server_args.py").write_text('DETERMINISTIC_ATTENTION_BACKEND_CHOICES = ["flashinfer", "fa3", "triton"]\n')
    (site / "sglang" / "launch_server.py").write_text(
        "import argparse\nap = argparse.ArgumentParser()\nap.add_argument('--model-path')\nap.add_argument('--dtype')\n"
        "ap.add_argument('--attention-backend', choices=['triton', 'flashinfer', 'fa3', 'torch_native'])\n"
        "ap.add_argument('--enable-deterministic-inference', action='store_true')\nap.add_argument('--disable-radix-cache', action='store_true')\n"
        "ap.parse_args()\n")
    bench = tmp_path / "bench_python"
    bench.write_text('#!/bin/sh\necho \'{"prefix": "/elsewhere/.venv", "sglang": false, "requests": true, "yaml": true, '
                     '"torch": "2.15.0", "transformers": "5.24.1"}\'\n')
    bench.chmod(0o755)
    ck = fake_ckpt(tmp_path / "ckpt")
    (ck / "chat_template.jinja").write_text("{{ messages }}")
    env = {**__import__("os").environ, "PYTHONPATH": str(site)}
    code, rep, by = envcheck("env", "--model", str(ck), "--bench-python", str(bench), env=env)
    assert by["separate from the benchmark venv"]["ok"] is True
    assert by["benchmark venv: client packages, no sglang"]["ok"] is True
    assert by["sglang installed"]["ok"] is True and by["checkpoint folder"]["ok"] is True
    assert by["SGLang implements the checkpoint architecture"]["ok"] is True
    lf = by["launch_server flags"]
    assert lf["ok"] is True and lf["detail"]["attention_backend_choices"] == ["triton", "flashinfer", "fa3", "torch_native"]
    assert by["deterministic mode has an A100 attention backend"]["detail"]["usable_on_A100"] == ["flashinfer", "triton"]
    # the same python as the benchmark venv is refused
    code, rep, by = envcheck("env", "--model", str(ck), "--bench-python", sys.executable, env=env)
    assert code == 1 and by["separate from the benchmark venv"]["ok"] is False

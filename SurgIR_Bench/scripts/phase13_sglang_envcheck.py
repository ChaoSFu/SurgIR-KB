"""Phase 13 amendment S1: check an existing SGLang environment against what the SGLang backend needs.

Standard library only and independent of the repository, so the single file can be copied to the server and run before the
branch is pulled (e.g. while an HF run is still going).

  env   with the SGLang environment's python; no server, no model load, no GPU memory beyond a CUDA probe:
          CUDA_VISIBLE_DEVICES=$GPU $SGL_PY phase13_sglang_envcheck.py env --model $MODEL --bench-python $PY
  live  with any python, while an SGLang server started as in reports/phase13_sglang_runbook.md Step 4 is up:
          $PY phase13_sglang_envcheck.py live --url http://127.0.0.1:$PORT --model $MODEL

Prints one JSON report (no API keys or tokens; the server's other arguments are not printed) and exits 0 when every required
check passes. The live mode sends one generated colour-gradient image, never a dataset image, with the request the backend
sends (explicit greedy decoding, thinking off). The decisive checks stay preflight and smoke (batch invariance on real prompts).
"""
from __future__ import annotations

import argparse
import base64
import importlib.metadata as md
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

# kept equal to src/surgir_bench/models/sglang_client.py and configs/phase13_sglang.yaml (tests/test_phase13_sglang.py checks it)
REQUEST_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": 1}
REQUIRE = {"disable_radix_cache": True}
RECOMMEND = {"enable_deterministic_inference": True, "dtype": "bfloat16"}
OUTPUT_ARGS = ("attention_backend", "prefill_attention_backend", "decode_attention_backend", "mm_attention_backend", "sampling_backend",
               "enable_deterministic_inference", "disable_radix_cache", "dtype", "kv_cache_dtype", "quantization", "chunked_prefill_size",
               "disable_cuda_graph", "enable_torch_compile", "tp_size", "dp_size", "pp_size", "speculative_algorithm", "reasoning_parser",
               "chat_template", "mamba_ssm_dtype", "revision", "load_format")
A100_DETERMINISTIC = ("flashinfer", "triton")          # fa3 needs Hopper
FLAGS = ("--model-path", "--enable-deterministic-inference", "--disable-radix-cache", "--attention-backend", "--dtype")


class Report:
    def __init__(self, mode: str):
        self.mode, self.checks = mode, []

    def add(self, name: str, ok, detail, required: bool = True):
        """ok True / False; None = could not be decided here. A required check passes only when ok is True."""
        self.checks.append({"check": name, "ok": ok, "required": required, "detail": detail})
        return ok

    def done(self) -> int:
        failed = [c["check"] for c in self.checks if c["required"] and c["ok"] is not True]
        warn = [c["check"] for c in self.checks if not c["required"] and c["ok"] is False]
        out = {"mode": self.mode, "decision": "PASS" if not failed else "FAIL", "failed_required": failed, "warnings": warn,
               "checks": self.checks}
        print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
        return 0 if not failed else 1


def run(cmd: list, timeout: int = 600, env: dict | None = None) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, f"{type(e).__name__}: {e}"


def version(dist: str):
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


# ---------------------------------------------------------------------------------------------------------------- env
def check_model_folder(rep: Report, model: Path) -> dict:
    cfg = {}
    try:
        cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        rep.add("checkpoint folder", False, f"cannot read {model / 'config.json'}: {type(e).__name__}")
        return cfg
    has = {"config.json": True, "safetensors weights": any(model.glob("*.safetensors")),
           "processor config": any((model / f).is_file() for f in ("preprocessor_config.json", "processor_config.json")),
           "chat template": (model / "chat_template.jinja").is_file() or "chat_template" in _json(model / "tokenizer_config.json")}
    rep.add("checkpoint folder", cfg.get("model_type") == "qwen3_5" and "vision_config" in cfg and all(has.values()),
            {"model_type": cfg.get("model_type"), "architectures": cfg.get("architectures"), "vision_config": "vision_config" in cfg, **has})
    return cfg


def _json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def cmd_env(a) -> int:
    rep = Report("env")
    rep.add("python", True, {"executable": sys.executable, "prefix": sys.prefix, "version": sys.version.split()[0]}, required=False)

    # 1. the SGLang environment must not be the benchmark's environment (that one pins torch / transformers for the HF runs)
    code, out = run([a.bench_python, "-c", "import sys, importlib.util as u, importlib.metadata as m\n"
                     "def v(d):\n try: return m.version(d)\n except m.PackageNotFoundError: return None\n"
                     "import json; print(json.dumps({'prefix': sys.prefix, 'sglang': u.find_spec('sglang') is not None, "
                     "'requests': u.find_spec('requests') is not None, 'yaml': u.find_spec('yaml') is not None, "
                     "'torch': v('torch'), 'transformers': v('transformers')}))"], timeout=120)
    bench = {}
    try:
        bench = json.loads(out.strip().splitlines()[-1]) if code == 0 else {}
    except (ValueError, IndexError):
        pass
    if not bench:
        rep.add("separate from the benchmark venv", False, f"--bench-python did not run: {out.strip()[-300:]}")
    else:
        same = os.path.realpath(bench["prefix"]) == os.path.realpath(sys.prefix)
        rep.add("separate from the benchmark venv", not same, {"sglang_prefix": sys.prefix, "bench_prefix": bench["prefix"]})
        rep.add("benchmark venv: client packages, no sglang", bench["requests"] and bench["yaml"] and not bench["sglang"],
                {"requests": bench["requests"], "yaml": bench["yaml"], "sglang_installed_there": bench["sglang"],
                 "torch": bench["torch"], "transformers": bench["transformers"]})

    # 2. sglang installed here
    spec = importlib.util.find_spec("sglang")
    pkg = Path(next(iter(spec.submodule_search_locations))) if spec and spec.submodule_search_locations else None
    sgl_v = version("sglang")
    rep.add("sglang installed", pkg is not None, {"version": sgl_v, "package": str(pkg) if pkg else None})
    rep.add("package versions", True, {d: version(d) for d in ("torch", "transformers", "flashinfer-python", "flashinfer_python", "sglang-kernel",
                                                               "sgl-kernel", "triton", "torchvision", "pillow", "requests")}, required=False)

    # 3. the checkpoint, and SGLang's support for its architecture
    model = Path(a.model)
    cfg = check_model_folder(rep, model)
    archs = cfg.get("architectures") or []
    if pkg is not None and archs:
        hits = {}
        mdir = pkg / "srt" / "models"
        for f in sorted(mdir.glob("*.py") if mdir.is_dir() else pkg.rglob("*.py")):
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for arch in archs:
                if re.search(rf"^class {re.escape(arch)}\b", txt, re.M):
                    hits.setdefault(arch, []).append(f.name)
        rep.add("SGLang implements the checkpoint architecture", all(x in hits for x in archs), {"architectures": archs, "found_in": hits})
    else:
        rep.add("SGLang implements the checkpoint architecture", False if pkg is None else None, "sglang or config.json missing")

    # 4. the server flags the runbook uses, and which attention backends the deterministic mode accepts
    if pkg is not None:
        code, out = run([sys.executable, "-m", "sglang.launch_server", "--help"], timeout=a.timeout)
        found = {f: bool(re.search(rf"(^|\s){re.escape(f)}[\s,=]", out)) for f in FLAGS}
        m = re.search(r"--attention-backend\s+\{([^}]*)\}", out)
        choices = [x.strip() for x in m.group(1).split(",")] if m else None
        rep.add("launch_server flags", code == 0 and all(found.values()),
                {"exit_code": code, **found, "attention_backend_choices": choices, **({} if code == 0 else {"tail": out.strip()[-600:]})})
        det = None
        for f in sorted(pkg.rglob("*.py")):
            txt = f.read_text(encoding="utf-8", errors="ignore")
            mm = re.search(r"DETERMINISTIC_ATTENTION_BACKEND_CHOICES\s*=\s*[\[\(]([^\]\)]*)[\]\)]", txt)
            if mm:
                det = re.findall(r"['\"]([\w\-]+)['\"]", mm.group(1))
                break
        usable = [b for b in A100_DETERMINISTIC if det and b in det and (choices is None or b in choices)]
        rep.add("deterministic mode has an A100 attention backend", bool(usable) if det is not None else None,
                {"deterministic_choices": det, "usable_on_A100": usable})

    # 5. torch / CUDA in this environment (no model is loaded)
    try:
        import torch
        cuda = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
        rep.add("torch sees a GPU", cuda["cuda_available"], cuda)
    except Exception as e:                               # noqa: BLE001 - report any import failure
        rep.add("torch sees a GPU", False, f"import torch failed: {type(e).__name__}: {str(e)[:300]}")
    if shutil.which("nvidia-smi"):
        _, head = run(["nvidia-smi"], timeout=60)
        mcv = re.search(r"CUDA Version:\s*([\d.]+)", head)
        _, q = run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], 60)
        rep.add("GPUs (pick one HF is not using)", True, {"driver_cuda": mcv.group(1) if mcv else None, "gpus": q.strip().splitlines()}, required=False)
    else:
        rep.add("GPUs (pick one HF is not using)", None, "nvidia-smi not found", required=False)

    # 6. this environment's transformers reads the checkpoint (SGLang builds the tokenizer and image processor with it)
    try:
        from transformers import AutoConfig, AutoProcessor
        c = AutoConfig.from_pretrained(str(model))
        p = AutoProcessor.from_pretrained(str(model))
        rep.add("transformers loads config and processor", True, {"config": type(c).__name__, "processor": type(p).__name__})
    except Exception as e:                               # noqa: BLE001
        rep.add("transformers loads config and processor", False, f"{type(e).__name__}: {str(e)[:400]}")
    return rep.done()


# ---------------------------------------------------------------------------------------------------------------- live
def gradient_png(w: int = 448, h: int = 336) -> bytes:
    """A synthetic RGB colour gradient as PNG (no dataset content)."""
    rows = b"".join(b"\x00" + bytes(v for x in range(w) for v in (x * 255 // (w - 1), y * 255 // (h - 1), 128)) for y in range(h))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


def http(url: str, body: dict | None = None, timeout: float = 600) -> tuple[int, dict | str]:
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            code = r.status
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:400]
    except (urllib.error.URLError, OSError) as e:
        return -1, f"{type(e).__name__}: {e}"
    try:
        return code, json.loads(raw) if raw else {}
    except ValueError:
        return code, raw.decode("utf-8", "replace")[:400]


def first_ok(base: str, *paths: str) -> tuple[str | None, dict]:
    for p in paths:
        code, d = http(base + p, timeout=30)
        if code == 200 and isinstance(d, dict):
            return p, d
    return None, {}


def chat(base: str, model: str, text: str, image: bytes, max_tokens: int, timeout: float) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode("ascii")}},
        {"type": "text", "text": text}]}], **REQUEST_SAMPLING, "n": 1, "stream": False, "max_tokens": max_tokens,
        "skip_special_tokens": True, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.perf_counter()
    code, d = http(base + "/v1/chat/completions", body, timeout)
    out = {"http": code, "seconds": round(time.perf_counter() - t0, 2)}
    if code != 200 or not isinstance(d, dict):
        return {**out, "error": d if isinstance(d, str) else str(d)[:400]}
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = d.get("usage") or {}
    content = msg.get("content")
    fin = ch.get("finish_reason")
    return {**out, "content": content, "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "finish_reason": fin.get("type") if isinstance(fin, dict) else fin, "reasoning_content": bool(msg.get("reasoning_content"))}


PROMPT = "Describe the colours of this image and how they change from left to right and from top to bottom, in three sentences."
FILLERS = ("Which corner of this image is the brightest? Answer in two sentences.",
           "Name the dominant colour of this image and explain why in two sentences.",
           "Is this image a photograph or a synthetic pattern? Explain briefly.")


def cmd_live(a) -> int:
    rep = Report("live")
    base = a.url.rstrip("/")
    code, d = http(base + "/health", timeout=30)
    if not rep.add("/health", code == 200, {"http": code, **({} if code == 200 else {"error": d})}):
        return rep.done()
    path, info = first_ok(base, "/server_info", "/get_server_info")
    rep.add("server info endpoint", path is not None, path)
    mpath, minfo = first_ok(base, "/model_info", "/get_model_info")
    rep.add("model info endpoint", mpath is not None, mpath)
    served = str(info.get("model_path") or minfo.get("model_path") or "")
    rep.add("serves model_path", bool(served) and Path(served).resolve() == Path(a.model).resolve(),
            {"served": served, "expected": a.model})
    for k, v in REQUIRE.items():
        rep.add(f"required: {k} = {v}", info.get(k) == v, {"reported": info.get(k, "<not reported>")})
    for k, v in RECOMMEND.items():
        rep.add(f"recommended: {k} = {v}", info.get(k) == v, {"reported": info.get(k, "<not reported>")}, required=False)
    att = info.get("attention_backend")
    rep.add("attention backend usable on A100 in deterministic mode", att in A100_DETERMINISTIC, {"reported": att}, required=False)
    rep.add("no reasoning parser / custom chat template", not info.get("reasoning_parser") and not info.get("chat_template"),
            {"reasoning_parser": info.get("reasoning_parser"), "chat_template": info.get("chat_template")}, required=False)
    rep.add("version reported (enters the fingerprint)", bool(info.get("version")), {"version": info.get("version")}, required=False)
    rep.add("output-relevant server arguments (fingerprint)", True,
            {"reported": {k: info[k] for k in OUTPUT_ARGS if k in info}, "not_reported": [k for k in OUTPUT_ARGS if k not in info]}, required=False)

    model = str(info.get("served_model_name") or served or a.model)
    image = gradient_png()
    solo = chat(base, model, PROMPT, image, a.max_tokens, a.timeout)
    good = (solo["http"] == 200 and isinstance(solo.get("content"), str) and isinstance(solo.get("prompt_tokens"), int)
            and isinstance(solo.get("completion_tokens"), int))
    rep.add("chat request accepted (image, greedy, top_k, chat_template_kwargs)", good,
            {k: solo.get(k) for k in ("http", "seconds", "prompt_tokens", "completion_tokens", "finish_reason", "error")})
    if not good:
        return rep.done()
    text = solo["content"]
    rep.add("thinking off (no think tags, no reasoning_content)", "<think>" not in text and "</think>" not in text and not solo["reasoning_content"],
            {"think_tag": "<think>" in text or "</think>" in text, "reasoning_content": solo["reasoning_content"]})
    rep.add("answer preview", True, text[:300], required=False)
    again = chat(base, model, PROMPT, image, a.max_tokens, a.timeout)
    rep.add("repeat gives the same answer", again.get("content") == text and again.get("prompt_tokens") == solo["prompt_tokens"],
            {"equal_text": again.get("content") == text, "equal_prompt_tokens": again.get("prompt_tokens") == solo["prompt_tokens"]})

    jobs = [PROMPT] * a.copies + list(FILLERS)
    res: list = [None] * len(jobs)

    def go(i):
        res[i] = chat(base, model, jobs[i], image, a.max_tokens, a.timeout)
    t0 = time.perf_counter()
    th = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    copies = res[:a.copies]
    rep.add("concurrent copies equal the solo answer (preview of the smoke check)",
            all(r and r.get("content") == text for r in copies) and all(r and r.get("http") == 200 for r in res),
            {"copies": a.copies, "fillers": len(FILLERS), "equal": sum(bool(r and r.get("content") == text) for r in copies),
             "all_http_200": all(r and r.get("http") == 200 for r in res), "seconds_all": round(time.perf_counter() - t0, 2),
             "seconds_solo": solo["seconds"]})
    return rep.done()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("env", help="check the SGLang python environment (run with its python)")
    e.add_argument("--model", required=True, help="the Qwen3.5-9B folder (model.model_path of the HF server config)")
    e.add_argument("--bench-python", required=True, help="the SurgIR_Bench venv python (the runner / client)")
    e.add_argument("--timeout", type=int, default=600, help="seconds for 'launch_server --help'")
    l = sub.add_parser("live", help="check a running SGLang server")  # noqa: E741
    l.add_argument("--url", default="http://127.0.0.1:30000")
    l.add_argument("--model", required=True)
    l.add_argument("--max-tokens", type=int, default=128)
    l.add_argument("--copies", type=int, default=3)
    l.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args(argv)
    return cmd_env(a) if a.cmd == "env" else cmd_live(a)


if __name__ == "__main__":
    sys.exit(main())

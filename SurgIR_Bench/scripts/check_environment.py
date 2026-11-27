#!/usr/bin/env python3
"""Server / workstation environment check for E1 (never prints secrets).

  python scripts/check_environment.py --config configs/e1_qwen35_9b_local.server.yaml
  python scripts/check_environment.py --config configs/e1_closed_vlm_api.server.yaml

Checks: Python, PyTorch, Transformers (Qwen3.5 multimodal support), CUDA, GPU model / memory, model path
and checkpoint type, dataset root, benchmark files and hashes, API key environment variable (set / not set).
Exit code 0 = everything required by the selected backend is available, 1 = something is missing.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import package_versions, python_env, read_json, resolve_path, sha256_file  # noqa: E402
from surgir_bench.runner import load_config  # noqa: E402

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset-root")
    ap.add_argument("--model-path")
    ap.add_argument("--deep", action="store_true", help="also hash every benchmark image (slower)")
    a = ap.parse_args()
    cfg = load_config(resolve_path(a.config), {"dataset_root": a.dataset_root, "model_path": a.model_path})
    backend = cfg["model"].get("backend")
    failures = []

    def line(status, item, detail=""):
        print(f"[{status}] {item:28s} {detail}")
        if status == FAIL:
            failures.append(item)

    print(f"config: {a.config}  backend: {backend}  model: {cfg['model'].get('name')}\n")
    v = sys.version_info
    line(OK if v >= (3, 10) else FAIL, "python", f"{platform.python_version()} ({sys.executable})")
    pe = python_env()
    line(WARN if pe["kind"] == "system" else OK, "python environment",
         f"{pe['kind']} '{pe['name']}' (id {pe['prefix_hash']})" + (" - no virtualenv / conda env is active: activate the project "
         "environment first (source .venv/bin/activate or conda activate <env>)" if pe["kind"] == "system" else ""))
    pk = package_versions(["numpy", "pillow", "pyyaml", "matplotlib", "requests", "torch", "torchvision", "transformers", "accelerate"])
    for p in ("numpy", "pillow", "pyyaml", "matplotlib"):
        line(OK if pk[p] else FAIL, p, pk[p] or "not installed (pip install -r requirements.txt)")

    if backend == "local":
        if not pk["torch"]:
            line(FAIL, "torch", "not installed (pip install -r requirements-local.txt)")
        else:
            import torch
            line(OK, "torch", f"{torch.__version__} (CUDA build {torch.version.cuda})")
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    p = torch.cuda.get_device_properties(i)
                    free, total = torch.cuda.mem_get_info(i)
                    line(OK, f"gpu {i}", f"{p.name}  {total / 2**30:.1f} GB total, {free / 2**30:.1f} GB free")
                need = 20.0 if str(cfg["model"].get("torch_dtype", "bfloat16")).lower() in ("bfloat16", "bf16", "float16", "fp16") else 40.0
                tot = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 2**30
                line(OK if tot >= need else WARN, "gpu memory for 9B", f"{tot:.0f} GB available, ~{need:.0f} GB needed for weights + activations")
            else:
                line(FAIL if str(cfg["model"].get("device", "cuda")).startswith("cuda") else WARN, "cuda", "torch.cuda.is_available() is False")
        if pk["torch"]:
            from surgir_bench.models.local_qwen import torchvision_install_hint
            line(OK if pk["torchvision"] else FAIL, "torchvision",
                 pk["torchvision"] or f"not installed - required by the Qwen3.5 processor; run: {torchvision_install_hint()}")
        if not pk["transformers"]:
            line(FAIL, "transformers", "not installed")
        else:
            from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES as M
            ok = M.get("qwen3_5") == "Qwen3_5ForConditionalGeneration"
            line(OK if ok else FAIL, "transformers", f"{pk['transformers']} - Qwen3.5 multimodal {'supported' if ok else 'NOT supported'}")
            from surgir_bench.models.local_qwen import version_warning
            vw = version_warning()
            if vw:
                line(WARN, "transformers version", vw)
            print(f"       environment: {sys.prefix}  (use the SAME environment for every formal run)")
        if cfg["model"].get("device_map"):
            line(OK if pk["accelerate"] else FAIL, "accelerate", pk["accelerate"] or "needed for device_map")
        mp = cfg["model"].get("model_path")
        if not mp or "/path/to" in str(mp):
            line(FAIL, "model_path", "placeholder - set model.model_path or --model-path")
        else:
            from surgir_bench.models.local_qwen import LocalModelError, inspect_checkpoint
            try:
                ck = inspect_checkpoint(Path(mp))
                gb = sum(s["bytes"] for s in ck["weight_shards"]) / 2**30
                line(OK, "model_path", f"{mp}")
                line(OK, "checkpoint", f"{ck['architectures']} model_type={ck['model_type']} vision=yes, {len(ck['weight_shards'])} shards {gb:.1f} GB, "
                                      f"snapshot={ck['hf_snapshot_commit'] or '-'}")
            except LocalModelError as e:
                line(FAIL, "model_path", str(e))
    elif backend == "api":
        line(OK if pk["requests"] else FAIL, "requests", pk["requests"] or "not installed (pip install -r requirements-api.txt)")
        env = cfg["model"].get("api_key_env", "VLM_API_KEY")
        line(OK if os.environ.get(env) else FAIL, "api key env", f"{env} is {'set' if os.environ.get(env) else 'NOT set'} (value never printed)")
        for k in ("name", "base_url"):
            val = str(cfg["model"].get(k) or "")
            line(FAIL if (not val or val.startswith("YOUR_")) else OK, f"model.{k}", val if k == "name" else ("set" if val and not val.startswith("YOUR_") else "placeholder"))
    elif backend == "mock":
        line(OK, "backend", "mock (offline pipeline test only)")

    if shutil.which("nvidia-smi") and backend != "local":
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        line(OK, "nvidia-smi", out.replace("\n", " | "))

    root = resolve_path(cfg["dataset"]["root"])
    trays = ["eye_tray_images_fgvc12", "major_tray_images_fgvc12", "minor_tray_images_fgvc12"]
    if root and root.is_dir() and all((root / t).is_dir() for t in trays):
        line(OK, "dataset_root", f"{root} ({', '.join(str(sum(1 for d in (root / t).iterdir() if d.is_dir() and not d.name.startswith('.'))) + ' folders' for t in trays)})")
    else:
        line(FAIL, "dataset_root", f"{root} - expected {', '.join(trays)} inside")
    br = resolve_path(cfg["dataset"]["benchmark_root"])
    mf = br / "benchmark_manifest.json"
    if not mf.exists():
        line(FAIL, "benchmark", f"{br}/benchmark_manifest.json missing - copy the frozen benchmark/ directory (see README)")
    else:
        m = read_json(mf)
        line(OK, "benchmark", f"{m['benchmark_id']} v{m['benchmark_version']}, {m['counts']['samples']} samples, content {m['content_hash'][:12]}")
        for n in ("questions.jsonl", "ground_truth.jsonl"):
            p = br / n
            good = p.exists() and sha256_file(p) == m["files"][n]["sha256"]
            line(OK if good else FAIL, n, "hash matches manifest" if good else "missing or hash mismatch")
        if a.deep and root and root.is_dir():
            from surgir_bench.dataset.questions import load_questions, verify_images
            qs, _ = load_questions(br)
            vr = verify_images(qs, root)
            line(OK if vr["ok"] else FAIL, "benchmark images", f"{vr['checked_images']} checked, missing {len(vr['missing'])}, hash mismatch {len(vr['hash_mismatch'])}")
    print(f"\n{'READY' if not failures else 'NOT READY: ' + ', '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

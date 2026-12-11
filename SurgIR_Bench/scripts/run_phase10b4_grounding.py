#!/usr/bin/env python3
"""Phase 10B.4 Qwen3.5-9B grounding runner (docs/phase10b4_protocol.md). Runs on the GPU server with the existing local
Qwen3.5-9B snapshot (never downloads weights). GT-free: it reads only images (pilot manifest: paths + sha256) and never any
label, candidate list or recognition result.

  # 1. coordinate smoke test: 8 synthetic images, no instrument, no label
  python scripts/run_phase10b4_grounding.py smoke --server-config <server yaml with model.model_path>
  # 2. pilot: the 60 images of the pilot manifest (30 TopCam queries + 30 references), one generic call per image
  python scripts/run_phase10b4_grounding.py pilot --server-config <...>    # image roots default to the server config's checkout
Frozen inference configuration (protocol 1.2): thinking off, greedy, max_new_tokens 512, batch size 1, processor default
min / max pixels. Amendment 1 (protocol section 9): every image is letterboxed and resized to 1000 x 1000 before the call
(1000 x 1000 inputs unchanged), and the pilot refuses to run unless smoke.json in the same --out passed the frozen gate with
the same model fingerprint. Every call is cached under (sent-image id, prompt sha256, model fingerprint, decoding); the
sent-image id is the file sha256 for unchanged inputs, so identical inputs reuse earlier calls.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import load_yaml, read_json, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kdver import grounding as GR  # noqa: E402
from surgir_bench.models.base import PreparedImage, prepare_image  # noqa: E402
from surgir_bench.models.factory import make_client  # noqa: E402

FROZEN_MODEL = {"enable_thinking": False, "processor_min_pixels": None, "processor_max_pixels": None, "local_files_only": True}
FROZEN_GEN = {"do_sample": False, "max_new_tokens": 512, "batch_size": 1}
AMENDMENT = "A1"
SHARED_CACHE = "retrieval/phase10b4_dev_v2/grounding/cache"      # also holds the calls of the original (failed-gate) run


def client(a):
    if a.mock:
        mc = {"backend": "mock", "name": "mock-grounding", "responses": [Path(a.mock).read_text()]}
        return make_client(mc, dict(FROZEN_GEN)), {"mock": True}
    cfg = load_yaml(Path(a.server_config))
    mc = {**cfg["model"], **FROZEN_MODEL}
    if mc.get("backend") != "local":
        raise SystemExit("the grounding runner uses the local Qwen3.5-9B backend only")
    c = make_client(mc, dict(FROZEN_GEN))
    c.load()
    return c, c.describe()


def gpu_peak_mb():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        pass
    return None


def call(c, cache: Path, key: str, im: PreparedImage, prompt: str) -> tuple[dict, bool]:
    f = cache / key[:2] / f"{key}.json"
    if f.exists():
        return read_json(f), True
    r = c.predict_parts([im, prompt])
    rec = {"key": key, "created_at": utc_now(), **r.to_dict(), "prompt_sha256": GR.sha(prompt)}
    if r.status == "success":
        write_json(f, rec)
    return rec, False


def smoke(a) -> int:
    c, desc = client(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache or (out / "cache" if a.mock else SHARED_CACHE))
    fp = c.fingerprint()
    rows = []
    for i, (pil, true) in enumerate(GR.smoke_images()):
        sent, tf = GR.normalize_1000(pil)
        im = PreparedImage(image=sent, original_size=pil.size, sent_size=sent.size)
        img_id = GR.sha(f"smoke{i}:{pil.size}:{true}") if tf["identity"] else GR.sha(f"smoke{i}:{pil.size}:{true}|{GR.NORM_ID}")
        key = GR.cache_key(img_id, GR.SMOKE_PROMPT, fp, FROZEN_GEN)
        r, hit = call(c, cache, key, im, GR.SMOKE_PROMPT)
        W, H = pil.size
        res = (r.get("model_input_resolution") or [None])[0]
        row = {"i": i, "size": [W, H], "sent_size": list(sent.size), "normalization": tf, "true": true, "raw": r.get("raw_response"),
               "model_input_resolution": res, "cache_hit": hit, "latency_ms": r.get("latency_ms"), "status": r.get("status"), "error": r.get("error")}
        for conv in ("relative_1000", "absolute_resized"):                 # both read on the 1000 x 1000 frame, then un-letterboxed
            box, st = GR.parse_smoke(r.get("raw_response"), W, H, conv, res, tf)
            row[conv] = {"box": box, "status": st, "iou": round(GR.iou(box, true), 4) if box else 0.0}
        rows.append(row)
    summ = {}
    for conv in ("relative_1000", "absolute_resized"):
        ious = [r[conv]["iou"] for r in rows]
        ok = sum(r[conv]["status"] == "OK" for r in rows)
        summ[conv] = {"median_iou": round(float(np.median(ious)), 4), "valid": ok, "pass": float(np.median(ious)) >= 0.8 and ok >= 7}
    decision = "PASS: run the pilot" if summ["relative_1000"]["pass"] else "FAIL: stop step 1 (amendment 1 allows no further amendment)"
    write_json(out / "smoke.json", {"created_at": utc_now(), "amendment": AMENDMENT, "normalization": GR.NORM_ID, "model": desc, "fingerprint": fp,
                                    "generation": FROZEN_GEN, "prompt": GR.SMOKE_PROMPT, "cache_dir": str(cache), "rows": rows, "summary": summ,
                                    "cache_hits": sum(r["cache_hit"] for r in rows), "decision": decision, "gpu_peak_mb": gpu_peak_mb(),
                                    "mock": bool(a.mock)})
    print(summ, "->", decision)
    return 0 if summ["relative_1000"]["pass"] else 1


def data_roots(a) -> dict:
    """Image roots: explicit flags win; otherwise taken from the server config (dataset.root) and the checkout that holds it
    (its knowledge/fineg_kb_v1), so the runner can live in a separate worktree."""
    ds, fg = a.dataset_root, a.fineg_root
    if a.server_config:
        cfgp = Path(a.server_config).resolve()
        bench = cfgp.parent.parent                                   # <checkout>/SurgIR_Bench/configs/x.yaml -> <checkout>/SurgIR_Bench
        if not ds:
            r = Path(load_yaml(cfgp)["dataset"]["root"])
            ds = str(r if r.is_absolute() else bench / r)
        if not fg:
            fg = str(bench / "knowledge" / "fineg_kb_v1")
    return {"dataset": Path(ds or "FGVC12_CVPR2025_Datasets"), "fineg": Path(fg or "knowledge/fineg_kb_v1")}


def smoke_gate(out: Path, fp: dict, mock: bool) -> dict:
    """Amendment 1: the pilot runs only after a passing smoke test of the same amendment, model fingerprint and backend."""
    f = out / "smoke.json"
    if not f.exists():
        raise SystemExit(f"{f} not found: run the smoke stage with the same --out first")
    sm = read_json(f)
    if sm.get("amendment") != AMENDMENT or sm.get("normalization") != GR.NORM_ID:
        raise SystemExit("smoke.json is not an amendment-1 smoke test")
    if sm.get("fingerprint") != fp or bool(sm.get("mock")) != mock:
        raise SystemExit("smoke.json was produced with a different model fingerprint")
    if not sm.get("summary", {}).get("relative_1000", {}).get("pass"):
        raise SystemExit("smoke test did not pass the frozen gate: step 1 stops (protocol section 9)")
    return {"smoke_sha256": sha256_file(f), "summary": sm["summary"], "decision": sm.get("decision"), "pass": True}


def pilot(a) -> int:
    man = read_json(Path(a.manifest))
    c, desc = client(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache or (out / "cache" if a.mock else SHARED_CACHE))
    fp = c.fingerprint()
    gate = smoke_gate(out, fp, bool(a.mock))
    roots = data_roots(a)
    rows, hits, t_all = [], 0, time.perf_counter()
    for e in man["images"]:
        p = roots[e["root"]] / e["rel_path"]
        if sha256_file(p) != e["sha256"]:
            raise SystemExit(f"{e['id']}: image does not match the manifest")
        im = prepare_image(p)                                  # original resolution, metadata stripped
        sent, tf = GR.normalize_1000(im.image)                 # amendment 1: letterbox + resize to 1000 x 1000
        if list(im.original_size) != list(e["size"]):
            raise SystemExit(f"{e['id']}: image size does not match the manifest")
        img_id = e["sha256"] if tf["identity"] else GR.sha(f"{e['sha256']}|{GR.NORM_ID}")
        key = GR.cache_key(img_id, GR.GENERIC_PROMPT, fp, FROZEN_GEN)
        r, hit = call(c, cache, key, PreparedImage(image=sent, original_size=im.original_size, sent_size=sent.size), GR.GENERIC_PROMPT)
        hits += hit
        W, H = e["size"]
        res = (r.get("model_input_resolution") or [None])[0]
        parsed = GR.parse_grounding(r.get("raw_response"), W, H, "relative_1000", res, tf)
        rows.append({"id": e["id"], "kind": e["kind"], "size": [W, H], "sent_size": list(sent.size), "normalization": tf,
                     "status": r.get("status"), "error": r.get("error"), "cache_hit": hit,
                     "latency_ms": r.get("latency_ms"), "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens"),
                     "model_input_resolution": res, "finish_reason": (r.get("extra") or {}).get("finish_reason"),
                     "thinking_effective": (r.get("extra") or {}).get("thinking_effective"), "raw": r.get("raw_response"), "parsed": parsed})
    calls = [r for r in rows if not r["cache_hit"]]
    lat = [r["latency_ms"] for r in calls if r["latency_ms"] is not None]
    summ = {"images": len(rows), "qwen_calls": len(calls), "cache_hits": hits, "cache_hit_rate": round(hits / max(1, len(rows)), 4),
            "inference_errors": sum(r["status"] != "success" for r in rows),
            "parse_failures": sum(r["parsed"]["status"] == "PARSE_FAILURE" for r in rows),
            "coordinate_failures": sum(r["parsed"]["coordinate_failures"] for r in rows),
            "truncated": sum(r["finish_reason"] == "length" for r in rows),
            "latency_ms_median": round(float(np.median(lat)), 1) if lat else None, "latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None,
            "input_tokens": int(sum(r["input_tokens"] or 0 for r in calls)), "output_tokens": int(sum(r["output_tokens"] or 0 for r in calls)),
            "gpu_peak_mb": gpu_peak_mb(), "wall_s": round(time.perf_counter() - t_all, 1)}
    write_json(out / "pilot.json", {"created_at": utc_now(), "amendment": AMENDMENT, "normalization": GR.NORM_ID, "smoke_gate": gate,
                                    "cache_dir": str(cache), "model": desc, "fingerprint": fp, "generation": FROZEN_GEN, "convention": "relative_1000",
                                    "prompt": GR.GENERIC_PROMPT, "prompt_sha256": GR.sha(GR.GENERIC_PROMPT), "manifest_sha256": sha256_file(Path(a.manifest)),
                                    "ground_truth_read": False, "mock": bool(a.mock), "summary": summ, "rows": rows})
    print(summ)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["smoke", "pilot"])
    ap.add_argument("--server-config", help="server experiment yaml holding model.model_path (git-ignored *.server.yaml)")
    ap.add_argument("--manifest", default="retrieval/phase10b4_dev_v2/pilot/manifest.json")
    ap.add_argument("--dataset-root", default=os.environ.get("SURGIR_DATASET_ROOT"), help="default: dataset.root of --server-config")
    ap.add_argument("--fineg-root", default=None, help="default: knowledge/fineg_kb_v1 next to --server-config's checkout")
    ap.add_argument("--out", default="retrieval/phase10b4_dev_v2/grounding_a1", help="amendment-1 outputs (smoke.json, pilot.json)")
    ap.add_argument("--cache", default=None, help=f"call cache (default {SHARED_CACHE}; <out>/cache with --mock); keys cover the sent "
                    "image, prompt, model fingerprint and decoding, so runs can share it")
    ap.add_argument("--mock", default=None, help="offline test only: a file whose text is returned for every call (mock backend)")
    a = ap.parse_args()
    if not a.mock and not a.server_config:
        raise SystemExit("--server-config is required (the local Qwen3.5-9B snapshot path)")
    return {"smoke": smoke, "pilot": pilot}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())

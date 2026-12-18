#!/usr/bin/env python3
"""Phase 12 (V2K) server side: name-blind Qwen3.5-9B descriptions of the manifest images (no label, no candidate, no knowledge).

  python scripts/run_phase12v2k_describe.py preflight --server-config <yaml> [--tag main]
  python scripts/run_phase12v2k_describe.py smoke     --server-config <yaml> [--tag main]     # 2 images x (top, crop, side) + 1 control
  python scripts/run_phase12v2k_describe.py run       --server-config <yaml> [--tag main] [--stage A|B|controls|all] [--calls top,crop,side] [--limit N]
  python scripts/run_phase12v2k_describe.py status    [--tag main]
  (offline test: --mock <responses.json> instead of --server-config)

One call per (call kind, unique image); every call is cached under (image id, prompt sha256, model fingerprint, generation), so a
re-run resumes and a crashed run loses at most the call in flight. `run` needs a PASS smoke.json in the same tag directory.
Outputs: results/phase12v2k/<tag>/{preflight,smoke,run_meta,status}.json and descriptions.jsonl (one row per call).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kave import inputs as IN  # noqa: E402
from surgir_bench.kave.engine import cache_key  # noqa: E402
from surgir_bench.models.factory import make_client  # noqa: E402
from surgir_bench.v2k import describe as D  # noqa: E402

CONFIG = "configs/phase12v2k.yaml"


def cfg() -> dict:
    return load_yaml(resolve_path(CONFIG))


def make(a, c):
    g = dict(c["generation"]["describe"])
    if a.mock:
        rs = read_json(Path(a.mock))
        mc = {"backend": "mock", "name": "mock-v2k", "responses": [rs["top"]], "mode": rs.get("mode", "constant"),
              "prompt_rules": [{"contains": "enlarged crop", "responses": [rs["working_end"]]}, {"contains": "side-view", "responses": [rs["working_end"]]}]}
        cl = make_client(mc, g)
        return cl, cl.fingerprint()
    if not a.server_config:
        raise SystemExit("--server-config is required (or --mock for an offline test)")
    sc = load_yaml(Path(a.server_config))
    mc = {**sc["model"], **c["model"]["frozen"]}
    if mc.get("backend") != "local":
        raise SystemExit("Phase 12 (V2K) describes with the local Qwen3.5-9B backend only")
    cl = make_client(mc, g)
    return cl, cl.fingerprint()


def dataset_root(a) -> Path:
    if a.dataset_root:
        return resolve_path(a.dataset_root)
    if a.server_config:
        return Path(load_yaml(Path(a.server_config))["dataset"]["root"])
    return resolve_path("FGVC12_CVPR2025_Datasets")


def cache_dir(a, c) -> Path:
    """Qwen call cache; mock runs use their own directory so they can never mix with real responses."""
    return resolve_path(c["outputs"]["cache"]) / ("mock" if a.mock else "qwen")


def tag_dir(a, c) -> Path:
    d = resolve_path(c["outputs"]["results_root"]) / a.tag
    d.mkdir(parents=True, exist_ok=True)
    return d


class Images:
    """Sent images: originals (file sha256), crops (pixel sha256 of the sent crop), controls (pixel sha256)."""

    def __init__(self, man: dict, root: Path, crop_cfg: dict, ctrl_cfg: dict):
        self.man, self.root, self.cc, self.ctrl, self._mem = man, root, crop_cfg, ctrl_cfg, {}

    def get(self, call: str, key: str):
        if (call, key) in self._mem:
            return self._mem[(call, key)]
        if call in ("blank", "patch_shuffled"):
            base, _, _ = self.get("top", key)
            img = base.image
            from PIL import Image
            if call == "blank":
                out = Image.new("RGB", img.size, (128, 128, 128))
            else:
                g = int(self.ctrl["grid"])
                W, H = img.size
                tiles = [(x * W // g, y * H // g, (x + 1) * W // g, (y + 1) * H // g) for y in range(g) for x in range(g)]
                perm = list(range(len(tiles)))
                random.Random(int(self.ctrl["seed"])).shuffle(perm)
                out = Image.new("RGB", img.size)
                for dst, src in zip(tiles, perm):
                    s = tiles[src]
                    out.paste(img.crop(s).resize((dst[2] - dst[0], dst[3] - dst[1])), dst[:2])
            r = (IN.prepared(out), IN.pixel_sha256(out), {"view": call, "of": key})
        elif call == "crop":
            c = self.man["images"][key].get("crop") or {}
            if not c.get("box"):
                raise KeyError("no crop box")
            top, _, _ = self.get("top", key)
            native, sent = IN.make_crop(top.image, c["box"], int(self.cc["sent_long_side"]))
            if c.get("native_pixel_sha256") and IN.pixel_sha256(native) != c["native_pixel_sha256"]:
                raise SystemExit(f"{key}: native crop pixels differ from the manifest")
            r = (IN.prepared(sent), IN.pixel_sha256(sent), {"view": "crop", "box": c["box"], "native_size": list(native.size)})
        else:
            im = self.man["images"][key][call]
            p = self.root / im["path"]
            if sha256_file(p) != im["sha256"]:
                raise SystemExit(f"{key} {call}: image sha256 differs from the manifest")
            img = IN.load_clean(p)
            r = (IN.prepared(img), im["sha256"], {"view": call, "size": list(img.size)})
        self._mem[(call, key)] = r
        return r


def describe(client, fp: dict, gen: dict, cache: Path, ims: Images, call: str, key: str) -> dict:
    pcall = "top" if call in ("blank", "patch_shuffled") else call
    prompt = D.prompt(pcall)
    img, iid, meta = ims.get(call, key)
    k = cache_key([iid], prompt, fp, gen)
    f = cache / k[:2] / f"{k}.json"
    if f.exists():
        rec = {**read_json(f), "cache_hit": True}
    else:
        client.gen_cfg = dict(gen)
        r = client.predict_parts([img, prompt])
        rec = {"key": k, "created_at": utc_now(), "image_ids": [iid], "prompt_sha256": D.sha(prompt), "generation": gen, **r.to_dict(), "cache_hit": False}
        if r.status == "success":
            f.parent.mkdir(parents=True, exist_ok=True)
            write_json(f, {k2: v for k2, v in rec.items() if k2 != "cache_hit"})
    parsed = D.parse(pcall, rec.get("raw_response")) if rec.get("status") == "success" else {"ok": False}
    return {"call": call, "image_key": key, "image_id": iid, "input": meta, "prompt_version": D.PROMPT_VERSION, "parser_version": D.PARSER_VERSION,
            "status": rec.get("status"), "error": rec.get("error"), "cache_hit": rec["cache_hit"], "latency_ms": rec.get("latency_ms"),
            "output_tokens": rec.get("output_tokens"), "finish_reason": (rec.get("extra") or {}).get("finish_reason"), "key": k,
            "raw_response": rec.get("raw_response"), "parsed": parsed}


def plan(man: dict, stage: str, calls: list[str]) -> list[tuple[str, str]]:
    recs = [r for r in man["records"].values() if stage == "all" or stage in r["stages"]] if stage != "controls" else []
    out = []
    for r in sorted(recs, key=lambda r: r["sample_id"]):
        for call in calls:
            key = ("side:" + r["side"]) if call == "side" else r["top"]
            if call == "side" and not r["side"]:
                continue
            if call == "crop" and not (man["images"][r["top"]].get("crop") or {}).get("box"):
                continue
            if (call, key) not in out:
                out.append((call, key))
    if stage in ("controls", "all"):
        out += [(x["kind"], x["of"]) for x in man["controls"]]
    return out


def gpu_info() -> dict:
    try:
        import torch
        return {"cuda": torch.cuda.is_available(), "devices": [{"name": torch.cuda.get_device_name(i), "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2 ** 30, 1)}
                                                                for i in range(torch.cuda.device_count())],
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else 0.0}
    except Exception as e:  # noqa: BLE001
        return {"cuda": False, "error": str(e)}


def cmd_preflight(a, c) -> int:
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    root = dataset_root(a)
    chk = {"manifest has no answer field": man.get("contains_answer") is False and "answer" not in json.dumps(man["records"]),
           "config sha256 = manifest": sha256_file(resolve_path(CONFIG)) == man["config_sha256"],
           "dataset root exists": root.exists()}
    bad = [k for k, im in man["images"].items() for v in ("top", "side") if v in im and (not (root / im[v]["path"]).exists() or sha256_file(root / im[v]["path"]) != im[v]["sha256"])]
    chk["all manifest images present with their sha256"] = not bad
    if a.server_config:
        sc = load_yaml(Path(a.server_config))
        chk["model_path exists"] = Path(sc["model"]["model_path"]).exists()
        chk["CUDA available"] = gpu_info().get("cuda", False)
    chk["free disk >= 2 GB"] = shutil.disk_usage(resolve_path(c["outputs"]["results_root"]).parent).free / 2 ** 30 >= 2
    out = {"schema": "phase12v2k-preflight/v1", "created_at": utc_now(), "ok": all(chk.values()), "checks": chk, "missing_images": bad[:10],
           "plan": {s: len(plan(man, s, ["top", "crop", "side"])) for s in ("A", "B", "controls", "all")}, "git": git_info()}
    write_json(tag_dir(a, c) / "preflight.json", out)
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


def cmd_smoke(a, c) -> int:
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    client, fp = make(a, c)
    client.load()
    ims = Images(man, dataset_root(a), c["inputs"]["crop"], c["stages"]["controls"])
    cache = cache_dir(a, c)
    keys = [r for r in sorted(man["records"].values(), key=lambda r: r["sample_id"]) if "B" in r["stages"]][:2]
    jobs = [(call, ("side:" + r["side"]) if call == "side" else r["top"]) for r in keys for call in ("top", "crop", "side")] + [("blank", keys[0]["top"])]
    rows = [describe(client, fp, dict(c["generation"]["describe"]), cache, ims, call, k) for call, k in jobs]
    fails = sum(r["status"] != "success" for r in rows)
    bad = sum(not r["parsed"].get("ok") for r in rows)
    out = {"schema": "phase12v2k-smoke/v1", "created_at": utc_now(), "decision": "PASS" if fails == 0 and bad <= 1 else "FAIL",
           "rule": "every call succeeds and at most one response fails to parse", "fingerprint": fp, "gpu": gpu_info(), "git": git_info(),
           "rows": [{k: r[k] for k in ("call", "image_key", "status", "cache_hit", "latency_ms", "output_tokens", "finish_reason")} | {"parse_ok": r["parsed"].get("ok"),
                     "invalid": r["parsed"].get("invalid"), "head": (r["raw_response"] or "")[:300]} for r in rows]}
    write_json(tag_dir(a, c) / "smoke.json", out)
    for r in out["rows"]:
        print(r["call"], r["image_key"][:10], r["status"], "parse_ok", r["parse_ok"], "latency", r["latency_ms"], "tokens", r["output_tokens"], r["finish_reason"])
    print("smoke:", out["decision"])
    return 0 if out["decision"] == "PASS" else 1


def cmd_run(a, c) -> int:
    d = tag_dir(a, c)
    sm = d / "smoke.json"
    if not sm.exists() or read_json(sm)["decision"] != "PASS":
        raise SystemExit(f"{sm} is missing or not PASS: run smoke first")
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    client, fp = make(a, c)
    meta_p = d / "run_meta.json"
    if meta_p.exists() and (read_json(meta_p)["fingerprint"] != fp or read_json(meta_p)["config_sha256"] != sha256_file(resolve_path(CONFIG))):
        raise SystemExit(f"{meta_p} was written with another model fingerprint or config: use another --tag")
    client.load()
    calls = [x for x in a.calls.split(",") if x]
    jobs = plan(man, a.stage, calls)[: a.limit or None]
    write_json(meta_p, {"schema": "phase12v2k-run/v1", "created_at": utc_now(), "fingerprint": fp, "config_sha256": sha256_file(resolve_path(CONFIG)),
                        "manifest_sha256": sha256_file(resolve_path(c["outputs"]["manifest"])), "prompt_version": D.PROMPT_VERSION,
                        "parser_version": D.PARSER_VERSION, "generation": c["generation"]["describe"], "stage": a.stage, "calls": calls,
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "git": git_info(), "mock": bool(a.mock)})
    ims = Images(man, dataset_root(a), c["inputs"]["crop"], c["stages"]["controls"])
    cache = cache_dir(a, c)
    out_p = d / "descriptions.jsonl"
    done = {(r["call"], r["image_key"]) for r in read_jsonl(out_p) if r["status"] == "success"} if out_p.exists() else set()
    t0, new = time.time(), 0
    with open(out_p, "a") as fh:
        for i, (call, key) in enumerate(jobs, 1):
            if (call, key) in done:
                continue
            r = describe(client, fp, dict(c["generation"]["describe"]), cache, ims, call, key)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            new += not r["cache_hit"]
            el = time.time() - t0
            print(f"[{i}/{len(jobs)}] {call} {key[:12]} {r['status']} parse_ok={r['parsed'].get('ok')} hit={r['cache_hit']} "
                  f"elapsed {el / 60:.1f} min eta ~{(el / max(1, new)) * (len(jobs) - i) / 60:.1f} min", flush=True)
    return cmd_status(a, c)


def cmd_status(a, c) -> int:
    d = tag_dir(a, c)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    rows = list(read_jsonl(d / "descriptions.jsonl")) if (d / "descriptions.jsonl").exists() else []
    ok = {(r["call"], r["image_key"]) for r in rows if r["status"] == "success"}
    st = {"created_at": utc_now()}
    for s in ("A", "B", "controls"):
        jobs = plan(man, s, ["top", "crop", "side"])
        st[s] = {"jobs": len(jobs), "done": sum(j in ok for j in jobs), "complete": all(j in ok for j in jobs)}
    st["parse_failures"] = sum(1 for r in rows if r["status"] == "success" and not r["parsed"].get("ok"))
    st["inference_errors"] = sum(1 for r in rows if r["status"] != "success")
    write_json(d / "status.json", st)
    print(json.dumps(st, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage_cmd", choices=["preflight", "smoke", "run", "status"])
    ap.add_argument("--server-config")
    ap.add_argument("--dataset-root")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--stage", default="all", choices=["A", "B", "controls", "all"])
    ap.add_argument("--calls", default="top,crop,side")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mock")
    a = ap.parse_args()
    c = cfg()
    return {"preflight": cmd_preflight, "smoke": cmd_smoke, "run": cmd_run, "status": cmd_status}[a.stage_cmd](a, c)


if __name__ == "__main__":
    raise SystemExit(main())

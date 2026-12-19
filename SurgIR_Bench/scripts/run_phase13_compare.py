#!/usr/bin/env python3
"""Phase 13 (CCEM) server side: one Qwen3.5-9B comparison per (view, mode, query, candidate[, control]).

  python scripts/run_phase13_compare.py preflight --server-config <yaml> [--tag main] [--stage A] [--views V01]
  python scripts/run_phase13_compare.py smoke     --server-config <yaml> [--tag main]      # 1-image (C01), 2-image (C02, C03), 3-image (C03 V02)
  python scripts/run_phase13_compare.py run       --server-config <yaml> [--tag main] --stage A|B [--views V01] [--modes C01,C02,C03] [--controls] [--limit N]
  python scripts/run_phase13_compare.py status    [--tag main]
  (offline test: --mock <responses.json> instead of --server-config)

Backend = model.backend of the server config: `local` (HF transformers, one call at a time - the frozen protocol) or, under
amendment S1 (configs/phase13_sglang.yaml, docs/phase13_amendment_sglang.md), `sglang` (a local SGLang server, --workers
concurrent requests, its own cache folder and its own tag, default `sgl`). A tag never mixes backends or servers. The SGLang
smoke adds a batch-invariance check: 3 more copies of each smoke request, sent at once with 12 other requests, must equal
the answer the same request gets alone.

Every call is cached under (image ids, full prompt text incl. the knowledge card, model fingerprint, generation): C02 and C03 never
share a cached answer, a re-run resumes, a crash loses at most the call in flight. `run` needs a PASS smoke.json in the same tag
directory (a V02 run also needs the 3-image smoke row). Stage C is refused unless --allow-stage-c.
Outputs: results/phase13/<tag>/{preflight,smoke,run_meta,status}.json and compare.jsonl (one row per call).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.ccem import cards as K  # noqa: E402
from surgir_bench.ccem import prompts as P  # noqa: E402
from surgir_bench.common import git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kave import inputs as IN  # noqa: E402
from surgir_bench.kave.engine import cache_key  # noqa: E402
from surgir_bench.models.factory import make_client  # noqa: E402

import phase13_prepare as PR  # noqa: E402

CONFIG = "configs/phase13.yaml"
SGL_CONFIG = "configs/phase13_sglang.yaml"            # amendment S1 (SGLang backend)
VIEWS = {"V01": ["top"], "V02": ["top", "side"]}


def cfg() -> dict:
    return load_yaml(resolve_path(CONFIG))


def make(a, c):
    g = dict(c["generation"]["compare"])
    if a.mock:
        rs = read_json(Path(a.mock))
        mc = {"backend": "mock", "name": "mock-ccem", "responses": rs["knowledge"], "mode": rs.get("mode", "hash_cycle"),
              "prompt_rules": [{"contains": "REFERENCE image:", "responses": rs["visual"]}]}
        cl = make_client(mc, g)
        return cl, cl.fingerprint()
    if not a.server_config:
        raise SystemExit("--server-config is required (or --mock for an offline test)")
    sc = load_yaml(Path(a.server_config))
    mc = {**sc["model"], **c["model"]["frozen"]}
    if mc.get("backend") == "sglang":
        return make_sglang(mc, g)
    if mc.get("backend") != "local":
        raise SystemExit("Phase 13 compares with the local Qwen3.5-9B backend (HF) or, under amendment S1, the sglang backend only")
    cl = make_client(mc, g)
    return cl, cl.fingerprint()


def sgl_cfg() -> dict:
    return load_yaml(resolve_path(SGL_CONFIG))


def backend_of(a) -> str:
    if a.mock:
        return "mock"
    return str(load_yaml(Path(a.server_config))["model"].get("backend")) if a.server_config else "local"


def make_sglang(mc: dict, g: dict):
    from surgir_bench.models.sglang_client import REQUEST_SAMPLING, SGLangError
    s = sgl_cfg()
    if s["client"]["request_sampling"] != REQUEST_SAMPLING:
        raise SystemExit(f"{SGL_CONFIG} request_sampling differs from the client's {REQUEST_SAMPLING}")
    cl = make_client({**mc, "timeout_s": s["client"]["timeout_s"], "max_retries": s["client"]["max_retries"]}, g)
    try:
        fp = cl.fingerprint()
    except SGLangError as e:
        raise SystemExit(str(e)) from e
    bad = {k: {"server": cl.server.get(k), "required": v} for k, v in s["server"]["require"].items() if cl.server.get(k) != v}
    if bad:
        raise SystemExit(f"the SGLang server must run with {bad} (amendment S1): restart it as in reports/phase13_sglang_runbook.md")
    return cl, fp


def workers_of(a) -> int:
    b = backend_of(a)
    n = a.workers or (int(sgl_cfg()["client"]["workers"]) if b == "sglang" else 1)
    if b == "local" and n != 1:
        raise SystemExit("the local (HF) backend runs one call at a time (frozen protocol): --workers must be 1")
    return n


def guard_tag(d: Path, fp: dict) -> None:
    """A tag holds one backend / server: refuse a smoke or run whose fingerprint differs from what the tag already holds."""
    for f in ("run_meta.json", "smoke.json"):
        if (d / f).exists() and read_json(d / f).get("fingerprint") not in (None, fp):
            raise SystemExit(f"{d / f} was written with another model fingerprint (backend / server): use another --tag")


def nvidia_smi() -> list | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [dict(zip(("index", "name", "memory_used_mb", "memory_total_mb"), [x.strip() for x in ln.split(",")])) for ln in out.splitlines() if ln.strip()]


def dataset_root(a) -> Path:
    if a.dataset_root:
        return resolve_path(a.dataset_root)
    if a.server_config:
        return Path(load_yaml(Path(a.server_config))["dataset"]["root"])
    return resolve_path("FGVC12_CVPR2025_Datasets")


def kb_root(a, c) -> Path:
    return resolve_path(a.kb_root) if a.kb_root else resolve_path(c["references"]["kb_root"])


def cache_dir(a, c) -> Path:
    root = Path(os.environ["SURGIR_PHASE13_CACHE"]) if os.environ.get("SURGIR_PHASE13_CACHE") else resolve_path(c["outputs"]["cache"])   # tests only
    if a.mock:
        return root / "mock"
    return root / (sgl_cfg()["outputs"]["cache_subdir"] if backend_of(a) == "sglang" else "qwen")


def tag_dir(a, c) -> Path:
    d = resolve_path(c["outputs"]["results_root"]) / a.tag
    d.mkdir(parents=True, exist_ok=True)
    return d


class Images:
    def __init__(self, man: dict, root: Path, kb: Path, ctrl: dict):
        self.man, self.root, self.kb, self.ctrl, self._mem = man, root, kb, ctrl, {}

    def query(self, view: str, sha: str, control: str | None = None):
        k = (view, sha, control)
        if k in self._mem:
            return self._mem[k]
        im = self.man["images"][sha]["top"] if view == "top" else self.man["images"]["side:" + sha]["side"]
        p = self.root / im["path"]
        if sha256_file(p) != im["sha256"]:
            raise SystemExit(f"{sha[:12]} {view}: image sha256 differs from the manifest")
        img = IN.load_clean(p)
        iid = im["sha256"]
        if control == "blank":
            from PIL import Image
            img = Image.new("RGB", img.size, (128, 128, 128))
            iid = IN.pixel_sha256(img)
        elif control == "patch_shuffled":
            from PIL import Image
            g = int(self.ctrl["grid"])
            W, H = img.size
            tiles = [(x * W // g, y * H // g, (x + 1) * W // g, (y + 1) * H // g) for y in range(g) for x in range(g)]
            perm = list(range(len(tiles)))
            random.Random(int(self.ctrl["seed"])).shuffle(perm)
            out = Image.new("RGB", img.size)
            for dst, src in zip(tiles, perm):
                s = tiles[src]
                out.paste(img.crop(s).resize((dst[2] - dst[0], dst[3] - dst[1])), dst[:2])
            img, iid = out, IN.pixel_sha256(out)
        self._mem[k] = (IN.prepared(img), iid, list(img.size))
        return self._mem[k]

    def reference(self, idx: int):
        k = ("ref", idx)
        if k not in self._mem:
            r = self.man["references"][str(idx)]
            p = self.kb / r["path"]
            if sha256_file(p) != r["sha256"]:
                raise SystemExit(f"reference {idx}: sha256 differs from the manifest")
            img = IN.load_clean(p)
            self._mem[k] = (IN.prepared(img), r["sha256"], list(img.size))
        return self._mem[k]


def job_id(j: dict) -> str:
    return json.dumps({k: j[k] for k in ("view", "mode", "top", "side", "candidate", "control")}, sort_keys=True)


def request(ims: Images, man: dict, j: dict) -> dict:
    """The model input of one job: parts in display order, image ids, sent sizes, prompt text, reference index and card."""
    ctl = j.get("control") or {}
    e = j["candidate"]
    ke = ctl.get("knowledge_of") or e
    re_ = ctl.get("reference_of") or e
    card = man["cards"][ke]
    views = VIEWS[j["view"]]
    lay = P.layout(j["mode"], views, K.card_text(card) if j["mode"] in ("C01", "C03") else None)
    parts, ids, sizes = [], [], {}
    ref_idx = man["selection"][j["top"]][re_]["ref_index"] if j["mode"] in ("C02", "C03") else None
    for kind, v in lay:
        if kind == "text":
            parts.append(v)
            continue
        if v == "reference":
            img, iid, sz = ims.reference(ref_idx)
        else:
            img, iid, sz = ims.query(v, j["top"] if v == "top" else j["side"], ctl.get("query"))
        parts.append(img)
        ids.append(f"{v}:{iid}")
        sizes[v] = sz
    return {"parts": parts, "ids": ids, "sizes": sizes, "text": P.prompt_text(lay), "ref_idx": ref_idx, "card_of": ke, "card": card, "views": views}


def compare(client, fp: dict, gen: dict, cache: Path, ims: Images, man: dict, j: dict) -> dict:
    q = request(ims, man, j)
    parts, ids, sizes, text, ref_idx, ke, card, views = (q[x] for x in ("parts", "ids", "sizes", "text", "ref_idx", "card_of", "card", "views"))
    k = cache_key(ids, text, fp, gen)
    f = cache / k[:2] / f"{k}.json"
    if f.exists():
        rec = {**read_json(f), "cache_hit": True}
    else:
        client.gen_cfg = dict(gen)
        r = client.predict_parts(parts)
        rec = {"key": k, "created_at": utc_now(), "image_ids": ids, "prompt_sha256": P.sha(text), "generation": gen, **r.to_dict(), "cache_hit": False}
        if r.status == "success":
            f.parent.mkdir(parents=True, exist_ok=True)
            write_json(f, {k2: v for k2, v in rec.items() if k2 != "cache_hit"})
    parsed = P.parse(j["mode"], rec.get("raw_response"), views) if rec.get("status") == "success" else {"ok": False, "comparisons": []}
    return {"job": job_id(j), **{x: j[x] for x in ("view", "mode", "top", "side", "candidate")}, "control": j.get("control"),
            "reference_index": ref_idx, "reference_sha256": man["references"][str(ref_idx)]["sha256"] if ref_idx is not None else None,
            "card_of": ke, "card_sha256": card["sha256"] if j["mode"] in ("C01", "C03") else None, "image_ids": ids, "sent_sizes": sizes,
            "prompt_version": P.PROMPT_VERSION, "parser_version": P.PARSER_VERSION, "status": rec.get("status"), "error": rec.get("error"),
            "cache_hit": rec["cache_hit"], "latency_ms": rec.get("latency_ms"), "input_tokens": rec.get("input_tokens"), "output_tokens": rec.get("output_tokens"),
            "model_input_resolution": rec.get("model_input_resolution"), "finish_reason": (rec.get("extra") or {}).get("finish_reason"), "key": k,
            "raw_response": rec.get("raw_response"), "parsed": parsed}


def gpu_info(reset: bool = False) -> dict:
    try:
        import torch
        if not torch.cuda.is_available():
            return {"cuda": False}
        out = {"cuda": True, "devices": [{"name": torch.cuda.get_device_name(i), "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2 ** 30, 1)}
                                         for i in range(torch.cuda.device_count())],
               "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)}
        if reset:
            torch.cuda.reset_peak_memory_stats()
        return out
    except Exception as e:  # noqa: BLE001
        return {"cuda": False, "error": str(e)}


def stage_jobs(man: dict, c: dict, a) -> list[dict]:
    if a.stage == "C" and not a.allow_stage_c:
        raise SystemExit("stage C (independent confirmation) is refused without --allow-stage-c")
    views = [v for v in a.views.split(",") if v]
    modes = [m for m in a.modes.split(",") if m]
    js = PR.jobs(man, c, a.stage, views, modes) if modes else []
    if a.controls:
        js += PR.jobs(man, c, "A", ["V01"], [], controls=True)
    return js[: a.limit or None]


def cmd_preflight(a, c) -> int:
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    root, kb = dataset_root(a), kb_root(a, c)
    js = stage_jobs(man, c, a)
    chk = {"manifest has no answer field": man.get("contains_answer") is False and '"answer"' not in json.dumps(man["records"]),
           "config sha256 = manifest": sha256_file(resolve_path(CONFIG)) == man["config_sha256"],
           "dataset root exists": root.exists(), "KB root exists": kb.exists()}
    need_q = {(("top", j["top"])) for j in js} | {("side", j["side"]) for j in js if j["side"]}
    bad_q = [f"{v}:{s[:12]}" for v, s in sorted(need_q) if not (root / (man["images"][s]["top"] if v == "top" else man["images"]["side:" + s]["side"])["path"]).exists()]
    need_r = sorted({man["selection"][j["top"]][(j.get("control") or {}).get("reference_of") or j["candidate"]]["ref_index"] for j in js if j["mode"] in ("C02", "C03")})
    bad_r = [i for i in need_r if not (kb / man["references"][str(i)]["path"]).exists() or sha256_file(kb / man["references"][str(i)]["path"]) != man["references"][str(i)]["sha256"]]
    chk["all query images present"] = not bad_q
    chk["all reference images present with their sha256"] = not bad_r
    if a.server_config:
        sc = load_yaml(Path(a.server_config))
        chk["model_path exists"] = Path(sc["model"]["model_path"]).exists()
        if backend_of(a) == "sglang":
            try:
                make(a, c)
                chk["SGLang server serves model_path with the required arguments"] = True
            except SystemExit as e:
                print(f"SGLang: {e}")
                chk["SGLang server serves model_path with the required arguments"] = False
        else:
            chk["CUDA available"] = gpu_info().get("cuda", False)
    chk["free disk >= 2 GB"] = shutil.disk_usage(resolve_path(c["outputs"]["results_root"]).parent).free / 2 ** 30 >= 2
    out = {"schema": "phase13-preflight/v1", "created_at": utc_now(), "ok": all(chk.values()), "checks": chk, "missing_query_images": bad_q[:10],
           "missing_references": [man["references"][str(i)]["path"] for i in bad_r[:20]], "n_missing_references": len(bad_r),
           "jobs": len(js), "references_needed": len(need_r), "git": git_info()}
    write_json(tag_dir(a, c) / "preflight.json", out)
    lst = tag_dir(a, c) / "references_needed.txt"                # KB-root-relative paths, for rsync --files-from
    lst.write_text("".join(man["references"][str(i)]["path"] + "\n" for i in need_r))
    print(json.dumps(out, indent=1))
    print(f"reference list: {lst} ({len(need_r)} files)")
    return 0 if out["ok"] else 1


def batch_check(client, ims: Images, man: dict, c: dict, smoke_jobs: list[dict], workers: int) -> dict:
    """Each smoke request alone (fresh, no cache), then `copies` more copies of each sent at once with `fillers` other stage A
    requests: every copy must equal the solo answer (outputs do not depend on what else the server batches)."""
    s = sgl_cfg()["smoke"]
    keyset = {job_id(j) for j in smoke_jobs}
    fill = [j for j in PR.jobs(man, c, "A", ["V01"], ["C02", "C03", "C01"]) if job_id(j) not in keyset][: int(s["fillers"])]
    client.gen_cfg = dict(c["generation"]["compare"])
    solo = [client.predict_parts(request(ims, man, j)["parts"]) for j in smoke_jobs]
    batch = [(n, j) for j in smoke_jobs for n in range(int(s["copies"]))]
    load = [request(ims, man, j)["parts"] for _, j in batch] + [request(ims, man, j)["parts"] for j in fill]
    t0 = time.time()
    with ThreadPoolExecutor(max(1, min(workers, len(load)))) as ex:
        res = list(ex.map(client.predict_parts, load))
    mism = []
    for (n, j), r in zip(batch, res):
        ref = solo[smoke_jobs.index(j)].raw_response
        if r.status != "success" or r.raw_response != ref:
            a_, b_ = ref or "", r.raw_response or ""
            k = next((i for i in range(min(len(a_), len(b_))) if a_[i] != b_[i]), min(len(a_), len(b_)))
            mism.append({"view": j["view"], "mode": j["mode"], "copy": n, "status": r.status, "first_difference_at_char": k})
    return {"checked": True, "workers": workers, "copies": len(batch), "fillers": len(fill), "equal": len(batch) - len(mism),
            "ok": not mism and all(r.status == "success" for r in solo), "fillers_ok": sum(r.status == "success" for r in res[len(batch):]),
            "seconds": round(time.time() - t0, 1), "solo": [r.raw_response for r in solo], "mismatches": mism, "rule": s["rule"]}


def cmd_smoke(a, c) -> int:
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    client, fp = make(a, c)
    workers = workers_of(a)
    guard_tag(tag_dir(a, c), fp)
    client.load()
    ims = Images(man, dataset_root(a), kb_root(a, c), c["controls"])
    cache = cache_dir(a, c)
    r = sorted((r for r in man["records"].values() if "A" in r["stages"] and r.get("side")), key=lambda r: r["sample_id"])[0]
    e = next(x for x in r["candidates"] if man["cards"][x]["n_facts"])
    jobs = [("1 image", {"view": "V01", "mode": "C01", "top": r["top"], "side": None, "candidate": e, "control": None}),
            ("2 images", {"view": "V01", "mode": "C02", "top": r["top"], "side": None, "candidate": e, "control": None}),
            ("2 images", {"view": "V01", "mode": "C03", "top": r["top"], "side": None, "candidate": e, "control": None}),
            ("3 images", {"view": "V02", "mode": "C03", "top": r["top"], "side": r["side"], "candidate": e, "control": None})]
    rows = []
    if client.backend == "local":
        gpu_info(reset=True)
    for label, j in jobs:
        x = compare(client, fp, dict(c["generation"]["compare"]), cache, ims, man, j)
        g = gpu_info(reset=True) if client.backend == "local" else {}
        rows.append({"layout": label, "view": j["view"], "mode": j["mode"], "status": x["status"], "cache_hit": x["cache_hit"], "latency_ms": x["latency_ms"],
                     "input_tokens": x["input_tokens"], "output_tokens": x["output_tokens"], "finish_reason": x["finish_reason"],
                     "model_input_resolution": x["model_input_resolution"], "sent_sizes": x["sent_sizes"], "peak_gpu_allocated_mb": g.get("peak_allocated_mb"),
                     "parse_ok": x["parsed"].get("ok"), "attributes_in_response": sum(cc["present_in_response"] for cc in x["parsed"].get("comparisons", [])),
                     "invalid": x["parsed"].get("invalid", [])[:8], "head": (x["raw_response"] or "")[:300], "head_full": x["raw_response"]})
    fails = sum(r["status"] != "success" for r in rows)
    bad = sum(not r["parse_ok"] for r in rows)
    trunc = sum(r["finish_reason"] == "length" for r in rows)
    bc = {"checked": False}
    if workers > 1:                                       # concurrent backends (SGLang; mock in tests) must be batch invariant
        bc = batch_check(client, ims, man, c, [j for _, j in jobs], workers)
        for x, solo in zip(rows, bc.pop("solo")):
            x["solo_repeat_equal"] = solo == x["head_full"]
    for x in rows:
        x.pop("head_full", None)
    ok = fails == 0 and bad == 0 and trunc == 0 and (bc["ok"] if bc["checked"] else True)
    out = {"schema": "phase13-smoke/v1", "created_at": utc_now(), "decision": "PASS" if ok else "FAIL",
           "three_image_ok": rows[-1]["status"] == "success" and rows[-1]["parse_ok"],
           "rule": "all four calls succeed, parse, and stop before max_new_tokens" + ("; " + bc["rule"] if bc["checked"] else ""),
           "backend": client.backend, "fingerprint": fp, "batch_invariance": bc,
           "gpu": gpu_info() if client.backend == "local" else {"nvidia_smi": nvidia_smi(),
                                                                "note": "SGLang preallocates GPU memory (mem_fraction_static): memory.used is not what the model needs"},
           **({"server": client.describe()} if client.backend == "sglang" else {}), "git": git_info(), "rows": rows}
    write_json(tag_dir(a, c) / "smoke.json", out)
    for x in rows:
        print(x["layout"], x["view"], x["mode"], x["status"], "parse_ok", x["parse_ok"], "attrs", x["attributes_in_response"], "latency", x["latency_ms"],
              "in/out tokens", x["input_tokens"], x["output_tokens"], x["finish_reason"], "peak MB", x["peak_gpu_allocated_mb"], "resolution", x["model_input_resolution"])
    if bc["checked"]:
        print(f"batch invariance: {bc['equal']}/{bc['copies']} concurrent copies equal their solo answer, {bc['fillers']} fillers, "
              f"{bc['workers']} workers, {bc['seconds']} s -> {'ok' if bc['ok'] else 'FAILED'}")
    print("smoke:", out["decision"])
    return 0 if out["decision"] == "PASS" else 1


def cmd_run(a, c) -> int:
    d = tag_dir(a, c)
    sm = d / "smoke.json"
    if not sm.exists() or read_json(sm)["decision"] != "PASS":
        raise SystemExit(f"{sm} is missing or not PASS: run smoke first")
    if "V02" in a.views and not read_json(sm).get("three_image_ok"):
        raise SystemExit("V02 needs a successful 3-image smoke row")
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    client, fp = make(a, c)
    workers = workers_of(a)
    if client.backend == "sglang" and read_json(sm).get("fingerprint") != fp:
        raise SystemExit(f"{sm} was written for another SGLang server (version / arguments): run smoke again")
    meta_p = d / "run_meta.json"
    if meta_p.exists() and (read_json(meta_p)["fingerprint"] != fp or read_json(meta_p)["config_sha256"] != sha256_file(resolve_path(CONFIG))):
        raise SystemExit(f"{meta_p} was written with another model fingerprint or config: use another --tag")
    sgl = client.backend == "sglang"
    if sgl and meta_p.exists() and read_json(meta_p).get("amendment_config_sha256") != sha256_file(resolve_path(SGL_CONFIG)):
        raise SystemExit(f"{meta_p} was written with another {SGL_CONFIG}: use another --tag")
    guard_tag(d, fp)
    jobs = stage_jobs(man, c, a)
    client.load()
    write_json(meta_p, {"schema": "phase13-run/v1", "created_at": utc_now(), "fingerprint": fp, "config_sha256": sha256_file(resolve_path(CONFIG)),
                        "manifest_sha256": sha256_file(resolve_path(c["outputs"]["manifest"])), "prompt_version": P.PROMPT_VERSION, "parser_version": P.PARSER_VERSION,
                        "generation": c["generation"]["compare"], "stage": a.stage, "views": a.views, "modes": a.modes, "controls": a.controls,
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "git": git_info(), "mock": bool(a.mock),
                        "backend": client.backend, "workers": workers,
                        **({"amendment": sgl_cfg()["amendment"], "amendment_config_sha256": sha256_file(resolve_path(SGL_CONFIG)), "server": client.describe()}
                           if sgl else {})})
    ims = Images(man, dataset_root(a), kb_root(a, c), c["controls"])
    cache = cache_dir(a, c)
    out_p = d / "compare.jsonl"
    done = {r["job"] for r in read_jsonl(out_p) if r["status"] == "success"} if out_p.exists() else set()
    t0, new = time.time(), 0
    with open(out_p, "a") as fh:
        if workers == 1:
            for i, j in enumerate(jobs, 1):
                if job_id(j) in done:
                    continue
                r = compare(client, fp, dict(c["generation"]["compare"]), cache, ims, man, j)
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
                new += not r["cache_hit"]
                el = time.time() - t0
                print(f"[{i}/{len(jobs)}] {j['view']} {j['mode']} {j['top'][:10]} {j['candidate'][5:30]} {(j.get('control') or {}).get('kind', '')} {r['status']} "
                      f"parse_ok={r['parsed'].get('ok')} hit={r['cache_hit']} tokens={r['output_tokens']} elapsed {el / 60:.1f} min "
                      f"eta ~{(el / max(1, new)) * (len(jobs) - i) / 60:.1f} min", flush=True)
        else:
            run_concurrent(client, fp, dict(c["generation"]["compare"]), cache, ims, man, jobs, done, workers, fh,
                           int(sgl_cfg()["client"]["abort_after_consecutive_errors"]))
    return cmd_status(a, c)


def run_concurrent(client, fp, gen, cache, ims, man, jobs, done, workers, fh, abort_after: int) -> None:
    """`workers` calls in flight; rows are written (by this thread only) as they finish, so compare.jsonl is in completion
    order - scoring reads it by job id. Stops after `abort_after` consecutive inference errors (server down)."""
    todo = [j for j in jobs if job_id(j) not in done]
    skipped, t0, new, n, errs, aborted = len(jobs) - len(todo), time.time(), 0, 0, 0, False
    it = iter(todo)
    with ThreadPoolExecutor(workers) as ex:
        futs = {}
        for j in [x for _, x in zip(range(2 * workers), it)]:
            futs[ex.submit(compare, client, fp, dict(gen), cache, ims, man, j)] = j
        while futs:
            fin, _ = wait(futs, return_when=FIRST_COMPLETED)
            for f in fin:
                j = futs.pop(f)
                r = f.result()
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
                n += 1
                new += not r["cache_hit"]
                errs = errs + 1 if r["status"] != "success" else 0
                el = time.time() - t0
                print(f"[{skipped + n}/{len(jobs)}] {j['view']} {j['mode']} {j['top'][:10]} {j['candidate'][5:30]} {(j.get('control') or {}).get('kind', '')} "
                      f"{r['status']} parse_ok={r['parsed'].get('ok')} hit={r['cache_hit']} tokens={r['output_tokens']} elapsed {el / 60:.1f} min "
                      f"eta ~{(el / max(1, n)) * (len(todo) - n) / 60:.1f} min", flush=True)
                aborted = aborted or errs >= abort_after
                nxt = None if aborted else next(it, None)
                if nxt is not None:
                    futs[ex.submit(compare, client, fp, dict(gen), cache, ims, man, nxt)] = nxt
    if aborted:
        raise SystemExit(f"stopped after {abort_after} consecutive inference errors (is the server still up?); a re-run resumes")


def cmd_status(a, c) -> int:
    d = tag_dir(a, c)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    rows = list(read_jsonl(d / "compare.jsonl")) if (d / "compare.jsonl").exists() else []
    ok = {r["job"] for r in rows if r["status"] == "success"}
    st = {"created_at": utc_now()}
    if (d / "run_meta.json").exists():
        st["backend"] = read_json(d / "run_meta.json").get("backend", "local")
    for stage in ("A", "B"):
        for view in ("V01", "V02"):
            for mode in ("C01", "C02", "C03"):
                js = PR.jobs(man, c, stage, [view], [mode])
                n = sum(job_id(j) in ok for j in js)
                if n:
                    st[f"{stage}/{view}/{mode}"] = {"jobs": len(js), "done": n, "complete": n == len(js)}
    cj = PR.jobs(man, c, "A", ["V01"], [], controls=True)
    st["A/controls"] = {"jobs": len(cj), "done": sum(job_id(j) in ok for j in cj)}
    st["parse_failures"] = sum(1 for r in rows if r["status"] == "success" and not r["parsed"].get("ok"))
    st["truncated"] = sum(1 for r in rows if r.get("finish_reason") == "length")
    st["inference_errors"] = sum(1 for r in rows if r["status"] != "success")
    new = [r for r in rows if not r["cache_hit"] and r.get("latency_ms")]
    st["new_calls"] = len(new)
    st["mean_latency_s"] = round(sum(r["latency_ms"] for r in new) / max(1, len(new)) / 1000, 2) if new else None
    write_json(d / "status.json", st)
    print(json.dumps(st, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage_cmd", choices=["preflight", "smoke", "run", "status"])
    ap.add_argument("--server-config")
    ap.add_argument("--dataset-root")
    ap.add_argument("--kb-root", help="root of data/images/... (default: configs/phase13.yaml references.kb_root)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--stage", default="A", choices=["A", "B", "C"])
    ap.add_argument("--views", default="V01")
    ap.add_argument("--modes", default="C01,C02,C03")
    ap.add_argument("--controls", action="store_true", help="add the frozen stage A controls (200 calls)")
    ap.add_argument("--allow-stage-c", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0, help="concurrent calls (sglang default: configs/phase13_sglang.yaml; local: 1 only)")
    ap.add_argument("--mock")
    a = ap.parse_args()
    c = cfg()
    return {"preflight": cmd_preflight, "smoke": cmd_smoke, "run": cmd_run, "status": cmd_status}[a.stage_cmd](a, c)


if __name__ == "__main__":
    raise SystemExit(main())

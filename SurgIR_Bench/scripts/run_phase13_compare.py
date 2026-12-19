#!/usr/bin/env python3
"""Phase 13 (CCEM) server side: one Qwen3.5-9B comparison per (view, mode, query, candidate[, control]).

  python scripts/run_phase13_compare.py preflight --server-config <yaml> [--tag main] [--stage A] [--views V01]
  python scripts/run_phase13_compare.py smoke     --server-config <yaml> [--tag main]      # 1-image (C01), 2-image (C02, C03), 3-image (C03 V02)
  python scripts/run_phase13_compare.py run       --server-config <yaml> [--tag main] --stage A|B [--views V01] [--modes C01,C02,C03] [--controls] [--limit N]
  python scripts/run_phase13_compare.py status    [--tag main]
  (offline test: --mock <responses.json> instead of --server-config)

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
import sys
import time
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
    if mc.get("backend") != "local":
        raise SystemExit("Phase 13 compares with the local Qwen3.5-9B backend only")
    cl = make_client(mc, g)
    return cl, cl.fingerprint()


def dataset_root(a) -> Path:
    if a.dataset_root:
        return resolve_path(a.dataset_root)
    if a.server_config:
        return Path(load_yaml(Path(a.server_config))["dataset"]["root"])
    return resolve_path("FGVC12_CVPR2025_Datasets")


def kb_root(a, c) -> Path:
    return resolve_path(a.kb_root) if a.kb_root else resolve_path(c["references"]["kb_root"])


def cache_dir(a, c) -> Path:
    return resolve_path(c["outputs"]["cache"]) / ("mock" if a.mock else "qwen")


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


def compare(client, fp: dict, gen: dict, cache: Path, ims: Images, man: dict, j: dict) -> dict:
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
    text = P.prompt_text(lay)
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


def cmd_smoke(a, c) -> int:
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    client, fp = make(a, c)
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
    gpu_info(reset=True)
    for label, j in jobs:
        x = compare(client, fp, dict(c["generation"]["compare"]), cache, ims, man, j)
        g = gpu_info(reset=True)
        rows.append({"layout": label, "view": j["view"], "mode": j["mode"], "status": x["status"], "cache_hit": x["cache_hit"], "latency_ms": x["latency_ms"],
                     "input_tokens": x["input_tokens"], "output_tokens": x["output_tokens"], "finish_reason": x["finish_reason"],
                     "model_input_resolution": x["model_input_resolution"], "sent_sizes": x["sent_sizes"], "peak_gpu_allocated_mb": g.get("peak_allocated_mb"),
                     "parse_ok": x["parsed"].get("ok"), "attributes_in_response": sum(cc["present_in_response"] for cc in x["parsed"].get("comparisons", [])),
                     "invalid": x["parsed"].get("invalid", [])[:8], "head": (x["raw_response"] or "")[:300]})
    fails = sum(r["status"] != "success" for r in rows)
    bad = sum(not r["parse_ok"] for r in rows)
    trunc = sum(r["finish_reason"] == "length" for r in rows)
    out = {"schema": "phase13-smoke/v1", "created_at": utc_now(), "decision": "PASS" if fails == 0 and bad == 0 and trunc == 0 else "FAIL",
           "three_image_ok": rows[-1]["status"] == "success" and rows[-1]["parse_ok"],
           "rule": "all four calls succeed, parse, and stop before max_new_tokens", "fingerprint": fp, "gpu": gpu_info(), "git": git_info(), "rows": rows}
    write_json(tag_dir(a, c) / "smoke.json", out)
    for x in rows:
        print(x["layout"], x["view"], x["mode"], x["status"], "parse_ok", x["parse_ok"], "attrs", x["attributes_in_response"], "latency", x["latency_ms"],
              "in/out tokens", x["input_tokens"], x["output_tokens"], x["finish_reason"], "peak MB", x["peak_gpu_allocated_mb"], "resolution", x["model_input_resolution"])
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
    meta_p = d / "run_meta.json"
    if meta_p.exists() and (read_json(meta_p)["fingerprint"] != fp or read_json(meta_p)["config_sha256"] != sha256_file(resolve_path(CONFIG))):
        raise SystemExit(f"{meta_p} was written with another model fingerprint or config: use another --tag")
    jobs = stage_jobs(man, c, a)
    client.load()
    write_json(meta_p, {"schema": "phase13-run/v1", "created_at": utc_now(), "fingerprint": fp, "config_sha256": sha256_file(resolve_path(CONFIG)),
                        "manifest_sha256": sha256_file(resolve_path(c["outputs"]["manifest"])), "prompt_version": P.PROMPT_VERSION, "parser_version": P.PARSER_VERSION,
                        "generation": c["generation"]["compare"], "stage": a.stage, "views": a.views, "modes": a.modes, "controls": a.controls,
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "git": git_info(), "mock": bool(a.mock)})
    ims = Images(man, dataset_root(a), kb_root(a, c), c["controls"])
    cache = cache_dir(a, c)
    out_p = d / "compare.jsonl"
    done = {r["job"] for r in read_jsonl(out_p) if r["status"] == "success"} if out_p.exists() else set()
    t0, new = time.time(), 0
    with open(out_p, "a") as fh:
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
    return cmd_status(a, c)


def cmd_status(a, c) -> int:
    d = tag_dir(a, c)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    rows = list(read_jsonl(d / "compare.jsonl")) if (d / "compare.jsonl").exists() else []
    ok = {r["job"] for r in rows if r["status"] == "success"}
    st = {"created_at": utc_now()}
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
    ap.add_argument("--mock")
    a = ap.parse_args()
    c = cfg()
    return {"preflight": cmd_preflight, "smoke": cmd_smoke, "run": cmd_run, "status": cmd_status}[a.stage_cmd](a, c)


if __name__ == "__main__":
    raise SystemExit(main())

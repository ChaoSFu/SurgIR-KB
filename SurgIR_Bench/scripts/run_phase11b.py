#!/usr/bin/env python3
"""Phase 11B runner (GPU server; docs/phase11b_protocol.md, reports/phase11_server_runbook.md). GT-free: it reads the
inference manifest (no answer field), the committed KB v1.2 and the images; it never reads a label.

  python scripts/run_phase11b.py preflight --server-config configs/e4new_qwen35_9b_local.server.yaml
  python scripts/run_phase11b.py smoke     --server-config ...            # a few real Qwen calls: 1 / 2 / 3 images, JSON output
  python scripts/run_phase11b.py run       --server-config ... [--methods B01,B03] [--tag main]
  python scripts/run_phase11b.py status    [--tag main]

Every call is cached in retrieval/phase11b/cache under (sent-image ids, prompt sha256, model fingerprint, generation); a
rerun of the same command resumes (finished calls are cache hits); failed calls (inference errors) are not cached and are
called again on the next run. Outputs: results/phase11b/<tag>/<method>.jsonl, run_meta.json, progress in stdout.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "src"))

from surgir_bench.common import (git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now,  # noqa: E402
                                 write_json, write_jsonl)
from surgir_bench.kave import engine as EN  # noqa: E402
from surgir_bench.kave import inputs as IN  # noqa: E402
from surgir_bench.kave import knowledge as K  # noqa: E402
from surgir_bench.kave import parse as PA  # noqa: E402
from surgir_bench.kave import prompts as PR  # noqa: E402
from surgir_bench.models.factory import make_client  # noqa: E402

CONFIG = "configs/phase11b.yaml"


def cfg() -> dict:
    return load_yaml(resolve_path(CONFIG))


def dataset_root(a, c) -> Path:
    if a.dataset_root:
        return Path(a.dataset_root)
    if a.server_config:
        sc = Path(a.server_config).resolve()
        r = Path(load_yaml(sc)["dataset"]["root"])
        return r if r.is_absolute() else sc.parent.parent / r
    return resolve_path("FGVC12_CVPR2025_Datasets")


def load_inputs(a, c) -> tuple[dict, dict, dict]:
    man = read_json(Path(a.manifest) if a.manifest else resolve_path(c["outputs"]["manifest"]))
    cards = {x["pair_id"]: x for x in read_jsonl(resolve_path(c["knowledge"]["kb_public"]))}
    ver = read_json(resolve_path(c["knowledge"]["version"]))
    return man, cards, ver


def make(a, c):
    gen = c["generation"]
    if a.mock:
        rs = read_json(Path(a.mock))
        mc = {"backend": "mock", "name": "mock-kave", "responses": [rs.get("default", rs["choice"])],
              "prompt_rules": [{"contains": "Decide which candidate", "responses": rs["choice"] if isinstance(rs["choice"], list) else [rs["choice"]]},
                               {"contains": "Describe only what is visible", "responses": rs["observe"] if isinstance(rs["observe"], list) else [rs["observe"]]}],
              "mode": rs.get("mode", "constant")}
        cl = make_client(mc, dict(gen["choice"]))
        return cl, cl.fingerprint(), cl.describe()
    if not a.server_config:
        raise SystemExit("--server-config is required (or --mock for an offline test)")
    sc = load_yaml(Path(a.server_config))
    mc = {**sc["model"], **c["model"]["frozen"]}
    if mc.get("backend") != "local":
        raise SystemExit("Phase 11B uses the local Qwen3.5-9B backend only")
    cl = make_client(mc, dict(gen["choice"]))
    fp = cl.fingerprint()
    return cl, fp, None


def gpu_info() -> dict:
    try:
        import torch
        if not torch.cuda.is_available():
            return {"cuda": False}
        out = {"cuda": True, "torch": torch.__version__, "cuda_build": torch.version.cuda, "devices": []}
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            out["devices"].append({"index": i, "name": p.name, "total_gb": round(total / 2 ** 30, 1), "free_gb": round(free / 2 ** 30, 1)})
        out["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        return out
    except Exception as e:  # noqa: BLE001
        return {"cuda": False, "error": f"{type(e).__name__}: {e}"}


def results_dir(a, c) -> Path:
    return resolve_path(c["outputs"]["results_root"]) / a.tag


# ---------------------------------------------------------------------------------------------------------------------------
def cmd_preflight(a, c) -> int:
    man, cards, ver = load_inputs(a, c)
    root = dataset_root(a, c)
    checks, problems = {}, []

    def chk(name, ok, detail=""):
        checks[name] = bool(ok)
        if not ok:
            problems.append(f"{name} {detail}".strip())

    chk("manifest has no answer field", man.get("contains_answer") is False and not any({"answer", "gt_eval_type"} & set(i) for i in man["items"]))
    chk("KB v1.2 hash = manifest", K.knowledge_version_hash(list(cards.values())) == man["knowledge_version_hash"] == ver["knowledge_version_hash"],
        man["knowledge_version_hash"][:12])
    chk("config sha256 = manifest", sha256_file(resolve_path(CONFIG)) == man["config_sha256"])
    chk("prompt / parser version = manifest", man["prompt_version"] == PR.PROMPT_VERSION and man["parser_version"] == PA.PARSER_VERSION)
    chk("dataset root exists", root.exists(), str(root))
    n = len(man["items"])
    exp = sum(c["items"]["expected_items"].values())
    chk(f"items = {exp}", n == exp, str(n))
    store = IN.InputStore(man, root, c["inputs"]["crop"])
    bad = []
    for it in man["items"]:
        try:
            for v in ("top", "side", "crop"):
                if v == "side" and not it["side"].get("ok"):
                    bad.append(f"{it['id']}: SideView pairing not ok")
                    continue
                store.get(it["id"], v)
        except SystemExit as e:
            bad.append(str(e))
    chk("images, SideView pairs and native crops reproduce", not bad, "; ".join(bad[:5]))
    chk("baseline order present", all(len(it["baseline"]["order"]) == 2 for it in man["items"]))
    rr = resolve_path(c["outputs"]["results_root"])
    rr.mkdir(parents=True, exist_ok=True)
    free_gb = round(shutil.disk_usage(rr).free / 2 ** 30, 1)
    chk("free disk >= 5 GB at results root", free_gb >= 5, f"{free_gb} GB")
    model = {}
    if a.server_config:
        sc = load_yaml(Path(a.server_config))
        mp = Path(str(sc["model"].get("model_path")))
        chk("model_path exists", mp.exists(), str(mp))
        if mp.exists():
            from surgir_bench.models.local_qwen import inspect_checkpoint, runtime_versions
            ck = inspect_checkpoint(mp)
            model = {"config_sha256": ck.get("config_sha256"), "weights_index_sha256": ck.get("weights_index_sha256"),
                     "runtime_versions": runtime_versions()}
    g = gpu_info()
    if a.server_config:
        chk("CUDA available", g.get("cuda"), g.get("error", ""))
    out = {"schema": "phase11b-preflight/v1", "created_at": utc_now(), "ok": not problems, "checks": checks, "problems": problems,
           "dataset_root": str(root), "n_items": n, "model": model, "gpu": g, "free_disk_gb": free_gb,
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "git": git_info()}
    d = results_dir(a, c)
    write_json(d / "preflight.json", out)
    for k, v in checks.items():
        print(f"[{'OK ' if v else 'FAIL'}] {k}")
    for p in problems:
        print("  -", p)
    print(f"model: {model}  gpu: {g}")
    print(f"-> {d / 'preflight.json'}: {'PASS' if not problems else 'FAIL'}")
    return 0 if not problems else 2


def engine(a, c, client, fp):
    man, cards, ver = load_inputs(a, c)
    store = IN.InputStore(man, dataset_root(a, c), c["inputs"]["crop"])
    cache = Path(a.cache) if a.cache else resolve_path(c["outputs"]["cache"])
    return EN.Engine(client, fp, cache, c["generation"], store, man, cards, c["acquisition"]), man, ver


def cmd_smoke(a, c) -> int:
    client, fp, _ = make(a, c)
    client.load()
    eng, man, ver = engine(a, c, client, fp)
    ids = a.items.split(",") if a.items else [next(i["id"] for i in man["items"] if i["pair"] == p) for p in c["items"]["pairs"]]
    rows = []
    t0 = time.time()
    for iid in ids:
        for name, fn in (("B01 1 image", lambda: eng.choice("SMOKE", iid, ["top"], "AB", "none")),
                         ("B05 2 images top+crop + knowledge", lambda: eng.choice("SMOKE", iid, ["top", "crop"], "AB", "contrastive")),
                         ("B06 2 images top+side", lambda: eng.choice("SMOKE", iid, ["top", "side"], "AB", "none")),
                         ("R08 3 images", lambda: eng.choice("SMOKE", iid, ["top", "crop", "side"], "AB", "none")),
                         ("AO1 observation JSON", lambda: eng.observe("SMOKE", iid, ["top"]))):
            r = name and fn()
            call = r["calls"][0]
            ok_parse = (r.get("parsed") or {}).get("status", "").startswith("ok") if "parsed" in r else r["observation"]["status"] == "ok"
            rows.append({"item": iid, "check": name, "status": r["status"], "parse_ok": ok_parse, "latency_ms": call.get("latency_ms"),
                         "cache_hit": call.get("cache_hit"), "n_images": len(r["views"]), "model_input_resolution": call.get("model_input_resolution"),
                         "finish_reason": call.get("finish_reason"), "output_tokens": call.get("output_tokens"),
                         "response_head": (r.get("raw_response") or "")[:200]})
            print(f"{iid} {name:36s} status={r['status']} parse_ok={ok_parse} latency={call.get('latency_ms')} hit={call.get('cache_hit')}")
    passed = all(r["status"] == "success" for r in rows) and sum(r["parse_ok"] for r in rows) >= len(rows) - 1
    out = {"schema": "phase11b-smoke/v1", "created_at": utc_now(), "decision": "PASS" if passed else "FAIL",
           "rule": "every call succeeds and at most one response fails to parse", "rows": rows, "fingerprint": fp,
           "gpu": gpu_info(), "elapsed_s": round(time.time() - t0, 1), "knowledge_version_hash": ver["knowledge_version_hash"],
           "new_calls": eng.n_calls, "cache_hits": eng.n_hits, "git": git_info()}
    d = results_dir(a, c)
    write_json(d / "smoke.json", out)
    print(f"smoke: {out['decision']} ({eng.n_calls} new calls, {eng.n_hits} cache hits, {out['elapsed_s']} s, "
          f"GPU peak {out['gpu'].get('peak_allocated_mb')} MB) -> {d / 'smoke.json'}")
    return 0 if passed else 2


def expected_rows(c: dict, method: str, n: int) -> int:
    k = c["methods"][method]["kind"]
    return n * len(c["orders"]) if k in ("choice", "replay") else n


def cmd_run(a, c) -> int:
    methods = c["run_order"] if a.methods in (None, "all") else [m.strip() for m in a.methods.split(",")]
    for m in methods:
        if m not in c["methods"]:
            raise SystemExit(f"unknown method {m} (known: {', '.join(c['methods'])})")
    d = results_dir(a, c)
    if not a.mock and not a.skip_smoke_check:
        sm = d / "smoke.json"
        if not sm.exists() or read_json(sm).get("decision") != "PASS":
            raise SystemExit(f"no passing smoke.json in {d}: run the smoke stage first (same --tag)")
    client, fp, _ = make(a, c)
    meta_p = d / "run_meta.json"
    if meta_p.exists():
        old = read_json(meta_p)
        if old.get("fingerprint") != fp or old.get("config_sha256") != sha256_file(resolve_path(CONFIG)):
            raise SystemExit(f"{meta_p} was written with another model fingerprint or config: use another --tag")
    client.load()
    eng, man, ver = engine(a, c, client, fp)
    ids = [i["id"] for i in man["items"]] if not a.items else a.items.split(",")
    meta = {"schema": "phase11b-run/v1", "tag": d.name, "created_at": utc_now(), "fingerprint": fp, "config_sha256": sha256_file(resolve_path(CONFIG)),
            "manifest_sha256": sha256_file(Path(a.manifest) if a.manifest else resolve_path(c["outputs"]["manifest"])),
            "knowledge_version_hash": ver["knowledge_version_hash"], "prompt_version": PR.PROMPT_VERSION, "parser_version": PA.PARSER_VERSION,
            "crop_source": c["inputs"]["crop"]["source"], "acquisition_mode": a.mode or c["methods"]["B08"]["mode"], "generation": c["generation"], "git": git_info(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "mock": bool(a.mock)}
    write_json(meta_p, {**(read_json(meta_p) if meta_p.exists() else {}), **meta})
    for m in methods:
        spec = c["methods"][m]
        rows, t0, calls0 = [], time.time(), eng.n_calls
        total = expected_rows(c, m, len(ids))
        b08 = {}
        if spec["kind"] == "replay":
            src = d / f"{spec['of']}.jsonl"
            if not src.exists():
                raise SystemExit(f"{m} needs {src}: run {spec['of']} first")
            b08 = {r["item"]: r for r in read_jsonl(src)}
        for iid in ids:
            if spec["kind"] == "choice":
                for o in c["orders"]:
                    rows.append(eng.choice(m, iid, spec["images"], o, spec["knowledge"]))
            elif spec["kind"] == "observe":
                rows.append(eng.observe(m, iid, spec["images"]))
            elif spec["kind"] == "kave":
                rows.append(eng.kave(m, iid, a.mode or spec["mode"]))
            elif spec["kind"] == "replay":
                if iid not in b08:
                    raise SystemExit(f"{m}: {iid} missing in {spec['of']}.jsonl")
                for o in c["orders"]:
                    rows.append(eng.replay(m, iid, b08[iid], o))
            done = len(rows)
            el = time.time() - t0
            new = eng.n_calls - calls0
            eta = (el / max(1, new)) * max(0, total - done) if new else 0
            print(f"[{m}] {done}/{total} rows, new calls {new}, cache hits {eng.n_hits}, elapsed {el / 60:.1f} min, eta ~{eta / 60:.1f} min", flush=True)
        write_jsonl(d / f"{m}.jsonl", rows)
        err = sum(r.get("status") != "success" for r in rows)
        print(f"[{m}] done: {len(rows)} rows, {err} with inference errors -> {d / (m + '.jsonl')}", flush=True)
    st = status_summary(c, d, len(ids))
    write_json(d / "status.json", st)
    print(f"status: {st['complete']} / {st['n_methods']} methods complete -> {d / 'status.json'}")
    return 0


def status_summary(c: dict, d: Path, n: int) -> dict:
    out = {"created_at": utc_now(), "methods": {}, "n_methods": len(c["run_order"])}
    for m in c["run_order"]:
        p = d / f"{m}.jsonl"
        exp = expected_rows(c, m, n)
        if not p.exists():
            out["methods"][m] = {"rows": 0, "expected": exp, "complete": False}
            continue
        rows = read_jsonl(p)
        err = sum(r.get("status") != "success" for r in rows)
        pe = sum(1 for r in rows if (r.get("parsed") or {}).get("status") not in (None, "ok", "ok_bare_letter") or
                 (r.get("observation") or {}).get("status") not in (None, "ok"))
        out["methods"][m] = {"rows": len(rows), "expected": exp, "inference_errors": err, "parse_failures": pe,
                             "complete": len(rows) == exp and err == 0}
    out["complete"] = sum(v["complete"] for v in out["methods"].values())
    return out


def cmd_status(a, c) -> int:
    man = read_json(Path(a.manifest) if a.manifest else resolve_path(c["outputs"]["manifest"]))
    d = results_dir(a, c)
    st = status_summary(c, d, len(man["items"]))
    for m, v in st["methods"].items():
        print(f"{m:4s} rows {v['rows']:3d}/{v['expected']:3d}  errors {v.get('inference_errors', '-')}  parse failures {v.get('parse_failures', '-')}  "
              f"{'complete' if v['complete'] else 'INCOMPLETE'}")
    cache = Path(a.cache) if a.cache else resolve_path(c["outputs"]["cache"])
    nc = sum(1 for _ in cache.glob("*/*.json")) if cache.exists() else 0
    print(f"{st['complete']} / {st['n_methods']} methods complete; {nc} cached calls in {cache}")
    return 0 if st["complete"] == st["n_methods"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["preflight", "smoke", "run", "status"])
    ap.add_argument("--server-config", help="server yaml with model.model_path and dataset.root (git-ignored *.server.yaml)")
    ap.add_argument("--dataset-root", help="default: dataset.root of --server-config")
    ap.add_argument("--manifest", help="default: outputs.manifest of configs/phase11b.yaml")
    ap.add_argument("--tag", default="main", help="results/phase11b/<tag>")
    ap.add_argument("--methods", help="comma list (default: all, in run_order)")
    ap.add_argument("--items", help="comma list of item ids (default: all 28)")
    ap.add_argument("--mode", default=None, help="B08 acquisition mode: ufg_dual_view | ufg_single_view | hospi")
    ap.add_argument("--cache", help="call cache (default retrieval/phase11b/cache)")
    ap.add_argument("--mock", help="offline test only: JSON {choice: ..., observe: ...} returned by the mock backend")
    ap.add_argument("--skip-smoke-check", action="store_true", help="allow run without smoke.json (tests only)")
    a = ap.parse_args()
    c = cfg()
    return {"preflight": cmd_preflight, "smoke": cmd_smoke, "run": cmd_run, "status": cmd_status}[a.stage](a, c)


if __name__ == "__main__":
    sys.exit(main())

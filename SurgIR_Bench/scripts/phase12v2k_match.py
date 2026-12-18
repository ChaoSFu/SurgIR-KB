#!/usr/bin/env python3
"""Phase 12 (V2K) second stage on the Mac: merge the cached descriptions per input mode, match them to the candidate knowledge
and re-rank the frozen top 10. No model call except the local text encoders; GT is never read here.

  python scripts/phase12v2k_match.py --results results/phase12v2k/main [--encoders bge,siglip2] [--modes V01,V02,V03] [--mock-encoder]
  -> <results>/match/<encoder>/<mode>/<method>.jsonl (full evaluation-type rankings), traces.jsonl, match_manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json, write_jsonl  # noqa: E402
from surgir_bench.v2k import describe as D  # noqa: E402
from surgir_bench.v2k import knowledge_index as KI  # noqa: E402
from surgir_bench.v2k import match as MT  # noqa: E402
from surgir_bench.v2k import pipeline as PL  # noqa: E402
from surgir_bench.v2k import rerank as RR  # noqa: E402

CONFIG = "configs/phase12v2k.yaml"
METHODS = ("M00", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "M09", "K00", "K01", "K02")


def encoder(kind: str, c: dict, cache_dir: Path, mock: bool) -> MT.TextEncoder:
    if mock:
        return MT.TextEncoder("mock", {}, None)
    if kind == "bge":
        from huggingface_hub import snapshot_download
        e = c["text_encoders"]["bge"]
        p = snapshot_download(e["model_id"], revision=e["revision"], local_files_only=True)
        return MT.TextEncoder("bge", {"model_id": e["model_id"], "revision": e["revision"], "model_path": p}, cache_dir)
    if kind == "siglip2":
        from surgir_bench.retrieval import frozen_r14 as F
        sig, _, _ = F.siglip2_config(c["text_encoders"]["siglip2"]["settings"])
        return MT.TextEncoder("siglip2", sig, cache_dir)
    raise SystemExit(f"unknown encoder {kind}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--encoders", default="bge,siglip2")
    ap.add_argument("--modes", default="V01,V02,V03")
    ap.add_argument("--mock-encoder", action="store_true", help="hashing encoder (offline tests only)")
    a = ap.parse_args()
    c = load_yaml(resolve_path(CONFIG))
    d = resolve_path(a.results)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    C = read_json(resolve_path(c["outputs"]["candidates"]))
    idx = read_json(resolve_path(c["outputs"]["index_local"]))
    rows = [r for r in read_jsonl(d / "descriptions.jsonl") if r["status"] == "success"]
    calls = {}
    for r in rows:
        calls[(r["call"], r["image_key"])] = r["parsed"]
    kn = {e: KI.eval_knowledge(idx, e, m) for e, m in C["members"].items()}
    out = {"schema": "phase12v2k-match/v1", "created_at": utc_now(), "git": git_info(), "config_sha256": sha256_file(resolve_path(CONFIG)),
           "index_sha256": idx["index_sha256"], "descriptions_sha256": sha256_file(d / "descriptions.jsonl"), "runs": {}}
    for ek in a.encoders.split(","):
        enc = encoder(ek, c, resolve_path(c["outputs"]["cache"]) / "text", a.mock_encoder)
        for mode in a.modes.split(","):
            spec = c["input_modes"][mode]
            ranks = {m: [] for m in METHODS}
            traces, missing = [], 0
            for s, rec in sorted(man["records"].items()):
                cand = C["records"].get(s, {}).get(spec["setting"])
                top = calls.get(("top", rec["top"]))
                if not cand or top is None:
                    missing += 1
                    continue
                cl = {"top": top}
                if "crop" in spec["calls"]:
                    cl["crop"] = calls.get(("crop", rec["top"]))
                if "side" in spec["calls"] and rec.get("side"):
                    cl["side"] = calls.get(("side", "side:" + rec["side"]))
                merged = D.merge(mode, cl)
                res = PL.record(cand["top_k"], {e: kn[e] for e in cand["top_k"]}, merged, enc, c["matching"])
                for m in METHODS:
                    ranks[m].append({"sample_id": s, "ranking": RR.full(res["orders"][m], cand["full"], len(cand["top_k"]))})
                traces.append({"sample_id": s, "stages": rec["stages"], "mode": mode, "candidates": cand["top_k"],
                               "close_up_available": {k: v is not None for k, v in cl.items()}, "orders": res["orders"], **res["trace"]})
            od = d / "match" / ek / mode
            for m, rr in ranks.items():
                write_jsonl(od / f"{m}.jsonl", rr)
            write_jsonl(od / "traces.jsonl", traces)
            out["runs"][f"{ek}/{mode}"] = {"records": len(traces), "missing": missing, "encoder": enc.identity(),
                                           "rankings_sha256": {m: sha256_file(od / f"{m}.jsonl") for m in METHODS}}
            print(ek, mode, len(traces), "records", missing, "missing")
        enc.save()
    write_json(d / "match" / "match_manifest.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

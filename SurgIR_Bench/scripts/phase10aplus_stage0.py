#!/usr/bin/env python3
"""Phase 10A+ Stage 0 audit (docs/phase10aplus_protocol.md section 4). Never reads GT; no model is loaded.

  python scripts/phase10aplus_stage0.py            # fingerprints, frozen reproduction, Phase 10A / Phase 8 consistency
  python scripts/phase10aplus_stage0.py --final    # + cache integrity: Phase 10A / Phase 8 caches byte-identical to the
                                                   #   snapshot taken before any Phase 10A+ work

Ranking reproduction of the Phase 10A arms from the cached pair scores (L03-L05, L08-U / F, RR-R14-*) is checked by
`phase10aplus_engine.py rank` (it refuses to write anything if one differs); the metric reproduction by the evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.retrieval import diag, views  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402

CONFIG = "configs/phase10aplus.yaml"
FROZEN = "retrieval/diag_dev_v2"


def file_hashes(root: Path) -> dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 22), b""):
                    h.update(b)
            out["./" + str(p.relative_to(root))] = h.hexdigest()
    return out


def snapshot(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        h, name = line.split(None, 1)
        out[name.strip()] = h
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(CONFIG))
    out = resolve_path(cfg["out_dir"]) / "audit"
    out.mkdir(parents=True, exist_ok=True)
    kb = resolve_path(a.kb_root)
    if str(kb / "src") not in sys.path:
        sys.path.insert(0, str(kb / "src"))
    from surgir_kb.kb_v2.registry import kb_v1_hash
    sl_path = resolve_path(cfg["sample_list"])
    ids, sl = IN.dev_ids(sl_path)
    bench = resolve_path(a.benchmark_root)
    qsha = read_json(bench / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
    p10, p8 = resolve_path(cfg["phase10a_dir"]), resolve_path(cfg["phase8_dir"])
    a10 = read_json(p10 / "audit" / "audit.json")
    res = {"stage": "phase10aplus_stage0", "created_at": utc_now(), "ground_truth_read": False, "vlm_calls": 0, "llm_calls": 0,
           "git": {k: v for k, v in git_info().items() if k != "dirty_files"}}
    h0 = kb_v1_hash(kb / "data")
    assets = F.load_assets(kb, own_cache=None)
    rf = resolve_path(FROZEN) / "_cache" / "stage3"
    rkey, tkey = assets["identity"]["reference_features"]["key"], assets["identity"]["type_text_features"]["key"]
    fp = {"kb_v1": h0, "fineg_kb_v1": assets["identity"]["fineg_kb"],
          "r12b_reference_cache": {"key": rkey, "npz_sha256": sha256_file(rf / f"siglip2_refs_{rkey}.npz")},
          "r13_text_cache": {"key": tkey, "npz_sha256": sha256_file(rf / f"siglip2_texts_{tkey}.npz")},
          "dev_v2_list": {"sha256": sha256_file(sl_path), "n": len(ids), "name": sl["name"]}}
    f10 = a10["fingerprints"]
    checks = {"kb_v1_equals_phase10a": h0["sha256"] == f10["kb_v1"]["sha256"],
              "fineg_kb_v1_equals_phase10a": fp["fineg_kb_v1"]["content_hash"] == f10["fineg_kb_v1"]["content_hash"],
              "r12b_cache_equals_phase10a": fp["r12b_reference_cache"]["npz_sha256"] == f10["r12b_reference_cache"]["npz_sha256"],
              "r13_cache_equals_phase10a": fp["r13_text_cache"]["npz_sha256"] == f10["r13_text_cache"]["npz_sha256"],
              "dev_list_equals_phase10a": fp["dev_v2_list"]["sha256"] == f10["dev_v2_list"]["sha256"] and len(ids) == 124,
              "phase10a_audit_passed": all(a10["checks"].values())}
    # frozen R12b / R13 / R14 from the frozen caches
    cache = F.FeatureCache(None, [rf])
    sig = assets["siglip2_cfg"]
    Q = [cache.get(f"siglip2_q_{v}", {"encoder": "siglip2", "cfg": sig, "ids": ids, "q": qsha, "view": v})[0] for v in IN.VIEWS]
    protos = [views.UFG_VIEW_PROTOCOL[v] for v in IN.VIEWS]
    r12 = diag.rankings(views.r12b_scores(Q, protos, assets["R"], assets["angles"], assets["ref_types"], assets["types"]), assets["types"], ids)
    r13 = diag.rankings(views.r13_scores(Q, assets["T0"]), assets["types"], ids)
    r14 = views.r14_rows(r12, r13, assets["types"])
    frozen = {m: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(FROZEN) / m / "rankings.jsonl")} for m in ("R12b", "R13", "R14")}
    for m, rows in (("R12b", r12), ("R13", r13), ("R14", r14)):
        checks[f"{m}_reproduced_124"] = len(rows) == 124 and all(r["ranking"] == frozen[m][r["sample_id"]] for r in rows)
    # Phase 8 rankings vs their manifest; Phase 10A copies of the baselines vs Phase 8 / frozen
    p8m = read_json(p8 / "manifest.json")
    fp["phase8_rankings"] = {m: sha256_file(p8 / "rankings" / f"{m}.jsonl") for m in ("R12b", "R13", "R14", "K00", "F-T02", "F-A07")}
    checks["phase8_rankings_match_manifest"] = all(fp["phase8_rankings"][m] == p8m["rankings"][m] for m in fp["phase8_rankings"])
    p8r = {m: {r["sample_id"]: r["ranking"] for r in read_jsonl(p8 / "rankings" / f"{m}.jsonl")} for m in ("R14", "R13", "K00", "F-T02", "F-A07")}
    p10r = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(p10 / "rankings" / f"{n}.jsonl")} for n in ("L00", "L01", "L02", "R13", "K00", "R12b")}
    for n, (src, m) in {"L00": (p8r, "R14"), "L01": (p8r, "F-T02"), "L02": (p8r, "F-A07"), "R13": (p8r, "R13"), "K00": (p8r, "K00"),
                        "R12b": (frozen, "R12b")}.items():
        checks[f"phase10a_{n}_equals_{m}"] = all(p10r[n][s] == src[m][s] for s in ids)
    m10 = read_json(p10 / "rank_manifest.json")
    checks["phase10a_rank_checks_passed"] = all(m10["checks"].values()) and m10["kb_v1_hash"]["unchanged"]
    checks["phase10a_ranking_files_match_manifest"] = all(sha256_file(p10 / "rankings" / f"{n.replace('@', '__').replace('#', '_only_')}.jsonl") == h
                                                          for n, h in m10["rankings"].items())
    pm = read_json(p10 / "native" / "manifest.json")
    checks["phase10a_pairs_match_manifest"] = sha256_file(p10 / "native" / "pairs.npz") == pm["pairs_sha256"]
    fp["phase10a"] = {"pairs_sha256": pm["pairs_sha256"], "query_key": pm["query_key"], "type_scores_sha256": sha256_file(p10 / "type_scores.npz"),
                      "rank_manifest_sha256": sha256_file(p10 / "rank_manifest.json")}
    if a.final:
        for name, root in (("phase10a", p10), ("phase8", p8)):
            before = snapshot(out / f"{name}_cache_sha256_before.txt")
            now = file_hashes(root)
            checks[f"{name}_cache_unchanged"] = before == now
            res[f"{name}_cache_files"] = {"before": len(before), "now": len(now),
                                          "changed": sorted(k for k in set(before) | set(now) if before.get(k) != now.get(k))[:20]}
    h1 = kb_v1_hash(kb / "data")
    checks["kb_v1_unchanged"] = h0 == h1
    res.update(fingerprints=fp, checks=checks, kb_v1_hash={"before": h0, "after": h1})
    write_json(out / ("stage0_final.json" if a.final else "stage0.json"), res)
    print({k: v for k, v in checks.items() if not v} or "all Stage 0 checks pass", len(checks), "checks")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

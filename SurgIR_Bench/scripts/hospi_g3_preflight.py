#!/usr/bin/env python3
"""HOSPI G3 benchmark preflight (docs/hospi_g3_benchmark_protocol.md section 12, step 2). No model is run on a G3 test image.

Checks: frozen hashes (KB v1, FineG KB v1, original G3 rules version, Rules Clean, LLM Clean), reference identity /
licence / source audit of the 57 representatives, exact + near-duplicate leakage of the representatives against the
5,531 frozen G3 test images (sha256 and pHash Hamming <= 4, the HOSPI audit function), R13 text manifest per version,
candidate vocabulary manifest (125 names / 112 indexed types, name collisions), loader compatibility of the three
extensions with the frozen R14 assets, and the frozen test-set summary.
Writes reports/g3_final_kb_manifest.json and reports/hospi_g3_preflight_audit.md (repository root); exits non-zero on any
failed check (protocol stop condition).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH / "src"))
sys.path.insert(0, str(ROOT / "src"))

from surgir_bench.common import ENV_OVERRIDES, read_json, read_jsonl, resolve_path, sha256_file, utc_now  # noqa: E402

EXPECT = {"kb_v1": "7ffc2306", "fineg_kb_v1": "51316b15", "kb_v1_extended_g3": "29bc3a32", "g3_rules_clean_v1": "4ef103e2",
          "g3_llm_clean_v1": "e0fb066e", "amendment_order": "7afedd28"}
EXTS = {"kb_v1_extended_g3": "knowledge/kb_v1_extended_g3", "g3_rules_clean_v1": "knowledge/g3_rules_clean_v1",
        "g3_llm_clean_v1": "knowledge/g3_llm_clean_v1"}
MAX_HAMMING = 4


def test_set() -> tuple[list[dict], dict]:
    pool = read_jsonl(BENCH / "data" / "manifests" / "hospi_g3_pool.jsonl")
    am = read_json(BENCH / "configs" / "hospi_external" / "amendment_g3_single_instrument.json")
    drop = {x["sample_id"] for x in am["excluded"]}
    return [r for r in pool if r["sample_id"] not in drop], am


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    from surgir_bench.dataset import hospi
    from surgir_bench.retrieval import frozen_r14 as F
    from surgir_bench.retrieval.kb_extension import load_extension, merge
    from surgir_kb.kb_v2.registry import kb_v1_hash
    checks, fails = {}, []

    def check(name, ok, detail):
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            fails.append(name)

    kb = kb_v1_hash()
    check("kb_v1_hash", kb["sha256"].startswith(EXPECT["kb_v1"]), kb)
    A = F.load_assets(resolve_path(a.kb_root))
    fh = A["identity"]["fineg_kb"]["content_hash"]
    check("fineg_kb_v1_hash", fh.startswith(EXPECT["fineg_kb_v1"]) and len(A["types"]) == 94 and A["R"].shape[0] == 373 * len(A["angles"]),
          {"content_hash": fh, "types": len(A["types"]), "refs": A["identity"]["fineg_kb"]["n_refs"]})
    X = {k: load_extension(resolve_path(p)) for k, p in EXTS.items()}        # verifies every extension file checksum
    for k, x in X.items():
        check(f"{k}_hash", x["manifest"]["content_hash"].startswith(EXPECT[k]), {"content_hash": x["manifest"]["content_hash"],
                                                                                 "status": x["manifest"]["status"]})
    for k in ("g3_rules_clean_v1", "g3_llm_clean_v1"):
        m = X[k]["manifest"]
        check(f"{k}_review_flags", m["status"] == "auto_quality_controlled_ai_assisted_review" and m["review"]["human_verified"] is False
              and m["review"]["expert_verified"] is False and m["review"]["owner_authorized_for_experimental_use"] is True, m["review"])
    same = all(sorted(r["image_id"] for r in x["reps"]) == sorted(r["image_id"] for r in X["kb_v1_extended_g3"]["reps"]) for x in X.values())
    check("shared_references", same, {k: len(x["reps"]) for k, x in X.items()})
    # ---------------------------------------------------------------- reference identity / licence / source
    refs = {r["image_id"]: r for r in read_jsonl(ROOT / "data" / "kb_extension_g3" / "visual" / "reference_records.jsonl")}
    reps = X["g3_llm_clean_v1"]["reps"]
    rr = [refs[r["image_id"]] for r in reps]
    ident = Counter((r["type_match"], r["license_status"], bool(r.get("identity_review")) and not r.get("identity_confirmed")) for r in rr)
    check("reference_identity_licence", all(r["type_match"] == "yes" and r["license_status"] == "allowed_local_research"
                                            and not (r.get("identity_review") and not r.get("identity_confirmed")) for r in rr),
          {"n": len(rr), "type_match_licence_unconfirmed": {str(k): v for k, v in ident.items()},
           "sources": dict(Counter(r["source_id"] for r in rr)), "modality": dict(Counter(r["modality"] for r in reps))})
    bad_types = set(X["g3_llm_clean_v1"]["manifest"]["taxonomy_decisions"]["never_indexed_identity_unclear"]) & {r["type_id"] for r in reps}
    check("identity_unclear_types_not_indexed", not bad_types, sorted(bad_types))
    # ---------------------------------------------------------------- leakage: representatives vs the frozen test set
    test, am = test_set()
    check("test_set_frozen", am["procedure"]["order_sha256"].startswith(EXPECT["amendment_order"]) and len(test) == am["counts"]["kept"] == 5531,
          {"kept": len(test), "excluded": am["counts"]["excluded"]})
    tsha = {r["image_sha256"] for r in test}
    exact = [r["image_id"] for r in rr if r["image_sha256"] in tsha]
    rec = [hospi.image_record(ROOT / r["local_path"]) for r in rr]
    q = hospi.hex_to_u64([x["phash"] for x in rec])
    b = hospi.hex_to_u64([r.get("perceptual_hash") for r in test])
    near = [{"rep": rr[i]["image_id"], "test": test[j]["sample_id"], "hamming": int(d)} for i, j, d in hospi.near_pairs(q, b, MAX_HAMMING)]
    hist = read_json(ROOT / "data" / "kb_extension_g3" / "audit" / "leakage_summary.json")
    check("leakage_exact", not exact, exact)
    rev = read_json(BENCH / "configs" / "hospi_external" / "g3_leakage_review.json")["decisions"]
    dec = {(d["rep"], d["test"]): d["decision"] for d in rev}
    open_or_confirmed = [n for n in near if dec.get((n["rep"], n["test"])) != "not_leakage"]
    check("leakage_phash", not open_or_confirmed, {"candidates": len(near), "reviewed_not_leakage": len(near) - len(open_or_confirmed),
                                                   "unreviewed_or_confirmed": open_or_confirmed[:20]})
    # ---------------------------------------------------------------- R13 texts + vocabularies + loader compatibility
    texts = {}
    for k, x in X.items():
        rows = read_jsonl(resolve_path(EXTS[k]) / "extension" / "siglip2" / "type_texts.jsonl")
        texts[k] = {"sha256": sha256_file(resolve_path(EXTS[k]) / "extension" / "siglip2" / "type_texts.jsonl"), "n_texts": len(rows),
                    "by_kind": dict(Counter(r.get("kind", "?") for r in rows)),
                    "attribute_texts": sorted(r["text"] for r in rows if r.get("kind") == "attribute")}
    if "by_kind" in texts["kb_v1_extended_g3"] and texts["kb_v1_extended_g3"]["by_kind"].get("?"):
        texts["kb_v1_extended_g3"]["attribute_texts"] = "(original build did not record text kinds)"
    cards = {c["instrument_type_id"]: c for c in read_jsonl(resolve_path(a.kb_root) / F.CARDS)}
    base_names = {t: cards[t]["canonical_name"] for t in A["types"]}
    targets = read_jsonl(ROOT / "data" / "manifests" / "g3_target_types.jsonl")
    g3_names = {t["proposed_type_id"]: t["canonical_type_name"] for t in targets}
    low = Counter(n.lower() for n in list(base_names.values()) + list(g3_names.values()))
    coll = sorted(n for n, c in low.items() if c > 1)
    formal = sorted(X["g3_llm_clean_v1"]["manifest"]["formal_types"])
    check("vocabulary", len(base_names) == 94 and len(g3_names) == 31 and not coll and len(formal) == 18,
          {"zero_shot_names": len(base_names) + len(g3_names), "indexed_types": len(base_names) + len(formal), "name_collisions": coll})
    load = {}
    for k, x in X.items():
        M = merge(A, x)
        ok = (len(M["types"]) == 112 and M["R"].shape[0] == (373 + 57) * len(A["angles"]) and M["G"].shape[0] == 430
              and all((M["T0"][M["types"].index(t)] == A["T0"][i]).all() for i, t in enumerate(A["types"])))
        load[k] = {"ok": bool(ok), "type_space": len(M["types"]), "refs": int(M["G"].shape[0])}
    check("loader_compatibility", all(v["ok"] for v in load.values()), load)
    # ---------------------------------------------------------------- outputs
    spec = Counter(r["speciality"] for r in test)
    t2g = {t["hospi_canonical_type_id"]: t["proposed_type_id"] for t in targets}
    cov = [r for r in test if t2g[r["canonical_type_id"]] in set(formal)]
    summary = {"g3_all": {"images": len(test), "types": len({r["canonical_type_id"] for r in test}),
                          "folders": len({r["collection_group_id"] for r in test}), "speciality": dict(spec),
                          "near_duplicate_groups": len({r["near_duplicate_group_id"] for r in test if r["near_duplicate_group_id"]})},
               "g3_covered": {"images": len(cov), "types": len({r["canonical_type_id"] for r in cov}),
                              "folders": len({r["collection_group_id"] for r in cov})},
               "uncovered_images": len(test) - len(cov),
               "per_type": {t2g[h]: n for h, n in sorted(Counter(r["canonical_type_id"] for r in test).items())}}
    man = {"created_at": utc_now(), "protocol": "SurgIR_Bench/docs/hospi_g3_benchmark_protocol.md",
           "versions": {k: {"path": EXTS[k], "content_hash": x["manifest"]["content_hash"], "status": x["manifest"]["status"],
                            "review": x["manifest"].get("review"), "formal_types": len(x["manifest"]["formal_types"]),
                            "representatives": len(x["reps"]), "r13_texts": texts[k]} for k, x in X.items()},
           "base": {"kb_v1_sha256": kb["sha256"], "fineg_kb_v1_content_hash": fh},
           "coverage_status": X["g3_llm_clean_v1"]["manifest"]["coverage_status"], "formal_types": formal,
           "taxonomy_decisions": X["g3_llm_clean_v1"]["manifest"]["taxonomy_decisions"],
           "quality_control": {"rules": X["g3_rules_clean_v1"]["manifest"]["audit"]["changes"],
                               "llm": X["g3_llm_clean_v1"]["manifest"]["audit"].get("llm_increments"),
                               "llm_rejected": X["g3_llm_clean_v1"]["manifest"]["audit"].get("llm_increments_rejected"),
                               "qc_flags": X["g3_llm_clean_v1"]["manifest"]["audit"]["qc_flags"]},
           "vocabulary": {"zero_shot": {"base": len(base_names), "g3": sorted(g3_names.values())}, "indexed_g3": formal},
           "test_set": summary, "leakage_history": {k: v for k, v in hist.items() if k in ("sets", "max_hamming", "n_g3_images")}}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "g3_final_kb_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    lines = ["# HOSPI G3 preflight 审计", "", f"生成于 {utc_now()}；协议 `SurgIR_Bench/docs/hospi_g3_benchmark_protocol.md`。没有任何模型对 G3 测试图片运行。", "",
             "| 检查 | 结果 | 说明 |", "|---|---|---|"]
    for k, v in checks.items():
        d = json.dumps(v["detail"], ensure_ascii=False)
        lines.append(f"| {k} | {'通过' if v['ok'] else '**未通过**'} | {d[:240]}{'…' if len(d) > 240 else ''} |")
    lines += ["", f"**结论：{'全部通过，可以进入下一步。' if not fails else '有检查未通过，按协议停止受影响的实验：' + ', '.join(fails)}**", ""]
    (ROOT / "reports" / "hospi_g3_preflight_audit.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v["ok"] for k, v in checks.items()}, indent=1))
    print("leakage pHash candidates:", len(near), "exact:", len(exact))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

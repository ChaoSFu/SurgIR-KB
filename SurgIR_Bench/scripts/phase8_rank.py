#!/usr/bin/env python3
"""Phase 8 ranking side (docs/phase8_knowledge_utilization_protocol.md): every text / image arm on dev_v2. Reads no GT.

  python scripts/phase8_rank.py --sample-list benchmark/splits/dev_v2_seed42.json

* reproduces the frozen R12b / R13 / R14 dev rankings bit for bit before anything else (stops on a mismatch);
* builds the arms of 8A (K00-K06, controls CA-*, K04m / K05m), 8B (T01-T07, M1, M2), 8C (A00-A07, NP) and the image
  aggregation diagnostics (I-max, I-top3, I-mean, I-photo, I-illus); every text arm also fused with R12b (F-X, RRF k=60);
* encodes only new texts with the frozen SigLIP2 (local files), cached under retrieval/phase8_dev_v2/_cache;
* KB v1, FineG KB v1, KB v2 / v3 releases, the text KB 1.0 and every frozen cache are read-only; KB v1 hash checked
  before and after. Test splits are refused.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, utc_now, write_json, write_jsonl)
from surgir_bench.knowledge_utilization import VERSION, arms as A, knowledge as K, scoring as S  # noqa: E402
from surgir_bench.retrieval import diag, views  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402
from surgir_bench.retrieval.encoders import make_encoder  # noqa: E402

CARDS = "data/knowledge_cards/instrument_type_cards.jsonl"
NAMES = "data/text_knowledge/name_dictionary.jsonl"
RELEASES = {"K03": "data/kb_v3/releases/kb_v3_pre_llm", "K04": "data/kb_v3/releases/kb_v3_rules_baseline", "K05": "data/kb_v3/releases/kb_v3_qwen4max"}
KB_V2 = "data/kb_v2/release"
TEXT_KB = "data/text_knowledge"
FROZEN = "retrieval/diag_dev_v2"


def _mg():
    spec = importlib.util.spec_from_file_location("retrieval_mg", Path(__file__).resolve().parent / "retrieval_mg.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--out", default="retrieval/phase8_dev_v2")
    a = ap.parse_args()
    mgm = _mg()
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    mgm.refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"] if isinstance(sl, dict) else sl)
    kb = resolve_path(a.kb_root)
    out = resolve_path(a.out)
    (out / "rankings").mkdir(parents=True, exist_ok=True)
    if str(kb / "src") not in sys.path:
        sys.path.insert(0, str(kb / "src"))
    from surgir_kb.kb_v2.registry import kb_v1_hash
    from surgir_kb.kb_v3.fusion import COMPATIBLE_V3
    h_before = kb_v1_hash(kb / "data")
    t_start = time.perf_counter()

    # ---------------------------------------------------------------- frozen assets and reproduction
    Aset = F.load_assets(kb, own_cache=out / "_cache")
    types, ref_types, angles, R = Aset["types"], Aset["ref_types"], Aset["angles"], Aset["R"]
    sig, _, enc_key = F.siglip2_config()
    e = make_encoder("siglip2", sig)
    e.load()
    enc_key = {"encoder": "siglip2", "cfg": sig}
    bench = resolve_path(a.benchmark_root)
    qsha = read_json(bench / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
    cache = mgm.Cache(out / "_cache", [resolve_path(FROZEN) / "_cache" / "stage3"])
    Q = {}
    for view in ("topCam", "sideView"):
        Q[view], _ = cache.get(f"siglip2_q_{view}", {**enc_key, "ids": ids, "q": qsha, "view": view},
                               lambda: (_ for _ in ()).throw(SystemExit("dev query features are not cached")))
    Qs = [Q["topCam"], Q["sideView"]]
    protos = [views.UFG_VIEW_PROTOCOL["topCam"], views.UFG_VIEW_PROTOCOL["sideView"]]
    s12 = views.r12b_scores(Qs, protos, R, angles, ref_types, types)
    s13 = views.r13_scores(Qs, Aset["T0"])
    r12 = diag.rankings(s12, types, ids)
    r13 = diag.rankings(s13, types, ids)
    r14 = views.r14_rows(r12, r13, types)
    frozen = {m: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(FROZEN) / m / "rankings.jsonl")} for m in ("R12b", "R13", "R14")}
    checks = {f"{m}_reproduced": all(row["ranking"] == frozen[m][row["sample_id"]] for row in rows)
              for m, rows in (("R12b", r12), ("R13", r13), ("R14", r14))}
    if not all(checks.values()):
        raise SystemExit(f"frozen reproduction failed: {checks}")
    r12_map = {r["sample_id"]: r["ranking"] for r in r12}

    # ---------------------------------------------------------------- knowledge (read-only)
    cards = {c["instrument_type_id"].replace("type.", "type:", 1): c for c in read_jsonl(kb / CARDS)}
    aliases = {d["instrument_type_id"].replace("type.", "type:", 1): d.get("verified_aliases") or [] for d in read_jsonl(kb / NAMES)}
    legacy = load_yaml(kb / "configs/text_kb/attributes.yaml")["legacy_map"]
    inputs = {"type_cards": sha256_file(kb / CARDS), "name_dictionary": sha256_file(kb / NAMES)}
    adds, logs = {}, {}
    v2claims, v2log = K.kb_v2_pseudo_claims(read_jsonl(kb / KB_V2 / "knowledge_records.jsonl"))
    adds["K02"], logs["K02"] = K.additions_from_claims(v2claims, cards, types, legacy, COMPATIBLE_V3)
    logs["K02"]["kb_v2_values"] = v2log
    inputs["kb_v2"] = {"kb_version": read_json(kb / KB_V2 / "kb_v2_manifest.json").get("kb_version"), "records": sha256_file(kb / KB_V2 / "knowledge_records.jsonl")}
    claims_q = None
    for arm, rel in RELEASES.items():
        man = read_json(kb / rel / "kb_v3_manifest.json")
        if man.get("default_for_experiments") is not False:
            raise SystemExit(f"{rel} must not be the experiments' default")
        cl = read_jsonl(kb / rel / "claims.jsonl")
        if arm == "K05":
            claims_q = cl
        adds[arm], logs[arm] = K.additions_from_claims(cl, cards, types, legacy, COMPATIBLE_V3)
        inputs[arm] = {"release": rel, "kb_version": man.get("kb_version"), "claims": sha256_file(kb / rel / "claims.jsonl")}
    fact_method = {}
    for r in read_jsonl(kb / TEXT_KB / "source_facts.jsonl"):
        fact_method[r["fact_id"]] = r["extraction_method"].split(":", 1)[0]
    tk_cards = read_jsonl(kb / TEXT_KB / "type_cards.jsonl")
    adds["K06"], logs["K06"] = K.text_kb_additions(tk_cards, fact_method, cards, types, legacy)
    inputs["text_kb"] = {"version": read_json(kb / TEXT_KB / "knowledge_manifest.json")["knowledge_version"], "type_cards": sha256_file(kb / TEXT_KB / "type_cards.jsonl")}
    kv_arms, kv_stats = A.knowledge_version_arms(types, cards, aliases, adds)
    matched = kv_arms.pop("_matched_types")
    hist_k2 = read_json(resolve_path("retrieval/p2text_dev_v2/texts.json"))["texts"]
    checks["K05_equals_historical_K2_texts"] = all(kv_arms["K05"][t] == hist_k2[t]["K2"] for t in types)
    checks["K01_equals_R13_texts"] = all(kv_arms["K01"][t] == hist_k2[t]["K1"] for t in types)
    pool, pool_log = K.pool_8b(claims_q, types)
    disc, disc_log = K.discriminative(pool, cards, types, COMPATIBLE_V3)
    tok = e.processor.tokenizer
    ntok = lambda s: len(tok(s.lower(), padding=False, truncation=False)["input_ids"])  # noqa: E731
    vs_arms = A.visual_selection_arms(types, cards, aliases, pool, disc)
    rep_arms, rep_log = A.representation_arms(types, cards, aliases, pool, disc, ntok)
    text_arms = {k: {"agg": "single" if k == "K00" else "mean_embedding", "texts": v} for k, v in kv_arms.items()}
    text_arms.update({k: {"agg": "mean_embedding", "texts": v} for k, v in vs_arms.items()})
    text_arms.update(rep_arms)

    # ---------------------------------------------------------------- encode new texts (frozen SigLIP2, cached)
    uniq = sorted({s.lower() for arm in text_arms.values() for v in arm["texts"].values() for s in v})
    n0 = e.truncated
    EM, einfo = cache.get("siglip2_phase8_texts", {**enc_key, "texts": sha256_text("\n".join(uniq)), "v": VERSION, "text_preprocess": e.TEXT_PREPROCESS},
                          lambda: (e.encode_texts(uniq), {"what": "phase-8 arm texts (distinct, lower-cased)", "n": len(uniq), "texts_truncated": e.truncated - n0}))
    E = dict(zip(uniq, EM))
    lengths = {s: ntok(s) for s in uniq}

    # ---------------------------------------------------------------- rankings
    def write(name: str, rows: list[dict], spec: dict):
        write_jsonl(out / "rankings" / f"{name}.jsonl", rows)
        specs[name] = spec

    specs = {}
    write("R12b", r12, {"frozen": True})
    write("R13", r13, {"frozen": True})
    write("R14", r14, {"frozen": True})
    stats = {}
    for name, arm in text_arms.items():
        t0 = time.perf_counter()
        sc = S.text_scores(Qs, E, types, arm)
        rows = diag.rankings(sc, types, ids)
        ms = 1000 * (time.perf_counter() - t0) / len(ids)
        write(name, rows, {"agg": arm["agg"], "ms_per_sample": round(ms, 3)})
        fr = diag.rankings(np.stack([mgm.rrf(r12_map[s], row["ranking"], types, 60) for s, row in zip(ids, rows)]), types, ids)
        write(f"F-{name}", fr, {"fusion": "rrf k=60", "visual": "R12b", "text": name})
        n_t = {t: len(arm["texts"][t]) for t in types}
        stats[name] = {"agg": arm["agg"], "texts": sum(n_t.values()), "texts_per_type_mean": round(float(np.mean(list(n_t.values()))), 3),
                       "texts_per_type_max": max(n_t.values()), "max_tokens": max(lengths[s.lower()] for v in arm["texts"].values() for s in v),
                       "distinct_texts": len({s.lower() for v in arm["texts"].values() for s in v})}
    checks["K01_reencoded_reproduces_R13"] = all(
        r == frozen["R13"][s] for s, r in zip(ids, (x["ranking"] for x in read_jsonl(out / "rankings" / "K01.jsonl"))))
    # image aggregation diagnostics (independent references)
    modality = np.array([r.get("modality") for r in Aset["fkb"].reps])
    Sv = [S.ref_scores(q, R, angles, p) for q, p in zip(Qs, protos)]
    img = {"I-max": ("max", None), "I-top3": ("top3", None), "I-mean": ("mean", None), "I-photo": ("max", modality == "photo"),
           "I-illus": ("max", modality == "illustration")}
    cover = {}
    for name, (rule, keep) in img.items():
        sc = (S.image_type_scores(Sv[0], ref_types, types, rule, keep) + S.image_type_scores(Sv[1], ref_types, types, rule, keep)) / 2.0
        covered = [t for j, t in enumerate(types) if np.isfinite(sc[0, j])]
        cover[name] = covered
        write(name, diag.rankings(np.where(np.isfinite(sc), sc, -1e9), types, ids), {"image_rule": rule, "keep": None if keep is None else name,
                                                                                    "types_covered": len(covered)})
    checks["I-max_equals_R12b"] = [x["ranking"] for x in read_jsonl(out / "rankings" / "I-max.jsonl")] == [r["ranking"] for r in r12]
    h_after = kb_v1_hash(kb / "data")
    affected = {arm: sorted(t for t in types if len(kv_arms[arm][t]) > len(kv_arms["K01"][t])) for arm in kv_arms if arm not in ("K00", "K01")}
    write_json(out / "texts.json", {k: v["texts"] for k, v in text_arms.items()})          # KB-derived text: local only
    write_json(out / "knowledge_log.json", {"additions": adds, "logs": logs, "matched_types_K04m_K05m": matched, "pool_log": pool_log,
                                            "pool": pool, "discriminative": disc, "discriminative_log": disc_log, "representation_log": rep_log,
                                            "image_coverage": cover, "affected_types": affected})
    man = {"stage": "phase8_rank", "version": VERSION, "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "ground_truth_read": False, "vlm_calls": 0, "llm_calls": 0, "type_space": len(types),
           "sample_list": {"path": rel_to_bench(sl_path), "n": len(ids), "sha256": sha256_file(sl_path)},
           "frozen": {"fineg_kb": Aset["identity"]["fineg_kb"], "reference_features": Aset["identity"]["reference_features"],
                      "type_text_features": Aset["identity"]["type_text_features"], "siglip2": sig},
           "inputs": inputs, "checks": checks, "kb_v1_hash": {"before": h_before, "after": h_after, "unchanged": h_before == h_after},
           "text_cache": {k: einfo.get(k) for k in ("n", "encode_s", "texts_truncated", "cache_hit")},
           "token_lengths": {"max": max(lengths.values()), "over_64": sum(v > 64 for v in lengths.values()), "n": len(lengths)},
           "arm_stats": stats, "knowledge_counts": {k: {kk: (len(vv) if isinstance(vv, list) else vv) for kk, vv in v.items() if kk != "differs_from_k1"}
                                                     for k, v in logs.items()},
           "pool_log": pool_log, "discriminative_log": disc_log, "representation_log": rep_log,
           "image_coverage": {k: len(v) for k, v in cover.items()}, "elapsed_s": round(time.perf_counter() - t_start, 1),
           "rankings": {k: sha256_file(out / "rankings" / f"{k}.jsonl") for k in specs}, "specs": specs}
    write_json(out / "manifest.json", man)
    print({k: man[k] for k in ("checks", "kb_v1_hash", "text_cache", "token_lengths", "image_coverage", "elapsed_s")})
    if not h_before == h_after:
        raise SystemExit("KB v1 hash changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Multimodal retrieval study, phase 2, ranking side: knowledge-contribution controls of the SigLIP2 type texts (DEV).

  python scripts/retrieval_p2_text.py --sample-list benchmark/splits/dev_v2_seed42.json
  python scripts/eval_retrieval_p2_text.py                                  # evaluation side (reads GT)

Variants K0, N, S, K1, K3, K2 (retrieval/knowledge_controls.py). Every variant: the frozen SigLIP2 of stage 3 and its
cached query features, the 94 gallery types, the R13 text rules (lower-casing, 64-token padding, L2 mean of L2 text
embeddings), the R13 view rule ((top + side) / 2) and the top-view channel alone; each fused with R12b by RRF k=60 as
R14 (F-X) and as R14-TopText (F-X-top). K1 recomputed here must reproduce R13, F-K1 must reproduce R14 and F-K1-top must
reproduce B1. KB v1 and KB v3 are read-only; the KB v3 release must not be the experiments' default. Never opens the
ground truth; refuses test splits; local weights only.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import diag, type_text  # noqa: E402
from surgir_bench.retrieval import knowledge_controls as kc  # noqa: E402
from surgir_bench.retrieval.encoders import l2n, make_encoder  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

CARDS = "data/knowledge_cards/instrument_type_cards.jsonl"
NAMES = "data/text_knowledge/name_dictionary.jsonl"
VARIANTS = ("K0", "N", "S", "K1", "K3", "K2")


def _mg():
    spec = importlib.util.spec_from_file_location("retrieval_mg", Path(__file__).resolve().parent / "retrieval_mg.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", required=True, help="the DEV split (test splits are refused)")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--kb-v3-release", default="data/kb_v3/releases/kb_v3_qwen4max", help="relative to --kb-root")
    ap.add_argument("--encoder-config", default="configs/retrieval_stage3.yaml")
    ap.add_argument("--siglip2-path")
    ap.add_argument("--stage3-dir", default="retrieval/diag_dev_v2")
    ap.add_argument("--candidates", default="retrieval/candidates_p2_dev_v2", help="frozen B0 / B1 / B2 (reproduction checks)")
    ap.add_argument("--out", default="retrieval/p2text_dev_v2")
    a = ap.parse_args()
    mgm = _mg()
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    mgm.refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"] if isinstance(sl, dict) else sl)
    bench = resolve_path(a.benchmark_root)
    qsha = read_json(bench / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
    s3 = resolve_path(a.stage3_dir)
    enc_path = resolve_path(a.encoder_config)
    cfg_sig = load_yaml(enc_path)["encoders"]["siglip2"]
    if a.siglip2_path:
        cfg_sig["model_path"] = a.siglip2_path
    kb = resolve_path(a.kb_root)
    fkb = load_fineg_kb(resolve_path(a.fineg_kb))
    types = sorted({r["type_id"] for r in fkb.reps})
    out = resolve_path(a.out)
    cache = mgm.Cache(out / "_cache", [s3 / "_cache" / "stage3"])
    e = make_encoder("siglip2", cfg_sig)
    e.load()
    enc_key = {"encoder": "siglip2", "cfg": cfg_sig, **({"weights_sha256": e.weights_sha256} if getattr(e, "weights_sha256", None) else {})}
    Q = {}
    for view in ("topCam", "sideView"):
        Q[view], _ = cache.get(f"siglip2_q_{view}", {**enc_key, "ids": ids, "q": qsha, "view": view},
                               lambda: (_ for _ in ()).throw(SystemExit("query features are not cached: run scripts/retrieval_stage3.py first")))

    # ---- knowledge
    cards_l, names = read_jsonl(kb / CARDS), read_jsonl(kb / NAMES)
    cards = {c["instrument_type_id"].replace("type.", "type:", 1): c for c in cards_l}
    aliases = {d["instrument_type_id"].replace("type.", "type:", 1): d.get("verified_aliases") or [] for d in names}
    rel = kb / a.kb_v3_release
    v3man = read_json(rel / "kb_v3_manifest.json")
    if v3man.get("default_for_experiments") is not False:
        raise SystemExit("the KB v3 release must not be the experiments' default (default_for_experiments: false)")
    attr_cfg = load_yaml(kb / "configs/text_kb/attributes.yaml")
    if str(kb / "src") not in sys.path:
        sys.path.insert(0, str(kb / "src"))
    from surgir_kb.kb_v2.registry import kb_v1_hash
    from surgir_kb.kb_v3.fusion import COMPATIBLE_V3
    kb1_before = kb_v1_hash(kb / "data")
    shuffled, shuffle_log = kc.shuffle_morphology(cards, types)
    adds, v3log = kc.kb_v3_additions(read_jsonl(rel / "claims.jsonl"), cards, types, attr_cfg["legacy_map"], COMPATIBLE_V3)
    texts = {}
    for t in types:
        c, al = cards[t], aliases.get(t, [])
        texts[t] = {"K0": kc.identity_texts(c, al), "N": kc.namerep_texts(c, al), "K1": kc.k1_texts(c, al),
                    "K3": kc.k3_texts(c, al, shuffled.get(t, [])), "K2": kc.k2_texts(c, al, adds.get(t, [])),
                    "S_identity": kc.identity_texts(c, al), "S_slots": kc.split_slots(c)}
    uniq = sorted({s.lower() for t in types for k, v in texts[t].items() if k != "S_slots" for s in v}
                  | {s.lower() for t in types for pair in texts[t]["S_slots"] for s in pair})
    n0 = e.truncated
    EM, einfo = cache.get("siglip2_p2texts", {**enc_key, "texts": sha256_text("\n".join(uniq)), "v": kc.CONTROLS_VERSION, "text_preprocess": e.TEXT_PREPROCESS},
                          lambda: (e.encode_texts(uniq), {"what": "phase-2 control texts (distinct, lower-cased)", "n": len(uniq), "texts_truncated": e.truncated - n0}))
    E = dict(zip(uniq, EM))
    tok = e.processor.tokenizer
    lengths = [len(tok(s, padding=False, truncation=False)["input_ids"]) for s in uniq]

    def vec(t, var):
        if var == "S":
            rows = [E[s.lower()] for s in texts[t]["S_identity"]] + [l2n(E[n.lower()] + E[x.lower()]) for n, x in texts[t]["S_slots"]]
        else:
            rows = [E[s.lower()] for s in texts[t][var]]
        return l2n(np.mean(rows, axis=0))

    r12b = {r["sample_id"]: r["ranking"] for r in read_jsonl(s3 / "R12b" / "rankings.jsonl")}
    r13 = {r["sample_id"]: r for r in read_jsonl(s3 / "R13" / "rankings.jsonl")}
    r14 = {r["sample_id"]: r["ranking"] for r in read_jsonl(s3 / "R14" / "rankings.jsonl")}
    cand = resolve_path(a.candidates)
    b1 = {r["sample_id"]: r["ranking"] for r in read_jsonl(cand / "B1" / "candidates.jsonl")} if (cand / "B1").exists() else None
    git = {k: v for k, v in git_info().items() if k != "dirty_files"}
    base = {"stage": "retrieval_p2_text", "created_at": utc_now(), "git": git, "ground_truth_read": False, "vlm_calls": 0, "type_space": len(types),
            "inputs": {"sample_list": {"path": rel_to_bench(sl_path), "name": sl.get("name"), "n": len(ids), "sha256": sha256_file(sl_path)},
                       "type_cards_sha256": sha256_file(kb / CARDS), "name_dictionary_sha256": sha256_file(kb / NAMES),
                       "kb_v3": {"release": a.kb_v3_release, "kb_version": v3man.get("kb_version"), "claims_sha256": sha256_file(rel / "claims.jsonl"),
                                 "default_for_experiments": v3man.get("default_for_experiments"), "extraction_model": v3man.get("extraction_model")},
                       "encoder_settings": {"path": rel_to_bench(enc_path), "sha256": sha256_file(enc_path)}},
            "encoder": e.identity(), "fusion": {"rule": "rrf", "k": 60, "visual": "R12b"}}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "texts.json", {"texts": {t: {k: v for k, v in d.items()} for t, d in texts.items()}})   # KB-derived: local only
    write_json(out / "knowledge_log.json", {"shuffle": shuffle_log, "kb_v3": v3log, "kb_v3_additions": adds,
                                            "k3_slots": {t: v for t, v in shuffled.items() if v}})
    checks = {}
    for var in VARIANTS:
        t0 = time.perf_counter()
        V = np.stack([vec(t, var) for t in types])
        top, side = Q["topCam"] @ V.T, Q["sideView"] @ V.T
        both = (top + side) / 2.0
        rows = diag.rankings(both, types, ids)
        for i, r in enumerate(rows):
            r["channels"] = {"top_text": diag.order(top[i], types), "side_text": diag.order(side[i], types)}
        ms = 1000 * (time.perf_counter() - t0) / len(ids)
        stats = {"texts_per_type": {t: (len(texts[t]["S_identity"]) + len(texts[t]["S_slots"])) if var == "S" else len(texts[t][var]) for t in types}}
        stats["canonical_name_occurrences_per_type"] = {t: sum(cards[t]["canonical_name"].lower() in s.lower() for s in texts[t][var])
                                                        if var != "S" else len(texts[t]["S_identity"]) - len(aliases.get(t, [])) + len(texts[t]["S_slots"]) for t in types}
        for name, text_rank in ((var, {r["sample_id"]: r["ranking"] for r in rows}), (f"{var}-top", {r["sample_id"]: r["channels"]["top_text"] for r in rows})):
            if name == var:
                d = out / var
                d.mkdir(parents=True, exist_ok=True)
                write_jsonl(d / "rankings.jsonl", rows)
                write_json(d / "config.json", {**base, "variant": var, "timing": {"ranking_ms_per_sample": round(ms, 3)}, "text_stats": stats})
            sc = np.stack([mgm.rrf(r12b[s], text_rank[s], types, 60) for s in ids])
            frows = diag.rankings(sc, types, ids)
            d = out / f"F-{name}"
            d.mkdir(parents=True, exist_ok=True)
            write_jsonl(d / "rankings.jsonl", frows)
            write_json(d / "config.json", {**base, "variant": f"F-{name}", "spec": {"fusion": "rrf k=60", "visual": "R12b", "text": name}})
            if var == "K1":
                fr = {r["sample_id"]: r["ranking"] for r in frows}
                if name == "K1":
                    checks["K1_reproduces_R13"] = all(r["ranking"] == r13[r["sample_id"]]["ranking"] for r in rows)
                    checks["F-K1_reproduces_R14"] = all(fr[s] == r14[s] for s in ids)
                elif b1 is not None:
                    checks["F-K1-top_reproduces_B1"] = all(fr[s] == b1[s] for s in ids)
        print(f"{var}: ok ({ms:.3f} ms / sample)")
    kb1_after = kb_v1_hash(kb / "data")
    summary = {**base, "checks": checks, "kb_v1_hash": {"before": kb1_before, "after": kb1_after, "unchanged": kb1_before == kb1_after},
               "text_cache": {k: einfo.get(k) for k in ("n", "encode_s", "texts_truncated", "cache_hit")},
               "token_lengths": {"max": max(lengths), "over_64": sum(n > 64 for n in lengths), "n": len(lengths)},
               "shuffle": {k: shuffle_log[k] for k in ("slots", "changed_slots", "types_with_morphology")} | {
                   "types_changed": len(shuffle_log["types_changed"]), "types_unchanged_with_morphology": len(shuffle_log["types_unchanged_with_morphology"]),
                   "single_holder_slots": len(shuffle_log["single_holder"]), "same_value_after_rotation": len(shuffle_log["same_value_after_rotation"])},
               "kb_v3": {k: v3log[k] for k in ("selected", "dropped_known", "texts_added")} | {"types_with_additions": len(v3log["types_with_additions"]),
                                                                                                "differs_from_k1": len(v3log["differs_from_k1"]),
                                                                                                "contradictions": sum(x["contradiction"] for x in v3log["differs_from_k1"])}}
    write_json(out / "summary.json", summary)
    print({k: summary[k] for k in ("checks", "kb_v1_hash", "text_cache", "token_lengths", "shuffle", "kb_v3")})
    if not all(checks.values()):
        raise SystemExit(f"reproduction check failed: {checks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

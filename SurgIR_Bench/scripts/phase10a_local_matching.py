#!/usr/bin/env python3
"""Phase 10A ranking side (docs/phase10a_siglip2_local_feasibility_protocol.md). Never reads GT; dev_v2 only.

  python scripts/phase10a_local_matching.py encode-match --resolution native     # L04 / L05 pair scores (+ patch-path pooled)
  python scripts/phase10a_local_matching.py encode-match --resolution high       # L06 / L07 pair scores (768, streamed refs)
  python scripts/phase10a_local_matching.py timing                               # efficiency measurements (fixed 10 records)
  python scripts/phase10a_local_matching.py rank                                 # every ranking of L03-L08, reranking, diagnostics

encode-match: query images (188 unique, de-duplicated by view + sha256) are encoded once and cached with a full
fingerprint; references (373 x 0 / 90 / 180 / 270 degrees, the frozen R layout) are processed in chunks: encode (native
tokens are cached, 768 tokens are not written), foreground masks, then the chunk is matched against every topCam query
(all rotations) and every sideView query (0 degrees only). Each chunk's scores are saved, so a run resumes.
"""
from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, utc_now, write_json, write_jsonl)
from surgir_bench.local_visual_matching import VERSION  # noqa: E402
from surgir_bench.local_visual_matching import aggregation as AG  # noqa: E402
from surgir_bench.local_visual_matching import candidates as CA  # noqa: E402
from surgir_bench.local_visual_matching import foreground_patches as FP  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching.matching import match_all, symmetric  # noqa: E402
from surgir_bench.local_visual_matching.patch_cache import cache_key  # noqa: E402
from surgir_bench.local_visual_matching.patch_encoder import PatchEncoder  # noqa: E402
from surgir_bench.retrieval import diag, stage2  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402
from surgir_bench.retrieval.encoders import make_encoder  # noqa: E402

CONFIG = "configs/phase10a_local_matching.yaml"
OUT = "retrieval/phase10a_dev_v2"
FROZEN = "retrieval/diag_dev_v2"
PHASE8 = "retrieval/phase8_dev_v2"
REF_CHUNK = 16                                        # original references per chunk (x 4 rotations)
SCORE_KEYS = ("qr_u", "rq_u", "qr_f", "rq_f")


def _ctx(a):
    cfg = load_yaml(resolve_path(CONFIG))
    kb = resolve_path(a.kb_root)
    sl_path = resolve_path(cfg["sample_list"])
    ids, _ = IN.dev_ids(sl_path)
    bench = resolve_path(a.benchmark_root)
    assets = F.load_assets(kb, own_cache=None)
    audit = read_json(resolve_path(OUT) / "audit" / "audit.json")
    if not all(audit["checks"].values()):
        raise SystemExit("run scripts/phase10a_audit.py first (all checks must pass)")
    return cfg, kb, sl_path, ids, bench, assets, audit


def _kb_hash(kb):
    if str(kb / "src") not in sys.path:
        sys.path.insert(0, str(kb / "src"))
    from surgir_kb.kb_v2.registry import kb_v1_hash
    return kb_v1_hash(kb / "data")


def _mem(torch):
    out = {"rss_max_GiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30), 3)}   # bytes on macOS
    if torch.backends.mps.is_available():
        out["mps_driver_GiB"] = round(torch.mps.driver_allocated_memory() / (1 << 30), 3)
    elif torch.cuda.is_available():
        out["cuda_peak_GiB"] = round(torch.cuda.max_memory_allocated() / (1 << 30), 3)
    return out


def fingerprint(pe: PatchEncoder, audit: dict) -> dict:
    return {"version": VERSION, "encoder": pe.identity(), "weights_sha256": audit["encoder"]["weights_sha256"]}


# ---------------------------------------------------------------------------------------------------- encode-match
def encode_match(a) -> int:
    cfg, kb, sl_path, ids, bench, assets, audit = _ctx(a)
    import torch
    h0 = _kb_hash(kb)
    res_name = a.resolution
    size = int(cfg["resolutions"][res_name])
    tau = float(cfg["foreground"]["tau"])
    if tau != FP.TAU or cfg["foreground"]["version"] != FP.FGP_VERSION:
        raise SystemExit("foreground settings differ from the frozen module")
    sig, angles, _ = F.siglip2_config(cfg["encoder_settings"])
    e = make_encoder("siglip2", sig).load()
    pe = PatchEncoder(e, size, batch_size=8 if res_name == "native" else 4)
    fp = fingerprint(pe, audit)
    out = resolve_path(OUT) / res_name
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    qidx = IN.query_index(bench / "questions.jsonl", ids)
    qimgs = qidx["images"]
    data_root = resolve_path(a.dataset_root)
    timing = {}

    # ---- queries (cached with the full fingerprint)
    qkey = cache_key(fp, "query_tokens", images=[(m["view"], m["sha256"]) for m in qimgs], fg=FP.FGP_VERSION, tau=tau)
    qfile = out / f"query_{qkey}.npz"
    if qfile.exists():
        z = np.load(qfile)
        Qtok, Qpool, qkeep, qratio, qstatus = z["tokens"], z["pooled"], z["keep"], z["ratio"], list(z["status"])
        timing["query_cache_hit"] = True
    else:
        ims = [IN.load_query_image(data_root, m) for m in qimgs]
        t0 = time.perf_counter()
        masks = [FP.image_patch_mask(im, "query", pe.grid, m["view"], tau) for im, m in zip(ims, qimgs)]
        timing["query_mask_s_per_image"] = round((time.perf_counter() - t0) / len(ims), 4)
        t0 = time.perf_counter()
        o = pe.encode(ims)
        if str(e.dev).startswith("mps"):
            torch.mps.synchronize()
        timing["query_encode_s_per_image"] = round((time.perf_counter() - t0) / len(ims), 4)
        Qtok, Qpool = o["tokens"], o["pooled"]
        qkeep = np.stack([m["keep"] for m in masks])
        qratio = np.stack([m["ratio"] for m in masks])
        qstatus = [m["status"] for m in masks]
        np.savez(qfile, tokens=Qtok, pooled=Qpool, keep=qkeep, ratio=qratio, status=np.array(qstatus),
                 pixel_share=np.array([m["pixel_share"] for m in masks]))
        write_json(out / f"query_{qkey}.json", {**fp, "key": qkey, "images": qimgs, "fg": FP.FGP_VERSION, "tau": tau, "shape": list(Qtok.shape),
                                                "rotation": "none (queries are never rotated)", "created_at": utc_now()})
        timing["query_cache_hit"] = False
    top_q = np.array([i for i, m in enumerate(qimgs) if m["view"] == "topCam"])
    side_q = np.array([i for i, m in enumerate(qimgs) if m["view"] == "sideView"])

    # ---- references in chunks
    fkb = assets["fkb"]
    reps = fkb.reps
    n_ang = len(angles)
    a0 = angles.index(0)
    qc, pc = int(cfg["matching"]["q_chunk"][res_name]), int(cfg["matching"]["p_chunk"][res_name])
    store_tokens = res_name == "native"
    n_chunks = (len(reps) + REF_CHUNK - 1) // REF_CHUNK
    enc_s, match_s, n_pairs, n_enc, mem = 0.0, 0.0, 0, 0, []
    for c in range(n_chunks):
        sub = reps[c * REF_CHUNK:(c + 1) * REF_CHUNK]
        ckey = cache_key(fp, "ref_chunk", refs=[r["image_id"] for r in sub], angles=angles, rot=stage2.ROT_VERSION, fg=FP.FGP_VERSION, tau=tau,
                         queries=qkey)
        cfile = out / "chunks" / f"chunk_{c:03d}_{ckey}.npz"
        if cfile.exists():
            continue
        tkey = cache_key(fp, "ref_tokens", refs=[r["image_id"] for r in sub], angles=angles, rot=stage2.ROT_VERSION)
        tfile = out / "ref_tokens" / f"tokens_{c:03d}_{tkey}.npy"
        ims, forms = [], []
        for r in sub:
            im = IN.load_reference(fkb, r)
            ims += [stage2.rotate(im, ang) for ang in angles]
            forms += [r.get("modality")] * len(angles)
        masks = [FP.image_patch_mask(im, "reference", pe.grid, None, tau, form) for im, form in zip(ims, forms)]
        pkeep = np.stack([m["keep"] for m in masks])
        t0 = time.perf_counter()
        if store_tokens and tfile.exists():
            Ptok = np.load(tfile)
            Ppool = np.load(tfile.with_suffix(".pooled.npy"))
        else:
            o = pe.encode(ims)
            if str(e.dev).startswith("mps"):
                torch.mps.synchronize()
            Ptok, Ppool = o["tokens"], o["pooled"]
            enc_s += time.perf_counter() - t0
            n_enc += len(ims)
            if store_tokens:
                tfile.parent.mkdir(exist_ok=True)
                np.save(tfile, Ptok)
                np.save(tfile.with_suffix(".pooled.npy"), Ppool)
        cols = len(ims)
        sc = {k: np.full((len(qimgs), cols), np.nan) for k in SCORE_KEYS}
        t0 = time.perf_counter()
        r_top = match_all(torch, e.dev, Qtok[top_q], Ptok, qkeep[top_q], pkeep, q_chunk=qc, p_chunk=pc)
        up = np.arange(a0, cols, n_ang)
        r_side = match_all(torch, e.dev, Qtok[side_q], Ptok[up], qkeep[side_q], pkeep[up], q_chunk=qc, p_chunk=pc)
        if str(e.dev).startswith("mps"):
            torch.mps.synchronize()
        match_s += time.perf_counter() - t0
        n_pairs += len(top_q) * cols + len(side_q) * len(up)
        for k in SCORE_KEYS:
            sc[k][top_q] = r_top[k]
            sc[k][np.ix_(side_q, up)] = r_side[k]
        mem.append(_mem(torch))
        np.savez(cfile, **sc, pooled=Ppool, keep=pkeep, ratio=np.stack([m["ratio"] for m in masks]),
                 status=np.array([m["status"] for m in masks]), pixel_share=np.array([m["pixel_share"] for m in masks]))
        print(f"[{res_name}] chunk {c + 1}/{n_chunks} encode {enc_s:.1f}s match {match_s:.1f}s {mem[-1]}", flush=True)
        del Ptok

    # ---- assemble (chunk files in reference order)
    parts = []
    for c in range(n_chunks):
        sub = reps[c * REF_CHUNK:(c + 1) * REF_CHUNK]
        ckey = cache_key(fp, "ref_chunk", refs=[r["image_id"] for r in sub], angles=angles, rot=stage2.ROT_VERSION, fg=FP.FGP_VERSION, tau=tau,
                         queries=qkey)
        parts.append(np.load(out / "chunks" / f"chunk_{c:03d}_{ckey}.npz"))
    pairs = {k: np.concatenate([p[k] for p in parts], axis=1) for k in SCORE_KEYS}
    Rpool = np.concatenate([p["pooled"] for p in parts])
    rkeep = np.concatenate([p["keep"] for p in parts])
    rratio = np.concatenate([p["ratio"] for p in parts])
    rstatus = np.concatenate([p["status"] for p in parts])
    rshare = np.concatenate([p["pixel_share"] for p in parts])
    if Rpool.shape[0] != len(reps) * n_ang:
        raise SystemExit("assembled reference rows do not match 373 x 4")
    zq = np.load(qfile)
    np.savez(out / "pairs.npz", **pairs, ref_pooled=Rpool, ref_keep=rkeep, ref_ratio=rratio, ref_status=rstatus, ref_pixel_share=rshare,
             query_pooled=Qpool, query_keep=qkeep, query_ratio=qratio, query_status=np.array(qstatus), query_pixel_share=zq["pixel_share"])
    h1 = _kb_hash(kb)
    prev = read_json(out / "manifest.json") if (out / "manifest.json").exists() else {}
    tm = {**prev.get("timing", {}), **timing}
    if n_pairs:
        tm.update(ref_encode_s_per_image=round(enc_s / max(n_enc, 1), 4) if n_enc else tm.get("ref_encode_s_per_image"),
                  match_ms_per_pair=round(1000 * match_s / n_pairs, 4), match_total_s=round(match_s, 1), pairs_matched=n_pairs,
                  ref_encode_total_s=round(enc_s, 1))
    tok_dir = out / "ref_tokens"
    man = {"stage": "phase10a_encode_match", "resolution": res_name, "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "ground_truth_read": False, "vlm_calls": 0, "llm_calls": 0, "fingerprint": fp, "query_key": qkey,
           "sample_list": {"path": rel_to_bench(sl_path), "sha256": sha256_file(sl_path), "n": len(ids)},
           "n_query_images": len(qimgs), "n_reference_images": int(Rpool.shape[0]), "angles": angles, "ref_chunk": REF_CHUNK,
           "foreground": {"version": FP.FGP_VERSION, "tau": tau, "query_fallbacks": int(sum(s != "ok" for s in qstatus)),
                          "reference_fallbacks": int(sum(s != "ok" for s in rstatus))},
           "reference_tokens_stored": store_tokens,
           "reference_token_cache_GiB": round(sum(f.stat().st_size for f in tok_dir.glob("*.npy")) / (1 << 30), 3) if tok_dir.exists() else 0.0,
           "timing": tm, "memory": mem[-1] if mem else prev.get("memory"), "memory_max": {k: max(m.get(k, 0) for m in mem) for k in mem[0]} if mem else prev.get("memory_max"),
           "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "pairs_sha256": sha256_file(out / "pairs.npz")}
    write_json(out / "manifest.json", man)
    print({k: man[k] for k in ("resolution", "foreground", "timing", "memory_max", "kb_v1_hash")})
    if h0 != h1:
        raise SystemExit("KB v1 hash changed")
    return 0


# ---------------------------------------------------------------------------------------------------- timing
def timing(a) -> int:
    """Per-record cost on 10 fixed records (the first 10 dev ids): full 94-type matching from cached native tokens, and
    R14 top-10 reranking (match only the references of the 10 candidate types). 768: candidate references re-encoded."""
    cfg, kb, sl_path, ids, bench, assets, audit = _ctx(a)
    import torch
    sig, angles, _ = F.siglip2_config(cfg["encoder_settings"])
    e = make_encoder("siglip2", sig).load()
    out = resolve_path(OUT)
    qidx = IN.query_index(bench / "questions.jsonl", ids)
    r14 = {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(FROZEN) / "R14" / "rankings.jsonl")}
    ref_types = np.array(assets["ref_types"])
    n_ang = len(angles)
    a0 = angles.index(0)
    fkb = assets["fkb"]
    data_root = resolve_path(a.dataset_root)
    sel = list(range(10))
    res = {"records": [ids[i] for i in sel], "created_at": utc_now()}
    for res_name in ("native", "high"):
        size = int(cfg["resolutions"][res_name])
        pe = PatchEncoder(e, size, batch_size=8 if res_name == "native" else 4)
        qc, pc = int(cfg["matching"]["q_chunk"][res_name]), int(cfg["matching"]["p_chunk"][res_name])
        z = np.load(out / res_name / "pairs.npz")
        qd = np.load(out / res_name / f"query_{read_json(out / res_name / 'manifest.json')['query_key']}.npz")
        Qtok, qkeep = qd["tokens"], qd["keep"]
        rkeep = z["ref_keep"]
        r = {}
        # query encoding (2 images per record)
        ims = [IN.load_query_image(data_root, qidx["images"][qidx["top_rows"][0]]), IN.load_query_image(data_root, qidx["images"][qidx["side_rows"][0]])]
        pe.encode(ims)
        t0 = time.perf_counter()
        for _ in range(3):
            pe.encode(ims)
        r["query_encode_s_per_record"] = round((time.perf_counter() - t0) / 3, 4)
        t0 = time.perf_counter()
        for _ in range(3):
            [FP.image_patch_mask(im, "query", pe.grid, v) for im, v in zip(ims, IN.VIEWS)]
        r["query_mask_s_per_record"] = round((time.perf_counter() - t0) / 3, 4)
        if res_name == "native":
            P = np.concatenate([np.load(f) for f in sorted((out / "native" / "ref_tokens").glob("tokens_*.npy")) if not f.name.endswith(".pooled.npy")])
            match_all(torch, e.dev, Qtok[:1], P[:8], qkeep[:1], rkeep[:8], q_chunk=qc, p_chunk=pc)
            t0 = time.perf_counter()
            for i in sel:
                ti, si = qidx["top_rows"][i], qidx["side_rows"][i]
                match_all(torch, e.dev, Qtok[[ti]], P, qkeep[[ti]], rkeep, q_chunk=qc, p_chunk=pc)
                up = np.arange(a0, P.shape[0], n_ang)
                match_all(torch, e.dev, Qtok[[si]], P[up], qkeep[[si]], rkeep[up], q_chunk=qc, p_chunk=pc)
            if str(e.dev).startswith("mps"):
                torch.mps.synchronize()
            r["full_94_match_s_per_record"] = round((time.perf_counter() - t0) / len(sel), 4)
        else:
            man = read_json(out / "high" / "manifest.json")
            per = man["timing"]["match_ms_per_pair"] / 1000
            r["full_94_match_s_per_record_from_run_throughput"] = round(per * (P_cols := len(ref_types) * n_ang) + per * len(ref_types), 4)
            r["full_94_reference_encode_s_if_not_cached"] = round(man["timing"]["ref_encode_s_per_image"] * P_cols, 2)
        # top-10 reranking: only the references of the 10 candidate types
        tt, ne = [], []
        for i in sel:
            cand = set(r14[ids[i]][:10])
            refs = np.nonzero(np.isin(ref_types, list(cand)))[0]
            cols = (refs[:, None] * n_ang + np.arange(n_ang)[None, :]).reshape(-1)
            ims_c = []
            for j in refs:
                im = IN.load_reference(fkb, fkb.reps[j])
                ims_c += [stage2.rotate(im, ang) for ang in angles]
            t0 = time.perf_counter()
            if res_name == "native":
                Pc = P[cols]
            else:
                Pc = pe.encode(ims_c)["tokens"]
            t1 = time.perf_counter()
            ti, si = qidx["top_rows"][i], qidx["side_rows"][i]
            match_all(torch, e.dev, Qtok[[ti]], Pc, qkeep[[ti]], rkeep[cols], q_chunk=qc, p_chunk=pc)
            up = np.arange(a0, len(cols), n_ang)
            match_all(torch, e.dev, Qtok[[si]], Pc[up], qkeep[[si]], rkeep[cols][up], q_chunk=qc, p_chunk=pc)
            if str(e.dev).startswith("mps"):
                torch.mps.synchronize()
            tt.append(time.perf_counter() - t1)
            ne.append(t1 - t0)
            r.setdefault("candidate_reference_images", []).append(int(len(cols)))
        r["top10_match_s_per_record"] = round(float(np.mean(tt)), 4)
        if res_name == "high":
            r["top10_reference_encode_s_per_record"] = round(float(np.mean(ne)), 4)
        r["memory"] = _mem(torch)
        res[res_name] = r
        print(res_name, r)
    write_json(out / "timing.json", res)
    return 0


# ---------------------------------------------------------------------------------------------------- rank
def _rows(scores: np.ndarray, types, ids):
    return diag.rankings(scores, types, ids)


def rank(a) -> int:
    cfg, kb, sl_path, ids, bench, assets, audit = _ctx(a)
    h0 = _kb_hash(kb)
    out = resolve_path(OUT)
    (out / "rankings").mkdir(parents=True, exist_ok=True)
    types, ref_types, angles = assets["types"], assets["ref_types"], assets["angles"]
    qidx = IN.query_index(bench / "questions.jsonl", ids)
    top_rows, side_rows = qidx["top_rows"], qidx["side_rows"]
    frozen = {m: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(FROZEN) / m / "rankings.jsonl")} for m in ("R12b", "R13", "R14")}
    p8 = {m: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(PHASE8) / "rankings" / f"{m}.jsonl")} for m in ("K00", "F-T02", "F-A07")}
    Z = {res: np.load(out / res / "pairs.npz") for res in ("native", "high")}
    keep_photo = np.array([r.get("modality") == "photo" for r in assets["fkb"].reps])
    keep_illus = np.array([r.get("modality") == "illustration" for r in assets["fkb"].reps])

    def pair_global(res):
        z = Z[res]
        return z["query_pooled"] @ z["ref_pooled"].T

    pair = {"L03": assets_pair(assets, qidx, ids), "L03-patchpath": pair_global("native"), "L04": symmetric(Z["native"]["qr_u"], Z["native"]["rq_u"]),
            "L04-qr": Z["native"]["qr_u"], "L05": symmetric(Z["native"]["qr_f"], Z["native"]["rq_f"]), "L06": pair_global("high"),
            "L07": symmetric(Z["high"]["qr_f"], Z["high"]["rq_f"]), "L07-U": symmetric(Z["high"]["qr_u"], Z["high"]["rq_u"])}
    TS, specs, checks = {}, {}, {}
    rankings = {}
    for name, P in pair.items():
        if name == "L03":
            Ptop, Pside, tr, sr = P["top"], P["side"], list(range(len(ids))), list(range(len(ids)))
        else:
            Ptop, Pside, tr, sr = P, P, top_rows, side_rows
        sc = AG.record_scores(Ptop, Pside, tr, sr, angles, ref_types, types)
        TS[name] = sc
        for v in ("dual", "top", "side"):
            nm = name if v == "dual" else f"{name}@{v}"
            rankings[nm] = _rows(sc[v], types, ids)
        if name in ("L03", "L05", "L04"):
            for tag, keep in (("photo", keep_photo), ("illus", keep_illus)):
                s2 = AG.record_scores(Ptop, Pside, tr, sr, angles, ref_types, types, keep)
                rankings[f"{name}#{tag}"] = _rows(AG.finite_for_ranking(s2["dual"]), types, ids)
    checks["L03_equals_frozen_R12b"] = all(r["ranking"] == frozen["R12b"][r["sample_id"]] for r in rankings["L03"])
    checks["L03_patchpath_equals_frozen_R12b"] = all(r["ranking"] == frozen["R12b"][r["sample_id"]] for r in rankings["L03-patchpath"])
    checks["no_nan_in_used_pairs"] = all(np.isfinite(TS[n]["dual"]).all() for n in TS)
    base = {"L00": frozen["R14"], "R12b": frozen["R12b"], "R13": frozen["R13"], "L01": p8["F-T02"], "L02": p8["F-A07"], "K00": p8["K00"]}
    for n, m in base.items():
        rankings[n] = [{"sample_id": s, "ranking": m[s]} for s in ids]
    # ---- candidate-controlled reranking and fusion
    local = {"U": "L04", "F": "L05", "H": "L07"}
    gens = {"R14": base["L00"], "F-T02": base["L01"], "F-A07": base["L02"], "K00": base["K00"]}
    inv = []
    for g, gm in gens.items():
        for tag, lm in local.items():
            rows = []
            for i, s in enumerate(ids):
                score = dict(zip(types, TS[lm]["dual"][i]))
                new = CA.rerank_topk(gm[s], score, cfg["candidates"]["top_k"])
                inv.append(set(new[:10]) == set(gm[s][:10]) and new[10:] == gm[s][10:])
                rows.append({"sample_id": s, "ranking": new})
            rankings[f"RR-{g}-{lm}"] = rows
    for tag, lm in local.items():
        rows = []
        for i, s in enumerate(ids):
            score = dict(zip(types, TS[lm]["dual"][i]))
            new = CA.rrf_topk(base["L00"][s], score, cfg["candidates"]["top_k"], cfg["fusion"]["k"])
            inv.append(set(new[:10]) == set(base["L00"][s][:10]) and new[10:] == base["L00"][s][10:])
            rows.append({"sample_id": s, "ranking": new})
        rankings[f"L08-{tag}"] = rows
    checks["candidate_sets_and_tails_unchanged"] = all(inv)
    if not all(checks.values()):
        raise SystemExit(f"rank checks failed: {checks}")
    for n, rows in rankings.items():
        write_jsonl(out / "rankings" / f"{n.replace('@', '__').replace('#', '_only_')}.jsonl", rows)
        specs[n] = sha256_file(out / "rankings" / f"{n.replace('@', '__').replace('#', '_only_')}.jsonl")
    np.savez(out / "type_scores.npz", types=np.array(types), ids=np.array(ids),
             **{f"{n}__{v}": TS[n][v] for n in TS for v in ("dual", "top", "side")})
    h1 = _kb_hash(kb)
    man = {"stage": "phase10a_rank", "version": VERSION, "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "ground_truth_read": False, "vlm_calls": 0, "llm_calls": 0, "n": len(ids), "type_space": len(types),
           "inputs": {r: read_json(out / r / "manifest.json")["pairs_sha256"] for r in ("native", "high")},
           "checks": checks, "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "rankings": specs,
           "file_names": "'@view' -> '__view', '#form' -> '_only_form'"}
    write_json(out / "rank_manifest.json", man)
    print(checks, man["kb_v1_hash"]["unchanged"], len(specs), "rankings")
    if h0 != h1:
        raise SystemExit("KB v1 hash changed")
    return 0


def assets_pair(assets, qidx, ids):
    """Frozen R12b pair scores from the frozen caches (record order, not image order)."""
    cache = F.FeatureCache(None, [resolve_path(FROZEN) / "_cache" / "stage3"])
    bench_q = read_json(resolve_path("benchmark/benchmark_manifest.json"))["files"]["questions.jsonl"]["sha256"]
    sig = assets["siglip2_cfg"]
    Q = {v: cache.get(f"siglip2_q_{v}", {"encoder": "siglip2", "cfg": sig, "ids": ids, "q": bench_q, "view": v})[0] for v in IN.VIEWS}
    return {"top": Q["topCam"] @ assets["R"].T, "side": Q["sideView"] @ assets["R"].T}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["encode-match", "timing", "rank"])
    ap.add_argument("--resolution", choices=["native", "high"], default="native")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    return {"encode-match": encode_match, "timing": timing, "rank": rank}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())

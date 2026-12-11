#!/usr/bin/env python3
"""Phase 10B.1 retrieval side (docs/phase10b1_protocol.md). dev_v2 only; never reads GT; SurgIR-MG-v1 unchanged.

  python scripts/run_phase10b1_retrieval.py baselines                 # Stage 0: frozen baselines in every view (+ regression checks)
  python scripts/run_phase10b1_retrieval.py match --arm R03 [--ref P00|R03]   # S00 of a query arm against a reference store
  python scripts/run_phase10b1_retrieval.py rank                      # every arm whose inputs exist (direct, fusion, Stage 4)
  python scripts/run_phase10b1_retrieval.py timing --arm R03

Arms (per view: @top = topCam-only, @side = sideView-only, no suffix = dual):
  B-*            frozen baselines (B-R12b, B-R13, B-R14, B-T02, B-FT02, B-P00L, B-P02G, B-P02L, B-MGv1)
  Q-<arm>-G / -L query ROI arm against the frozen full-image references: global pooled I2I / S00 uniform patch
  G0             = B-FT02;  G1-<arm> = F-T02 + Q-<arm>-G;  G2-<arm> = F-T02 + Q-<arm>-L   (nested Top-10 RRF, k = 60)
  A0x-G / -L / -FG / -FL   Stage 4 query x reference preprocessing (A00 full/full, A01 ROI/full, A02 full/ROI, A03 ROI/ROI, A04 P02/P02)
Single-view pipelines restart at stage 1 on one view (R12b of that view, T02 text of that view, their RRF).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b1_common as PC  # noqa: E402

from surgir_bench.common import git_info, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json, write_jsonl  # noqa: E402
from surgir_bench.knowledge_utilization import scoring as S  # noqa: E402
from surgir_bench.local_visual_matching import aggregation as AG  # noqa: E402
from surgir_bench.local_visual_matching import candidates as CA  # noqa: E402
from surgir_bench.local_visual_matching import matching_v2 as MV  # noqa: E402
from surgir_bench.local_visual_matching.patch_cache import cache_key  # noqa: E402
from surgir_bench.retrieval import diag, views  # noqa: E402

MG = PC.script("retrieval_mg")                       # rrf: the exact Phase 8 F-arm fusion
VIEWS = (("top", "@top"), ("side", "@side"), ("dual", ""))


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def rrf_rows(c: PC.Ctx, a_rows, b_rows):
    k = int(c.cfg["phase8"]["rrf_k"])
    return c.rows_of(np.stack([MG.rrf(x["ranking"], y["ranking"], c.types, k) for x, y in zip(a_rows, b_rows)]))


def fuse(c: PC.Ctx, gen_rows, score_mat, inv: list):
    k, rk = int(c.cfg["candidates"]["top_k"]), int(c.cfg["candidates"]["rrf_k"])
    rows = []
    for i, r in enumerate(gen_rows):
        new = CA.rrf_topk(r["ranking"], dict(zip(c.types, score_mat[i])), k, rk)
        inv.append(set(new[:k]) == set(r["ranking"][:k]) and new[k:] == r["ranking"][k:])
        rows.append({"sample_id": r["sample_id"], "ranking": new})
    return rows


def view_scores(c: PC.Ctx, P: np.ndarray) -> dict:
    """[query images, refs * angles] pair scores -> per-record type scores {"top", "side", "dual"} (frozen R12b aggregation)."""
    return AG.record_scores(P, P, c.top_rows, c.side_rows, c.angles, c.ref_types, c.types)


# ---------------------------------------------------------------------------------------------------- stage 0
def stage1_rows(c: PC.Ctx) -> tuple[dict, dict]:
    """Frozen stage 1 in every view: R12b, R13, R14, T02, F-T02 (single views restart from one view's features)."""
    Qg = c.global_query_features()
    arm, E, tinfo = c.t02_arm()
    R = {}
    s12 = views.r12b_scores([Qg["topCam"], Qg["sideView"]], [PC.PROTO["topCam"], PC.PROTO["sideView"]], c.assets["R"], c.angles, c.ref_types, c.types)
    s13 = views.r13_scores([Qg["topCam"], Qg["sideView"]], c.assets["T0"])
    R["B-R12b"], R["B-R13"] = c.rows_of(s12), c.rows_of(s13)
    R["B-R14"] = [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in views.r14_rows(diag.rankings(s12, c.types, c.ids), diag.rankings(s13, c.types, c.ids), c.types)]
    R["B-T02"] = c.rows_of(S.text_scores([Qg["topCam"], Qg["sideView"]], E, c.types, arm))
    R["B-FT02"] = rrf_rows(c, R["B-R12b"], R["B-T02"])
    for v, tag in (("topCam", "@top"), ("sideView", "@side")):
        s12v = views.r12b_view(Qg[v], c.assets["R"], c.angles, c.ref_types, c.types, PC.PROTO[v])
        s13v = Qg[v] @ c.assets["T0"].T
        R[f"B-R12b{tag}"], R[f"B-R13{tag}"] = c.rows_of(s12v), c.rows_of(s13v)
        R[f"B-R14{tag}"] = [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in views.r14_rows(diag.rankings(s12v, c.types, c.ids), diag.rankings(s13v, c.types, c.ids), c.types)]
        R[f"B-T02{tag}"] = c.rows_of(S.text_scores([Qg[v]], E, c.types, arm))
        R[f"B-FT02{tag}"] = rrf_rows(c, R[f"B-R12b{tag}"], R[f"B-T02{tag}"])
    return R, tinfo


def baselines(a) -> int:
    c = PC.Ctx(a)
    h0 = c.kb_hash()
    d = c.out / "baselines"
    (d / "rankings").mkdir(parents=True, exist_ok=True)
    R, tinfo = stage1_rows(c)
    inv: list = []
    TS = {}
    loc = {"P00L": view_scores(c, np.load(c.p10p / "prep_P00" / "match_S00.npz")["score"]),
           "P02L": view_scores(c, np.load(c.p10p / "prep_P02" / "match_S00.npz")["score"])}
    Gp = np.load(c.p10p / "prep_P02" / "query_pooled.npy") @ np.load(c.p10p / "prep_P02" / "ref_pooled.npy").T
    loc["P02G"] = view_scores(c, Gp)
    for v, tag in VIEWS:
        for n in ("P00L", "P02L", "P02G"):
            R[f"B-{n}{tag}"] = c.rows_of(loc[n][v])
            TS[f"B-{n}{tag}"] = loc[n][v]
        R[f"B-MGv1{tag}"] = fuse(c, R[f"B-FT02{tag}"], loc["P02L"][v], inv)
        R[f"B-FT02+P00L{tag}"] = fuse(c, R[f"B-FT02{tag}"], loc["P00L"][v], inv)
        R[f"B-FT02+P02G{tag}"] = fuse(c, R[f"B-FT02{tag}"], loc["P02G"][v], inv)
    # ---- regression against the frozen rankings (GT-free)
    checks = {}
    fr = {m: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path("retrieval/diag_dev_v2") / m / "rankings.jsonl")} for m in ("R12b", "R13", "R14")}
    for n, m in (("B-R12b", "R12b"), ("B-R13", "R13"), ("B-R14", "R14")):
        checks[f"{n}_equals_frozen_{m}"] = all(r["ranking"] == fr[m][r["sample_id"]] for r in R[n])
    for n, m in (("B-T02", "T02"), ("B-FT02", "F-T02")):
        hr = {r["sample_id"]: r["ranking"] for r in read_jsonl(c.p8 / "rankings" / f"{m}.jsonl")}
        checks[f"{n}_equals_phase8_{m}"] = all(r["ranking"] == hr[r["sample_id"]] for r in R[n])
    for n, m in (("B-P02L", "P02-U"), ("B-MGv1", "A05-FT02"), ("B-FT02+P00L", "C01-U"), ("B-P02L@top", "P02-U__top"), ("B-P02L@side", "P02-U__side")):
        hr = {r["sample_id"]: r["ranking"] for r in read_jsonl(c.p10p / "rankings" / f"{m}.jsonl")}
        checks[f"{n}_equals_phase10aplus_{m}"] = all(r["ranking"] == hr[r["sample_id"]] for r in R[n])
    b0 = resolve_path(c.cfg["phase10b0_dev_dir"]) / "rankings"
    pairs = [("B-R12b", "T01"), ("B-R13", "T02"), ("B-R14", "T03"), ("B-T02", "T04"), ("B-FT02", "T05"), ("B-P02L", "T06"), ("B-MGv1", "T07"),
             ("B-FT02+P00L", "T08"), ("B-FT02+P02G", "T09"), ("B-P00L", "T06-P00"), ("B-P02G", "T06-P02G")]
    for tag, t in (("@top", "__top"), ("@side", "__side")):
        pairs += [(f"B-R12b{tag}", f"T01{t}"), (f"B-R13{tag}", f"T02{t}"), (f"B-R14{tag}", f"T03{t}"), (f"B-T02{tag}", f"T04{t}"),
                  (f"B-FT02{tag}", f"T05{t}"), (f"B-P02L{tag}", f"T06{t}"), (f"B-MGv1{tag}", f"T07{t}")]
    for n, t in pairs:
        hr = {r["sample_id"]: r["ranking"] for r in read_jsonl(b0 / f"{t}.jsonl")}
        checks[f"{n}_equals_phase10b0_dev_{t}"] = all(r["ranking"] == hr[r["sample_id"]] for r in R[n])
    checks["candidate_sets_and_tails_unchanged"] = all(inv)
    specs = {}
    for n, rows in R.items():
        if [r["sample_id"] for r in rows] != c.ids:
            raise SystemExit(f"{n}: rows out of list order")
        p = d / "rankings" / f"{PC.fname(n)}.jsonl"
        write_jsonl(p, rows)
        specs[n] = sha256_file(p)
    np.savez(d / "type_scores.npz", types=np.array(c.types), ids=np.array(c.ids), **TS)
    h1 = c.kb_hash()
    man = {"stage": "p10b1_baselines", "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "ground_truth_read": False, "llm_calls": 0, "vlm_calls": 0, "n_records": len(c.ids), "n_query_images": len(c.qimgs), "t02": tinfo,
           "checks": checks, "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "rankings": specs}
    write_json(d / "rank_manifest.json", man)
    bad = {k: v for k, v in checks.items() if not v}
    print(len(specs), "baseline rankings;", bad or "all regression checks pass")
    return 0 if not bad and h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- match
def match(a) -> int:
    c = PC.Ctx(a)
    arm, ref = a.arm, a.ref
    q = c.query_tokens(arm)
    d = c.out / "match"
    d.mkdir(exist_ok=True)
    f = d / f"S00__{arm}__{ref}.npz"
    qman = {"R00": read_json(c.p10 / "native" / "manifest.json")["query_key"], "R02": read_json(c.p10p / "prep_P02" / "manifest.json")["key"]}
    qkey = qman.get(arm) or read_json(c.out / f"q_{arm}" / "manifest.json")["key"]
    rkey = {"P00": read_json(c.p10 / "native" / "manifest.json")["fingerprint"], "P02": read_json(c.p10p / "prep_P02" / "manifest.json")["key"]}.get(ref)
    if rkey is None:
        rkey = read_json(c.out / f"ref_{ref}" / "manifest.json")["key"]
    key = cache_key({"q": qkey, "r": rkey, "match": MV.MATCH_VERSION, "v": PC.VERSION}, "p10b1_match", spec="S00", arm=arm, ref=ref)
    if f.exists() and read_json(d / f"S00__{arm}__{ref}.json").get("key") == key and not a.force:
        print("cached", f.name)
        return 0
    rs = c.reference_tokens(ref)
    dev = device()
    t0 = time.perf_counter()
    P = PC.s00_full(c, q["tokens"], rs["tok"], int(c.cfg["matching"]["q_chunk"]), int(c.cfg["matching"]["p_chunk"]), dev)
    if dev == "mps":
        import torch
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    np.savez(f, score=P)
    n_pairs = len(c.top_q) * rs["tok"].shape[0] + len(c.side_q) * len(c.upright)
    checks = {}
    if (arm, ref) == ("R00", "P00"):                       # symmetric-NN regression: Phase 10A+ P00 S00
        old = np.load(c.p10p / "prep_P00" / "match_S00.npz")["score"]
        checks["equals_phase10aplus_P00_S00_max_abs_diff"] = float(np.nanmax(np.abs(P - old)))
    if (arm, ref) == ("R02", "P02"):
        old = np.load(c.p10p / "prep_P02" / "match_S00.npz")["score"]
        checks["equals_phase10aplus_P02_S00_max_abs_diff"] = float(np.nanmax(np.abs(P - old)))
    write_json(d / f"S00__{arm}__{ref}.json", {"key": key, "arm": arm, "ref": ref, "created_at": utc_now(), "pairs": n_pairs, "seconds": round(dt, 1),
                                               "ms_per_pair": round(1000 * dt / n_pairs, 4), "memory": PC.mem(), "ground_truth_read": False,
                                               "score_sha256": sha256_file(f), "checks": checks, "device": dev})
    print(arm, ref, n_pairs, "pairs", round(dt, 1), "s", checks)
    return 0


# ---------------------------------------------------------------------------------------------------- rank
def rank(a) -> int:
    c = PC.Ctx(a)
    h0 = c.kb_hash()
    out = c.out / "ranking"
    (out / "rankings").mkdir(parents=True, exist_ok=True)
    R, tinfo = stage1_rows(c)
    base_man = read_json(c.out / "baselines" / "rank_manifest.json")
    if not all(base_man["checks"].values()):
        raise SystemExit("Stage 0 baselines failed their regression checks")
    inv: list = []
    TS: dict[str, np.ndarray] = {}
    refP00 = c.reference_tokens("P00", tokens=False)["pooled"]
    sel = read_json(c.out / "selection.json") if (c.out / "selection.json").exists() else {}
    rsel = sel.get("stage4_localizer")
    present = []
    for arm in PC.QUERY_ARMS:
        mf = c.out / "match" / f"S00__{arm}__P00.npz"
        if not mf.exists():
            continue
        present.append(arm)
        q = c.query_tokens(arm, tokens=False)
        G = view_scores(c, q["pooled"] @ refP00.T)
        L = view_scores(c, np.load(mf)["score"])
        for v, tag in VIEWS:
            R[f"Q-{arm}-G{tag}"], R[f"Q-{arm}-L{tag}"] = c.rows_of(G[v]), c.rows_of(L[v])
            TS[f"Q-{arm}-G{tag}"], TS[f"Q-{arm}-L{tag}"] = G[v], L[v]
            R[f"G1-{arm}{tag}"] = fuse(c, R[f"B-FT02{tag}"], G[v], inv)
            R[f"G2-{arm}{tag}"] = fuse(c, R[f"B-FT02{tag}"], L[v], inv)
    for v, tag in VIEWS:
        R[f"G0{tag}"] = R[f"B-FT02{tag}"]
    # ---- Stage 4 (reference-side ablation), only for the localizer chosen by the pre-registered rule
    s4 = {}
    if rsel:
        refR = c.reference_tokens(rsel, tokens=False)["pooled"]
        refP02 = c.reference_tokens("P02", tokens=False)["pooled"]
        qR00, qR, qP02 = (c.query_tokens(x, tokens=False)["pooled"] for x in ("R00", rsel, "R02"))
        spec = {"A00": (qR00, refP00, f"S00__R00__P00"), "A01": (qR, refP00, f"S00__{rsel}__P00"), "A02": (qR00, refR, f"S00__R00__{rsel}"),
                "A03": (qR, refR, f"S00__{rsel}__{rsel}"), "A04": (qP02, refP02, None)}
        for aid, (qp, rp, mname) in spec.items():
            mf = (c.p10p / "prep_P02" / "match_S00.npz") if mname is None else (c.out / "match" / f"{mname}.npz")
            if not mf.exists():
                continue
            s4[aid] = True
            G = view_scores(c, qp @ rp.T)
            L = view_scores(c, np.load(mf)["score"])
            for v, tag in VIEWS:
                R[f"{aid}-G{tag}"], R[f"{aid}-L{tag}"] = c.rows_of(G[v]), c.rows_of(L[v])
                TS[f"{aid}-G{tag}"], TS[f"{aid}-L{tag}"] = G[v], L[v]
                R[f"{aid}-FG{tag}"] = fuse(c, R[f"B-FT02{tag}"], G[v], inv)
                R[f"{aid}-FL{tag}"] = fuse(c, R[f"B-FT02{tag}"], L[v], inv)
    # ---- GT-free checks
    checks = {"candidate_sets_and_tails_unchanged": all(inv) if inv else True}
    bz = c.out / "baselines" / "rankings"
    for n in ("B-FT02", "B-FT02@top", "B-FT02@side"):
        hr = {r["sample_id"]: r["ranking"] for r in read_jsonl(bz / f"{PC.fname(n)}.jsonl")}
        checks[f"{n}_equals_stage0"] = all(r["ranking"] == hr[r["sample_id"]] for r in R[n])
    if "R00" in present:
        z = np.load(c.out / "baselines" / "type_scores.npz")
        checks["Q-R00-L_equals_B-P00L_scores"] = all(float(np.abs(TS[f"Q-R00-L{t}"] - z[f"B-P00L{t}"]).max()) <= 1e-6 for _, t in VIEWS)
        checks["G2-R00_equals_B-FT02+P00L"] = all(r["ranking"] == h["ranking"] for t in ("", "@top", "@side")
                                                  for r, h in zip(R[f"G2-R00{t}"], read_jsonl(bz / f"{PC.fname('B-FT02+P00L' + t)}.jsonl")))
        r12 = {r["sample_id"]: r["ranking"] for r in read_jsonl(bz / "B-R12b__top.jsonl")}
        checks["Q-R00-G@top_rankings_equal_B-R12b@top_share"] = round(float(np.mean([r["ranking"] == r12[r["sample_id"]] for r in R["Q-R00-G@top"]])), 4)
    if s4.get("A04"):
        for t in ("", "@top", "@side"):
            hr = {r["sample_id"]: r["ranking"] for r in read_jsonl(bz / f"{PC.fname('B-MGv1' + t)}.jsonl")}
            checks[f"A04-FL{t}_equals_SurgIR-MG-v1"] = all(r["ranking"] == hr[r["sample_id"]] for r in R[f"A04-FL{t}"])
    specs = {}
    for n, rows in R.items():
        if [r["sample_id"] for r in rows] != c.ids:
            raise SystemExit(f"{n}: rows out of list order")
        p = out / "rankings" / f"{PC.fname(n)}.jsonl"
        write_jsonl(p, rows)
        specs[n] = sha256_file(p)
    np.savez(out / "type_scores.npz", types=np.array(c.types), ids=np.array(c.ids), **TS)
    h1 = c.kb_hash()
    man = {"stage": "p10b1_rank", "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "ground_truth_read": False, "llm_calls": 0, "vlm_calls": 0, "query_arms": present, "stage4_localizer": rsel, "stage4_arms": sorted(s4),
           "t02": tinfo, "checks": checks, "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "rankings": specs,
           "rankings_sha256_of_manifest": hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(specs.items())).encode()).hexdigest()}
    write_json(out / "rank_manifest.json", man)
    bad = {k: v for k, v in checks.items() if v is False}
    print(len(specs), "rankings; arms", present, "stage4", sorted(s4), bad or "all checks pass", {k: v for k, v in checks.items() if not isinstance(v, bool)})
    return 0 if not bad and h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- timing
def timing(a) -> int:
    """Per topCam query image (first 10 dev topCam images, Mac MPS, medians): localization, original-image encoding, ROI
    encoding (pooled + tokens in one pass), global retrieval, full 94-type and F-T02 Top-10-only S00 matching, final RRF."""
    LZ = PC.script("run_phase10b1_localization")
    c = PC.Ctx(a)
    import torch
    dev = device()
    arm = a.arm
    e, pe = LZ.load_encoder(c)
    ip = e.processor.image_processor
    rs = c.reference_tokens("P00")
    Ptok = np.asarray(rs["tok"])
    seg = None
    if arm == "R05":
        from surgir_bench.local_visual_matching.localization import generic_segmentation as GS
        seg = GS.SamLocalizer(device=dev, model=c.cfg["localization"]["R05"]["model"], cfg=c.cfg["localization"]["R05"]["select"])
    ft = {r["sample_id"]: r["ranking"] for r in read_jsonl(c.out / "baselines" / "rankings" / "B-FT02__top.jsonl")}
    sel = list(c.top_q[:10])
    rec_of = {q: c.ids[c.top_rows.index(q)] for q in sel}
    T = {k: [] for k in ("localize", "encode_original", "encode_roi", "global", "local_full94", "local_top10", "rrf")}
    for qi in sel:
        m = c.qimgs[qi]
        im = PC.IN.load_query_image(c.data_root, m)
        t0 = time.perf_counter()
        px0 = LZ.plan_pixels(ip, im, [0, 0, im.width, im.height])
        pooled0, tok0 = LZ.ENG.encode_pixels(pe, [px0])
        if dev == "mps":
            torch.mps.synchronize()
        T["encode_original"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        r = LZ.localize_one(c, arm, qi, im, tok0[0], seg)
        T["localize"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        if arm == "R00":
            pooled, tok = pooled0, tok0
        else:
            pooled, tok = LZ.ENG.encode_pixels(pe, [LZ.plan_pixels(ip, im, r["bbox_xyxy"])])
            if dev == "mps":
                torch.mps.synchronize()
        T["encode_roi"].append(time.perf_counter() - t0 if arm != "R00" else 0.0)
        t0 = time.perf_counter()
        views.r12b_view(pooled, rs["pooled"], c.angles, c.ref_types, c.types, PC.PROTO["topCam"])
        T["global"].append(time.perf_counter() - t0)
        ust = PC.uniform_store
        t0 = time.perf_counter()
        MV.match_variants(torch, dev, tok, Ptok, ust(1), ust(Ptok.shape[0]), ["S00"], 0.0, 0.0, True, 1, 64, diag=False)
        if dev == "mps":
            torch.mps.synchronize()
        T["local_full94"].append(time.perf_counter() - t0)
        cand = set(ft[rec_of[qi]][:10])
        refs = np.nonzero(np.isin(np.array(c.ref_types), list(cand)))[0]
        cols = (refs[:, None] * c.n_ang + np.arange(c.n_ang)[None, :]).reshape(-1)
        t0 = time.perf_counter()
        MV.match_variants(torch, dev, tok, Ptok[cols], ust(1), ust(len(cols)), ["S00"], 0.0, 0.0, True, 1, 64, diag=False)
        if dev == "mps":
            torch.mps.synchronize()
        T["local_top10"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        CA.rrf_topk(ft[rec_of[qi]], {t: float(j) for j, t in enumerate(ft[rec_of[qi]][:10])})
        T["rrf"].append(time.perf_counter() - t0)
    med = {k: round(float(np.median(v)), 4) for k, v in T.items()}
    med["total_top10_path_s"] = round(sum(med[k] for k in ("encode_original", "localize", "encode_roi", "global", "local_top10", "rrf")), 4)
    res = {"arm": arm, "device": dev, "images": len(sel), "created_at": utc_now(), "median_s": med, "memory": PC.mem(),
           "note": "per topCam image; encode_original = the full-image SigLIP2 pass that stage 1 (and R04) needs; F-T02 stage-1 scoring itself not included"}
    (c.out / "timing").mkdir(exist_ok=True)
    write_json(c.out / "timing" / f"{arm}.json", res)
    print(res)
    if seg is not None:
        seg.release()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["baselines", "match", "rank", "timing"])
    ap.add_argument("--arm", default="R00")
    ap.add_argument("--ref", default="P00")
    ap.add_argument("--force", action="store_true")
    PC.add_paths(ap)
    a = ap.parse_args()
    return {"baselines": baselines, "match": match, "rank": rank, "timing": timing}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())

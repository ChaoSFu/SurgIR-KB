#!/usr/bin/env python3
"""Phase 10B.0 inference side (docs/phase10b0_frozen_test_protocol.md): the frozen SurgIR-MG-v1 (= Phase 10A+ A05-FT02)
on the registered test_v2 list (and on dev_v2 for the regression gate). Never reads GT.

  python scripts/run_phase10b0_test.py audit
  python scripts/run_phase10b0_test.py encode --split dev|test --prep P02|P00     # query patch tokens (deduplicated images)
  python scripts/run_phase10b0_test.py match  --split dev|test --prep P02|P00     # S00 against the frozen reference tokens
  python scripts/run_phase10b0_test.py rank   --split dev|test                    # T01-T09 + single-view arms, sha256 manifest
  python scripts/run_phase10b0_test.py timing

Code path reused, not re-implemented: frozen R12b / R13 / R14 (retrieval/views.py), Phase 8 T02 texts + their cached SigLIP2
embeddings and F-T02 fusion (scoring.text_scores, retrieval_mg.rrf), Phase 10A+ P02 preprocessing (preprocessing.py through
phase10aplus_engine.image_info / encode_pixels), S00 matching (matching_v2), R12b aggregation (aggregation.record_scores) and the
nested Top-10 RRF (candidates.rrf_topk). The Phase 10A+ development scripts keep their dev-only guards; this runner accepts
only the two registered lists (sha256 / name / size checked).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file,  # noqa: E402
                                 sha256_text, stable_hash, utc_now, write_json, write_jsonl)
from surgir_bench.knowledge_utilization import VERSION as KU_VERSION  # noqa: E402
from surgir_bench.knowledge_utilization import scoring as S  # noqa: E402
from surgir_bench.local_visual_matching import aggregation as AG  # noqa: E402
from surgir_bench.local_visual_matching import candidates as CA  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching import matching_v2 as MV  # noqa: E402
from surgir_bench.local_visual_matching import preprocessing as PP  # noqa: E402
from surgir_bench.local_visual_matching.patch_cache import cache_key  # noqa: E402
from surgir_bench.retrieval import diag, stage2, views  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402

CONFIG = "configs/phase10b0_frozen_test.yaml"
VERSION = "p10b0_v1"
GRID = 24
PROTO = {"topCam": views.UFG_VIEW_PROTOCOL["topCam"], "sideView": views.UFG_VIEW_PROTOCOL["sideView"]}


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ENG = _script("phase10aplus_engine")            # image_info / encode_pixels: the exact Phase 10A+ P02 code
MG = _script("retrieval_mg")                    # rrf: the exact Phase 8 F-arm fusion


def fname(n: str) -> str:
    return n.replace("@", "__").replace("#", "_only_")


def mem():
    return {"rss_max_GiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30), 3)}


# ---------------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, a, split: str | None = None):
        self.a = a
        self.cfg = load_yaml(resolve_path(CONFIG))
        self.plus = load_yaml(resolve_path(self.cfg["plus_config"]))
        self.split = split or getattr(a, "split", "test")
        self.ids, self.sl_path = load_split(self.cfg, self.split)
        self.kb = resolve_path(a.kb_root)
        self.bench = resolve_path(a.benchmark_root)
        self.data_root = resolve_path(a.dataset_root)
        self.assets = F.load_assets(self.kb, own_cache=None)
        self.types, self.ref_types, self.angles = self.assets["types"], self.assets["ref_types"], self.assets["angles"]
        self.reps = self.assets["fkb"].reps
        self.n_ang = len(self.angles)
        self.a0 = self.angles.index(0)
        self.upright = np.arange(self.a0, len(self.reps) * self.n_ang, self.n_ang)
        self.qidx = IN.query_index(self.bench / "questions.jsonl", self.ids)
        self.qimgs = self.qidx["images"]
        self.top_rows, self.side_rows = self.qidx["top_rows"], self.qidx["side_rows"]
        self.top_q = np.array([i for i, m in enumerate(self.qimgs) if m["view"] == "topCam"])
        self.side_q = np.array([i for i, m in enumerate(self.qimgs) if m["view"] == "sideView"])
        self.out = resolve_path(self.cfg["out_dir"]) / self.split
        self.out.mkdir(parents=True, exist_ok=True)
        self.p10 = resolve_path(self.cfg["phase10a_dir"])
        self.p10p = resolve_path(self.cfg["phase10aplus_dir"])

    def kb_hash(self):
        if str(self.kb / "src") not in sys.path:
            sys.path.insert(0, str(self.kb / "src"))
        from surgir_kb.kb_v2.registry import kb_v1_hash
        return kb_v1_hash(self.kb / "data")


def load_split(cfg: dict, which: str) -> tuple[list[str], Path]:
    """Only the two registered lists; test_v2 by sha256 / name / size, dev_v2 by name / size."""
    if which not in cfg["splits"]:
        raise SystemExit(f"unknown split {which!r}: only {sorted(cfg['splits'])} are registered")
    s = cfg["splits"][which]
    p = resolve_path(s["path"])
    sl = read_json(p)
    if not isinstance(sl, dict) or sl.get("name") != s["name"]:
        raise SystemExit(f"{p} is not the registered {s['name']} list")
    if "sha256" in s and sha256_file(p) != s["sha256"]:
        raise SystemExit(f"{p} differs from the frozen {s['name']} list (sha256)")
    ids = list(sl["sample_ids"])
    if len(ids) != s["n"] or len(set(ids)) != len(ids):
        raise SystemExit(f"{s['name']}: {len(ids)} ids, expected {s['n']} distinct")
    return ids, p


# ---------------------------------------------------------------------------------------------------- frozen stage 1
def global_query_features(c: Ctx) -> dict[str, np.ndarray]:
    cache = F.FeatureCache(None, [resolve_path(c.cfg["query_features"][c.split])])
    qsha = read_json(c.bench / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
    sig = c.assets["siglip2_cfg"]
    return {v: cache.get(f"siglip2_q_{v}", {"encoder": "siglip2", "cfg": sig, "ids": c.ids, "q": qsha, "view": v})[0] for v in IN.VIEWS}


def t02_arm(c: Ctx) -> tuple[dict, dict, dict]:
    """The Phase 8 T02 texts and their cached embeddings (exact cache key of phase8_rank.py)."""
    p8 = resolve_path(c.cfg["phase8"]["dir"])
    T = read_json(p8 / "texts.json")
    uniq = sorted({s.lower() for arm in T.values() for v in arm.values() for s in v})
    from surgir_bench.retrieval.encoders import make_encoder
    sig = c.assets["siglip2_cfg"]
    key = stable_hash({"encoder": "siglip2", "cfg": sig, "texts": sha256_text("\n".join(uniq)), "v": KU_VERSION,
                       "text_preprocess": make_encoder("siglip2", sig).TEXT_PREPROCESS})[:16]
    if key != c.cfg["phase8"]["text_cache_key"]:
        raise SystemExit(f"Phase 8 text cache key {key} differs from the frozen one")
    f = p8 / "_cache" / f"siglip2_phase8_texts_{key}.npz"
    V = np.load(f)["V"]
    if V.shape[0] != len(uniq):
        raise SystemExit("Phase 8 text cache does not match its texts")
    arm = {"agg": "mean_embedding", "texts": T[c.cfg["phase8"]["text_arm"]]}
    return arm, dict(zip(uniq, V)), {"key": key, "npz_sha256": sha256_file(f), "texts": len(uniq), "t02_texts": sum(len(v) for v in arm["texts"].values())}


def rows_of(scores: np.ndarray, c: Ctx) -> list[dict]:
    return [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in diag.rankings(scores, c.types, c.ids)]


def rrf_rows(a_rows: list[dict], b_rows: list[dict], c: Ctx) -> list[dict]:
    k = int(c.cfg["phase8"]["rrf_k"])
    sc = np.stack([MG.rrf(x["ranking"], y["ranking"], c.types, k) for x, y in zip(a_rows, b_rows)])
    return rows_of(sc, c)


# ---------------------------------------------------------------------------------------------------- encode
def load_encoder(c: Ctx):
    from surgir_bench.local_visual_matching.patch_encoder import PatchEncoder
    from surgir_bench.retrieval.encoders import make_encoder
    sig, _, _ = F.siglip2_config(c.cfg["encoder_settings"])
    e = make_encoder("siglip2", sig).load()
    return e, PatchEncoder(e, 384, batch_size=8)


def encode(a) -> int:
    c = Ctx(a)
    prep = a.prep
    if prep not in ("P00", "P02"):
        raise SystemExit("only P02 (SurgIR-MG-v1) and P00 (ablation T08) are frozen for this run")
    d = c.out / f"prep_{prep}"
    d.mkdir(parents=True, exist_ok=True)
    e, pe = load_encoder(c)
    ip = e.processor.image_processor
    fp = {"version": VERSION, "encoder": pe.identity(), "prep": prep, "prep_version": PP.PREP_VERSION,
          "roi": c.plus["preprocessing"]["safe_roi"], "fg": c.plus["foreground"]}
    key = cache_key(fp, "p10b0_query", images=[(m["view"], m["sha256"]) for m in c.qimgs])
    if (d / "manifest.json").exists() and read_json(d / "manifest.json").get("key") == key and (d / "query_tokens.npy").exists() and not a.force:
        print("cached", key)
        return 0
    h0 = c.kb_hash()
    rows, metas, px = [], [], []
    t0 = time.perf_counter()
    for m in c.qimgs:
        im = IN.load_query_image(c.data_root, m)
        row, meta, pl = ENG.image_info(im, prep, "query", m["view"], None, c.plus)
        rows.append(row)
        metas.append({"view": m["view"], "sha256": m["sha256"], **meta})
        px.append(PP.pixel_values(ip, im, pl))
    t_prep = time.perf_counter() - t0
    t0 = time.perf_counter()
    pooled, tokens = ENG.encode_pixels(pe, px)
    if str(e.dev).startswith("mps"):
        e.torch.mps.synchronize()
    t_enc = time.perf_counter() - t0
    np.save(d / "query_tokens.npy", tokens)
    np.save(d / "query_pooled.npy", pooled)
    Q = ENG.stack_rows(rows)
    np.savez(d / "info.npz", **{f"q_{k}": v for k, v in Q.items()})
    write_json(d / "info.json", {"key": key, "queries": metas})
    h1 = c.kb_hash()
    write_json(d / "manifest.json", {"stage": "p10b0_encode", "split": c.split, "prep": prep, "key": key, "fingerprint": fp, "created_at": utc_now(),
                                     "ground_truth_read": False, "n_query_images": len(c.qimgs), "n_records": len(c.ids),
                                     "timing": {"prep_s_per_image": round(t_prep / len(c.qimgs), 4), "encode_s_per_image": round(t_enc / len(c.qimgs), 4)},
                                     "crop_fallbacks": sum(m["plan"]["crop_status"].startswith("fallback") for m in metas),
                                     "tokens_sha256": sha256_file(d / "query_tokens.npy"), "memory": mem(),
                                     "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}})
    print(c.split, prep, len(c.qimgs), "query images encoded", round(t_enc, 1), "s")
    if h0 != h1:
        raise SystemExit("KB v1 hash changed")
    return 0


# ---------------------------------------------------------------------------------------------------- references
def reference_store(c: Ctx, prep: str) -> dict:
    """Frozen reference tokens / pooled / info: P00 from the Phase 10A native cache, P02 from the Phase 10A+ cache."""
    info = np.load(c.p10p / f"prep_{prep}" / "info.npz")
    r = {k[2:]: info[k] for k in info.files if k.startswith("r_")}
    if prep == "P00":
        files = sorted(f for f in (c.p10 / "native" / "ref_tokens").glob("tokens_*.npy") if not f.name.endswith(".pooled.npy"))
        tok = np.concatenate([np.load(f) for f in files])
        pooled = np.load(c.p10 / "native" / "pairs.npz")["ref_pooled"]
    else:
        tok = np.load(c.p10p / f"prep_{prep}" / "ref_tokens.npy", mmap_mode="r")
        pooled = np.load(c.p10p / f"prep_{prep}" / "ref_pooled.npy")
    if tok.shape[0] != len(c.reps) * c.n_ang:
        raise SystemExit("reference token rows do not match 373 x 4")
    return {"tok": tok, "pooled": pooled, "info": r}


def match(a) -> int:
    c = Ctx(a)
    import torch
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    prep = a.prep
    d = c.out / f"prep_{prep}"
    man = read_json(d / "manifest.json")
    mkey = cache_key({"q": man["key"], "prep": prep, "match": MV.MATCH_VERSION}, "p10b0_match", spec="S00")
    if (d / "match_S00.npz").exists() and read_json(d / "match_manifest.json").get("key") == mkey and not a.force:
        print("cached", mkey)
        return 0
    Qtok = np.load(d / "query_tokens.npy")
    qi = np.load(d / "info.npz")
    q = {k[2:]: qi[k] for k in qi.files}
    ref = reference_store(c, prep)
    qc, pc = int(c.cfg["matching"]["q_chunk"]), int(c.cfg["matching"]["p_chunk"])
    lam_bg, lam_geo = c.plus["foreground"]["bg_lambda"], c.plus["geometry"]["lambda_geo"]
    t0 = time.perf_counter()
    top = MV.match_variants(torch, dev, Qtok[c.top_q], ref["tok"], {k: v[c.top_q] for k, v in q.items()}, ref["info"], ["S00"], lam_bg, lam_geo,
                            True, qc, pc, diag=False)
    up = c.upright
    side = MV.match_variants(torch, dev, Qtok[c.side_q], np.asarray(ref["tok"][up]), {k: v[c.side_q] for k, v in q.items()},
                             {k: v[up] for k, v in ref["info"].items()}, ["S00"], lam_bg, lam_geo, False, qc, pc, diag=False)
    if dev == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    full = np.full((len(c.qimgs), ref["tok"].shape[0]), np.nan)
    full[c.top_q] = top["S00"]
    full[np.ix_(c.side_q, up)] = side["S00"]
    np.savez(d / "match_S00.npz", score=full)
    n_pairs = len(c.top_q) * ref["tok"].shape[0] + len(c.side_q) * len(up)
    write_json(d / "match_manifest.json", {"key": mkey, "spec": "S00", "created_at": utc_now(), "pairs": n_pairs, "seconds": round(dt, 1),
                                           "ms_per_pair": round(1000 * dt / n_pairs, 4), "memory": mem(), "ground_truth_read": False,
                                           "score_sha256": sha256_file(d / "match_S00.npz")})
    print(c.split, prep, n_pairs, "pairs", round(dt, 1), "s")
    return 0


# ---------------------------------------------------------------------------------------------------- rank
def rank(a) -> int:
    c = Ctx(a)
    h0 = c.kb_hash()
    out = c.out
    (out / "rankings").mkdir(exist_ok=True)
    R: dict[str, list[dict]] = {}
    TS: dict[str, np.ndarray] = {}
    checks: dict[str, bool] = {}
    inv = []
    Qg = global_query_features(c)
    Rref = c.assets["R"]
    arm, E, tinfo = t02_arm(c)

    # ---- stage 1, dual view (frozen)
    s12 = views.r12b_scores([Qg["topCam"], Qg["sideView"]], [PROTO["topCam"], PROTO["sideView"]], Rref, c.angles, c.ref_types, c.types)
    s13 = views.r13_scores([Qg["topCam"], Qg["sideView"]], c.assets["T0"])
    r12, r13 = rows_of(s12, c), rows_of(s13, c)
    R["T01"], R["T02"] = r12, r13
    R["T03"] = [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in views.r14_rows(diag.rankings(s12, c.types, c.ids), diag.rankings(s13, c.types, c.ids), c.types)]
    st02 = S.text_scores([Qg["topCam"], Qg["sideView"]], E, c.types, arm)
    R["T04"] = rows_of(st02, c)
    R["T05"] = rrf_rows(R["T01"], R["T04"], c)

    # ---- local scores (P02, P00) and the P02 pooled global
    loc = {}
    for prep in ("P02", "P00"):
        f = out / f"prep_{prep}" / "match_S00.npz"
        if f.exists():
            P = np.load(f)["score"]
            loc[prep] = AG.record_scores(P, P, c.top_rows, c.side_rows, c.angles, c.ref_types, c.types)
    if (out / "prep_P02" / "query_pooled.npy").exists():
        Gp = np.load(out / "prep_P02" / "query_pooled.npy") @ np.load(c.p10p / "prep_P02" / "ref_pooled.npy").T
        loc["P02G"] = AG.record_scores(Gp, Gp, c.top_rows, c.side_rows, c.angles, c.ref_types, c.types)

    def fuse(gen_rows, score_mat):
        rows = []
        for i, r in enumerate(gen_rows):
            new = CA.rrf_topk(r["ranking"], dict(zip(c.types, score_mat[i])), int(c.cfg["candidates"]["top_k"]), int(c.cfg["candidates"]["rrf_k"]))
            inv.append(set(new[:10]) == set(r["ranking"][:10]) and new[10:] == r["ranking"][10:])
            rows.append({"sample_id": r["sample_id"], "ranking": new})
        return rows

    if "P02" in loc:
        R["T06"] = rows_of(loc["P02"]["dual"], c)
        R["T07"] = fuse(R["T05"], loc["P02"]["dual"])
        for v in ("dual", "top", "side"):
            TS[f"P02_local__{v}"] = loc["P02"][v]
    if "P00" in loc:
        R["T06-P00"] = rows_of(loc["P00"]["dual"], c)
        R["T08"] = fuse(R["T05"], loc["P00"]["dual"])
        TS["P00_local__dual"] = loc["P00"]["dual"]
    if "P02G" in loc:
        R["T06-P02G"] = rows_of(loc["P02G"]["dual"], c)
        R["T09"] = fuse(R["T05"], loc["P02G"]["dual"])
        TS["P02_global__dual"] = loc["P02G"]["dual"]

    # ---- single-view pipelines (every stage restarted on one view)
    for v, tag, lv in (("topCam", "top", "top"), ("sideView", "side", "side")):
        s12v = views.r12b_view(Qg[v], Rref, c.angles, c.ref_types, c.types, PROTO[v])
        s13v = Qg[v] @ c.assets["T0"].T
        R[f"T01@{tag}"] = rows_of(s12v, c)
        R[f"T02@{tag}"] = rows_of(s13v, c)
        R[f"T03@{tag}"] = [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in views.r14_rows(diag.rankings(s12v, c.types, c.ids), diag.rankings(s13v, c.types, c.ids), c.types)]
        R[f"T04@{tag}"] = rows_of(S.text_scores([Qg[v]], E, c.types, arm), c)
        R[f"T05@{tag}"] = rrf_rows(R[f"T01@{tag}"], R[f"T04@{tag}"], c)
        if "P02" in loc:
            R[f"T06@{tag}"] = rows_of(loc["P02"][lv], c)
            R[f"T07@{tag}"] = fuse(R[f"T05@{tag}"], loc["P02"][lv])

    # ---- reproduction checks (GT-free)
    if c.split == "test":
        hist = resolve_path(c.cfg["historical"]["bp1_rankings"])
        for t, b in (("T01", "B13"), ("T02", "B14"), ("T03", "B15")):
            hr = {r["sample_id"]: r["ranking"] for r in read_jsonl(hist / b / "rankings.jsonl")}
            checks[f"{t}_equals_historical_{b}"] = all(r["ranking"] == hr[r["sample_id"]] for r in R[t])
    else:
        fr = {m: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path("retrieval/diag_dev_v2") / m / "rankings.jsonl")} for m in ("R12b", "R13", "R14")}
        for t, m in (("T01", "R12b"), ("T02", "R13"), ("T03", "R14")):
            checks[f"{t}_equals_frozen_{m}"] = all(r["ranking"] == fr[m][r["sample_id"]] for r in R[t])
        p8 = resolve_path(c.cfg["phase8"]["dir"]) / "rankings"
        for t, m in (("T04", "T02"), ("T05", "F-T02")):
            hr = {r["sample_id"]: r["ranking"] for r in read_jsonl(p8 / f"{m}.jsonl")}
            checks[f"{t}_equals_phase8_{m}"] = all(r["ranking"] == hr[r["sample_id"]] for r in R[t])
        pr = c.p10p / "rankings"
        for t, m in (("T06", "P02-U"), ("T07", "A05-FT02"), ("T08", "C01-U"), ("T06@top", "P02-U__top"), ("T06@side", "P02-U__side")):
            if t in R:
                hr = {r["sample_id"]: r["ranking"] for r in read_jsonl(pr / f"{m}.jsonl")}
                checks[f"{t}_equals_phase10aplus_{m}"] = all(r["ranking"] == hr[r["sample_id"]] for r in R[t])
        if "P02" in loc:
            z = np.load(c.p10p / "type_scores.npz")
            checks["P02_local_scores_max_abs_diff_le_1e-6"] = float(np.abs(loc["P02"]["dual"] - z["P02-U__dual"]).max()) <= 1e-6
            q_new = np.load(out / "prep_P02" / "query_tokens.npy")
            q_old = np.load(c.p10p / "prep_P02" / "query_tokens.npy")
            checks["P02_query_tokens_equal_phase10aplus"] = bool(np.array_equal(q_new, q_old))
    checks["candidate_sets_and_tails_unchanged"] = all(inv) if inv else True
    for n, rows in R.items():
        if [r["sample_id"] for r in rows] != c.ids:
            raise SystemExit(f"{n}: rows out of list order")
    specs = {}
    for n, rows in R.items():
        p = out / "rankings" / f"{fname(n)}.jsonl"
        write_jsonl(p, rows)
        specs[n] = sha256_file(p)
    np.savez(out / "type_scores.npz", types=np.array(c.types), ids=np.array(c.ids), **TS)
    h1 = c.kb_hash()
    man = {"stage": "p10b0_rank", "split": c.split, "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "ground_truth_read": False, "vlm_calls": 0, "llm_calls": 0, "n_records": len(c.ids), "n_query_images": len(c.qimgs),
           "n_unique_image_pairs": len({(c.qimgs[t]["sha256"], c.qimgs[s]["sha256"]) for t, s in zip(c.top_rows, c.side_rows)}),
           "type_space": len(c.types), "sample_list": {"path": str(c.cfg["splits"][c.split]["path"]), "sha256": sha256_file(c.sl_path)},
           "t02": tinfo, "checks": checks, "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "rankings": specs,
           "rankings_sha256_of_manifest": hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(specs.items())).encode()).hexdigest()}
    write_json(out / "rank_manifest.json", man)
    bad = {k: v for k, v in checks.items() if not v}
    print(c.split, len(specs), "rankings;", bad or "all checks pass")
    if h0 != h1:
        raise SystemExit("KB v1 hash changed")
    if bad:
        raise SystemExit(f"rank checks failed: {bad}")
    return 0


# ---------------------------------------------------------------------------------------------------- audit
def audit(a) -> int:
    """Frozen assets, the test manifest and the reference caches (sha256 + re-encoding a fixed sample of P02 references)."""
    c = Ctx(a, "test")
    h0 = c.kb_hash()
    res = {"stage": "p10b0_audit", "created_at": utc_now(), "ground_truth_read": False, "git": {k: v for k, v in git_info().items() if k != "dirty_files"}}
    ident = c.assets["identity"]
    a10 = read_json(c.p10 / "audit" / "audit.json")["fingerprints"]
    checks = {"kb_v1_equals_phase10a": h0["sha256"] == a10["kb_v1"]["sha256"],
              "fineg_kb_v1_equals_phase10a": ident["fineg_kb"]["content_hash"] == a10["fineg_kb_v1"]["content_hash"],
              "r12b_reference_cache_key": ident["reference_features"]["key"] == a10["r12b_reference_cache"]["key"],
              "r13_text_cache_key": ident["type_text_features"]["key"] == a10["r13_text_cache"]["key"]}
    sm = read_json(resolve_path("benchmark/splits/splits_v2_seed42_manifest.json"))
    tm = sm["files"]["test"]                    # make_splits.py: sha256 of the newline-joined sample ids
    checks["test_list_matches_split_manifest"] = tm["sample_ids_sha256"] == sha256_text("\n".join(c.ids)) and tm["n"] == len(c.ids)
    cm = read_json(resolve_path("retrieval/confirm_test_v2/manifest.json"))
    checks["test_list_matches_confirmation_run"] = cm["sample_list"]["sha256"] == c.cfg["splits"]["test"]["sha256"]
    res["test"] = {"records": len(c.ids), "query_images": len(c.qimgs), "topCam_images": len(c.top_q), "sideView_images": len(c.side_q),
                   "unique_image_pairs": len({(c.qimgs[t]["sha256"], c.qimgs[s]["sha256"]) for t, s in zip(c.top_rows, c.side_rows)}),
                   "split_manifest_counts": sm.get("counts")}
    # reference caches
    rp = c.p10p / "prep_P02"
    res["p02_reference_cache"] = {"ref_tokens_sha256": sha256_file(rp / "ref_tokens.npy"), "ref_pooled_sha256": sha256_file(rp / "ref_pooled.npy"),
                                  "info_sha256": sha256_file(rp / "info.npz"), "manifest_key": read_json(rp / "manifest.json")["key"]}
    e, pe = load_encoder(c)
    ip = e.processor.image_processor
    tok = np.load(rp / "ref_tokens.npy", mmap_mode="r")
    pooled = np.load(rp / "ref_pooled.npy")
    info = read_json(rp / "info.json")["references"]
    sel = [i for i, r in enumerate(info) if r["plan"]["crop_status"] == "ok"][:8] + [i for i, r in enumerate(info) if r["plan"]["crop_status"] != "ok"][:8]
    px = []
    for i in sel:
        ri, ai = divmod(i, c.n_ang)
        r = c.reps[ri]
        im = stage2.rotate(IN.load_reference(c.assets["fkb"], r), c.angles[ai])
        _, _, pl = ENG.image_info(im, "P02", "reference", None, r.get("modality"), c.plus)
        px.append(PP.pixel_values(ip, im, pl))
    pl_, tk_ = ENG.encode_pixels(pe, px)
    d_tok = float(np.abs(tk_ - np.asarray(tok[sel])).max())
    d_pool = float(np.abs(pl_ - pooled[sel]).max())
    res["p02_reference_reencode"] = {"images": len(sel), "cropped": 8, "max_abs_token_diff": d_tok, "max_abs_pooled_diff": d_pool}
    checks["p02_reference_cache_reencodes_within_1e-5"] = d_tok <= 1e-5 and d_pool <= 1e-5
    h1 = c.kb_hash()
    checks["kb_v1_unchanged"] = h0 == h1
    res.update(checks=checks, kb_v1_hash={"before": h0, "after": h1}, fineg_kb=ident["fineg_kb"], reference_features=ident["reference_features"],
               type_text_features=ident["type_text_features"])
    out = resolve_path(c.cfg["out_dir"]) / "audit"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "audit.json", res)
    print(res["test"], res["p02_reference_reencode"], {k: v for k, v in checks.items() if not v} or "all audit checks pass")
    return 0 if all(checks.values()) else 1


# ---------------------------------------------------------------------------------------------------- timing
def timing(a) -> int:
    """Per-record latency on the first 10 test records (Mac MPS): P02 preprocessing + encoding of the two query images,
    stage-1 scoring (cached global features; T02 text scores; F-T02 fusion), full 94-type and Top-10-only local matching, final RRF."""
    c = Ctx(a, "test")
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    e, pe = load_encoder(c)
    ip = e.processor.image_processor
    ref = reference_store(c, "P02")
    Ptok = np.asarray(ref["tok"])
    arm, E, _ = t02_arm(c)
    Qg = global_query_features(c)
    lam_bg, lam_geo = c.plus["foreground"]["bg_lambda"], c.plus["geometry"]["lambda_geo"]
    sel = list(range(10))
    res = {"records": [c.ids[i] for i in sel], "device": dev, "created_at": utc_now()}
    t_pre, t_enc, t_s1, t_full, t_top, t_rrf = [], [], [], [], [], []
    for i in sel:
        ims = [IN.load_query_image(c.data_root, c.qimgs[c.top_rows[i]]), IN.load_query_image(c.data_root, c.qimgs[c.side_rows[i]])]
        t0 = time.perf_counter()
        infos, px = [], []
        for im, v in zip(ims, IN.VIEWS):
            row, _, pl = ENG.image_info(im, "P02", "query", v, None, c.plus)
            infos.append(row)
            px.append(PP.pixel_values(ip, im, pl))
        t_pre.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        pooled, tok = ENG.encode_pixels(pe, px)
        if dev == "mps":
            torch.mps.synchronize()
        t_enc.append(time.perf_counter() - t0)
        q = ENG.stack_rows(infos)
        t0 = time.perf_counter()
        qs = [Qg["topCam"][[i]], Qg["sideView"][[i]]]
        s12 = views.r12b_scores(qs, [PROTO["topCam"], PROTO["sideView"]], c.assets["R"], c.angles, c.ref_types, c.types)
        st = S.text_scores(qs, E, c.types, arm)
        o12 = diag.order(s12[0], c.types)
        ot = diag.order(st[0], c.types)
        ft = diag.order(MG.rrf(o12, ot, c.types, 60), c.types)
        t_s1.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        MV.match_variants(torch, dev, tok[[0]], Ptok, {k: v[[0]] for k, v in q.items()}, ref["info"], ["S00"], lam_bg, lam_geo, True, 1, 64, diag=False)
        up = c.upright
        MV.match_variants(torch, dev, tok[[1]], Ptok[up], {k: v[[1]] for k, v in q.items()}, {k: v[up] for k, v in ref["info"].items()}, ["S00"],
                          lam_bg, lam_geo, False, 1, 64, diag=False)
        if dev == "mps":
            torch.mps.synchronize()
        t_full.append(time.perf_counter() - t0)
        cand = set(ft[:10])
        refs = np.nonzero(np.isin(np.array(c.ref_types), list(cand)))[0]
        cols = (refs[:, None] * c.n_ang + np.arange(c.n_ang)[None, :]).reshape(-1)
        t0 = time.perf_counter()
        MV.match_variants(torch, dev, tok[[0]], Ptok[cols], {k: v[[0]] for k, v in q.items()}, {k: v[cols] for k, v in ref["info"].items()}, ["S00"],
                          lam_bg, lam_geo, True, 1, 64, diag=False)
        upc = cols[c.a0::c.n_ang]
        MV.match_variants(torch, dev, tok[[1]], Ptok[upc], {k: v[[1]] for k, v in q.items()}, {k: v[upc] for k, v in ref["info"].items()}, ["S00"],
                          lam_bg, lam_geo, False, 1, 64, diag=False)
        if dev == "mps":
            torch.mps.synchronize()
        t_top.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        CA.rrf_topk(ft, {t: float(j) for j, t in enumerate(ft[:10])})
        t_rrf.append(time.perf_counter() - t0)
    med = lambda x: round(float(np.median(x)), 4)  # noqa: E731
    res.update(p02_preprocess_s=med(t_pre), p02_encode_s=med(t_enc), stage1_s=med(t_s1), local_full_94_s=med(t_full), local_top10_only_s=med(t_top),
               final_rrf_s=med(t_rrf), total_top10_path_s=round(med(t_pre) + med(t_enc) + med(t_s1) + med(t_top) + med(t_rrf), 4), memory=mem(),
               note="global query features of the original images come from the frozen cache (encoding not timed here); median over 10 records")
    write_json(resolve_path(c.cfg["out_dir"]) / "timing.json", res)
    print(res)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["audit", "encode", "match", "rank", "timing"])
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--prep", default="P02")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    return {"audit": audit, "encode": encode, "match": match, "rank": rank, "timing": timing}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Phase 10B.2 inference side (docs/phase10b2_protocol.md). dev_v2 TopCam-only; never reads GT; no SideView image, feature,
score or ranking is loaded (SideView sha256 strings of questions.jsonl are read only to locate TopCam rows in the frozen
10B.1 / 10A+ cache layout; token / pooled caches are memory-mapped and only TopCam rows are read). No re-encoding.

  python scripts/run_phase10b2.py audit
  python scripts/run_phase10b2.py baselines     # B00-B09 + per-reference score matrices (TopCam images x references)
  python scripts/run_phase10b2.py refsim        # KB-only reference-to-reference matrices (global, S00 local), priors
  python scripts/run_phase10b2.py rank          # H00-H03, F00-F06, E00-E05 (+ E06 / A03-A05 once selection.json exists)
  python scripts/run_phase10b2.py timing        # online latency per TopCam image (Mac MPS)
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

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file,  # noqa: E402
                                 sha256_text, stable_hash, utc_now, write_json, write_jsonl)
from surgir_bench.knowledge_utilization import VERSION as KU_VERSION  # noqa: E402
from surgir_bench.knowledge_utilization import scoring as S  # noqa: E402
from surgir_bench.local_visual_matching import candidates as CA  # noqa: E402
from surgir_bench.local_visual_matching import conservative_reranking as CR  # noqa: E402
from surgir_bench.local_visual_matching import evidence_fusion as EF  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching import matching_v2 as MV  # noqa: E402
from surgir_bench.local_visual_matching import reference_aggregation as RA  # noqa: E402
from surgir_bench.local_visual_matching import reference_statistics as RS  # noqa: E402
from surgir_bench.retrieval import diag, views  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402

CONFIG = "configs/phase10b2.yaml"
VERSION = "p10b2_v1"
GRID = 24


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MG = _script("retrieval_mg")


def fname(n: str) -> str:
    return n.replace("@", "__").replace("#", "_only_").replace("*", "s")


def mem() -> dict:
    o = {"rss_max_GiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30), 3)}
    try:
        import torch
        if torch.backends.mps.is_available():
            o["mps_driver_GiB"] = round(torch.mps.driver_allocated_memory() / (1 << 30), 3)
    except Exception:  # noqa: BLE001
        pass
    return o


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, a):
        self.a = a
        self.cfg = load_yaml(resolve_path(CONFIG))
        if self.cfg["view"] != "topCam":
            raise SystemExit("Phase 10B.2 is TopCam-only")
        self.sl_path = resolve_path(self.cfg["sample_list"])
        self.ids, _ = IN.dev_ids(self.sl_path)                       # refuses any test list
        self.kb = resolve_path(a.kb_root)
        self.bench = resolve_path(a.benchmark_root)
        self.data_root = resolve_path(a.dataset_root)
        self.assets = F.load_assets(self.kb, own_cache=None)
        self.types, self.ref_types, self.angles = self.assets["types"], self.assets["ref_types"], self.assets["angles"]
        self.reps = self.assets["fkb"].reps
        self.n_ang, self.n_ref = len(self.angles), len(self.reps)
        self.a0 = self.angles.index(0)
        self.upright = np.arange(self.a0, self.n_ref * self.n_ang, self.n_ang)
        qidx = IN.query_index(self.bench / "questions.jsonl", self.ids)      # metadata only (sha256 / path strings)
        self.cache_rows = [i for i, m in enumerate(qidx["images"]) if m["view"] == "topCam"]   # TopCam rows of the 188-row caches
        self.timgs = [qidx["images"][i] for i in self.cache_rows]
        pos = {r: j for j, r in enumerate(self.cache_rows)}
        self.rec2t = np.array([pos[r] for r in qidx["top_rows"]])           # record -> TopCam image index (0..93)
        del qidx
        self.out = resolve_path(self.cfg["out_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.p10 = resolve_path(self.cfg["phase10a_dir"])
        self.p10p = resolve_path(self.cfg["phase10aplus_dir"])
        self.p10b1 = resolve_path(self.cfg["phase10b1_dir"])
        self.p8 = resolve_path(self.cfg["phase8"]["dir"])
        self.groups = RS.product_groups(self.reps)
        tax = bp1tax.load(self.bench / "phase1_taxonomy_v1.json")            # frozen taxonomy (no sample labels)
        self.family = {t: tax["type_l1"].get(tax["eval_type"].get(t, t)) for t in self.types}

    def kb_hash(self):
        if str(self.kb / "src") not in sys.path:
            sys.path.insert(0, str(self.kb / "src"))
        from surgir_kb.kb_v2.registry import kb_v1_hash
        return kb_v1_hash(self.kb / "data")

    def rows_of(self, scores: np.ndarray) -> list[dict]:
        return [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in diag.rankings(scores, self.types, self.ids)]

    def per_record(self, img_scores: np.ndarray) -> np.ndarray:
        return img_scores[self.rec2t]

    def qg_top(self) -> np.ndarray:
        """Frozen pooled original-image features of the TopCam view only (per record)."""
        cache = F.FeatureCache(None, [resolve_path(self.cfg["query_features"])])
        qsha = read_json(self.bench / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
        return cache.get("siglip2_q_topCam", {"encoder": "siglip2", "cfg": self.assets["siglip2_cfg"], "ids": self.ids, "q": qsha, "view": "topCam"})[0]

    def texts(self):
        T = read_json(self.p8 / "texts.json")
        uniq = sorted({s.lower() for arm in T.values() for v in arm.values() for s in v})
        from surgir_bench.retrieval.encoders import make_encoder
        sig = self.assets["siglip2_cfg"]
        key = stable_hash({"encoder": "siglip2", "cfg": sig, "texts": sha256_text("\n".join(uniq)), "v": KU_VERSION,
                           "text_preprocess": make_encoder("siglip2", sig).TEXT_PREPROCESS})[:16]
        if key != self.cfg["phase8"]["text_cache_key"]:
            raise SystemExit("Phase 8 text cache key differs from the frozen one")
        V = np.load(self.p8 / "_cache" / f"siglip2_phase8_texts_{key}.npz")["V"]
        return T, dict(zip(uniq, V)), key

    def top_rows_of(self, path: Path) -> np.ndarray:
        """TopCam rows of a 188-row frozen cache (memory-mapped; SideView rows are never read)."""
        x = np.load(path, mmap_mode="r")
        if x.shape[0] != 188:
            raise SystemExit(f"{path} has {x.shape[0]} rows, expected the 188-row dev layout")
        return np.asarray(x[self.cache_rows])

    def ref_tokens(self, prep: str = "P00"):
        if prep == "P00":
            files = sorted(f for f in (self.p10 / "native" / "ref_tokens").glob("tokens_*.npy") if not f.name.endswith(".pooled.npy"))
            tok = np.concatenate([np.load(f) for f in files])
            pooled = np.load(self.p10 / "native" / "pairs.npz")["ref_pooled"]
        else:
            tok = np.load(self.p10p / "prep_P02" / "ref_tokens.npy", mmap_mode="r")
            pooled = np.load(self.p10p / "prep_P02" / "ref_pooled.npy")
        if tok.shape[0] != self.n_ref * self.n_ang:
            raise SystemExit("reference rows do not match 373 x 4")
        return tok, pooled


def ustore(n: int) -> dict:
    m = GRID * GRID
    return {"v": np.ones((n, m)), "keep_hard": np.ones((n, m), dtype=bool), "keep_dilated": np.ones((n, m), dtype=bool), "w_soft": np.ones((n, m)),
            "bg": np.zeros((n, m)), "u": np.zeros((n, m)), "geo": np.zeros(n, dtype=bool), "core": np.zeros((n, m), dtype=bool)}


def s00(Q: np.ndarray, P, q_chunk=8, p_chunk=16) -> np.ndarray:
    """S00 (uniform symmetric NN, all 576 tokens) of every Q image against every P image -> [nQ, nP]."""
    import torch
    o = MV.match_variants(torch, device(), Q, P, ustore(Q.shape[0]), ustore(P.shape[0]), ["S00"], 0.0, 0.0, True, q_chunk, p_chunk, diag=False)
    if device() == "mps":
        torch.mps.synchronize()
    return o["S00"]


def rot_max(c: Ctx, M: np.ndarray) -> np.ndarray:
    return RS.rotation_max_matrix(M, c.n_ang)


def fuse_rows(c: Ctx, gen: list[dict], score: np.ndarray, inv: list) -> list[dict]:
    k, rk = int(c.cfg["candidates"]["top_k"]), int(c.cfg["candidates"]["rrf_k"])
    rows = []
    for i, r in enumerate(gen):
        new = CA.rrf_topk(r["ranking"], dict(zip(c.types, score[i])), k, rk)
        inv.append(set(new[:k]) == set(r["ranking"][:k]) and new[k:] == r["ranking"][k:])
        rows.append({"sample_id": r["sample_id"], "ranking": new})
    return rows


def write_rankings(c: Ctx, d: Path, R: dict) -> dict:
    (d / "rankings").mkdir(parents=True, exist_ok=True)
    specs = {}
    for n, rows in R.items():
        if [r["sample_id"] for r in rows] != c.ids:
            raise SystemExit(f"{n}: rows out of list order")
        p = d / "rankings" / f"{fname(n)}.jsonl"
        write_jsonl(p, rows)
        specs[n] = sha256_file(p)
    return specs


# ---------------------------------------------------------------------------------------------------- audit
def audit(a) -> int:
    c = Ctx(a)
    ex = c.cfg["expected"]
    h0 = c.kb_hash()
    ident = c.assets["identity"]
    mod = {}
    for r in c.reps:
        mod[r.get("modality")] = mod.get(r.get("modality"), 0) + 1
    shas = {m["sha256"] for m in c.timgs}
    checks = {"kb_v1_prefix": h0["sha256"].startswith(ex["kb_v1_sha256_prefix"]),
              "fineg_prefix": ident["fineg_kb"]["content_hash"].startswith(ex["fineg_content_hash_prefix"]),
              "references_373": c.n_ref == ex["references"], "photos_127": mod.get("photo") == ex["photos"],
              "illustrations_246": mod.get("illustration") == ex["illustrations"], "types_94": len(c.types) == ex["types"],
              "records_124": len(c.ids) == ex["records"], "topcam_images_94": len(c.timgs) == ex["topcam_images"] == len(shas),
              "only_topcam_rows": all(m["view"] == "topCam" for m in c.timgs)}
    # frozen 10B.1 TopCam assets
    b1 = {}
    for d in ("baselines", "ranking"):
        man = read_json(c.p10b1 / d / "rank_manifest.json")
        tops = {n: h for n, h in man["rankings"].items() if n.endswith("@top")}
        b1[d] = all(sha256_file(c.p10b1 / d / "rankings" / f"{n.replace('@', '__')}.jsonl") == h for n, h in tops.items())
        checks[f"phase10b1_{d}_topcam_rankings_unchanged"] = b1[d]
    # reference metadata
    sizes = []
    for r in c.reps:
        from PIL import Image
        with Image.open(c.assets["fkb"].root / r["file"]) as im:
            sizes.append(im.size)
    g = c.groups
    multi = sorted({int(x) for x in g if (g == x).sum() > 1})
    meta = {"modality": mod, "source_type": {}, "manufacturer": {}, "groups": int(len(set(g.tolist()))), "multi_member_groups": len(multi),
            "group_sizes": {int(k): int(v) for k, v in zip(*np.unique(np.bincount(g)[np.bincount(g) > 0], return_counts=True))},
            "types_with_ge2_groups": sum(len(set(g[[i for i, t in enumerate(c.ref_types) if t == ty]].tolist())) >= 2 for ty in c.types),
            "refs_per_type": {int(k): int(v) for k, v in zip(*np.unique([c.ref_types.count(t) for t in c.types], return_counts=True))},
            "image_size_median": [int(np.median([s[0] for s in sizes])), int(np.median([s[1] for s in sizes]))],
            "sha256_unique": len({r["sha256"] for r in c.reps}) == c.n_ref}
    for r in c.reps:
        meta["source_type"][r.get("source_type")] = meta["source_type"].get(r.get("source_type"), 0) + 1
        m_ = (r.get("product_ids") or ["none:"])[0].split(":")[0]
        meta["manufacturer"][m_] = meta["manufacturer"].get(m_, 0) + 1
    caches = {"per_query_per_reference_global": "recomputed from frozen pooled features (TopCam rows)",
              "per_query_per_reference_local": "recomputed with S00 from frozen tokens (TopCam rows); 10B.1 matrices hold SideView rows and are not read",
              "per_rotation": "yes (373 x 4, angle-minor)", "type_level": "10B.1 TopCam type scores (regression)", "photo_illustration": "KB modality",
              "manufacturer_product": "KB product_ids", "duplicate_groups": "none in the KB; derived: shared product id within type"}
    h1 = c.kb_hash()
    checks["kb_v1_unchanged"] = h0 == h1
    res = {"stage": "p10b2_audit", "created_at": utc_now(), "ground_truth_read": False, "sideview_read": False, "kb_v1_hash": {"before": h0, "after": h1},
           "fineg_kb": ident["fineg_kb"], "reference_metadata": meta, "cache_audit": caches, "checks": checks,
           "topcam": {"records": len(c.ids), "images": len(c.timgs), "records_per_image_max": int(np.bincount(c.rec2t).max())}}
    (c.out / "audit").mkdir(exist_ok=True)
    write_json(c.out / "audit" / "audit.json", res)
    bad = {k: v for k, v in checks.items() if not v}
    print(bad or "all audit checks pass", meta["groups"], meta["multi_member_groups"], meta["manufacturer"])
    return 0 if not bad else 1


# ---------------------------------------------------------------------------------------------------- baselines
def baselines(a) -> int:
    c = Ctx(a)
    h0 = c.kb_hash()
    d = c.out / "baselines"
    d.mkdir(exist_ok=True)
    Qg = c.qg_top()
    T, E, tkey = c.texts()
    R, TS, inv = {}, {}, []
    Rref = c.assets["R"]
    s12 = views.r12b_view(Qg, Rref, c.angles, c.ref_types, c.types, "rotated_refs")
    s13 = Qg @ c.assets["T0"].T
    R["B01"], R["B02"] = c.rows_of(s12), c.rows_of(s13)
    R["B03"] = [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in views.r14_rows(diag.rankings(s12, c.types, c.ids), diag.rankings(s13, c.types, c.ids), c.types)]
    st = S.text_scores([Qg], E, c.types, {"agg": "mean_embedding", "texts": T[c.cfg["phase8"]["text_arm"]]})
    k0 = S.text_scores([Qg], E, c.types, {"agg": "single", "texts": T[c.cfg["phase8"]["zero_shot_arm"]]})
    R["B00"], R["T02"] = c.rows_of(k0), c.rows_of(st)
    kr = int(c.cfg["phase8"]["rrf_k"])
    R["B04"] = c.rows_of(np.stack([MG.rrf(x["ranking"], y["ranking"], c.types, kr) for x, y in zip(R["B01"], R["T02"])]))
    # per-reference score matrices of the 94 TopCam images (rotations kept, then merged)
    first = np.array([int(np.flatnonzero(c.rec2t == j)[0]) for j in range(len(c.timgs))])
    for j in range(len(c.timgs)):
        same = np.flatnonzero(c.rec2t == j)
        if float(np.abs(Qg[same] - Qg[same[0]]).max()) > 1e-6:
            raise SystemExit("records of one TopCam image have different frozen features")
    Ptok, Ppool = c.ref_tokens("P00")
    t0 = time.perf_counter()
    O_rot = Qg[first] @ Rref.T                                                  # original global, R12b reference features
    G_rot = c.top_rows_of(c.p10b1 / "q_R03" / "query_pooled.npy") @ Ppool.T     # R03 ROI global (P00 reference pooled)
    qtok = c.top_rows_of(c.p10b1 / "q_R03" / "query_tokens.npy")
    L_rot = s00(qtok, Ptok)
    t_l = time.perf_counter() - t0
    del qtok
    P2tok, _ = c.ref_tokens("P02")
    q2 = c.top_rows_of(c.p10p / "prep_P02" / "query_tokens.npy")
    M_rot = s00(q2, P2tok)
    del q2, P2tok
    np.savez(d / "per_reference.npz", O_rot=O_rot, G_rot=G_rot, L_rot=L_rot, P02L_rot=M_rot, rec2t=c.rec2t, cache_rows=np.array(c.cache_rows))
    O, G, L, M = (rot_max(c, x) for x in (O_rot, G_rot, L_rot, M_rot))
    tG, tL, tM = (c.per_record(RA.type_max(x, c.ref_types, c.types)) for x in (G, L, M))
    R["B06"], R["B07"] = c.rows_of(tG), c.rows_of(tL)
    R["B08"], R["B09"] = fuse_rows(c, R["B04"], tG, inv), fuse_rows(c, R["B04"], tL, inv)
    R["B05"] = fuse_rows(c, R["B04"], tM, inv)
    TS.update(B06=tG, B07=tL, B05_local=tM)
    # ---- regression (GT-free) against the frozen 10B.1 TopCam outputs
    checks = {"candidate_sets_and_tails_unchanged": all(inv)}
    bz, rz = c.p10b1 / "baselines" / "rankings", c.p10b1 / "ranking" / "rankings"
    pairs = [("B01", bz / "B-R12b__top.jsonl"), ("B02", bz / "B-R13__top.jsonl"), ("B03", bz / "B-R14__top.jsonl"), ("T02", bz / "B-T02__top.jsonl"),
             ("B04", bz / "B-FT02__top.jsonl"), ("B05", bz / "B-MGv1__top.jsonl"), ("B06", rz / "Q-R03-G__top.jsonl"), ("B07", rz / "Q-R03-L__top.jsonl"),
             ("B08", rz / "G1-R03__top.jsonl"), ("B09", rz / "G2-R03__top.jsonl")]
    for n, p in pairs:
        hr = {r["sample_id"]: r["ranking"] for r in read_jsonl(p)}
        checks[f"{n}_equals_10B1_{p.stem}"] = all(r["ranking"] == hr[r["sample_id"]] for r in R[n])
    z = np.load(c.p10b1 / "ranking" / "type_scores.npz")
    checks["B06_scores_equal_10B1"] = float(np.abs(tG - z["Q-R03-G@top"]).max()) <= 1e-6
    checks["B07_scores_equal_10B1"] = float(np.abs(tL - z["Q-R03-L@top"]).max()) <= 1e-6
    checks["H00_equals_diag_type_max"] = float(np.abs(RA.type_max(L, c.ref_types, c.types) - diag.type_max(L, c.ref_types, c.types)[1]).max()) == 0.0
    specs = write_rankings(c, d, R)
    np.savez(d / "type_scores.npz", types=np.array(c.types), ids=np.array(c.ids), **TS)
    h1 = c.kb_hash()
    man = {"stage": "p10b2_baselines", "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "ground_truth_read": False,
           "sideview_read": False, "text_cache_key": tkey, "n_records": len(c.ids), "n_topcam_images": len(c.timgs), "checks": checks,
           "timing": {"roi_global_and_local_s": round(t_l, 1)}, "memory": mem(), "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1},
           "rankings": specs}
    write_json(d / "rank_manifest.json", man)
    bad = {k: v for k, v in checks.items() if not v}
    print(len(specs), "baseline rankings;", bad or "all regression checks pass")
    return 0 if not bad and h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- refsim
def refsim(a) -> int:
    c = Ctx(a)
    h0 = c.kb_hash()
    d = c.out / "refsim"
    d.mkdir(exist_ok=True)
    Ptok, Ppool = c.ref_tokens("P00")
    up = c.upright
    t0 = time.perf_counter()
    Mg_rot = Ppool[up] @ Ppool.T
    t_g = time.perf_counter() - t0
    t0 = time.perf_counter()
    Ml_rot = s00(np.ascontiguousarray(Ptok[up]), Ptok, int(c.cfg["matching"]["q_chunk"]), int(c.cfg["matching"]["p_chunk"]))
    t_l = time.perf_counter() - t0
    Sg, Sl = RS.symmetrize(rot_max(c, Mg_rot)), RS.symmetrize(rot_max(c, Ml_rot))
    top = int(c.cfg["prior"]["top_classes"])
    Bg, bg, _ = RS.background_prior(Sg, c.ref_types, c.groups, top)
    Bl, bl, _ = RS.background_prior(Sl, c.ref_types, c.groups, top)
    mod = np.array([r.get("modality") for r in c.reps])
    diagm = {}
    for nm, Sx, Bx in (("global", Sg, Bg), ("local", Sl, Bl)):
        cross = np.array(c.ref_types)[:, None] != np.array(c.ref_types)[None, :]
        out = {}
        for p, q in (("photo", "photo"), ("illustration", "illustration"), ("photo", "illustration")):
            m = cross & (mod[:, None] == p) & (mod[None, :] == q)
            v = Sx[m]
            out[f"{p}-{q}"] = {"pairs": int(m.sum()), "median": round(float(np.median(v)), 5), "p90": round(float(np.percentile(v, 90)), 5)}
        medp, medi = float(np.median(Bx[mod == "photo"])), float(np.median(Bx[mod == "illustration"]))
        mad = float(np.median(np.abs(Bx - np.median(Bx))))
        out["B_median_photo"], out["B_median_illustration"], out["B_MAD"] = round(medp, 5), round(medi, 5), round(mad, 5)
        out["modality_prior_triggered"] = abs(medp - medi) > mad
        diagm[nm] = out
    # near-duplicate diagnostic (same type, different groups, upright pooled cosine >= threshold)
    thr = float(c.cfg["reference_groups"]["near_duplicate_cosine_diagnostic"])
    Cu = Ppool[up] @ Ppool[up].T
    same_t = np.array(c.ref_types)[:, None] == np.array(c.ref_types)[None, :]
    nd = np.triu(same_t & (c.groups[:, None] != c.groups[None, :]) & (Cu >= thr), 1)
    np.savez(d / "refsim.npz", Mg_rot=Mg_rot, Ml_rot=Ml_rot, Sg=Sg, Sl=Sl, Bg=Bg, Bl=Bl, bg=bg, bl=bl, groups=c.groups)
    h1 = c.kb_hash()
    fp = {"kb_v1": h0["sha256"], "fineg": c.assets["identity"]["fineg_kb"]["content_hash"], "refs": sha256_text("\n".join(r["image_id"] for r in c.reps)),
          "angles": c.angles, "features": {"global": "frozen P00 pooled (phase10a native)", "local": "S00 uniform on frozen P00 tokens", "match": MV.MATCH_VERSION},
          "prior": c.cfg["prior"], "groups": c.cfg["reference_groups"]["rule"], "refstat": RS.REFSTAT_VERSION}
    write_json(d / "manifest.json", {"stage": "p10b2_refsim", "created_at": utc_now(), "key": stable_hash(fp)[:16], "fingerprint": fp, "ground_truth_read": False,
                                     "queries_read": False, "timing_offline": {"global_s": round(t_g, 3), "local_s": round(t_l, 1), "local_pairs": int(Ml_rot.size)},
                                     "memory": mem(), "modality_diagnostics": diagm, "near_duplicate_pairs": int(nd.sum()),
                                     "prior_summary": {"Bg": [round(float(x), 5) for x in np.percentile(Bg, [10, 50, 90])],
                                                       "Bl": [round(float(x), 5) for x in np.percentile(Bl, [10, 50, 90])]},
                                     "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "npz_sha256": sha256_file(d / "refsim.npz")})
    print("refsim", {"global_s": round(t_g, 3), "local_s": round(t_l, 1)}, {k: v["modality_prior_triggered"] for k, v in diagm.items()}, "near-dup", int(nd.sum()))
    return 0 if h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- rank
def branch_scores(c: Ctx, X: np.ndarray, B: np.ndarray, method: str, lam: float) -> np.ndarray:
    return c.per_record(RA.aggregate(X, c.ref_types, c.types, c.groups, method, B, lam, int(c.cfg["aggregation"]["top_groups"])))


def rank(a) -> int:
    c = Ctx(a)
    h0 = c.kb_hash()
    bman = read_json(c.out / "baselines" / "rank_manifest.json")
    if not all(bman["checks"].values()):
        raise SystemExit("Stage 0 baselines failed their regression checks")
    d = c.out / "ranking"
    d.mkdir(exist_ok=True)
    bz = c.out / "baselines" / "rankings"
    R = {n: read_jsonl(bz / f"{n}.jsonl") for n in ("B00", "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09")}
    base = R["B04"]
    P = np.load(c.out / "baselines" / "per_reference.npz")
    G, L = rot_max(c, P["G_rot"]), rot_max(c, P["L_rot"])
    O = rot_max(c, P["O_rot"])
    rs = np.load(c.out / "refsim" / "refsim.npz")
    Bg, Bl = rs["Bg"], rs["Bl"]
    rsman = read_json(c.out / "refsim" / "manifest.json")
    lam, lam2 = float(c.cfg["prior"]["lambda_main"]), float(c.cfg["prior"]["lambda_sensitivity"])
    variants = {"H00": ("H00", 0.0), "H01": ("H01", lam), "H02": ("H02", 0.0), "H03": ("H03", lam), "H01*": ("H01", lam2), "H03*": ("H03", lam2)}
    mod = np.array([r.get("modality") for r in c.reps])
    priors = {"G": Bg, "L": Bl}
    for br, key in (("G", "global"), ("L", "local")):
        if rsman["modality_diagnostics"][key]["modality_prior_triggered"]:
            Bx = priors[br]
            priors[f"{br}m"] = Bx - np.array([np.median(Bx[mod == m]) for m in mod]) + np.median(Bx)
    TS: dict[str, np.ndarray] = {}
    inv: list = []
    k, ck = int(c.cfg["candidates"]["top_k"]), int(c.cfg["candidates"]["rrf_k"])
    for br, X in (("G", G), ("L", L)):
        vs = dict(variants)
        if f"{br}m" in priors:
            vs.update({"H01m": ("H01", lam), "H03m": ("H03", lam)})
        for vn, (meth, lm) in vs.items():
            Bp = priors[f"{br}m"] if vn.endswith("m") else priors[br]
            sc = branch_scores(c, X, Bp, meth, lm)
            TS[f"{br}-{vn}"] = sc
            R[f"D-{br}-{vn}"] = c.rows_of(sc)
            R[f"RR-{br}-{vn}"] = [{"sample_id": r["sample_id"], "ranking": CA.rerank_topk(r["ranking"], dict(zip(c.types, sc[i])), k)} for i, r in enumerate(base)]
            R[f"FH-{br}-{vn}"] = fuse_rows(c, base, sc, inv)
    TS["O-H00"] = c.per_record(RA.type_max(O, c.ref_types, c.types))
    # ---- Stage 1 fusion (H00 branches)
    tG, tL = TS["G-H00"], TS["L-H00"]

    def branches(i, gsc, lsc):
        return {"G": dict(zip(c.types, gsc[i])), "L": dict(zip(c.types, lsc[i]))}

    spec = {n: [(b, float(w)) for b, w in v] for n, v in c.cfg["fusion"].items()}
    spec["F01"], spec["F02"] = [("B", 1.0), ("G", 1.0)], [("B", 1.0), ("L", 1.0)]
    R["F00"] = base
    for n in ("F01", "F02", "F03", "F05", "F06-G", "F06-L"):
        R[n] = [{"sample_id": r["sample_id"], "ranking": EF.fuse(r["ranking"], branches(i, tG, tL), spec[n], k, ck)} for i, r in enumerate(base)]
    R["F04"] = [{"sample_id": r["sample_id"], "ranking": EF.hierarchical(r["ranking"], *branches(i, tG, tL).values(), k, ck)} for i, r in enumerate(base)]
    # ---- Stage 5 conservative rules (H00)
    IV: dict[str, dict] = {}

    def run_rule(name, fn, gsc, lsc):
        rows, flags = [], {}
        for i, r in enumerate(base):
            b = branches(i, gsc, lsc)
            new, iv = fn(r["ranking"], b["G"], b["L"])
            rows.append({"sample_id": r["sample_id"], "ranking": new})
            flags[r["sample_id"]] = iv
        R[name], IV[name] = rows, flags

    rules = {"E03": lambda rk, g, l_: CR.e03(rk, g, l_, k), "E04": lambda rk, g, l_: CR.e04(rk, g, l_, k, ck),
             "E05": lambda rk, g, l_: CR.e05(rk, g, l_, c.family, k, ck)}
    R["E00"], R["E01"], R["E02"] = base, R["F02"], R["F03"]
    for n, fn in rules.items():
        run_rule(n, fn, tG, tL)
    # ---- Stage 7 (needs the evaluation-side selection: module ids only)
    sel = read_json(c.out / "selection.json") if (c.out / "selection.json").exists() else {}
    corr = sel.get("correction")                                  # e.g. {"method": "H02", "branches": ["L"]}
    if sel:
        gC = TS[f"G-{corr['method']}"] if corr and "G" in corr["branches"] else tG
        lC = TS[f"L-{corr['method']}"] if corr and "L" in corr["branches"] else tL
        a03 = sel.get("A03")
        if a03:
            R["A03"] = R[a03]
            if corr:
                R["A04"] = ([{"sample_id": r["sample_id"], "ranking": EF.hierarchical(r["ranking"], *branches(i, gC, lC).values(), k, ck)} for i, r in enumerate(base)]
                            if a03 == "F04" else
                            [{"sample_id": r["sample_id"], "ranking": EF.fuse(r["ranking"], branches(i, gC, lC), spec[a03], k, ck)} for i, r in enumerate(base)])
        if sel.get("A05"):
            if corr:
                run_rule("E06", rules[sel["A05"]], gC, lC)
                R["A05"], IV["A05"] = R["E06"], IV["E06"]
            else:
                R["A05"], IV["A05"] = R[sel["A05"]], IV[sel["A05"]]
    # ---- GT-free hubness (94 unique TopCam images, rotations merged)
    hub = {}
    for nm, X, Bp in (("original_global", O, None), ("roi_global", G, Bg), ("roi_local", L, Bl)):
        hub[nm] = RS.hubness_stats(X, c.n_ref)
        if Bp is not None:
            hub[f"{nm}_H01"] = RS.hubness_stats(RA.correct(X, Bp, lam), c.n_ref)
            hub[f"{nm}_H01*"] = RS.hubness_stats(RA.correct(X, Bp, lam2), c.n_ref)
    # ---- checks
    checks = {"candidate_sets_and_tails_unchanged": all(inv)}
    for n, rows in R.items():
        if n.startswith(("F", "E", "RR", "A0")) and n not in ("A01",):
            checks.setdefault("all_reranks_keep_top10_set_and_tail", True)
            checks["all_reranks_keep_top10_set_and_tail"] &= all(set(x["ranking"][:k]) == set(b["ranking"][:k]) and x["ranking"][k:] == b["ranking"][k:]
                                                                  for x, b in zip(rows, base))
    checks["F01_equals_B08"] = all(x["ranking"] == y["ranking"] for x, y in zip(R["F01"], R["B08"]))
    checks["F02_equals_B09"] = all(x["ranking"] == y["ranking"] for x, y in zip(R["F02"], R["B09"]))
    checks["FH-L-H00_equals_B09"] = all(x["ranking"] == y["ranking"] for x, y in zip(R["FH-L-H00"], R["B09"]))
    checks["FH-G-H00_equals_B08"] = all(x["ranking"] == y["ranking"] for x, y in zip(R["FH-G-H00"], R["B08"]))
    checks["no_intervention_keeps_F-T02"] = all(x["ranking"] == b["ranking"] for n in rules for x, b in zip(R[n], base) if not IV[n][x["sample_id"]])
    specs = write_rankings(c, d, R)
    np.savez(d / "type_scores.npz", types=np.array(c.types), ids=np.array(c.ids), **{kk.replace("*", "s"): v for kk, v in TS.items()})
    write_json(d / "interventions.json", IV)
    write_json(d / "hubness_gt_free.json", {k_: {kk: vv for kk, vv in v.items()} for k_, v in hub.items()})
    h1 = c.kb_hash()
    man = {"stage": "p10b2_rank", "created_at": utc_now(), "git": {k_: v for k_, v in git_info().items() if k_ != "dirty_files"}, "ground_truth_read": False,
           "sideview_read": False, "llm_calls": 0, "vlm_calls": 0, "selection": sel, "priors": sorted(priors), "checks": checks,
           "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "rankings": specs,
           "rankings_sha256_of_manifest": hashlib.sha256("".join(f"{k_}:{v}\n" for k_, v in sorted(specs.items())).encode()).hexdigest()}
    write_json(d / "rank_manifest.json", man)
    bad = {k_: v for k_, v in checks.items() if v is False}
    print(len(specs), "rankings;", bad or "all checks pass", "selection", sel or "-", "interventions", {n: sum(v.values()) for n, v in IV.items()})
    return 0 if not bad and h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- timing
def timing(a) -> int:
    """Online path per TopCam image (first 10 dev TopCam images, medians, Mac MPS): original-image encoding, F-T02 stage 1, R03
    localization, ROI encoding (pooled + tokens), ROI global scores, S00 against the references of the F-T02 Top-10 types,
    prior correction + aggregation, three-branch fusion and the consensus rules. Offline costs are in refsim/manifest.json."""
    c = Ctx(a)
    import torch
    from PIL import Image  # noqa: F401
    LZ = _script("run_phase10b1_localization")
    from surgir_bench.local_visual_matching.localization import generic_foreground as GF
    from surgir_bench.local_visual_matching.patch_encoder import PatchEncoder
    from surgir_bench.retrieval.encoders import make_encoder
    sig, _, _ = F.siglip2_config(c.cfg["encoder_settings"])
    e = make_encoder("siglip2", sig).load()
    pe = PatchEncoder(e, 384, batch_size=8)
    ip = e.processor.image_processor
    Ptok, Ppool = c.ref_tokens("P00")
    T, E, _ = c.texts()
    arm = {"agg": "mean_embedding", "texts": T[c.cfg["phase8"]["text_arm"]]}
    rs = np.load(c.out / "refsim" / "refsim.npz")
    Bg, Bl = rs["Bg"], rs["Bl"]
    gcfg = load_yaml(resolve_path("configs/phase10b1_localization.yaml"))["localization"]["R03"]
    dev = device()
    TT = {k_: [] for k_ in ("encode_original", "stage1_ft02", "localize_r03", "encode_roi", "roi_global", "roi_local_top10", "aggregate_fuse_rules")}
    for j in range(10):
        im = IN.load_query_image(c.data_root, c.timgs[j])
        t0 = time.perf_counter()
        q0, _ = LZ.ENG.encode_pixels(pe, [LZ.plan_pixels(ip, im, [0, 0, im.width, im.height])])
        if dev == "mps":
            torch.mps.synchronize()
        TT["encode_original"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        s12 = views.r12b_view(q0, c.assets["R"], c.angles, c.ref_types, c.types, "rotated_refs")
        st = S.text_scores([q0], E, c.types, arm)
        ft = diag.order(MG.rrf(diag.order(s12[0], c.types), diag.order(st[0], c.types), c.types, 60), c.types)
        TT["stage1_ft02"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        r = GF.localize("t", im, gcfg)
        TT["localize_r03"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        qp, qt = LZ.ENG.encode_pixels(pe, [LZ.plan_pixels(ip, im, r["bbox_xyxy"])])
        if dev == "mps":
            torch.mps.synchronize()
        TT["encode_roi"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        gsc = rot_max(c, qp @ Ppool.T)
        TT["roi_global"].append(time.perf_counter() - t0)
        cand = ft[:10]
        refs = np.nonzero(np.isin(np.array(c.ref_types), cand))[0]
        cols = (refs[:, None] * c.n_ang + np.arange(c.n_ang)[None, :]).reshape(-1)
        t0 = time.perf_counter()
        lsub = s00(qt, Ptok[cols], 1, 64)
        TT["roi_local_top10"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        lfull = np.full((1, c.n_ref * c.n_ang), -np.inf)
        lfull[0, cols] = lsub[0]
        Lr, Gr = rot_max(c, lfull), gsc
        rt = [c.ref_types[i] for i in range(c.n_ref)]
        gs = RA.aggregate(Gr, rt, c.types, c.groups, "H01", Bg, float(c.cfg["prior"]["lambda_main"]))
        ls = RA.aggregate(Lr, rt, c.types, c.groups, "H00")
        bd = {"G": dict(zip(c.types, gs[0])), "L": dict(zip(c.types, ls[0]))}
        EF.fuse(ft, bd, [("B", 1.0), ("G", 1.0), ("L", 1.0)])
        EF.hierarchical(ft, bd["G"], bd["L"])
        CR.e04(ft, bd["G"], bd["L"])
        TT["aggregate_fuse_rules"].append(time.perf_counter() - t0)
    med = {k_: round(float(np.median(v)), 4) for k_, v in TT.items()}
    med["total_online_s"] = round(sum(med.values()), 4)
    res = {"device": dev, "images": 10, "created_at": utc_now(), "median_s": med, "memory": mem(),
           "offline": read_json(c.out / "refsim" / "manifest.json")["timing_offline"],
           "note": "complete online path per TopCam image from pixels; the reference prior is precomputed offline (KB index)"}
    write_json(c.out / "timing.json", res)
    print(res)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["audit", "baselines", "refsim", "rank", "timing"])
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    return {"audit": audit, "baselines": baselines, "refsim": refsim, "rank": rank, "timing": timing}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())

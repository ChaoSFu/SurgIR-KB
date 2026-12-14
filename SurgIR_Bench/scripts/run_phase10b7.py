#!/usr/bin/env python3
"""Phase 10B.7 inference side (docs/phase10b7_protocol.md): one implementation of C00-C11 for dev_v2 (Stage-1 verification)
and test_v2 (Stage 3). TopCam-only; never reads class GT; no SideView pixel, feature, score or ranking is used.

  python scripts/run_phase10b7.py features --split dev|test   # raw (frozen cache) / R03 ROI / Qwen box query features per unique TopCam image
  python scripts/run_phase10b7.py rank --split dev|test       # C00-C11 rankings and type scores
  python scripts/run_phase10b7.py verify                      # Stage 1 (dev): C00-C09 reproduce the frozen rankings; C10 / C11 structure
  python scripts/run_phase10b7.py testcheck                   # Stage 3 (test, GT-free): C01 / C02 / C06 / C07 = frozen 10B.0 TopCam rankings

Stage 2 (server, before features --split test): run_phase10b4_grounding.py smoke / pilot with
--out retrieval/phase10b7_test_v2/grounding --manifest retrieval/phase10b7_test_v2/grounding/query_manifest.json and the 10B.4 shared
cache; then phase10b4_reparse.py --pilot .../grounding/pilot.json --out .../grounding/pilot_parsed_a2.json on the Mac.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import (ENV_OVERRIDES, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, sha256_text,  # noqa: E402
                                 stable_hash, utc_now, write_json, write_jsonl)

CONFIG = "configs/phase10b7.yaml"
METHODS = tuple(f"C{i:02d}" for i in range(12))
TA = __import__("run_phase10b6_trackA")              # qwen_box (frozen fallback), rot_type_max, rrf_full (independent RRF check)


def load_split(cfg: dict, which: str) -> list[str]:
    AU = __import__("phase10b7_audit")
    return AU.load_split(cfg["splits"][which])


# ---------------------------------------------------------------------------------------------------- pure helpers (tested)
def unique_images(top_meta: list[dict]) -> tuple[list[dict], np.ndarray]:
    """Unique TopCam images by sha256 (first appearance order) and record -> unique-image index."""
    pos, uniq, r2u = {}, [], []
    for m in top_meta:
        if m["sha256"] not in pos:
            pos[m["sha256"]] = len(uniq)
            uniq.append(m)
        r2u.append(pos[m["sha256"]])
    return uniq, np.array(r2u, dtype=int)


def consistent_within(ref: list[str], score: dict[str, float], tol: float) -> bool:
    """The reference ranking is a valid ordering of `score` up to near-ties (each consecutive pair within tol)."""
    return all(score[a] >= score[b] - tol for a, b in zip(ref, ref[1:]))


def top10_structure_ok(base: list[str], new: list[str], k: int = 10) -> bool:
    """Re-ranking keeps the Top-k set and leaves the tail unchanged."""
    return set(new[:k]) == set(base[:k]) and new[k:] == base[k:] and len(new) == len(base)


# ---------------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, a, split: str):
        self.a, self.split = a, split
        self.cfg = load_yaml(resolve_path(CONFIG))
        if self.cfg["view"] != "topCam":
            raise SystemExit("Phase 10B.7 is TopCam-only")
        self.ids = load_split(self.cfg, split)
        from surgir_bench.local_visual_matching import inputs as IN
        from surgir_bench.retrieval import frozen_r14 as F
        self.IN, self.F = IN, F
        self.kb = resolve_path(a.kb_root)
        self.bench = resolve_path(a.benchmark_root)
        self.data_root = resolve_path(a.dataset_root)
        self.assets = F.load_assets(self.kb, own_cache=None)
        self.types, self.ref_types, self.angles = self.assets["types"], self.assets["ref_types"], self.assets["angles"]
        self.n_ang = len(self.angles)
        q = IN.query_index(self.bench / "questions.jsonl", self.ids)     # metadata only (sha256 / path strings)
        self.top = [q["images"][r] for r in q["top_rows"]]
        self.uniq, self.r2u = unique_images(self.top)
        self.out = resolve_path(self.cfg["out_dir"]) / split
        self.out.mkdir(parents=True, exist_ok=True)

    def kb_hash(self):
        if str(self.kb / "src") not in sys.path:
            sys.path.insert(0, str(self.kb / "src"))
        from surgir_kb.kb_v2.registry import kb_v1_hash
        return kb_v1_hash(self.kb / "data")

    def raw_features(self) -> np.ndarray:
        """Frozen pooled original-image features (topCam key only), one row per unique TopCam image."""
        cache = self.F.FeatureCache(None, [resolve_path(self.cfg["query_features"][self.split])])
        qsha = read_json(self.bench / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
        Q = cache.get("siglip2_q_topCam", {"encoder": "siglip2", "cfg": self.assets["siglip2_cfg"], "ids": self.ids, "q": qsha, "view": "topCam"})[0]
        U = np.zeros((len(self.uniq), Q.shape[1]), dtype=np.float32)
        for i, u in enumerate(self.r2u):
            if U[u].any() and float(np.abs(U[u] - Q[i]).max()) > 1e-6:
                raise SystemExit("records of one TopCam image have different frozen features")
            U[u] = Q[i]
        return U

    def texts(self):
        p8 = self.cfg["phase8"]
        d = resolve_path(p8["dir"])
        T = read_json(d / "texts.json")
        uniq = sorted({s.lower() for arm in T.values() for v in arm.values() for s in v})
        from surgir_bench.knowledge_utilization import VERSION as KU_VERSION
        from surgir_bench.retrieval.encoders import make_encoder
        sig = self.assets["siglip2_cfg"]
        key = stable_hash({"encoder": "siglip2", "cfg": sig, "texts": sha256_text("\n".join(uniq)), "v": KU_VERSION,
                           "text_preprocess": make_encoder("siglip2", sig).TEXT_PREPROCESS})[:16]
        if key != p8["text_cache_key"]:
            raise SystemExit("Phase 8 text cache key differs from the frozen one")
        V = np.load(d / "_cache" / f"siglip2_phase8_texts_{key}.npz")["V"]
        return T, dict(zip(uniq, V))


# ---------------------------------------------------------------------------------------------------- features
def features(a) -> int:
    import torch
    c = Ctx(a, a.split)
    h0 = c.kb_hash()
    from surgir_bench.local_visual_matching.localization import generic_foreground as GF
    from surgir_bench.local_visual_matching.patch_encoder import PatchEncoder
    from surgir_bench.retrieval.encoders import make_encoder
    sig, _, _ = c.F.siglip2_config(c.cfg["encoder_settings"])
    e = make_encoder("siglip2", sig).load()
    pe = PatchEncoder(e, 384, batch_size=8)
    gcfg = load_yaml(resolve_path(c.cfg["localization_config"]))["localization"]["R03"]
    G = c.cfg["query_grounding"][a.split]
    pil, rep, manp = resolve_path(G["pilot"]), resolve_path(G["parsed"]), resolve_path(G["manifest"])
    if not (pil.exists() and rep.exists() and manp.exists()):
        raise SystemExit(f"{a.split}: Qwen query grounding outputs missing (Stage 2 for test: server run, sync, P2 re-parse)")
    P, A2, man = read_json(pil), read_json(rep), read_json(manp)["images"]
    if P.get("mock") or P.get("amendment") != "A1" or not (P.get("smoke_gate") or {}).get("pass"):
        raise SystemExit("query grounding is not an amendment-1 real run after a passing smoke gate")
    if P["manifest_sha256"] != sha256_file(manp) or A2["pilot_sha256"] != sha256_file(pil):
        raise SystemExit("query grounding pilot / parse do not belong to the frozen manifest")
    by_sha = {m["sha256"]: m["id"] for m in man}
    if set(by_sha) != {u["sha256"] for u in c.uniq}:
        raise SystemExit("query grounding manifest does not list exactly the unique TopCam images of the split")
    regs = {r["id"]: r["parsed_p2"]["regions"].get(c.cfg["query_grounding"]["region"]) for r in A2["rows"]}
    lat = {r["id"]: (r["latency_ms"], r["cache_hit"]) for r in P["rows"]}
    Qraw = c.raw_features()
    rows, R03p, QWp, RAWfresh = [], [], [], []
    for u in c.uniq:
        im = c.IN.load_query_image(c.data_root, u)
        W, H = im.size
        t0 = time.perf_counter()
        r = GF.localize("q", im, gcfg)
        t_loc = time.perf_counter() - t0
        rb = r["bbox_xyxy"]
        qid = by_sha[u["sha256"]]
        qb, why = TA.qwen_box(regs.get(qid), W, H)
        t0 = time.perf_counter()
        # one image per forward pass, as in 10B.1 / 10B.6 (batch composition changes MPS results at the 1e-7 level)
        o = [pe.encode([x])["pooled"][0] for x in (im, im.crop(tuple(rb)), im.crop(tuple(qb)))]
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        t_enc = time.perf_counter() - t0
        RAWfresh.append(o[0])
        R03p.append(o[1])
        QWp.append(o[2])
        rows.append({"sha256": u["sha256"], "grounding_id": qid, "size": [W, H], "r03_status": r["status"], "r03_box": rb, "qwen_box": qb,
                     "qwen_fallback": why, "qwen_latency_ms": lat[qid][0], "qwen_cache_hit": lat[qid][1],
                     "mac_r03_ms": round(1000 * t_loc, 1), "mac_encode3_ms": round(1000 * t_enc, 1)})
    RAWfresh = np.stack(RAWfresh)
    np.savez(c.out / "query_features.npz", raw=Qraw, r03=np.stack(R03p).astype(np.float32), qwen=np.stack(QWp).astype(np.float32),
             r2u=c.r2u, sha=np.array([u["sha256"] for u in c.uniq]))
    h1 = c.kb_hash()
    fb = [x for x in rows if x["qwen_fallback"]]
    write_json(c.out / "features_manifest.json", {"stage": "p10b7_features", "split": a.split, "created_at": utc_now(), "ground_truth_read": False,
                                                  "sideview_used": False, "n_records": len(c.ids), "n_unique_topcam": len(c.uniq),
                                                  "raw_fresh_vs_frozen_max_abs_diff": float(np.abs(RAWfresh - Qraw).max()),
                                                  "qwen_fallback": len(fb), "qwen_fallback_rate": round(len(fb) / len(rows), 4),
                                                  "grounding": {"pilot_sha256": sha256_file(pil), "parsed_sha256": sha256_file(rep), "manifest_sha256": sha256_file(manp),
                                                                "fingerprint": P["fingerprint"], "prompt_sha256": P["prompt_sha256"]},
                                                  "encoder": pe.identity(), "rows": rows, "features_sha256": sha256_file(c.out / "query_features.npz"),
                                                  "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}})
    print(a.split, len(c.uniq), "unique TopCam images; Qwen fallback", len(fb), "; raw fresh vs frozen", float(np.abs(RAWfresh - Qraw).max()))
    return 0 if h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- rank
def rank(a) -> int:
    c = Ctx(a, a.split)
    h0 = c.kb_hash()
    fm = read_json(c.out / "features_manifest.json")
    if fm["features_sha256"] != sha256_file(c.out / "query_features.npz"):
        raise SystemExit("query features changed after the features stage")
    Z = np.load(c.out / "query_features.npz")
    if not np.array_equal(Z["r2u"], c.r2u):
        raise SystemExit("record -> image layout differs")
    from surgir_bench.knowledge_utilization import scoring as S
    from surgir_bench.local_visual_matching import candidates as CA
    from surgir_bench.retrieval import diag, views
    MG = __import__("retrieval_mg")
    Rref = np.asarray(c.assets["R"])
    Ppool = np.load(resolve_path(c.cfg["reference_features"]["raw_p00"]))["ref_pooled"]
    qref = c.cfg["reference_features"]["qwen"]
    if not sha256_file(resolve_path(qref["path"])).startswith(qref["sha256"]):
        raise SystemExit("Qwen reference features changed")
    RQ = np.load(resolve_path(qref["path"]))[qref["key"]]
    if RQ.shape != Rref.shape:
        raise SystemExit("Qwen reference features do not match the 373 x 4 reference layout")
    rtm = lambda M: TA.rot_type_max(M, c.n_ang, c.ref_types, c.types)  # noqa: E731
    Qraw, Qr03, Qqw = Z["raw"], Z["r03"], Z["qwen"]
    T, E = c.texts()
    p8 = c.cfg["phase8"]
    U = {"A00": rtm(Qraw @ Rref.T), "A01": rtm(Qr03 @ Ppool.T), "A03": rtm(Qqw @ Rref.T), "A04": rtm(Qqw @ RQ.T), "R13": Qraw @ c.assets["T0"].T,
         "T02": S.text_scores([Qraw], E, c.types, {"agg": "mean_embedding", "texts": T[p8["text_arm"]]}),
         "K00": S.text_scores([Qraw], E, c.types, {"agg": "single", "texts": T[p8["zero_shot_arm"]]})}
    rec = {n: v[c.r2u] for n, v in U.items()}                     # per record (records of one image share the row)
    rows = lambda sc: [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in diag.rankings(sc, c.types, c.ids)]  # noqa: E731
    R = {"C00": rows(rec["K00"]), "C01": rows(rec["T02"]), "C02": rows(rec["A00"]), "C03": rows(rec["A01"]), "C04": rows(rec["A03"]), "C05": rows(rec["A04"])}
    R["C06"] = [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in views.r14_rows(diag.rankings(rec["A00"], c.types, c.ids),
                                                                                                diag.rankings(rec["R13"], c.types, c.ids), c.types)]
    k = int(p8["rrf_k"])
    fuse = lambda A, B: rows(np.stack([MG.rrf(x["ranking"], y["ranking"], c.types, k) for x, y in zip(A, B)]))  # noqa: E731
    R["C07"], R["C08"], R["C10"] = fuse(R["C02"], R["C01"]), fuse(R["C04"], R["C01"]), fuse(R["C05"], R["C01"])
    base = {r["sample_id"]: r["ranking"] for r in R["C07"]}
    rer = lambda sc: [{"sample_id": s, "ranking": CA.rrf_topk(base[s], dict(zip(c.types, sc[i])), 10, k)} for i, s in enumerate(c.ids)]  # noqa: E731
    R["C09"], R["C11"] = rer(rec["A03"]), rer(rec["A04"])
    d = c.out / "rankings"
    d.mkdir(exist_ok=True)
    specs = {}
    for n in METHODS:
        if [r["sample_id"] for r in R[n]] != c.ids or any(len(r["ranking"]) != len(c.types) for r in R[n]):
            raise SystemExit(f"{n}: rows out of order or incomplete candidate list")
        write_jsonl(d / f"{n}.jsonl", R[n])
        specs[n] = sha256_file(d / f"{n}.jsonl")
    np.savez(c.out / "type_scores.npz", types=np.array(c.types), **U)
    h1 = c.kb_hash()
    write_json(c.out / "rank_manifest.json", {"stage": "p10b7_rank", "split": a.split, "created_at": utc_now(), "ground_truth_read": False,
                                              "sideview_used": False, "features_sha256": fm["features_sha256"], "rankings": specs,
                                              "type_scores_sha256": sha256_file(c.out / "type_scores.npz"), "n_types": len(c.types),
                                              "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}})
    print(a.split, len(specs), "rankings written")
    return 0 if h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- verify (Stage 1, dev) / testcheck (Stage 3, GT-free)
def _load(d: Path, n: str) -> dict[str, list[str]]:
    return {r["sample_id"]: r["ranking"] for r in read_jsonl(d / f"{n}.jsonl")}


def structure_checks(c: Ctx, d: Path) -> dict:
    R = {n: _load(d, n) for n in METHODS}
    types = set(c.types)
    out = {"all_methods_94_types": all(set(v) == types for n in METHODS for v in R[n].values()),
           "C09_top10_set_and_tail": all(top10_structure_ok(R["C07"][s], R["C09"][s]) for s in c.ids),
           "C11_top10_set_and_tail": all(top10_structure_ok(R["C07"][s], R["C11"][s]) for s in c.ids),
           "C10_equals_independent_rrf": all(R["C10"][s] == TA.rrf_full(R["C05"][s], R["C01"][s], c.types, int(c.cfg["phase8"]["rrf_k"])) for s in c.ids),
           "C08_equals_independent_rrf": all(R["C08"][s] == TA.rrf_full(R["C04"][s], R["C01"][s], c.types, int(c.cfg["phase8"]["rrf_k"])) for s in c.ids),
           "records_of_one_image_share_rankings": all(R[n][s] == R[n][c.ids[int(np.flatnonzero(c.r2u == c.r2u[i])[0])]] for n in METHODS for i, s in enumerate(c.ids))}
    return out


def verify(a) -> int:
    c = Ctx(a, "dev")
    d = c.out / "rankings"
    F = c.cfg["dev_frozen"]
    b2, b6 = resolve_path(F["rankings_10b2"]), resolve_path(F["rankings_10b6"])
    pairs = {"C00": (b2, "B00"), "C01": (b2, "T02"), "C06": (b2, "B03"), "C07": (b2, "B04"), "C02": (b6, "A00"), "C03": (b6, "A01"), "C04": (b6, "A03"),
             "C05": (b6, "A04"), "C08": (b6, "F-Qwen"), "C09": (b6, "T10-Qwen")}
    checks, detail = {}, {}
    Z = np.load(c.out / "type_scores.npz")
    score_of = {"C00": "K00", "C01": "T02", "C02": "A00", "C03": "A01", "C04": "A03", "C05": "A04"}
    for n, (src, h) in pairs.items():
        mine, ref = _load(d, n), _load(src, h)
        diff = [s for s in c.ids if mine[s] != ref[s]]
        ok = not diff
        if diff and n in score_of:          # score-based ranking: accept only near-tie swaps (MPS batch numerics, <= 1e-5)
            U = Z[score_of[n]]
            ok = all(consistent_within(ref[s], dict(zip(c.types, U[c.r2u[c.ids.index(s)]])), 1e-5) for s in diff)
        detail[n] = {"frozen": h, "records_differing": len(diff), "exact": not diff}
        checks[f"{n}_equals_frozen_{h}" + ("" if not diff else "_up_to_1e-5_ties")] = ok
    checks.update(structure_checks(c, d))
    fm = read_json(c.out / "features_manifest.json")
    b1 = {r["image_id"]: r for r in read_json(resolve_path("retrieval/phase10b1_dev_v2/loc/R03_queries.json"))["results"]}
    sha2id = {m["sha256"]: (m["image_id"] if "image_id" in m else f"topCam:{m['sha256'][:16]}") for m in c.uniq}
    checks["r03_boxes_equal_10B1"] = all(x["r03_box"] == b1[sha2id[x["sha256"]]]["bbox_xyxy"] for x in fm["rows"])
    checks["raw_fresh_equals_frozen"] = fm["raw_fresh_vs_frozen_max_abs_diff"] <= 1e-5
    q6 = read_json(resolve_path("retrieval/phase10b6_dev_v2/trackA/qwen_manifest.json"))["boxes"]
    checks["qwen_boxes_equal_10B6"] = all(x["qwen_box"] == q6[x["grounding_id"]] for x in fm["rows"])
    res = {"stage": "p10b7_verify_dev", "created_at": utc_now(), "ground_truth_read": False, "accuracy_computed": False, "checks": checks,
           "reproduction_detail": detail}
    write_json(resolve_path("reports/phase10b7_stage1_verify.json"), res)
    bad = {k: v for k, v in checks.items() if not v}
    print(len(checks), "checks;", bad or "all Stage-1 checks pass")
    return 0 if not bad else 1


def testcheck(a) -> int:
    c = Ctx(a, "test")
    d = c.out / "rankings"
    t0 = resolve_path(c.cfg["test_frozen"]["rankings_10b0"])
    pairs = {"C01": "T04__top", "C02": "T01__top", "C06": "T03__top", "C07": "T05__top"}
    checks = {f"{n}_equals_10B0_{h}": all(_load(d, n)[s] == r for s, r in _load(t0, h).items()) and len(_load(t0, h)) == len(c.ids) for n, h in pairs.items()}
    checks.update(structure_checks(c, d))
    res = {"stage": "p10b7_testcheck", "created_at": utc_now(), "ground_truth_read": False, "checks": checks}
    write_json(resolve_path("reports/phase10b7_testcheck.json"), res)
    bad = {k: v for k, v in checks.items() if not v}
    print(len(checks), "checks;", bad or "all GT-free test checks pass")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["features", "rank", "verify", "testcheck"])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    return {"features": features, "rank": rank, "verify": verify, "testcheck": testcheck}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())

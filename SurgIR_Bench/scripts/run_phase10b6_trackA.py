#!/usr/bin/env python3
"""Phase 10B.6 Track A inference side: semantic global grounding for visual retrieval (docs/phase10b6_protocol.md
section 1). dev_v2 TopCam-only, 94 classes, 373 references. Never reads class GT; no SideView pixel, feature or score is
used (TopCam rows of 188-row frozen caches are selected on load).

  python scripts/run_phase10b6_trackA.py baselines   # step 1, GT-free: A00 / A01 / A02 / A05 / A05r and F-T02 / F-R03 from frozen caches
  python scripts/run_phase10b6_trackA.py qwen        # step 2, after the server run is synced and re-parsed (P2):
                                                     #   Qwen query boxes (frozen full-image fallback), crops -> pooled + tokens,
                                                     #   A03 / A06, F-Qwen, Top-10 re-ranking variants

Server (step 2, existing Qwen3.5-9B snapshot; resumable: every successful call is cached under the 10B.4 shared cache):
  python scripts/run_phase10b4_grounding.py smoke --server-config <yaml> --out retrieval/phase10b6_dev_v2/grounding --cache <shared cache>
  python scripts/run_phase10b4_grounding.py pilot --server-config <yaml> --out retrieval/phase10b6_dev_v2/grounding --cache <shared cache> \
      --manifest retrieval/phase10b6_dev_v2/grounding/query_manifest.json
Mac, after syncing retrieval/phase10b6_dev_v2/grounding/pilot.json:
  python scripts/phase10b4_reparse.py --pilot retrieval/phase10b6_dev_v2/grounding/pilot.json \
      --out retrieval/phase10b6_dev_v2/grounding/pilot_parsed_a2.json

Step 3 (only because the frozen reference gate passed): python scripts/phase10b6_reference_manifest.py (Mac) builds
retrieval/phase10b6_dev_v2/grounding_refs/reference_manifest.json; the server runs the same smoke / pilot commands with
--out retrieval/phase10b6_dev_v2/grounding_refs --manifest retrieval/phase10b6_dev_v2/grounding_refs/reference_manifest.json;
then on the Mac: phase10b4_reparse.py on grounding_refs/pilot.json, run_phase10b6_trackA.py references, eval_phase10b6_trackA.py.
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

from surgir_bench.common import ENV_OVERRIDES, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json, write_jsonl  # noqa: E402

CONFIG = "configs/phase10b6.yaml"
VALID = "OK"                                            # P2 status of a valid converted box


# ---------------------------------------------------------------------------------------------------- pure helpers (tested)
def qwen_box(region: dict | None, W: int, H: int) -> tuple[list[int], str | None]:
    """Frozen rule: the P2 instrument region if it is a valid box that is non-empty after outward rounding and clipping;
    otherwise the full image, with the reason. Never looks at labels or retrieval scores."""
    full = [0, 0, int(W), int(H)]
    if not region or region.get("status") != VALID or region.get("bbox") is None:
        return full, "no_valid_instrument_box" if region else "no_instrument_region"
    import math
    b = region["bbox"]
    x0, y0, x1, y1 = max(0, math.floor(b[0])), max(0, math.floor(b[1])), min(W, math.ceil(b[2])), min(H, math.ceil(b[3]))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return full, "empty_after_clip"
    return [int(x0), int(y0), int(x1), int(y1)], None


def rot_type_max(M_rot: np.ndarray, n_ang: int, ref_types: list[str], types: list[str]) -> np.ndarray:
    """[n, refs * angles] (angle-minor) -> [n, types]: max over the rotations, then over the type's references."""
    S = M_rot.reshape(M_rot.shape[0], -1, n_ang).max(axis=2)
    out = np.full((S.shape[0], len(types)), -np.inf)
    rt = np.array(ref_types)
    for j, t in enumerate(types):
        m = rt == t
        if m.any():
            out[:, j] = S[:, m].max(axis=1)
    return out


def ranking(scores: np.ndarray, types: list[str]) -> list[str]:
    """The frozen ranking rule (diag.order): best first, ties by type id, non-finite scores left out."""
    from surgir_bench.retrieval import diag
    return diag.order(np.asarray(scores, dtype=float), types)


def rrf_full(rank_a: list[str], rank_b: list[str], types: list[str], k: int = 60) -> list[str]:
    """Frozen RRF of two full rankings (R14 / F-T02 rule: a missing type gets rank len(types) + 1)."""
    pa = {t: i + 1 for i, t in enumerate(rank_a)}
    pb = {t: i + 1 for i, t in enumerate(rank_b)}
    big = len(types) + 1
    s = np.array([1.0 / (k + pa.get(t, big)) + 1.0 / (k + pb.get(t, big)) for t in types])
    return ranking(s, types)


# ---------------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, a):
        self.cfg = load_yaml(resolve_path(CONFIG))
        self.A = self.cfg["track_a"]
        for k, v in self.A["inputs"].items():
            if not sha256_file(resolve_path(v["path"])).startswith(v["sha256"]):
                raise SystemExit(f"frozen input {k} changed: {v['path']}")
        R3 = __import__("run_phase10b3")
        self.R3, self.c3 = R3, R3.Ctx(a)
        c = self.c3
        self.types, self.ref_types, self.n_ang = c.types, c.ref_types, c.n_ang
        self.ids, self.rec2t, self.cache_rows = c.ids, c.rec2t, c.cache_rows
        self.out = resolve_path(self.cfg["out_dir"]) / "trackA"
        self.out.mkdir(parents=True, exist_ok=True)
        self.first = np.array([int(np.flatnonzero(self.rec2t == j)[0]) for j in range(len(c.timgs))])

    def frozen(self, key: str) -> dict[str, list[str]]:
        return {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(self.A["inputs"][key]["path"]))}

    def rows(self, img_scores: np.ndarray) -> list[dict]:
        """Per-record rankings (records of one TopCam image share its scores)."""
        return [{"sample_id": s, "ranking": ranking(img_scores[self.rec2t[i]], self.types)} for i, s in enumerate(self.ids)]

    def write(self, name: str, rows: list[dict]) -> str:
        d = self.out / "rankings"
        d.mkdir(exist_ok=True)
        write_jsonl(d / f"{name}.jsonl", rows)
        return sha256_file(d / f"{name}.jsonl")


def integrate(c: Ctx, visual_rows: list[dict], t02: dict, k: int) -> list[dict]:
    return [{"sample_id": r["sample_id"], "ranking": rrf_full(r["ranking"], t02[r["sample_id"]], c.types, k)} for r in visual_rows]


def top10_rerank(c: Ctx, base: dict, img_scores: np.ndarray, k: int, rk: int) -> list[dict]:
    from surgir_bench.local_visual_matching import candidates as CA
    return [{"sample_id": s, "ranking": CA.rrf_topk(base[s], dict(zip(c.types, img_scores[c.rec2t[i]])), k, rk)} for i, s in enumerate(c.ids)]


# ---------------------------------------------------------------------------------------------------- baselines (step 1)
def baselines(a) -> int:
    c = Ctx(a)
    h0 = c.c3.kb_hash()
    I = c.A["inputs"]
    z = np.load(resolve_path(I["per_reference"]["path"]))
    if not (np.array_equal(z["rec2t"], c.rec2t) and np.array_equal(z["cache_rows"], np.array(c.cache_rows))):
        raise SystemExit("per_reference.npz rows do not match the dev_v2 TopCam layout")
    s5 = np.load(resolve_path(I["s00_r03_r03"]["path"]))["score"]
    if s5.shape[0] != 188:
        raise SystemExit("S00__R03__R03 is not the 188-row dev layout")
    A05_rot = np.asarray(s5[c.cache_rows])                      # TopCam rows only; the other rows are discarded unused
    del s5
    qR = np.asarray(np.load(resolve_path(I["q_r03_pooled"]["path"]), mmap_mode="r")[c.cache_rows])
    rR = np.load(resolve_path(I["ref_r03_pooled"]["path"]))
    rot = {"A00": z["O_rot"], "A01": z["G_rot"], "A02": qR @ rR.T, "A05": A05_rot, "A05r": z["L_rot"]}
    TS = {k: rot_type_max(v, c.n_ang, c.ref_types, c.types) for k, v in rot.items()}
    t02, f_t02, b01 = c.frozen("t02"), c.frozen("f_t02"), c.frozen("r12b_i2i")
    k = int(c.A["integration"]["k"])
    R = {n: c.rows(TS[n]) for n in TS}
    R["F-T02"] = integrate(c, R["A00"], t02, k)
    R["F-R03"] = integrate(c, R["A01"], t02, k)
    R["T10-R03"] = top10_rerank(c, f_t02, TS["A01"], 10, int(c.A["top10_rerank"]["rrf_k"]))
    R["K00"], R["T02"] = [{"sample_id": s, "ranking": c.frozen("k00_name_only")[s]} for s in c.ids], [{"sample_id": s, "ranking": t02[s]} for s in c.ids]
    b6 = np.load(resolve_path("retrieval/phase10b2_dev_v2/baselines/type_scores.npz"))
    checks = {"A00_equals_frozen_R12b": all(r["ranking"] == b01[r["sample_id"]] for r in R["A00"]),
              "F-T02_equals_frozen_B04": all(r["ranking"] == f_t02[r["sample_id"]] for r in R["F-T02"]),
              "A01_scores_equal_10B2_B06": float(np.abs(TS["A01"][c.rec2t] - b6["B06"]).max()) <= 1e-6,
              "A05r_scores_equal_10B2_B07": float(np.abs(TS["A05r"][c.rec2t] - b6["B07"]).max()) <= 1e-6}
    specs = {n: c.write(n, rows) for n, rows in R.items()}
    np.savez(c.out / "type_scores_baselines.npz", types=np.array(c.types), **{n: v for n, v in TS.items()})
    h1 = c.c3.kb_hash()
    write_json(c.out / "baselines_manifest.json", {"stage": "p10b6_trackA_baselines", "created_at": utc_now(), "ground_truth_read": False,
                                                   "sideview_used": False, "checks": checks, "rankings": specs,
                                                   "type_scores_sha256": sha256_file(c.out / "type_scores_baselines.npz"),
                                                   "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}})
    bad = {k_: v for k_, v in checks.items() if not v}
    print(len(specs), "rankings;", bad or "all regression checks pass")
    return 0 if not bad and h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- qwen (step 2)
def qwen(a) -> int:
    import torch
    c = Ctx(a)
    h0 = c.c3.kb_hash()
    G = c.A["grounding"]
    gd = resolve_path(G["out"])
    man_path = resolve_path(c.A["inputs"]["query_manifest"]["path"])
    pil, rep = gd / "pilot.json", gd / "pilot_parsed_a2.json"
    if not pil.exists() or not rep.exists():
        raise SystemExit("step 2 not ready: sync the server pilot.json and run scripts/phase10b4_reparse.py first")
    P, A2 = read_json(pil), read_json(rep)
    if P.get("mock") or P.get("amendment") != "A1" or not (P.get("smoke_gate") or {}).get("pass"):
        raise SystemExit("pilot.json is not an amendment-1 real run after a passing smoke gate")
    if P["manifest_sha256"] != sha256_file(man_path) or A2["pilot_sha256"] != sha256_file(pil):
        raise SystemExit("pilot.json / pilot_parsed_a2.json do not belong to the frozen 94-query manifest")
    man = read_json(man_path)["images"]
    regs = {r["id"]: r["parsed_p2"]["regions"].get(G["region"]) for r in A2["rows"]}
    lat = {r["id"]: (r["latency_ms"], r["cache_hit"], r["status"]) for r in P["rows"]}
    from surgir_bench.local_visual_matching import inputs as IN
    e, pe = c.c3.encoder()
    boxes, fb, pooled, toks, t_enc = [], {}, [], [], []
    for j, m in enumerate(man):
        meta = c.c3.timgs[j]
        if meta["sha256"] != m["sha256"]:
            raise SystemExit(f"{m['id']}: manifest order differs from the TopCam rows")
        W, H = m["size"]
        b, why = qwen_box(regs.get(m["id"]), W, H)
        boxes.append(b)
        if why:
            fb[m["id"]] = why
        im = IN.load_query_image(c.c3.data_root, meta)
        t0 = time.perf_counter()
        o = pe.encode([im.crop(tuple(b))])
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        t_enc.append(time.perf_counter() - t0)
        pooled.append(o["pooled"][0].astype(np.float32))
        toks.append(o["tokens"][0].astype(np.float16))
    Qp, Qt = np.stack(pooled), np.stack(toks).astype(np.float32)
    Rref = np.asarray(c.c3.assets["R"])
    from surgir_bench.local_visual_matching import matching_v2 as MV
    p10a = resolve_path("retrieval/phase10a_dev_v2")
    Ptok = np.concatenate([np.load(f) for f in sorted(x for x in (p10a / "native" / "ref_tokens").glob("tokens_*.npy") if not x.name.endswith(".pooled.npy"))])
    ust = lambda n: {"v": np.ones((n, 576)), "keep_hard": np.ones((n, 576), bool), "keep_dilated": np.ones((n, 576), bool), "w_soft": np.ones((n, 576)),  # noqa: E731
                     "bg": np.zeros((n, 576)), "u": np.zeros((n, 576)), "geo": np.zeros(n, bool), "core": np.zeros((n, 576), bool)}
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    A06_rot = MV.match_variants(torch, dev, Qt, Ptok, ust(len(Qt)), ust(Ptok.shape[0]), ["S00"], 0.0, 0.0, True, 8, 16, diag=False)["S00"]
    t_s00 = time.perf_counter() - t0
    TS = {"A03": rot_type_max(Qp @ Rref.T, c.n_ang, c.ref_types, c.types), "A06": rot_type_max(A06_rot, c.n_ang, c.ref_types, c.types)}
    t02, f_t02 = c.frozen("t02"), c.frozen("f_t02")
    k = int(c.A["integration"]["k"])
    R = {n: c.rows(TS[n]) for n in TS}
    R["F-Qwen"] = integrate(c, R["A03"], t02, k)
    R["F-Qwen-S00"] = integrate(c, R["A06"], t02, k)
    R["T10-Qwen"] = top10_rerank(c, f_t02, TS["A03"], 10, int(c.A["top10_rerank"]["rrf_k"]))
    specs = {n: c.write(n, rows) for n, rows in R.items()}
    np.savez(c.out / "type_scores_qwen.npz", types=np.array(c.types), boxes=np.array(boxes), **TS)
    calls = [v for v in lat.values() if not v[1] and v[0] is not None]
    h1 = c.c3.kb_hash()
    write_json(c.out / "qwen_manifest.json", {"stage": "p10b6_trackA_qwen", "created_at": utc_now(), "ground_truth_read": False, "sideview_used": False,
                                              "pilot_sha256": sha256_file(pil), "parsed_sha256": sha256_file(rep), "n_queries": len(man),
                                              "fallback": fb, "fallback_rate": round(len(fb) / len(man), 4), "grounding_coverage": round(1 - len(fb) / len(man), 4),
                                              "boxes": {m["id"]: b for m, b in zip(man, boxes)},
                                              "latency": {"qwen_new_calls": len(calls), "qwen_ms_median": float(np.median([v[0] for v in calls])) if calls else None,
                                                          "cache_hits": sum(v[1] for v in lat.values()), "mac_crop_encode_ms_median": round(1000 * float(np.median(t_enc)), 1),
                                                          "mac_s00_all_queries_s": round(t_s00, 1)},
                                              "rankings": specs, "type_scores_sha256": sha256_file(c.out / "type_scores_qwen.npz"),
                                              "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}})
    print(len(man), "queries; fallback", len(fb), "; rankings", list(specs))
    return 0 if h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- references (step 3)
REF_OUT = "retrieval/phase10b6_dev_v2/grounding_refs"


def check_reference_manifest(man: list[dict], reps: list[dict], sha_of) -> None:
    """The step-3 manifest must list all KB references in KB order (ids F000.., same files and sha256)."""
    if len(man) != len(reps):
        raise SystemExit(f"reference manifest has {len(man)} rows, the KB {len(reps)}")
    for n, (e, r) in enumerate(zip(man, reps)):
        if e["id"] != f"F{n:03d}" or e["rel_path"] != r["file"] or e["sha256"] != sha_of(r):
            raise SystemExit(f"{e['id']}: reference manifest does not match the KB order / files")


def references(a) -> int:
    """Step 3 (only after the frozen reference gate passed): Qwen instrument boxes on all 373 references (frozen full-image
    fallback), crops at 0 / 90 / 180 / 270 degrees -> pooled + tokens; A04 (pooled) and A07 (S00) against the Qwen query crops."""
    import torch
    c = Ctx(a)
    h0 = c.c3.kb_hash()
    ev = resolve_path("reports/phase10b6_trackA_eval.json")
    if not ev.exists() or not read_json(ev)["reference_gate"]["pass"]:
        raise SystemExit("step 3 runs only after the step-2 evaluation passed the frozen reference gate (protocol section 1.6)")
    gd = resolve_path(REF_OUT)
    man_path, pil, rep = gd / "reference_manifest.json", gd / "pilot.json", gd / "pilot_parsed_a2.json"
    if not pil.exists() or not rep.exists():
        raise SystemExit("step 3 not ready: sync the server grounding_refs/pilot.json and run scripts/phase10b4_reparse.py first")
    P, A2 = read_json(pil), read_json(rep)
    if P.get("mock") or P.get("amendment") != "A1" or not (P.get("smoke_gate") or {}).get("pass"):
        raise SystemExit("grounding_refs/pilot.json is not an amendment-1 real run after a passing smoke gate")
    if P["manifest_sha256"] != sha256_file(man_path) or A2["pilot_sha256"] != sha256_file(pil):
        raise SystemExit("grounding_refs pilot / parse do not belong to the reference manifest")
    fkb = c.c3.assets["fkb"]
    man = read_json(man_path)["images"]
    check_reference_manifest(man, c.c3.reps, lambda r: sha256_file(fkb.root / r["file"]))
    regs = {r["id"]: r["parsed_p2"]["regions"].get(c.A["grounding"]["region"]) for r in A2["rows"]}
    from surgir_bench.local_visual_matching import inputs as IN
    from surgir_bench.local_visual_matching import matching_v2 as MV
    e, pe = c.c3.encoder()
    angles, n_ang = c.c3.angles, c.n_ang
    tok_path = c.out / "ref_qwen_tokens.npy"
    RT = np.lib.format.open_memmap(tok_path, mode="w+", dtype=np.float32, shape=(len(man) * n_ang, 576, 768))
    RP = np.zeros((len(man) * n_ang, 768), dtype=np.float32)
    boxes, fb, share = {}, {}, []
    t0 = time.perf_counter()
    for n, m in enumerate(man):
        W, H = m["size"]
        b, why = qwen_box(regs.get(m["id"]), W, H)
        boxes[m["id"]] = b
        if why:
            fb[m["id"]] = why
        share.append((b[2] - b[0]) * (b[3] - b[1]) / (W * H))
        cr = IN.load_reference(fkb, c.c3.reps[n]).convert("RGB").crop(tuple(b))
        o = pe.encode([cr.rotate(g, expand=True) if g else cr for g in angles])
        RP[n * n_ang:(n + 1) * n_ang] = o["pooled"]
        RT[n * n_ang:(n + 1) * n_ang] = o["tokens"]
    RT.flush()
    t_ref = time.perf_counter() - t0
    # Qwen query crops again (same boxes as step 2); regression: A03 reproduces from the re-encoded pooled features
    qm = read_json(c.out / "qwen_manifest.json")
    qmeta = read_json(resolve_path(c.A["inputs"]["query_manifest"]["path"]))["images"]
    Qp, Qt = [], []
    for j, m in enumerate(qmeta):
        im = IN.load_query_image(c.c3.data_root, c.c3.timgs[j])
        o = pe.encode([im.crop(tuple(qm["boxes"][m["id"]]))])
        Qp.append(o["pooled"][0])
        Qt.append(o["tokens"][0])
    Qp, Qt = np.stack(Qp).astype(np.float32), np.stack(Qt).astype(np.float32)
    old = np.load(c.out / "type_scores_qwen.npz")
    a03 = rot_type_max(Qp @ np.asarray(c.c3.assets["R"]).T, n_ang, c.ref_types, c.types)
    reg_diff = float(np.abs(a03 - old["A03"]).max())
    ust = lambda k: {"v": np.ones((k, 576)), "keep_hard": np.ones((k, 576), bool), "keep_dilated": np.ones((k, 576), bool), "w_soft": np.ones((k, 576)),  # noqa: E731
                     "bg": np.zeros((k, 576)), "u": np.zeros((k, 576)), "geo": np.zeros(k, bool), "core": np.zeros((k, 576), bool)}
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    RTr = np.load(tok_path, mmap_mode="r")
    A07_rot = MV.match_variants(torch, dev, Qt, RTr, ust(len(Qt)), ust(RTr.shape[0]), ["S00"], 0.0, 0.0, True, 8, 16, diag=False)["S00"]
    t_s00 = time.perf_counter() - t0
    TS = {"A04": rot_type_max(Qp @ RP.T, n_ang, c.ref_types, c.types), "A07": rot_type_max(A07_rot, n_ang, c.ref_types, c.types)}
    R = {n: c.rows(TS[n]) for n in TS}
    specs = {n: c.write(n, rows) for n, rows in R.items()}
    np.savez(c.out / "type_scores_refs.npz", types=np.array(c.types), ref_pooled=RP, **TS)
    lat = [r["latency_ms"] for r in P["rows"] if not r["cache_hit"] and r["latency_ms"] is not None]
    h1 = c.c3.kb_hash()
    write_json(c.out / "references_manifest.json", {"stage": "p10b6_trackA_references", "created_at": utc_now(), "ground_truth_read": False,
                                                    "pilot_sha256": sha256_file(pil), "parsed_sha256": sha256_file(rep), "n_references": len(man),
                                                    "fallback": fb, "fallback_rate": round(len(fb) / len(man), 4), "boxes": boxes,
                                                    "box_area_share": {"median": round(float(np.median(share)), 4), "below_0.90": round(float(np.mean([s < 0.9 for s in share])), 4)},
                                                    "regression_A03_max_abs_diff": reg_diff,
                                                    "latency": {"qwen_new_calls": len(lat), "qwen_ms_median": float(np.median(lat)) if lat else None,
                                                                "cache_hits": P["summary"]["cache_hits"], "mac_reference_encode_s": round(t_ref, 1), "mac_s00_s": round(t_s00, 1)},
                                                    "rankings": specs, "type_scores_sha256": sha256_file(c.out / "type_scores_refs.npz"),
                                                    "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}})
    print(len(man), "references; fallback", len(fb), "; A03 regression", reg_diff, "; rankings", list(specs))
    return 0 if h0 == h1 and reg_diff <= 1e-4 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["baselines", "qwen", "references"])
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    return {"baselines": baselines, "qwen": qwen, "references": references}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())

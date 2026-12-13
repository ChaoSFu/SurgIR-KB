#!/usr/bin/env python3
"""Phase 10B.6 Track B inference side: region-aware token matching on the 60 Phase 10B.4 pilot images
(docs/phase10b6_protocol.md section 2). Never reads class GT; no Qwen call; no SideView pixel.

  python scripts/run_phase10b6_trackB.py      # -> retrieval/phase10b6_dev_v2/trackB/{scores.json, masks.npz, pooled.npz}

Whole ROI = the Qwen instrument box (P2) on both sides, encoded once (pooled + 24 x 24 tokens). Region tokens are the whole-ROI
tokens whose patch centre (mapped back to original pixels) lies inside the region box; references are encoded at
0 / 90 / 180 / 270 degrees and the selection mask is rotated with np.rot90. S00 = matching_v2 uniform symmetric NN with the
selected tokens weighted 1 and the others 0 on both sides. Type score = max over the type's pilot references x angles.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import ENV_OVERRIDES, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402

CONFIG = "configs/phase10b6.yaml"
SOURCES = ("q", "h")                                    # Qwen (P2) / human-reviewed region boxes
ARMS = ("B00", "B01") + tuple(f"{b}-{s}" for b in ("B02", "B03", "B04", "B05", "B06", "B07") for s in SOURCES)


# ---------------------------------------------------------------------------------------------------- pure helpers (tested)
def token_mask(box, roi, side: int = 24) -> np.ndarray:
    """[side, side] bool: tokens of the ROI crop (plain-resized to a square grid) whose patch centre, mapped back to
    original pixels, lies inside the half-open box [x0, x1) x [y0, y1). box None -> all False."""
    m = np.zeros((side, side), dtype=bool)
    if box is None:
        return m
    rx0, ry0, rx1, ry1 = roi
    w, h = rx1 - rx0, ry1 - ry0
    cx = rx0 + (np.arange(side) + 0.5) * w / side
    cy = ry0 + (np.arange(side) + 0.5) * h / side
    inx = (cx >= box[0]) & (cx < box[2])
    iny = (cy >= box[1]) & (cy < box[3])
    return iny[:, None] & inx[None, :]


def rotate_mask(m: np.ndarray, angle: int) -> np.ndarray:
    """Mask of the crop rotated counter-clockwise by `angle` (PIL Image.rotate(angle, expand=True)) and plain-resized."""
    if angle % 90:
        raise ValueError("only multiples of 90 degrees")
    return np.rot90(m, k=(angle // 90) % 4)


def block_shape(m: np.ndarray) -> tuple[int, int] | None:
    """(rows, cols) of the bounding block of a non-empty mask (a centre-in-box selection is always a full block)."""
    if not m.any():
        return None
    r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return int(r[-1] - r[0] + 1), int(c[-1] - c[0] + 1)


def random_block(shape: tuple[int, int] | None, seed: tuple, side: int = 24) -> np.ndarray:
    """Uniformly placed block of the given grid shape (frozen seed sequence)."""
    m = np.zeros((side, side), dtype=bool)
    if shape is None:
        return m
    h, w = shape
    rng = np.random.default_rng(list(seed))
    r0, c0 = int(rng.integers(0, side - h + 1)), int(rng.integers(0, side - w + 1))
    m[r0:r0 + h, c0:c0 + w] = True
    return m


def zscore_combine(a: dict, b: dict) -> dict:
    """0.5 z(a) + 0.5 z(b) over the keys where both are present (mean / sd over those entries; GT-free)."""
    keys = [k for k in a if a[k] is not None and b.get(k) is not None]
    if len(keys) < 2:
        return {k: None for k in a}
    va, vb = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    za, zb = (va - va.mean()) / (va.std() or 1.0), (vb - vb.mean()) / (vb.std() or 1.0)
    out = {k: None for k in a}
    out.update({k: float(0.5 * x + 0.5 * y) for k, x, y in zip(keys, za, zb)})
    return out


def store(v: np.ndarray) -> dict:
    """matching_v2 info store with per-token weights v ([n, 576]); S00 uses v (weights) and v > 0 (targets)."""
    n, m = v.shape
    return {"v": v.astype(np.float64), "keep_hard": v > 0, "keep_dilated": v > 0, "w_soft": v.astype(np.float64), "bg": np.zeros((n, m)),
            "u": np.zeros((n, m)), "geo": np.zeros(n, dtype=bool), "core": v > 0}


# ---------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    import torch
    from surgir_bench.local_visual_matching import matching_v2 as MV
    cfg = load_yaml(resolve_path(CONFIG))["track_b"]
    for k, v in cfg["inputs"].items():
        if not sha256_file(resolve_path(v["path"])).startswith(v["sha256"]):
            raise SystemExit(f"frozen input {k} changed")
    RUN5 = __import__("run_phase10b5")
    c5 = RUN5.Ctx(a)
    R3, c3 = c5.r3()
    h0 = c3.kb_hash()
    B = read_json(resolve_path(cfg["inputs"]["boxes_10b5"]["path"]))
    p2 = {r["id"]: r["parsed_p2"]["regions"] for r in read_json(resolve_path(cfg["inputs"]["grounding_p2"]["path"]))["rows"]}
    ann = read_json(resolve_path(cfg["inputs"]["annotations"]["path"]))["images"]
    rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(cfg["inputs"]["f_t02"]["path"]))}
    side, angles, K = int(cfg["grid"]["side"]), [int(x) for x in cfg["reference_angles"]], int(cfg["random_regions"]["draws"])
    seed0 = int(cfg["random_regions"]["seed"])
    imgs = B["images"]
    Q = [x for x in imgs if x["kind"] == "query"]
    R = [x for x in imgs if x["kind"] == "reference"]
    regions = {}
    for x in imgs:
        W, H = x["size"]
        roi = x["boxes"]["V02"] or [0, 0, W, H]
        hq, _ = RUN5.clean_box((p2[x["id"]].get("handle") or {}).get("bbox"), W, H)
        hh, _ = RUN5.clean_box(ann[x["id"]]["boxes"].get("handle"), W, H)
        regions[x["id"]] = {"roi": roi, "roi_fallback": x["boxes"]["V02"] is None, "we-q": x["boxes"]["V03"], "we-h": x["boxes"]["V05"],
                            "ha-q": hq, "ha-h": hh}
    # ---- encode (whole ROI and working-end crops), queries at 0 degrees, references at all angles
    e, pe = c3.encoder()
    t0 = time.perf_counter()
    feats = {}                                           # (kind, id, angle) -> pooled / tokens
    for x in imgs:
        im = RUN5.load_image(c5, x)
        rg = regions[x["id"]]
        crops = {"whole": im.crop(tuple(rg["roi"])), "we-q": im.crop(tuple(rg["we-q"])) if rg["we-q"] else None,
                 "we-h": im.crop(tuple(rg["we-h"])) if rg["we-h"] else None}
        for name, cr in crops.items():
            if cr is None:
                continue
            angs = angles if x["kind"] == "reference" else [0]
            out = pe.encode([cr.rotate(g, expand=True) if g else cr for g in angs])
            for g, pv, tv in zip(angs, out["pooled"], out["tokens"]):
                feats[(name, x["id"], g)] = (pv.astype(np.float32), tv.astype(np.float32))
    t_enc = time.perf_counter() - t0
    # ---- masks (angle 0), token counts, region areas
    masks, stats = {}, {}
    for x in imgs:
        rg = regions[x["id"]]
        st = {"roi": rg["roi"], "roi_area_px": (rg["roi"][2] - rg["roi"][0]) * (rg["roi"][3] - rg["roi"][1])}
        for r in ("we-q", "we-h", "ha-q", "ha-h"):
            m = token_mask(rg[r], rg["roi"], side)
            masks[(x["id"], r)] = m
            b = rg[r]
            a_px = 0 if b is None else max(0, min(b[2], rg["roi"][2]) - max(b[0], rg["roi"][0])) * max(0, min(b[3], rg["roi"][3]) - max(b[1], rg["roi"][1]))
            st[r] = {"tokens": int(m.sum()), "area_px_in_roi": int(a_px), "area_share_of_roi": round(a_px / st["roi_area_px"], 4), "block": block_shape(m)}
        for s in SOURCES:
            shp = block_shape(masks[(x["id"], f"we-{s}")])
            code = (0 if x["kind"] == "query" else 1, int(x["id"][1:]))
            for k in range(K):
                masks[(x["id"], f"rand-{s}-{k}")] = random_block(shp, (seed0, *code, k), side)
        stats[x["id"]] = st
    # ---- S00 over all query x reference-angle pairs for every token selection
    qids = [x["id"] for x in Q]
    rcols = [(x["id"], g) for x in R for g in angles]
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    def s00(name_q: str, name_r: str, mask_name: str | None) -> np.ndarray:
        Qt = np.stack([feats[(name_q, i, 0)][1] for i in qids])
        Pt = np.stack([feats[(name_r, i, g)][1] for i, g in rcols])
        if mask_name is None:
            vq, vp = np.ones((len(qids), side * side)), np.ones((len(rcols), side * side))
        else:
            vq = np.stack([masks[(i, mask_name)].reshape(-1) for i in qids]).astype(float)
            vp = np.stack([rotate_mask(masks[(i, mask_name)], g).reshape(-1) for i, g in rcols]).astype(float)
        S = MV.match_variants(torch, dev, Qt, Pt, store(vq), store(vp), ["S00"], 0.0, 0.0, True, 8, 16, diag=False)["S00"]
        S[vq.sum(1) == 0, :] = np.nan
        S[:, vp.sum(1) == 0] = np.nan
        return S

    def pooled(name: str) -> np.ndarray:
        Qp = np.stack([feats[(name, i, 0)][0] for i in qids])
        Pp = np.stack([feats[(name, i, g)][0] if (name, i, g) in feats else np.full(Qp.shape[1], np.nan) for i, g in rcols])
        return Qp @ Pp.T

    t0 = time.perf_counter()
    M = {"B00": pooled("whole"), "B01": s00("whole", "whole", None)}
    for s in SOURCES:
        M[f"B02-{s}"] = pooled(f"we-{s}")
        M[f"B03-{s}"] = s00(f"we-{s}", f"we-{s}", None)
        M[f"B04-{s}"] = s00("whole", "whole", f"we-{s}")
        M[f"B05-{s}"] = s00("whole", "whole", f"ha-{s}")
        for k in range(K):
            M[f"B06-{s}#{k}"] = s00("whole", "whole", f"rand-{s}-{k}")
    t_match = time.perf_counter() - t0
    # ---- type scores over the Top-10 types that have a pilot reference
    by_type = defaultdict(list)
    for x in R:
        by_type[x["type_id"]].append(x["id"])
    col = {k: j for j, k in enumerate(rcols)}

    def tscore(Mx: np.ndarray, qi: int, t: str) -> float | None:
        cols = [col[(r, g)] for r in by_type.get(t, []) for g in angles]
        v = Mx[qi, cols] if cols else np.array([])
        v = v[~np.isnan(v)]
        return float(v.max()) if v.size else None

    S = []
    for qi, q in enumerate(Q):
        head = rk[q["first_record"]][:10]
        types = [t for t in head if by_type.get(t)]
        rec = {"id": q["id"], "first_record": q["first_record"], "head": head, "types": {t: {} for t in types}}
        for t in types:
            for m, Mx in M.items():
                rec["types"][t][m] = tscore(Mx, qi, t)
        S.append(rec)
    for s in SOURCES:                                   # B06: per draw scores kept; B07: frozen z-score combination
        a_ = {(r["id"], t): r["types"][t]["B00"] for r in S for t in r["types"]}
        b_ = {(r["id"], t): r["types"][t][f"B04-{s}"] for r in S for t in r["types"]}
        comb = zscore_combine(a_, b_)
        for r in S:
            for t in r["types"]:
                r["types"][t][f"B07-{s}"] = comb[(r["id"], t)]
                r["types"][t][f"B06-{s}"] = [r["types"][t].pop(f"B06-{s}#{k}") for k in range(K)]
    out = resolve_path(load_yaml(resolve_path(CONFIG))["out_dir"]) / "trackB"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "masks.npz", **{f"{i}|{r}": m for (i, r), m in masks.items()})
    np.savez(out / "pooled.npz", **{f"{n}|{i}|{g}": v[0] for (n, i, g), v in feats.items()})
    h1 = c3.kb_hash()
    write_json(out / "scores.json", {"stage": "p10b6_trackB", "created_at": utc_now(), "ground_truth_read": False, "qwen_called": False,
                                     "encoder": pe.identity(), "device": dev, "grid": cfg["grid"], "angles": angles, "random_draws": K,
                                     "inputs": {k: sha256_file(resolve_path(v["path"])) for k, v in cfg["inputs"].items()},
                                     "timing_s": {"encode": round(t_enc, 1), "match": round(t_match, 1)}, "n_crops": len(feats),
                                     "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "region_stats": stats, "queries": S,
                                     "masks_sha256": sha256_file(out / "masks.npz")})
    print(len(feats), "crops;", len(S), "queries; encode", round(t_enc, 1), "s; match", round(t_match, 1), "s; KB unchanged", h0 == h1)
    return 0 if h0 == h1 else 1


if __name__ == "__main__":
    sys.exit(main())

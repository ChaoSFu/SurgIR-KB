#!/usr/bin/env python3
"""Phase 10A+ ranking side (docs/phase10aplus_protocol.md). Never reads GT; dev_v2 only; native 384 only.

  python scripts/phase10aplus_engine.py prepare --prep P00|P01|P02|P03     # masks, plans, patch shares, weights, axes (+ tokens for P01-P03)
  python scripts/phase10aplus_engine.py match --prep P00 --names S00,M01,M02,M03,M04,S01,S02
  python scripts/phase10aplus_engine.py supports --prep P00 --names S00,S01,S02
  python scripts/phase10aplus_engine.py rank                               # every arm whose prerequisites are decided
  python scripts/phase10aplus_engine.py timing

Module selection (protocol section 11) needs evaluation results: scripts/phase10aplus_eval.py writes only module ids to
retrieval/phase10aplus_dev_v2/selection.json; `rank` reads them and computes the next arms. Phase 10A caches are read
only (P00 tokens, pair scores, type scores); every output goes to retrieval/phase10aplus_dev_v2.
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
from surgir_bench.local_visual_matching import candidate_contrast as CC  # noqa: E402
from surgir_bench.local_visual_matching import candidates as CA  # noqa: E402
from surgir_bench.local_visual_matching import diagnostics_v2 as DG  # noqa: E402
from surgir_bench.local_visual_matching import foreground_patches as FP  # noqa: E402
from surgir_bench.local_visual_matching import foreground_weighting as FW  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching import matching_v2 as MV  # noqa: E402
from surgir_bench.local_visual_matching import preprocessing as PP  # noqa: E402
from surgir_bench.local_visual_matching import spatial_coordinates as SC  # noqa: E402
from surgir_bench.local_visual_matching import view_aggregation as VA  # noqa: E402
from surgir_bench.local_visual_matching.matching import symmetric  # noqa: E402
from surgir_bench.local_visual_matching.patch_cache import cache_key  # noqa: E402
from surgir_bench.local_visual_matching.patch_encoder import PatchEncoder, l2n_rows  # noqa: E402
from surgir_bench.retrieval import diag, stage2  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402

CONFIG = "configs/phase10aplus.yaml"
GRID, PATCH = 24, 16
GENS = {"R14": "R14", "F-T02": "F-T02", "F-A07": "F-A07"}
PLUS = {"prep": PP.PREP_VERSION, "fgw": FW.FGW_VERSION, "geo": SC.GEO_VERSION, "match": MV.MATCH_VERSION, "cclm": CC.CCLM_VERSION,
        "vagg": VA.VAGG_VERSION}


def fname(n: str) -> str:
    return n.replace("@", "__").replace("#", "_only_")


# ---------------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, a):
        self.a = a
        self.cfg = load_yaml(resolve_path(CONFIG))
        self.base = load_yaml(resolve_path(self.cfg["base_config"]))
        self.kb = resolve_path(a.kb_root)
        self.sl_path = resolve_path(self.cfg["sample_list"])
        self.ids, _ = IN.dev_ids(self.sl_path)
        self.bench = resolve_path(a.benchmark_root)
        self.data_root = resolve_path(a.dataset_root)
        self.assets = F.load_assets(self.kb, own_cache=None)
        self.types, self.ref_types, self.angles = self.assets["types"], self.assets["ref_types"], self.assets["angles"]
        self.reps = self.assets["fkb"].reps
        self.p10 = resolve_path(self.cfg["phase10a_dir"])
        self.p8 = resolve_path(self.cfg["phase8_dir"])
        self.out = resolve_path(self.cfg["out_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.audit10 = read_json(self.p10 / "audit" / "audit.json")
        if not all(self.audit10["checks"].values()):
            raise SystemExit("the Phase 10A audit did not pass")
        self.qidx = IN.query_index(self.bench / "questions.jsonl", self.ids)
        self.qimgs = self.qidx["images"]
        self.top_rows, self.side_rows = self.qidx["top_rows"], self.qidx["side_rows"]
        self.n_ang = len(self.angles)
        self.a0 = self.angles.index(0)
        self.upright = np.arange(self.a0, len(self.reps) * self.n_ang, self.n_ang)
        self.top_q = np.array([i for i, m in enumerate(self.qimgs) if m["view"] == "topCam"])
        self.side_q = np.array([i for i, m in enumerate(self.qimgs) if m["view"] == "sideView"])

    def kb_hash(self):
        if str(self.kb / "src") not in sys.path:
            sys.path.insert(0, str(self.kb / "src"))
        from surgir_kb.kb_v2.registry import kb_v1_hash
        return kb_v1_hash(self.kb / "data")

    def frozen(self):
        fr = {m: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path("retrieval/diag_dev_v2") / m / "rankings.jsonl")} for m in ("R12b", "R13", "R14")}
        for m in ("K00", "F-T02", "F-A07"):
            fr[m] = {r["sample_id"]: r["ranking"] for r in read_jsonl(self.p8 / "rankings" / f"{m}.jsonl")}
        return fr

    def fingerprint(self, ident: dict | None = None) -> dict:
        man = read_json(self.p10 / "native" / "manifest.json")
        return {"phase10a": man["fingerprint"], "plus": PLUS, **({"encoder_run": ident} if ident else {})}

    def selection(self) -> dict:
        p = self.out / "selection.json"
        return read_json(p) if p.exists() else {}


def mem(torch):
    o = {"rss_max_GiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30), 3)}
    if torch.backends.mps.is_available():
        o["mps_driver_GiB"] = round(torch.mps.driver_allocated_memory() / (1 << 30), 3)
    return o


def sync(torch, dev):
    if str(dev).startswith("mps"):
        torch.mps.synchronize()


def load_encoder(c: Ctx):
    from surgir_bench.retrieval.encoders import make_encoder
    sig, _, _ = F.siglip2_config(c.base["encoder_settings"])
    e = make_encoder("siglip2", sig).load()
    return e, PatchEncoder(e, int(c.cfg["image_size"]), batch_size=8)


def encode_pixels(pe: PatchEncoder, px: list) -> tuple[np.ndarray, np.ndarray]:
    torch = pe.enc.torch
    pooled, tokens = [], []
    for i in range(0, len(px), pe.batch_size):
        x = torch.stack(px[i:i + pe.batch_size]).to(pe.enc.dev)
        with torch.no_grad():
            o = pe.enc.model.vision_model(pixel_values=x, interpolate_pos_encoding=False)
        h = o.last_hidden_state
        if h.shape[1] != pe.grid * pe.grid:
            raise RuntimeError(f"{h.shape[1]} tokens, expected {pe.grid ** 2}")
        pooled.append(l2n_rows(o.pooler_output.float().cpu().numpy()))
        tokens.append(l2n_rows(h.float().cpu().numpy()).astype(np.float32))
    return np.concatenate(pooled), np.concatenate(tokens)


# ---------------------------------------------------------------------------------------------------- prepare
def image_info(im, prep, kind, view, form, cfg) -> tuple[dict, dict, object]:
    fg = cfg["foreground"]
    g = cfg["geometry"]
    mask = PP.source_mask(im, kind, view, form)
    pl = PP.plan(im, prep, mask, kind, cfg["preprocessing"]["safe_roi"], int(cfg["image_size"]))
    v, f = PP.patch_fractions(pl, mask, GRID, PATCH)
    W = FW.image_weights(f, v, bool(mask.any()), fg, GRID)
    ax = SC.axis(f, W["fg_reliable"], GRID, PATCH, fg["tau"], g["min_anisotropy"], g["min_extent_px"])
    row = {"v": v, "f": f, "keep_hard": W["keep_hard"], "keep_dilated": W["keep_dilated"], "w_soft": W["w_soft"], "bg": W["bg"],
           "u": ax["u"], "geo": ax["reliable"], "core": (f >= fg["tau"]) & W["fg_reliable"], "fg_reliable": W["fg_reliable"]}
    x0, y0, x1, y1 = pl["box"]
    sub = mask[y0:y1, x0:x1]
    from scipy import ndimage as ndi
    meta = {"plan": pl, "fg_reason": W["fg_reason"], "hard_status": W["hard_status"], "mask_pixel_share_source": round(float(mask.mean()), 6),
            "mask_pixel_share_input": round(float(sub.mean()) if sub.size else 0.0, 6), "fg_share_valid": round(W["share_valid"], 6),
            "patch_mass": round(W["mass"], 4), "kept_hard": int(W["keep_hard"].sum()), "valid_patches": int((v > 0).sum()),
            "full_valid_patches": int((v >= 1 - 1e-9).sum()), "padding_patches": int((v <= 0).sum()), "effective_weight": round(float(W["w_soft"].sum()), 4),
            "components": int(ndi.label(sub)[1]) if sub.size else 0, "axis": {k: ax[k] for k in ("reliable", "reason", "anisotropy", "extent_px")},
            "axis_extent_over_diag": round(ax["extent_px"] / (np.sqrt(2) * pl["size"]), 4) if ax["extent_px"] else None}
    return row, meta, pl


ROW_KEYS = ("v", "f", "keep_hard", "keep_dilated", "w_soft", "bg", "u", "geo", "core", "fg_reliable")


def stack_rows(rows: list[dict]) -> dict:
    return {k: np.stack([np.asarray(r[k]) for r in rows]) for k in ROW_KEYS}


def prepare(a) -> int:
    c = Ctx(a)
    prep = a.prep
    h0 = c.kb_hash()
    pdir = c.out / f"prep_{prep}"
    pdir.mkdir(parents=True, exist_ok=True)
    encode = prep != "P00"
    ip = None
    if encode:
        e, pe = load_encoder(c)
        ip = e.processor.image_processor
        torch = e.torch
        ident = pe.identity()
        fp = c.fingerprint(ident)
    else:
        fp = c.fingerprint()
    key = cache_key(fp, "plus_prep", prep=prep, images=[(m["view"], m["sha256"]) for m in c.qimgs], refs=[r["image_id"] for r in c.reps],
                    angles=c.angles, rot=stage2.ROT_VERSION, fg=FP.FGP_VERSION, cfg={k: c.cfg[k] for k in ("preprocessing", "foreground", "geometry")})
    t_mask, t_enc, n_enc = 0.0, 0.0, 0
    # ---- queries
    qrows, qmeta, qpx = [], [], []
    for m in c.qimgs:
        im = IN.load_query_image(c.data_root, m)
        t0 = time.perf_counter()
        row, meta, pl = image_info(im, prep, "query", m["view"], None, c.cfg)
        t_mask += time.perf_counter() - t0
        qrows.append(row)
        qmeta.append({"view": m["view"], "sha256": m["sha256"], **meta})
        if encode:
            qpx.append(PP.pixel_values(ip, im, pl))
    if encode:
        t0 = time.perf_counter()
        Qpool, Qtok = encode_pixels(pe, qpx)
        sync(torch, e.dev)
        t_enc += time.perf_counter() - t0
        n_enc += len(qpx)
        np.save(pdir / "query_tokens.npy", Qtok)
        np.save(pdir / "query_pooled.npy", Qpool)
        del qpx, Qtok
    # ---- references (rotated, then preprocessed)
    rrows, rmeta = [], []
    n_ref = len(c.reps) * c.n_ang
    Rtok = np.lib.format.open_memmap(pdir / "ref_tokens.npy", mode="w+", dtype=np.float32, shape=(n_ref, GRID * GRID, 768)) if encode else None
    Rpool = np.zeros((n_ref, 768), dtype=np.float32) if encode else None
    CH = 16
    for c0 in range(0, len(c.reps), CH):
        px, rows_idx = [], []
        for ri in range(c0, min(len(c.reps), c0 + CH)):
            r = c.reps[ri]
            base = IN.load_reference(c.assets["fkb"], r)
            for ai, ang in enumerate(c.angles):
                im = stage2.rotate(base, ang)
                t0 = time.perf_counter()
                row, meta, pl = image_info(im, prep, "reference", None, r.get("modality"), c.cfg)
                t_mask += time.perf_counter() - t0
                rrows.append(row)
                rmeta.append({"image_id": r["image_id"], "type_id": r["type_id"], "modality": r.get("modality"), "angle": ang, **meta})
                if encode:
                    px.append(PP.pixel_values(ip, im, pl))
                    rows_idx.append(ri * c.n_ang + ai)
        if encode:
            t0 = time.perf_counter()
            pool, tok = encode_pixels(pe, px)
            sync(torch, e.dev)
            t_enc += time.perf_counter() - t0
            n_enc += len(px)
            Rtok[rows_idx] = tok
            Rpool[rows_idx] = pool
            print(f"[{prep}] refs {min(len(c.reps), c0 + CH)}/{len(c.reps)} enc {t_enc:.1f}s mask {t_mask:.1f}s", flush=True)
    if encode:
        Rtok.flush()
        del Rtok
        np.save(pdir / "ref_pooled.npy", Rpool)
    Q, R = stack_rows(qrows), stack_rows(rrows)
    np.savez(pdir / "info.npz", **{f"q_{k}": v for k, v in Q.items()}, **{f"r_{k}": v for k, v in R.items()})
    write_json(pdir / "info.json", {"key": key, "queries": qmeta, "references": rmeta})
    checks = {}
    if prep == "P00":                                         # the new geometry must reproduce Phase 10A's patch ratios / keep
        z = np.load(c.p10 / "native" / "pairs.npz")
        checks["query_ratio_max_abs_diff"] = float(np.abs(Q["f"] - z["query_ratio"]).max())
        checks["ref_ratio_max_abs_diff"] = float(np.abs(R["f"] - z["ref_ratio"]).max())
        checks["query_keep_equal"] = bool((Q["keep_hard"] == z["query_keep"]).all())
        checks["ref_keep_equal"] = bool((R["keep_hard"] == z["ref_keep"]).all())
        checks["valid_all_ones"] = bool((Q["v"] == 1).all() and (R["v"] == 1).all())
        ok = checks["query_ratio_max_abs_diff"] < 1e-6 and checks["ref_ratio_max_abs_diff"] < 1e-6 and checks["query_keep_equal"] and checks["ref_keep_equal"]
        checks["reproduces_phase10a_patch_geometry"] = ok
    h1 = c.kb_hash()
    man = {"stage": "phase10aplus_prepare", "prep": prep, "key": key, "created_at": utc_now(), "fingerprint": fp,
           "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "ground_truth_read": False,
           "n_query_images": len(qrows), "n_reference_images": len(rrows), "encoded": encode,
           "timing": {"mask_plan_s_per_image": round(t_mask / (len(qrows) + len(rrows)), 4),
                      "encode_s_per_image": round(t_enc / n_enc, 4) if n_enc else None, "encode_total_s": round(t_enc, 1)},
           "memory": mem(torch) if encode else None, "checks": checks,
           "token_cache_GiB": round(sum(f.stat().st_size for f in pdir.glob("*tokens.npy")) / (1 << 30), 3),
           "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}}
    write_json(pdir / "manifest.json", man)
    print({k: man[k] for k in ("prep", "timing", "checks", "token_cache_GiB")})
    if h0 != h1:
        raise SystemExit("KB v1 hash changed")
    if checks and not checks["reproduces_phase10a_patch_geometry"]:
        raise SystemExit(f"P00 patch geometry differs from Phase 10A: {checks}")
    return 0


def load_prep(c: Ctx, prep: str, tokens: bool = True) -> dict:
    pdir = c.out / f"prep_{prep}"
    z = np.load(pdir / "info.npz")
    keys = [k[2:] for k in z.files if k.startswith("q_")]
    out = {"q": {k: z[f"q_{k}"] for k in keys}, "r": {k: z[f"r_{k}"] for k in keys}, "info": read_json(pdir / "info.json"), "dir": pdir}
    if not tokens:
        return out
    if prep == "P00":
        man = read_json(c.p10 / "native" / "manifest.json")
        qz = np.load(c.p10 / "native" / f"query_{man['query_key']}.npz")
        out["Qtok"], out["Qpool"] = qz["tokens"], qz["pooled"]
        files = sorted(f for f in (c.p10 / "native" / "ref_tokens").glob("tokens_*.npy") if not f.name.endswith(".pooled.npy"))
        out["Ptok"] = np.concatenate([np.load(f) for f in files])
        pz = np.load(c.p10 / "native" / "pairs.npz")
        out["Ppool"] = pz["ref_pooled"]
    else:
        out["Qtok"] = np.load(pdir / "query_tokens.npy")
        out["Qpool"] = np.load(pdir / "query_pooled.npy")
        out["Ptok"] = np.load(pdir / "ref_tokens.npy", mmap_mode="r")
        out["Ppool"] = np.load(pdir / "ref_pooled.npy")
    if out["Ptok"].shape[0] != len(c.reps) * c.n_ang:
        raise SystemExit("reference token rows do not match 373 x 4")
    return out


# ---------------------------------------------------------------------------------------------------- match
def match(a) -> int:
    c = Ctx(a)
    import torch
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    names = [n for n in a.names.split(",") if n]
    P = load_prep(c, a.prep)
    pdir = P["dir"]
    todo = [n for n in names if a.force or not (pdir / f"match_{fname(n.replace('|', '+'))}.npz").exists()]
    if not todo:
        print("all requested variants exist")
        return 0
    fg, g = c.cfg["foreground"], c.cfg["geometry"]
    qc, pc = a.q_chunk, a.p_chunk
    t0 = time.perf_counter()
    top = MV.match_variants(torch, dev, P["Qtok"][c.top_q], P["Ptok"], {k: v[c.top_q] for k, v in P["q"].items()}, P["r"], todo,
                            fg["bg_lambda"], g["lambda_geo"], True, qc, pc, diag=True)
    sync(torch, dev)
    t_top = time.perf_counter() - t0
    t0 = time.perf_counter()
    up = c.upright
    side = MV.match_variants(torch, dev, P["Qtok"][c.side_q], P["Ptok"][up] if not isinstance(P["Ptok"], np.memmap) else np.asarray(P["Ptok"][up]),
                             {k: v[c.side_q] for k, v in P["q"].items()}, {k: v[up] for k, v in P["r"].items()}, todo,
                             fg["bg_lambda"], g["lambda_geo"], False, qc, pc, diag=True)
    sync(torch, dev)
    t_side = time.perf_counter() - t0
    n_pairs = len(c.top_q) * P["Ptok"].shape[0] + len(c.side_q) * len(up)
    nq, nr = len(c.qimgs), P["Ptok"].shape[0]
    for n in todo:
        arrs = {}
        for k in set(top) | set(side):
            if k != n and not k.startswith(n + "."):
                continue
            full = np.full((nq, nr), np.nan)
            if k in top:
                full[c.top_q] = top[k]
            if k in side:
                full[np.ix_(c.side_q, up)] = side[k]
            arrs["score" if k == n else k[len(n) + 1:]] = full
        np.savez(pdir / f"match_{fname(n.replace('|', '+'))}.npz", **arrs)
    man_p = pdir / "match_manifest.json"
    mm = read_json(man_p) if man_p.exists() else {"runs": []}
    mm["runs"].append({"names": todo, "created_at": utc_now(), "pairs": n_pairs, "top_s": round(t_top, 1), "side_s": round(t_side, 1),
                       "ms_per_pair_all_variants": round(1000 * (t_top + t_side) / n_pairs, 4), "q_chunk": qc, "p_chunk": pc, "memory": mem(torch),
                       "lambda_bg": fg["bg_lambda"], "lambda_geo": g["lambda_geo"], "versions": PLUS, "ground_truth_read": False})
    write_json(man_p, mm)
    print(mm["runs"][-1])
    return 0


# ---------------------------------------------------------------------------------------------------- representatives / supports
def global_view_refs(c: Ctx) -> dict:
    """Frozen P00 global I2I per reference (record order): topCam best rotation (+ its angle index), sideView 0 deg."""
    gp = frozen_global_pairs(c)
    n = len(c.reps)
    t3 = gp["top"].reshape(len(c.ids), n, c.n_ang)
    top_best, top_ang = stage2.rotation_max(t3)
    side = gp["side"].reshape(len(c.ids), n, c.n_ang)[:, :, c.a0]
    return {"top": top_best, "top_angle": top_ang, "side": side}


def frozen_global_pairs(c: Ctx) -> dict:
    cache = F.FeatureCache(None, [resolve_path("retrieval/diag_dev_v2") / "_cache" / "stage3"])
    bench_q = read_json(resolve_path("benchmark/benchmark_manifest.json"))["files"]["questions.jsonl"]["sha256"]
    sig = c.assets["siglip2_cfg"]
    Qv = {v: cache.get(f"siglip2_q_{v}", {"encoder": "siglip2", "cfg": sig, "ids": c.ids, "q": bench_q, "view": v})[0] for v in IN.VIEWS}
    return {"top": Qv["topCam"] @ c.assets["R"].T, "side": Qv["sideView"] @ c.assets["R"].T}


def representatives(c: Ctx, gv: dict, frozen: dict, k_sens: int) -> dict:
    """Per record, generator, view: the 10 candidate types, the representative column and the top-k columns."""
    ref_by_type = {}
    for j, t in enumerate(c.ref_types):
        ref_by_type.setdefault(t, []).append(j)
    out = {}
    for i, s in enumerate(c.ids):
        out[s] = {}
        for g in GENS:
            head = frozen[g][s][:10]
            rec = {"head": head}
            for v in ("top", "side"):
                rep, sens = [], []
                for t in head:
                    js = ref_by_type[t]
                    sc = gv[v][i, js]
                    order = sorted(range(len(js)), key=lambda x: (-sc[x], js[x]))
                    cols = []
                    for x in order[:k_sens]:
                        r = js[x]
                        ang = int(gv["top_angle"][i, r]) if v == "top" else c.a0
                        cols.append(r * c.n_ang + ang)
                    rep.append(cols[0])
                    sens.append(cols)
                rec[v] = {"rep": rep, "sens": sens}
            out[s][g] = rec
    return out


def supports(a) -> int:
    c = Ctx(a)
    import torch
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    names = [n for n in a.names.split(",") if n]
    P = load_prep(c, a.prep)
    pdir = P["dir"]
    fz = c.frozen()
    gv = global_view_refs(c)
    reps = representatives(c, gv, fz, int(c.cfg["cclm"]["sensitivity_top_refs"]))
    write_json(c.out / "cclm_representatives.json", reps)
    need = {"top": set(), "side": set()}
    for i, s in enumerate(c.ids):
        for g in GENS:
            for v, rows in (("top", c.top_rows), ("side", c.side_rows)):
                for cols in reps[s][g][v]["sens"]:
                    for col in cols:
                        need[v].add((rows[i], col))
    fg, geo = c.cfg["foreground"], c.cfg["geometry"]
    for n in names:
        f = pdir / f"supports_{fname(n.replace('|', '+'))}.npz"
        if f.exists() and not a.force:
            continue
        res, t0 = {}, time.perf_counter()
        for v in ("top", "side"):
            pairs = sorted(need[v])
            by_q = {}
            for q, col in pairs:
                by_q.setdefault(q, []).append(col)
            sup = np.zeros((len(pairs), GRID * GRID))
            scr = np.zeros(len(pairs))
            pos = {p: k for k, p in enumerate(pairs)}
            for q, cols in by_q.items():
                cols = sorted(cols)
                qrow = {k: P["q"][k][[q]] for k in MV.INFO_KEYS}
                prow = {k: P["r"][k][cols] for k in MV.INFO_KEYS}
                ps, ss = MV.patch_supports(torch, dev, P["Qtok"][q], np.asarray(P["Ptok"][cols]), qrow, prow, n, fg["bg_lambda"], geo["lambda_geo"], v == "top")
                for k2, col in enumerate(cols):
                    sup[pos[(q, col)]] = ps[k2]
                    scr[pos[(q, col)]] = ss[k2]
            res[f"pairs_{v}"] = np.array(pairs, dtype=np.int64)
            res[f"sup_{v}"] = sup
            res[f"score_{v}"] = scr
        sync(torch, dev)
        dt = time.perf_counter() - t0
        np.savez(f, **res)
        print(f"supports {a.prep} {n}: {len(need['top'])} topCam + {len(need['side'])} sideView pairs, {dt:.1f}s")
        mp = pdir / "supports_manifest.json"
        mm = read_json(mp) if mp.exists() else {"runs": []}
        mm["runs"].append({"name": n, "pairs_top": len(need["top"]), "pairs_side": len(need["side"]), "seconds": round(dt, 2),
                           "created_at": utc_now(), "memory": mem(torch), "ground_truth_read": False})
        write_json(mp, mm)
    return 0


# ---------------------------------------------------------------------------------------------------- rank helpers
def rows_of(scores: np.ndarray, c: Ctx) -> list[dict]:
    return [{"sample_id": r["sample_id"], "ranking": r["ranking"]} for r in diag.rankings(scores, c.types, c.ids)]


def type_scores_of(c: Ctx, pairs_arr: np.ndarray, keep: np.ndarray | None = None) -> dict:
    return AG.record_scores(pairs_arr, pairs_arr, c.top_rows, c.side_rows, c.angles, c.ref_types, c.types, keep)


def head_rank(order_list: list[str], head: list[str]) -> dict[str, int]:
    pos = {t: k for k, t in enumerate(order_list)}
    big = len(order_list) + 1
    hp = {t: k for k, t in enumerate(head)}
    return {t: r for r, t in enumerate(sorted(head, key=lambda t: (pos.get(t, big), hp[t])), 1)}


def multi_rrf(ranking: list[str], branch_ranks: list[dict[str, int]], k: int = 10, rk: int = 60) -> list[str]:
    head = ranking[:k]
    hp = {t: i for i, t in enumerate(head)}
    s = {t: sum(1.0 / (rk + br[t]) for br in branch_ranks) for t in head}
    return sorted(head, key=lambda t: (-s[t], hp[t])) + list(ranking[k:])


def cclm_rank(c: Ctx, reps: dict, sup: dict, gen: str, frozen: dict, weights: dict, mode: str, sens: bool = False) -> tuple[dict, dict]:
    """-> ({sample: local order of the 10}, {sample: diagnostics}). weights: per query image [188, m]."""
    min_neff = float(c.cfg["cclm"]["min_effective_patches"])
    eps = float(c.cfg["cclm"]["tie_eps"])
    lookup = {v: {tuple(p): k for k, p in enumerate(sup[f"pairs_{v}"])} for v in ("top", "side")}
    orders, diags = {}, {}
    for i, s in enumerate(c.ids):
        rec = reps[s][gen]
        head = rec["head"]
        views = []
        for v, rows in (("top", c.top_rows), ("side", c.side_rows)):
            q = rows[i]
            if sens:
                S = np.stack([np.mean([sup[f"sup_{v}"][lookup[v][(q, col)]] for col in cols], axis=0) for cols in rec[v]["sens"]])
            else:
                S = np.stack([sup[f"sup_{v}"][lookup[v][(q, col)]] for col in rec[v]["rep"]])
            D, N, _ = CC.view_contrast(S, weights[q], mode, min_neff)
            views.append((D, N))
        D, N = CC.record_contrast(views)
        sc = CC.candidate_scores(D)
        orders[s] = CC.local_order(head, sc)
        tr = CC.tournament(D, N, eps)
        diags[s] = {"score": [round(float(x), 8) for x in sc], "coverage": tr["coverage"], "cycles": tr["cycles"],
                    "wins": tr["wins"], "losses": tr["losses"], "ties": tr["ties"], "neutral_share": round(float(N[~np.eye(len(head), dtype=bool)].mean()), 6),
                    "matrix": np.round(D, 8).tolist() if gen == "R14" else None}
    return orders, diags


def rerank_with_order(ranking: list[str], local_order: list[str], fuse: bool, k: int = 10) -> list[str]:
    head = ranking[:k]
    if set(local_order) != set(head):
        raise SystemExit("CCLM order is not a permutation of the candidate head")
    score = {t: float(len(head) - r) for r, t in enumerate(local_order)}
    return CA.rrf_topk(ranking, score, k) if fuse else CA.rerank_topk(ranking, score, k)


# ---------------------------------------------------------------------------------------------------- rank
def rank(a) -> int:
    c = Ctx(a)
    h0 = c.kb_hash()
    out = c.out
    (out / "rankings").mkdir(exist_ok=True)
    fz = c.frozen()
    sel = c.selection()
    R: dict[str, list[dict]] = {}
    TS: dict[str, np.ndarray] = {}
    checks: dict[str, bool] = {}
    diagnostics: dict = {}
    inv = []

    def put(name, rows):
        R[name] = rows

    def put_scores(name, sc: dict, views=True):
        TS[f"{name}__dual"] = sc["dual"]
        put(name, rows_of(sc["dual"], c))
        if views:
            TS[f"{name}__top"], TS[f"{name}__side"] = sc["top"], sc["side"]
            put(f"{name}@top", rows_of(sc["top"], c))
            put(f"{name}@side", rows_of(sc["side"], c))

    def fused(gen_rank: dict, score_mat: np.ndarray, fuse: bool) -> list[dict]:
        rows = []
        for i, s in enumerate(c.ids):
            sc = dict(zip(c.types, score_mat[i]))
            new = CA.rrf_topk(gen_rank[s], sc) if fuse else CA.rerank_topk(gen_rank[s], sc)
            inv.append(set(new[:10]) == set(gen_rank[s][:10]) and new[10:] == gen_rank[s][10:])
            rows.append({"sample_id": s, "ranking": new})
        return rows

    # ---------------- frozen baselines and Phase 10A local scores
    Z10 = np.load(c.p10 / "type_scores.npz")
    if [str(x) for x in Z10["ids"]] != c.ids or [str(x) for x in Z10["types"]] != c.types:
        raise SystemExit("Phase 10A type-score order differs")
    for n, m in (("L00", "R14"), ("L01", "F-T02"), ("L02", "F-A07"), ("R12b", "R12b"), ("R13", "R13"), ("K00", "K00")):
        put(n, [{"sample_id": s, "ranking": fz[m][s]} for s in c.ids])
    pz = np.load(c.p10 / "native" / "pairs.npz")
    U_pairs, Fg_pairs = symmetric(pz["qr_u"], pz["rq_u"]), symmetric(pz["qr_f"], pz["rq_f"])
    sc_u, sc_f = type_scores_of(c, U_pairs), type_scores_of(c, Fg_pairs)
    gp = frozen_global_pairs(c)
    sc_g = {"top": AG.type_scores(AG.per_reference(gp["top"], len(c.reps), c.angles, "rotated_refs"), c.ref_types, c.types),
            "side": AG.type_scores(AG.per_reference(gp["side"], len(c.reps), c.angles, "upright_refs"), c.ref_types, c.types)}
    from surgir_bench.retrieval.views import mean_views
    sc_g["dual"] = mean_views([sc_g["top"], sc_g["side"]])
    checks["L03_scores_equal_phase10a"] = bool(np.array_equal(sc_g["dual"], Z10["L03__dual"]))
    checks["L04_scores_equal_phase10a"] = bool(np.array_equal(sc_u["dual"], Z10["L04__dual"]))
    checks["L05_scores_equal_phase10a"] = bool(np.array_equal(sc_f["dual"], Z10["L05__dual"]))
    put_scores("L03", sc_g)
    put_scores("L04", sc_u)
    put_scores("L05", sc_f)
    checks["L03_equals_frozen_R12b"] = all(r["ranking"] == fz["R12b"][r["sample_id"]] for r in R["L03"])
    p10rk = lambda n: {r["sample_id"]: r["ranking"] for r in read_jsonl(c.p10 / "rankings" / f"{fname(n)}.jsonl")}  # noqa: E731
    for n in ("L03", "L04", "L05", "L04@top", "L04@side", "L05@top", "L05@side", "L03@top", "L03@side"):
        checks[f"{n}_equals_phase10a"] = all(r["ranking"] == p10rk(n)[r["sample_id"]] for r in R[n])
    g = {"R14": fz["R14"], "F-T02": fz["F-T02"], "F-A07": fz["F-A07"], "R13": fz["R13"], "K00": fz["K00"]}

    # ---------------- Stage 1
    for tag, sc in (("U", sc_u["dual"]), ("F", sc_f["dual"])):
        for cid, gen in (("C00", "R14"), ("C01", "F-T02"), ("C02", "F-A07"), ("C03", "R13"), ("C04", "K00")):
            put(f"{cid}-{tag}", fused(g[gen], sc, True))
        put(f"RR-R14-{'L04' if tag == 'U' else 'L05'}", fused(g["R14"], sc, False))
    for n10, n in (("L08-U", "C00-U"), ("L08-F", "C00-F"), ("RR-R14-L04", "RR-R14-L04"), ("RR-R14-L05", "RR-R14-L05")):
        checks[f"{n}_equals_phase10a_{n10}"] = all(r["ranking"] == p10rk(n10)[r["sample_id"]] for r in R[n])
    for gen in ("F-T02", "F-A07", "K00"):                     # the remaining Phase 10A local-only reranking arms
        for tag, sc in (("L04", sc_u["dual"]), ("L05", sc_f["dual"])):
            rows = fused(g[gen], sc, False)
            checks[f"RR-{gen}-{tag}_equals_phase10a"] = all(r["ranking"] == p10rk(f"RR-{gen}-{tag}")[r["sample_id"]] for r in rows)
    put("C05", fused(g["R14"], sc_g["dual"], True))
    rows6 = {"U": [], "F": [], "G": []}
    for i, s in enumerate(c.ids):
        head = g["R14"][s][:10]
        r_i2i = head_rank(fz["R12b"][s], head)
        r_i2t = head_rank(fz["R13"][s], head)
        for tag, sc in (("U", sc_u["dual"]), ("F", sc_f["dual"])):
            lr = CA._local_rank(head, dict(zip(c.types, sc[i])))
            new = multi_rrf(g["R14"][s], [r_i2i, r_i2t, lr])
            inv.append(set(new[:10]) == set(head) and new[10:] == g["R14"][s][10:])
            rows6[tag].append({"sample_id": s, "ranking": new})
        new = multi_rrf(g["R14"][s], [r_i2i, r_i2t, r_i2i])
        inv.append(set(new[:10]) == set(head) and new[10:] == g["R14"][s][10:])
        rows6["G"].append({"sample_id": s, "ranking": new})
    put("C06-U", rows6["U"])
    put("C06-F", rows6["F"])
    put("C07", rows6["G"])

    # ---------------- Stage 2 (view aggregation)
    per_ref = {"G": (AG.per_reference(gp["top"], len(c.reps), c.angles, "rotated_refs"), AG.per_reference(gp["side"], len(c.reps), c.angles, "upright_refs"))}
    for tag, P2 in (("U", U_pairs), ("F", Fg_pairs)):
        per_ref[tag] = (AG.per_reference(P2, len(c.reps), c.angles, "rotated_refs")[c.top_rows],
                        AG.per_reference(P2, len(c.reps), c.angles, "upright_refs")[c.side_rows])
    view_sc = {"G": sc_g, "U": sc_u, "F": sc_f}
    for tag in ("G", "U", "F"):
        T, S = view_sc[tag]["top"], view_sc[tag]["side"]
        V = {"V00": VA.v00(T, S), "V01": VA.v01(T, S, c.types), "V02": VA.v02(T, S, c.types), "V03": VA.v03(T, S),
             "V04": VA.v04(per_ref[tag][0], per_ref[tag][1], c.ref_types, c.types)}
        for vn, sc in V.items():
            TS[f"{vn}-{tag}__dual"] = sc
            put(f"{vn}-{tag}", rows_of(sc, c))
            put(f"RR-R14-{vn}-{tag}", fused(g["R14"], sc, False))
            put(f"RRF-R14-{vn}-{tag}", fused(g["R14"], sc, True))
        diagnostics[f"views_{tag}"] = view_diag(c, T, S, per_ref[tag], V["V00"])
    checks["V00_equals_phase10a"] = all(R[f"V00-{t}"] == R[n] for t, n in (("G", "L03"), ("U", "L04"), ("F", "L05")))

    # ---------------- Stage 3-5 (match files)
    def match_scores(prep, name):
        f = out / f"prep_{prep}" / f"match_{fname(name.replace('|', '+'))}.npz"
        return np.load(f) if f.exists() else None

    avail = {}
    for prep in ("P01", "P02", "P03"):
        pdir = out / f"prep_{prep}"
        if (pdir / "query_pooled.npy").exists():
            Gp = np.load(pdir / "query_pooled.npy") @ np.load(pdir / "ref_pooled.npy").T
            put_scores(f"{prep}-G", type_scores_of(c, Gp))
        m = match_scores(prep, "S00")
        if m is not None:
            put_scores(f"{prep}-U", type_scores_of(c, m["score"]))
            avail[f"{prep}-U"] = True
    m00 = {}
    for n in ("S00", "M01", "M02", "M03", "M04", "S01", "S02", "S03"):
        m = match_scores("P00", n)
        if m is None:
            continue
        m00[n] = m
        if n in ("S00", "M01"):
            ref = U_pairs if n == "S00" else Fg_pairs
            d = float(np.nanmax(np.abs(m["score"] - ref)))
            checks[f"engine_{n}_matches_frozen_pairs_1e-5"] = d < 1e-5
            diagnostics[f"engine_{n}_max_abs_diff"] = d
            sc_new = type_scores_of(c, m["score"])
            checks[f"engine_{n}_rankings_equal_frozen"] = rows_of(sc_new["dual"], c) == (R["L04"] if n == "S00" else R["L05"])
            continue
        put_scores(n, type_scores_of(c, m["score"]))

    # ---------------- Stage 6 (CCLM) and Stage 7 (chain)
    reps_p = out / "cclm_representatives.json"
    reps = read_json(reps_p) if reps_p.exists() else None
    cclm_diag = {}

    def sup_of(prep, name):
        f = out / f"prep_{prep}" / f"supports_{fname(name.replace('|', '+'))}.npz"
        return np.load(f) if f.exists() else None

    def info(prep):
        return load_prep(c, prep, tokens=False)

    def weights_for(prep, scheme):
        q = info(prep)["q"]
        if scheme == "uniform":
            return q["v"].astype(np.float64)
        if scheme == "soft":
            return q["w_soft"].astype(np.float64)
        if scheme == "dilated":
            return q["keep_dilated"].astype(np.float64)
        raise ValueError(scheme)

    def cclm_arm(arm, prep, sup_name, scheme, mode="contrast", gens=("R14", "F-T02", "F-A07"), sens=False):
        sup = sup_of(prep, sup_name)
        if sup is None or reps is None:
            return False
        w = weights_for(prep, scheme)
        for gen in gens:
            orders, dg = cclm_rank(c, reps, sup, gen, fz, w, mode, sens)
            gk = gen.replace("-", "")
            put(f"{arm}-{gk}-L", [{"sample_id": s, "ranking": rerank_with_order(fz[gen][s], orders[s], False)} for s in c.ids])
            put(f"{arm}-{gk}-F", [{"sample_id": s, "ranking": rerank_with_order(fz[gen][s], orders[s], True)} for s in c.ids])
            cclm_diag[f"{arm}-{gk}"] = dg
        return True

    cclm_arm("D00", "P00", "S00", "uniform", "uniform")
    cclm_arm("D01", "P00", "S00", "uniform", "contrast")
    cclm_arm("D01s", "P00", "S00", "uniform", "contrast", gens=("R14",), sens=True)
    F_star, S_star = sel.get("F_star"), sel.get("S_star")
    F_scheme = {"M02": "dilated", "M03": "soft", "M04": "soft"}.get(F_star)
    S_corr = {"S01": "S01", "S02": "S02", "S03": "S03"}.get(S_star)
    if F_scheme:
        cclm_arm("D02", "P00", "S00", F_scheme, "contrast")
    if S_corr:
        cclm_arm("D03", "P00", S_corr, "uniform", "contrast")
    if F_scheme and S_corr and sel.get("D04_eligible"):
        cclm_arm("D04", "P00", S_corr, F_scheme, "contrast")

    # combination 7.4 and the chain
    chain = sel.get("chain", {})
    for step in ("A01", "A02", "A03"):
        st = chain.get(step, {})
        if st.get("compute"):
            m = match_scores(st["prep"], st["spec"])
            if m is not None:
                put_scores(step, type_scores_of(c, m["score"]))
                put(f"FUSE-{step}", fused(g["R14"], TS[f"{step}__dual"], True))
    st4 = chain.get("A04", {})
    if st4.get("compute"):
        cclm_arm("A04", st4["prep"], st4["sup_spec"], st4["scheme"], "contrast", gens=("R14", "F-T02", "F-A07"))
    st5 = chain.get("A05", {})
    if st5.get("compute"):
        src = st5["local"]                                    # an arm name with dual type scores, or "A04"
        if src == "A04":
            for gen, gk in (("R14", "R14"), ("F-T02", "FT02"), ("F-A07", "FA07")):
                if f"A04-{gk}-F" in R:
                    put("A05" if gen == "R14" else f"A05-{gk}", R[f"A04-{gk}-F"])
        else:
            sc = TS.get(f"{src}__dual")
            if sc is None and src == "L04":
                sc = sc_u["dual"]
            if sc is not None:
                put("A05", fused(g["R14"], sc, True))
                put("A05-FT02", fused(g["F-T02"], sc, True))
                put("A05-FA07", fused(g["F-A07"], sc, True))

    # ---------------- reference forms (count-matched and unmatched)
    forms = ref_form_masks(c)
    form_methods = {"L03": (gp, True), "L04": (U_pairs, False), "L05": (Fg_pairs, False)}
    for step in ("A03", "A02", "A01"):
        st = chain.get(step, {})
        if st.get("compute") and st.get("kept"):
            m = match_scores(st["prep"], st["spec"])
            if m is not None:
                form_methods["CHAIN"] = (m["score"], False)
                break
    for name, (P2, rec_order) in form_methods.items():
        for tag, keep in forms.items():
            if rec_order:
                T = AG.type_scores(AG.per_reference(P2["top"], len(c.reps), c.angles, "rotated_refs"), c.ref_types, c.types, keep)
                S = AG.type_scores(AG.per_reference(P2["side"], len(c.reps), c.angles, "upright_refs"), c.ref_types, c.types, keep)
                from surgir_bench.retrieval.views import mean_views as mv
                dual = mv([T, S])
            else:
                dual = type_scores_of(c, P2, keep)["dual"]
            put(f"{name}#{tag}", rows_of(AG.finite_for_ranking(dual), c))

    checks["candidate_sets_and_tails_unchanged"] = all(inv) if inv else True
    for n, rows in R.items():
        if [r["sample_id"] for r in rows] != c.ids:
            raise SystemExit(f"{n}: rows out of dev order")
    if not all(checks.values()):
        bad = {k: v for k, v in checks.items() if not v}
        raise SystemExit(f"rank checks failed: {bad}")
    specs = {}
    for n, rows in R.items():
        p = out / "rankings" / f"{fname(n)}.jsonl"
        write_jsonl(p, rows)
        specs[n] = sha256_file(p)
    np.savez(out / "type_scores.npz", types=np.array(c.types), ids=np.array(c.ids), **TS)
    write_json(out / "cclm_diagnostics.json", cclm_diag)
    write_json(out / "rank_diagnostics.json", diagnostics)
    h1 = c.kb_hash()
    man = {"stage": "phase10aplus_rank", "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "ground_truth_read": False, "vlm_calls": 0, "llm_calls": 0, "n": len(c.ids), "type_space": len(c.types), "selection": sel,
           "checks": checks, "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}, "rankings": specs,
           "file_names": "'@view' -> '__view', '#form' -> '_only_form'", "versions": PLUS, "lvm_version": VERSION}
    write_json(out / "rank_manifest.json", man)
    print(len(specs), "rankings;", {k: v for k, v in checks.items() if not v} or "all checks pass")
    if h0 != h1:
        raise SystemExit("KB v1 hash changed")
    return 0


def ref_form_masks(c: Ctx) -> dict:
    """photo / illus (Phase 10A) and count-matched photo_m / illus_m: per type k = min(n_photo, n_illus) of each form by rank_in_type."""
    modal = np.array([r.get("modality") for r in c.reps])
    out = {"photo": modal == "photo", "illus": modal == "illustration"}
    pm, im = np.zeros(len(c.reps), bool), np.zeros(len(c.reps), bool)
    by = {}
    for j, r in enumerate(c.reps):
        by.setdefault(r["type_id"], []).append(j)
    for t, js in by.items():
        ph = sorted([j for j in js if modal[j] == "photo"], key=lambda j: (c.reps[j].get("rank_in_type", 0), j))
        il = sorted([j for j in js if modal[j] == "illustration"], key=lambda j: (c.reps[j].get("rank_in_type", 0), j))
        k = min(len(ph), len(il))
        pm[ph[:k]] = True
        im[il[:k]] = True
    out["photo_m"], out["illus_m"] = pm, im
    return out


def view_diag(c: Ctx, T: np.ndarray, S: np.ndarray, per_ref: tuple, dual: np.ndarray) -> dict:
    """Label-free view statistics per record: score variance, Spearman correlation of the two views, whether both views
    take the dual top-1 type's score from the same reference / product / vendor."""
    from scipy.stats import spearmanr
    rt, rs = DG.best_refs(per_ref[0], c.ref_types, c.types), DG.best_refs(per_ref[1], c.ref_types, c.types)
    prods = [(r.get("product_ids") or [None])[0] for r in c.reps]
    out = {"var_top": [], "var_side": [], "spearman": [], "same_ref_top1": [], "same_product_top1": [], "same_vendor_top1": [],
           "best_ref_top": rt.tolist(), "best_ref_side": rs.tolist()}
    for i in range(len(c.ids)):
        out["var_top"].append(round(float(np.var(T[i])), 8))
        out["var_side"].append(round(float(np.var(S[i])), 8))
        out["spearman"].append(round(float(spearmanr(T[i], S[i]).statistic), 6))
        j = int(np.argmax(dual[i]))
        a, b = rt[i, j], rs[i, j]
        out["same_ref_top1"].append(bool(a == b))
        out["same_product_top1"].append(bool(prods[a] is not None and prods[a] == prods[b]))
        out["same_vendor_top1"].append(bool(DG.vendor_of(prods[a]) is not None and DG.vendor_of(prods[a]) == DG.vendor_of(prods[b])))
    counts = {}
    for t in c.ref_types:
        counts[t] = counts.get(t, 0) + 1
    n_refs = np.array([counts[t] for t in c.types])
    out["refs_per_type_vs_mean_top_score_spearman"] = round(float(spearmanr(n_refs, T.mean(axis=0)).statistic), 6)
    out["refs_per_type_vs_mean_side_score_spearman"] = round(float(spearmanr(n_refs, S.mean(axis=0)).statistic), 6)
    return out


# ---------------------------------------------------------------------------------------------------- timing
def timing(a) -> int:
    """Per-record cost on the first 10 dev records (P00 tokens cached): full 94-type scoring per variant, R14 top-10 local
    matching (candidate references only) and the CCLM pair computation from cached supports."""
    c = Ctx(a)
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    P = load_prep(c, "P00")
    fg, geo = c.cfg["foreground"], c.cfg["geometry"]
    fz = c.frozen()
    sel = list(range(10))
    res = {"records": [c.ids[i] for i in sel], "created_at": utc_now(), "device": dev}
    names = a.names.split(",") if a.names else ["S00", "M03", "S01", "S02"]
    qs = {k: v for k, v in P["q"].items()}
    for n in names:
        MV.match_variants(torch, dev, P["Qtok"][[c.top_rows[0]]], P["Ptok"][:16], {k: v[[c.top_rows[0]]] for k, v in qs.items()},
                          {k: v[:16] for k, v in P["r"].items()}, [n], fg["bg_lambda"], geo["lambda_geo"], True, 1, 16, diag=False)
        t0 = time.perf_counter()
        for i in sel:
            ti, si = c.top_rows[i], c.side_rows[i]
            MV.match_variants(torch, dev, P["Qtok"][[ti]], P["Ptok"], {k: v[[ti]] for k, v in qs.items()}, P["r"], [n], fg["bg_lambda"],
                              geo["lambda_geo"], True, 1, 64, diag=False)
            up = c.upright
            MV.match_variants(torch, dev, P["Qtok"][[si]], P["Ptok"][up], {k: v[[si]] for k, v in qs.items()}, {k: v[up] for k, v in P["r"].items()},
                              [n], fg["bg_lambda"], geo["lambda_geo"], False, 1, 64, diag=False)
        sync(torch, dev)
        res[f"full_94_{n}_s_per_record"] = round((time.perf_counter() - t0) / len(sel), 4)
        t0 = time.perf_counter()
        for i in sel:
            cand = set(fz["R14"][c.ids[i]][:10])
            refs = np.nonzero(np.isin(np.array(c.ref_types), list(cand)))[0]
            cols = (refs[:, None] * c.n_ang + np.arange(c.n_ang)[None, :]).reshape(-1)
            ti, si = c.top_rows[i], c.side_rows[i]
            MV.match_variants(torch, dev, P["Qtok"][[ti]], P["Ptok"][cols], {k: v[[ti]] for k, v in qs.items()}, {k: v[cols] for k, v in P["r"].items()},
                              [n], fg["bg_lambda"], geo["lambda_geo"], True, 1, 64, diag=False)
            upc = cols[c.a0::c.n_ang]
            MV.match_variants(torch, dev, P["Qtok"][[si]], P["Ptok"][upc], {k: v[[si]] for k, v in qs.items()}, {k: v[upc] for k, v in P["r"].items()},
                              [n], fg["bg_lambda"], geo["lambda_geo"], False, 1, 64, diag=False)
        sync(torch, dev)
        res[f"top10_{n}_s_per_record"] = round((time.perf_counter() - t0) / len(sel), 4)
    reps = read_json(c.out / "cclm_representatives.json")
    sup = np.load(c.out / "prep_P00" / "supports_S00.npz")
    w = P["q"]["v"].astype(np.float64)
    sub = c.ids[:10]
    t0 = time.perf_counter()
    cc = Ctx.__new__(Ctx)
    cc.__dict__.update(c.__dict__)
    cc.ids = sub
    cclm_rank(cc, reps, sup, "R14", fz, w, "contrast")
    res["cclm_pairwise_s_per_record_from_supports"] = round((time.perf_counter() - t0) / len(sub), 5)
    t0 = time.perf_counter()
    for i in sel:
        for v, rows in (("top", c.top_rows), ("side", c.side_rows)):
            cols = reps[c.ids[i]]["R14"][v]["rep"]
            q = rows[i]
            MV.patch_supports(torch, dev, P["Qtok"][q], np.asarray(P["Ptok"][cols]), {k: P["q"][k][[q]] for k in MV.INFO_KEYS},
                              {k: P["r"][k][cols] for k in MV.INFO_KEYS}, "S00", fg["bg_lambda"], geo["lambda_geo"], v == "top")
    sync(torch, dev)
    res["cclm_support_s_per_record"] = round((time.perf_counter() - t0) / len(sel), 4)
    res["memory"] = mem(torch)
    write_json(c.out / "timing.json", res)
    print(res)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "match", "supports", "rank", "timing"])
    ap.add_argument("--prep", default="P00")
    ap.add_argument("--names", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--q-chunk", type=int, default=8)
    ap.add_argument("--p-chunk", type=int, default=16)
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    return {"prepare": prepare, "match": match, "supports": supports, "rank": rank, "timing": timing}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())

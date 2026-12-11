#!/usr/bin/env python3
"""Phase 10B.1 localization side (docs/phase10b1_protocol.md). dev_v2 only; never reads GT, class labels or candidate names.

  python scripts/run_phase10b1_localization.py audit                     # frozen assets, SigLIP2 / SAM interface audit
  python scripts/run_phase10b1_localization.py localize --arm R03        # query ROIs (R00-R05, AMC-R03/R04/R05)
  python scripts/run_phase10b1_localization.py encode --arm R03          # ROI crop -> 384 -> one SigLIP2 pass (pooled + tokens)
  python scripts/run_phase10b1_localization.py refs --arm R03            # Stage 4: reference ROIs (upright, rotated losslessly) + tokens
  python scripts/run_phase10b1_localization.py perturb --arm R03         # Stage 6: ROI stability under fixed colour perturbations

The localizers get the image (R04 also the frozen full-image tokens) and their frozen config only. The UFG-specific fgp_v2
mask and the P02 box appear here solely as label-free diagnostic proxies (truncation proxy, agreement), never as inputs.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b1_common as PC  # noqa: E402

from surgir_bench.common import git_info, read_json, resolve_path, sha256_file, sha256_text, utc_now, write_json  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching import preprocessing as PP  # noqa: E402
from surgir_bench.local_visual_matching.localization import LOC_VERSION  # noqa: E402
from surgir_bench.local_visual_matching.localization import center_crop as CC  # noqa: E402
from surgir_bench.local_visual_matching.localization import diagnostics as LD  # noqa: E402
from surgir_bench.local_visual_matching.localization import generic_foreground as GF  # noqa: E402
from surgir_bench.local_visual_matching.localization import generic_segmentation as GS  # noqa: E402
from surgir_bench.local_visual_matching.localization import roi_safety as RS  # noqa: E402
from surgir_bench.local_visual_matching.localization import siglip2_saliency as SA  # noqa: E402
from surgir_bench.local_visual_matching.localization.base import make_result  # noqa: E402
from surgir_bench.local_visual_matching.patch_cache import cache_key  # noqa: E402
from surgir_bench.retrieval import stage2  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402

ENG = PC.script("phase10aplus_engine")             # encode_pixels (pooled + tokens, one pass), image_info (P02)
MASK_SIDE = 128


def load_encoder(c: PC.Ctx):
    from surgir_bench.local_visual_matching.patch_encoder import PatchEncoder
    from surgir_bench.retrieval.encoders import make_encoder
    sig, _, _ = F.siglip2_config(c.cfg["encoder_settings"])
    e = make_encoder("siglip2", sig).load()
    return e, PatchEncoder(e, 384, batch_size=8)


def plan_pixels(ip, im: Image.Image, box: list[int]):
    """Crop the original RGB pixels to `box` (no repainting, no padding) and let the processor resize to 384 x 384."""
    return PP.pixel_values(ip, im, {"box": list(box), "size": 384, "resize": [384, 384], "offset": [0, 0]})


def small_mask(m: np.ndarray | None) -> np.ndarray | None:
    if m is None:
        return None
    h, w = m.shape
    s = min(1.0, MASK_SIDE / float(max(h, w)))
    if s >= 1.0:
        return m.astype(bool)
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.NEAREST)) > 0


def loc_cfg(c: PC.Ctx, arm: str) -> dict:
    L = c.cfg["localization"]
    return {"R01": L["R01"], "R03": L["R03"], "R04": L["R04"], "R05": L["R05"]["select"]}.get(arm, {})


def r00_tokens(c: PC.Ctx) -> np.ndarray:
    return c.query_tokens("R00")["tokens"]


def localize_one(c: PC.Ctx, arm: str, qi: int | None, im: Image.Image, tokens: np.ndarray | None, seg=None, image_id: str | None = None) -> dict:
    """One image, one method. qi is used only to name the image and (R02) to read its frozen P02 plan."""
    iid = image_id or (c.image_id(qi) if qi is not None else "image")
    W, H = im.size
    if arm == "R00":
        return make_result(iid, "R00", (W, H), [0, 0, W, H], "no_crop")
    if arm == "R01":
        return CC.localize_center(iid, (W, H), loc_cfg(c, "R01"))
    if arm == "R03":
        return GF.localize(iid, im, loc_cfg(c, "R03"))
    if arm == "R04":
        return SA.localize(iid, (W, H), tokens, loc_cfg(c, "R04"))
    if arm == "R05":
        return seg.localize(iid, im)
    if arm == "R02":                                   # frozen UFG-specific P02 (control; uses the view, by design)
        _, _, pl = ENG.image_info(im, "P02", "query", c.qimgs[qi]["view"], None, c.plus)
        return make_result(iid, "R02", (W, H), pl["box"] if pl["crop_status"] == "ok" else None, pl["crop_status"])
    raise ValueError(arm)


# ---------------------------------------------------------------------------------------------------- audit
def audit(a) -> int:
    c = PC.Ctx(a)
    h0 = c.kb_hash()
    ex = c.cfg["expected_assets"]
    ident = c.assets["identity"]
    mod = {}
    for r in c.reps:
        mod[r.get("modality")] = mod.get(r.get("modality"), 0) + 1
    a10 = read_json(c.p10 / "audit" / "audit.json")["fingerprints"]
    checks = {"kb_v1_sha256_prefix": h0["sha256"].startswith(ex["kb_v1_sha256_prefix"]), "kb_v1_equals_phase10a": h0["sha256"] == a10["kb_v1"]["sha256"],
              "fineg_content_hash_prefix": ident["fineg_kb"]["content_hash"].startswith(ex["fineg_content_hash_prefix"]),
              "fineg_equals_phase10a": ident["fineg_kb"]["content_hash"] == a10["fineg_kb_v1"]["content_hash"],
              "references_373": len(c.reps) == ex["references"], "photos_127": mod.get("photo") == ex["photos"],
              "illustrations_246": mod.get("illustration") == ex["illustrations"], "types_94": len(c.types) == ex["types"], "angles": c.angles == ex["angles"],
              "records_124": len(c.ids) == ex["records"], "query_images_188": len(c.qimgs) == ex["query_images"],
              "unique_pairs_94": len({(c.qimgs[t]["sha256"], c.qimgs[s]["sha256"]) for t, s in zip(c.top_rows, c.side_rows)}) == ex["unique_pairs"],
              "dev_list_equals_phase10a": sha256_file(c.sl_path) == a10["dev_v2_list"]["sha256"],
              "r12b_reference_cache_key": ident["reference_features"]["key"] == a10["r12b_reference_cache"]["key"],
              "r13_text_cache_key": ident["type_text_features"]["key"] == a10["r13_text_cache"]["key"]}
    # frozen Phase 10B.0 assets untouched
    b0 = resolve_path(c.cfg["phase10b0_dev_dir"]).parent
    frozen = {}
    for split in ("dev", "test"):
        man = read_json(b0 / split / "rank_manifest.json")
        ok = all(sha256_file(b0 / split / "rankings" / f"{PC.fname(n)}.jsonl") == h for n, h in man["rankings"].items())
        frozen[split] = {"rankings": len(man["rankings"]), "all_sha256_match": ok, "manifest_sha": man.get("rankings_sha256_of_manifest")}
        checks[f"phase10b0_{split}_rankings_unchanged"] = ok
    # SigLIP2 interface audit (one synthetic image; no benchmark image)
    e, pe = load_encoder(c)
    import torch
    syn = Image.new("RGB", (500, 300), (90, 120, 200))
    x = pe.pixel_values([syn]).to(e.dev)
    with torch.no_grad():
        o = e.model.vision_model(pixel_values=x, interpolate_pos_encoding=False)
    head = getattr(e.model.vision_model, "head", None)
    sig = {"identity": pe.identity(), "last_hidden_state": list(o.last_hidden_state.shape), "pooler_output": list(o.pooler_output.shape),
           "pooling_head": type(head).__name__ if head is not None else None,
           "pooling_head_attention": type(getattr(head, "attention", None)).__name__ if head is not None else None,
           "attn_implementation": getattr(e.model.config, "_attn_implementation", None)}
    try:
        with torch.no_grad():
            oa = e.model.vision_model(pixel_values=x, output_attentions=True)
        sig["encoder_attentions"] = None if oa.attentions is None else [len(oa.attentions), list(oa.attentions[-1].shape)]
    except Exception as ex_:  # noqa: BLE001
        sig["encoder_attentions"] = f"unavailable: {type(ex_).__name__}"
    sig["note"] = ("R04 uses the 576 last_hidden_state tokens only (border-contrast saliency); neither the encoder attentions nor the "
                   "pooling head's attention weights are used or assumed to be a segmentation")
    checks["siglip2_576_tokens"] = sig["last_hidden_state"] == [1, 576, 768]
    # R05 model audit
    sam = {"config": c.cfg["localization"]["R05"]["model"]}
    try:
        from huggingface_hub import try_to_load_from_cache
        f = try_to_load_from_cache(sam["config"]["model_id"], "model.safetensors", revision=sam["config"]["revision"])
        sam["weights_file_present"] = isinstance(f, str)
        if isinstance(f, str):
            from surgir_bench.local_visual_matching.patch_encoder import sha256_path
            sam["weights_sha256"] = sha256_path(Path(f))
            sam["weights_bytes"] = Path(f).stat().st_size
            cfgj = read_json(Path(f).parent / "config.json")
            sam["architecture"] = cfgj.get("architectures")
        sam["license"] = "apache-2.0 (model card)"
        sam["automatic_mask_proposal"] = "transformers pipeline('mask-generation'): fixed point grid, no class label"
    except Exception as ex_:  # noqa: BLE001
        sam["error"] = str(ex_)
    checks["sam_weights_present"] = bool(sam.get("weights_file_present"))
    h1 = c.kb_hash()
    checks["kb_v1_unchanged"] = h0 == h1
    res = {"stage": "p10b1_audit", "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "ground_truth_read": False,
           "kb_v1_hash": {"before": h0, "after": h1}, "fineg_kb": ident["fineg_kb"], "reference_modality": mod, "frozen_phase10b0": frozen,
           "siglip2_interface": sig, "sam": sam, "checks": checks}
    (c.out / "audit").mkdir(exist_ok=True)
    write_json(c.out / "audit" / "audit.json", res)
    bad = {k: v for k, v in checks.items() if not v}
    print(bad or "all audit checks pass", sig["pooling_head"], sig["encoder_attentions"], sam.get("weights_sha256", "")[:12])
    return 0 if not bad else 1


# ---------------------------------------------------------------------------------------------------- localize (queries)
def proxy_diagnostics(c: PC.Ctx, qi: int, im: Image.Image, box: list[int], p02_box: list[int]) -> dict:
    """Label-free proxies (not GT): share of the UFG fgp_v2 query mask outside the ROI, IoU with the frozen P02 box."""
    m = PP.source_mask(im, "query", c.qimgs[qi]["view"])
    o = LD.mask_outside_share(m, box)
    return {"proxy_fgp_v2_outside_share": None if o is None else round(o, 6), "proxy_iou_with_p02": round(LD.iou(box, p02_box), 6)}


def localize(a) -> int:
    c = PC.Ctx(a)
    arm = a.arm
    d = c.out / "loc"
    d.mkdir(exist_ok=True)
    h0 = c.kb_hash()
    p02 = read_json(c.p10p / "prep_P02" / "info.json")["queries"]
    res, masks, sal, times = [], {}, {}, []
    seg, fp = None, None
    if arm.startswith("AMC-"):
        src = read_json(d / f"{arm[4:]}_queries.json")["results"]
        for qi, r in enumerate(src):
            x = CC.localize_area_matched(c.image_id(qi), tuple(r["size"]), r)
            x.pop("mask", None)
            x["occupancy"] = LD.NA
            x.update(proxy_diagnostics(c, qi, IN.load_query_image(c.data_root, c.qimgs[qi]), x["bbox_xyxy"], p02[qi]["plan"]["box"]))
            res.append(x)
            times.append(0.0)
    else:
        tok = r00_tokens(c) if arm == "R04" else None
        if arm == "R05":
            seg = GS.SamLocalizer(model=c.cfg["localization"]["R05"]["model"], cfg=c.cfg["localization"]["R05"]["select"])
            fp = seg.fingerprint()
        for qi, m in enumerate(c.qimgs):
            im = IN.load_query_image(c.data_root, m)
            t0 = time.perf_counter()
            if arm == "R02":
                pl = p02[qi]["plan"]
                if p02[qi]["sha256"] != m["sha256"]:
                    raise SystemExit("P02 cache rows do not follow the query index")
                r = make_result(c.image_id(qi), "R02", im.size, None if pl["crop_status"] != "ok" else pl["box"],
                                "ok" if pl["crop_status"] == "ok" else pl["crop_status"], cfg=c.plus["preprocessing"]["safe_roi"])
            else:
                r = localize_one(c, arm, qi, im, None if tok is None else tok[qi], seg)
                if seg is not None:
                    r["model_fingerprint"] = {k: fp[k] for k in ("model_id", "revision", "weights_sha256")}
            times.append(time.perf_counter() - t0)
            if r.get("mask") is not None:
                r["occupancy"] = LD.occupancy(r["mask"], r["bbox_xyxy"], tuple(r["size"]))
                masks[str(qi)] = small_mask(r["mask"])
            else:
                r["occupancy"] = LD.NA
            if "saliency" in r:
                sal[str(qi)] = r.pop("saliency")
            r.pop("mask", None)
            r.update(proxy_diagnostics(c, qi, im, r["bbox_xyxy"], p02[qi]["plan"]["box"]))
            res.append(r)
            if (qi + 1) % 20 == 0:
                print(f"[{arm}] {qi + 1}/{len(c.qimgs)} {np.mean(times):.2f}s/img", flush=True)
    if arm == "R02":                                     # the cached plans must be what the frozen P02 code produces now
        for qi in list(range(4)) + list(range(len(c.qimgs) - 4, len(c.qimgs))):
            im = IN.load_query_image(c.data_root, c.qimgs[qi])
            _, meta, pl = ENG.image_info(im, "P02", "query", c.qimgs[qi]["view"], None, c.plus)
            if pl["box"] != p02[qi]["plan"]["box"]:
                raise SystemExit("frozen P02 plan cannot be reproduced")
    for r in res:
        if not (0 <= r["bbox_xyxy"][0] < r["bbox_xyxy"][2] <= r["size"][0] and 0 <= r["bbox_xyxy"][1] < r["bbox_xyxy"][3] <= r["size"][1]):
            raise SystemExit(f"invalid ROI {r['image_id']} {r['bbox_xyxy']}")
    if seg is not None:
        seg.release()
    if masks:
        np.savez_compressed(d / f"{arm}_query_masks.npz", **masks)
    if sal:
        np.savez_compressed(d / f"{arm}_query_saliency.npz", **sal)
    summ = LD.summary(res)
    for v in ("topCam", "sideView"):
        summ[v] = LD.summary([r for r, m in zip(res, c.qimgs) if m["view"] == v])
    prox = [r.get("proxy_fgp_v2_outside_share") for r, m in zip(res, c.qimgs) if m["view"] == "topCam"]
    thr = c.cfg["gates"]["A"]["truncation_proxy_outside_share"]
    summ["truncation_proxy_rate_topCam"] = round(float(np.mean([p is not None and p > thr for p in prox])), 4) if prox and prox[0] is not None else None
    summ["proxy_iou_with_p02_median"] = round(float(np.median([r["proxy_iou_with_p02"] for r in res])), 4) if res and "proxy_iou_with_p02" in res[0] else None
    summ["localize_s_per_image_median"] = round(float(np.median(times)), 4)
    h1 = c.kb_hash()
    out = {"arm": arm, "version": LOC_VERSION, "created_at": utc_now(), "ground_truth_read": False, "class_labels_read": False,
           "inputs": "image pixels (R04: + frozen full-image SigLIP2 tokens); proxies use the UFG fgp_v2 mask / P02 box for diagnostics only",
           "config": loc_cfg(c, arm), "model_fingerprint": fp, "summary": summ, "results": res,
           "boxes_sha256": sha256_text("\n".join(f"{r['image_id']}:{r['bbox_xyxy']}" for r in res)), "kb_v1_unchanged": h0 == h1}
    write_json(d / f"{arm}_queries.json", out)
    print(arm, {k: summ[k] for k in ("fallback", "fallback_rate", "roi_area_q10_25_50_75_90", "localize_s_per_image_median", "truncation_proxy_rate_topCam",
                                     "proxy_iou_with_p02_median")}, summ["fallback_reasons"])
    return 0


# ---------------------------------------------------------------------------------------------------- encode (queries)
def encode(a) -> int:
    c = PC.Ctx(a)
    arm = a.arm
    if arm in ("R00", "R02"):
        raise SystemExit(f"{arm}: frozen tokens are reused (Phase 10A native / Phase 10A+ P02)")
    L = read_json(c.out / "loc" / f"{arm}_queries.json")
    boxes = [r["bbox_xyxy"] for r in L["results"]]
    d = c.out / f"q_{arm}"
    d.mkdir(exist_ok=True)
    e, pe = load_encoder(c)
    ip = e.processor.image_processor
    fp = {"version": PC.VERSION, "encoder": pe.identity(), "loc_version": LOC_VERSION, "arm": arm, "loc_config": L["config"], "boxes": L["boxes_sha256"],
          "model": L.get("model_fingerprint")}
    key = cache_key(fp, "p10b1_query", images=[(m["view"], m["sha256"]) for m in c.qimgs])
    if (d / "manifest.json").exists() and read_json(d / "manifest.json").get("key") == key and (d / "query_tokens.npy").exists() and not a.force:
        print("cached", key)
        return 0
    px = []
    t0 = time.perf_counter()
    for m, b in zip(c.qimgs, boxes):
        px.append(plan_pixels(ip, IN.load_query_image(c.data_root, m), b))
    t_prep = time.perf_counter() - t0
    t0 = time.perf_counter()
    pooled, tokens = ENG.encode_pixels(pe, px)
    if str(e.dev).startswith("mps"):
        e.torch.mps.synchronize()
    t_enc = time.perf_counter() - t0
    np.save(d / "query_tokens.npy", tokens)
    np.save(d / "query_pooled.npy", pooled)
    write_json(d / "manifest.json", {"stage": "p10b1_encode", "arm": arm, "key": key, "fingerprint": fp, "created_at": utc_now(), "ground_truth_read": False,
                                     "n_query_images": len(c.qimgs), "crop_fallbacks": sum(r["fallback"] for r in L["results"]),
                                     "timing": {"crop_s_per_image": round(t_prep / len(px), 4), "encode_s_per_image": round(t_enc / len(px), 4)},
                                     "tokens_sha256": sha256_file(d / "query_tokens.npy"), "memory": PC.mem()})
    print(arm, len(px), "ROIs encoded", round(t_enc, 1), "s")
    return 0


# ---------------------------------------------------------------------------------------------------- refs (Stage 4)
def refs(a) -> int:
    """Reference ROIs of one generic localizer: found once on the upright (0 degree) image, rotated losslessly with the image;
    then the 373 x 4 rotated crops are encoded (pooled + tokens)."""
    c = PC.Ctx(a)
    arm = a.arm
    sel = read_json(c.out / "selection.json")
    if sel.get("stage4_localizer") != arm:
        raise SystemExit(f"Stage 4 is only run for the pre-registered selection ({sel.get('stage4_localizer')})")
    h0 = c.kb_hash()
    d = c.out / f"ref_{arm}"
    d.mkdir(exist_ok=True)
    seg = GS.SamLocalizer(model=c.cfg["localization"]["R05"]["model"], cfg=c.cfg["localization"]["R05"]["select"]) if arm == "R05" else None
    up_tok = c.reference_tokens("P00")["tok"][c.upright] if arm == "R04" else None
    res, masks, times = [], {}, []
    for ri, r in enumerate(c.reps):
        base = IN.load_reference(c.assets["fkb"], r).convert("RGB")
        t0 = time.perf_counter()
        x = localize_one(c, arm, None, base, None if up_tok is None else up_tok[ri], seg, image_id=r["image_id"])
        times.append(time.perf_counter() - t0)
        if x.get("mask") is not None:
            x["occupancy"] = LD.occupancy(x["mask"], x["bbox_xyxy"], tuple(x["size"]))
            masks[str(ri)] = small_mask(x["mask"])
        x.pop("mask", None)
        x.pop("saliency", None)
        x.update(modality=r.get("modality"), type_free=True)
        res.append(x)
    if seg is not None:
        seg.release()
    e, pe = load_encoder(c)
    ip = e.processor.image_processor
    n = len(c.reps) * c.n_ang
    Rtok = np.lib.format.open_memmap(d / "ref_tokens.npy", mode="w+", dtype=np.float32, shape=(n, PC.GRID * PC.GRID, 768))
    Rpool = np.zeros((n, 768), dtype=np.float32)
    t_enc = 0.0
    CH = 16
    rows_meta = []
    for c0 in range(0, len(c.reps), CH):
        px, idx = [], []
        for ri in range(c0, min(len(c.reps), c0 + CH)):
            base = IN.load_reference(c.assets["fkb"], c.reps[ri])
            W, H = base.size
            for ai, ang in enumerate(c.angles):
                im = stage2.rotate(base, ang)
                b = RS.rotate_box(res[ri]["bbox_xyxy"], W, H, ang)
                if im.size != RS.rotated_size(W, H, ang):
                    raise SystemExit("rotation size mismatch")
                px.append(plan_pixels(ip, im, b))
                idx.append(ri * c.n_ang + ai)
                rows_meta.append({"row": ri * c.n_ang + ai, "image_id": c.reps[ri]["image_id"], "angle": ang, "box": b})
        t0 = time.perf_counter()
        pool, tok = ENG.encode_pixels(pe, px)
        if str(e.dev).startswith("mps"):
            e.torch.mps.synchronize()
        t_enc += time.perf_counter() - t0
        Rtok[idx] = tok
        Rpool[idx] = pool
        print(f"[{arm} refs] {min(len(c.reps), c0 + CH)}/{len(c.reps)} enc {t_enc:.1f}s", flush=True)
    Rtok.flush()
    del Rtok
    np.save(d / "ref_pooled.npy", Rpool)
    if masks:
        np.savez_compressed(d / "ref_masks.npz", **masks)
    summ = LD.summary(res)
    for f in ("photo", "illustration"):
        summ[f] = LD.summary([x for x in res if x["modality"] == f])
    summ["localize_s_per_image_median"] = round(float(np.median(times)), 4)
    fp = {"version": PC.VERSION, "encoder": pe.identity(), "loc_version": LOC_VERSION, "arm": arm, "loc_config": loc_cfg(c, arm),
          "rule": c.cfg["localization"]["reference_rule"], "boxes": sha256_text("\n".join(f"{x['image_id']}:{x['bbox_xyxy']}" for x in res))}
    key = cache_key(fp, "p10b1_refs", refs=[r["image_id"] for r in c.reps], angles=c.angles, rot=stage2.ROT_VERSION)
    h1 = c.kb_hash()
    write_json(d / "info.json", {"results": res, "rows": rows_meta, "summary": summ})
    write_json(d / "manifest.json", {"stage": "p10b1_refs", "arm": arm, "key": key, "fingerprint": fp, "created_at": utc_now(), "ground_truth_read": False,
                                     "n_reference_images": n, "timing": {"encode_s_per_image": round(t_enc / n, 4), "localize_s_per_original": summ["localize_s_per_image_median"]},
                                     "token_cache_GiB": round((d / "ref_tokens.npy").stat().st_size / (1 << 30), 3), "memory": PC.mem(),
                                     "kb_v1_hash": {"before": h0, "after": h1, "unchanged": h0 == h1}})
    print(arm, "refs", {k: summ[k] for k in ("fallback", "fallback_rate", "roi_area_q10_25_50_75_90")})
    return 0 if h0 == h1 else 1


# ---------------------------------------------------------------------------------------------------- perturb (Stage 6)
def perturbed(im: Image.Image, kind: str, p: dict) -> Image.Image:
    x = np.asarray(im.convert("RGB")).astype(np.float64)
    if kind == "P1_brightness":
        x = x * p["scale"]
    elif kind == "P2_temperature":
        x = x * np.array([p["r"], p["g"], p["b"]])
    elif kind == "P3_color_cast":
        x = x + np.array(p["offset_rgb"])
    return Image.fromarray(np.clip(np.round(x), 0, 255).astype(np.uint8))


def perturb(a) -> int:
    c = PC.Ctx(a)
    arm = a.arm
    P = c.cfg["perturbations"]
    base = {r["image_id"]: r for r in read_json(c.out / "loc" / f"{arm}_queries.json")["results"]}
    sel = [i for i, m in enumerate(c.qimgs) if m["view"] in P["views"]]
    seg = GS.SamLocalizer(model=c.cfg["localization"]["R05"]["model"], cfg=c.cfg["localization"]["R05"]["select"]) if arm == "R05" else None
    pe = ip = None
    if arm == "R04":
        e, pe = load_encoder(c)
        ip = e.processor.image_processor
    out = {}
    for kind in ("P1_brightness", "P2_temperature", "P3_color_cast"):
        ious, flips, areas = [], 0, []
        for qi in sel:
            im = perturbed(IN.load_query_image(c.data_root, c.qimgs[qi]), kind, P[kind])
            tok = None
            if arm == "R04":
                _, t = ENG.encode_pixels(pe, [plan_pixels(ip, im, [0, 0, im.width, im.height])])
                tok = t[0]
            r = localize_one(c, arm, qi, im, tok, seg)
            b0 = base[c.image_id(qi)]
            ious.append(LD.iou(r["bbox_xyxy"], b0["bbox_xyxy"]))
            flips += int(r["fallback"] != b0["fallback"])
            areas.append(r["roi_area_ratio"] - b0["roi_area_ratio"])
        out[kind] = {"n": len(sel), "iou_median": round(float(np.median(ious)), 4), "iou_q10": round(float(np.percentile(ious, 10)), 4),
                     "share_iou_ge_0.8": round(float(np.mean(np.array(ious) >= 0.8)), 4), "fallback_flips": flips,
                     "area_change_median": round(float(np.median(areas)), 4)}
        print(arm, kind, out[kind], flush=True)
    if seg is not None:
        seg.release()
    (c.out / "perturb").mkdir(exist_ok=True)
    write_json(c.out / "perturb" / f"{arm}.json", {"arm": arm, "created_at": utc_now(), "config": P, "results": out, "ground_truth_read": False,
                                                   "note": "localization stability only; synthetic colour changes, not clinical cross-domain data"})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["audit", "localize", "encode", "refs", "perturb"])
    ap.add_argument("--arm", default="R03")
    ap.add_argument("--force", action="store_true")
    PC.add_paths(ap)
    a = ap.parse_args()
    return {"audit": audit, "localize": localize, "encode": encode, "refs": refs, "perturb": perturb}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())

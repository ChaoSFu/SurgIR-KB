#!/usr/bin/env python3
"""Phase 10B.9 Stage C: visual preprocessing audit (no model forward pass, no recognition experiment).

  python scripts/phase10b9_preprocess.py
  -> reports/phase10b9_preprocess.json (local), reports/phase10b9_preprocessing_review.html + reports/phase10b9_assets/preproc/ (local)

1. The SigLIP2 image processor actually used (transformers SiglipImageProcessor, loaded from the local cache) is inspected and run
   on synthetic images only, to confirm the resize rule. 2. Geometry per image (dev / test unique TopCam queries, 373 references):
   resolution, Qwen / R03 boxes, resize factors and anisotropy, instrument-box share of the final 384 x 384 input, working-end box size
   and patch tokens (Qwen boxes for all images; the Phase 10B.4 human boxes for the 60 pilot images as a check), and the same boxes
   under an aspect-preserving resize + padding (geometry only). 3. A local page: raw image, current Qwen ROI, the real SigLIP2 input
   (processor output de-normalised, 16 px token grid), aspect-preserving + padding, and the working end at original resolution.
"""
from __future__ import annotations

import html
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b9_common as K  # noqa: E402
from surgir_bench.common import read_json, resolve_path, utc_now  # noqa: E402


def processor():
    from transformers import AutoProcessor
    from surgir_bench.retrieval import frozen_r14 as F
    sig, _, _ = F.siglip2_config()
    p = AutoProcessor.from_pretrained(sig.get("model_path") or sig["model_id"], revision=sig.get("model_revision"),
                                      cache_dir=sig.get("cache_dir"), local_files_only=True)
    return p.image_processor, sig


def model_input(ip, im) -> np.ndarray:
    """The exact pixels the SigLIP2 vision tower receives (processor output, de-normalised to uint8 RGB)."""
    px = ip([im.convert("RGB")], return_tensors="np")["pixel_values"][0].transpose(1, 2, 0)
    x = px * np.array(ip.image_std) + np.array(ip.image_mean)
    return np.clip(np.round(x * 255), 0, 255).astype(np.uint8)


def processor_audit(ip, sig: dict) -> dict:
    """Run the real processor on synthetic images: does the resize keep the aspect ratio?"""
    from PIL import Image
    tests = []
    for w, h in ((800, 100), (100, 800), (1000, 1000), (714, 113)):
        im = Image.new("RGB", (w, h), (255, 255, 255))
        s = min(w, h)
        im.paste((0, 0, 0), (0, 0, s, s))                       # a black square of side min(w, h) at the top-left
        x = model_input(ip, im)
        dark = x.mean(axis=2) < 128
        ys, xs = np.nonzero(dark)
        tests.append({"input": [w, h], "output": [int(x.shape[1]), int(x.shape[0])],
                      "square_in_output_wh": [int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)] if len(xs) else None})
    import transformers
    return {"model_id": sig["model_id"], "model_revision": sig.get("model_revision"), "transformers": transformers.__version__,
            "processor": type(ip).__name__, "do_resize": bool(ip.do_resize), "size": {"height": ip.size["height"], "width": ip.size["width"]},
            "resample": int(ip.resample), "do_rescale": bool(ip.do_rescale), "do_normalize": bool(ip.do_normalize),
            "image_mean": list(ip.image_mean), "image_std": list(ip.image_std), "do_pad": getattr(ip, "do_pad", None),
            "do_center_crop": getattr(ip, "do_center_crop", None), "synthetic_tests": tests,
            "aspect_preserved": all(t["square_in_output_wh"] and abs(t["square_in_output_wh"][0] - t["square_in_output_wh"][1]) <= 2 for t in tests)}


def region_ok(reg: dict | None):
    if not reg or reg.get("status") != "OK" or reg.get("visibility") == "not_visible":
        return None
    b = reg.get("bbox")
    return b if b and b[2] > b[0] and b[3] > b[1] else None


def geometry(size, crop, inst, we) -> dict:
    """Raw image and crop -> 384 x 384 (plain resize) vs aspect-preserving; instrument / working-end boxes in the inputs."""
    W, H = size
    full = [0, 0, W, H]
    g = {"size": [W, H], "aspect": round(max(W, H) / min(W, H), 4), "raw_anisotropy": round(K.stretch(W, H)["anisotropy"], 4)}
    if inst:
        bi = K.map_box(inst, full, (K.INPUT, K.INPUT))
        g["instrument_share_raw_input"] = round(K.box_wh(bi)[0] * K.box_wh(bi)[1] / K.INPUT ** 2, 4)
        g["instrument_tokens_raw_input"] = K.tokens(bi)["touched"]
    if crop:
        cw, ch = K.box_wh(crop)
        g["crop_wh"] = [round(cw, 1), round(ch, 1)]
        g["crop_anisotropy"] = round(K.stretch(cw, ch)["anisotropy"], 4)
    if we:
        ww, wh = K.box_wh(we)
        g["we_native_wh"] = [round(ww, 1), round(wh, 1)]
        g["we_raw_input"] = K.tokens(K.map_box(we, full, (K.INPUT, K.INPUT)))
        if crop:
            g["we_crop_input"] = K.tokens(K.map_box(we, crop, (K.INPUT, K.INPUT)))
            g["we_crop_input_keep_aspect"] = K.tokens(K.map_box(we, crop, (K.INPUT, K.INPUT), keep_aspect=True))
            m = K.map_box(we, crop, (K.INPUT, K.INPUT))
            if m:
                mw, mh = K.box_wh(m)
                g["we_crop_input_shape_distortion"] = round(max(mw / ww, mh / wh) / min(mw / ww, mh / wh), 4)
    return g


def agg(rows: list[dict]) -> dict:
    pick = lambda k, sub=None: [(r[k][sub] if sub else r[k]) for r in rows if k in r and r[k] is not None]  # noqa: E731
    return {"n": len(rows), "aspect": K.summary(pick("aspect")), "raw_anisotropy": K.summary(pick("raw_anisotropy")),
            "crop_anisotropy": K.summary(pick("crop_anisotropy")),
            "crop_anisotropy_ge_2": sum(1 for x in pick("crop_anisotropy") if x >= 2), "raw_anisotropy_ge_2": sum(1 for x in pick("raw_anisotropy") if x >= 2),
            "instrument_share_raw_input": K.summary(pick("instrument_share_raw_input")),
            "instrument_tokens_raw_input": K.summary(pick("instrument_tokens_raw_input")),
            "we_n": len(pick("we_native_wh")),
            "we_native_short_side": K.summary([min(x) for x in pick("we_native_wh")]),
            "we_raw_input_tokens": K.summary([x["touched"] for x in pick("we_raw_input")]),
            "we_raw_input_full_tokens": K.summary([x["full"] for x in pick("we_raw_input")]),
            "we_raw_input_short_px": K.summary([min(x["w"], x["h"]) for x in pick("we_raw_input")]),
            "we_crop_input_tokens": K.summary([x["touched"] for x in pick("we_crop_input")]),
            "we_crop_input_keep_aspect_tokens": K.summary([x["touched"] for x in pick("we_crop_input_keep_aspect")]),
            "we_crop_shape_distortion": K.summary(pick("we_crop_input_shape_distortion"))}


def main() -> int:
    from PIL import Image
    c = K.cfg()
    I = c["inputs"]
    ip, sig = processor()
    audit = processor_audit(ip, sig)
    out = {"stage": "p10b9_preprocess", "created_at": utc_now(), "model_forward_passes": 0, "processor": audit,
           "code_paths": {
               "siglip2_global (R12b / A00 / A03 / A04 queries and references, encoders.SigLIP2Encoder)": "SiglipImageProcessor: plain resize to 384 x 384, bilinear, no padding, no crop",
               "siglip2_patch (10A / 10B patch tokens and 10B.6 / 10B.7 crops, PatchEncoder)": "the same processor; identity() records 'plain resize ... no aspect preservation'",
               "dinov2_fineg (FineG KB v1 vectors, encoders.DINOv2Encoder)": "pad to square with the border-median colour, bicubic resize to 448 (aspect preserved)",
               "qwen_grounding (10B.4 amendment A1)": "letterbox to 1000 x 1000, centred on white, Lanczos (aspect preserved)",
               "reference_rotations (R12b)": "0 / 90 / 180 / 270 lossless counter-clockwise transposes of each reference; queries are not rotated"}}
    # ---- queries
    qsets = {}
    for split in ("dev", "test"):
        fz = I["frozen_10b7"][split]
        fm = read_json(resolve_path(fz["dir"]) / "features_manifest.json")
        gp = read_json(K.checked(I["query_grounding_parsed"][split]))
        reg = {r["id"]: r["parsed_p2"]["regions"] for r in gp["rows"]}
        man = read_json(resolve_path(I["query_grounding_parsed"][split]["path"]).parent / "query_manifest.json")["images"]
        rel = {m["id"]: m["rel_path"] for m in man}
        rows = []
        for x in fm["rows"]:
            rg = reg.get(x["grounding_id"], {})
            g = geometry(x["size"], x["qwen_box"], region_ok(rg.get("instrument")), region_ok(rg.get("working_end")))
            g.update(id=x["grounding_id"], sha256=x["sha256"], rel_path=rel[x["grounding_id"]], qwen_fallback=x["qwen_fallback"],
                     r03_anisotropy=round(K.stretch(*K.box_wh(x["r03_box"]))["anisotropy"], 4))
            rows.append(g)
        qsets[split] = rows
        out[f"queries_{split}"] = {**agg(rows), "r03_anisotropy": K.summary([r["r03_anisotropy"] for r in rows]),
                                   "qwen_fallback": sum(1 for r in rows if r["qwen_fallback"])}
    # ---- references
    refs = read_json(resolve_path("reports/phase10b9_reference_audit.json"))["references"]
    boxes = read_json(K.checked(I["reference_boxes"]))["boxes"]
    rp = {r["id"]: r["parsed_p2"]["regions"] for r in read_json(K.checked(I["reference_grounding_parsed"]))["rows"]}
    rrows = []
    for r in refs:
        rg = rp.get(r["rid"], {})
        g = geometry(r["size"], boxes[r["rid"]], region_ok(rg.get("instrument")), region_ok(rg.get("working_end")))
        g.update(id=r["rid"], type_id=r["type_id"])
        rrows.append(g)
    out["references"] = agg(rrows)
    # ---- Phase 10B.4 human boxes (30 dev queries + 30 references) as a check on the Qwen working-end boxes
    hb = read_json(K.checked(I["human_part_boxes"]))["images"]
    pm = read_json(K.checked(I["human_part_boxes"], "manifest", "manifest_sha256"))["images"]
    by_sha = {r["sha256"]: r for r in qsets["dev"]}
    qbox = {x["sha256"]: x["qwen_box"] for x in read_json(resolve_path(I["frozen_10b7"]["dev"]["dir"]) / "features_manifest.json")["rows"]}
    by_file = {r["file"]: r for r in refs}
    human = []
    for m in pm:
        h = hb.get(m["id"], {})
        we = None if (h.get("not_applicable") or {}).get("working_end") else (h.get("boxes") or {}).get("working_end")
        if m["kind"] == "query":
            q = by_sha.get(m["sha256"])
            if not q:
                continue
            crop, qwe, size = qbox[m["sha256"]], q.get("we_native_wh"), q["size"]
        else:
            r = by_file.get(m["rel_path"])
            if not r:
                continue
            crop, size = boxes[r["rid"]], r["size"]
            qwe = next(x.get("we_native_wh") for x in rrows if x["id"] == r["rid"])
        g = geometry(size, crop, None, we)
        g.update(id=m["id"], kind=m["kind"], qwen_we_native_wh=qwe, human_completeness=(h.get("completeness") or {}).get("working_end"))
        human.append(g)
    out["human_pilot"] = {"queries": agg([x for x in human if x["kind"] == "query"]), "references": agg([x for x in human if x["kind"] == "reference"]),
                          "rows": human}
    out["rows"] = {"dev": qsets["dev"], "test": qsets["test"], "references": rrows}
    K.write(resolve_path("reports/phase10b9_preprocess.json"), out)
    print("processor aspect preserved:", audit["aspect_preserved"], [t["square_in_output_wh"] for t in audit["synthetic_tests"]])
    for k in ("queries_dev", "queries_test", "references"):
        v = out[k]
        print(k, "crop anisotropy", v["crop_anisotropy"].get("median"), ">=2:", v["crop_anisotropy_ge_2"], "| raw anisotropy >=2:", v["raw_anisotropy_ge_2"],
              "| WE tokens raw", v["we_raw_input_tokens"].get("median"), "crop", v["we_crop_input_tokens"].get("median"))
    page(c, ip, qsets["dev"], refs, rrows, boxes, rp)
    return 0


# ---------------------------------------------------------------------------------------------------- local page
def page(c, ip, qdev, refs, rrows, boxes, rp) -> None:
    from PIL import Image
    out_dir = resolve_path("reports")
    A = out_dir / "phase10b9_assets" / "preproc"
    A.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(c["stage_c"]["seed"])
    qs = rnd.sample(qdev, c["stage_c"]["sample_dev_queries"])
    ext = sorted(rrows, key=lambda r: -r["aspect"])[:c["stage_c"]["sample_extreme_refs"]]
    pri = [r for r in rrows if r["type_id"] in c["stage_a"]["priority_types"] and r not in ext]
    data_root = resolve_path("FGVC12_CVPR2025_Datasets")
    reff = {r["rid"]: r for r in refs}

    def save(arr_or_im, name):
        p = A / name
        (Image.fromarray(arr_or_im) if isinstance(arr_or_im, np.ndarray) else arr_or_im).save(p)
        return os.path.relpath(p, out_dir)

    def pad_square(im):
        from surgir_bench.retrieval.encoders import pad_to_square
        return pad_to_square(im).resize((K.INPUT, K.INPUT), Image.BILINEAR)

    def item(key, label, path, crop, we, info):
        im = Image.open(path).convert("RGB")
        roi = im.crop(tuple(int(round(v)) for v in crop))
        raw = K.opaque_link(path, A / f"{key}_raw{Path(path).suffix}")     # no class folder in any link
        cells = {"raw": os.path.relpath(raw, out_dir), "roi": save(roi, f"{key}_roi.png"), "in_raw": save(model_input(ip, im), f"{key}_in_raw.png"),
                 "in_roi": save(model_input(ip, roi), f"{key}_in_roi.png"), "pad_roi": save(pad_square(roi), f"{key}_pad_roi.png")}
        if we:
            wb = [int(round(v)) for v in we]
            m = 0.25
            ww, wh = wb[2] - wb[0], wb[3] - wb[1]
            ctx = [max(0, wb[0] - int(m * ww)), max(0, wb[1] - int(m * wh)), min(im.width, wb[2] + int(m * ww)), min(im.height, wb[3] + int(m * wh))]
            cells["we_native"] = save(im.crop(tuple(ctx)), f"{key}_we_native.png")
            mb = K.map_box(ctx, crop, (K.INPUT, K.INPUT))
            if mb:
                x = model_input(ip, roi)
                cells["we_in_roi"] = save(Image.fromarray(x).crop(tuple(int(round(v)) for v in mb)), f"{key}_we_in_roi.png")
        return {"key": key, "label": label, **cells, "info": info}

    rows = []
    gpd = read_json(K.checked(c["inputs"]["query_grounding_parsed"]["dev"]))
    qreg = {r["id"]: r["parsed_p2"]["regions"] for r in gpd["rows"]}
    fm = {x["grounding_id"]: x for x in read_json(resolve_path(c["inputs"]["frozen_10b7"]["dev"]["dir"]) / "features_manifest.json")["rows"]}
    for q in qs:
        we = region_ok(qreg.get(q["id"], {}).get("working_end"))
        rows.append(item(q["id"], f"dev 查询 {q['id']}（不显示 GT）", data_root / q["rel_path"], fm[q["id"]]["qwen_box"], we,
                         {k: q.get(k) for k in ("size", "crop_wh", "crop_anisotropy", "we_native_wh", "we_raw_input", "we_crop_input", "we_crop_input_keep_aspect")}))
    for r in ext + pri:
        we = region_ok(rp.get(r["id"], {}).get("working_end"))
        rows.append(item(r["id"], f"参考图 {r['id']} · {r['type_id'].replace('type:', '')}{' · 长宽比最极端' if r in ext else ''}", K.ref_path(reff[r["id"]]),
                         boxes[r["id"]], we, {k: r.get(k) for k in ("size", "aspect", "crop_wh", "crop_anisotropy", "we_native_wh", "we_raw_input", "we_crop_input", "we_crop_input_keep_aspect")}))
    page_html = TEMPLATE.replace("__DATA__", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")).replace("__GENERATED__", html.escape(utc_now()))
    p = out_dir / "phase10b9_preprocessing_review.html"
    p.write_text(page_html)
    print(p, len(rows), "items")


TEMPLATE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Phase 10B.9 预处理审查（本地）</title><style>
body{font:13px/1.45 -apple-system,"PingFang SC",sans-serif;margin:14px;background:#f6f6f4}
.it{background:#fff;border:1px solid #ddd;border-radius:6px;margin:12px 0;padding:8px 10px}
.row{display:flex;gap:10px;align-items:flex-start;overflow-x:auto}.cell{flex:none}.cell .t{font-size:12px;color:#555;margin-bottom:3px;max-width:390px}
.cell img{border:1px solid #bbb;background:#fff;display:block}.grid{position:relative;width:384px;height:384px}
.grid img{width:384px;height:384px}.grid:after{content:"";position:absolute;inset:0;pointer-events:none;
background-image:linear-gradient(to right,rgba(255,0,0,.25) 1px,transparent 1px),linear-gradient(to bottom,rgba(255,0,0,.25) 1px,transparent 1px);background-size:16px 16px}
.px img{image-rendering:pixelated}.info{font-size:12px;color:#444;margin-top:4px}
</style></head><body><h2>Phase 10B.9 Stage C：视觉预处理审查（本地页面；不是识别实验）</h2>
<p>每行：原图（链接为原始分辨率）· 当前 Qwen ROI（原始像素）· 当前 SigLIP2 实际输入（由真实图像处理器生成后反归一化；红线为 16 px token 网格，24 × 24）·
保持长宽比 + 填充（几何对照，未用于任何识别）· 工作端原始分辨率局部图 · 同一局部在当前 SigLIP2 ROI 输入中的样子（放大显示，像素化）。
原始全图对应的 SigLIP2 输入见每行末尾。查询图不显示 GT。生成于 __GENERATED__</p><div id="L"></div>
<script>const D=__DATA__;const esc=s=>String(s==null?"":s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const L=document.getElementById("L");
for(const r of D){const i=r.info;const tk=x=>x?`${x.touched} 个 token（完整 ${x.full}），${x.w}×${x.h} px`:"—";
const d=document.createElement("div");d.className="it";
d.innerHTML=`<b>${esc(r.label)}</b><div class="info">原图 ${i.size[0]}×${i.size[1]}${i.aspect?`，长宽比 ${i.aspect}`:""}；ROI ${i.crop_wh?i.crop_wh.join("×"):"—"}，缩放各向异性 ${i.crop_anisotropy??"—"}；
工作端原始 ${i.we_native_wh?i.we_native_wh.join("×"):"—"} px · 在原图输入中 ${tk(i.we_raw_input)} · 在 ROI 输入中 ${tk(i.we_crop_input)} · 保持长宽比时 ${tk(i.we_crop_input_keep_aspect)}</div>
<div class="row"><div class="cell"><div class="t">原图（点击看原始分辨率）</div><a href="${esc(r.raw)}" target="_blank"><img src="${esc(r.raw)}" style="max-width:300px;max-height:300px"></a></div>
<div class="cell"><div class="t">当前 Qwen ROI（原始像素）</div><a href="${esc(r.roi)}" target="_blank"><img src="${esc(r.roi)}" style="max-width:300px;max-height:300px"></a></div>
<div class="cell"><div class="t">当前 SigLIP2 实际输入：ROI → 384×384</div><div class="grid"><img src="${esc(r.in_roi)}"></div></div>
<div class="cell"><div class="t">对照：ROI 保持长宽比 + 填充 → 384×384</div><img src="${esc(r.pad_roi)}" width="384" height="384"></div>
${r.we_native?`<div class="cell px"><div class="t">工作端原始分辨率（含 25% 边距）</div><a href="${esc(r.we_native)}" target="_blank"><img src="${esc(r.we_native)}" style="height:200px"></a></div>`:""}
${r.we_in_roi?`<div class="cell px"><div class="t">同一局部在当前 ROI 输入中（放大）</div><img src="${esc(r.we_in_roi)}" style="height:200px"></div>`:""}
<div class="cell"><div class="t">当前 SigLIP2 实际输入：原图 → 384×384</div><div class="grid"><img src="${esc(r.in_raw)}"></div></div></div>`;L.appendChild(d)}
</script></body></html>"""


if __name__ == "__main__":
    sys.exit(main())

"""Official PDF catalog parsing (KLS Martin General Surgery, 90-100-48-07) with PyMuPDF.

Verified page layout (catalog pages, A4, 5 languages):
  * page header block: German / English / Spanish / French / Italian family name
  * per instrument group: one 1/2-scale overall drawing shared by an SKU range, a label block
    "<Eponym> / <first SKU> - / <last SKU> / <length cm / inch>", and one 1/1-scale working-end
    drawing directly above each individual article number ("11-252-14-07").
  * scale markers "1⁄2", "1⁄1" are text spans next to the drawings.

Association rules (geometric, conservative):
  * working-end drawing <-> SKU: the art-no span directly below the image (vertical gap <= 40 pt,
    horizontal centre inside the image's x-range +/- 12 pt). Exactly one candidate -> 'auto_geometric';
    otherwise 'needs_review_ambiguous' (no association stored as fact).
  * overall drawing <-> SKU range: the group label block directly below/next to the image whose
    range covers the SKUs; shared by all SKUs in the range (one image_id, several product_ids).
  * length: a length text directly below an art-no span is SKU-specific; otherwise the group
    label length applies to every SKU in the group's range.
Every extracted item keeps: pdf file, page number, text, bbox, source URL.
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path

import pymupdf

from ..common.core import Config, clean_text, image_id_from_sha, product_id, sha256_bytes, utc_now, write_jsonl
from ..common.fetcher import PoliteFetcher, url_key

log = logging.getLogger("surgir_kb.pdf")
ART = re.compile(r"\b(\d{2}-\d{3}-\d{2}-\d{2})\b")
LEN = re.compile(r"(\d+(?:,\d+)?)\s*cm\s*/\s*(\d+)\s*(?:(\d)\s*/\s*(\d))?\s*\"?")
SCALE = re.compile(r"^\s*1\s*⁄\s*([12])\s*$")
FRACTION_SLASH = "⁄"


def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _lines(block) -> list[str]:
    return [clean_text("".join(s["text"] for s in l["spans"])) for l in block["lines"]]


def parse_page(page, pno: int) -> dict:
    d = page.get_text("dict")
    texts, lines, images = [], [], []
    for b in d["blocks"]:
        if b["type"] != 0:
            continue
        texts.append({"bbox": b["bbox"], "lines": [x for x in _lines(b) if x]})
        for l in b["lines"]:
            t = clean_text("".join(s["text"] for s in l["spans"]))
            if t:
                lines.append({"bbox": l["bbox"], "text": t})
    for info in page.get_image_info(xrefs=True):
        if info["xref"]:
            images.append({"bbox": info["bbox"], "xref": info["xref"], "w": info["width"], "h": info["height"]})
    header = None
    for t in texts:
        if t["bbox"][1] < 80 and len(t["lines"]) >= 2 and not ART.search(" ".join(t["lines"])):
            header = {"de": t["lines"][0], "en": t["lines"][1] if len(t["lines"]) > 1 else None, "bbox": t["bbox"]}
            break
    lines.sort(key=lambda l: (round(l["bbox"][0]), l["bbox"][1]))
    arts, groups, lengths, scales = [], [], [], []
    used = set()
    for i, l in enumerate(lines):
        t = l["text"]
        sm = SCALE.match(t.replace("/", FRACTION_SLASH))
        if sm:
            scales.append({"bbox": l["bbox"], "scale": "1:" + sm.group(1)})
            continue
        m = re.fullmatch(r"(\d{2}-\d{3}-\d{2}-\d{2})\s*(-)?", t)
        if m and m.group(2):
            # range start: next line in same column is the range end
            nxt = next((x for x in lines[i + 1:] if abs(x["bbox"][0] - l["bbox"][0]) < 4 and 0 <= x["bbox"][1] - l["bbox"][3] < 8), None)
            if nxt and ART.fullmatch(nxt["text"]):
                name_line = next((x for x in reversed(lines[:i]) if abs(x["bbox"][0] - l["bbox"][0]) < 4
                                  and 0 <= l["bbox"][1] - x["bbox"][3] < 8 and not ART.search(x["text"])), None)
                len_line = next((x for x in lines if abs(x["bbox"][0] - l["bbox"][0]) < 4 and 0 <= x["bbox"][1] - nxt["bbox"][3] < 8
                                 and LEN.search(x["text"])), None)
                bb = [min(l["bbox"][0], (name_line or l)["bbox"][0]), (name_line or l)["bbox"][1], max(l["bbox"][2], nxt["bbox"][2]), nxt["bbox"][3]]
                groups.append({"bbox": bb, "name": name_line["text"] if name_line else None, "range": (m.group(1), nxt["text"]),
                               "text": " / ".join(x["text"] for x in [name_line, l, nxt, len_line] if x),
                               "length_text": LEN.search(len_line["text"]).group(0) if len_line else None})
                used.add(id(nxt))
            continue
        tm = re.match(r"(\d{2}-\d{3}-\d{2}-\d{2})\s+(\S.*)$", t)
        if not m and tm and not tm.group(2).startswith("-") and (LEN.search(tm.group(2)) or re.search(r"Ø|mm|cm", tm.group(2))):
            # table row: '<art no> <length> <diameter ...>' (e.g. probe tables)
            arts.append({"sku": tm.group(1), "bbox": l["bbox"], "text": t,
                         "length_text": LEN.search(tm.group(2)).group(0) if LEN.search(tm.group(2)) else None,
                         "note_en": None, "notes": [], "inline_name": None, "table_row": tm.group(2)})
            continue
        if m and id(l) not in used:
            # stand-alone art no; collect the column of lines directly below (length + 5-language note)
            below, cur = [], l
            for x in lines[i + 1:]:
                if abs(x["bbox"][0] - l["bbox"][0]) < 4 and 0 <= x["bbox"][1] - cur["bbox"][3] < 6:
                    if ART.search(x["text"]):
                        break
                    below.append(x["text"])
                    cur = x
            name_above = next((x for x in reversed(lines[:i]) if abs(x["bbox"][0] - l["bbox"][0]) < 4
                               and 0 <= l["bbox"][1] - x["bbox"][3] < 6 and not ART.search(x["text"])
                               and not SCALE.match(x["text"].replace("/", FRACTION_SLASH))), None)
            length_txt = next((LEN.search(x).group(0) for x in below[:2] if LEN.search(x)), None)
            notes = [x for x in below if not LEN.search(x)]
            arts.append({"sku": m.group(1), "bbox": l["bbox"], "text": t, "length_text": length_txt,
                         "note_en": notes[1] if len(notes) == 5 else None, "notes": notes[:5],
                         "inline_name": name_above["text"] if name_above else None})
            continue
        if LEN.search(t) and not ART.search(t):
            lengths.append({"bbox": l["bbox"], "text": LEN.search(t).group(0)})
    return {"page": pno + 1, "header": header, "arts": arts, "groups": groups, "lengths": lengths, "scales": scales,
            "images": images, "text_blocks": texts}


def length_mm(text: str) -> float | None:
    m = LEN.search(text or "")
    return round(float(m.group(1).replace(",", ".")) * 10, 1) if m else None


def _sku_in_range(sku: str, rng: tuple[str, str]) -> bool:
    return rng[0] <= sku <= rng[1]


def _own_scale(pg: dict, bbox) -> str | None:
    """Catalog convention: the scale marker sits at the lower-left corner, outside the drawing."""
    x0, y0, x1, y1 = bbox
    best, bd = None, 1e9
    for s in pg["scales"]:
        sx0, sy0, sx1, sy1 = s["bbox"]
        cy = (sy0 + sy1) / 2
        if sx1 <= x0 + 3 and x0 - sx0 <= 30 and abs(cy - y1) <= 15:
            d = (x0 - sx1) + abs(cy - y1)
            if d < bd:
                best, bd = s["scale"], d
    return best


def image_scales(pg: dict) -> dict:
    """xref-bbox -> (scale, source). Unmarked drawings inherit the scale of a marked drawing in the
    same row (bottom-aligned within 6 pt, similar width) - the catalog prints one marker per row."""
    out = {}
    ims = pg["images"]
    for im in ims:
        sc = _own_scale(pg, im["bbox"])
        if sc:
            out[id(im)] = (sc, "marker")
    for im in ims:
        if id(im) in out:
            continue
        w = im["bbox"][2] - im["bbox"][0]
        for ref in ims:
            if id(ref) in out and out[id(ref)][1] == "marker":
                rw = ref["bbox"][2] - ref["bbox"][0]
                if abs(ref["bbox"][3] - im["bbox"][3]) <= 6 and ref["bbox"][0] < im["bbox"][0] and 0.5 <= (w / max(rw, 1)) <= 2.0:
                    out[id(im)] = (out[id(ref)][0], "row_propagation")
                    break
    return out


def _len_key(text: str | None) -> str | None:
    m = LEN.search(text or "")
    return m.group(1).replace(",", ".") if m else None


def _matrix_row_skus(pg: dict, bbox) -> tuple[list[str], str | None]:
    """Tip drawing labelled with a length directly below -> SKUs in the table row with the same length label."""
    x0, y0, x1, y1 = bbox
    labels = [L for L in pg["lengths"] if 0 <= L["bbox"][1] - y1 <= 40 and x0 - 12 <= _center(L["bbox"])[0] <= x1 + 12]
    if len(labels) != 1:
        return [], None
    key = _len_key(labels[0]["text"])
    rows = [L for L in pg["lengths"] if L is not labels[0] and _len_key(L["text"]) == key and L["bbox"][1] > y1 - 600]
    skus = set()
    for r in rows:
        cy = _center(r["bbox"])[1]
        for a in pg["arts"]:
            if abs(_center(a["bbox"])[1] - cy) <= 4 and a["bbox"][0] > r["bbox"][0]:
                skus.add(a["sku"])
    return sorted(skus), labels[0]["text"]


def _matrix_column_skus(pg: dict, im: dict) -> list[str]:
    """Overall drawing standing above a table column -> the article numbers of that column."""
    x0, y0, x1, y1 = im["bbox"]
    col = [a for a in pg["arts"] if 0 < a["bbox"][1] - y1 <= 220 and x0 - 8 <= _center(a["bbox"])[0] <= x1 + 8]
    if len(col) < 2:
        return []
    xs = [_center(a["bbox"])[0] for a in col]
    if max(xs) - min(xs) > 25:
        return []
    others = [o for o in pg["images"] if o is not im and o["bbox"][1] < col[0]["bbox"][1]
              and o["bbox"][0] - 8 <= xs[0] <= o["bbox"][2] + 8 and abs(o["bbox"][3] - y1) < 200]
    return [] if others else sorted({a["sku"] for a in col})


def associate(pg: dict) -> dict:
    """Return associations for one parsed page (see module docstring for the rules)."""
    out = {"working_end": [], "overall": [], "sku_length": {}, "sku_group": {}, "sku_note": {}}
    for a in pg["arts"]:
        gs = [g for g in pg["groups"] if _sku_in_range(a["sku"], g["range"])]
        if len(gs) == 1:
            out["sku_group"][a["sku"]] = gs[0]
        elif a.get("inline_name"):
            out["sku_group"][a["sku"]] = {"name": a["inline_name"], "range": (a["sku"], a["sku"]), "bbox": a["bbox"],
                                          "length_text": None, "text": a["text"]}
        if a.get("length_text"):
            out["sku_length"][a["sku"]] = {"text": a["length_text"], "scope": "sku"}
        elif a["sku"] in out["sku_group"] and out["sku_group"][a["sku"]].get("length_text"):
            out["sku_length"][a["sku"]] = {"text": out["sku_group"][a["sku"]]["length_text"], "scope": "group_label"}
        if a.get("note_en"):
            out["sku_note"][a["sku"]] = {"en": a["note_en"], "all": a["notes"]}
    scales = image_scales(pg)
    for im in pg["images"]:
        x0, y0, x1, y1 = im["bbox"]
        scale, scale_src = scales.get(id(im), (None, None))
        below = [a for a in pg["arts"] if 0 <= a["bbox"][1] - y1 <= 40 and x0 - 12 <= _center(a["bbox"])[0] <= x1 + 12]
        grp_below = [g for g in pg["groups"] if 0 <= g["bbox"][1] - y1 <= 50 and x0 - 20 <= _center(g["bbox"])[0] <= x1 + 40]
        if scale == "1:1":
            if len(below) == 1:
                out["working_end"].append({"image": im, "sku": below[0]["sku"], "scale": scale, "scale_source": scale_src,
                                           "status": "auto_geometric"})
            else:
                row_skus, label = _matrix_row_skus(pg, im["bbox"]) if not below else ([], None)
                if row_skus:
                    out["working_end"].append({"image": im, "sku": None, "skus": row_skus, "scale": scale, "scale_source": scale_src,
                                               "status": "auto_geometric_matrix_row", "matrix_label": label})
                else:
                    out["working_end"].append({"image": im, "sku": None, "candidates": [a["sku"] for a in below], "scale": scale,
                                               "status": "needs_review_ambiguous"})
            continue
        if scale == "1:2":
            if len(below) == 1 and not grp_below:
                out["overall"].append({"image": im, "skus": [below[0]["sku"]], "group": None, "scale": scale, "status": "auto_geometric"})
                continue
            if len(grp_below) == 1 and not below:
                g = grp_below[0]
                skus = sorted({a["sku"] for a in pg["arts"] if _sku_in_range(a["sku"], g["range"])})
                out["overall"].append({"image": im, "skus": skus, "group": g, "scale": scale,
                                       "status": "auto_geometric" if skus else "needs_review_ambiguous"})
                continue
            col_skus = _matrix_column_skus(pg, im) if not below and not grp_below else []
            if col_skus:
                out["overall"].append({"image": im, "skus": col_skus, "group": None, "scale": scale, "status": "auto_geometric_matrix_column"})
                continue
            out["overall"].append({"image": im, "skus": [], "candidates": [a["sku"] for a in below], "group": None, "scale": scale,
                                   "status": "needs_review_ambiguous"})
            continue
        out["overall"].append({"image": im, "skus": [], "candidates": [a["sku"] for a in below], "group": None, "scale": scale,
                               "status": "unassociated_no_scale_marker"})
    return out


def run_pdf_stage(cfg: Config, download: bool = False, max_pages: int | None = None) -> dict:
    from ..normalization.names import map_to_type
    scfg = cfg.source("kls_martin")
    fetcher = PoliteFetcher(cfg, "kls_martin")
    rights = cfg["rights"]["default_status"]
    stats = defaultdict(int)
    products: dict[str, dict] = {}
    image_rows: dict[str, dict] = {}
    assoc_rows = []
    for url in scfg.get("pdf_catalogs", []):
        if download:
            res = fetcher.fetch(url, kind="pdf")
        else:
            latest = fetcher.manifest.get_latest(url_key(url))
            if not latest:
                log.warning("PDF not downloaded yet: %s (run with --download)", url)
                continue
            from ..common.fetcher import FetchResult
            res = FetchResult(url=url, final_url=latest["final_url"], status=latest["status"], content=b"", content_type="application/pdf",
                              sha256=latest["sha256"], raw_path=latest["raw_path"], fetched_at=latest["fetched_at"], from_cache=True,
                              source_ref_id=f"src:kls_martin:{latest['url_key'][:12]}:{latest['sha256'][:12]}")
        pdf_name = url.rsplit("/", 1)[-1]
        doc = pymupdf.open(res.raw_path)
        n = doc.page_count if not max_pages else min(max_pages, doc.page_count)
        img_dir = cfg.path("images") / "kls_martin_pdf"
        for pno in range(n):
            pg = parse_page(doc[pno], pno)
            if not pg["arts"]:
                continue
            stats["pages_with_articles"] += 1
            asc = associate(pg)
            header_en = (pg["header"] or {}).get("en")
            src_ref = {"source_ref_id": f"{res.source_ref_id}:p{pno + 1}", "manufacturer": "KLS Martin", "url": url,
                       "final_url": res.final_url, "source_type": "pdf", "raw_path": res.raw_path, "sha256": res.sha256,
                       "fetched_at": res.fetched_at, "http_status": res.status, "page": pno + 1}
            for a in pg["arts"]:
                sku = a["sku"]
                grp = asc["sku_group"].get(sku)
                eponym = (grp or {}).get("name")
                name = ", ".join(x for x in [header_en, eponym] if x)
                mapping = map_to_type(f"{eponym or ''} {header_en or ''}")
                pid = product_id("KLS Martin", sku)
                prod = products.setdefault(pid, {
                    "product_id": pid, "manufacturer": "KLS Martin", "sku": sku, "product_name": name or sku,
                    "product_url": url, "category_path": [x for x in [header_en] if x], "description": None, "specs": [],
                    "variants": [], "images": [], "documents": [], "source_refs": [], "acquired_at": utc_now(),
                    "adapter": "kls_martin_pdf", "adapter_version": "1.0", "parse_warnings": [], "_typed": bool(mapping["canonical_type_id"]),
                })
                if src_ref["source_ref_id"] not in [r["source_ref_id"] for r in prod["source_refs"]]:
                    prod["source_refs"].append(src_ref)
                sid = src_ref["source_ref_id"]
                loc = f"pdf:{pdf_name}#page={pno + 1};bbox={[round(x, 1) for x in a['bbox']]}"
                if header_en:
                    prod["specs"].append({"label": "pdf_section", "value": header_en, "group": "pdf", "origin": f"pdf:{pdf_name}#page={pno + 1};header", "source_ref_id": sid})
                if eponym:
                    prod["specs"].append({"label": "pdf_group_name", "value": eponym, "group": "pdf", "origin": loc, "source_ref_id": sid})
                if a.get("table_row"):
                    prod["specs"].append({"label": "pdf_table_row", "value": a["table_row"], "group": "pdf", "origin": loc, "source_ref_id": sid})
                note = asc["sku_note"].get(sku)
                if note:
                    prod["specs"].append({"label": "pdf_sku_note", "value": note["en"], "group": "pdf", "origin": loc, "source_ref_id": sid})
                L = asc["sku_length"].get(sku)
                if L:
                    prod["specs"].append({"label": "pdf_length", "value": L["text"], "group": f"pdf:{L['scope']}", "origin": loc, "source_ref_id": sid})
                stats["sku_mentions"] += 1
            # images (only for groups mapping to a taxonomy type, to bound volume)
            for kind in ("working_end", "overall"):
                for item in asc[kind]:
                    skus = [item["sku"]] if item.get("sku") else item.get("skus", [])
                    typed = [s for s in skus if products.get(product_id("KLS Martin", s), {}).get("_typed")]
                    assoc_rows.append({"pdf": pdf_name, "page": pno + 1, "kind": kind, "bbox": [round(x, 1) for x in item["image"]["bbox"]],
                                       "xref": item["image"]["xref"], "skus": skus, "candidates": item.get("candidates"),
                                       "scale_marker": item.get("scale"), "scale_source": item.get("scale_source"), "status": item["status"],
                    "matrix_label": item.get("matrix_label"),
                                       "group_label": (item.get("group") or {}).get("text")})
                    stats[f"assoc_{kind}_{item['status']}"] += 1
                    if not item["status"].startswith("auto_geometric") or not typed:
                        continue
                    src_kind = "official_pdf_embedded"
                    try:
                        pix = pymupdf.Pixmap(doc, item["image"]["xref"])
                        if pix.colorspace is None:
                            raise ValueError("stencil/mask image without colorspace")
                        if pix.alpha or pix.n - pix.alpha >= 4:
                            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                        png = pix.tobytes("png")
                    except Exception as e:  # noqa: BLE001
                        # fallback: render exactly the image's page region (official rendering, no added detail)
                        try:
                            pix = doc[pno].get_pixmap(clip=pymupdf.Rect(item["image"]["bbox"]), dpi=300)
                            png = pix.tobytes("png")
                            src_kind = "official_pdf_render_crop"
                            stats["image_render_fallback"] += 1
                        except Exception as e2:  # noqa: BLE001
                            stats["image_extract_failed"] += 1
                            log.warning("extract failed p%d xref %s: %s / %s", pno + 1, item["image"]["xref"], e, e2)
                            continue
                    sha = sha256_bytes(png)
                    iid = image_id_from_sha(sha)
                    fp = img_dir / sha[:2] / f"{sha}.png"
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    if not fp.exists():
                        fp.write_bytes(png)
                    role = "part_illustration" if kind == "working_end" else "global_illustration"
                    rec = image_rows.setdefault(iid, {
                        "image_id": iid, "product_id": product_id("KLS Martin", typed[0]), "product_ids": [],
                        "source_url": f"{url}#page={pno + 1}", "source_urls": [f"{url}#page={pno + 1}"],
                        "local_path": str(fp.relative_to(cfg.path("data_root").parent)), "image_role": role,
                        "role_method": f"pdf_layout:{kind}(scale {item.get('scale') or 'n/a'};{item['status']})",
                        "role_confidence": 0.85 if item["status"] == "auto_geometric" else 0.75,
                        "role_review_status": "auto_heuristic_unreviewed", "width": pix.width, "height": pix.height, "format": "PNG",
                        "bytes": len(png), "sha256": sha, "perceptual_hash": None, "near_duplicate_of": [], "quality_status": "ok",
                        "quality_flags": ["pdf_embedded_raster_reencoded_png" if src_kind == "official_pdf_embedded" else "pdf_region_rendered_300dpi"], "download_status": "extracted_from_pdf",
                        "download_error": None, "source_type": src_kind, "source_page": pno + 1,
                        "source_bbox_xyxy": [round(x, 1) for x in item["image"]["bbox"]], "source_ref_id": f"{res.source_ref_id}:p{pno + 1}",
                        "rendition_note": f"embedded raster xref {item['image']['xref']} of {pdf_name}; scale marker {item.get('scale')}",
                        "rights_status": rights, "_features": {}, "_hints": [],
                        "_pdf_association": {"kind": kind, "status": item["status"], "skus": skus, "scale_marker": item.get("scale")},
                    })
                    for s in typed:
                        p2 = product_id("KLS Martin", s)
                        if p2 not in rec["product_ids"]:
                            rec["product_ids"].append(p2)
                    stats[f"images_{kind}"] += 1
    # finalize PDF products (only typed groups are kept as products; all associations are logged)
    rows = []
    for p in products.values():
        typed = p.pop("_typed")
        if not typed:
            continue
        seen, specs = set(), []
        for s in p["specs"]:
            k = (s["label"], s["value"])
            if k not in seen:
                seen.add(k)
                specs.append(s)
        p["specs"] = [{"label": "sku", "value": p["sku"], "group": "pdf", "origin": "pdf:art_no_span",
                       "source_ref_id": p["source_refs"][0]["source_ref_id"]}] + specs
        rows.append(p)
    # perceptual hash for pdf images
    import imagehash
    from PIL import Image
    for r in image_rows.values():
        try:
            with Image.open(cfg.path("data_root").parent / r["local_path"]) as im:
                r["perceptual_hash"] = str(imagehash.phash(im.convert("RGB")))
        except Exception:  # noqa: BLE001
            r["quality_status"] = "invalid"
    write_jsonl(cfg.path("processed") / "products" / "kls_martin_pdf.jsonl", rows, sort_key="product_id")
    write_jsonl(cfg.path("manifests") / "pdf_images.jsonl", image_rows.values(), sort_key="image_id")
    write_jsonl(cfg.path("manifests") / "pdf_associations.jsonl", assoc_rows)
    stats["pdf_products_typed"] = len(rows)
    stats["pdf_images"] = len(image_rows)
    return dict(stats)

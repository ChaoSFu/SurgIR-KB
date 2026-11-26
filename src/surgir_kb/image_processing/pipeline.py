"""Phase 2: official image acquisition and quality control (stage `images`).

* Downloads only image URLs that the official product page itself references (adapters record
  them), through the PoliteFetcher (robots, Visit-time, crawl delay, allow-list).
* Stores original bytes content-addressed: data/images/<source>/<sha[:2]>/<sha256>.<ext>
  (hard link to the immutable raw snapshot). The image_id is derived from the SHA-256, so an
  image shared by several SKUs is ONE record with several product_ids, never several pieces of
  independent visual evidence.
* QC: decode validity, resolution, placeholder filter, pHash near-duplicate groups.
* Role: transparent heuristics (see roles.py) -> auto_heuristic_unreviewed.
"""
from __future__ import annotations

import io
import logging
import os
import shutil
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image

from ..common.core import Config, image_id_from_sha, read_jsonl, utc_now, write_jsonl
from ..common.fetcher import BotChallenge, BudgetExhausted, PoliteFetcher, PolicyBlocked, PolicyDeferred
from .roles import classify_role

log = logging.getLogger("surgir_kb.images")
Image.MAX_IMAGE_PIXELS = 120_000_000
FMT_EXT = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif", "TIFF": "tif", "AVIF": "avif", "MPO": "jpg"}


def manifest_path(cfg: Config) -> Path:
    return cfg.path("manifests") / "images.jsonl"


def links_path(cfg: Config, source: str) -> Path:
    """One link file per source, so image jobs for different sites can run in parallel safely."""
    return cfg.path("manifests") / "image_links" / f"{source}.jsonl"


def all_links(cfg: Config) -> list[dict]:
    rows = []
    for f in sorted((cfg.path("manifests") / "image_links").glob("*.jsonl")):
        rows += read_jsonl(f)
    return rows


def _store(cfg: Config, source: str, raw_path: str, sha: str, ext: str) -> str:
    d = cfg.path("images") / source / sha[:2]
    d.mkdir(parents=True, exist_ok=True)
    dst = d / f"{sha}.{ext}"
    if not dst.exists():
        try:
            os.link(raw_path, dst)
        except OSError:
            shutil.copyfile(raw_path, dst)
    return str(dst.relative_to(cfg.path("data_root").parent))


def download(cfg: Config, sources: list[str], limit: int | None = None) -> dict:
    """Download every referenced image not yet downloaded. Writes image_links.jsonl (one row per
    product-image reference) - resumable: links already 'downloaded' are skipped."""
    placeholders = set(cfg["images"].get("placeholder_urls", []))
    stats = defaultdict(int)
    fetchers: dict[str, PoliteFetcher] = {}
    n_new = 0
    for source in sources:
        prods = read_jsonl(cfg.path("processed") / "products" / f"{source}.jsonl")
        links = {(r["product_id"], r["url"]): r for r in read_jsonl(links_path(cfg, source))}
        f = fetchers.setdefault(source, PoliteFetcher(cfg, source))
        stop = False
        for p in prods:
            if stop:
                break
            for im in p["images"][: int(cfg["images"]["max_per_product"])]:
                key = (p["product_id"], im["url"])
                prev = links.get(key)
                if prev and prev["download_status"] in ("downloaded", "cached", "skipped_placeholder"):
                    stats["already"] += 1
                    continue
                row = {"product_id": p["product_id"], "source": source, "url": im["url"], "download_url": im["download_url"],
                       "position": im["position"], "origin": im["origin"], "hint": im.get("hint"), "alt": im.get("alt"),
                       "page_source_ref_id": im["source_ref_id"], "attempted_at": utc_now()}
                if im["url"] in placeholders or im["download_url"] in placeholders:
                    row.update(download_status="skipped_placeholder")
                    links[key] = row
                    stats["placeholder"] += 1
                    continue
                if limit and n_new >= limit:
                    stop = True
                    break
                try:
                    res = f.fetch(im["download_url"], kind="image")
                    if res.status != 200:
                        raise RuntimeError(f"HTTP {res.status}")
                    row.update(download_status="cached" if res.from_cache else "downloaded", sha256=res.sha256,
                               raw_path=res.raw_path, content_type=res.content_type, final_url=res.final_url,
                               fetched_at=res.fetched_at, image_source_ref_id=res.source_ref_id)
                    stats["ok"] += 1
                    n_new += 0 if res.from_cache else 1
                except PolicyDeferred as e:
                    row.update(download_status="deferred", error=str(e))
                    stats["deferred"] += 1
                except (BotChallenge, BudgetExhausted) as e:
                    row.update(download_status="blocked", error=str(e))
                    stats["blocked"] += 1
                    stop = True
                except PolicyBlocked as e:
                    row.update(download_status="blocked", error=str(e))
                    stats["blocked"] += 1
                except Exception as e:
                    row.update(download_status="failed", error=f"{type(e).__name__}: {e}")
                    stats["failed"] += 1
                links[key] = row
                if len(links) % 25 == 0:
                    write_jsonl(links_path(cfg, source), links.values())   # periodic checkpoint
                if stop:
                    break
        write_jsonl(links_path(cfg, source), links.values())
    return dict(stats)


def qc(cfg: Config) -> dict:
    """Build/refresh the image manifest from image_links (offline)."""
    current = set()
    for f in (cfg.path("processed") / "products").glob("*.jsonl"):
        for p in read_jsonl(f):
            for im in p.get("images", []):
                current.add((p["product_id"], im["url"]))
    links = [l for l in all_links(cfg) if (l["product_id"], l["url"]) in current]
    rights = cfg["rights"]["default_status"]
    min_long, min_short = int(cfg["images"]["min_long_side"]), int(cfg["images"]["min_short_side"])
    records: dict[str, dict] = {}
    for l in links:
        if l["download_status"] not in ("downloaded", "cached"):
            continue
        sha = l["sha256"]
        iid = image_id_from_sha(sha)
        rec = records.get(iid)
        if rec is None:
            data = Path(l["raw_path"]).read_bytes()
            flags, status = [], "ok"
            try:
                im = Image.open(io.BytesIO(data))
                im.load()
                fmt = im.format
                w, h = im.size
                ph = str(imagehash.phash(im.convert("RGB")))
                role, conf, method, feats = classify_role(im, l)
            except Exception as e:  # undecodable
                rec = {"image_id": iid, "sha256": sha, "quality_status": "invalid", "quality_flags": [f"decode_error:{e}"]}
                fmt, w, h, ph, role, conf, method, feats = None, None, None, None, "unknown", None, None, {}
                status = "invalid"
            if status == "ok" and (max(w, h) < min_long or min(w, h) < min_short):
                status = "low_resolution"
                flags.append(f"below_long{min_long}_short{min_short}")
            ext = FMT_EXT.get(fmt or "", "bin")
            local = _store(cfg, l["source"], l["raw_path"], sha, ext)
            rendition = None
            if "/_next/image" in l["download_url"]:
                rendition = ("official page rendition served by the site's own image optimizer (/_next/image, q=75); "
                             "pixels re-encoded by the site, not the archival original")
            rec = {
                "image_id": iid, "product_id": l["product_id"], "product_ids": [], "source_url": l["url"], "source_urls": [],
                "local_path": local, "image_role": role, "role_method": method, "role_confidence": conf,
                "role_review_status": "auto_heuristic_unreviewed", "width": w, "height": h, "format": fmt, "bytes": len(data),
                "sha256": sha, "perceptual_hash": ph, "near_duplicate_of": [], "quality_status": status, "quality_flags": flags,
                "download_status": l["download_status"], "download_error": None,
                "source_type": "official_web_rendition" if rendition else "official_web_image", "source_page": None,
                "source_bbox_xyxy": None, "source_ref_id": l.get("image_source_ref_id"), "rendition_note": rendition,
                "rights_status": rights, "_features": feats, "_hints": [],
            }
            records[iid] = rec
        if l["product_id"] not in rec["product_ids"]:
            rec["product_ids"].append(l["product_id"])
        if l["url"] not in rec["source_urls"]:
            rec["source_urls"].append(l["url"])
        rec["_hints"].append({"product_id": l["product_id"], "position": l["position"], "hint": l.get("hint"), "origin": l["origin"]})
    # PDF-derived images (if the pdf stage ran)
    for r in read_jsonl(cfg.path("manifests") / "pdf_images.jsonl"):
        r = records.setdefault(r["image_id"], r)
        if r.get("quality_status") == "ok" and r.get("width") and (max(r["width"], r["height"]) < min_long or min(r["width"], r["height"]) < min_short):
            r["quality_status"] = "low_resolution"
            r.setdefault("quality_flags", []).append(f"below_long{min_long}_short{min_short}")
    # visual role reviews (data/manifests/image_role_reviews.jsonl) override heuristics, keeping the prediction
    reviews = {r["image_id"]: r for r in read_jsonl(cfg.path("manifests") / "image_role_reviews.jsonl")}
    for iid, rec in records.items():
        rec["heuristic_role"] = rec["image_role"]
        rv = reviews.get(iid)
        if rv:
            rec["image_role"] = rv["reviewed_role"]
            rec["role_review_status"] = rv.get("review_status", "assistant_spot_checked")
            rec["role_note"] = rv.get("note")
    # near-duplicates (pHash) among distinct byte-level images
    recs = [r for r in records.values() if r.get("perceptual_hash")]
    thr = int(cfg["images"]["near_duplicate_hamming"])
    hashes = [(r["image_id"], imagehash.hex_to_hash(r["perceptual_hash"])) for r in recs]
    for i, (ia, ha) in enumerate(hashes):
        for ib, hb in hashes[i + 1:]:
            if ha - hb <= thr:
                records[ia]["near_duplicate_of"].append(ib)
                records[ib]["near_duplicate_of"].append(ia)
    for r in records.values():
        if len(r.get("product_ids", [])) > 1:
            r.setdefault("quality_flags", []).append(f"shared_by_{len(r['product_ids'])}_skus")
        if r.get("near_duplicate_of"):
            r.setdefault("quality_flags", []).append("near_duplicate_present")
    # products sharing images with other products -> evidence is not independent per SKU
    rows = sorted(records.values(), key=lambda r: r["image_id"])
    write_jsonl(manifest_path(cfg), rows)
    stat = defaultdict(int)
    for r in rows:
        stat[f"role:{r['image_role']}"] += 1
        stat[f"quality:{r['quality_status']}"] += 1
    stat["images"] = len(rows)
    stat["shared_across_skus"] = sum(1 for r in rows if len(r.get("product_ids", [])) > 1)
    stat["with_near_duplicates"] = sum(1 for r in rows if r.get("near_duplicate_of"))
    return dict(stat)


def run_images(cfg: Config, action: str, sources: list[str], limit: int | None = None) -> dict:
    out = {}
    if action in ("download", "all"):
        out["download"] = download(cfg, sources, limit)
    if action in ("qc", "all"):
        out["qc"] = qc(cfg)
    return out

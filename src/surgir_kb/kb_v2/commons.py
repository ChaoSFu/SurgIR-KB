"""Open-licence reference images from Wikimedia Commons (S13), bounded and robots-compliant.

/w/api.php is disallowed by Commons' robots.txt for crawlers, so only ordinary /wiki/ pages are read:
  1. Category:Surgical_instruments -> subcategories. A subcategory that maps to a KB type (taxonomy rule, no string
     similarity) is a type category; one that names a family (Forceps, Surgical clamps, ...) is opened once more and
     ITS subcategories are mapped. Nothing deeper; nothing outside these categories.
  2. Each mapped type category -> at most `per_type` File: pages.
  3. Each File page -> licence (license-template data), author, description, preview rendition URL. Only recognised
     open licences (CC0, CC BY, CC BY-SA, public domain) are kept; the preview rendition is downloaded and hashed.
The instrument identity is the uploader's category assertion (`identity_basis: commons_category`), the part comes from
title keywords; visible attributes are left for review. Everything stays review_status pending, activated false.
"""
from __future__ import annotations

import re
from urllib.parse import unquote, urljoin

from ..common.core import short_hash, utc_now
from . import extract, registry

BASE = "https://commons.wikimedia.org"
FAMILY_CATEGORIES = {"forceps": None, "surgical clamps": "hemostatic_forceps", "surgical scissors": "scissors", "needle holders": "needle_holders",
                     "surgical retractors": None, "scalpels": "scalpel_handles", "surgical hooks": "hooks", "speculums": "specula",
                     "surgical pinzettes": "thumb_forceps", "pinzettes": "thumb_forceps"}
GENERIC = {"forceps", "surgical forceps", "scissors", "surgical scissors", "curettes", "clamps", "surgical clamps", "retractors",
           "surgical retractors", "scalpels", "probes"}   # broad Commons categories: the mapped type is only a family-level guess


def identity_confidence(category: str, mapping_status: str) -> str:
    """How far the Commons category alone identifies the type (every image stays pending until a reviewer confirms it)."""
    if category.lower() in GENERIC:
        return "generic_category"
    return "exact_name" if mapping_status == "mapped_exact" else "taxonomy_rule"


OPEN = re.compile(r"^(cc0|cc[- ]zero|cc[- ]by(?:[- ]sa)?(?:[- ][\d.]+)?|public domain|pd[- ]?\w*)", re.I)
PART_WORDS = {"tip": "tip", "tips": "tip", "jaw": "jaws", "jaws": "jaws", "blade": "blade", "blades": "blade", "ratchet": "ratchet",
              "handle": "handle", "close-up": "detail", "closeup": "detail", "detail": "detail", "teeth": "tip"}


def _soup(html: bytes):
    from bs4 import BeautifulSoup
    return BeautifulSoup(html, "lxml")


def subcategories(html: bytes) -> list[tuple[str, str]]:
    s = _soup(html)
    return [(a.get_text(" ", strip=True), urljoin(BASE, a["href"])) for a in s.select("#mw-subcategories a[href^='/wiki/Category:']")]


IMAGE_EXT = (".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".webp", ".svg")


def file_links(html: bytes, cap: int) -> list[str]:
    """File pages of still images only (categories also hold audio pronunciations, videos and PDFs)."""
    s = _soup(html)
    out = []
    for a in s.select("#mw-category-media a[href^='/wiki/File:']"):
        u = urljoin(BASE, a["href"])
        if not unquote(u).lower().endswith(IMAGE_EXT):
            continue
        if u not in out:
            out.append(u)
        if len(out) >= cap:
            break
    return out


def file_info(html: bytes, url: str) -> dict:
    s = _soup(html)
    lic = s.select_one(".licensetpl_short")
    lic_url = s.select_one(".licensetpl_link")
    author = s.select_one("#fileinfotpl_aut")
    author_txt = author.find_next("td").get_text(" ", strip=True) if author and author.find_next("td") else None
    desc = s.select_one("td.description")
    full = s.select_one(".fullImageLink img")
    orig = s.select_one(".fullMedia a.internal") or s.select_one(".fullImageLink a")
    title = unquote(url.rsplit("File:", 1)[-1]).replace("_", " ")
    return {"title": title, "licence": lic.get_text(" ", strip=True) if lic else None, "licence_url": lic_url.get_text(" ", strip=True) if lic_url else None,
            "author": (author_txt or "")[:200] or None, "description": (desc.get_text(" ", strip=True)[:400] if desc else None),
            "preview_url": urljoin(BASE, full["src"]) if full and full.get("src") else None,
            "original_url": urljoin(BASE, orig["href"]) if orig and orig.get("href") else None}


def part_of(title: str) -> str:
    words = re.findall(r"[a-z\-]+", title.lower())
    for w in words:
        if w in PART_WORDS:
            return PART_WORDS[w]
    return "whole_instrument_or_unknown"


def harvest(reg: dict, tax: dict, gallery: set, per_type: int = 6, max_types: int = 40, log=print) -> dict:
    from ..common.fetcher import PolicyBlocked
    f = registry.make_fetcher(reg, "S13")
    ti = extract.TypeIndex(tax)
    root = f.fetch(reg["sources"]["S13"]["canonical_url"])
    cats = []                                     # (category name, url, type_id, via)
    fam_pages = []
    for name, url in subcategories(root.content):
        m = ti.map(name, ["surgical instrument"])
        if m["status"] in ("mapped_exact", "mapped_by_taxonomy_rule") and m["type_ids"][0] in gallery:
            cats.append((name, url, m["type_ids"][0], "top_level", m["status"]))
        elif name.lower() in FAMILY_CATEGORIES:
            fam_pages.append((name, url))
    for name, url in fam_pages:
        try:
            r = f.fetch(url)
        except PolicyBlocked as e:
            log(f"blocked {url}: {e}")
            continue
        for sub, su in subcategories(r.content):
            m = ti.map(sub, [name])
            if m["status"] in ("mapped_exact", "mapped_by_taxonomy_rule") and m["type_ids"][0] in gallery and all(c[1] != su for c in cats):
                cats.append((sub, su, m["type_ids"][0], f"via {name}", m["status"]))
    cats = cats[:max_types]
    images, excluded = [], []
    for name, url, tid, via, mst in cats:
        try:
            r = f.fetch(url)
        except PolicyBlocked as e:
            log(f"blocked {url}: {e}")
            continue
        for fu in file_links(r.content, per_type):
            try:
                fp = f.fetch(fu)
            except PolicyBlocked as e:
                excluded.append({"file_page": fu, "reason": f"blocked: {e}"})
                continue
            info = file_info(fp.content, fu)
            if not info["licence"] or not OPEN.match(info["licence"].strip()):
                excluded.append({"file_page": fu, "type_id": tid, "reason": f"licence not recognised as open: {info['licence']}"})
                continue
            rec = {"image_id": None, "source_id": "S13", "source_url": fu, "category": name, "category_url": url, "category_path": via,
                   "instrument_type": tid, "identity_basis": "commons_category",
                   "category_mapping_status": mst, "identity_confidence": identity_confidence(name, mst), **info, "part": part_of(info["title"]),
                   "visible_attributes": [], "review_status": "pending", "activated": False, "harvested_at": utc_now()}
            if info["preview_url"]:
                try:
                    im = f.fetch(info["preview_url"], kind="img")
                    rec.update(image_id=f"cimg:{im.sha256[:20]}", original_image_hash=im.sha256, rendition="file-page preview",
                               local_path=im.raw_path.split("SurgIR-KB/")[-1], bytes=len(im.content))
                except PolicyBlocked as e:
                    rec["download_status"] = f"blocked: {e}"
            images.append(rec)
        log(f"{name} -> {tid}: {sum(1 for i in images if i['instrument_type'] == tid)} open images")
    return {"categories": [{"category": n, "url": u, "type_id": t, "via": v, "mapping_status": ms, "identity_confidence": identity_confidence(n, ms)}
                           for n, u, t, v, ms in cats], "images": images, "excluded": excluded,
            "requests": f.n_requests, "run_id": short_hash(utc_now(), n=10)}

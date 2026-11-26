"""Sklar Corporation catalog adapter.

Verified structure (2026-11-26):
  * sitemap index -> sitemap-products.xml (~25.8k product URLs, /p/<slug>/<sku>),
    sitemap-product-families.xml (/pf/<slug>/<id>), sitemap-catalogs.xml (catalog pages)
  * product page : Nuxt 3 SSR. schema.org JSON-LD Product (name, sku, description, image),
                   `__NUXT_DATA__` (devalue) with the same product object incl. structured
                   `attributes` (instrument_curvature, working_edge_style, surname, ...),
                   `attributes_description` (short spec title) and image list,
                   plus a rendered "Details" table (<strong>label</strong> / <span>value</span>).
  * NOTE: URL slugs are not reliable product names (e.g. 66-6152 slug says "trousseau dilator"
    but the product is a McPherson tying forceps) -> the page name is authoritative.
  * images       : cdn.swell.store (robots.txt answers 200 with no rules -> allowed).
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

from ...common.core import clean_text, product_id, utc_now
from ...parsers.devalue import extract_nuxt_data
from ...parsers.html_utils import json_ld_of_type, sitemap_locs, soup, text_of
from ...schemas.models import RawImageRef, RawProduct, RawSpec, SourceRef, VariantLink
from ..base import BaseAdapter, Candidate

# competitor cross-reference SKUs are Sklar's own claims about other brands; never used as facts
SKIP_NUXT_ATTRS = {"competitor_skus", "search_weight", "searchable_abbreviations", "uom_factor"}


def _placeholder(v) -> bool:
    """Sklar uses placeholder values such as 'TBD', 'TBD4', '999999', '999999zzz-1'."""
    t = clean_text(str(v)).lower()
    return t in ("", "tbd", "none", "null", "n/a") or t.startswith("tbd") or t.startswith("999999")


def _find_product_obj(nuxt, sku: str):
    data = (nuxt or {}).get("data") if isinstance(nuxt, dict) else None
    if not isinstance(data, dict):
        return None
    for k, v in data.items():
        if k.lower().startswith("fetchproduct-") and isinstance(v, dict):
            obj = v.get("data", v)
            if isinstance(obj, dict) and clean_text(str(obj.get("sku", ""))).lower() == sku.lower():
                return obj
    for k, v in data.items():
        if k.lower().startswith("fetchproduct-") and isinstance(v, dict):
            return v.get("data", v)
    return None


class SklarAdapter(BaseAdapter):
    name = "sklar"
    manufacturer = "Sklar"
    version = "1.0"

    def discover_all(self, target_set: dict) -> list[Candidate]:
        idx = self.fetcher.fetch(self.scfg["sitemap_index"], kind="sitemap")
        cands = []
        for sm in sitemap_locs(idx.content):
            if "sitemap-products" not in sm:
                continue
            res = self.fetcher.fetch(sm, kind="sitemap")
            for loc in sitemap_locs(res.content):
                parts = urlparse(loc).path.strip("/").split("/")
                if len(parts) == 3 and parts[0] == "p":
                    cands.append(Candidate(url=loc, name_hint=parts[1].replace("-", " "), sku_hint=parts[2],
                                           discovered_from=sm))
        return cands

    def parse_product(self, html: str, res, candidate: Candidate | None = None) -> RawProduct:
        src = SourceRef(**res.source_ref(self.manufacturer, "html"))
        sid = src.source_ref_id
        warnings: list[str] = []
        lds = json_ld_of_type(html, "Product")
        ld = lds[0] if lds else {}
        sku = clean_text(ld.get("sku")) or (candidate.sku_hint if candidate else "")
        if not sku:
            raise ValueError("no SKU found")
        nuxt = extract_nuxt_data(html)
        pobj = _find_product_obj(nuxt, sku) or {}
        name = clean_text(ld.get("name")) or clean_text(pobj.get("name"))
        if not name:
            raise ValueError("no product name")
        specs = [RawSpec(label="sku", value=sku, origin="jsonld:Product.sku", source_ref_id=sid),
                 RawSpec(label="name", value=name, origin="jsonld:Product.name", source_ref_id=sid)]
        # meta_description = official short specification title (e.g. "McPherson Tying Forceps Straight
        # 4mm Long 0.3mm Tip with Tying Platform"). attributes_description is a search string that also
        # embeds competitor SKUs -> deliberately NOT used.
        if pobj.get("meta_description") and not _placeholder(pobj["meta_description"]):
            specs.append(RawSpec(label="spec_title", value=clean_text(pobj["meta_description"]),
                                 origin="nuxt:product.meta_description", source_ref_id=sid))
        attrs = pobj.get("attributes") or {}
        for k, v in attrs.items():
            if k in SKIP_NUXT_ATTRS or v in (None, "", []) or _placeholder(v):
                continue
            val = ", ".join(clean_text(str(x)) for x in v) if isinstance(v, list) else clean_text(str(v))
            if val:
                specs.append(RawSpec(label=k, value=val, group="nuxt_attributes",
                                     origin=f"nuxt:product.attributes.{k}", source_ref_id=sid))
        # rendered details table
        s = soup(html)
        for i, row in enumerate(s.select("div.card-body div.row")):
            lab, val = row.find("strong"), row.find("span")
            if lab and val and text_of(lab) and text_of(val):
                specs.append(RawSpec(label=text_of(lab), value=text_of(val), group="details_table",
                                     origin=f"html:details.row[{i}]", source_ref_id=sid))
        desc = clean_text(ld.get("description")) or clean_text(pobj.get("description")) or None
        if not desc:
            warnings.append("no long description")
        # images: nuxt images (ordered) then JSON-LD
        img_urls: list[tuple[str, str]] = []
        raw_imgs = pobj.get("images") or []
        if isinstance(raw_imgs, str):
            raw_imgs = [raw_imgs]
        for i, im in enumerate(raw_imgs):
            u = im if isinstance(im, str) else ((im or {}).get("file") or {}).get("url") if isinstance(im, dict) else None
            if u:
                img_urls.append((u, f"nuxt:product.images[{i}]"))
        ldimg = ld.get("image")
        if isinstance(ldimg, dict):
            for o in json_ld_of_type(html, "ImageObject"):
                if o.get("@id") == ldimg.get("@id") and o.get("contentUrl"):
                    img_urls.append((o["contentUrl"], "jsonld:ImageObject.contentUrl"))
        seen, images = set(), []
        for u, origin in img_urls:
            if u in seen:
                continue
            if not u.startswith("https://") or "no-image" in u:   # site placeholder, not product evidence
                warnings.append(f"placeholder image skipped: {u}")
                seen.add(u)
                continue
            seen.add(u)
            images.append(RawImageRef(url=u, download_url=u, position=len(images), origin=origin, source_ref_id=sid))
        variants = []
        for key, rel in (("megaSku", "mega_family"), ("superSku", "super_sku")):
            if pobj.get(key) and not _placeholder(pobj[key]):
                variants.append(VariantLink(relation=rel, sku=clean_text(str(pobj[key])),
                                            label=clean_text(str(pobj.get(key + "Name") or "")) or None, source_ref_id=sid))
        if pobj.get("product_family") and not _placeholder(pobj["product_family"]):
            variants.append(VariantLink(relation="product_family", sku=clean_text(str(pobj["product_family"])), source_ref_id=sid))
        cats = []
        for c in pobj.get("categories") or []:
            if isinstance(c, dict) and c.get("name"):
                cats.append(clean_text(c["name"]))
            elif isinstance(c, str):
                cats.append(clean_text(c))
        if ld.get("category") and ld["category"] != "TBD":
            cats.append(clean_text(ld["category"]))
        if not pobj:
            warnings.append("nuxt product payload not found")
        return RawProduct(
            product_id=product_id(self.manufacturer, sku), manufacturer=self.manufacturer, sku=sku.upper(),
            product_name=name, product_url=res.url, category_path=cats, description=desc, specs=specs,
            variants=variants, images=images, documents=[], source_refs=[src], acquired_at=utc_now(),
            adapter=self.name, adapter_version=self.version, parse_warnings=warnings,
        )

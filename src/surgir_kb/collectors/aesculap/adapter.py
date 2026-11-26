"""Aesculap (B. Braun) online surgical instrument catalog adapter.

Verified structure (2026-11-26):
  * sitemap index -> /en_01/sitemap/OC_ASI/ae_online_client_catalog_en/0.xml (~6.5k product URLs)
  * product URL  : /en-01/p/<SKU>/<slug>          family pages: /en-01/p/PRID<id>/<slug>
  * product page : server-rendered (Next.js). schema.org JSON-LD Product (name, sku, image[]),
                   specification accordion(s) <h3>group</h3> + <dl><dt>label</dt><dd>value</dd>.
  * images       : JSON-LD image[] = ecatalog.bbraun.com/eDoc/<id>; rendered on the page via the
                   site's own /_next/image?url=<eDoc>&w=..&q=75 (see configs/default.yaml image_mode).
"""
from __future__ import annotations

import re
from urllib.parse import quote, urlparse

from ...common.core import clean_text, product_id, utc_now
from ...parsers.html_utils import iter_dl_pairs, json_ld_of_type, sitemap_locs, soup, text_of
from ...schemas.models import DocumentRef, RawImageRef, RawProduct, RawSpec, SourceRef, VariantLink
from ..base import BaseAdapter, Candidate

SKU_RE = re.compile(r"/p/([A-Z]{1,4}\d{2,}[A-Z0-9]*)/", re.I)


class AesculapAdapter(BaseAdapter):
    name = "aesculap"
    manufacturer = "Aesculap"
    version = "1.0"

    def discover_all(self, target_set: dict) -> list[Candidate]:
        idx = self.fetcher.fetch(self.scfg["sitemap_index"], kind="sitemap")
        cands: list[Candidate] = []
        for sm in sitemap_locs(idx.content):
            if self.scfg.get("sitemap_locale_filter") and self.scfg["sitemap_locale_filter"] not in sm:
                continue
            res = self.fetcher.fetch(sm, kind="sitemap")
            for loc in sitemap_locs(res.content):
                m = SKU_RE.search(loc)
                if not m or m.group(1).upper().startswith("PRID"):
                    continue
                slug = urlparse(loc).path.rstrip("/").split("/")[-1]
                cands.append(Candidate(url=loc, name_hint=slug.replace("-", " "), sku_hint=m.group(1).upper(),
                                       discovered_from=sm))
        return cands

    # ------------------------------------------------------------------ parsing
    def image_download_url(self, ecatalog_url: str) -> str:
        if self.scfg.get("image_mode") == "next_image_rendition":
            w = int(self.scfg.get("image_width", 3840))
            return f"https://surgical-instruments.bbraun.com/_next/image?url={quote(ecatalog_url, safe='')}&w={w}&q=75"
        return ecatalog_url

    def parse_product(self, html: str, res, candidate: Candidate | None = None) -> RawProduct:
        src = SourceRef(**res.source_ref(self.manufacturer, "html"))
        sid = src.source_ref_id
        warnings: list[str] = []
        prods = json_ld_of_type(html, "Product")
        if not prods:
            raise ValueError("no schema.org Product JSON-LD on page")
        ld = prods[0]
        sku = clean_text(ld.get("sku"))
        name = clean_text(ld.get("name"))
        if not sku or not name:
            raise ValueError("JSON-LD Product lacks sku/name")
        m = SKU_RE.search(res.final_url or res.url)
        if m and m.group(1).upper() != sku.upper():
            warnings.append(f"url sku {m.group(1)} != page sku {sku}")
        specs = [RawSpec(label="sku", value=sku, origin="jsonld:Product.sku", source_ref_id=sid),
                 RawSpec(label="name", value=name, origin="jsonld:Product.name", source_ref_id=sid)]
        s = soup(html)
        h1 = s.find("h1")
        if h1 and text_of(h1) and text_of(h1) != name:
            specs.append(RawSpec(label="page_title", value=text_of(h1), origin="html:h1", source_ref_id=sid))
        group_names = []
        for dl in s.find_all("dl"):
            acc = dl.find_previous("h3")
            group = text_of(acc) if acc else None
            if group:
                group_names.append(group)
            for dt, dd, i in iter_dl_pairs(dl):
                if dt and dd:
                    specs.append(RawSpec(label=dt, value=dd, group=group, origin=f"html:dl/dt-dd[{i}]", source_ref_id=sid))
        if len(specs) <= 2:
            warnings.append("no specification <dl> found")
        variants = []
        for sp in specs:
            if sp.label in ("Standard Version", "Premium Version") and re.fullmatch(r"[A-Z]{1,4}\d{2,}[A-Z0-9]*", sp.value):
                variants.append(VariantLink(relation=sp.label.lower().replace(" ", "_"), sku=sp.value, source_ref_id=sid))
        imgs = ld.get("image") or []
        if isinstance(imgs, str):
            imgs = [imgs]
        images = []
        for pos, u in enumerate(imgs):
            if f"url={quote(u, safe='')}" not in html.replace("&amp;", "&") and pos == 0:
                warnings.append("JSON-LD image not referenced by page <img> renditions")
            images.append(RawImageRef(url=u, download_url=self.image_download_url(u), position=pos,
                                      origin=f"jsonld:Product.image[{pos}]", source_ref_id=sid))
        docs = []
        for a in s.find_all("a", href=True):
            href = a["href"]
            if href.lower().endswith(".pdf") or "eifu" in href.lower():
                docs.append(DocumentRef(title=text_of(a) or href, url=href, kind="ifu" if "ifu" in href.lower() else "pdf",
                                        source_ref_id=sid))
        cat = []
        for label in ("Product Search Type", "Product category"):
            v = next((x.value for x in specs if x.label == label), None)
            if v and v not in cat:
                cat.append(v)
        return RawProduct(
            product_id=product_id(self.manufacturer, sku), manufacturer=self.manufacturer, sku=sku.upper(),
            product_name=name, product_url=res.url, category_path=list(dict.fromkeys(group_names)) + cat,
            description=clean_text(ld.get("description")) or None, specs=specs, variants=variants, images=images,
            documents=docs, source_refs=[src], acquired_at=utc_now(), adapter=self.name, adapter_version=self.version,
            parse_warnings=warnings,
        )

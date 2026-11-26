"""KLS Martin online shop adapter.

Verified structure (2026-11-26):
  * robots.txt -> HTTP 404 (RFC 9309: no restrictions). Shop pages declare INDEX, FOLLOW.
    The site uses Cloudflare bot management: any challenge stops the run (never bypassed).
  * no sitemap; discovery through category listings /shop/en/products/<category>/<page>/
    whose tiles carry "Art. No." + article name.
  * product page /shop/en/products/product/<art-no>/ (server-rendered TYPO3):
      h1.product-serial-number, h2.product-name, variant dropdowns (.product-select-dropdown)
      linking sibling SKUs, tab panels (#tabpanel-erp / -measurements / -product / -assets)
      with <th>/<td> rows, image gallery (eID=akeneo-asset ... _h_50 / _n_100 files that
      302-redirect to PNG renditions on the same host), brochure PDF links.
"""
from __future__ import annotations

import re

from ...common.core import clean_text, product_id, utc_now
from ...common.fetcher import BotChallenge, PolicyBlocked
from ...parsers.html_utils import soup, text_of
from ...schemas.models import DocumentRef, RawImageRef, RawProduct, RawSpec, SourceRef, VariantLink
from ..base import BaseAdapter, Candidate, log

BASE = "https://www.klsmartin.com"
ART_RE = re.compile(r"\b(\d{2}-\d{3}-\d{2}-\d{2})\b")
IMG_HINT_RE = re.compile(r"_([a-z])_(\d+)\.(?:tif|png|jpg|jpeg)$", re.I)


class KLSMartinAdapter(BaseAdapter):
    name = "kls_martin"
    manufacturer = "KLS Martin"
    version = "1.0"

    def discover_all(self, target_set: dict) -> list[Candidate]:
        cands: dict[str, Candidate] = {}
        max_pages = int(self.scfg.get("max_listing_pages_per_category", 10))
        for cat in self.scfg.get("categories", []):
            page = 1
            while page <= max_pages:
                url = f"{BASE}/shop/en/products/{cat}/{page}/"
                try:
                    res = self.fetcher.fetch(url, kind="listing")
                except BotChallenge:
                    raise
                except PolicyBlocked as e:
                    log.warning("listing blocked %s: %s", url, e)
                    break
                if res.status != 200:
                    break
                s = soup(res.text)
                tiles = s.select("div.catalog-products-list a.catalog-products-list-item")
                for a in tiles:
                    art = a.select_one(".catalog-products-list-item-article-number")
                    nm = a.select_one(".catalog-products-list-item-article-name")
                    m = ART_RE.search(text_of(art))
                    if not m:
                        continue
                    href = a.get("href", "")
                    u = href if href.startswith("http") else BASE + href
                    if u not in cands:
                        cands[u] = Candidate(url=u, name_hint=text_of(nm), sku_hint=m.group(1), discovered_from=url,
                                             extra={"category": cat})
                nxt = s.select_one("a.next")
                if not tiles or not nxt:
                    break
                page += 1
        return list(cands.values())

    def parse_product(self, html: str, res, candidate: Candidate | None = None) -> RawProduct:
        src = SourceRef(**res.source_ref(self.manufacturer, "html"))
        sid = src.source_ref_id
        warnings: list[str] = []
        s = soup(html)
        h1 = s.select_one("h1.product-serial-number")
        h2 = s.select_one("h2.product-name")
        m = ART_RE.search(text_of(h1))
        if not m:
            raise ValueError("Art. No. heading not found")
        sku = m.group(1)
        name = text_of(h2)
        if not name:
            raise ValueError("product name heading not found")
        specs = [RawSpec(label="sku", value=sku, origin="html:h1.product-serial-number", source_ref_id=sid),
                 RawSpec(label="name", value=name, origin="html:h2.product-name", source_ref_id=sid)]
        # variant selectors: current value + sibling SKUs
        variants = []
        for dd in s.select("div.product-select-dropdown"):
            title = text_of(dd.select_one(".product-select-dropdown-title")).rstrip(":")
            cur = text_of(dd.select_one(".product-select-dropdown-button"))
            if title and cur:
                specs.append(RawSpec(label=title, value=cur, group="variant_selector", origin="html:product-select-dropdown",
                                     source_ref_id=sid))
            for a in dd.select("ul.product-select-dropdown-dropdown a[href]"):
                mm = ART_RE.search(a["href"])
                variants.append(VariantLink(relation=f"option:{title}", sku=mm.group(1) if mm else None,
                                            url=BASE + a["href"] if a["href"].startswith("/") else a["href"],
                                            label=text_of(a), source_ref_id=sid))
        # tab panels
        docs = []
        for panel in s.select("div.tab-panel"):
            pid = panel.get("id", "")
            group = pid.replace("tabpanel-", "")
            for i, tr in enumerate(panel.select("tr")):
                th, td = tr.find("th"), tr.find("td")
                if not th or not td:
                    continue
                lab = text_of(th)
                links = td.select("a[href]")
                if group == "assets" and links:
                    for a in links:
                        kind = "brochure_pdf" if a["href"].lower().endswith(".pdf") else "ifu"
                        docs.append(DocumentRef(title=text_of(a), url=a["href"], kind=kind, source_ref_id=sid))
                    continue
                val = text_of(td)
                if lab and val:
                    specs.append(RawSpec(label=lab, value=val, group=group, origin=f"html:#{pid} tr[{i}]", source_ref_id=sid))
        # replacement parts
        for a in s.select("a[href*='/shop/en/products/product/']"):
            t = text_of(a)
            if "Replacement" in t or "replacement" in t:
                mm = ART_RE.search(a["href"])
                if mm and mm.group(1) != sku:
                    variants.append(VariantLink(relation="replacement_part", sku=mm.group(1), url=BASE + a["href"],
                                                label=t, source_ref_id=sid))
        # images: main gallery only (thumbs duplicate it)
        images, seen = [], set()
        for img in s.select("div.product-detail-swiper div.gallery-top img"):
            u = (img.get("src") or "").replace("&amp;", "&")
            if not u or u in seen:
                continue
            seen.add(u)
            hm = IMG_HINT_RE.search(u)
            images.append(RawImageRef(url=u, download_url=u, position=len(images), alt=img.get("alt") or None,
                                      origin="html:product-detail-swiper.gallery-top",
                                      hint=f"_{hm.group(1)}_{hm.group(2)}" if hm else None, source_ref_id=sid))
        if not images:
            warnings.append("no gallery images")
        cats = [text_of(a) for a in s.select(".catalog-application-product-details-navigation-categories a.category-title")]
        if candidate and candidate.extra.get("category"):
            cats.append(f"listing:{candidate.extra['category']}")
        return RawProduct(
            product_id=product_id(self.manufacturer, sku), manufacturer=self.manufacturer, sku=sku, product_name=name,
            product_url=res.url, category_path=cats, description=None, specs=specs, variants=variants, images=images,
            documents=docs, source_refs=[src], acquired_at=utc_now(), adapter=self.name, adapter_version=self.version,
            parse_warnings=warnings,
        )

"""Stage 1 - document parsing of the stored snapshots into traceable segments and image candidates (no network).

Segment: one paragraph / list item / caption / PDF text block, with source_id, a locator (html heading path + element
index, or pdf page + bbox), the heading path, the entity label of the section it belongs to (instrument heading, bold
title paragraph, or PDF "Name:" block) and its verbatim, whitespace-normalised text. Boilerplate (site navigation,
quizzes, references, reviewer credits, related videos) is left out by fixed per-source rules.

Image candidate: an image embedded in the document body (figure / img inside the content container, or a PDF image
block), with its URL or PDF xref, caption, credit and licence link (e.g. creativecommons.org), its position and the
entity candidates it could show. The association basis is recorded; nothing is accepted without review.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from urllib.parse import urljoin

from ..common.core import short_hash

CONTENT_SELECTORS = {        # main content container per HTML source
    "S02": {"id": "betterdocs-single-content"},
    "S03": {"name": "article"},
    "S04": {"name": "article"},
    "S05": {"name": "article"},
}
STOP_HEADINGS = {            # a heading with this text ends the knowledge-bearing part of the page (per source)
    "S03": ["Get more from Geeky Medics", "Picture quiz", "References", "Reviewer", "Editor", "Latest videos", "Suggest an improvement"],
    "S04": ["Get more from Geeky Medics", "Picture quiz", "References", "Reviewer", "Editor", "Latest videos", "Suggest an improvement"],
    "S02": ["References"],
    "S05": [],
}
SKIP_FIRST_SECTION = {"S03": "Get more from Geeky Medics", "S04": "Get more from Geeky Medics"}
CC_LINK = re.compile(r"creativecommons\.org/(licenses|publicdomain)/([a-z\-]+)/?([\d.]+)?", re.I)


def norm(s) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s)).replace("\ufeff", "").replace("\u200b", "")).strip()


def dehyphenate(s: str) -> str:
    """PDF line-break hyphenation 'non- locking' -> 'non-locking' (the hyphen is kept: compounds stay compounds)."""
    return re.sub(r"(\w)- (?=[a-z])", r"\1-", s)


def sentences(text: str) -> list[str]:
    """Plain sentence split that keeps abbreviations such as 'e.g.' / 'a.k.a' inside the sentence."""
    t = re.sub(r"\b(e\.g|i\.e|a\.k\.a|vs|approx|Fig|No)\.", lambda m: m.group(0).replace(".", "․"), text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(‘'\"“])", t)
    return [p.replace("․", ".").strip() for p in parts if p.strip()]


# ------------------------------------------------------------------------------------------------ HTML
def generic_container(soup):
    """Sources without a known layout: <main>, else <article>, else the largest block outside navigation / footer."""
    for name in ("main", "article"):
        el = soup.find(name)
        if el is not None and len(el.get_text(" ", strip=True).split()) > 80:
            return el
    best, words = None, 0
    for el in soup.find_all(["div", "section"]):
        if el.find_parent(["nav", "header", "footer", "aside"]) is not None:
            continue
        w = len(el.get_text(" ", strip=True).split()) - 3 * len(el.find_all("a"))
        if w > words:
            best, words = el, w
    return best


def references(root) -> list[dict]:
    """Numbered reference list after the 'References' heading: credit text, links and licence per item (1-based)."""
    h = next((x for x in root.find_all(["h2", "h3"]) if norm(x.get_text(" ", strip=True)).lower().startswith("references")), None)
    out = []
    if h is None:
        return out
    for sib in h.find_next_siblings():
        if sib.name in ("h2", "h3"):
            break
        for li in (sib.find_all("li") if sib.name in ("ol", "ul") else []):
            links = [a["href"] for a in li.find_all("a", href=True)]
            lic = None
            for u in links:
                m = CC_LINK.search(u)
                if m:
                    lic = {"licence": f"CC {m.group(2).upper()} {m.group(3) or ''}".strip(), "licence_url": u}
            txt = norm(li.get_text(" ", strip=True))
            if lic is None and re.search(r"public domain|\bCC0\b", txt, re.I):
                lic = {"licence": "public domain (as credited)", "licence_url": None}
            out.append({"n": len(out) + 1, "text": txt, "links": links, "licence": lic})
    return out


def parse_html(sid: str, html: bytes, page_url: str) -> tuple[list[dict], list[dict]]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    sel = CONTENT_SELECTORS.get(sid)
    if sel:
        root = soup.find(id=sel["id"]) if "id" in sel else soup.find(sel["name"])
    else:
        root = generic_container(soup)
    if root is None:
        raise ValueError(f"{sid}: content container {sel or 'generic'} not found")
    stops = [s.lower() for s in STOP_HEADINGS.get(sid, ["References"])]
    refs = references(root)
    segs, imgs = [], []
    path: dict[int, str] = {}
    entity = None
    skipping = bool(SKIP_FIRST_SECTION.get(sid))
    min_level = 4 if sid in ("S03", "S04") else (2 if sid in CONTENT_SELECTORS else 1)   # unknown layouts: sections may be <h1>
    n = 0
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "figure", "table"], recursive=True):
        if el.find_parent(["figure"]) is not None and el.name != "figure":
            continue                                    # captions are read with their figure
        if el.name == "li" and el.find_parent("li") is not None:
            continue
        if el.name in ("p", "li") and el.find_parent(["li", "table"]) is not None and el.name == "p":
            continue
        n += 1
        if el.name in ("h1", "h2", "h3", "h4"):
            txt = norm(el.get_text(" ", strip=True))
            if not txt:
                continue                                   # empty / zero-width headings carry no section
            if any(txt.lower().startswith(s) for s in stops):
                if skipping and txt.lower().startswith(SKIP_FIRST_SECTION[sid].lower()):
                    continue                            # leading promotion box: content starts at the next heading
                break
            skipping = False
            lvl = int(el.name[1])
            path = {k: v for k, v in path.items() if k < lvl}
            path[lvl] = txt
            entity = txt if lvl >= min_level else None
            continue
        if skipping:
            continue
        if el.name == "figure":
            im = el.find("img")
            if im is None:
                continue
            src = im.get("data-src") or im.get("data-lazy-src") or im.get("src") or ""
            if src.startswith("data:"):
                src = im.get("data-src") or im.get("data-lazy-src") or ""
            cap = el.find("figcaption")
            cap_txt = norm(cap.get_text(" ", strip=True)) if cap else ""
            lic = None
            for a in (cap.find_all("a", href=True) if cap else []):
                m = CC_LINK.search(a["href"])
                if m:
                    lic = {"licence": f"CC {m.group(2).upper()} {m.group(3) or ''}".strip(), "licence_url": a["href"]}
            ref = None
            m = re.search(r"(\d+)\s*$", cap_txt)
            if m and refs and 1 <= int(m.group(1)) <= len(refs):
                ref = refs[int(m.group(1)) - 1]                  # caption ends with its reference number
                lic = lic or ref["licence"]
            imgs.append({"source_id": sid, "position": n, "url": urljoin(page_url, src) if src else None, "alt": norm(im.get("alt") or ""),
                         "caption": cap_txt, "credit": ref["text"] if ref else None, "credit_links": ref["links"] if ref else [],
                         "credit_licence": lic, "heading_path": [path[k] for k in sorted(path)], "section_entity": entity,
                         "association_basis": "caption" if cap_txt else "section_context", "width": im.get("width"), "height": im.get("height")})
            if cap_txt:
                segs.append(_seg(sid, n, "caption", cap_txt, path, entity, page_url))
            continue
        if el.name == "table":
            for td in el.find_all(["td", "th"]):
                for im in td.find_all("img"):
                    src = im.get("data-src") or im.get("src") or ""
                    label = norm(td.get_text(" ", strip=True))
                    imgs.append({"source_id": sid, "position": n, "url": urljoin(page_url, src) if src else None, "alt": norm(im.get("alt") or ""),
                                 "caption": label, "credit": None, "credit_links": [], "credit_licence": None,
                                 "heading_path": [path[k] for k in sorted(path)], "section_entity": entity,
                                 "association_basis": "table_cell_label" if label else "section_context",
                                 "width": im.get("width"), "height": im.get("height")})
        txt = norm(el.get_text(" ", strip=True))
        if not txt:
            continue
        bold = [norm(b.get_text(" ", strip=True)) for b in el.find_all(["strong", "b"])]
        if sid == "S02" and el.name == "p" and bold and norm(" ".join(bold)) == txt and len(txt) <= 40:
            path = {k: v for k, v in path.items() if k < 3}
            path[3] = txt                                # bold-only paragraph = S02 section title
            entity = txt
            continue
        segs.append(_seg(sid, n, el.name if el.name != "li" else "list_item", txt, path, entity, page_url))
    return segs, imgs


def _seg(sid, n, kind, text, path, entity, url) -> dict:
    hp = [path[k] for k in sorted(path)]
    return {"segment_id": f"seg:{sid}:{n:04d}:{short_hash(text, n=8)}", "source_id": sid, "kind": kind,
            "locator": f"html:{' > '.join(hp)}#element={n}", "heading_path": hp, "section_entity": entity, "text": text, "url": url}


# ------------------------------------------------------------------------------------------------ PDF (S01)
def parse_pdf(sid: str, pdf_path: Path, url: str, image_dir: Path) -> tuple[list[dict], list[dict]]:
    """Category blocks (large bold Arial) set the section; instrument blocks start with a bold 'Name:' span."""
    import pymupdf as fitz
    doc = fitz.open(pdf_path)
    segs, imgs = [], []
    for pno in range(doc.page_count):
        pg = doc[pno]
        d = pg.get_text("dict")
        blocks = [b for b in d["blocks"] if b["type"] == 0]
        for bi, b in enumerate(blocks):
            spans = [s for ln in b["lines"] for s in ln["spans"]]
            text = dehyphenate(norm(" ".join(s["text"] for s in spans)))
            if not text or text.upper() == "COMMON SURGICAL INSTRUMENTS" or text.upper() == "SPECIAL SURGICAL CONSIDERATIONS":
                continue
            big = [s for s in spans if "Bold" in s["font"] and s["size"] >= 13]
            entity, kind, body = None, "pdf_block", text
            if big:                                       # category block: 'SCISSORS Used for cutting ...'
                head = norm(" ".join(s["text"] for s in big))
                entity, kind, body = head.title(), "pdf_category_block", norm(text[len(head):]) if text.startswith(head) else text
            else:
                first_bold = []
                for s in spans:
                    if "Bold" in s["font"]:
                        first_bold.append(s["text"])
                    elif first_bold:
                        break
                name = norm(" ".join(first_bold))
                if name.endswith(":") and len(name) <= 60:
                    entity, kind = name[:-1].strip(), "pdf_instrument_block"
                    body = norm(text[len(name):]) if text.startswith(name) else text
            bbox = [round(x, 1) for x in b["bbox"]]
            segs.append({"segment_id": f"seg:{sid}:p{pno + 1}:b{bi:02d}:{short_hash(text, n=8)}", "source_id": sid, "kind": kind,
                         "locator": f"pdf:page={pno + 1};bbox={bbox}", "page": pno + 1, "bbox": bbox, "heading_path": [entity] if entity else [],
                         "section_entity": entity, "text": body if body else text, "url": url})
        for ii, info in enumerate(pg.get_image_info(xrefs=True)):
            xref = info.get("xref")
            if not xref:
                continue
            try:
                ex = doc.extract_image(xref)
            except Exception:  # noqa: BLE001 - unreadable image stream: recorded as missing
                ex = None
            rec = {"source_id": sid, "page": pno + 1, "bbox": [round(x, 1) for x in info["bbox"]], "xref": xref, "url": url,
                   "caption": "", "alt": "", "credit_licence": None, "position": ii}
            if ex:
                from ..common.core import sha256_bytes
                sha = sha256_bytes(ex["image"])
                fp = image_dir / f"{sha[:24]}.{ex['ext']}"
                fp.parent.mkdir(parents=True, exist_ok=True)
                if not fp.exists():
                    fp.write_bytes(ex["image"])
                rec.update(sha256=sha, local_path=str(fp), width=ex.get("width"), height=ex.get("height"), ext=ex["ext"])
            imgs.append(rec)
    return segs, imgs


def pdf_image_candidates(segs: list[dict], img: dict, k: int = 2) -> list[dict]:
    """Nearest instrument / category blocks on the same page (centre distance), as CANDIDATES only."""
    def centre(b):
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    cx, cy = centre(img["bbox"])
    same = [s for s in segs if s.get("page") == img["page"] and s["section_entity"] and s["kind"] in ("pdf_instrument_block", "pdf_category_block")]
    ranked = sorted(same, key=lambda s: ((centre(s["bbox"])[0] - cx) ** 2 + (centre(s["bbox"])[1] - cy) ** 2) ** 0.5)
    return [{"entity": s["section_entity"], "segment_id": s["segment_id"],
             "distance": round(((centre(s["bbox"])[0] - cx) ** 2 + (centre(s["bbox"])[1] - cy) ** 2) ** 0.5, 1)} for s in ranked[:k]]

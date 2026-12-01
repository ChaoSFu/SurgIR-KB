"""KB v3 web material: the S08 / S09 basic-instrument chapters and the S15 EyeRounds instrument-tray tutorials.

S08 / S09 pages are parsed with the KB v2 HTML parser (generic content container); their segment ids get a per-page
prefix so pages of one source never collide. Veterinary domain is kept on every segment.

S15 pages have a structured item layout, parsed deterministically (structured parse, not free-text extraction):
  figure + figcaption  -> name (bold), "(aka ...)" aliases, "catalog number: <maker> <number>", "Typical Use(s): ..."
  link lists           -> one instrument label per photo link ("... Close Up", "... Comparison", "... Open")
Images are recorded as METADATA ONLY (URL, alt text, caption, type, associated item): EyeRounds' terms do not allow
building a photo gallery from its images or modifying them beyond size and brightness, so nothing is downloaded.
"""
from __future__ import annotations

import re
from urllib.parse import urljoin

from ..common.core import PROJECT_ROOT, sha256_text, short_hash, write_jsonl
from ..kb_v2 import parse
from ..kb_v2.parse import norm
from . import sources

IMG_EXT = re.compile(r"\.(jpe?g|png|gif)$", re.I)
CONTAINERS = {"S08": "#content", "S09": ".entry-content"}
TITLE_PART = {"S08": 1, "S09": 0}            # "Lab 1 . Part 2 - Scissors - VSAC - ..." / "Scissors – Veterinary Surgery Online"          # each course page's own content element (no navigation)
TOC_LINE = re.compile(r"^(chapter \d+:? table of contents|\d+\.\d+\s+[\w &:/,-]{2,50}|(lab \d+ \. )?part \d+ - .{2,40})$", re.I)
TYPES = [(re.compile(r"close[- ]?up|enlarged|up ?close|tip", re.I), "part_closeup"),
         (re.compile(r"compar|common names|left to right", re.I), "multi_instrument_comparison"),
         (re.compile(r"\btray\b|with lid", re.I), "instrument_tray_image"),
         (re.compile(r"\bopen\b", re.I), "full_instrument_photograph_open")]


def image_type(label: str) -> str:
    return next((t for rx, t in TYPES if rx.search(label or "")), "full_instrument_photograph")


def base_name(label: str) -> str:
    """'Bonn Forcep .12 Teeth - Enlarged' -> 'Bonn Forcep .12 Teeth'; 'Moria Curved Tying Forceps 4.75" Close Up' -> without the view."""
    s = re.sub(r"\s*[-–]?\s*\(?(enlarged|close[- ]?up|up ?close|open|comparison)\)?\s*$", "", label or "", flags=re.I)
    return norm(s)


def parse_eyerounds(html: bytes, url: str, sid: str = "S15") -> tuple[list[dict], list[dict]]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    main = soup.select_one("main") or soup.body
    for x in main.select("script, style, nav, footer, header"):
        x.decompose()
    title = norm((soup.title.get_text() if soup.title else "").split(".org:")[-1].split(",")[0].split("-")[0]) or "EyeRounds tray"
    page = short_hash(url, n=6)
    segs, imgs = [], []
    section = []

    def seg(text, hp, entity, kind, n, extra=None):
        segs.append({"segment_id": f"seg:{sid}:{page}:{n:04d}:{short_hash(text, n=8)}", "source_id": sid, "kind": kind, "knowledge_kind": "instrument_text",
                     "locator": f"html:{url}#item={n}", "heading_path": hp, "section_entity": entity, "text": text, "url": url,
                     "content_hash": sha256_text(text)[:16], "source_domain": "human", "specialty": "ophthalmology", **(extra or {})})

    n = 0
    for el in main.find_all(["h1", "h2", "h3", "h4", "figure", "a"]):
        if el.name in ("h1", "h2", "h3", "h4"):
            t = norm(el.get_text(" "))
            if t:
                lvl = int(el.name[1])
                section = [s for s in section if s[0] < lvl] + [(lvl, t)]
            continue
        hp = [title] + [t for _, t in section if t != title]
        if el.name == "figure":
            img = el.find("img")
            cap = el.find("figcaption")
            if not img or not cap:
                continue
            ctext = norm(cap.get_text(" "))
            strong = cap.find("strong")
            name = norm(strong.get_text(" ")) if strong else norm((img.get("alt") or "").strip())
            if not ctext:
                continue
            n += 1
            aka = re.findall(r"\(aka\s+([^)]*)\)", ctext, re.I)
            cat = re.search(r"catalog number:\s*([^\n]+?)(?:\s+Typical Use|$)", ctext, re.I)
            if name.lower().startswith("common names"):
                names = [norm(li.get_text(" ")) for li in cap.find_all("li")]
                seg(ctext, hp, None, "comparison_caption", n, {"compared_items": names})
                itype, item = "multi_instrument_comparison", None
            else:
                seg(ctext, hp + [base_name(name)], base_name(name), "item_caption", n,
                    {"aliases": [norm(a) for a in aka], "catalog_number": norm(cat.group(1)) if cat else None})
                itype, item = image_type(name), base_name(name)
            imgs.append({"image_url": urljoin(url, img.get("src") or ""), "alt": norm(img.get("alt") or ""), "caption": ctext[:300], "item_label": item,
                         "image_type": itype, "segment_n": n})
        elif el.name == "a" and IMG_EXT.search(el.get("href") or ""):
            label = norm(el.get_text(" "))
            if not label:
                continue
            n += 1
            item = base_name(label)
            seg(label, hp + [item], item, "item_link", n)
            imgs.append({"image_url": urljoin(url, el["href"]), "alt": label, "caption": label, "item_label": item, "image_type": image_type(label),
                         "segment_n": n})
    seen, kept = set(), []
    for x in segs:                          # the enlarged view repeats the caption word for word: one segment is enough
        key = re.sub(r"\s*(?:[-–]\s*|\()(?:enlarged|close[- ]?up)\b\)?", "", x["text"], flags=re.I)
        if key not in seen:
            seen.add(key)
            kept.append(x)
    segs = kept
    for i in imgs:
        i.update(image_id=f"wimg:{short_hash(i['image_url'], n=20)}", source_id=sid, page_url=url, source_locator=f"html:{url}#item={i.pop('segment_n')}",
                 associated_part="working_end" if i["image_type"] == "part_closeup" else "instrument", visible_attributes=[], viewpoint="unknown",
                 original_image_hash=None, stored=False, license="EyeRounds terms: no gallery use, no modification beyond size/brightness (metadata only)",
                 review_status="pending", activated=False)
    return segs, imgs


def parse_all(reg: dict, log=print) -> dict:
    """S08 / S09 chapters (KB v2 parser) and S15 trays (structured parse) from the newest audit snapshots."""
    audit = sources.latest_audit(reg)
    segs, imgs, stats = [], [], {}
    for sid in ("S08", "S09", "S15"):
        s = reg["sources"][sid]
        n_seg = 0
        for url in sources.web_urls(s):
            r = audit.get((sid, url))
            if not r or r.get("access_status") != "ok":
                continue
            html = (PROJECT_ROOT / r["raw_path"]).read_bytes()
            if sid == "S15":
                if url.rstrip("/").endswith("instruments/index.htm"):
                    continue                                     # the tray index lists topics only
                sg, im = parse_eyerounds(html, r.get("final_url") or url)
            else:
                if url == s["canonical_url"]:
                    continue                                     # index / landing page: already in KB v2 phase 2
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(html, "lxml")
                parts = [norm(x) for x in re.split(r"\s+[-–|]\s+", soup.title.get_text() if soup.title else "") if norm(x)]
                k = TITLE_PART[sid] if parts and parts[0].lower().startswith("lab ") else 0              # "Glossary - VSAC - ..." -> Glossary
                topic = parts[k] if len(parts) > k else url.rstrip("/").rsplit("/", 1)[-1]
                el = soup.select_one(CONTAINERS[sid])
                sg, _ = parse.parse_html(sid, str(el).encode() if el else html, r.get("final_url") or url)
                sg = [x for x in sg if not TOC_LINE.match(x["text"])]          # the chapter's own table of contents
                page = short_hash(url, n=6)
                for x in sg:
                    x["segment_id"] = x["segment_id"].replace(f"seg:{sid}:", f"seg:{sid}:{page}:", 1)
                    x["heading_path"] = [topic] + [h for h in x["heading_path"] if h != topic]     # chunks never mix pages
                    x["section_entity"] = x.get("section_entity") or topic
                    x.update(knowledge_kind="instrument_text", source_domain=s.get("domain"), content_hash=sha256_text(x["text"])[:16])
                im = []
            segs += sg
            imgs += im
            n_seg += len(sg)
        stats[sid] = {"segments": n_seg, "images_metadata_only": sum(1 for i in imgs if i["source_id"] == sid)}
    out = sources.storage(reg["v3"], "derived") / "web"
    write_jsonl(out / "segments.jsonl", segs)
    write_jsonl(out / "images.jsonl", imgs)
    log(f"web: {stats}")
    return stats

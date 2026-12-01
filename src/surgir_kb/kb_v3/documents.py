"""Local PDF documents (T01-T10): registration, section selection, page-aware segments, captions, images, catalog rows.

register(): one document at a time, only after the permission gate allows local extraction (licence or a confirmed
manifest entry). The original file is opened read-only (never moved or modified). Outputs, all git-ignored:
  data/kb_v2/local_textbooks.jsonl            registration row (path, SHA-256, pages, permissions) - same file as
                                              kb_v2.local_books.register, so existing loaders see the document
  data/kb_v2/derived_local/<T>/segments.jsonl selected text only, page-aware (physical + printed page), with
                                              section, knowledge kind, content hash and permission status
  data/kb_v3/derived/<T>/sections.jsonl       every candidate section: selected / rejected with the reason
  data/kb_v3/derived/<T>/images.jsonl         raster images of the selected pages with caption / label association
  data/kb_v3/derived/<T>/products.jsonl       catalogs: SKU rows with specs and variant labels (structured parse)
  data/kb_v3/images/<T>/<sha>.<ext>           image files, only when image_reuse is local_only / per_figure, stored as placed
                                              on the page (soft mask applied over white, rotated / mirrored placements
                                              re-oriented, both as PNG); single-colour layers (drop shadows, frames)
                                              and small icons are skipped

Section selection (configs/kb_v3/sources_v3.yaml `selection`):
  toc       table-of-contents entries whose title matches `include` are selected; entries matching `candidates` are
            selected only if their text passes a structural check (enough instrument nouns and part / shape terms per
            100 words), otherwise recorded as rejected with the numbers. A large book is never sent whole.
  headings  numbered headings (e.g. "4.3 Scissors") split the document; `include` / `separate` patterns select.
  pages     page ranges with a reason for each range (from the document's own contents page).
`separate` sections (instrument sets, inspection) are kept as their own knowledge kind and never mixed with
morphology chunks.

Association (conservative, geometric, as in the KB v1 catalog parser): a caption is the "Fig." block (or, for caption
layouts without "Fig.", the name block) directly above / below the image with horizontal overlap; when both sides are
plausible and the page layout does not decide it, the image is marked ambiguous. Catalog images are tied to the SKUs of
their panel (group level) unless exactly one SKU label sits directly next to the image.
"""
from __future__ import annotations

import io
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from ..common.core import PROJECT_ROOT, read_jsonl, sha256_bytes, sha256_text, short_hash, utc_now, write_jsonl
from ..kb_v2 import local_books, permissions
from ..kb_v2.parse import dehyphenate, norm
from . import sources

STRUCT = re.compile(r"\b(handles?|jaws?|blades?|beaks?|tips?|serrat\w*|ratchet\w*|hinge\w*|joints?|box[- ]?lock|shank|shafts?|teeth|tooth|toothed|"
                    r"curved|straight|angled|fenestrat\w*|insulat\w*|rotat\w*|lock\w*|rings?|spring|tines?|prongs?|concave|convex|bevel\w*|"
                    r"nibs?|finger|thumb|tapered|pointed|blunt|broad|narrow|heavy|delicate|slender|hollow|cannulated)\b", re.I)
INSTR = re.compile(r"\b(forceps|scissors?|elevators?|retractors?|needle[- ]?holders?|holders?|graspers?|trocars?|clamps?|dissectors?|"
                   r"curettes?|chisels?|osteotomes?|rongeurs?|hooks?|scalpels?|knife|knives|specul(?:um|a)|drivers?|cannulas?|probes?|"
                   r"luxators?|mallets?|punch(?:es)?|spatulas?|instruments?)\b", re.I)
STRUCT_MIN = {"per_100_words": 2.0, "instrument_nouns": 3, "words": 120}
THIRD_PARTY = re.compile(r"(reprinted|reproduced|with (?:kind )?permission|courtesy of|adapted from|source:|from \w+ et al)", re.I)
MIN_IMG_PX = 40
MIN_DRAWN_PT = 40       # an image drawn smaller than this on both sides of the page is an icon, not an instrument figure
# caption layouts without "Fig." (an instrument name in capitals, then its description): "MAYO SCISSORS Semi blunt tip ..."
NAME_CAPTION = re.compile(r"^(?:Mc|Mac|St\.\s?)?[A-Z][A-Z.'’()\-]+(?:\s[A-Z.'’()\-]{2,})*\s+[A-Z][a-z]")


# ------------------------------------------------------------------------------------------------ page blocks
def _clean(s: str) -> str:
    """norm + line-break hyphenation. A soft hyphen (U+00AD; T08, T06) marks a word broken at a line end: it goes
    together with the break ("sub\u00ad sequently" -> "subsequently"), so names and quotes stay whole."""
    return dehyphenate(re.sub("\u00ad\\s*", "", norm(s)))


def page_blocks(page, strip: list[re.Pattern] | None = None) -> list[dict]:
    """Text blocks with bbox, font size, bold first line, column; running heads / footers dropped."""
    h, w = page.rect.height, page.rect.width
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        lines = []
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            t = norm("".join(s["text"] for s in ln["spans"]))          # whitespace-only spans kept: they separate words
            if strip and any(rx.search(t) for rx in strip):
                continue
            lines.append({"text": t, "size": max(s["size"] for s in spans), "bold": all("Bold" in s["font"] or s["flags"] & 16 for s in spans),
                          "bbox": ln["bbox"]})
        if not lines:
            continue
        runs, cur = [], []                                 # a bold short line inside a long block starts its own run (heading)
        for i, ln in enumerate(lines):
            starts_head = ln["bold"] and len(ln["text"]) <= 90 and (i == 0 or not lines[i - 1]["bold"])
            ends_head = not ln["bold"] and i > 0 and lines[i - 1]["bold"] and all(x["bold"] for x in cur)
            if cur and (starts_head or ends_head):
                runs.append(cur)
                cur = []
            cur.append(ln)
        runs.append(cur)
        for run in runs:
            text = _clean(" ".join(x["text"] for x in run))
            if not text:
                continue
            x0, y0 = min(x["bbox"][0] for x in run), min(x["bbox"][1] for x in run)
            x1, y1 = max(x["bbox"][2] for x in run), max(x["bbox"][3] for x in run)
            if (len(text) < 60 and (y1 < h * 0.06 or y0 > h * 0.95)) or re.fullmatch(r"(page\s*[|:]?\s*)?\d{1,4}", text, re.I):   # head / page no.
                continue
            out.append({"text": text, "lines": run, "bbox": [round(v, 1) for v in (x0, y0, x1, y1)], "size": max(x["size"] for x in run),
                        "col": 0 if b["bbox"][0] < w * 0.45 else 1, "page": page.number})
    two_cols = sum(b["col"] for b in out) >= 2 and sum(1 - b["col"] for b in out) >= 2
    for b in out:
        b["key"] = (page.number, b["col"] if two_cols else 0, b["bbox"][1])
    return sorted(out, key=lambda b: b["key"])


def printed_page(page, rule: dict | None) -> str | None:
    if not rule:
        return None
    if rule.get("page_label"):
        return page.get_label() or None
    m = re.search(rule["pattern"], page.get_text()[:400], re.M)
    return m.group(1) if m else None


def structural_check(text: str) -> dict:
    words = len(text.split())
    s, i = len(STRUCT.findall(text)), len(INSTR.findall(text))
    dens = round(100 * s / max(1, words), 2)
    ok = words >= STRUCT_MIN["words"] and dens >= STRUCT_MIN["per_100_words"] and i >= STRUCT_MIN["instrument_nouns"]
    return {"words": words, "structural_terms": s, "per_100_words": dens, "instrument_nouns": i, "passes": ok}


def _ranges(spec: dict | None) -> list[tuple[int, int, str]]:
    out = []
    for k, why in (spec or {}).items():
        a, _, b = str(k).partition("-")
        out.append((int(a), int(b or a), why))
    return out


def _ntitle(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()          # \s covers tabs, NBSP and other Unicode spaces


# ------------------------------------------------------------------------------------------------ sections
def toc_sections(doc, sel: dict) -> list[dict]:
    toc = doc.get_toc()
    inc = [re.compile(re.escape(_ntitle(p)), re.I) for p in sel.get("include") or []]
    cand = [re.compile(re.escape(_ntitle(p)), re.I) for p in sel.get("candidates") or []]
    out = []
    for i, (lvl, title, page) in enumerate(toc):
        nt = _ntitle(title)                                # TOC titles carry non-breaking spaces
        basis = "toc_include" if any(rx.search(nt) for rx in inc) else ("toc_candidate" if any(rx.search(nt) for rx in cand) else None)
        if not basis:
            continue
        nxt = next(((p, t) for l2, t, p in toc[i + 1:] if l2 <= lvl), (doc.page_count, None))
        out.append({"title": norm(title), "level": lvl, "start_page": page, "end_page": max(page, nxt[0]), "next_title": nxt[1], "basis": basis})
    # drop entries nested inside another selected entry (their text is already in the parent)
    keep = []
    for s in out:
        if any(o is not s and o["level"] < s["level"] and o["start_page"] <= s["start_page"] <= o["end_page"] and o["basis"] == "toc_include" for o in out):
            continue
        keep.append(s)
    return keep


def _cut(blocks: list[dict], title: str, next_title: str | None) -> list[dict]:
    """Blocks from the heading of `title` up to (not including) the heading of `next_title`."""
    t, n = _ntitle(title), _ntitle(next_title) if next_title else None
    start = next((i for i, b in enumerate(blocks) if _ntitle(b["text"]).startswith(t[:60])), 0)
    end = next((i for i, b in enumerate(blocks) if i > start and n and _ntitle(b["text"]).startswith(n[:60])), len(blocks))
    return blocks[start:end]


def select_sections(doc, sel: dict, strip) -> list[dict]:
    """Every candidate section with its blocks; status selected / rejected / excluded and the reason."""
    mode = sel.get("mode", "pages")
    secs = []
    if mode == "toc":
        for s in toc_sections(doc, sel):
            blocks = [b for p in range(s["start_page"] - 1, min(s["end_page"], doc.page_count)) for b in page_blocks(doc[p], strip)]
            blocks = _cut(blocks, s["title"], s["next_title"])
            chk = structural_check(" ".join(b["text"] for b in blocks))
            if s["basis"] == "toc_include":
                st, why = "selected", "named in the selection (configs/kb_v3/sources_v3.yaml)"
            elif chk["passes"]:
                st, why = "selected", "candidate title; passes the structural check"
            else:
                st, why = "rejected", "candidate title; fails the structural check (instrument list or procedure text without structural description)"
            secs.append(dict(s, kind="instrument_text", status=st, reason=why, check=chk, blocks=blocks if st == "selected" else []))
    elif mode == "headings":
        rx = re.compile(sel["heading"])
        inc = [re.compile(p) for p in sel.get("include") or []]
        sep = {k: [re.compile(p) for p in v] for k, v in (sel.get("separate") or {}).items()}
        cur = None
        for p in range(doc.page_count):
            for b in page_blocks(doc[p], strip):
                first = b["lines"][0]
                head = norm(" ".join(x["text"] for x in b["lines"][:2])) if first["bold"] else ""
                if head and rx.match(head):
                    cur = {"title": head[:120], "start_page": p + 1, "end_page": p + 1, "basis": "heading", "blocks": []}
                    kind = next((k for k, rxs in sep.items() if any(r.match(head) for r in rxs)), None)
                    selected = kind or any(r.match(head) for r in inc)
                    cur.update(kind=kind or "instrument_text", status="selected" if selected else "excluded",
                               reason=("separate knowledge kind: " + kind) if kind else ("named in the selection" if selected else "not an instrument section"))
                    secs.append(cur)
                if cur:
                    cur["blocks"].append(b)
                    cur["end_page"] = p + 1
        for s in secs:
            s["check"] = structural_check(" ".join(b["text"] for b in s["blocks"]))
            if s["status"] != "selected":
                s["blocks"] = []
    else:
        sep = {k: _ranges(v) for k, v in (sel.get("separate") or {}).items()}
        for a, b_, why in _ranges(sel.get("include")):
            blocks = [b for p in range(a - 1, min(b_, doc.page_count)) for b in page_blocks(doc[p], strip)]
            secs.append({"title": f"pages {a}-{b_}", "start_page": a, "end_page": b_, "basis": "page_range", "kind": "instrument_text", "status": "selected",
                         "reason": why, "check": structural_check(" ".join(b["text"] for b in blocks)), "blocks": blocks})
        for kind, rngs in sep.items():
            for a, b_, why in rngs:
                blocks = [b for p in range(a - 1, min(b_, doc.page_count)) for b in page_blocks(doc[p], strip)]
                secs.append({"title": f"pages {a}-{b_}", "start_page": a, "end_page": b_, "basis": "page_range", "kind": kind, "status": "selected",
                             "reason": f"separate knowledge kind: {why}", "check": structural_check(" ".join(b["text"] for b in blocks)), "blocks": blocks})
        for a, b_, why in _ranges(sel.get("exclude")):
            secs.append({"title": f"pages {a}-{b_}", "start_page": a, "end_page": b_, "basis": "page_range", "kind": None, "status": "excluded",
                         "reason": why, "check": None, "blocks": []})
    for s in secs:
        s["section_id"] = f"sec:{short_hash(s['title'] + str(s['start_page']), n=10)}"
    return secs


# ------------------------------------------------------------------------------------------------ segments
LIST_START = re.compile(r"^(?:\(?(?:[ivxlc]{1,6}|\d{1,2}|[a-z])[.)]|[•●▪◦■□➢►*·–-])\s", re.I)
PARA_MAX = 1500             # characters of one merged paragraph segment
# generic sub-headings under an instrument heading ("BABCOCK FORCEP" > "Uses:"): they never replace the instrument
GENERIC_SUB = re.compile(r"^(uses?|parts?|description|features?|indications?|advantages?|disadvantages?|types?|varieties|"
                         r"sterili[sz]ation|care|handling|precautions?|note|remarks?)\s*:?$", re.I)


def _continues(a: dict, b: dict, sku: re.Pattern | None) -> bool:
    """Block b continues the paragraph that ends with block a. Some PDFs store every printed line as its own text
    block (T01: one block per line, line gap ~0.55 x line height, paragraph gap ~1.2 x); without this the evidence
    of a fact would be one line, cut mid-sentence. Same page, column and font size; the gap below a's last line at
    most 0.8 x its height; horizontal overlap; b is no list item ("I.", "a)", "2.", bullet); no catalog SKU line.
    Two single-line blocks join; a multi-line block (already a paragraph) is joined only by a run-on sentence, which
    may also continue into the next column of the same page or over a page break (a ends mid-sentence as the last
    block of its page in the section, b starts lower-case as the first one of the next page; T03 "... Smooth" |
    "forceps are used to hold viscera ..."). Catalog description rows are never joined."""
    if abs(a["size"] - b["size"]) > 0.6:
        return False
    if LIST_START.match(b["text"]) or (sku and (sku.search(a["text"]) or sku.search(b["text"]))):
        return False
    open_end = not re.search(r"[.!?:;]$", a["text"])
    if b["page"] != a["page"]:
        return b["page"] == a["page"] + 1 and open_end and b["text"][:1].islower() and sku is None
    if b["col"] != a["col"]:                                    # a sentence running on into the next column
        return open_end and b["text"][:1].islower() and sku is None
    last = a["lines"][-1]["bbox"]
    gap = b["bbox"][1] - last[3]
    if not -2 <= gap <= 0.8 * (last[3] - last[1]) or b["bbox"][0] >= a["bbox"][2] or b["bbox"][2] <= a["bbox"][0]:
        return False
    run_on = open_end and (b["text"][:1].islower() or a["text"].endswith((",", "-", "–", "(", "/")))
    if sku is not None:                                         # catalogs: rows stay rows; only broken sentences join
        return run_on
    return (len(a["lines"]) == 1 and len(b["lines"]) == 1) or run_on


def _join(a: dict, b: dict) -> dict:
    """One paragraph from a and b. `parts` keeps (page, bbox) per page; page / bbox / col are those of the last part,
    so the next line on that page is checked against the right geometry."""
    parts = a.get("parts") or [(a["page"], a["bbox"])]
    text = _clean(a["text"] + " " + b["text"])
    if b["page"] != a["page"]:
        return dict(a, text=text, lines=a["lines"] + b["lines"], page=b["page"], bbox=b["bbox"], col=b["col"],
                    parts=parts + [(b["page"], b["bbox"])])
    bbox = [min(a["bbox"][0], b["bbox"][0]), min(a["bbox"][1], b["bbox"][1]), max(a["bbox"][2], b["bbox"][2]), max(a["bbox"][3], b["bbox"][3])]
    return dict(a, text=text, lines=a["lines"] + b["lines"], bbox=bbox, parts=parts[:-1] + [(a["page"], bbox)])


def segments_for(tid: str, doc, secs: list[dict], sel: dict, permission: str, sku: re.Pattern | None = None) -> list[dict]:
    body = statistics.median([b["size"] for s in secs for b in s["blocks"]] or [10])
    pp = sel.get("printed_page")
    out = []
    for s in secs:
        if s["status"] != "selected":
            continue
        main, sub, para, paras = None, None, None, []           # paragraphs: (merged block, (heading, sub-heading), kind)
        for b in s["blocks"]:
            first = b["lines"][0]
            text = b["text"]
            is_head = len(text) <= 90 and (first["bold"] or b["size"] >= body + 1.5) and not text.lower().startswith("fig")
            if is_head:
                if para:
                    paras.append(para)
                    para = None
                if GENERIC_SUB.match(text) and main:
                    sub = text
                else:
                    main, sub = text, None
                continue
            if (first["bold"] or first["size"] >= body + 0.4) and len(first["text"]) <= 80 and re.match(r"^\d+(\.\d+)+\s", first["text"]):
                if para:
                    paras.append(para)
                    para = None
                main, sub = first["text"], None                    # "11.3.1.1 Needle Holder ..." heading merged into the paragraph
            kind = "caption" if re.match(r"^(fig(ure)?\.?|plate)\s*[\d-]", text, re.I) else "pdf_block"
            if para and kind == "pdf_block" and para[2] == "pdf_block" and para[1] == (main, sub) \
                    and len(para[0]["text"]) + len(text) < PARA_MAX and _continues(para[0], b, sku):
                para = (_join(para[0], b), (main, sub), kind)
                continue
            if para:
                paras.append(para)
            para = (b, (main, sub), kind)
        if para:
            paras.append(para)
        for b, (pmain, psub), kind in paras:
            text = b["text"]
            parts = [(p, [round(v, 1) for v in bb]) for p, bb in (b.get("parts") or [(b["page"], b["bbox"])])]
            pno, bbox = parts[0]                                        # a paragraph over a page break: located by its first part
            hp = [s["title"]] + ([pmain] if pmain and pmain != s["title"] else []) + ([psub] if psub else [])
            rec = {"segment_id": f"seg:{tid}:p{pno + 1}:{short_hash(text, n=10)}", "source_id": tid, "document_id": tid, "kind": kind,
                   "knowledge_kind": s["kind"], "locator": f"pdf:page={pno + 1};bbox={bbox}", "page": pno + 1,
                   "printed_page": printed_page(doc[pno], pp), "heading_path": hp, "section_entity": pmain or s["title"], "section_title": s["title"],
                   "section_id": s["section_id"], "text": text, "content_hash": sha256_text(text)[:16], "permission_status": permission,
                   "bbox": bbox, "n_lines": len(b["lines"]), "url": None}
            if len(parts) > 1:
                rec["locator"] += "".join(f";continued_page={p + 1};continued_bbox={bb}" for p, bb in parts[1:])
                rec["continued_on"] = [{"page": p + 1, "bbox": bb} for p, bb in parts[1:]]
            out.append(rec)
    seen, uniq = set(), []
    for x in out:                                                   # the same block reached by two overlapping sections
        if x["segment_id"] not in seen:
            seen.add(x["segment_id"])
            uniq.append(x)
    return uniq


# ------------------------------------------------------------------------------------------------ images
def _overlap_x(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) / max(1.0, min(a[2] - a[0], b[2] - b[0]))


def _inside(a, b, tol=2) -> bool:
    return a[0] >= b[0] - tol and a[1] >= b[1] - tol and a[2] <= b[2] + tol and a[3] <= b[3] + tol


def _image_kind(data: bytes, ext: str) -> str:
    if ext in ("jpg", "jpeg", "jpx"):
        return "photograph"
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.thumbnail((200, 200))
        return "illustration" if im.getcolors(maxcolors=256) is not None else "photograph"
    except Exception:
        return "unknown"


BLANK_RANGE = 8        # every colour channel within this range over the whole raster -> a single-colour raster
SHARP_MASK_STEP = 48   # a soft mask with a step this large between neighbouring pixels draws a shape; smaller = a blur


def _raster(doc, xref: int):
    """Embedded raster as decoded, without its soft mask: uint8 array H x W x n (n = 1 grey or 3 RGB)."""
    import numpy as np
    import pymupdf
    pix = pymupdf.Pixmap(doc, xref)
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.n not in (1, 3):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
    return a[:, :pix.width * pix.n].reshape(pix.height, pix.width, pix.n)


def _smask_xref(doc, xref: int) -> int | None:
    kind, val = doc.xref_get_key(xref, "SMask")
    return int(val.split()[0]) if kind == "xref" else None


def is_blank(doc, xref: int) -> bool:
    """A single-colour raster whose soft mask (if any) is only a blur: a drop-shadow, frame or mask layer (e.g. the
    all-black RGB image under each photo in T01). It carries no instrument and is never kept as an image candidate.
    A single-colour raster with a sharp soft mask (line art drawn in its mask) is kept."""
    import numpy as np
    try:
        base = _raster(doc, xref)
        if int((base.max(axis=(0, 1)).astype(int) - base.min(axis=(0, 1))).max()) > BLANK_RANGE:
            return False
        smx = _smask_xref(doc, xref)
        if smx is None:
            return True
        m = _raster(doc, smx)[..., 0].astype(np.int16)
    except Exception:
        return False
    step = max(int(np.abs(np.diff(m, axis=0)).max(initial=0)), int(np.abs(np.diff(m, axis=1)).max(initial=0)))
    return step <= SHARP_MASK_STEP


def _skip_reason(page, info: dict) -> str | None:
    if not info["xref"] or min(info["width"], info["height"]) < MIN_IMG_PX:
        return "too_few_pixels"
    bb = info["bbox"]
    if max(bb[2] - bb[0], bb[3] - bb[1]) < MIN_DRAWN_PT:
        return "small_icon"                                   # badges / logos ("Check for updates", flags)
    if is_blank(page.parent, info["xref"]):
        return "single_colour_layer"
    return None


def visible_images(page) -> list[dict]:
    """Raster placements on a page that can show an instrument: enough pixels, drawn large enough, not a
    single-colour layer."""
    return [i for i in page.get_image_info(xrefs=True) if _skip_reason(page, i) is None]


def skipped_images(page) -> Counter:
    return Counter(r for i in page.get_image_info(xrefs=True) if (r := _skip_reason(page, i)) not in (None, "too_few_pixels"))


# placement on the page, from the image transform (unit square -> page, y down): where the raster's x / y axes point
PLACEMENTS = {"upright": None, "rotated_180": "ROTATE_180", "mirrored_horizontal": "FLIP_LEFT_RIGHT", "mirrored_vertical": "FLIP_TOP_BOTTOM",
              "rotated_90_cw": "ROTATE_270", "rotated_90_ccw": "ROTATE_90", "transposed": "TRANSPOSE", "transversed": "TRANSVERSE"}


def placement(info: dict) -> str:
    a, b, c, d = info["transform"][:4]
    eps = 1e-6 * max(abs(a), abs(b), abs(c), abs(d), 1.0)
    if abs(b) <= eps and abs(c) <= eps:
        return {(True, True): "upright", (False, False): "rotated_180", (False, True): "mirrored_horizontal",
                (True, False): "mirrored_vertical"}[(a > 0, d > 0)]
    if abs(a) <= eps and abs(d) <= eps:
        return {(True, False): "rotated_90_cw", (False, True): "rotated_90_ccw", (True, True): "transposed",
                (False, False): "transversed"}[(b > 0, c > 0)]
    return "skewed"


def _on_white(doc, base, smx: int):
    """Apply the soft mask and composite over white, as the page shows it. With /Matte (colour pre-blended with the
    matte colour m), out = c + (1 - alpha) * (255 - m); otherwise out = alpha * c + (1 - alpha) * 255."""
    import numpy as np
    from PIL import Image
    m = _raster(doc, smx)[..., 0]
    if m.shape != base.shape[:2]:
        m = np.asarray(Image.fromarray(m).resize((base.shape[1], base.shape[0]), Image.BILINEAR))
    a = m.astype(np.float32)[..., None] / 255.0
    c = base.astype(np.float32)
    kind, val = doc.xref_get_key(smx, "Matte")
    matte = [float(x) for x in val.strip("[]").split()] if kind == "array" else None
    if matte and len(matte) == base.shape[2]:
        out = c + (1 - a) * (255 - np.array(matte, dtype=np.float32) * 255)
    else:
        matte = None
        out = a * c + (1 - a) * 255
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), "applied_over_white" + (" (matte)" if matte else "")


def store_image(doc, info: dict, ex: dict, h: str, img_dir: Path) -> dict:
    """Write the image as it appears on the page: soft mask applied over white, rotation / mirroring of the placement
    applied (such images are saved losslessly as PNG; others keep their embedded bytes). original_image_hash stays the
    hash of the raw embedded bytes."""
    from PIL import Image
    pl = placement(info)
    op = PLACEMENTS.get(pl)
    smx = _smask_xref(doc, info["xref"])
    img_dir.mkdir(parents=True, exist_ok=True)
    mask = None
    if op is None and smx is None:
        out, f = ex["image"], img_dir / f"{h[:20]}.{ex['ext']}"
    else:
        arr = _raster(doc, info["xref"])
        if smx is not None:
            arr, mask = _on_white(doc, arr, smx)
        im = Image.fromarray(arr[..., 0] if arr.shape[2] == 1 else arr)
        if op:
            im = im.transpose(getattr(Image.Transpose, op))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        tag = "_".join(x for x in (pl if op else None, "on_white" if smx is not None else None) if x)
        out, f = buf.getvalue(), img_dir / f"{h[:20]}_{tag}.png"
    f.write_bytes(out)
    return {"stored": True, "local_path": str(f.relative_to(PROJECT_ROOT)) if f.is_relative_to(PROJECT_ROOT) else str(f), "placement_on_page": pl,
            "stored_orientation": "as_placed_on_page" if op or pl == "upright" else "raw (placement not axis-aligned)",
            "soft_mask": mask, "stored_file_hash": sha256_bytes(out)}


CAPTION_TYPES = [(re.compile(r"close[- ]?up|enlarged|magnif|detail|tip of|tips of", re.I), "part_closeup"),
                 (re.compile(r"compar|various|different|types of|kinds of|set of|left to right", re.I), "multi_instrument_comparison"),
                 (re.compile(r"\btray\b|instrument set|\bkit\b", re.I), "instrument_tray_image"),
                 (re.compile(r"diagram|parts of|schematic|anatomy of", re.I), "technical_diagram")]


def page_images(doc, pno: int, tid: str, blocks: list[dict], caption_rx: re.Pattern | None) -> list[dict]:
    """Raster images of one page with their caption (or ambiguity)."""
    infos = visible_images(doc[pno])
    caps = [b for b in blocks if b["page"] == pno and (caption_rx.match(b["text"]) if caption_rx else True)]
    out = []
    for info in infos:
        bb = info["bbox"]
        below = [(c["bbox"][1] - bb[3], c) for c in caps if 0 <= c["bbox"][1] - bb[3] <= 60 and _overlap_x(bb, c["bbox"]) > 0.5]
        above = [(bb[1] - c["bbox"][3], c) for c in caps if 0 <= bb[1] - c["bbox"][3] <= 60 and _overlap_x(bb, c["bbox"]) > 0.5]
        out.append({"pno": pno, "info": info, "below": min(below, key=lambda x: x[0]) if below else None,
                    "above": min(above, key=lambda x: x[0]) if above else None})
    # page layout: a caption block that has an image only on one side decides the orientation for the page
    votes = Counter()
    for c in caps:
        has_below_img = any(0 <= o["info"]["bbox"][1] - c["bbox"][3] <= 60 and _overlap_x(o["info"]["bbox"], c["bbox"]) > 0.5 for o in out)
        has_above_img = any(0 <= c["bbox"][1] - o["info"]["bbox"][3] <= 60 and _overlap_x(o["info"]["bbox"], c["bbox"]) > 0.5 for o in out)
        if has_below_img and not has_above_img:
            votes["caption_above"] += 1
        elif has_above_img and not has_below_img:
            votes["caption_below"] += 1
    layout = votes.most_common(1)[0][0] if votes and (len(votes) == 1 or votes.most_common(2)[0][1] > votes.most_common(2)[1][1]) else None
    for o in out:
        if o["above"] and o["below"]:
            pick = o["above"] if layout == "caption_above" else o["below"] if layout == "caption_below" else None
            o["caption"], o["basis"] = (pick[1], f"caption ({layout})") if pick else (None, "caption_ambiguous")
        elif o["above"] or o["below"]:
            o["caption"], o["basis"] = (o["above"] or o["below"])[1], "caption"
        else:
            o["caption"], o["basis"] = None, "no_caption (label: nearest text above)"
    return out


def image_records(tid: str, doc, segs: list[dict], d: dict, permission: dict, img_dir: Path, ti, pages: list[int] | None = None) -> list[dict]:
    pages = pages if pages is not None else sorted({s["page"] - 1 for s in segs if s["knowledge_kind"] == "instrument_text"})
    sel = d.get("selection") or {}
    caption_rx = NAME_CAPTION if sel.get("caption_images") else re.compile(r"^(fig(ure)?\.?|plate)\s*[\d-]", re.I)
    blocks = {p: page_blocks(doc[p]) for p in pages}
    xref_pages = Counter(i["xref"] for p in pages for i in doc[p].get_image_info(xrefs=True) if i["xref"])
    reuse = permission.get("image_reuse")
    out = []
    for p in pages:
        for o in page_images(doc, p, tid, blocks[p], caption_rx):
            info = o["info"]
            if xref_pages[info["xref"]] >= 3:
                continue                                           # logo / decoration repeated on many pages
            ex = doc.extract_image(info["xref"])
            data, ext = ex["image"], ex["ext"]
            h = sha256_bytes(data)
            cap = norm(o["caption"]["text"]) if o["caption"] else None
            seg = next((s for s in segs if s["page"] == p + 1 and s["bbox"][1] <= info["bbox"][1]), None)
            label = cap or (seg or {}).get("section_entity")
            names = sorted(ti.mentions(label or "")) if label else []
            itype = next((t for rx, t in CAPTION_TYPES if cap and rx.search(cap)), None) or f"full_instrument_{_image_kind(data, ext)}"
            third = bool(cap and THIRD_PARTY.search(cap))
            if reuse == "per_figure":
                lic = "excluded_third_party_credit" if third else "CC BY 4.0 (book licence; check the credit line)"
                keep = not third
            else:
                lic, keep = (f"{reuse}: {permission.get('basis') or ''}"[:200], reuse in ("local_only", "allowed"))
            rec = {"image_id": f"dimg:{h[:20]}", "source_id": tid, "source_locator": f"pdf:page={p + 1};bbox={[round(v, 1) for v in info['bbox']]}",
                   "page": p + 1, "printed_page": (seg or {}).get("printed_page"), "caption": cap, "association_basis": o["basis"],
                   "associated_label": label, "instrument_type_candidates": names, "image_type": itype,
                   "image_type_basis": "caption keyword" if cap and itype in [t for _, t in CAPTION_TYPES] else "file format / colour count (heuristic)",
                   "associated_part": "unknown", "visible_attributes": [], "viewpoint": "unknown", "original_image_hash": h,
                   "pixel_size": [info["width"], info["height"]], "placement_on_page": placement(info), "license": lic,
                   "third_party_credit": third, "stored": False, "review_status": "pending", "activated": False}
            if keep:
                rec.update(store_image(doc, info, ex, h, img_dir))
            out.append(rec)
    return _dedupe_images(out)


def _dedupe_images(imgs: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for i in imgs:
        by[i["original_image_hash"]].append(i)
    out = []
    for h, group in by.items():
        first = dict(group[0])
        first["occurrences"] = [g["source_locator"] for g in group]
        labels = {g.get("associated_label") for g in group if g.get("associated_label")}
        first["reused_for_different_labels"] = len(labels) > 1
        out.append(first)
    return out


# ------------------------------------------------------------------------------------------------ catalogs
INCH = re.compile(r"(\d+?)\s?(\d)[⁄/](\d{1,2})\s?[\"”″]|(\d+)\s?([½¼¾⅛⅜⅝⅞])?\s?[\"”″]")
FRAC = {"½": .5, "¼": .25, "¾": .75, "⅛": .125, "⅜": .375, "⅝": .625, "⅞": .875}
TIP_ZH = {"尖": "pointed", "圆": "blunt"}


def parse_inches(text: str) -> tuple[str, float] | None:
    """'5½"', '5 1⁄2"', '51⁄2"' (= 5 1/2), '7¼"', '7"' -> (raw, inches)."""
    m = INCH.search(text)
    if not m:
        return None
    if m.group(1) is not None:
        return m.group(0), int(m.group(1)) + int(m.group(2)) / int(m.group(3))
    return m.group(0), int(m.group(4)) + (FRAC.get(m.group(5)) or 0.0)


def _lines(page) -> list[dict]:
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"]:
            continue
        for ln in b["lines"]:
            t = norm("".join(s["text"] for s in ln["spans"]))
            if t:
                out.append({"text": t, "bbox": [round(v, 1) for v in ln["bbox"]]})
    return out


def description_specs(text: str) -> dict:
    t = text.upper()
    out = {}
    li = parse_inches(text)
    if li:
        out["length_in"] = round(li[1], 3)
        out["overall_length_mm"] = round(li[1] * 25.4, 1)
    for k, v in (("CURVED", "curved"), ("STRAIGHT", "straight"), ("ANGLE", "angled")):
        if re.search(rf"\b{k}", t):
            out.setdefault("working_end_curvature", v)
    m = re.search(r"\b([SB])/([SB])\b", t)
    if m:
        out["tip_configuration"] = f"{'sharp' if m.group(1) == 'S' else 'blunt'}/{'sharp' if m.group(2) == 'S' else 'blunt'}"
    m = re.search(r"(\d)\s?X\s?(\d)\s+TEETH", t)
    if m:
        out["tooth_pattern"] = f"{m.group(1)}x{m.group(2)} teeth"
    if re.search(r"\bDELICATE\b", t):
        out["pattern_weight"] = "delicate"
    if re.search(r"\bSERRATED\b", t):
        out["jaw_surface"] = "serrated"
    if re.search(r"\bSMOOTH\b", t):
        out["jaw_surface"] = "smooth"
    return out


def catalog_table_rows(tid: str, page, sku_rx: re.Pattern, manufacturer: str) -> tuple[list[dict], list[dict]]:
    """ELMED-style pages: SKU columns (STD / TC / SC) and a DESCRIPTION column; SKU labels next to photo strips."""
    lines = _lines(page)
    imgs = visible_images(page)
    skus = [(m.group(0).strip(), ln) for ln in lines for m in sku_rx.finditer(ln["text"])]
    sku_lines = {id(ln) for _, ln in skus}
    headers = [ln for ln in lines if re.fullmatch(r"(STD|STANDARD \(STD\)|TUNGSTEN CARBIDE.*|TC|SUPERCUT.*|SC|STANDARD)", ln["text"])]
    desc = sorted([ln for ln in lines if id(ln) not in sku_lines and re.search(r"[A-Z]{3,}", ln["text"]) and ln not in headers
                   and not re.fullmatch(r"(DESCRIPTION|ITEM NO\.|MADE IN THE USA|\d+)", ln["text"])], key=lambda l: (l["bbox"][0] // 60, l["bbox"][1]))
    entries = []                                                  # wrapped descriptions merged: short follow-up lines
    for ln in desc:
        prev = entries[-1] if entries else None
        if prev and abs(prev["bbox"][0] - ln["bbox"][0]) < 8 and 0 <= ln["bbox"][1] - prev["bbox"][3] < 6 and len(ln["text"].split()) <= 2 \
                and not re.search(r"\d", ln["text"]):
            prev["text"] += " " + ln["text"]
            prev["bbox"] = [prev["bbox"][0], prev["bbox"][1], max(prev["bbox"][2], ln["bbox"][2]), ln["bbox"][3]]
            continue
        entries.append({"text": ln["text"], "bbox": list(ln["bbox"])})
    products, labels = [], []
    for sku, ln in skus:
        bb = ln["bbox"]
        cy = (bb[1] + bb[3]) / 2
        near_img = [i for i in imgs if i["bbox"][1] - 4 <= cy <= i["bbox"][3] + 4 and (0 <= i["bbox"][0] - bb[2] <= 20 or 0 <= bb[0] - i["bbox"][2] <= 20)]
        if near_img:
            labels.append({"sku": sku, "bbox": bb, "image_bbox": [round(v, 1) for v in near_img[0]["bbox"]]})
            continue
        row = [e for e in entries if e["bbox"][0] > bb[2] - 2 and e["bbox"][1] - 4 <= cy <= e["bbox"][3] + 4]
        col = min((h for h in headers if h["bbox"][3] < bb[1] and _overlap_x(h["bbox"], bb) > 0.3), key=lambda h: bb[1] - h["bbox"][3], default=None)
        variant = None if not col else ("tungsten_carbide" if "TUNGSTEN" in col["text"] or col["text"] == "TC" else "supercut" if "SUPERCUT" in col["text"] or col["text"] == "SC" else "standard")
        if sku.endswith("TC"):
            variant = "tungsten_carbide"
        if len(row) == 1:
            products.append({"sku": sku, "description": row[0]["text"], "row_bbox": row[0]["bbox"], "sku_bbox": bb, "variant": variant,
                             "association": "same_row", "specs": description_specs(row[0]["text"])})
        else:
            products.append({"sku": sku, "description": None, "sku_bbox": bb, "variant": variant,
                             "association": "row_ambiguous" if row else "no_description_on_row", "specs": {}})
    for p in products:
        p.update(product_id=f"{manufacturer}:{p['sku']}", source_id=tid, page=page.number + 1, manufacturer=manufacturer,
                 locator=f"pdf:page={page.number + 1};bbox={p['sku_bbox']}")
    return products, labels


def catalog_grid_panels(tid: str, page, sku_rx: re.Pattern, manufacturer: str, spread: bool) -> tuple[list[dict], list[dict]]:
    """Karlmed-style spreads: per half page a group title (DE / EN / ZH), handle / tip variant labels, a grid of SKUs
    with length / angle / tip code directly below each SKU and a working-end length annotation directly above."""
    w, h = page.rect.width, page.rect.height
    lines = _lines(page)
    panels = [(0, w / 2), (w / 2, w)] if spread else [(0, w)]
    products, panel_info = [], []
    for pi, (x0, x1) in enumerate(panels):
        pl = [ln for ln in lines if x0 <= (ln["bbox"][0] + ln["bbox"][2]) / 2 < x1]
        top = [ln for ln in pl if ln["bbox"][1] < h * 0.16 and re.fullmatch(r"[A-Za-z][A-Za-z /\-&]+", ln["text"])]
        title = max(top, key=lambda l: l["bbox"][1])["text"] if top else None
        title_zh = next((ln["text"] for ln in pl if ln["bbox"][1] < h * 0.16 and re.search(r"[一-鿿]", ln["text"])), None)
        skus = [(m.group(0), ln) for ln in pl for m in sku_rx.finditer(ln["text"])]
        sku_ids = {id(ln) for _, ln in skus}
        spec_like = re.compile(r"^(\d+(\.\d+)?\s?mm|\d+°|[尖圆]-[尖圆]|“.*|\d+/\d+)$")
        variants = [ln["text"] for ln in pl if id(ln) not in sku_ids and ln not in top and ln["bbox"][1] >= h * 0.16
                    and re.fullmatch(r"[A-Z][A-Z0-9 \-]{2,}", ln["text"]) and not spec_like.match(ln["text"])]
        for sku, ln in skus:
            bb = ln["bbox"]
            below = [x for x in pl if 0 <= x["bbox"][1] - bb[3] <= 26 and _overlap_x(x["bbox"], bb) > 0.3 and id(x) not in sku_ids]
            above = [x for x in pl if 0 <= bb[1] - x["bbox"][3] <= 12 and _overlap_x(x["bbox"], bb) > 0.2 and id(x) not in sku_ids]
            specs, raw = {}, [x["text"] for x in below]
            for t in raw:
                if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s?mm", t):
                    specs.setdefault("overall_length_mm", float(m.group(1)))
                elif m := re.fullmatch(r"(\d+)°", t):
                    specs["working_end_angle_deg"] = int(m.group(1))
                elif m := re.fullmatch(r"([尖圆])-([尖圆])", t):
                    specs["tip_configuration"] = f"{TIP_ZH[m.group(1)]}/{TIP_ZH[m.group(2)]}"
            for t in (x["text"] for x in above):
                if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s?mm", t):
                    specs["working_end_length_mm"] = float(m.group(1))
            products.append({"sku": sku, "description": title, "group_title_zh": title_zh, "variant_labels": variants, "panel": pi,
                             "sku_bbox": bb, "spec_text": raw, "specs": specs, "association": "panel_group" if title else "no_group_title"})
        panel_info.append({"panel": pi, "x_range": [round(x0, 1), round(x1, 1)], "title": title, "title_zh": title_zh, "variant_labels": variants,
                           "skus": [s for s, _ in skus]})
    for p in products:
        p.update(product_id=f"{manufacturer}:{p['sku']}", source_id=tid, page=page.number + 1, manufacturer=manufacturer,
                 locator=f"pdf:page={page.number + 1};bbox={p['sku_bbox']}")
    return products, panel_info


def catalog_images(tid: str, doc, pno: int, products: list[dict], extra: list[dict], d: dict, permission: dict, img_dir: Path) -> list[dict]:
    page = doc[pno]
    w = page.rect.width
    infos = visible_images(page)
    spread = (d.get("catalog") or {}).get("spread")
    out = []
    for info in infos:
        bb = info["bbox"]
        host = next((o for o in infos if o is not info and _inside(bb, o["bbox"]) and (o["bbox"][2] - o["bbox"][0]) * (o["bbox"][3] - o["bbox"][1]) >
                     (bb[2] - bb[0]) * (bb[3] - bb[1])), None)
        lab = [x for x in extra if x.get("image_bbox") and [round(v, 1) for v in bb] == x["image_bbox"]]
        panel = (0 if (bb[0] + bb[2]) / 2 < w / 2 else 1) if spread else 0
        group = [p for p in products if p.get("panel", 0) == panel] if spread else []
        aspect = max(bb[2] - bb[0], bb[3] - bb[1]) / max(1.0, min(bb[2] - bb[0], bb[3] - bb[1]))
        if host is not None:
            itype, basis = "part_closeup", "inset inside a larger image"
        elif len(lab) >= 2:
            itype, basis = "multi_instrument_comparison", f"{len(lab)} SKU labels beside one image"
        elif aspect >= 2.5:
            itype, basis = "full_instrument_photograph", "elongated whole-instrument image (heuristic)"
        else:
            itype, basis = "part_closeup", "compact image near column headers (heuristic)"
        if len(lab) == 1:
            assoc, skus = "sku_label_adjacent", [lab[0]["sku"]]
        elif lab:
            assoc, skus = "several_sku_labels_one_image", [x["sku"] for x in lab]
        elif group:
            assoc, skus = "panel_group (one representative photo for the panel's SKUs; exact SKU unknown)", [p["sku"] for p in group]
        else:
            assoc, skus = "page_level_unassociated", []
        ex = doc.extract_image(info["xref"])
        data, ext = ex["image"], ex["ext"]
        hsh = sha256_bytes(data)
        rec = {"image_id": f"dimg:{hsh[:20]}", "source_id": tid, "source_locator": f"pdf:page={pno + 1};bbox={[round(v, 1) for v in bb]}", "page": pno + 1,
               "caption": None, "association_basis": assoc, "associated_skus": skus,
               "product_ids": [f"{d.get('manufacturer')}:{s}" for s in skus], "image_type": itype, "image_type_basis": basis,
               "associated_part": "working_end" if itype == "part_closeup" else ("instrument" if itype.startswith("full") else "unknown"),
               "visible_attributes": [], "viewpoint": "unknown", "original_image_hash": hsh, "pixel_size": [info["width"], info["height"]],
               "placement_on_page": placement(info), "license": f"{permission.get('image_reuse')}: manufacturer catalog, local research only",
               "stored": False, "review_status": "pending", "activated": False}
        if permission.get("image_reuse") in ("local_only", "allowed"):
            rec.update(store_image(doc, info, ex, hsh, img_dir))
        out.append(rec)
    return out


# ------------------------------------------------------------------------------------------------ register
def register(reg: dict, tid: str, manifest: dict, ti, log=print) -> dict:
    cfg = reg["v3"]
    d = cfg["documents"][tid]
    rows = [r for r in (read_jsonl(local_books.REG) if local_books.REG.exists() else []) if r["source_id"] != tid]
    perm = sources.permission_summary(reg, tid, manifest)
    path = sources.doc_path(cfg, tid)
    rec = {"source_id": tid, "title": d["document_title"], "source_type": d["source_type"], "source_group": sources.group_of(reg, tid),
           "permissions": perm, "registered_at": utc_now()}
    if d.get("status") == "awaiting_local_file" or not path or not path.exists():
        rec.update(status="awaiting_local_file", reason="no legally obtained local copy in local_dir")
        rows.append(rec)
        write_jsonl(local_books.REG, rows)
        return rec
    import pymupdf
    raw = path.read_bytes()
    rec.update(local_path=str(path.resolve().relative_to(PROJECT_ROOT)) if path.resolve().is_relative_to(PROJECT_ROOT) else path.name,
               sha256=sha256_bytes(raw), page_count=None)
    dec = permissions.decide(tid, reg["sources"][tid], "self_hosted", manifest)
    loc = permissions.decide_document(tid, reg["sources"][tid], "mock", manifest)        # local extraction only
    doc = pymupdf.open(stream=raw, filetype="pdf")
    rec["page_count"] = doc.page_count
    rec["local_extraction"] = loc
    rec["self_hosted_processing"] = dec
    if not loc["allowed"]:
        rec.update(status="registered_awaiting_permission")
        rows.append(rec)
        write_jsonl(local_books.REG, rows)
        return rec
    sel = d.get("selection") or {"mode": "pages", "include": {f"1-{doc.page_count}": "whole document"}}
    strip = [re.compile(p) for p in sel.get("strip_lines") or []]
    secs = select_sections(doc, sel, strip)
    perm_status = "self_hosted_allowed" if dec["allowed"] else "local_extraction_only"
    segs = segments_for(tid, doc, secs, sel, perm_status, re.compile(d["catalog"]["sku"]) if d.get("catalog") else None)
    img_pages = sorted({p for x in secs if x["status"] == "selected" and x["kind"] == "instrument_text"     # pages whose images are read:
                        for p in range(x["start_page"] - 1, x["end_page"])})                                  # every page of the sections
    out_d = sources.storage(cfg, "derived") / tid
    img_dir = sources.storage(cfg, "images") / tid
    products, extra_imgs = [], []
    if d.get("catalog"):
        cat = d["catalog"]
        rx = re.compile(cat["sku"])
        for p in img_pages:
            if cat["layout"] == "table_rows":
                pr, labels = catalog_table_rows(tid, doc[p], rx, d["manufacturer"])
            else:
                pr, labels = catalog_grid_panels(tid, doc[p], rx, d["manufacturer"], bool(cat.get("spread")))
            products += pr
            extra_imgs += catalog_images(tid, doc, p, pr, labels if cat["layout"] == "table_rows" else [], d, perm, img_dir)
        sku_text = re.compile(cat["sku"])
        segs = [s for s in segs if len(sku_text.sub("", s["text"]).split()) >= 4]          # LLM text: descriptive blocks, not SKU grids
        images = _dedupe_images(extra_imgs)
    else:
        images = image_records(tid, doc, segs, d, perm, img_dir, ti, img_pages)
    skipped = sum((skipped_images(doc[p]) for p in img_pages), Counter())
    if img_dir.exists():                                            # files of earlier runs that no record points to any more
        keep = {Path(i["local_path"]).name for i in images if i.get("local_path")}
        for f in img_dir.iterdir():
            if f.is_file() and f.name not in keep:
                f.unlink()
    for p in products:
        m = ti.map(re.sub(r"\d.*$", "", p.get("description") or "").strip() or "", [])
        p.update(instrument_type_ids=m["type_ids"], mapping_status=m["status"], family=m["family"], extraction_method="structured_parse:catalog_layout",
                 review_status="pending")
    write_jsonl(local_books.OUT / tid / "segments.jsonl", segs)
    write_jsonl(out_d / "sections.jsonl", [{k: v for k, v in s.items() if k != "blocks"} | {"n_blocks": len(s["blocks"])} for s in secs])
    write_jsonl(out_d / "images.jsonl", images)
    write_jsonl(out_d / "products.jsonl", products)
    rec.update(status="parsed", segments=len(segs), sections={k: v for k, v in Counter(s["status"] for s in secs).items()},
               selected_sections=[f"{s['title']} (pp. {s['start_page']}-{s['end_page']}, {s['kind']})" for s in secs if s["status"] == "selected"],
               images=len(images), skipped_images=dict(skipped), products=len(products), knowledge_kinds=dict(Counter(s["knowledge_kind"] for s in segs)))
    rows.append(rec)
    write_jsonl(local_books.REG, rows)
    log(f"{tid}: {rec['segments']} segments, {rec['images']} images (skipped: {dict(skipped) or 'none'}), {rec['products']} products; "
        f"sections {rec['sections']}")
    return rec

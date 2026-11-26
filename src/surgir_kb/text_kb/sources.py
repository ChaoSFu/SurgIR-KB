"""Official source text per product (read-only use of the acquired SurgIR-KB data; nothing is re-crawled).

Inputs: data/processed/products/{aesculap,sklar,kls_martin,kls_martin_pdf}.jsonl (parsed official pages / PDF
catalogue rows, each spec with its locator and source_ref), data/processed/normalized_products.jsonl (type
mapping), data/manifests/images.jsonl (product -> image links).

Every piece of text becomes a SourceField with a stable field_id, the original field label, the locator
(JSON-LD path, HTML element or PDF file + page), the source URL and content hashes. These fields are the only
text the extraction may quote, and every fact is verified against them.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from ..common.core import PROJECT_ROOT, read_jsonl, sha256_text, short_hash
from .schema import SourceDocument, SourceField

SOURCE_FILES = ("aesculap", "sklar", "kls_martin", "kls_martin_pdf")
BOILERPLATE_DESC = re.compile(r"^Surgical Instrument .* - SKU: \S+$"      # Sklar placeholder text
                              r"|^Product Search Type-")                     # Aesculap: dump of the spec table (kept, not sent twice)
GLOBAL_ROLES = ("global_photo", "global_illustration")


def norm_ws(s) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s))).strip()


def project_path(p: str | None) -> Path | None:
    """Raw snapshot paths were stored as absolute paths of the acquisition machine; resolve them inside this checkout."""
    if not p:
        return None
    q = Path(p)
    if q.exists():
        return q
    s = str(p).replace("\\", "/")
    i = s.find("data/raw/")
    return PROJECT_ROOT / s[i:] if i >= 0 else q


def _pdf_filename(locator: str | None, url: str | None) -> str | None:
    m = re.search(r"pdf:([^#;]+\.pdf)", locator or "")
    if m:
        return m.group(1)
    if url and url.lower().endswith(".pdf"):
        return url.rsplit("/", 1)[-1]
    return None


def _page(locator: str | None, ref: dict) -> int | None:
    m = re.search(r"#page=(\d+)", locator or "")
    if m:
        return int(m.group(1))
    return ref.get("page")


def load_raw_products(root: Path = PROJECT_ROOT) -> dict[str, list[dict]]:
    by_pid = defaultdict(list)
    for name in SOURCE_FILES:
        f = root / "data/processed/products" / f"{name}.jsonl"
        if f.exists():
            for r in read_jsonl(f):
                r["_source_file"] = name
                by_pid[r["product_id"]].append(r)
    return dict(by_pid)


def product_images(root: Path = PROJECT_ROOT) -> dict[str, list[str]]:
    f = root / "data/manifests/images.jsonl"
    out = defaultdict(list)
    if not f.exists():
        return {}
    rows = read_jsonl(f)
    rows.sort(key=lambda r: (r.get("image_role") not in GLOBAL_ROLES, r["image_id"]))
    for r in rows:
        if r.get("image_role") in ("unrelated", "unknown") or r.get("quality_status") not in (None, "ok", "low_resolution"):
            continue
        for pid in r.get("product_ids") or []:
            if r["image_id"] not in out[pid]:
                out[pid].append(r["image_id"])
    return dict(out)


def build_source_documents(admin_labels: set[str], root: Path = PROJECT_ROOT) -> list[SourceDocument]:
    raw = load_raw_products(root)
    norm = {n["product_id"]: n for n in read_jsonl(root / "data/processed/normalized_products.jsonl")} \
        if (root / "data/processed/normalized_products.jsonl").exists() else {}
    imgs = product_images(root)
    docs = []
    for pid in sorted(raw):
        recs = sorted(raw[pid], key=lambda r: r["_source_file"])
        fields: list[SourceField] = []
        seen: dict[tuple, int] = {}

        def add(rec, label: str, text, locator: str, ref_id: str):
            t = norm_ws(text) if text is not None else ""
            if not t:
                return
            ref = next((r for r in rec["source_refs"] if r["source_ref_id"] == ref_id), rec["source_refs"][0] if rec["source_refs"] else {})
            key = (ref.get("source_ref_id"), t.lower())
            human = "_" not in label
            if key in seen:                                   # duplicated machine key / display label: keep the human label
                i = seen[key]
                if human and "_" in fields[i].label and fields[i].label != "product_name":
                    fields[i] = fields[i].model_copy(update={"label": label, "locator": locator})
                return
            stype = "pdf" if (ref.get("source_type") == "pdf" or locator.startswith("pdf:")) else "html"
            fid = "fld:" + short_hash(pid, ref.get("source_ref_id"), locator, label, t, n=16)
            fields.append(SourceField(
                field_id=fid, product_id=pid, manufacturer=rec["manufacturer"], source_ref_id=ref.get("source_ref_id", "?"),
                source_type=stype, url=ref.get("url") or rec.get("product_url"), pdf_filename=_pdf_filename(locator, ref.get("url")) if stype == "pdf" else None,
                page=_page(locator, ref) if stype == "pdf" else None, locator=locator, label=label, text=t,
                content_sha256=sha256_text(t), raw_sha256=ref.get("sha256"),
                knowledge_relevant=label.strip().lower() not in admin_labels and not (label == "description" and BOILERPLATE_DESC.match(t))))
            seen[key] = len(fields) - 1

        name = None
        for rec in recs:
            ref0 = rec["source_refs"][0]["source_ref_id"] if rec["source_refs"] else "?"
            for s in rec.get("specs") or []:
                if s["label"] == "name":
                    name = name or s["value"]
                add(rec, "product_name" if s["label"] == "name" else s["label"], s["value"],
                    s.get("origin") or f"spec:{s['label']}", s.get("source_ref_id") or ref0)
            if rec.get("product_name") and not any(f.label == "product_name" and f.source_ref_id == ref0 for f in fields):
                add(rec, "product_name", rec["product_name"], "record:product_name", ref0)
            if rec.get("description"):
                add(rec, "description", rec["description"], "record:description", ref0)
            if rec.get("category_path"):
                cats = [c for c in rec["category_path"] if not str(c).startswith("listing:")]
                if cats:
                    add(rec, "category_path", " > ".join(cats), "record:category_path", ref0)
        rel = [f for f in fields if f.knowledge_relevant]
        n = norm.get(pid, {})
        first = recs[0]
        docs.append(SourceDocument(
            product_id=pid, manufacturer=first["manufacturer"], sku=first["sku"],
            original_name=norm_ws(name or first.get("product_name") or ""), product_url=first.get("product_url"),
            category_path=[c for r in recs for c in (r.get("category_path") or []) if not str(c).startswith("listing:")],
            fields=fields, source_hash=sha256_text("\n".join(f"{f.label}\t{f.text}" for f in rel)),
            canonical_type_id=n.get("canonical_type_id"), family_id=n.get("family"),
            type_mapping_status=(n.get("type_mapping") or {}).get("status"), image_ids=imgs.get(pid, [])))
    return docs

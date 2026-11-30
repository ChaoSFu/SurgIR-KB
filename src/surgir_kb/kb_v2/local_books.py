"""Licensed local textbooks (PDF) as additional sources T01, T02, ...

register(): records the file (path, SHA-256, pages) in data/kb_v2/local_textbooks.jsonl. The book is parsed only when
the permission manifest (configs/kb_v2/source_permissions.local.yaml) confirms `local_extraction: allowed` with basis,
confirmed_by and confirmed_at; third-party LLM processing and image reuse need their own confirmations. Nothing is
downloaded: the user provides the file. Parsed text stays in data/kb_v2/derived_local/<id>/ (git-ignored).
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from ..common.core import PROJECT_ROOT, read_jsonl, sha256_bytes, short_hash, utc_now, write_jsonl
from . import permissions
from .parse import dehyphenate, norm

REG = PROJECT_ROOT / "data" / "kb_v2" / "local_textbooks.jsonl"
OUT = PROJECT_ROOT / "data" / "kb_v2" / "derived_local"
DEFAULT_MANIFEST = "configs/kb_v2/source_permissions.local.yaml"


def parse_pdf_generic(path: Path, tid: str) -> list[dict]:
    """Bold or clearly larger blocks are headings (the section entity); other blocks are text segments."""
    import pymupdf
    doc = pymupdf.open(path)
    sizes = [s["size"] for pg in doc for b in pg.get_text("dict")["blocks"] if b["type"] == 0 for ln in b["lines"] for s in ln["spans"]]
    body = statistics.median(sizes) if sizes else 10
    segs, path_h = [], []
    for pno, pg in enumerate(doc):
        for bi, b in enumerate(x for x in pg.get_text("dict")["blocks"] if x["type"] == 0):
            spans = [s for ln in b["lines"] for s in ln["spans"] if s["text"].strip()]
            text = dehyphenate(norm(" ".join(s["text"] for s in spans)))
            if not text:
                continue
            heading = len(text) <= 90 and (all("Bold" in s["font"] for s in spans) or max(s["size"] for s in spans) >= body + 2)
            if heading:
                path_h = [text]
                continue
            segs.append({"segment_id": f"seg:{tid}:p{pno + 1}:b{bi:03d}:{short_hash(text, n=8)}", "source_id": tid, "kind": "pdf_block",
                         "locator": f"pdf:page={pno + 1};bbox={[round(x, 1) for x in b['bbox']]}", "page": pno + 1,
                         "heading_path": list(path_h), "section_entity": path_h[-1] if path_h else None, "text": text, "url": None})
    return segs


def register(path: str | None, tid: str | None, title: str | None, manifest_path: str = DEFAULT_MANIFEST) -> dict:
    if not (path and tid and title):
        raise SystemExit("register-local needs --path, --id (T01, T02, ...) and --title")
    if not re.fullmatch(r"T\d{2}", tid):
        raise SystemExit("textbook ids are T01, T02, ...")
    p = Path(path).expanduser()
    if not p.is_file() or p.suffix.lower() != ".pdf":
        raise SystemExit(f"{p} is not a PDF file (EPUB / other formats: export a PDF from your licensed copy first)")
    rows = [r for r in (read_jsonl(REG) if REG.exists() else []) if r["source_id"] != tid]
    rec = {"source_id": tid, "title": title, "local_path": str(p.resolve()), "sha256": sha256_bytes(p.read_bytes()), "registered_at": utc_now()}
    man = permissions.load_manifest(manifest_path)
    dec = permissions.local_textbook_decision(tid, man, "self_hosted")
    rec["local_extraction"] = dec
    if dec["allowed"]:
        segs = parse_pdf_generic(p, tid)
        write_jsonl(OUT / tid / "segments.jsonl", segs)
        rec.update(status="parsed", segments=len(segs))
    else:
        rec.update(status="registered_awaiting_permission")
    rows.append(rec)
    write_jsonl(REG, rows)
    return {k: v for k, v in rec.items() if k != "local_path"}


def registered() -> list[str]:
    return [r["source_id"] for r in (read_jsonl(REG) if REG.exists() else []) if r.get("status") == "parsed"]


def extend_registry(reg: dict, ids: list[str], manifest: dict) -> dict:
    rows = {r["source_id"]: r for r in (read_jsonl(REG) if REG.exists() else [])}
    src = dict(reg["sources"])
    for tid in ids:
        e = manifest.get(tid) or {}
        ok = lambda k: e.get(k) == "allowed" and all(str(e.get(x) or "").strip() for x in ("basis", "confirmed_by", "confirmed_at"))  # noqa: E731
        src[tid] = {"source_name": rows.get(tid, {}).get("title", tid), "source_type": "licensed_textbook", "document_title": rows.get(tid, {}).get("title", tid),
                    "publisher": "user-provided licensed copy", "kind": "pdf", "allowed_hosts": [], "domain": "human", "trust": "professional_education",
                    "licence": {"local_research": "allowed" if ok("local_extraction") else "not_allowed",
                                "third_party_llm": "allowed" if ok("third_party_llm") else "not_allowed",
                                "public_redistribution": "not_allowed", "basis": e.get("basis") or "no confirmed permission"}}
    return dict(reg, sources=src)


def describe() -> str:
    return json.dumps([{k: v for k, v in r.items() if k != "local_path"} for r in (read_jsonl(REG) if REG.exists() else [])], indent=1)

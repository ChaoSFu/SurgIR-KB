#!/usr/bin/env python3
"""Phase 11A Stage A: historical knowledge asset inventory and evidence pool for the 11 confusion pairs (no inference, read only).

  python scripts/phase11a_evidence.py
  -> reports/phase11a_evidence_pool.json (local: holds third-party source text), reports/phase11a_assets.json (local)

Evidence kinds: edu_fact / edu_contrast (KB v3 rule and qwen4-max extractions of textbooks T01-T09 and education sites S01-S15),
kb1_type_statement (KB v1 manufacturer type statements), kb1_product (KB v1 product facts aggregated per type / attribute / value),
kb1_disc_card (KB v1 type_vs_type cards), attr_index (Phase 10B.3), text_mention (keyword sentences of the allowed local sources
not covered by an extracted fact). Every quote is checked against the stored source text (segment, PDF page, product record);
sources whose local extraction is not allowed are never read.
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a_common as C  # noqa: E402
from surgir_bench.common import utc_now  # noqa: E402

PAGE = re.compile(r"pdf:page=(\d+)")
SPLIT = re.compile(r"(?<=[.;:!?])\s+|\n{2,}")


def registry(c: dict) -> dict:
    reg = {}
    for x in C.read_jsonl(C.resolve_path(c["sources"]["kb_v3_registry"])):
        perm = x.get("permissions") or {}
        reg[x["source_id"]] = {"source_type": x.get("source_type"), "local_path": x.get("local_path"),
                               "local_extraction": perm.get("local_extraction"), "redistribution": perm.get("redistribution"),
                               "title": x.get("title") or x.get("name")}
    return reg


class PDFs:
    def __init__(self, reg: dict, allowed: set):
        self.reg, self.allowed, self.cache = reg, allowed, {}

    def pages(self, sid: str) -> list[str] | None:
        r = self.reg.get(sid) or {}
        if r.get("local_extraction") not in self.allowed or not str(r.get("local_path") or "").endswith(".pdf"):
            return None
        if sid not in self.cache:
            import pymupdf
            p = C.resolve_path("..") / r["local_path"]
            if not p.exists():
                self.cache[sid] = None
            else:
                with pymupdf.open(p) as d:
                    self.cache[sid] = [pg.get_text() for pg in d]
        return self.cache[sid]


def main() -> int:
    c = C.cfg()
    S = c["sources"]
    allowed = set(S["allowed_local_extraction"])
    reg = registry(c)
    types = C.all_types(c)
    pats = C.type_patterns(types)
    pdfs = PDFs(reg, allowed)
    seg = {}
    for f in S["segments"]:
        for x in C.read_jsonl(C.resolve_path(f)):
            seg.setdefault(x["segment_id"], x)
    ev, seen = [], set()

    def verify(sid: str, segment_id, locator: str, quote: str) -> tuple[bool, str]:
        if (reg.get(sid) or {}).get("local_extraction") not in allowed:
            return False, "source_not_allowed"
        s = seg.get(segment_id)
        if s and C.quote_in(quote, s.get("text", "")):
            return True, "segment"
        pg = pdfs.pages(sid)
        if pg:
            m = PAGE.search(locator or "")
            if m and 0 < int(m.group(1)) <= len(pg) and C.quote_in(quote, pg[int(m.group(1)) - 1]):
                return True, f"pdf_page_{m.group(1)}"
            if any(C.quote_in(quote, t) for t in pg):
                return True, "pdf_other_page"
        return False, "not_found"

    def hit_types(text: str) -> list[str]:
        return [t for t, p in pats.items() if p.search(C.norm(text))]

    # ---- KB v3 educational facts and contrast sentences (rule and qwen4-max releases)
    inv = collections.Counter()
    for rel in S["kb_v3_releases"]:
        base = C.resolve_path("..") / "data/kb_v3/releases" / rel
        for kind, fname in (("edu_fact", "educational_facts.jsonl"), ("edu_contrast", "contrastive_cards.jsonl")):
            for x in C.read_jsonl(base / fname):
                inv[f"{rel}:{kind}"] += 1
                if kind == "edu_fact":
                    ts = [f"type:{t}" for t in x.get("instrument_type_ids") or []]
                    quote = x.get("supporting_evidence") or ""
                else:
                    ts = [f"type:{t}" if not str(t).startswith(("type:", "label:")) else t for t in (x.get("subject_type_ids") or []) + (x.get("compared_type_ids") or [])]
                    quote = x.get("supporting_evidence") or ""
                ts = sorted({t for t in ts if t in types} | set(hit_types(quote + " " + str(x.get("entity_label") or x.get("subject_label") or ""))))
                if not ts:
                    continue
                key = (kind, x.get("source_id"), x.get("segment_id"), x.get("attribute"), str(x.get("value")), C.norm(quote))
                if key in seen:
                    for e in ev:
                        if e["_key"] == key and rel not in e["releases"]:
                            e["releases"].append(rel)
                    continue
                seen.add(key)
                ok, how = verify(x.get("source_id"), x.get("segment_id"), x.get("source_locator") or "", quote)
                ev.append({"_key": key, "ev_id": C.ev_id(*key), "kind": kind, "releases": [rel], "source_id": x.get("source_id"),
                           "source_type": (reg.get(x.get("source_id")) or {}).get("source_type") or x.get("source_type"),
                           "method": x.get("method_family") or ("llm" if "qwen" in rel else "rule"), "extraction_method": x.get("extraction_method"),
                           "type_ids": ts, "mapped_type_ids": [f"type:{t}" for t in x.get("instrument_type_ids") or []],
                           "entity_label": x.get("entity_label") or x.get("subject_label"), "attribute": x.get("attribute"), "value": x.get("value"),
                           "polarity": x.get("polarity"), "scope": x.get("attribute_scope"), "visual_granularity": x.get("visual_granularity"),
                           "part": x.get("part"), "visual": x.get("visual"), "cue": x.get("cue"), "compared_labels": x.get("compared_labels"),
                           "quote": quote, "locator": x.get("source_locator"), "url": (seg.get(x.get("segment_id")) or {}).get("url"),
                           "quote_verified": ok, "verified_by": how, "level": "contrastive" if kind == "edu_contrast" else "type_level"})
    # ---- KB v1 manufacturer facts
    prods = {p["product_id"]: p for p in C.read_jsonl(C.resolve_path(S["kb_v1_products"]))}
    agg = collections.defaultdict(lambda: {"products": set(), "manufacturers": set(), "fact_ids": [], "example": None, "scopes": set()})
    for f in C.read_jsonl(C.resolve_path(S["kb_v1_facts"])):
        p = prods.get(f["product_id"])
        t = p and p.get("canonical_type_id")
        if t not in types:
            continue
        inv["kb1_fact_pair_types"] += 1
        if f.get("scope") == "type":
            q = f.get("evidence_text") or ""
            ok = C.quote_in(q, f.get("raw_value") or "") if q else False
            ev.append({"ev_id": C.ev_id("kb1_type", f["fact_id"]), "kind": "kb1_type_statement", "source_id": f"KBv1:{p.get('manufacturer')}",
                       "source_type": "manufacturer_catalog", "method": "rule", "extraction_method": f.get("extraction_method"), "type_ids": [t],
                       "mapped_type_ids": [t], "entity_label": p.get("original_name"), "attribute": f["attribute"], "value": f["value"],
                       "scope": "type_statement", "visual_granularity": None, "part": None, "quote": q, "locator": f"{f['product_id']} :: {f.get('locator')}",
                       "url": p.get("product_url"), "fact_ids": [f["fact_id"]], "quote_verified": ok, "verified_by": "product_record" if ok else "not_found",
                       "level": "type_level"})
        a = agg[(t, f["attribute"], str(f["value"]))]
        a["products"].add(f["product_id"])
        a["manufacturers"].add(p.get("manufacturer"))
        a["scopes"].add(f.get("scope"))
        if len(a["fact_ids"]) < 6:
            a["fact_ids"].append(f["fact_id"])
        if a["example"] is None and f.get("evidence_text"):
            a["example"] = (f["evidence_text"], f["product_id"], f.get("locator"), C.quote_in(f["evidence_text"], f.get("raw_value") or ""))
    n_products = collections.Counter(p.get("canonical_type_id") for p in prods.values())
    for (t, attr, val), a in agg.items():
        q, pid, loc, ok = a["example"] or ("", None, None, False)
        ev.append({"ev_id": C.ev_id("kb1_product", t, attr, val), "kind": "kb1_product", "source_id": "KBv1:" + "+".join(sorted(m for m in a["manufacturers"] if m)),
                   "source_type": "manufacturer_catalog", "method": "rule", "type_ids": [t], "mapped_type_ids": [t], "attribute": attr, "value": val,
                   "scope": "product", "n_products_documented": len(a["products"]), "n_products_type": n_products.get(t, 0),
                   "manufacturers": sorted(m for m in a["manufacturers"] if m), "fact_ids": a["fact_ids"], "quote": q, "locator": f"{pid} :: {loc}",
                   "quote_verified": ok, "verified_by": "product_record" if ok else "not_found", "level": "product_level"})
    # ---- KB v1 type_vs_type cards, 10B.3 attribute index (product consensus)
    pt = C.pair_types(c)
    for d in C.read_jsonl(C.resolve_path(S["kb_v1_discriminative"])):
        if d.get("level") != "type_vs_type":
            continue
        cand = set(d["candidate_type_ids"])
        for pid, p in pt.items():
            if cand & set(p["a"]) and cand & set(p["b"]) and len(cand) == 2:
                ev.append({"ev_id": C.ev_id("kb1_disc", d["discrimination_id"]), "kind": "kb1_disc_card", "pair_id": pid, "source_id": "KBv1",
                           "source_type": "kb_v1_derived", "method": "rule", "type_ids": sorted(cand), "discrimination_id": d["discrimination_id"],
                           "discriminative": [{"attribute": x["attribute"], "part": x.get("part"), "comparison": x.get("comparison"),
                                               "values": {v["candidate"]: v["values"] for v in x["candidate_values"]},
                                               "documented": {v["candidate"]: [v.get("n_products_documented"), v.get("n_products")] for v in x["candidate_values"]},
                                               "fact_ids": {v["candidate"]: v.get("fact_ids", [])[:4] for v in x["candidate_values"]}} for x in d["discriminative_attributes"]],
                           "shared": [x.get("attribute") for x in d["shared_attributes"]],
                           "unknown": [x.get("attribute") if isinstance(x, dict) else x for x in d["unknown_attributes"]],
                           "quote": "", "quote_verified": True, "verified_by": "derived_record", "level": "product_level"})
    for x in C.read_jsonl(C.resolve_path(S["attribute_index_10b3"])):
        if x["type_id"] in types:
            ev.append({"ev_id": C.ev_id("attr10b3", x["type_id"], x["attribute"]), "kind": "attr_index", "source_id": "Phase10B.3", "source_type": "kb_v1_derived",
                       "method": "rule", "type_ids": [x["type_id"]], "attribute": x["attribute"], "value": x["values"], "scope": x["scope"],
                       "usable": x["usable"], "exclusion": x.get("exclusion"), "visually_observable": x.get("visually_observable"), "region": x.get("region"),
                       "fact_ids": x.get("fact_ids", [])[:6], "quote": "", "quote_verified": True, "verified_by": "derived_record", "level": "product_level"})
    # ---- keyword sentences of the allowed local sources not covered by an extracted fact
    covered = {(e["source_id"], C.norm(e["quote"])) for e in ev if e.get("quote")}
    for sid, r in reg.items():
        if r.get("local_extraction") not in allowed:
            inv[f"skipped_not_allowed:{sid}"] += 1
            continue
        texts = []
        pg = pdfs.pages(sid)
        if pg:
            texts = [(f"pdf:page={i + 1}", t, None) for i, t in enumerate(pg)]
        else:
            texts = [(s["locator"], s["text"], s.get("url")) for s in seg.values() if s.get("source_id") == sid]
        for loc, t, url in texts:
            for sent in SPLIT.split(t or ""):
                sent = re.sub(r"\s+", " ", sent).strip()
                if len(sent) < c["evidence"]["min_quote_chars"] or len(sent) > 600:
                    continue
                hts = hit_types(sent)
                if not hts or (sid, C.norm(sent)) in covered or any(C.norm(sent) in k[1] for k in covered if k[0] == sid):
                    continue
                key = ("text_mention", sid, loc, C.norm(sent))
                if key in seen:
                    continue
                seen.add(key)
                ev.append({"ev_id": C.ev_id(*key), "kind": "text_mention", "source_id": sid, "source_type": r.get("source_type"), "method": "keyword",
                           "type_ids": hts, "mapped_type_ids": [], "attribute": None, "value": None, "quote": sent, "locator": loc, "url": url,
                           "quote_verified": True, "verified_by": "extracted_from_source", "level": "type_level"})
    for e in ev:
        e.pop("_key", None)
        e["quote_sha256"] = C.sha(e.get("quote") or "")
    by_type = {t: collections.Counter(e["kind"] for e in ev if t in e["type_ids"]) for t in types}
    out = {"stage": "p11a_evidence_pool", "created_at": utc_now(), "contains_third_party_text": True, "inference": False,
           "types": types, "names": C.type_names(types), "pairs": pt, "registry": reg,
           "counts": {"by_kind": dict(collections.Counter(e["kind"] for e in ev)), "by_type": {t: dict(v) for t, v in by_type.items()},
                      "quote_verified": {f"{k}:{v}": n for (k, v), n in collections.Counter((e["kind"], e["quote_verified"]) for e in ev).items()},
                      "inventory": dict(inv)},
           "evidence": ev}
    C.write(C.resolve_path("reports/phase11a_evidence_pool.json"), out)
    print(len(ev), "evidence items", out["counts"]["by_kind"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

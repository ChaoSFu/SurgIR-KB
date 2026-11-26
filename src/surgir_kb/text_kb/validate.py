"""Text KB validation (blocking errors vs warnings) and seeded manual-review sample export.

Passing these checks means the build is internally consistent and traceable - NOT that the knowledge has been
expert-reviewed (every card keeps review_status=pending until a human verdict is recorded).
"""
from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import ValidationError

from ..common.core import PROJECT_ROOT, read_jsonl
from .schema import CorpusDoc, FamilyCard, ProductCard, SourceField, TextFact, TypeCard, VariantCard
from .vocabulary import supporting_text_found, to_mm

MARKETING = re.compile(r"\$|\bprice\b|\bin stock\b|\bbuy now\b|\bsale\b|\bdiscount\b|\bbest[- ]selling\b", re.I)


class Checks:
    def __init__(self):
        self.results = {}

    def add(self, name: str, severity: str, violations: list, note: str = ""):
        self.results[name] = {"severity": severity, "status": "pass" if not violations else ("fail" if severity == "error" else "warn"),
                              "n_violations": len(violations), "examples": violations[:10], "note": note}

    @property
    def passed(self) -> bool:
        return all(r["status"] != "fail" for r in self.results.values())


def _load(staging: Path, name: str) -> list[dict]:
    p = staging / name
    return read_jsonl(p) if p.exists() else []


def validate_build(staging: Path, allow_mock: bool = False, images_manifest: Path | None = None) -> dict:
    C = Checks()
    sources = {r["field_id"]: r for r in _load(staging, "sources.jsonl")}
    facts = _load(staging, "source_facts.jsonl")
    cards = {n: _load(staging, f"{n}.jsonl") for n in ("product_cards", "variant_cards", "type_cards", "family_cards")}
    corpus = _load(staging, "retrieval_corpus.jsonl")
    links = _load(staging, "image_text_links.jsonl")
    models = {"product_cards": ProductCard, "variant_cards": VariantCard, "type_cards": TypeCard, "family_cards": FamilyCard}

    bad = []
    for r in sources.values():
        try:
            SourceField.model_validate(r)
        except ValidationError as e:
            bad.append({"file": "sources", "id": r.get("field_id"), "error": str(e)[:200]})
    for r in facts:
        try:
            TextFact.model_validate(r)
        except ValidationError as e:
            bad.append({"file": "source_facts", "id": r.get("fact_id"), "error": str(e)[:200]})
    for n, rows in cards.items():
        for r in rows:
            try:
                models[n].model_validate(r)
            except ValidationError as e:
                bad.append({"file": n, "id": r.get("card_id"), "error": str(e)[:200]})
    for r in corpus:
        try:
            CorpusDoc.model_validate(r)
        except ValidationError as e:
            bad.append({"file": "retrieval_corpus", "id": r.get("document_id"), "error": str(e)[:200]})
    C.add("schema_validity", "error", bad)

    def dups(ids):
        c = Counter(ids)
        return [{"id": k, "count": v} for k, v in c.items() if v > 1]
    C.add("product_id_unique", "error", dups([c["product_id"] for c in cards["product_cards"]]))
    C.add("card_id_unique", "error", dups([c["card_id"] for rows in cards.values() for c in rows]))
    C.add("fact_id_unique", "error", dups([f["fact_id"] for f in facts]))
    C.add("document_id_unique", "error", dups([d["document_id"] for d in corpus]))

    fids = {f["fact_id"] for f in facts}
    missing = []
    for n, rows in cards.items():
        for c in rows:
            for fid in c.get("source_facts" if n == "product_cards" else "supporting_fact_ids", []):
                if fid not in fids:
                    missing.append({"card_id": c["card_id"], "fact_id": fid})
    for d in corpus:
        missing += [{"document_id": d["document_id"], "fact_id": x} for x in d["source_fact_ids"] if x not in fids]
    C.add("referenced_fact_ids_exist", "error", missing)

    unsupported, no_loc, no_src, conv = [], [], [], []
    for f in facts:
        fld = sources.get(f["source_field_id"])
        if fld is None:
            no_src.append({"fact_id": f["fact_id"], "source_field_id": f["source_field_id"]})
            continue
        if not supporting_text_found(f["supporting_text"], fld["text"]):
            unsupported.append({"fact_id": f["fact_id"], "supporting_text": f["supporting_text"][:120]})
        if fld["source_type"] == "pdf" and (not f.get("pdf_filename") or not f.get("page")):
            no_loc.append({"fact_id": f["fact_id"], "issue": "pdf fact without filename/page"})
        if fld["source_type"] == "html" and not f.get("source_url"):
            no_loc.append({"fact_id": f["fact_id"], "issue": "web fact without URL"})
        if f.get("normalized_unit") == "mm" and f.get("original_value") is not None:
            mm = to_mm(f["original_value"], f.get("original_unit"))
            if mm is None or abs(mm - float(f["normalized_value"])) > 0.01:
                conv.append({"fact_id": f["fact_id"], "original": f"{f['original_value']} {f.get('original_unit')}", "normalized": f["normalized_value"]})
    C.add("facts_have_source_field", "error", no_src)
    C.add("supporting_text_in_source", "error", unsupported, "normalised substring of the cited official field")
    C.add("source_location_complete", "error", no_loc)
    C.add("unit_conversion_correct", "error", conv)
    C.add("no_mock_extractions", "error" if not allow_mock else "warning",
          [{"fact_id": f["fact_id"]} for f in facts if ":mock/" in f["extraction_method"] or f["extraction_method"].startswith("llm:mock")],
          "mock LLM output must never enter a release")

    types = {c["card_id"]: c for c in cards["type_cards"]}
    fams = {c["card_id"]: c for c in cards["family_cards"]}
    vars_ = {c["card_id"]: c for c in cards["variant_cards"]}
    name_bad = [{"product_id": c["product_id"], "canonical_type": c["canonical_type"], "type_card": types[c["instrument_type_id"]]["canonical_name"]}
                for c in cards["product_cards"] if c.get("instrument_type_id") in types and c["canonical_type"] != types[c["instrument_type_id"]]["canonical_name"]]
    C.add("name_normalisation_consistent", "error", name_bad)
    alias_owner = defaultdict(set)
    for t in cards["type_cards"]:
        for a in [t["canonical_name"]] + t["aliases"]:
            alias_owner[a.lower()].add(t["card_id"])
    C.add("alias_unique_across_types", "warning", [{"alias": a, "types": sorted(v)} for a, v in alias_owner.items() if len(v) > 1])

    over = []
    fact_by = {f["fact_id"]: f for f in facts}
    for t in cards["type_cards"]:
        for s in t["common_attributes"]:
            if s["status"] != "type_common" or len(s["manufacturers"]) < 2 or s["n_products_conflicting"]:
                over.append({"type": t["card_id"], "attribute": s["attribute"], "manufacturers": s["manufacturers"]})
        for st in t["type_statements"]:
            if fact_by.get(st["fact_id"], {}).get("scope") != "type_statement":
                over.append({"type": t["card_id"], "fact_id": st["fact_id"], "issue": "type statement from a product-scoped fact"})
    C.add("no_type_level_overgeneralisation", "error", over, "type_common needs >= 2 manufacturers and no dissenting product")

    hier = []
    for c in cards["product_cards"]:
        if c.get("variant_id") and c["variant_id"] not in vars_:
            hier.append({"product": c["card_id"], "missing_variant": c["variant_id"]})
        if c.get("instrument_type_id") and c["instrument_type_id"] not in types:
            hier.append({"product": c["card_id"], "missing_type": c["instrument_type_id"]})
    for v in cards["variant_cards"]:
        if v["instrument_type_id"] not in types:
            hier.append({"variant": v["card_id"], "missing_type": v["instrument_type_id"]})
    for t in cards["type_cards"]:
        if t["family_id"] not in fams:
            hier.append({"type": t["card_id"], "missing_family": t["family_id"]})
    C.add("hierarchy_links_complete", "error", hier)

    C.add("type_cards_without_attributes", "warning",
          [{"type": t["card_id"]} for t in cards["type_cards"] if not (t["common_attributes"] or t["variable_attributes"] or t["manufacturer_specific_attributes"])])
    C.add("product_cards_without_facts", "warning", [{"product": c["card_id"]} for c in cards["product_cards"] if not c["source_facts"]])
    texts = defaultdict(list)
    for d in corpus:
        if d["card_type"] == "instrument_type":
            texts[d["text"]].append(d["card_id"])
    C.add("duplicate_type_retrieval_text", "warning", [{"cards": v} for v in texts.values() if len(v) > 1])
    C.add("retrieval_text_present", "error", [{"document_id": d["document_id"]} for d in corpus if not d["text"].strip()])
    C.add("no_marketing_or_price_text", "warning", [{"document_id": d["document_id"]} for d in corpus if MARKETING.search(d["text"])])

    known_imgs = None
    if images_manifest and images_manifest.exists():
        known_imgs = {r["image_id"] for r in read_jsonl(images_manifest)}
    pids = {c["product_id"] for c in cards["product_cards"]}
    il = [{"link": l["link_id"], "issue": "unknown product"} for l in links if l["product_id"] not in pids]
    if known_imgs is not None:
        il += [{"link": l["link_id"], "issue": "unknown image"} for l in links if l["reference_image_id"] not in known_imgs]
    all_cards = set(types) | set(fams) | set(vars_) | {c["card_id"] for c in cards["product_cards"]}
    il += [{"link": l["link_id"], "issue": f"unknown card {x}"} for l in links for x in l["text_card_ids"] if x not in all_cards]
    C.add("image_text_links_complete", "error", il)
    conflicts = _load(staging, "unresolved_conflicts.jsonl")
    C.add("unresolved_conflicts", "warning", conflicts, "kept with all source facts; need human adjudication")
    stats = {"sources": len(sources), "facts": len(facts), "facts_by_method": dict(Counter(f["extraction_method"].split(":")[0] for f in facts)),
             **{n: len(r) for n, r in cards.items()}, "corpus_docs": len(corpus), "image_text_links": len(links), "unresolved_conflicts": len(conflicts),
             "review_queue": len(_load(staging, "review_queue.jsonl"))}
    return {"passed": C.passed, "checks": C.results, "stats": stats,
            "note": "Automatic validation proves internal consistency and source traceability only; it is not an expert review."}


def review_samples(staging: Path, out_csv: Path, n: int = 60, seed: int = 42, kb_root: Path = PROJECT_ROOT) -> int:
    rng = random.Random(seed)
    facts = _load(staging, "source_facts.jsonl")
    types = _load(staging, "type_cards.jsonl")
    conflicts = _load(staging, "unresolved_conflicts.jsonl")
    top_types = {t["card_id"] for t in sorted(types, key=lambda t: -len(t["product_ids"]))[:10]}
    confus = set()
    vc = kb_root / "data/processed/vision/visual_confusables.jsonl"
    if vc.exists():
        for r in read_jsonl(vc):
            confus |= {"type." + r["type_a"].split(":", 1)[1], "type." + r["type_b"].split(":", 1)[1]}
    def src(f):
        return f"{f['pdf_filename']} p.{f['page']}" if f.get("pdf_filename") else (f.get("source_url") or "")
    strata = {
        "high_frequency_type": [("type_summary", t, s) for t in types if t["card_id"] in top_types for s in t["common_attributes"] + t["variable_attributes"]],
        "confusable_type": [("type_summary", t, s) for t in types if t["card_id"] in confus for s in t["common_attributes"] + t["manufacturer_specific_attributes"]],
        "numeric_spec": [("fact", f, None) for f in facts if f.get("normalized_unit") == "mm" or f["attribute"] in ("prong_count", "angle", "tip_width")],
        "cross_brand_type_fact": [("type_summary", t, s) for t in types for s in t["common_attributes"] if len(s["manufacturers"]) >= 2],
        "conflict": [("conflict", c, None) for c in conflicts],
        "llm_fact": [("fact", f, None) for f in facts if f["extraction_method"].startswith("llm:")],
        "semantic_rule_fact": [("fact", f, None) for f in facts if f["verification"].get("value_in_support") is False],
    }
    strata = {k: v for k, v in strata.items() if v}
    per = max(1, n // max(1, len(strata)))
    rows = []
    for name, items in strata.items():
        for kind, obj, s in rng.sample(items, min(per, len(items))):
            if kind == "fact":
                rows.append({"stratum": name, "item_type": "fact", "item_id": obj["fact_id"], "product_or_type": obj["product_id"],
                             "attribute": obj["attribute"], "value": obj["value"], "evidence": obj["supporting_text"][:300], "source": src(obj)})
            elif kind == "type_summary":
                rows.append({"stratum": name, "item_type": f"type_{s['status']}", "item_id": f"{obj['card_id']}#{s['attribute']}",
                             "product_or_type": obj["canonical_name"], "attribute": s["attribute"], "value": s["values"],
                             "evidence": f"{s['n_products_supporting']}/{s['n_products_known']} documenting products, manufacturers {s['manufacturers']}",
                             "source": f"{len(s['supporting_fact_ids'])} facts"})
            else:
                rows.append({"stratum": name, "item_type": "conflict", "item_id": obj["conflict_id"], "product_or_type": obj.get("product_id") or obj.get("instrument_type_id"),
                             "attribute": obj["attribute"], "value": [v["value"] for v in obj["values"]], "evidence": obj.get("note", ""), "source": ""})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["sample_id", "stratum", "item_type", "item_id", "product_or_type", "attribute", "value", "evidence",
                                           "source", "reviewer_verdict", "reviewer_note"])
        w.writeheader()
        for i, r in enumerate(rows, 1):
            w.writerow({"sample_id": f"s{i:03d}", **r, "reviewer_verdict": "", "reviewer_note": ""})
    return len(rows)

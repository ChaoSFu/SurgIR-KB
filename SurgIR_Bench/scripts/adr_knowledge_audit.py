#!/usr/bin/env python3
"""ADR Step 1 audit: can the KB support discriminative evidence? (evaluation side: reads the GT class -> KB type mapping)

  python scripts/adr_knowledge_audit.py

Reads the Discriminative Evidence Index (knowledge/adr_v1), the KB sources it was built from, the frozen plans and the
assistant spot check of reference images (reports/adr_spotcheck/, optional). Writes a statistics-only report
(docs/adr_knowledge_audit_dev_v2.md: no SKU numbers, no catalogue text, no images) and a local review checklist
(reports/adr_knowledge_review.csv: every usable index record of a benchmark-mapped type and every reference image used
by a plan, for a person to check). Nothing is changed in the KB or the index.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.adr.index import compat_pairs, incompatible_sets  # noqa: E402
from surgir_bench.common import ENV_OVERRIDES, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/adr_v1.yaml")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--plans-dir", default="results/ADR/dev_v2/plans")
    ap.add_argument("--spotcheck", default="reports/adr_spotcheck/assistant_review_sample30.json")
    ap.add_argument("--out", default="docs/adr_knowledge_audit_dev_v2.md")
    ap.add_argument("--review-csv", default="reports/adr_knowledge_review.csv")
    a = ap.parse_args()
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    cfg = load_yaml(resolve_path(a.config))
    cp = compat_pairs(cfg)
    kb = resolve_path(a.kb_root)
    idx_dir = resolve_path(cfg["index"]["out_dir"])
    man = read_json(idx_dir / "manifest.json")
    recs = read_jsonl(idx_dir / "evidence_index.jsonl")
    links = read_jsonl(idx_dir / "reference_links.jsonl")
    by = {r["index_id"]: r for r in recs}
    attrs = list(cfg["index"]["attributes"])
    gallery = {r["type_id"] for r in read_jsonl(resolve_path(a.fineg_kb) / "representatives.jsonl")}
    names = {d["type_id"]: d.get("canonical_name", d["type_id"]) for d in read_jsonl(resolve_path(a.fineg_kb) / "descriptions.jsonl")}
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    dev = read_json(resolve_path("benchmark/splits/dev_v2_seed42.json"))["sample_ids"]
    cmap = gt_class_to_kb_type([gt_all[s] for s in dev], kb)
    mapped = sorted({t for t in cmap.values() if t})
    types_all = sorted({r["instrument_type_id"] for r in recs})

    # sources
    facts = read_jsonl(kb / "data/processed/facts.jsonl")
    pcards = read_jsonl(kb / "data/knowledge_cards/part_visual_cards.jsonl")
    cards = read_jsonl(kb / "data/knowledge_cards/instrument_type_cards.jsonl")
    in_cards = {p for c in cards for p in c.get("product_ids") or []}
    sf_path = kb / "data/text_knowledge/source_facts.jsonl"
    n_sf = sum(1 for _ in open(sf_path, encoding="utf-8")) if sf_path.exists() else None
    reg_facts = [f for f in facts if f["attribute"] in attrs]

    def chain(types):
        rows = [r for r in recs if r["instrument_type_id"] in types]
        usable = [r for r in rows if r["can_support"]]
        return {"types": len(types), "with_usable_attribute": len({r["instrument_type_id"] for r in usable}),
                "with_usable_attribute_and_image": len({r["instrument_type_id"] for r in usable if r["reference_image_ids"]}),
                "with_refutable_attribute": len({r["instrument_type_id"] for r in usable if r["can_refute"]}),
                "usable_records": len(usable), "mean_usable_attributes_per_type": round(len(usable) / max(1, len(types)), 2)}

    # within-family discriminability among the benchmark-mapped types
    fam_of = {r["instrument_type_id"]: r["family"] for r in recs}
    fam_pairs = defaultdict(lambda: [0, 0])
    no_diff = []
    for i, t in enumerate(mapped):
        for u in mapped[i + 1:]:
            if fam_of.get(t) != fam_of.get(u):
                continue
            ok = any(by[f"{t}|{x}"]["can_support"] and by[f"{u}|{x}"]["can_support"]
                     and incompatible_sets(x, by[f"{t}|{x}"]["attribute_values"], by[f"{u}|{x}"]["attribute_values"], cp) for x in attrs)
            fam_pairs[fam_of[t]][0] += ok
            fam_pairs[fam_of[t]][1] += 1
            if not ok:
                no_diff.append((names.get(t, t), names.get(u, u)))

    # references used by the plans
    used = defaultdict(lambda: {"variants": set(), "n": 0})
    pdir = resolve_path(a.plans_dir)
    for v in ("A1", "A2", "A3"):
        f = pdir / f"plans_{v}.jsonl"
        if not f.exists():
            continue
        for p in read_jsonl(f):
            for s in p["selected"]:
                for e in s["evidence"]:
                    if e.get("file"):
                        k = (e["image_id"], s["attribute"], e["value"], e["tier"], e["image_type_id"])
                        used[k]["variants"].add(v)
                        used[k]["n"] += 1
    spot = read_json(resolve_path(a.spotcheck)) if resolve_path(a.spotcheck).exists() else None
    fine = set(cfg["index"]["images"]["fine_detail_attributes"])
    sc = None
    if spot:
        j = list(spot["judgements"].values())
        sc = {"n": len(j), "overall": dict(Counter(x[1] for x in j)),
              "whole_view_attributes": dict(Counter(x[1] for x in j if x[0] not in fine)),
              "fine_detail_attributes": dict(Counter(x[1] for x in j if x[0] in fine))}

    # review checklist (local only: contains product-level identifiers)
    rc = resolve_path(a.review_csv)
    rc.parent.mkdir(parents=True, exist_ok=True)
    with open(rc, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["item", "instrument_type", "attribute", "values", "scope", "can_refute", "n_products_documented", "n_products_type",
                    "manufacturers", "image_id", "image_tier", "used_by_plans", "check"])
        for r in recs:
            if r["instrument_type_id"] in mapped and r["can_support"]:
                w.writerow(["knowledge", names.get(r["instrument_type_id"], r["instrument_type_id"]), r["attribute_name"], "|".join(r["attribute_values"]),
                            r["attribute_scope"], r["can_refute"], r["n_products_documented"], r["n_products_type"], r["n_manufacturers_documented"],
                            "", "", "", "is the value correct for the type as a whole?"])
        for (img, attr, val, tier, t), u in sorted(used.items()):
            w.writerow(["reference_image", names.get(t, t), attr, val, by[f"{t}|{attr}"]["attribute_scope"], "", "", "", "", img, tier,
                        "+".join(sorted(u["variants"])), "does the image visibly show this value?"])

    scopes = Counter(r["attribute_scope"] for r in recs)
    per_attr = {x: Counter(r["attribute_scope"] for r in recs if r["attribute_name"] == x) for x in attrs}
    lst = Counter(x["status"] for x in links)
    tiers = Counter(x["tier"] for x in links if x["status"] == "usable_pending_review")
    L = ["# ADR knowledge audit (Step 1): can SurgIR-KB supply discriminative attributes and visual evidence?", "",
         "Statistics only: no catalogue text, no product numbers, no images. The full checklist for a person to review is local "
         f"(`{rel_to_bench(rc)}`). Generated by `scripts/adr_knowledge_audit.py` from the index `knowledge/adr_v1` "
         f"(content hash {man['content_hash'][:12]}); nothing in the KB was changed.", "",
         "## 1. Sources and their review status", "",
         "| source | records | status |", "|---|---:|---|",
         f"| instrument type cards | {len(cards)} | {dict(Counter(c['review_status'] for c in cards))} |",
         f"| product facts (all attributes) | {len(facts)} | scope {dict(Counter(f['scope'] for f in facts))}; {dict(Counter(f['evidence_status'] for f in facts))}; all `auto_extracted_unreviewed` |",
         f"| product facts on the {len(attrs)} registry attributes | {len(reg_facts)} | {dict(Counter(f['evidence_status'] for f in reg_facts))} |",
         f"| products with facts but no type card | {len({f['product_id'] for f in facts} - in_cards)} | not mapped to a type, not used |",
         f"| part visual cards (official working-end close-ups) | {len(pcards)} | image role {dict(Counter(c['review_status'] for c in pcards))}; attribute visibility never checked |",
         f"| text-KB source facts | {n_sf} | all pending review; not used by the index (it uses the product facts above) |", "",
         "The type cards' `common_attributes` mean \"identical in every product that documents it\", not \"documented for every product\".",
         "", "## 2. Knowledge chain: type -> attribute -> value -> fact -> reference image", "",
         "| type set | types | with a usable attribute | ... and a reference image | with a refuting attribute | usable records | per type |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for lab, ts in (("all KB type cards", types_all), ("94 gallery types", sorted(gallery)), ("types of the 47 dev_v2 / test_v2 classes (mapped from dev_v2 GT only)", mapped)):
        c = chain(set(ts))
        L.append(f"| {lab} | {c['types']} | {c['with_usable_attribute']} | {c['with_usable_attribute_and_image']} | {c['with_refutable_attribute']} | "
                 f"{c['usable_records']} | {c['mean_usable_attributes_per_type']} |")
    L += ["", "Usable = scope type_common, type_typical or variant. Refuting = documented by >= 2 products from >= 2 manufacturers.", "",
          "## 3. Scope of the (type, attribute) knowledge", "", f"* all {len(recs)} records: {dict(scopes)}", "",
          "| attribute | type_common | type_typical | variant | sku_specific | conflict |", "|---|---:|---:|---:|---:|---:|"]
    for x in attrs:
        c = per_attr[x]
        L.append(f"| {x} | {c['type_common']} | {c['type_typical']} | {c['variant']} | {c['sku_specific']} | {c['conflict']} |")
    L += ["", "* sku_specific (one product) never supports or refutes a type; conflict = a product documents incompatible values.",
          "* Not in the registry: absolute dimensions (need a metric scale), presence-only flags (toothed, fenestrated, tying platform: the KB "
          "documents only \"present\", so absence can never be told from missing documentation), materials.", "",
          "## 4. Reference images", "",
          f"* links considered: {len(links)}; status {dict(lst)}; usable links by tier {dict(tiers)}",
          f"* distinct (image, attribute) references used by the A1-A3 plans: {len(used)}",
          "* Every usable link only means: the image is an official image of a product that documents the value, and the part shown fits the "
          "attribute. Whether the value is visible in the image was never checked by the KB build."]
    if sc:
        L += [f"* Assistant visual spot check of {sc['n']} randomly drawn plan references (Claude, not an expert; "
              f"`reports/adr_spotcheck/`): overall {sc['overall']}; whole-instrument attributes {sc['whole_view_attributes']}; "
              f"fine-detail attributes {sc['fine_detail_attributes']}.",
              "* So whole-instrument references (curvature, ratchet, ring handles, working end) mostly show their value, while fine-detail "
              "references (jaw surface, serration pattern, teeth, tip profile) mostly do not: side-profile drawings or scissor close-ups where "
              "the feature cannot be seen. These links need a person's review before they are trusted as visual evidence."]
    L += ["", "## 5. Can the KB separate confusable benchmark types?", "",
          "Pairs of dev_v2-mapped KB types in the same family with at least one attribute whose usable values clearly differ:", "",
          "| family | separable pairs |", "|---|---:|"]
    for f, x in sorted(fam_pairs.items()):
        L.append(f"| {f} | {x[0]} / {x[1]} |")
    L += ["", "Same-family pairs with no usable difference: " + "; ".join(f"{t} / {u}" for t, u in no_diff[:40]) + (" ..." if len(no_diff) > 40 else "")]
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"written: {rel_to_bench(out)}; review checklist (local): {rel_to_bench(rc)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

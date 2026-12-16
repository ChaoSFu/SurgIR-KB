#!/usr/bin/env python3
"""Phase 11A Stage C (knowledge coverage) and taxonomy-validity checks (no inference, no accuracy of any model).

  python scripts/phase11a_coverage.py      # after phase11a_build_kb.py
  -> reports/phase11a_coverage.json (local)

Knowledge coverage only: a pair / item is "knowledge-supported" when its card has at least one attribute in NEEDS_HUMAN_REVIEW
or VERIFIED. Image visibility of the attributes is NOT assessed here (human Stage E). The 117 Phase 10B.9 items are read from the
local 10B.9 key for their candidate pair only (the item answer is not used by any page).
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a_common as C  # noqa: E402
from surgir_bench.common import sha256_file, utc_now  # noqa: E402

VARIANTS = {"Adson-DeBakey": r"adson[- ]?debakey", "Adson-Baby": r"adson[- ]baby", "Kelly-Rankin": r"kelly[- ]rankin",
            "Kocher goitre / thyroid forceps": r"kocher.*(goitre|goiter|thyroid)|(goitre|goiter|thyroid).*kocher",
            "Ochsner thread forceps": r"ochsner.*thread|thread.*ochsner|ligature.*ochsner", "Collin dressing forceps": r"\bcollin\b",
            "Lister dressing forceps": r"\blister\b", "Waugh dressing forceps": r"\bwaugh\b"}
OK = ("NEEDS_HUMAN_REVIEW", "VERIFIED")


def main() -> int:
    c = C.cfg()
    cards = C.read_jsonl(C.resolve_path("reports/phase11a_contrastive_kb_full.jsonl"))
    from surgir_bench.bp1 import taxonomy as bp1tax
    T = bp1tax.load(C.resolve_path("benchmark/phase1_taxonomy_v1.json"))
    ev = T["eval_type"]
    # ---- per pair
    pairs = {}
    for x in cards:
        A = x["discriminative_attributes"]
        st = collections.Counter(a["review_status"] for a in A)
        ok = [a for a in A if a["review_status"] in OK]
        lv = collections.Counter(lv for a in ok for s in ("a", "b") for lv in a["checks"][s]["levels"])
        pairs[x["pair_id"]] = {"candidates": [x["candidate_a"], x["candidate_b"]], "flag": x["flag"], "priority": x["priority"],
                               "pair_status": x["pair_status"], "attributes_total": len(A), "attributes_by_status": dict(st),
                               "candidate_attributes": len(ok), "candidate_attribute_names": [a["attribute_name"] for a in ok],
                               "with_contrastive_evidence": sum(1 for a in ok if a["checks"]["contrastive"]["supporting"]),
                               "two_sided_type_level": sum(1 for a in ok if "type_level" in a["checks"]["a"]["levels"] and "type_level" in a["checks"]["b"]["levels"]),
                               "independent_sources_min_side": min([min(len(a["checks"]["a"]["independent_sources"]), len(a["checks"]["b"]["independent_sources"])) for a in ok], default=0),
                               "llm_only_side": sum(1 for a in ok if a["checks"]["a"]["llm_only"] or a["checks"]["b"]["llm_only"]),
                               "absence_not_stated": sum(1 for a in ok if a["evidence_gap"] == "absence_not_stated"),
                               "visual_attributes": sum(1 for a in A if a["review_status"] != "NON_VISUAL"),
                               "evidence_levels_of_candidates": dict(lv), "source_gaps": x["source_gaps"]}
    allA = [a for x in cards for a in x["discriminative_attributes"]]
    okA = [a for a in allA if a["review_status"] in OK]
    # ---- 117 frozen items (candidate pair only)
    key_p = C.resolve_path(c["items"]["key"]["path"])
    K = C.read_json(key_p)["items"]
    pair_of = {}
    for pid, p in C.pair_types(c).items():
        pair_of[frozenset((p["eval_a"], p["eval_b"]))] = pid
    items = collections.defaultdict(lambda: {"items": 0, "unique_images": set(), "splits": collections.Counter(), "gt_side": collections.Counter()})
    unmapped = []
    for iid, k in K.items():
        pid = pair_of.get(frozenset(k["candidates"].values()))
        if not pid:
            unmapped.append(iid)
            continue
        r = items[pid]
        r["items"] += 1
        r["unique_images"].add(k["top_sha256"])
        r["splits"][k["split"]] += 1
        r["gt_side"]["a" if k["gt_eval_type"] == C.pair_types(c)[pid]["eval_a"] else "b"] += 1      # class balance for the pilot plan
    item_tab = {pid: {"items": v["items"], "unique_images": len(v["unique_images"]), "splits": dict(v["splits"]), "gt_side": dict(v["gt_side"]),
                      "knowledge_supported": pairs[pid]["pair_status"] in OK} for pid, v in items.items()}
    supported_items = sum(v["items"] for v in item_tab.values() if v["knowledge_supported"])
    all_imgs = {k["top_sha256"] for k in K.values()}
    sup_imgs = {k["top_sha256"] for iid, k in K.items() if (pid := pair_of.get(frozenset(k["candidates"].values()))) and pairs[pid]["pair_status"] in OK}
    # ---- taxonomy validity: named variants in KB v1 products and FineG references
    prods = C.read_jsonl(C.resolve_path(c["sources"]["kb_v1_products"]))
    refs = C.read_json(C.resolve_path("reports/phase10b9_reference_audit.json"))["references"]
    cited_facts = {f for x in cards for a in x["discriminative_attributes"] for s in a["supporting_evidence"].values() for e in s for f in (e.get("fact_ids") or [])}
    tv = {}
    for name, pat in VARIANTS.items():
        rx = re.compile(pat, re.I)
        ps = [p for p in prods if rx.search(p.get("original_name") or "")]
        types = collections.Counter(p.get("canonical_type_id") for p in ps)
        rr = [r["rid"] for r in refs if any(rx.search(q.get("original_name") or "") for q in r["products"])]
        tv[name] = {"products": len(ps), "kb_types": dict(types), "eval_types": dict(collections.Counter(ev.get(t, t) for t in types.elements() if t)),
                    "fineg_references": rr, "examples": [p.get("original_name") for p in ps[:3]],
                    "cited_by_cards": any(any(f.startswith("fact:" + p["product_id"] + ":") for f in cited_facts) for p in ps)}
    merged = {t: e for t, e in ev.items() if str(e).startswith("merged:")}
    out = {"stage": "p11a_coverage", "created_at": utc_now(), "model_accuracy_used": False, "image_visibility_assessed": False,
           "pairs": pairs,
           "summary": {"pairs": len(cards), "pairs_with_candidate_knowledge": sum(1 for p in pairs.values() if p["pair_status"] in OK),
                       "pairs_without_knowledge": [k for k, p in pairs.items() if p["pair_status"] not in OK],
                       "attributes_total": len(allA), "attributes_by_status": dict(collections.Counter(a["review_status"] for a in allA)),
                       "candidate_attributes": len(okA),
                       "candidate_with_contrastive_evidence": sum(1 for a in okA if a["checks"]["contrastive"]["supporting"]),
                       "candidate_two_sided_type_level": sum(1 for a in okA if "type_level" in a["checks"]["a"]["levels"] and "type_level" in a["checks"]["b"]["levels"]),
                       "candidate_with_absence_not_stated": sum(1 for a in okA if a["evidence_gap"] == "absence_not_stated"),
                       "candidate_llm_only_side": sum(1 for a in okA if a["checks"]["a"]["llm_only"] or a["checks"]["b"]["llm_only"]),
                       "visual_share_all": round(sum(1 for a in allA if a["review_status"] != "NON_VISUAL") / max(1, len(allA)), 4),
                       "verified": sum(1 for a in allA if a["review_status"] == "VERIFIED")},
           "items": {"key_sha256": sha256_file(key_p), "n_items": len(K), "n_unique_images": len(all_imgs), "unmapped_items": unmapped,
                     "per_pair": item_tab, "knowledge_supported_items": supported_items, "knowledge_supported_unique_images": len(sup_imgs),
                     "priority_pairs": {pid: item_tab.get(pid) for pid, p in C.pair_types(c).items() if p["priority"]}},
           "taxonomy_validity": {"named_variants": tv, "merged_eval_types": merged}}
    C.write(C.resolve_path("reports/phase11a_coverage.json"), out)
    print(out["summary"])
    print("items supported", supported_items, "/", len(K), "unique images", len(sup_imgs), "/", len(all_imgs))
    return 0


if __name__ == "__main__":
    sys.exit(main())

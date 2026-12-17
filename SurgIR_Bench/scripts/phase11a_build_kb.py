#!/usr/bin/env python3
"""Phase 11A Stage B: build the contrastive knowledge cards from the draft and the evidence pool (rule-based statuses).

  python scripts/phase11a_build_kb.py
  -> reports/phase11a_contrastive_kb_full.jsonl (local, with source text), ../reports/phase11a_contrastive_kb.jsonl (committed,
     no third-party text: source ids, locators, quote sha256), reports/phase11a_kb_build.json (local checks)

The draft (configs/phase11a_contrastive_draft.yaml) may only cite evidence ids of the pool. Statuses follow protocol 3.5:
VERIFIED is never assigned here (human review only).
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a_common as C  # noqa: E402
from surgir_bench.common import sha256_file, utc_now  # noqa: E402

PRODUCT_LEVEL_KINDS = {"kb1_product", "kb1_disc_card", "attr_index"}
PRODUCT_SCOPES = {"product", "product_specific", "sku_specific"}


def supports(e: dict, types: list[str], pats: dict) -> bool:
    """Evidence e supports a claim about one of `types`: quote verified, and the type is mapped or named in the quote."""
    if not e or not e.get("quote_verified"):
        return False
    if e["kind"] in PRODUCT_LEVEL_KINDS | {"kb1_type_statement"}:
        return bool(set(e["type_ids"]) & set(types))
    if set(e.get("mapped_type_ids") or []) & set(types):
        return True
    q = C.norm(e.get("quote") or "")
    return any(pats[t].search(q) for t in types if t in pats)


def level(e: dict) -> str:
    if e["kind"] == "edu_contrast":
        return "contrastive"
    if e["kind"] in PRODUCT_LEVEL_KINDS or (e.get("scope") in PRODUCT_SCOPES):
        return "product_level"
    if e.get("scope") == "variant_specific":
        return "variant_dependent"
    return "type_level"


def side_check(ids: list[str], types: list[str], pool: dict, pats: dict) -> dict:
    ok = [pool[i] for i in ids if i in pool and supports(pool[i], types, pats)]
    return {"cited": len(ids), "missing": [i for i in ids if i not in pool], "supporting": [e["ev_id"] for e in ok],
            "rejected": [i for i in ids if i in pool and pool[i]["ev_id"] not in {e["ev_id"] for e in ok}],
            "levels": sorted({level(e) for e in ok}), "independent_sources": sorted({e["source_id"] for e in ok}),
            "llm_only": bool(ok) and all(e.get("method") == "llm" for e in ok)}


def merged_member_problem(members: dict) -> str | None:
    """A merged evaluation type is supported only if every KB member has its own non-product-level evidence (protocol 3.6)."""
    bad = [t for t, m in members.items() if not m["supporting"]]
    if bad:
        return "merged evaluation type: no supporting evidence for " + ", ".join(bad)
    weak = [t for t, m in members.items() if set(m["levels"]) <= {"product_level"}]
    if weak:
        return "merged evaluation type: product-level evidence only for " + ", ".join(weak)
    return None


def attr_status(d: dict, sa: dict, sb: dict, contrast: dict) -> tuple[str, list[str]]:
    """Protocol 3.5 rules (automatic part)."""
    why = []
    if d.get("non_visual"):
        return "NON_VISUAL", ["not observable in a TopCam image"]
    if d.get("conflicting"):
        return "CONFLICTING_EVIDENCE", [d.get("conflict_note", "sources disagree")]
    has_contrast = bool(contrast["supporting"])
    if not (sa["supporting"] or has_contrast) or not (sb["supporting"] or has_contrast):
        return "NO_VALID_KNOWLEDGE", ["one-sided: a candidate has no supporting evidence"]
    for s, name in ((sa, "A"), (sb, "B")):
        if not has_contrast and s["levels"] and set(s["levels"]) <= {"product_level"}:
            why.append(f"side {name}: product-level evidence only")
    if why or d.get("variant_dependent"):
        return "VARIANT_DEPENDENT", why + ([d.get("variant_note", "declared variant-dependent")] if d.get("variant_dependent") else [])
    if not has_contrast and not ({"type_level"} & (set(sa["levels"]) | set(sb["levels"]))):
        return "VARIANT_DEPENDENT", ["no type-level or contrastive evidence"]
    return "NEEDS_HUMAN_REVIEW", ["automatic checks passed; human source review required"]


def evidence_view(e: dict, full: bool) -> dict:
    keep = {k: e.get(k) for k in ("ev_id", "kind", "source_id", "source_type", "method", "locator", "url", "attribute", "value", "scope",
                                  "quote_verified", "verified_by", "quote_sha256", "fact_ids", "n_products_documented", "n_products_type")}
    keep["level"] = level(e)
    keep["quote_chars"] = len(e.get("quote") or "")
    if full:
        keep["quote"] = e.get("quote")
    elif e["kind"] in ("edu_fact", "edu_contrast", "text_mention"):
        keep["value"] = None                       # extracted free-text values can repeat the source wording
        keep["value_withheld"] = True
    return keep


def build(draft: dict, pool: dict, c: dict, pats: dict, full: bool) -> list[dict]:
    pt = C.pair_types(c)
    names = C.type_names(C.all_types(c))
    cards = []
    for pid, p in pt.items():
        dp = draft["pairs"].get(pid) or {}
        cited = set()

        def ev_list(ids):
            cited.update(ids)
            return [evidence_view(pool[i], full) for i in ids if i in pool]

        attrs = []
        for d in dp.get("discriminative", []):
            ea, eb, ec = d.get("evidence_a", []), d.get("evidence_b", []), d.get("contrastive_evidence", [])
            if isinstance(eb, dict):                      # merged evaluation type: evidence per member
                members = {t: side_check(ids, [t], pool, pats) for t, ids in eb.items()}
                sb = {"cited": sum(m["cited"] for m in members.values()), "missing": [x for m in members.values() for x in m["missing"]],
                      "supporting": [x for m in members.values() for x in m["supporting"]], "rejected": [x for m in members.values() for x in m["rejected"]],
                      "levels": sorted({lv for m in members.values() for lv in m["levels"]}),
                      "independent_sources": sorted({s for m in members.values() for s in m["independent_sources"]}),
                      "llm_only": all(m["llm_only"] for m in members.values()), "members": members}
                weak = merged_member_problem(members)
                if weak:
                    d = {**d, "variant_dependent": True, "variant_note": weak}
                eb_ids = [x for ids in eb.values() for x in ids]
            else:
                sb = side_check(eb, pt[pid]["b"], pool, pats)
                eb_ids = eb
            sa = side_check(ea, pt[pid]["a"], pool, pats)
            sc = side_check(ec, pt[pid]["a"] + pt[pid]["b"], pool, pats)
            st, why = attr_status(d, sa, sb, sc)
            attrs.append({"attribute_id": f"{pid}.{d['attribute']}", "attribute_name": d["attribute"], "label": d.get("label"),
                          "candidate_a_expected_value": d.get("a_value"), "candidate_b_expected_value": d.get("b_value"),
                          "visual_region": d.get("visual_region"), "required_viewpoint": d.get("required_viewpoint"),
                          "observability_conditions": d.get("observability_conditions", []), "verification_question": d.get("verification_question"),
                          "allowed_observed_values": d.get("allowed_observed_values", []), "value_to_candidate": d.get("value_to_candidate", {}),
                          "unknown_conditions": d.get("unknown_conditions", []), "variant_exceptions": d.get("variant_exceptions", []),
                          "evidence_gap": d.get("evidence_gap", "none"), "type_level_validity": d.get("type_level_validity"),
                          "notes": d.get("notes"),
                          "source_ids": sorted(set(sa["independent_sources"]) | set(sb["independent_sources"]) | set(sc["independent_sources"])),
                          "supporting_evidence": {"a": ev_list(ea), "b": ev_list(eb_ids), "contrastive": ev_list(ec)},
                          "checks": {"a": sa, "b": sb, "contrastive": sc},
                          "auto_status": st, "auto_status_reasons": why, "review_status": st, "reviewer": None, "review_method": None})
        shared = [{"attribute_name": s["attribute"], "value": s.get("value"), "note": s.get("note"),
                   "supporting_evidence": {"a": ev_list(s.get("evidence_a", [])), "b": ev_list(s.get("evidence_b", []))}} for s in dp.get("shared", [])]
        other = {k: [{**x, "supporting_evidence": ev_list(x.get("evidence", []))} for x in dp.get(k, [])]
                 for k in ("non_visual_attributes", "variant_dependent_attributes", "unknown_or_conflicting_attributes")}
        ok = [a for a in attrs if a["review_status"] in ("NEEDS_HUMAN_REVIEW", "VERIFIED")]
        cards.append({"schema": "phase11a-contrastive-card/v1", "pair_id": pid, "candidate_a": pt[pid]["eval_a"], "candidate_b": pt[pid]["eval_b"],
                      "candidate_a_kb_types": pt[pid]["a"], "candidate_b_kb_types": pt[pid]["b"], "flag": pt[pid]["flag"], "priority": pt[pid]["priority"],
                      "candidate_definitions": {k: {"kb_name": [names.get(t, {}).get("name") for t in pt[pid][k]], "text": (dp.get("definitions") or {}).get(k, {}).get("text"),
                                                    "supporting_evidence": ev_list((dp.get("definitions") or {}).get(k, {}).get("evidence", []))} for k in ("a", "b")},
                      "evaluation_type_mapping": dp.get("evaluation_type_mapping") or {"a": pt[pid]["eval_a"], "b": pt[pid]["eval_b"]},
                      "taxonomy_notes": dp.get("taxonomy_notes", []), "shared_attributes": shared, "discriminative_attributes": attrs, **other,
                      "source_gaps": dp.get("source_gaps", []),
                      "pair_status": "NEEDS_HUMAN_REVIEW" if ok else "NO_VALID_KNOWLEDGE", "n_candidate_attributes": len(ok),
                      "review_status": "NEEDS_HUMAN_REVIEW" if ok else "NO_VALID_KNOWLEDGE", "reviewer": None,
                      "generated_by": "assistant draft from the evidence pool (not expert-verified)", "built_at": utc_now(),
                      "unknown_evidence_ids": sorted(cited - set(pool))})
    return cards


def main() -> int:
    c = C.cfg()
    pool_path = C.resolve_path("reports/phase11a_evidence_pool.json")
    P = C.read_json(pool_path)
    pool = {e["ev_id"]: e for e in P["evidence"]}
    pats = C.type_patterns(C.all_types(c))
    draft_path = C.resolve_path(C.DRAFT)
    draft = C.load_yaml(draft_path)
    full = build(draft, pool, c, pats, full=True)
    public = build(draft, pool, c, pats, full=False)
    bad = [(x["pair_id"], x["unknown_evidence_ids"]) for x in full if x["unknown_evidence_ids"]]
    if bad:
        raise SystemExit(f"draft cites evidence ids that are not in the pool: {bad}")
    if any("quote" in e for card in public for a in card["discriminative_attributes"] for side in a["supporting_evidence"].values() for e in side):
        raise SystemExit("public KB would contain source text")
    C.write_jsonl(C.resolve_path("reports/phase11a_contrastive_kb_full.jsonl"), full)
    C.write_jsonl(C.resolve_path("../reports/phase11a_contrastive_kb.jsonl"), public)
    st = collections.Counter(a["review_status"] for x in full for a in x["discriminative_attributes"])
    C.write(C.resolve_path("reports/phase11a_kb_build.json"), {"created_at": utc_now(), "draft_sha256": sha256_file(draft_path),
                                                              "evidence_pool_sha256": sha256_file(pool_path), "attribute_status": dict(st),
                                                              "pair_status": {x["pair_id"]: x["pair_status"] for x in full}})
    print({x["pair_id"]: (x["pair_status"], [a["review_status"] for a in x["discriminative_attributes"]]) for x in full})
    return 0


if __name__ == "__main__":
    sys.exit(main())

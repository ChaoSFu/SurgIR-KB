"""KB-E4 reports of the G3 extension: conflicts, coverage, quality audit, leakage audit, local review page, summary.

Committed: aggregate reports (no image, no verbatim manufacturer text beyond product names and short evidence words).
Local only (git-ignored): reports/g3_kb_review.html (embeds manufacturer images by relative path).
"""
from __future__ import annotations

import csv
import html
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, utc_now
from . import BENCH, CONFIG_DIR, DATA_DIR, REPORTS

EXT = BENCH / "knowledge" / "kb_v1_extended_g3"


def _load() -> dict:
    defs = {t["id"]: t for t in load_yaml(CONFIG_DIR / "g3_type_definitions.yaml")["types"]}
    targets = {r["proposed_type_id"]: r for r in read_jsonl(PROJECT_ROOT / "data" / "manifests" / "g3_target_types.jsonl")}
    man = json.loads((EXT / "kb_extension_manifest.json").read_text()) if (EXT / "kb_extension_manifest.json").exists() else {}
    reps = read_jsonl(EXT / "extension" / "representatives.jsonl") if (EXT / "extension" / "representatives.jsonl").exists() else []
    return {"defs": defs, "targets": targets, "manifest": man, "reps": reps,
            "norm": read_jsonl(DATA_DIR / "semantic" / "normalized_products_g3.jsonl"),
            "facts": read_jsonl(DATA_DIR / "semantic" / "facts_g3.jsonl"),
            "supp": read_jsonl(DATA_DIR / "semantic" / "supplemental_attributes_g3.jsonl"),
            "cards": {c["instrument_type_id"]: c for c in read_jsonl(DATA_DIR / "semantic" / "g3_type_cards.jsonl")},
            "names": {d["instrument_type_id"]: d for d in read_jsonl(DATA_DIR / "semantic" / "name_dictionary_g3.jsonl")},
            "refs": read_jsonl(DATA_DIR / "visual" / "reference_records.jsonl"),
            "detail": {r["type_id"]: r for r in read_jsonl(DATA_DIR / "visual" / "coverage_detail.jsonl")},
            "review_items": read_jsonl(DATA_DIR / "audit" / "g3_review_items.jsonl"),
            "outcomes": read_jsonl(DATA_DIR / "semantic" / "identity_outcomes.jsonl"),
            "leak": json.loads((DATA_DIR / "audit" / "leakage_summary.json").read_text()) if (DATA_DIR / "audit" / "leakage_summary.json").exists() else {},
            "leak_cands": read_jsonl(DATA_DIR / "audit" / "leakage_candidates.jsonl"),
            "leak_dec": read_jsonl(DATA_DIR / "review" / "leakage_decisions.jsonl"),
            "registry": load_yaml(CONFIG_DIR / "source_registry.yaml")}


# --------------------------------------------------------------------------------------------- conflicts
CONFLICT_FIELDS = ["proposed_type_id", "kind", "competing_type_ids", "semantic_relationship", "morphological_difference",
                   "functional_difference", "evidence", "proposed_resolution", "review_required"]


def conflicts(D: dict) -> list[dict]:
    rows = []
    for tid, d in sorted(D["defs"].items()):
        for g in d.get("granularity") or []:
            rows.append({"proposed_type_id": tid, "kind": "granularity", "competing_type_ids": g["competing"], "semantic_relationship": g["relation"],
                         "morphological_difference": g.get("note") or "to be documented from sources", "functional_difference": "to be confirmed",
                         "evidence": "frozen HOSPI mapping merges these folders into one L2", "proposed_resolution": "keep the frozen L2; reviewer decides a split",
                         "review_required": True})
        for rel in d.get("relations") or []:
            rows.append({"proposed_type_id": tid, "kind": "kb_relation", "competing_type_ids": rel["target"], "semantic_relationship": rel["relation"],
                         "morphological_difference": rel.get("note") or "", "functional_difference": "", "evidence": f"{rel['source']} taxonomy / names",
                         "proposed_resolution": "keep separate types" if rel["relation"] == "sibling" else "reviewer decides",
                         "review_required": rel["relation"] != "sibling"})
    for it in D["review_items"]:
        if it["kind"] in ("kb_v1_card_without_references", "pool_inconsistency_g4_folder", "scope_review", "kb_v1_taxonomy_rule_hits_retrieval_type"):
            rows.append({"proposed_type_id": it["proposed_type_id"], "kind": it["kind"], "competing_type_ids": "", "semantic_relationship": "",
                         "morphological_difference": "", "functional_difference": "", "evidence": it["detail"], "proposed_resolution": "owner decision",
                         "review_required": True})
    for f in D["facts"]:
        if f["evidence_status"] == "conflicting":
            rows.append({"proposed_type_id": f["g3_type_id"], "kind": "fact_conflict_within_product", "competing_type_ids": f["product_id"],
                         "semantic_relationship": f["attribute"], "morphological_difference": f"{f['value']}", "functional_difference": "",
                         "evidence": f"label '{f['raw_label']}' (verbatim text kept locally in facts_g3.jsonl)", "proposed_resolution": "kept as conflicting, not used in type text",
                         "review_required": True})
    for o in D["outcomes"]:
        if o["status"] != "agrees with selection":
            rows.append({"proposed_type_id": o.get("g3_type_id") or "", "kind": "identity_outcome", "competing_type_ids": o.get("selection_target") or "",
                         "semantic_relationship": o["status"], "morphological_difference": "", "functional_difference": "",
                         "evidence": o["official_name"][:100], "proposed_resolution": "official name decides", "review_required": True})
    for r in D["refs"]:
        if r.get("review_note") and r.get("type_match") in ("no", "uncertain"):
            rows.append({"proposed_type_id": r.get("canonical_type_id") or "", "kind": "image_text_mismatch", "competing_type_ids": r["product_id"] or "",
                         "semantic_relationship": f"type_match={r['type_match']}", "morphological_difference": r["review_note"][:160],
                         "functional_difference": "", "evidence": r["image_id"], "proposed_resolution": "image excluded from the main pool",
                         "review_required": True})
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("; ".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()})


# --------------------------------------------------------------------------------------------- coverage
COVERAGE_FIELDS = ["proposed_type_id", "canonical_type_name", "benchmark_l1", "coverage_status", "in_formal_index", "number_of_hospi_images",
                   "n_products", "n_independent_products", "manufacturers", "sources", "single_source", "n_images_downloaded", "n_whole_instrument_reviewed",
                   "n_eligible_images", "n_representatives", "n_rep_photo", "n_rep_illustration", "n_facts", "n_visual_attribute_texts",
                   "n_supplemental_attributes", "verified_aliases", "pending_sources", "review_items"]


def coverage(D: dict) -> list[dict]:
    st = D["manifest"].get("coverage_status") or {k: v["status"] for k, v in D["detail"].items()}
    formal = set(D["manifest"].get("formal_types") or [])
    prods = defaultdict(list)
    for n in D["norm"]:
        prods[n["g3_type_id"]].append(n)
    nf = Counter(f["g3_type_id"] for f in D["facts"])
    ns = Counter(s["g3_type_id"] for s in D["supp"])
    refs = defaultdict(list)
    for r in D["refs"]:
        if r.get("canonical_type_id"):
            refs[r["canonical_type_id"]].append(r)
    reps = defaultdict(list)
    for r in D["reps"]:
        reps[r["type_id"]].append(r)
    ri = Counter(i["proposed_type_id"] for i in D["review_items"])
    rows = []
    for tid, t in sorted(D["targets"].items(), key=lambda kv: (kv[1]["benchmark_l1"], kv[0])):
        c = D["cards"].get(tid) or {}
        ps = prods.get(tid, [])
        groups = {r.get("product_instance_group") for r in refs.get(tid, []) if r.get("eligible_main_pool")}
        rows.append({"proposed_type_id": tid, "canonical_type_name": t["canonical_type_name"], "benchmark_l1": t["benchmark_l1"],
                     "coverage_status": st.get(tid, "MISSING"), "in_formal_index": tid in formal, "number_of_hospi_images": t["number_of_hospi_images"],
                     "n_products": len(ps), "n_independent_products": len(groups), "manufacturers": sorted({p["manufacturer"] for p in ps}),
                     "sources": sorted({p["source_id"] for p in ps}), "single_source": len({p["manufacturer"] for p in ps}) == 1,
                     "n_images_downloaded": len(refs.get(tid, [])),
                     "n_whole_instrument_reviewed": sum(1 for r in refs.get(tid, []) if r["object_scope"] == "whole_instrument"),
                     "n_eligible_images": sum(1 for r in refs.get(tid, []) if r.get("eligible_main_pool")), "n_representatives": len(reps.get(tid, [])),
                     "n_rep_photo": sum(1 for r in reps.get(tid, []) if r["modality"] == "photo"),
                     "n_rep_illustration": sum(1 for r in reps.get(tid, []) if r["modality"] == "illustration"),
                     "n_facts": nf.get(tid, 0), "n_visual_attribute_texts": len(c.get("common_attributes") or []) + len(c.get("variable_attributes") or []),
                     "n_supplemental_attributes": ns.get(tid, 0), "verified_aliases": (D["names"].get(tid) or {}).get("verified_aliases") or [],
                     "pending_sources": (D["detail"].get(tid) or {}).get("pending_sources") or [], "review_items": ri.get(tid, 0)})
    return rows


def _rel(p: Path | str, base: Path) -> str:
    return os.path.relpath(PROJECT_ROOT / p if not str(p).startswith("/") else p, base)


def review_html(D: dict, cov: list[dict], out: Path) -> None:
    """Local review page (manufacturer images by relative path; never committed). No model result is shown."""
    reps = defaultdict(list)
    for r in D["reps"]:
        reps[r["type_id"]].append(r)
    refs = defaultdict(list)
    for r in D["refs"]:
        refs[r.get("canonical_type_id") or "none"].append(r)
    ri = defaultdict(list)
    for i in D["review_items"]:
        ri[i["proposed_type_id"]].append(i)
    prods = defaultdict(list)
    for n in D["norm"]:
        prods[n["g3_type_id"]].append(n)
    esc = html.escape
    H = ["<!doctype html><meta charset=utf-8><title>G3 KB review (local)</title>",
         "<style>body{font:14px system-ui;margin:20px;max-width:1400px}h2{border-top:2px solid #333;padding-top:8px}"
         ".g{display:flex;flex-wrap:wrap;gap:8px}.c{width:170px;font-size:11px;border:1px solid #ccc;padding:4px}"
         ".c img{width:160px;height:120px;object-fit:contain;background:#fff}.ok{border:2px solid #2a7}.no{opacity:.55}"
         ".rep{border:3px solid #26c}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 6px;font-size:12px}</style>",
         f"<h1>G3 knowledge-base extension: local review page</h1><p>Generated {utc_now()}. For knowledge-quality review only: no recognition result "
         "is shown. Green = eligible main-pool image, blue = final representative, faded = excluded (reason under the image).</p>"]
    for row in cov:
        tid = row["proposed_type_id"]
        d, c = D["defs"][tid], D["cards"].get(tid) or {}
        H.append(f"<h2>{esc(d['canonical_name'])} <small>({esc(tid)})</small></h2>")
        H.append(f"<p><b>L1</b> {esc(d['benchmark_l1'])} · <b>L2</b> {esc(d['canonical_name'])} · <b>KB family</b> {esc(d['kb_family'])} · "
                 f"<b>status</b> {esc(row['coverage_status'])} · <b>HOSPI images</b> {row['number_of_hospi_images']}</p>")
        H.append(f"<p><b>Verified aliases</b>: {esc(', '.join(row['verified_aliases']) or '-')} · <b>scope note</b>: {esc(d.get('scope_note') or '')}</p>")
        if prods.get(tid):
            H.append("<table><tr><th>product</th><th>manufacturer / SKU</th><th>source</th></tr>" + "".join(
                f"<tr><td>{esc(p['original_name'])}</td><td>{esc(p['manufacturer'])} {esc(p['sku'])}</td>"
                f"<td><a href='{esc(p['product_url'])}'>{esc(p['source_id'])}</a> ({esc(p['type_mapping']['status'])})</td></tr>" for p in prods[tid]) + "</table>")
        attrs = [f"{a['attribute']} = {a['value']} (type-typical, {a['support']['n_with_value']} products)" for a in c.get("common_attributes") or []]
        attrs += [f"{a['attribute']}: {', '.join(a['values'])} (variant-level)" for a in c.get("variable_attributes") or []]
        attrs += [f"{a['attribute']} = {a['value']} (product-level)" for a in c.get("product_level_attributes") or []]
        H.append("<p><b>Attributes</b>: " + (esc("; ".join(attrs)) or "-") + "</p>")
        if ri.get(tid):
            H.append("<p><b>Open review items</b></p><ul>" + "".join(f"<li>{esc(i['kind'])}: {esc(i['detail'])}</li>" for i in ri[tid]) + "</ul>")
        rep_ids = {r["image_id"] for r in reps.get(tid, [])}
        if refs.get(tid):
            H.append("<div class=g>")
            for r in sorted(refs[tid], key=lambda r: (not r.get("eligible_main_pool"), r["image_id"])):
                cls = "c rep" if r["image_id"] in rep_ids else ("c ok" if r.get("eligible_main_pool") else "c no")
                H.append(f"<div class='{cls}'><img loading=lazy src='{esc(_rel(r['local_path'], out.parent))}'><br>{esc((r['product_name'] or '')[:48])}"
                         f"<br>{esc(r['manufacturer'] or '')} {esc(r['product_id'] or '')}<br>{esc(r['image_type'])} · {esc(r['object_scope'])}"
                         f"<br><i>{esc(r.get('eligibility_reason') or '')}</i>{'<br><b>representative</b>' if r['image_id'] in rep_ids else ''}</div>")
            H.append("</div>")
        else:
            H.append(f"<p><i>No reference image. Pending sources: {esc(', '.join(row['pending_sources']) or '-')}</i></p>")
    out.write_text("\n".join(H))


def run() -> dict:
    D = _load()
    con = conflicts(D)
    write_csv(REPORTS / "g3_kb_conflicts.csv", CONFLICT_FIELDS, con)
    cov = coverage(D)
    write_csv(REPORTS / "g3_kb_coverage.csv", COVERAGE_FIELDS, cov)
    review_html(D, cov, REPORTS / "g3_kb_review.html")
    return {"D": D, "conflicts": con, "coverage": cov}

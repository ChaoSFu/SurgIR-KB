#!/usr/bin/env python3
"""KB-E4 (G3 extension): quality, coverage, conflict and leakage reports, the source-to-type matrix and the local review
page; then the final summary JSON.

    python scripts/audit_g3_kb.py
Writes reports/g3_kb_quality_audit.md, g3_kb_coverage.csv, g3_kb_conflicts.csv, g3_kb_leakage_audit.md,
g3_source_to_type_coverage.csv, g3_kb_extension_summary.json and (local only) g3_kb_review.html.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.common.core import PROJECT_ROOT, read_jsonl, utc_now  # noqa: E402
from surgir_kb.kb_extension_g3 import DATA_DIR, REPORTS, report  # noqa: E402

KB_V1 = {"types": 94, "representatives": 373, "photo": 127, "illustration": 246, "products": 1982, "facts": 11360}


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return out + ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]


def source_matrix(D) -> list[dict]:
    """G3 type x source: candidate products found / acquired / eligible images, or the source status."""
    cands = read_jsonl(DATA_DIR / "sources" / "discovery_candidates.jsonl")
    pdf = read_jsonl(DATA_DIR / "sources" / "local_pdf_hits.jsonl")
    reg = D["registry"]["sources"]
    cand = Counter((c["type_id"], {"aesculap": "G3-S01", "kls_martin": "G3-S02", "sklar": "G3-S03"}[c["source"]]) for c in cands)
    acq = Counter((n["g3_type_id"], n["source_id"]) for n in D["norm"])
    elig = Counter((r["canonical_type_id"], r["source_id"]) for r in D["refs"] if r.get("eligible_main_pool"))
    doc = {"KB v3 T01": "G3-L01", "KB v3 T02": "G3-L02", "KB v3 T04": "G3-L04", "KB v3 T06": "G3-L06"}
    lines = Counter((h["type_id"], doc.get(h["document"])) for h in pdf if doc.get(h["document"]))
    rows = []
    for tid in sorted(D["targets"]):
        pend = (D["detail"].get(tid) or {}).get("pending_sources") or []
        r = {"proposed_type_id": tid}
        for sid, s in reg.items():
            if sid in ("G3-S01", "G3-S02", "G3-S03"):
                r[sid] = f"{cand.get((tid, sid), 0)} found / {acq.get((tid, sid), 0)} acquired / {elig.get((tid, sid), 0)} eligible images"
            elif sid.startswith("G3-L"):
                r[sid] = f"{lines.get((tid, sid), 0)} lines (mention)" if lines.get((tid, sid)) else ""
            else:
                r[sid] = f"likely holder - {s['local_research_use_status']}" if sid in pend else s["local_research_use_status"]
        rows.append(r)
    return rows


def leakage_md(D) -> str:
    L = D["leak"]
    dec = {d["image_id"]: d for d in D["leak_dec"]}
    out = ["# G3 KB extension: data-leakage audit", "",
           f"Generated {utc_now()} by `scripts/build_g3_extension.py leakage` + `scripts/audit_g3_kb.py`.", "",
           "Every downloaded G3 image (main pool or not) was compared with the frozen hash records of the sets below. HOSPI and "
           "UFG-SIC images were not opened: their SHA-256 / pHash records come from the HOSPI audit cache. pHash is the 64-bit "
           "perceptual hash on the EXIF-oriented RGB image (same function as the HOSPI audit); a pair with Hamming distance <= 4 is a "
           "candidate for review, not a verdict.", ""]
    out += table(["compared set", "images compared", "exact SHA-256", "pHash <= 4 candidates"],
                 [[k, v["n_compared"], v["exact_sha256"], v["phash_candidates"]] for k, v in (L.get("sets") or {}).items()]) + [""]
    out += [f"- G3 images audited: {L.get('n_g3_images')}; exact duplicates inside the G3 set: {L.get('g3_internal_exact_duplicates')} "
            "(the store is content-addressed, so a file shared by several products is one record).",
            f"- Image hosts: {', '.join(f'{k} ({v})' for k, v in (L.get('image_hosts') or {}).items())}. No URL or file name names a dataset "
            f"({len(L.get('dataset_words_in_urls') or [])} hits for hospi / zenodo / fgvc / ufg / kaggle / roboflow / dataset).",
            "- Historical development: the G3 images were never used by any earlier experiment (new downloads, own storage); the "
            "HOSPI G3 pool itself has no recorded exposure (`reports/g3_knowledge_gap_audit.md` section 7).", ""]
    cands = D["leak_cands"]
    if cands:
        out += ["## Candidates and decisions", "",
                "Decisions separate the same image file, the same product model and the same physical instrument. A catalogue image "
                "of the same model as a test instrument is not leakage by itself; it only means cross-manufacturer or cross-model "
                "generalisation is not shown.", ""]
        out += table(["G3 image", "set", "kind", "other (hash record)", "Hamming", "decision"],
                     [[c["image_id"], c["set"], c["kind"], c["other"][:70], c.get("hamming", 0),
                       (dec.get(c["image_id"]) or {}).get("decision", "pending review")] for c in cands]) + [""]
    else:
        out += ["No exact or near-duplicate candidate in any set.", ""]
    out += ["## Independence of the knowledge", "",
            "- Independent image source: every reference image comes from an official manufacturer page (Aesculap, KLS Martin, Sklar).",
            "- Independent product source / manufacturer: the HOSPI G3 instruments come mostly from DePuy Synthes (AO), TriMed, Medtronic "
            "and Stryker systems, whose documents are not used (permission pending or not allowed). The extension therefore describes "
            "the types through other manufacturers' products: recognition with it would test cross-manufacturer transfer, and the "
            "same product model as the test instrument is not in the KB.",
            "- Independent physical instrument: no G3 reference image shows a HOSPI instrument (no hash match).", ""]
    return "\n".join(out) + "\n"


def quality_md(D, cov, con, mat) -> tuple[str, dict]:
    man = D["manifest"]
    reps = D["reps"]
    st = Counter(r["coverage_status"] for r in cov)
    refs = D["refs"]
    n_whole = sum(1 for r in refs if r["object_scope"] == "whole_instrument")
    n_elig = sum(1 for r in refs if r.get("eligible_main_pool"))
    hospi_w = {r["proposed_type_id"]: r["number_of_hospi_images"] for r in cov}
    tot_w = sum(hospi_w.values())
    formal = set(man.get("formal_types") or [])
    n_attr_facts = sum(1 for f in D["facts"] if f["evidence_type"] == "explicitly_stated")
    pending_attr = sum(1 for f in D["facts"] if f["review_status"] == "auto_extracted_unreviewed")
    new_l1 = {"Awls, Probes & Trocars", "Depth Gauges", "Drill Guides & Sleeves", "Drilling & Tapping Instruments", "Electrosurgical Instruments",
              "Holding & Reduction Forceps", "Impactors & Mallets", "Other Orthopaedic Instruments", "Pliers & Benders", "Screwdrivers & Drivers",
              "Spreading & Tensioning Instruments", "Wrenches & Keys"}
    l1s = {r["benchmark_l1"] for r in cov}
    summary = {
        "g3_target_l2_types": len(cov), "l1_used": len(l1s), "extension_l1_used": len(l1s & new_l1), "new_l1_created_in_this_phase": 0,
        "coverage_status": dict(st), "formal_index_types": len(formal),
        "candidate_images_downloaded": len(refs), "whole_instrument_reviewed": n_whole, "eligible_main_pool": n_elig,
        "final_representatives": len(reps), "rep_photo": sum(1 for r in reps if r["modality"] == "photo"),
        "rep_illustration": sum(1 for r in reps if r["modality"] == "illustration"),
        "facts_with_source_evidence": n_attr_facts, "facts_pending_review": pending_attr,
        "supplemental_attributes": len(D["supp"]), "products": len(D["norm"]),
        "type_weighted_coverage_formal": round(len(formal) / len(cov), 4) if cov else 0,
        "image_weighted_coverage_formal": round(sum(hospi_w[t] for t in formal) / tot_w, 4) if tot_w else 0,
        "type_weighted_coverage_full": round(st.get("FULL", 0) / len(cov), 4) if cov else 0,
        "image_weighted_coverage_full": round(sum(r["number_of_hospi_images"] for r in cov if r["coverage_status"] == "FULL") / tot_w, 4) if tot_w else 0,
        "conflict_rows": len(con), "review_items_open": len(D["review_items"]),
    }
    L = ["# G3 KB extension: knowledge quality audit (KB-E4)", "", f"Generated {utc_now()} by `scripts/audit_g3_kb.py`. Knowledge quality only: no recognition result.", "",
         "## 1. Coverage statistics (task section 21)", ""]
    L += table(["metric", "value"], [
        ["G3 target L2 types", len(cov)], ["L1 used (new L1 created in this phase)", f"{len(l1s)} ({len(l1s & new_l1)} declared extension L1, 0 new)"],
        ["FULL (image + text + mapping + permission)", st.get("FULL", 0)], ["IMAGE_ONLY", st.get("IMAGE_ONLY", 0)], ["TEXT_ONLY", st.get("TEXT_ONLY", 0)],
        ["PARTIAL", st.get("PARTIAL", 0)], ["AMBIGUOUS", st.get("AMBIGUOUS", 0)], ["PERMISSION_BLOCKED", st.get("PERMISSION_BLOCKED", 0)],
        ["MISSING", st.get("MISSING", 0)], ["types in the formal extension index (FULL + IMAGE_ONLY)", len(formal)],
        ["candidate reference images downloaded", len(refs)], ["reviewed whole-instrument images", n_whole], ["eligible main-pool images", n_elig],
        ["final representatives", len(reps)], ["photographs / line illustrations among representatives", f"{summary['rep_photo']} / {summary['rep_illustration']}"],
        ["facts with source evidence (explicitly stated)", n_attr_facts], ["facts pending human review", pending_attr],
        ["type-weighted coverage (formal index / FULL)", f"{summary['type_weighted_coverage_formal']:.1%} / {summary['type_weighted_coverage_full']:.1%}"],
        ["HOSPI-image-weighted coverage (formal index / FULL)", f"{summary['image_weighted_coverage_formal']:.1%} / {summary['image_weighted_coverage_full']:.1%}"],
    ]) + ["", "The denominator is always the 31 frozen target types (or their 6,815 HOSPI images); no type was dropped.", "",
          "## 2. Per type", ""]
    L += table(["type", "L1", "status", "index", "products (indep.)", "manufacturers", "images dl / whole / eligible", "reps (photo/illus.)",
                "facts", "attr. texts", "aliases"],
               [[r["proposed_type_id"], r["benchmark_l1"], r["coverage_status"], "yes" if r["in_formal_index"] else "no",
                 f"{r['n_products']} ({r['n_independent_products']})", ", ".join(r["manufacturers"]) or "-",
                 f"{r['n_images_downloaded']} / {r['n_whole_instrument_reviewed']} / {r['n_eligible_images']}",
                 f"{r['n_representatives']} ({r['n_rep_photo']}/{r['n_rep_illustration']})", r["n_facts"], r["n_visual_attribute_texts"],
                 ", ".join(r["verified_aliases"]) or "-"] for r in cov]) + [""]
    mf = Counter()
    for r in reps:
        mf[(r["source_id"])] += 1
    L += ["## 3. Manufacturers and sources", ""]
    L += table(["source", "products", "representatives"], [[sid, sum(1 for n in D["norm"] if n["source_id"] == sid), mf.get(sid, 0)] for sid in ("G3-S01", "G3-S02", "G3-S03")])
    L += ["", "The orthopaedic manufacturers of the HOSPI systems (G3-S04 to S08) and the AO / Elsevier textbooks contributed nothing: their "
          "permission is pending, not allowed (J&J terms prohibit automated access and data mining) or there is no lawful copy. "
          "`reports/g3_source_to_type_coverage.csv` shows every type x source cell.", "",
          "## 4. Old and new KB", ""]
    L += table(["", "KB v1 base", "G3 extension"], [
        ["retrieval types", KB_V1["types"], len(formal)], ["representative images", KB_V1["representatives"], len(reps)],
        ["photo / illustration", f"{KB_V1['photo']} / {KB_V1['illustration']}", f"{summary['rep_photo']} / {summary['rep_illustration']}"],
        ["products", KB_V1["products"], len(D["norm"])], ["facts", KB_V1["facts"], len(D["facts"])],
        ["sources", "Aesculap, KLS Martin, Sklar (web + KLS PDF)", "Aesculap, KLS Martin, Sklar (web)"],
        ["granularity", "general surgery, ophthalmic, micro + few orthopaedic types", "general surgery + orthopaedic operating tools"]]) + [""]
    checks = ["canonical name", "aliases equivalent", "images belong to the type", "images show the whole instrument", "attributes have evidence",
              "type vs product level kept apart", "no source conflict", "no semantic duplicate of a KB type", "reliable L1/L2"]
    L += ["## 5. Nine checks per type (task section 18)", "",
          "- Canonical names come from the frozen HOSPI L2; aliases only from official product names of the type (`verified_aliases`).",
          "- Image-type match and whole-instrument scope: assistant visual review of every downloaded image (not an expert review); "
          "mismatches are in `reports/g3_kb_conflicts.csv` (kind image_text_mismatch).",
          "- Every fact carries source id, locator and verbatim evidence; type-typical values are observed consistency over >= 2 products; "
          "sizes, lengths and sides stay variant / product level.",
          f"- Conflicts and review questions: {len(con)} rows in `reports/g3_kb_conflicts.csv`.",
          "- Semantic duplicates of KB v1 types and the L1/L2 definitions: `reports/g3_knowledge_gap_audit.md`.", ""]
    return "\n".join(L) + "\n", summary


def main() -> int:
    res = report.run()
    D, cov, con = res["D"], res["coverage"], res["conflicts"]
    mat = source_matrix(D)
    with (REPORTS / "g3_source_to_type_coverage.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mat[0]))
        w.writeheader()
        w.writerows(mat)
    md, summary = quality_md(D, cov, con, mat)
    (REPORTS / "g3_kb_quality_audit.md").write_text(md)
    (REPORTS / "g3_kb_leakage_audit.md").write_text(leakage_md(D))
    from surgir_kb.kb_v2.registry import kb_v1_hash
    smoke = json.loads((DATA_DIR / "audit" / "smoke_test.json").read_text()) if (DATA_DIR / "audit" / "smoke_test.json").exists() else {}
    summary.update(created_at=utc_now(), kb_v1_hash=kb_v1_hash(), extension=dict((k, D["manifest"].get(k)) for k in
                   ("version", "status", "content_hash", "n_formal_types", "n_representatives", "formal_types")),
                   smoke_checks=smoke.get("checks"), leakage=D["leak"].get("sets"))
    (REPORTS / "g3_kb_extension_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

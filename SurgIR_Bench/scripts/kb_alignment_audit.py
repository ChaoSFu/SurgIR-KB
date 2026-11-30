#!/usr/bin/env python3
"""Read-only audit of how the benchmark classes line up with the SurgIR-KB types (evaluation side: reads GT labels).

  python scripts/kb_alignment_audit.py --out docs/kb_alignment_audit.md

For every benchmark class (all trays) and every KB gallery type it reports, separately:
  * name coverage        GT L2 equals a KB name / verified alias, shares an eponym with it, or is a generic name mapped
                         to a specific type (needs review), or is only mapped to a family / not at all;
  * semantic equivalence the SurgIR-KB audit rule that produced the mapping (method, status, confidence, pattern) and
                         whether the KB type's own names are scored as the GT answer by the frozen aliases;
  * visual references    images in the 373-image FineG gallery and in the 901-image full gallery (photo / illustration);
  * discriminative facts visually checkable attributes on the type card and pair cards with a usable attribute;
  * part references      official close-ups in the E4 package, with their part labels.
Part labels are checked against the part names expected for the type's family (fixed table below). Nothing is changed:
the output is a report plus a review checklist (CSV) for a person to go through.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, read_json, read_jsonl, rel_to_bench, resolve_path  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.retrieval.type_text import VISUAL_ATTRIBUTES  # noqa: E402

GENERIC = set("""clamp clamps forcep forceps retractor retractors scissors needle holder holders driver handle handles scalpel knife hook hooks
cannula cannulas speculum specula depressor depressors marker tissue hemostatic hemostat general standard towel sponge right angle rake
self retaining self-retaining dissecting micro eye lens manipulating utility bipolar tying curved straight blunt sharp adapter flushing
dressing anatomical surgical toothed with teeth ii i of and the a aspirating viscoelastic conjunctival orbital retinal detachment
scleral plug vitrectomy cross-action i/a muscle locking non-locking""".split())
EXPECTED_PARTS = {   # family -> part labels that fit it (fixed before looking at mismatches)
    "scissors": {"blades", "tips"}, "ophthalmic_scissors": {"blades", "tips"},
    "hemostatic_forceps": {"jaws", "tips"}, "needle_holders": {"jaws", "tips"}, "tissue_grasping_forceps": {"jaws", "tips"},
    "sponge_forceps": {"jaws"}, "towel_clamps": {"jaws", "tips"}, "vascular_clamps": {"jaws"}, "bipolar_forceps": {"tips"},
    "thumb_forceps": {"tips", "jaws"}, "ophthalmic_forceps": {"tips", "jaws"},
    "retractors_handheld": {"blade", "working_end", "tips"}, "retractors_self_retaining": {"blades", "working_end"},
    "hooks": {"working_end", "tips"}, "elevators": {"working_end", "blade"}, "orthopaedic_general": {"working_end", "jaws", "blade"},
    "cannulas": {"working_end", "tips"}, "probes": {"working_end", "tips"}, "calipers": {"working_end", "tips"},
    "scalpel_handles": {"working_end"}, "specula": {"blades", "working_end"},
}


def toks(s: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9/\-]+", (s or "").lower().replace("'", "")) if t]


def name_coverage(gt_l2: str, kb_names: list[str]) -> str:
    norm = lambda s: " ".join(toks(s))  # noqa: E731
    if norm(gt_l2) in {norm(n) for n in kb_names}:
        return "name_exact"
    distinct = [t for t in toks(gt_l2) if t not in GENERIC]
    kb_toks = {t for n in kb_names for t in toks(n)}
    if distinct and all(t in kb_toks for t in distinct):
        return "eponym_equivalent"
    if not distinct:
        return "generic_to_specific"
    return "name_differs"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--e4-kb", default="knowledge/e4_kb_v1")
    ap.add_argument("--splits-manifest", default="benchmark/splits/splits_v2_seed42_manifest.json")
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    ap.add_argument("--out", default="docs/kb_alignment_audit.md")
    a = ap.parse_args()
    kb = resolve_path(a.kb_root)
    sys.path.insert(0, str(kb / "src"))
    from surgir_kb.audit.coverage import _rules, parse_label
    from surgir_bench.evaluation.normalization import load_aliases
    from surgir_bench.evaluation.retrieval_diagnostics import name_scores_as_gt

    gt, _ = load_ground_truth(resolve_path(a.benchmark_root))
    al = load_aliases(resolve_path(a.aliases))
    fdir, edir = resolve_path(a.fineg_kb), resolve_path(a.e4_kb)
    descs = {d["type_id"]: d for d in read_jsonl(fdir / "descriptions.jsonl")}
    n373 = Counter(r["type_id"] for r in read_jsonl(fdir / "representatives.jsonl"))
    g_rows = [r for r in read_jsonl(kb / "data/processed/vision/global_rows.jsonl") if len(r.get("type_ids") or []) == 1]
    n901, mod901 = Counter(r["type_ids"][0] for r in g_rows), defaultdict(Counter)
    for r in g_rows:
        mod901[r["type_ids"][0]][r["modality"]] += 1
    cards = {c["instrument_type_id"]: c for c in read_jsonl(kb / "data/knowledge_cards/instrument_type_cards.jsonl")}
    verified = {d["instrument_type_id"].replace("type.", "type:", 1): d.get("verified_aliases") or []
                for d in read_jsonl(kb / "data/text_knowledge/name_dictionary.jsonl")}
    pairs = read_jsonl(edir / "pair_evidence.jsonl")
    usable_pairs = Counter()
    for p in pairs:
        if p.get("attributes"):
            for t in p.get("types") or p.get("type_ids") or [x for x in (p.get("pair_key") or "").split("|") if x]:
                usable_pairs[t] += 1
    part_refs = read_jsonl(edir / "part_refs.jsonl")
    parts = defaultdict(Counter)
    for r in part_refs:
        for n in r.get("part_names") or ["(none)"]:
            parts[r["type_id"]][n] += 1
    split_cls = {c["class_id"]: c for c in read_json(resolve_path(a.splits_manifest))["classes"]} if resolve_path(a.splits_manifest).exists() else {}
    rules = _rules()

    def kb_names(t):
        d = descs.get(t) or {}
        return [d.get("canonical_name") or ""] + list(d.get("aliases") or []) + verified.get(t, [])

    def visual_attrs(t):
        c = cards.get(t) or {}
        return sorted({x["attribute"] for x in (c.get("common_attributes") or []) + (c.get("variable_attributes") or []) if x["attribute"] in VISUAL_ATTRIBUTES})

    classes = {}
    for g in gt.values():
        c = classes.setdefault(g["class_id"], {"class_id": g["class_id"], "label": g["original_label"], "L1": g["L1"], "L2": g["L2"], "trays": set(), "n": 0})
        c["trays"].add(g["tray"])
        c["n"] += 1
    review = []
    for c in classes.values():
        pl = parse_label({"dataset": "UFG-SIC", "label": c["label"], "groups": []}, rules)
        m = pl.get("mapping") or {}
        t = m.get("canonical_type_id")
        c.update(kb_type=t, method=m.get("method"), map_status=m.get("status"), confidence=m.get("confidence"), pattern=m.get("matched_pattern"),
                 family_only=m.get("family") if not t else None)
        if t:
            c.update(name=name_coverage(c["L2"], kb_names(t)), kb_name=(descs.get(t) or {}).get("canonical_name", t),
                     scored=bool(name_scores_as_gt(descs.get(t) or {}, c["L2"], al)), refs373=n373[t], refs901=n901[t], modality901=dict(mod901[t]),
                     visual_attrs=visual_attrs(t), usable_pairs=usable_pairs[t], part_refs=dict(parts[t]))
        else:
            c.update(name="family_only" if m.get("family") else "unmapped", kb_name=None, scored=False, refs373=0, refs901=0, modality901={},
                     visual_attrs=[], usable_pairs=0, part_refs={})
        sc = split_cls.get(c["class_id"]) or {}
        c["split_status"], c["dev_samples"] = sc.get("status"), sc.get("dev_samples")
        issues = []
        if c["name"] == "generic_to_specific":
            issues.append(f"generic name '{c['L2']}' mapped to the specific type '{c['kb_name']}' (rule {c['pattern']})")
        if c["name"] in ("family_only", "unmapped"):
            issues.append(f"no KB type ({c['name']})")
        if t and not c["scored"]:
            issues.append("KB type names are not scored as the GT answer")
        if t and c["refs901"] <= 3:
            issues.append(f"only {c['refs901']} reference image(s) in the full gallery")
        if t and not c["visual_attrs"]:
            issues.append("no visually checkable attribute on the type card")
        if t and (cards.get(t) or {}).get("review_status") != "reviewed":
            pass                                     # every type card is unreviewed; reported once in the summary
        for i in issues:
            review.append({"item": "benchmark_class", "id": c["class_id"], "label": c["label"], "kb_type": t or "", "issue": i,
                           "in_retrieval_split": c["split_status"] == "eligible"})
    part_flags = []
    for r in part_refs:
        f = (descs.get(r["type_id"]) or {}).get("family")
        exp = EXPECTED_PARTS.get(f)
        bad = [n for n in r.get("part_names") or [] if exp is not None and n not in exp]
        if bad or exp is None:
            part_flags.append({"item": "part_reference", "id": r["image_id"], "label": ",".join(r.get("part_names") or []), "kb_type": r["type_id"],
                               "issue": f"part label {bad} unexpected for family {f}" if bad else f"no expected-part rule for family {f}",
                               "in_retrieval_split": ""})
    shared = Counter(r["image_id"] for r in part_refs)
    for img, n in shared.items():
        if n > 1:
            part_flags.append({"item": "part_reference", "id": img, "label": "", "kb_type": "", "issue": f"same image linked to {n} part references",
                               "in_retrieval_split": ""})
    gallery_types = sorted(n373)
    type_rows = []
    mapped_types = Counter(c["kb_type"] for c in classes.values() if c["kb_type"])
    for t in gallery_types:
        type_rows.append({"type": t, "name": (descs.get(t) or {}).get("canonical_name"), "family": (descs.get(t) or {}).get("family"),
                          "benchmark_classes": mapped_types[t], "refs373": n373[t], "refs901": n901[t], "photo901": mod901[t].get("photo", 0),
                          "visual_attrs": len(visual_attrs(t)), "usable_pairs": usable_pairs[t], "part_refs": sum(parts[t].values()),
                          "verified_aliases": len(verified.get(t, [])), "card_review": (cards.get(t) or {}).get("review_status")})
        if mapped_types[t] and n901[t] <= 3:
            review.append({"item": "kb_type", "id": t, "label": (descs.get(t) or {}).get("canonical_name"), "kb_type": t,
                           "issue": f"benchmark classes map to it but it has {n901[t]} reference image(s)", "in_retrieval_split": ""})
    volk = cards.get("type:volkmann_rake_retractor") or {}
    rake_classes = [c for c in classes.values() if c["kb_type"] == "type:volkmann_rake_retractor"]
    review.append({"item": "mapping", "id": "type:volkmann_rake_retractor", "label": "Rake Retractor -> Volkmann Rake Retractor", "kb_type": "type:volkmann_rake_retractor",
                   "issue": "KB type pools Volkmann (1-6 prongs), Israel, Miller, Ollier rakes and single-prong fistula / bone hooks; the benchmark classes are "
                            "blunt 3/4/6-prong rakes: check that the reference images show multi-prong rakes", "in_retrieval_split": True})

    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = review + part_flags
    with open(out.with_name("kb_alignment_review.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", "id", "label", "kb_type", "issue", "in_retrieval_split"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    out.write_text(markdown(classes, type_rows, review, part_flags, part_refs, volk, rake_classes, cards), encoding="utf-8")
    print(out.read_text(encoding="utf-8")[:4000])
    print(f"written: {rel_to_bench(out)} and {rel_to_bench(out.with_name('kb_alignment_review.csv'))} ({len(rows)} review rows)")
    return 0


NAME_TERMS = ("volkmann", "israel", "miller", "ollier", "rake", "fistula hook", "bone hook", "sharp", "blunt")


def name_profile(names: list[str]) -> str:
    """Counts of a few fixed terms and of the prong numbers over product names, so that no manufacturer text is quoted."""
    low = [n.lower() for n in names]
    terms = ", ".join(f"'{t}' {sum(t in n for n in low)}" for t in NAME_TERMS)
    prongs = Counter(m for n in low for m in re.findall(r"(\d+)[ -]prong", n))
    return f"{len(names)} names; {terms}; prong counts named: " + (", ".join(f"{k}: {v}" for k, v in sorted(prongs.items(), key=lambda x: int(x[0]))) or "none")


def markdown(classes, type_rows, review, part_flags, part_refs, volk, rake_classes, cards) -> str:
    cl = sorted(classes.values(), key=lambda c: c["class_id"])
    nc = Counter(c["name"] for c in cl)
    elig = [c for c in cl if c["split_status"] == "eligible"]
    nce = Counter(c["name"] for c in elig)
    L = ["# Benchmark / SurgIR-KB alignment audit (read-only)", "",
         "Generated by `scripts/kb_alignment_audit.py`. Nothing in the benchmark, the mapping or the knowledge base was changed; "
         "`kb_alignment_review.csv` lists the items for a person to check.", "",
         "## Summary", "",
         f"* Benchmark classes: {len(cl)}; in the retrieval splits v2: {len(elig)}.",
         "* Name coverage (all classes): " + ", ".join(f"{k} {v}" for k, v in nc.most_common()),
         "* Name coverage (retrieval-split classes): " + ", ".join(f"{k} {v}" for k, v in nce.most_common()),
         f"* Retrieval-split classes whose KB type names are not scored as the GT answer: {sum(1 for c in elig if not c['scored'])}",
         f"* KB gallery types: {len(type_rows)}; with a benchmark class mapped to them: {sum(1 for t in type_rows if t['benchmark_classes'])}",
         f"* Type cards reviewed by a person: {sum(1 for c in cards.values() if c.get('review_status') == 'reviewed')} of {len(cards)} "
         f"(status: {dict(Counter(c.get('review_status') for c in cards.values()))})",
         f"* Gallery types with >= 1 visually checkable attribute on the card: {sum(1 for t in type_rows if t['visual_attrs'])}; "
         f"with a usable pair card: {sum(1 for t in type_rows if t['usable_pairs'])}; with part close-ups: {sum(1 for t in type_rows if t['part_refs'])}",
         f"* Part references: {len(part_refs)}; label vs family flags: {sum(1 for f in part_flags if 'unexpected' in f['issue'])}; "
         f"families without a rule: {sum(1 for f in part_flags if 'no expected-part rule' in f['issue'])}; images shared by several part references: "
         f"{sum(1 for f in part_flags if 'same image' in f['issue'])}",
         f"* Review checklist rows: {len(review) + len(part_flags)}", "",
         "## Rake Retractor -> Volkmann Rake Retractor", "",
         "* Basis: the SurgIR-KB taxonomy lists \"Rake Retractor\" as an alias of `volkmann_rake_retractor` and its match pattern accepts a bare "
         "\"rake\"; the benchmark classes are " + ", ".join(f"{c['label']} ({c['n']})" for c in rake_classes) + ".",
         f"* The KB type pools {len(volk.get('product_ids') or [])} products from {', '.join(volk.get('manufacturers') or [])}. "
         "Counts over its observed product names (the names themselves are manufacturer text and are not quoted here): "
         + name_profile(volk.get("observed_names") or []) + ".",
         "* So the mapping is name-based and the KB type is broader than the benchmark classes (it also holds single-prong fistula and bone hooks). "
         "It is listed for review; it is not changed.", "",
         "## Retrieval-split classes", "",
         "| class | GT L2 | KB type | name coverage | names scored | refs 373 / 901 (photo) | visual attributes | usable pair cards | part close-ups | dev samples |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in elig:
        L.append(f"| {c['class_id']} {c['label']} | {c['L2']} | {c['kb_name']} | {c['name']} | {'yes' if c['scored'] else 'no'} | "
                 f"{c['refs373']} / {c['refs901']} ({c['modality901'].get('photo', 0)}) | {len(c['visual_attrs'])} | {c['usable_pairs']} | "
                 f"{sum(c['part_refs'].values())} {dict(c['part_refs'])} | {c['dev_samples']} |")
    L += ["", "## All KB gallery types", "", "| type | family | benchmark classes | refs 373 / 901 (photo) | visual attributes | usable pair cards | part close-ups | verified aliases |",
          "|---|---|---|---|---|---|---|---|"]
    for t in sorted(type_rows, key=lambda x: (-x["benchmark_classes"], x["name"] or "")):
        L.append(f"| {t['name']} | {t['family']} | {t['benchmark_classes']} | {t['refs373']} / {t['refs901']} ({t['photo901']}) | {t['visual_attrs']} | "
                 f"{t['usable_pairs']} | {t['part_refs']} | {t['verified_aliases']} |")
    L += ["", "## Classes outside the retrieval splits", "", "| class | GT L2 | split status | name coverage | KB type |", "|---|---|---|---|---|"]
    for c in cl:
        if c["split_status"] != "eligible":
            L.append(f"| {c['class_id']} {c['label']} | {c['L2']} | {c['split_status']} | {c['name']} | {c['kb_name'] or c['family_only'] or '-'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())

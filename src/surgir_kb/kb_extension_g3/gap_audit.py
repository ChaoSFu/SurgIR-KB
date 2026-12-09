"""KB-E0: knowledge-gap audit of the HOSPI G3 pool (which HOSPI types the extension has to cover).

G3 = eligible HOSPI types - (all UFG-SIC L2 types  U  KB v1 retrieval types), decided at canonical type level:
  * the frozen HOSPI mapping (hospi_label_mapping_v1, approved) gives the HOSPI L2 of every folder;
  * every name form of a candidate (canonical name, HOSPI L2, alias candidates, raw folder names) is passed through
    - the frozen UFG/benchmark L2 normaliser (SurgIR_Bench evaluation.normalization.l2_canonical + answer_aliases),
      looked up in the UFG L2 vocabulary and in the frozen bp1 name index (94 KB v1 types + verified aliases);
    - the KB v1 taxonomy rules (configs/taxonomy.yaml) through surgir_kb.normalization.names.map_to_type;
  * KB v1 type cards without retrieval references and the hand-written relations of g3_type_definitions.yaml are
    reported as review items.
A string difference is never enough: a hit of any check above is reported, and nothing is silently re-mapped.
Image counts are coverage statistics only; they never select or drop a type.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, utc_now, write_jsonl
from . import BENCH, CONFIG_DIR, DATA_DIR, ID_PREFIX

VERSION = "g3_gap_audit_v1"
DEFINITIONS = CONFIG_DIR / "g3_type_definitions.yaml"
HOSPI_MAN = BENCH / "data" / "manifests"
LABEL_MAPPING = BENCH / "configs" / "hospi_external" / "label_mapping.yaml"
BP1_TAX = BENCH / "benchmark" / "phase1_taxonomy_v1.json"
ANSWER_ALIASES = BENCH / "configs" / "answer_aliases.json"
UFG_AUDIT = BENCH / "benchmark" / "dataset_audit.json"
KB_TAXONOMY = PROJECT_ROOT / "configs" / "taxonomy.yaml"
KB_CARDS = PROJECT_ROOT / "data" / "knowledge_cards" / "instrument_type_cards.jsonl"
KB_NAMES = PROJECT_ROOT / "data" / "text_knowledge" / "name_dictionary.jsonl"
FINEG_REPS = BENCH / "knowledge" / "fineg_kb_v1" / "representatives.jsonl"

TARGET_FIELDS = ["proposed_type_id", "canonical_type_name", "benchmark_l1", "kb_family", "raw_hospi_labels", "verified_aliases",
                 "in_all_ufg", "in_kb_v1", "historical_exposure_status", "mapping_status", "eligible_for_g3", "exclusion_reason",
                 "number_of_hospi_images", "number_of_unique_images", "speciality", "source_search_keywords", "review_required"]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _bench_imports():
    src = str(BENCH / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from surgir_bench.evaluation.normalization import l2_canonical, load_aliases  # noqa: E402
    return l2_canonical, load_aliases


def folder_form(raw_label: str) -> str:
    """Folder name -> plain words (sizes stay; the frozen normaliser drops measurements)."""
    s = raw_label.replace("_", " ").replace("-", " ").replace("&", " and ")
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_inputs() -> dict:
    fr = json.loads((HOSPI_MAN / "hospi_freeze.json").read_text())
    for fn in ("hospi_label_mapping.jsonl", "hospi_g3_pool.jsonl", "hospi_family_only.jsonl", "hospi_g1.jsonl", "hospi_g2.jsonl"):
        if sha256_file(HOSPI_MAN / fn) != fr["outputs"][fn]:
            raise SystemExit(f"{fn} differs from the HOSPI freeze record - the G3 audit only reads the frozen manifests")
    if sha256_file(LABEL_MAPPING) != fr["inputs"]["mapping_table"]["sha256"]:
        raise SystemExit("label_mapping.yaml changed after the HOSPI freeze")
    if sha256_file(BP1_TAX) != fr["inputs"]["frozen_taxonomy"]["sha256"]:
        raise SystemExit("bp1 taxonomy changed after the HOSPI freeze")
    defs = load_yaml(DEFINITIONS)
    tax = json.loads(BP1_TAX.read_text())
    ufg = json.loads(UFG_AUDIT.read_text())
    return {"freeze": fr, "defs": defs, "tax": tax, "ufg_folders": ufg["per_folder"],
            "folders": read_jsonl(HOSPI_MAN / "hospi_label_mapping.jsonl"), "g3_images": read_jsonl(HOSPI_MAN / "hospi_g3_pool.jsonl"),
            "kb_cards": {c["instrument_type_id"].replace("type.", "type:"): c for c in read_jsonl(KB_CARDS)},
            "kb_names": {d["instrument_type_id"].replace("type.", "type:"): d for d in read_jsonl(KB_NAMES)},
            "kb_ref_types": {r["type_id"] for r in read_jsonl(FINEG_REPS)},
            "kb_taxonomy": load_yaml(KB_TAXONOMY),
            "hashes": {"hospi_freeze.json": sha256_file(HOSPI_MAN / "hospi_freeze.json"),
                       "label_mapping.yaml": fr["inputs"]["mapping_table"]["sha256"], "hospi_g3_pool.jsonl": fr["outputs"]["hospi_g3_pool.jsonl"],
                       "hospi_label_mapping.jsonl": fr["outputs"]["hospi_label_mapping.jsonl"],
                       "bp1_taxonomy_v1.json": fr["inputs"]["frozen_taxonomy"]["sha256"], "answer_aliases.json": sha256_file(ANSWER_ALIASES),
                       "dataset_audit.json (UFG-SIC classes)": sha256_file(UFG_AUDIT), "configs/taxonomy.yaml (KB v1)": sha256_file(KB_TAXONOMY),
                       "fineg_kb_v1/representatives.jsonl": sha256_file(FINEG_REPS), "g3_type_definitions.yaml": sha256_file(DEFINITIONS)}}


def semantic_checks(forms: list[tuple[str, str]], I: dict, al, l2_canonical) -> dict:
    """Run every name form through the frozen normaliser / name index / UFG vocabulary / KB v1 taxonomy rules."""
    from ..normalization.names import map_to_type
    tax, kb94 = I["tax"], {t["type_id"] for t in I["tax"]["types"]}
    out = {"name_index_kb_v1": [], "ufg_l2": [], "kb_taxonomy_rule": [], "forms": []}
    for kind, f in forms:
        c = l2_canonical(f, al)
        kb = tax["name_index"].get(c) if c else None
        ufg = al.canon_to_l2.get(c) if c else None
        rule = map_to_type(f)
        rt = rule.get("canonical_type_id")
        out["forms"].append({"kind": kind, "form": f, "l2_canonical": c, "name_index": kb, "ufg_l2": ufg, "kb_taxonomy_rule": rt,
                             "kb_rule_family": rule.get("family")})
        if kb:
            out["name_index_kb_v1"].append({"form": f, "type": kb})
        if ufg:
            out["ufg_l2"].append({"form": f, "ufg_l2": ufg})
        if rt:
            out["kb_taxonomy_rule"].append({"form": f, "type": rt, "in_kb_v1_retrieval_types": rt in kb94,
                                            "kb_v1_card": rt in I["kb_cards"], "kb_v1_references": rt in I["kb_ref_types"]})
    return out


def build_targets(I: dict) -> tuple[list[dict], list[dict], dict]:
    l2_canonical, load_aliases = _bench_imports()
    al = load_aliases(ANSWER_ALIASES)
    defs = {d["hospi_l2"]: d for d in I["defs"]["types"]}
    families = {**{k: v["name"] for k, v in I["kb_taxonomy"]["families"].items()}, **{k: v["name"] for k, v in I["defs"]["families_g3"].items()}}
    folders = [f for f in I["folders"] if f["mapping_status"] == "novel_type"]
    by_l2 = defaultdict(list)
    for f in folders:
        by_l2[f["canonical_l2"]].append(f)
    imgs = defaultdict(list)
    for r in I["g3_images"]:
        imgs[r["canonical_l2"]].append(r)
    missing_def = sorted(set(by_l2) - set(defs))
    extra_def = sorted(set(defs) - set(by_l2))
    if missing_def or extra_def:
        raise SystemExit(f"g3_type_definitions.yaml does not match the frozen G3 pool: missing {missing_def}, not in pool {extra_def}")
    ids = [d["id"] for d in defs.values()]
    if len(set(ids)) != len(ids) or any(not i.startswith(ID_PREFIX) for i in ids):
        raise SystemExit("extension ids must be unique and use the g3: namespace")
    kb94 = {t["type_id"] for t in I["tax"]["types"]}
    if set(ids) & kb94:
        raise SystemExit("an extension id collides with a KB v1 type id")
    rows, review = [], []
    for l2 in sorted(by_l2, key=lambda x: (defs[x]["benchmark_l1"], x)):
        d, fs, ims = defs[l2], by_l2[l2], imgs[l2]
        forms = ([("canonical_name", d["canonical_name"]), ("hospi_l2", l2)] + [("alias_candidate", a) for a in d.get("alias_candidates") or []]
                 + [("raw_folder", folder_form(f["raw_label"])) for f in fs])
        sc = semantic_checks(forms, I, al, l2_canonical)
        items = []
        kb_hits = sorted({h["type"] for h in sc["name_index_kb_v1"]})
        ufg_hits = sorted({h["ufg_l2"] for h in sc["ufg_l2"]})
        rule_hits_94 = sorted({h["type"] for h in sc["kb_taxonomy_rule"] if h["in_kb_v1_retrieval_types"]})
        rule_hits_other = sorted({h["type"] for h in sc["kb_taxonomy_rule"] if not h["in_kb_v1_retrieval_types"]})
        if kb_hits:
            items.append({"kind": "name_matches_kb_v1_type", "detail": f"frozen name index maps a name form to {kb_hits} (would be G2)"})
        if ufg_hits:
            items.append({"kind": "name_matches_ufg_l2", "detail": f"frozen L2 normaliser maps a name form to UFG L2 {ufg_hits}"})
        if rule_hits_94:
            items.append({"kind": "kb_v1_taxonomy_rule_hits_retrieval_type", "detail": f"KB v1 taxonomy rule maps a name form to {rule_hits_94}"})
        kbt = d.get("kb_v1_taxonomy_type")
        card_no_ref = bool(kbt and kbt in I["kb_cards"] and kbt not in I["kb_ref_types"])
        if card_no_ref:
            items.append({"kind": "kb_v1_card_without_references",
                          "detail": f"KB v1 holds a type card and name-dictionary entry for {kbt} but no retrieval reference (not among the 94 "
                                    "types); the frozen HOSPI protocol counts it as not covered (G3). The extension adds a new g3: id and "
                                    "leaves the KB v1 card untouched"})
        for rel in d.get("relations") or []:
            if rel["relation"] not in ("sibling",):
                items.append({"kind": f"relation_{rel['relation']}", "detail": f"{rel['target']} ({rel['source']}): {rel['note']}"})
        for g in d.get("granularity") or []:
            items.append({"kind": f"granularity_{g['relation']}", "detail": f"{g['competing']}: {g['note']}".rstrip(": ")})
        if d.get("scope_review"):
            items.append({"kind": "scope_review", "detail": d["scope_review"]})
        if any(f.get("review_required") for f in fs):
            items.append({"kind": "hospi_mapping_review_item", "detail": "listed among the 19 review items of the HOSPI mapping (approved as proposed on 2026-12-09)"})
        exposure = {"previously_exposed": sum(r["previously_exposed"] for r in ims),
                    "previously_used_in_method_development": sum(r["previously_used_in_method_development"] for r in ims),
                    "type_in_hospi_pilot": sum(r["type_in_hospi_pilot"] for r in ims),
                    "in_ufg_dev": sum(r["in_ufg_dev"] for r in ims)}
        exposed = any(exposure.values())
        hist = ("exposed: " + json.dumps(exposure)) if exposed else \
            "none in method development or parameter selection; 4 sample frames per folder were viewed for the taxonomy mapping (no model)"
        in_ufg, in_kb = bool(ufg_hits), bool(kb_hits)
        blocking = in_ufg or in_kb or exposed
        excl = None
        if in_kb:
            excl = "name matches a KB v1 retrieval type (would be G2) - conflicts with the approved mapping, owner decision needed"
        elif in_ufg:
            excl = "name matches a UFG-SIC L2 type - conflicts with the approved mapping, owner decision needed"
        elif exposed:
            excl = "historical exposure recorded"
        n_unique = len({r["image_sha256"] for r in ims})
        n_groups = len({r["near_duplicate_group_id"] or r["image_sha256"] for r in ims})
        kw = sorted(set(d.get("search_keywords") or []) | {d["canonical_name"].lower()})
        row = {
            "proposed_type_id": d["id"], "canonical_type_name": d["canonical_name"], "benchmark_l1": d["benchmark_l1"],
            "kb_family": d["kb_family"], "kb_family_name": families.get(d["kb_family"]),
            "raw_hospi_labels": sorted(f["raw_path"] for f in fs), "verified_aliases": [],
            "alias_candidates": d.get("alias_candidates") or [], "in_all_ufg": in_ufg, "in_kb_v1": in_kb,
            "historical_exposure_status": hist, "mapping_status": "novel_type (hospi_label_mapping_v1, approved 2026-12-09)",
            "eligible_for_g3": not blocking, "exclusion_reason": excl,
            "number_of_hospi_images": len(ims), "number_of_unique_images": n_unique, "number_of_near_duplicate_groups": n_groups,
            "number_of_hospi_folders": len(fs), "speciality": sorted({r["speciality"] for r in ims} or {f["speciality"] for f in fs}),
            "source_search_keywords": kw, "review_required": bool(items),
            "review_items": items, "hospi_l2": l2, "hospi_canonical_type_id": fs[0]["canonical_type_id"],
            "kb_v1_taxonomy_type": kbt, "kb_v1_card_without_references": card_no_ref,
            "kb_v1_taxonomy_rule_hits_other": rule_hits_other, "scope_note": d.get("scope_note"),
            "semantic_checks": sc,
        }
        rows.append(row)
        review += [{"proposed_type_id": d["id"], "canonical_type_name": d["canonical_name"], **it} for it in items]
    # non-G3 folders that the protocol asks about (G2 list, G4 and ambiguous folders)
    others = []
    for f in I["folders"]:
        if f["experiment_group"] in ("G2", "G4") or f["mapping_status"] == "ambiguous":
            others.append({"raw_path": f["raw_path"], "n_images": f["n_images"], "group": f["experiment_group"],
                           "mapping_status": f["mapping_status"], "canonical_l2": f["canonical_l2"], "kb_type_id": f["kb_type_id"],
                           "candidates": f.get("candidates") or [], "canonical_l1": f["canonical_l1"],
                           "note": f.get("mapping_rationale") or f.get("exclusion_reason")})
    meta = {"missing_definitions": missing_def, "n_pool_folders": len(folders), "n_pool_images": len(I["g3_images"])}
    return rows, review + _pool_consistency(I, defs), {"others": others, **meta}


def _pool_consistency(I: dict, defs: dict) -> list[dict]:
    """Differences between the frozen pool and the new protocol that are reported, not fixed."""
    out = []
    g4 = [f for f in I["folders"] if f["experiment_group"] == "G4"]
    for f in g4:
        words = folder_form(f["raw_label"]).lower()
        for d in defs.values():
            names = [d["canonical_name"].lower()] + [a.lower() for a in d.get("alias_candidates") or []]
            if any(n in words for n in names if len(n) > 6):
                out.append({"proposed_type_id": d["id"], "canonical_type_name": d["canonical_name"], "kind": "pool_inconsistency_g4_folder",
                            "detail": f"G4 folder {f['raw_path']} ({f['n_images']} images) carries a name of this G3 type but stays "
                                      "family-only in the approved mapping"})
    return out


def write_outputs(rows: list[dict], review: list[dict], extra: dict, I: dict, out_manifest: Path, out_csv: Path, out_freeze: Path) -> dict:
    write_jsonl(out_manifest, rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(TARGET_FIELDS + ["number_of_hospi_folders", "kb_v1_taxonomy_type", "kb_v1_card_without_references", "review_items"])
        for r in rows:
            w.writerow([("; ".join(r[k]) if isinstance(r[k], list) else r[k]) for k in TARGET_FIELDS]
                       + [r["number_of_hospi_folders"], r["kb_v1_taxonomy_type"] or "", r["kb_v1_card_without_references"],
                          " | ".join(f"{i['kind']}: {i['detail']}" for i in r["review_items"])])
    from ..kb_v2.registry import kb_v1_hash
    freeze = {
        "version": VERSION, "created_at": utc_now(),
        "status": "targets_frozen_review_open",
        "rule": "G3 = eligible HOSPI types - (all UFG-SIC L2 types U KB v1 retrieval types), canonical type-level check; targets = every "
                "L2 of the approved HOSPI G3 pool that passes; review items stay open and block the formal KB freeze, not the engineering work",
        "targets": [{"proposed_type_id": r["proposed_type_id"], "canonical_type_name": r["canonical_type_name"], "benchmark_l1": r["benchmark_l1"],
                     "eligible_for_g3": r["eligible_for_g3"], "review_required": r["review_required"]} for r in rows],
        "n_targets": sum(r["eligible_for_g3"] for r in rows), "n_review_items": len(review),
        "input_hashes": I["hashes"], "kb_v1_hash": kb_v1_hash(),
        "fineg_kb_v1_content_hash": json.loads((BENCH / "knowledge" / "fineg_kb_v1" / "fineg_kb_manifest.json").read_text())["content_hash"],
        "target_manifest_sha256": sha256_file(out_manifest),
    }
    out_freeze.parent.mkdir(parents=True, exist_ok=True)
    out_freeze.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n")
    return freeze


def run(out_manifest: Path | None = None, out_csv: Path | None = None, out_freeze: Path | None = None) -> dict:
    I = load_inputs()
    rows, review, extra = build_targets(I)
    out_manifest = out_manifest or (PROJECT_ROOT / "data" / "manifests" / "g3_target_types.jsonl")
    out_csv = out_csv or (PROJECT_ROOT / "reports" / "g3_missing_types.csv")
    out_freeze = out_freeze or (CONFIG_DIR / "g3_target_freeze.json")
    freeze = write_outputs(rows, review, extra, I, out_manifest, out_csv, out_freeze)
    write_jsonl(DATA_DIR / "audit" / "g3_review_items.jsonl", review)
    return {"rows": rows, "review": review, "extra": extra, "freeze": freeze, "inputs": I}

"""HOSPI-Tools raw folder -> canonical L1 / L2 mapping and experiment groups (external validation, phase 0).

Inputs: the reviewed mapping table (configs/hospi_external/label_mapping.yaml), the frozen taxonomy bp1_taxonomy_v1
(94 KB v1 retrieval types, benchmark L1, dev_seen_types, the UFG-SIC class -> type map) and the KB v1 type taxonomy
(118 type ids, for types that exist there without retrieval references). Nothing here reads a model output.

Groups (per folder, then per image):
  G1  main status, KB v1 retrieval type, type seen in UFG-SIC dev_v2           shared-type cross-domain
  G2  main status, KB v1 retrieval type, not a dev_v2 type                       novel-type generalisation
  G3  novel_type single instrument (reliable L2, no KB v1 retrieval type)       knowledge-extension pool (not run)
  G4  family_only (reliable L1 only)                                             family-only pool (not run)
  Excluded  everything else, and any image that was previously exposed, is invalid, or is byte-identical to an image
            filed under a different label.
HOSPI evaluator L1 (hospi_eval_v1): the frozen benchmark L1 of a KB type, or for the KB types without one the
pre-declared extension L1 (label_mapping.yaml: l1_extension.kb_type_l1).
"""
from __future__ import annotations

import re
from collections import defaultdict

VERSION = "hospi_taxonomy_v1"
MAIN = ("exact_match", "verified_alias")
STATUSES = ("exact_match", "verified_alias", "family_only", "ambiguous", "novel_type", "excluded")
KINDS = ("surgical_instrument", "instrument_attachment", "implant", "fixation_component", "instrument_set", "tray",
         "multi_instrument", "equipment", "ambiguous")
GROUPS = ("G1", "G2", "G3", "G4", "Excluded")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def resolve(path: str, mapping: dict) -> tuple[dict, str]:
    """The mapping entry of one folder: its explicit entry, else the first rule whose pattern matches the folder name."""
    explicit = [f for f in mapping["folders"] if f["path"] == path]
    if len(explicit) > 1:
        raise SystemExit(f"{path}: listed {len(explicit)} times in the mapping table")
    if explicit:
        return explicit[0], "explicit"
    name = path.rsplit("/", 1)[-1]
    for i, r in enumerate(mapping["rules"]):
        if re.search(r["pattern"], name, flags=re.IGNORECASE):
            return r, f"rule {i}: {r['pattern']}"
    raise SystemExit(f"{path}: no mapping entry and no rule matches - add one to the mapping table")


def type_l1(type_id: str, tax: dict, mapping: dict) -> str | None:
    """HOSPI evaluator L1 of a KB retrieval type (frozen benchmark L1, else the declared extension)."""
    l1 = tax["type_l1"].get(type_id)
    return l1 if l1 is not None else mapping["l1_extension"]["kb_type_l1"].get(type_id)


def eval_l1_map(tax: dict, mapping: dict) -> dict:
    """L1 of every evaluation type id (KB types and merged evaluation types) for scoring predictions."""
    out = {}
    for t, e in tax["eval_type"].items():
        out[e] = type_l1(t, tax, mapping)
    return out


def folder_record(path: str, n_images: int, mapping: dict, tax: dict, kb_taxonomy_ids: set, pilot_folders: set,
                  pilot_types: set) -> dict:
    e, source = resolve(path, mapping)
    status, kind = e["status"], e["object_kind"]
    if status not in STATUSES or kind not in KINDS:
        raise SystemExit(f"{path}: unknown status {status!r} or object kind {kind!r}")
    parts = path.split("/")
    kb_types = {t["type_id"] for t in tax["types"]}
    names = {t["type_id"]: t["canonical_name"] for t in tax["types"]}
    allowed_l1 = set(mapping["l1_extension"]["benchmark_l1"]) | set(mapping["l1_extension"]["new_l1"])
    rec = {"raw_label": parts[-1], "raw_path": path, "speciality": parts[0], "pack": parts[1] if len(parts) >= 2 else None,
           "set": "/".join(parts[2:-1]) if len(parts) >= 4 else None, "n_images": n_images, "object_kind": kind,
           "mapping_status": status, "mapping_source": source, "canonical_l1": None, "canonical_l2": None,
           "canonical_type_id": None, "kb_type_id": None, "raw_variant": e.get("raw_variant"), "spelling": e.get("spelling"),
           "candidates": e.get("candidates") or [], "kb_taxonomy_type": e.get("kb_taxonomy_type"),
           "mapping_evidence": e.get("evidence") or (["folder_name_rule"] if source != "explicit" else []),
           "mapping_rationale": e.get("rationale") or e.get("reason") or e.get("note"),
           "l1_basis": e.get("l1_basis"), "review_required": bool(e.get("review", False)), "exclusion_reason": None}
    if status in MAIN:
        t = e.get("kb_type")
        if t not in kb_types:
            raise SystemExit(f"{path}: {status} needs a KB v1 retrieval type, got {t!r}")
        rec.update(kb_type_id=t, canonical_type_id=t, canonical_l2=names[t], canonical_l1=type_l1(t, tax, mapping),
                   l1_basis="bp1_taxonomy_v1 benchmark L1" if tax["type_l1"].get(t) else "hospi l1_extension.kb_type_l1")
        if rec["canonical_l1"] is None:
            raise SystemExit(f"{path}: {t} has no L1")
    elif status == "novel_type":
        if not e.get("l2") or e.get("l1") not in allowed_l1:
            raise SystemExit(f"{path}: novel_type needs l2 and an allowed l1, got {e.get('l2')!r} / {e.get('l1')!r}")
        kt = e.get("kb_taxonomy_type")
        if kt and (kt in kb_types or kt.split(":", 1)[1] not in kb_taxonomy_ids):
            raise SystemExit(f"{path}: {kt} must be a KB v1 taxonomy type outside the 94 retrieval types")
        rec.update(canonical_l2=e["l2"], canonical_l1=e["l1"], canonical_type_id="hospi:" + slug(e["l2"]))
    elif status == "family_only":
        if e.get("l1") not in allowed_l1:
            raise SystemExit(f"{path}: family_only needs an allowed l1, got {e.get('l1')!r}")
        rec["canonical_l1"] = e["l1"]
    if status in ("excluded", "ambiguous"):
        rec["exclusion_reason"] = f"{status}: {e.get('reason') or e.get('rationale')}"
    t = rec["kb_type_id"]
    rec["in_kb_v1"] = t is not None
    rec["in_kb_v1_taxonomy"] = bool(t) or bool(rec["kb_taxonomy_type"])
    rec["in_ufg_dev"] = t in set(tax["dev_seen_types"]) if t else False
    rec["in_all_ufg"] = any(c["type_id"] == t for c in tax["classes"].values()) if t else False
    rec["in_hospi_pilot_folder"] = path in pilot_folders
    rec["type_in_hospi_pilot"] = bool(t) and t in pilot_types
    rec["previously_used_in_method_development"] = rec["in_all_ufg"] or rec["type_in_hospi_pilot"]
    if status in MAIN:
        rec["experiment_group"] = "G1" if rec["in_ufg_dev"] else "G2"
    elif status == "novel_type" and kind == "surgical_instrument":
        rec["experiment_group"] = "G3"
    elif status == "family_only":
        rec["experiment_group"] = "G4"
    else:
        rec["experiment_group"] = "Excluded"
    return rec


def label_key(rec: dict) -> str:
    """What a folder says the object is: canonical type, or status + folder for anything without one."""
    return rec["canonical_type_id"] or f"{rec['mapping_status']}:{rec['raw_path']}"


def image_groups(rows: list[dict], folders: dict[str, dict], image_exclusions: dict[str, str] | None = None) -> list[dict]:
    """Per-image group: the folder group, overridden by previous exposure, invalid files, cross-label duplicates and the
    image-level review (sample id -> reason, e.g. another instrument type visible in the frame)."""
    image_exclusions = image_exclusions or {}
    keys_by_sha = defaultdict(set)
    for r in rows:
        keys_by_sha[r["image_sha256"]].add(label_key(folders[r["raw_label_path"]]))
    out = []
    for r in rows:
        f = folders[r["raw_label_path"]]
        g, why = f["experiment_group"], f["exclusion_reason"]
        if not r["valid"]:
            g, why = "Excluded", f"invalid image: {r['error']}"
        elif r["previously_exposed"]:
            g, why = "Excluded", "previously_exposed: " + ", ".join(r["exposure_evidence"])
        elif len(keys_by_sha[r["image_sha256"]]) > 1:
            g, why = "Excluded", "label_conflict: byte-identical image filed under folders with different labels"
        elif r["sample_id"] in image_exclusions and g in ("G1", "G2", "G3", "G4"):
            g, why = "Excluded", f"image_review: {image_exclusions[r['sample_id']]}"
        out.append({"experiment_group": g, "exclusion_reason": why if g == "Excluded" else None})
    return out

#!/usr/bin/env python3
"""HOSPI external validation, phase 0: raw folder -> L1 / L2 mapping, experiment groups, manifests and reports.

  python scripts/build_hospi_taxonomy.py            # after scripts/audit_hospi_dataset.py

Reads data/manifests/hospi_inventory_raw.jsonl + hospi_audit.json (the audit), configs/hospi_external/label_mapping.yaml
and the frozen taxonomy. Writes (all git-ignored):
  data/manifests/hospi_inventory.jsonl        every image with mapping, group, duplicate and exposure fields
  data/manifests/hospi_label_mapping.jsonl    every image folder with its mapping
  data/manifests/hospi_g1.jsonl / hospi_g2.jsonl / hospi_g3_pool.jsonl / hospi_family_only.jsonl / hospi_excluded.jsonl
  data/manifests/hospi_inference_g12.jsonl    label-free (sample id, image path, view count, size, sha256), G1 + G2
  data/manifests/hospi_inference_smoke.jsonl  label-free engineering smoke set (first 8 valid sample ids)
  data/manifests/hospi_freeze.json            hashes of everything above, the mapping status and review state
  reports/hospi_phase0_{data_audit.md, inventory.csv, label_mapping.csv, mapping_review.html, summary.json}
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.common import (git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file,  # noqa: E402
                                 utc_now, write_json, write_jsonl)
from surgir_bench.dataset import hospi  # noqa: E402
from surgir_bench.dataset import hospi_taxonomy as ht  # noqa: E402

PROTOCOL = "configs/hospi_external/protocol.yaml"
KB_TAXONOMY = "../configs/taxonomy.yaml"
MANIFEST_FIELDS = ("sample_id", "image_path", "raw_label", "raw_label_path", "speciality", "pack", "set", "object_kind", "canonical_l1",
                   "canonical_l2", "canonical_type_id", "kb_type_id", "raw_variant", "mapping_status", "mapping_evidence", "image_sha256",
                   "perceptual_hash", "dhash", "duplicate_group_id", "near_duplicate_group_id", "collection_group_id", "entity_id",
                   "in_ufg_dev", "in_all_ufg", "in_kb_v1", "in_kb_v1_taxonomy", "type_in_hospi_pilot", "previously_used_in_method_development",
                   "previously_exposed", "exposure_evidence", "experiment_group", "exclusion_reason", "width", "height", "exif_orientation",
                   "valid", "file_seq")
SMOKE_N = 8


def thumb(path: Path, size: int = 150) -> str:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def group_stats(rows: list[dict]) -> dict:
    l1 = {r["canonical_l1"] for r in rows if r["canonical_l1"]}
    l2 = {r["canonical_l2"] for r in rows if r["canonical_l2"]}
    return {"raw_label_folders": len({r["raw_label_path"] for r in rows}), "L1": len(l1), "L2": len(l2), "images": len(rows),
            "unique_images": len({r["image_sha256"] for r in rows}),
            "exact_duplicate_groups": len({r["duplicate_group_id"] for r in rows if r["duplicate_group_id"]}),
            "collection_groups": len({r["collection_group_id"] for r in rows})}


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--dataset-root", default=os.environ.get("SURGIR_HOSPI_ROOT"))
    ap.add_argument("--no-html", action="store_true", help="skip the image review page")
    a = ap.parse_args()
    import yaml
    proto = load_yaml(resolve_path(a.protocol))
    root = resolve_path(a.dataset_root or proto["dataset"]["root"])
    man_dir, rep_dir = resolve_path(proto["outputs"]["manifests"]), resolve_path(proto["outputs"]["reports"])
    map_path = resolve_path(proto["taxonomy"]["mapping_table"])
    mapping = load_yaml(map_path)
    tax_path = resolve_path(proto["taxonomy"]["frozen_taxonomy"])
    tax = bp1tax.load(tax_path)
    kb_tax_ids = {t["id"] for t in yaml.safe_load(open(resolve_path(KB_TAXONOMY), encoding="utf-8"))["types"]}
    raw = read_jsonl(man_dir / "hospi_inventory_raw.jsonl")
    audit = read_json(man_dir / "hospi_audit.json")
    dirs = read_jsonl(man_dir / "hospi_dirs.jsonl")

    # ---- folders: every leaf folder and every folder with direct images
    n_by_folder = Counter(r["raw_label_path"] for r in raw)
    paths = sorted({d["path"] for d in dirs if d["path"] and (d["leaf"] or d["n_images"])})
    pilot_folders = set(audit["previous_exposure"]["pilot_folders"])
    pilot_types = {ht.resolve(p, mapping)[0].get("kb_type") for p in pilot_folders} - {None}
    folders = {p: ht.folder_record(p, n_by_folder.get(p, 0), mapping, tax, kb_tax_ids, pilot_folders, pilot_types) for p in paths}
    unused = [f["path"] for f in mapping["folders"] if f["path"] not in folders]
    if unused:
        raise SystemExit(f"mapping entries for folders that do not exist: {unused}")

    # ---- image-level review (optional until done)
    ex_path = resolve_path(proto["taxonomy"]["image_exclusions"])
    ex_doc = read_json(ex_path) if ex_path.exists() else None
    image_ex = {x["sample_id"]: x.get("reason", "excluded") for x in (ex_doc or {}).get("excluded", [])}
    unknown = set(image_ex) - {r["sample_id"] for r in raw}
    if unknown:
        raise SystemExit(f"{len(unknown)} image exclusions name unknown sample ids")

    # ---- images
    rows = []
    for r, g in zip(raw, ht.image_groups(raw, folders, image_ex)):
        f = folders[r["raw_label_path"]]
        row = {**r, **{k: f[k] for k in ("object_kind", "canonical_l1", "canonical_l2", "canonical_type_id", "kb_type_id", "raw_variant",
                                          "mapping_status", "mapping_evidence", "in_ufg_dev", "in_all_ufg", "in_kb_v1", "in_kb_v1_taxonomy",
                                          "type_in_hospi_pilot", "previously_used_in_method_development")},
               "perceptual_hash": r["phash"], "entity_id": None, "collection_group_id": "hcol-" + hospi.sample_id(r["raw_label_path"])[6:], **g}
        rows.append({k: row.get(k) for k in MANIFEST_FIELDS})
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["experiment_group"]].append(r)
    write_jsonl(man_dir / "hospi_inventory.jsonl", rows)
    write_jsonl(man_dir / "hospi_label_mapping.jsonl", [folders[p] for p in paths])
    names = {"G1": "hospi_g1.jsonl", "G2": "hospi_g2.jsonl", "G3": "hospi_g3_pool.jsonl", "G4": "hospi_family_only.jsonl", "Excluded": "hospi_excluded.jsonl"}
    for g, fn in names.items():
        write_jsonl(man_dir / fn, by_group.get(g, []))
    infer = hospi.inference_rows(sorted(by_group.get("G1", []) + by_group.get("G2", []), key=lambda r: r["sample_id"]))
    smoke = hospi.inference_rows(sorted([r for r in rows if r["valid"]], key=lambda r: r["sample_id"])[:SMOKE_N])
    write_jsonl(man_dir / "hospi_inference_g12.jsonl", infer)
    write_jsonl(man_dir / "hospi_inference_smoke.jsonl", smoke)
    leaks = [k for k in hospi.INFERENCE_FIELDS if k not in ("sample_id", "image_path", "query_view_count", "width", "height", "image_sha256")]
    if leaks or any(set(x) != set(hospi.INFERENCE_FIELDS) for x in infer + smoke):
        raise SystemExit("inference manifest fields differ from the label-free field list")

    # ---- statistics
    valid = [r for r in rows if r["valid"]]
    dom = {}
    for sp in sorted({r["speciality"] for r in rows}):
        rs = [r for r in rows if r["speciality"] == sp]
        inscope = [r for r in rs if r["experiment_group"] in ("G1", "G2", "G3")]
        dom[sp] = {"directories": audit["by_speciality"][sp]["directories"], "raw_label_folders": len({r["raw_label_path"] for r in rs}),
                   "images": len(rs), "valid_images": sum(r["valid"] for r in rs), "unique_images": len({r["image_sha256"] for r in rs if r["valid"]}),
                   "in_scope_L1": len({r["canonical_l1"] for r in inscope}), "in_scope_L2": len({r["canonical_l2"] for r in inscope}),
                   "in_scope_images": len(inscope), "in_scope_unique_images": len({r["image_sha256"] for r in inscope}),
                   "g4_L1": len({r["canonical_l1"] for r in rs if r["experiment_group"] == "G4"})}
    groups = {g: group_stats(by_group.get(g, [])) for g in ht.GROUPS}
    groups_by_domain = {g: {sp: group_stats([r for r in by_group.get(g, []) if r["speciality"] == sp]) for sp in dom} for g in ht.GROUPS}

    def coverage(rs):
        elig = [r for r in rs if r["experiment_group"] in ("G1", "G2", "G3")]
        cov = [r for r in elig if r["experiment_group"] in ("G1", "G2")]
        t_e, t_c = {r["canonical_l2"] for r in elig}, {r["canonical_l2"] for r in cov}
        g4 = [r for r in rs if r["experiment_group"] == "G4"]
        return {"eligible_L2_types": len(t_e), "kb_covered_L2_types": len(t_c), "type_coverage": round(len(t_c) / len(t_e), 4) if t_e else None,
                "eligible_images": len(elig), "kb_covered_images": len(cov), "image_coverage": round(len(cov) / len(elig), 4) if elig else None,
                "image_coverage_with_g4_in_denominator": round(len(cov) / (len(elig) + len(g4)), 4) if elig or g4 else None,
                "g4_images": len(g4)}
    cov = {"total": coverage(rows), **{sp: coverage([r for r in rows if r["speciality"] == sp]) for sp in dom}}
    per_type = defaultdict(lambda: {"images": 0, "folders": set(), "group": None, "L1": None, "speciality": set(), "kb_type_id": None})
    for r in rows:
        if r["experiment_group"] in ("G1", "G2", "G3"):
            p = per_type[r["canonical_l2"]]
            p["images"] += 1
            p["folders"].add(r["raw_label_path"])
            p.update(group=r["experiment_group"], L1=r["canonical_l1"], kb_type_id=r["kb_type_id"])
            p["speciality"].add(r["speciality"])
    per_type = {k: {**v, "folders": len(v["folders"]), "speciality": sorted(v["speciality"])} for k, v in sorted(per_type.items())}
    g12 = by_group.get("G1", []) + by_group.get("G2", [])
    dominance = {"largest_L2_share_of_G1G2": max(Counter(r["canonical_l2"] for r in g12).values()) / len(g12) if g12 else None,
                 "largest_L2_in_G1G2": Counter(r["canonical_l2"] for r in g12).most_common(1),
                 "largest_pack_share_of_valid": Counter(r["pack"] for r in valid).most_common(3),
                 "largest_folder_share_of_valid": Counter(r["raw_label_path"] for r in valid).most_common(3),
                 "G1G2_by_speciality": dict(Counter(r["speciality"] for r in g12))}
    status_counts = {s: {"folders": sum(f["mapping_status"] == s for f in folders.values()),
                         "images": sum(f["n_images"] for f in folders.values() if f["mapping_status"] == s)} for s in ht.STATUSES}
    kind_counts = {k: {"folders": sum(f["object_kind"] == k for f in folders.values()),
                       "images": sum(f["n_images"] for f in folders.values() if f["object_kind"] == k)} for k in ht.KINDS}
    review = [f for f in folders.values() if f["review_required"]]
    excl_reasons = Counter((r["exclusion_reason"] or "").split(":")[0] for r in by_group.get("Excluded", []))
    g12_types = sorted({(r["experiment_group"], r["canonical_l2"], r["kb_type_id"]) for r in g12})

    freeze_inputs = {"mapping_table": {"path": rel_to_bench(map_path), "sha256": sha256_file(map_path), "status": mapping["status"],
                                        "reviewed_by": mapping.get("reviewed_by"), "reviewed_at": mapping.get("reviewed_at")},
                     "protocol": {"path": a.protocol, "sha256": sha256_file(resolve_path(a.protocol))},
                     "frozen_taxonomy": {"path": rel_to_bench(tax_path), "sha256": tax["sha256"]},
                     "inventory_raw": {"sha256": sha256_file(man_dir / "hospi_inventory_raw.jsonl")},
                     "image_exclusions": {"path": rel_to_bench(ex_path), "sha256": sha256_file(ex_path) if ex_doc else None,
                                          "n": len(image_ex), "reviewer": (ex_doc or {}).get("reviewer"), "scope": (ex_doc or {}).get("scope")}}
    outputs = {fn: sha256_file(man_dir / fn) for fn in ["hospi_inventory.jsonl", "hospi_label_mapping.jsonl", *names.values(),
                                                        "hospi_inference_g12.jsonl", "hospi_inference_smoke.jsonl"]}
    freeze = {"version": ht.VERSION, "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
              "inputs": freeze_inputs, "outputs": outputs, "review_required_folders": [f["raw_path"] for f in review],
              "approved": mapping["status"] == "approved", "image_review_done": ex_doc is not None, "groups": {g: groups[g]["images"] for g in ht.GROUPS},
              "ground_truth_isolation": "inference manifests hold only sample id, image path, view count, size and sha256"}
    write_json(man_dir / "hospi_freeze.json", freeze)

    summary = {"version": ht.VERSION, "created_at": freeze["created_at"], "dataset": proto["dataset"], "audit_thresholds": audit["thresholds"],
               "tree": {k: audit["tree"][k] for k in ("directories", "leaf_directories", "empty_directories", "non_leaf_with_images")},
               "images": {k: audit["images"][k] for k in ("n", "valid", "formats", "resolutions", "exif_orientation", "file_name_patterns")},
               "by_domain": dom, "groups": groups, "groups_by_domain": groups_by_domain, "coverage": cov, "per_type": per_type,
               "dominance": dominance, "mapping_status_counts": status_counts, "object_kind_counts": kind_counts,
               "g1_g2_types": [{"group": g, "L2": l2, "kb_type_id": t} for g, l2, t in g12_types],
               "excluded_reasons": dict(excl_reasons), "duplicates": {k: audit["duplicates"][k] for k in
                   ("exact_groups", "images_in_exact_groups", "unique_valid_images", "exact_pair_kinds", "exact_cross_folder_sets", "near_pairs",
                    "near_pair_kinds", "near_groups", "images_in_near_groups")},
               "cross_dataset": {k: {"n_images": v["n_images"], "exact_sha256_matches": len(v["exact_sha256_matches"]),
                                     "phash_near_candidates": len(v["phash_near_candidates"])} for k, v in audit["cross_dataset"].items()},
               "previous_exposure": {"pilot_images": len(audit["previous_exposure"]["pilot_images"]), "pilot_folders": len(pilot_folders),
                                     "pilot_types": sorted(pilot_types), "text_files_naming_hospi": sorted(
                                         rel for rel in (audit["previous_exposure"]["text_mentions"] or {}).get("files_with_mentions", {}))},
               "review_required": [{k: f[k] for k in ("raw_path", "mapping_status", "canonical_l1", "canonical_l2", "kb_type_id", "candidates",
                                                       "mapping_rationale")} for f in review],
               "visual_sample_check": (read_json(man_dir / "hospi_visual_sample_review.json")["summary"]
                                       if (man_dir / "hospi_visual_sample_review.json").exists() else None),
               "freeze": {"approved": freeze["approved"], "image_review_done": ex_doc is not None, "image_exclusions": len(image_ex),
                          "mapping_sha256": freeze_inputs["mapping_table"]["sha256"]}}
    write_json(rep_dir / "hospi_phase0_summary.json", summary)

    # ---- CSV
    rep_dir.mkdir(parents=True, exist_ok=True)
    with open(rep_dir / "hospi_phase0_inventory.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (";".join(v) if isinstance(v, list) else v) for k, v in r.items()})
    mf = ["raw_path", "raw_label", "speciality", "pack", "set", "n_images", "object_kind", "mapping_status", "canonical_l1", "canonical_l2",
          "canonical_type_id", "kb_type_id", "raw_variant", "spelling", "candidates", "kb_taxonomy_type", "mapping_evidence", "mapping_rationale",
          "l1_basis", "review_required", "in_kb_v1", "in_kb_v1_taxonomy", "in_ufg_dev", "in_all_ufg", "in_hospi_pilot_folder", "type_in_hospi_pilot",
          "experiment_group", "exclusion_reason", "mapping_source"]
    with open(rep_dir / "hospi_phase0_label_mapping.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=mf)
        w.writeheader()
        for p in paths:
            w.writerow({k: (";".join(map(str, v)) if isinstance(v, list) else v) for k, v in folders[p].items() if k in mf})

    # ---- markdown report
    write_md(rep_dir / "hospi_phase0_data_audit.md", summary, audit, folders, paths)
    if not a.no_html:
        write_html(rep_dir / "hospi_phase0_mapping_review.html", folders, paths, rows, root, summary)
    print({g: groups[g]["images"] for g in ht.GROUPS}, "| review:", len(review), "| approved:", freeze["approved"])
    print("coverage:", cov["total"])
    return 0


def write_md(path: Path, s: dict, audit: dict, folders: dict, paths: list[str]) -> None:
    L = [f"# HOSPI-Tools phase 0: data audit, taxonomy mapping and leakage audit", "",
         f"Generated {s['created_at']} by `scripts/audit_hospi_dataset.py` + `scripts/build_hospi_taxonomy.py`. Mapping table status: "
         f"**{'approved' if s['freeze']['approved'] else 'proposed - not yet reviewed'}** (sha256 {s['freeze']['mapping_sha256'][:12]}).", "",
         "## 1. Files", "", md_table(["Domain", "Directories", "Raw label folders", "Images", "Valid images", "Unique images"],
                                   [[k, v["directories"], v["raw_label_folders"], v["images"], v["valid_images"], v["unique_images"]] for k, v in s["by_domain"].items()] +
                                   [["Total (all directories incl. root)", s["tree"]["directories"], sum(v["raw_label_folders"] for v in s["by_domain"].values()),
                                     s["images"]["n"], s["images"]["valid"], s["duplicates"]["unique_valid_images"]]]), "",
         f"Directories: {s['tree']['directories']} (including the root and the two speciality folders), {s['tree']['leaf_directories']} leaf folders; "
         f"empty leaf folders: {len(s['tree']['empty_directories'])}; folders above the tool level that hold images: {s['tree']['non_leaf_with_images']}. "
         f"Formats {s['images']['formats']}; resolutions {s['images']['resolutions']}; EXIF orientation {s['images']['exif_orientation']}; "
         f"file names {s['images']['file_name_patterns']}.", "",
         "## 2. Canonical labels by domain", "", md_table(["Domain", "L1 (G1-G3)", "L2 (G1-G3)", "Images (G1-G3)", "Unique images (G1-G3)", "G4 L1"],
                                                       [[k, v["in_scope_L1"], v["in_scope_L2"], v["in_scope_images"], v["in_scope_unique_images"], v["g4_L1"]] for k, v in s["by_domain"].items()]), "",
         "## 3. Experiment groups", "", md_table(["Group", "Folders", "L1", "L2", "Images", "Unique images", "Exact duplicate groups", "Capture folders"],
                                                [[g, v["raw_label_folders"], v["L1"], v["L2"], v["images"], v["unique_images"], v["exact_duplicate_groups"], v["collection_groups"]]
                                                 for g, v in s["groups"].items()]), "",
         "By domain (images): " + "; ".join(f"{g}: " + ", ".join(f"{sp} {v['images']}" for sp, v in d.items()) for g, d in s["groups_by_domain"].items()), "",
         "G1 / G2 types:", "", md_table(["Group", "L2", "KB type"], [[x["group"], x["L2"], x["kb_type_id"]] for x in s["g1_g2_types"]]), "",
         f"Excluded images by reason: {s['excluded_reasons']}", "",
         "## 4. KB v1 coverage", "", md_table(["Domain", "Eligible L2 types", "KB-covered types", "Type coverage", "Eligible images", "Covered images", "Image coverage", "G4 images (L2 unresolved)"],
                                               [[k, v["eligible_L2_types"], v["kb_covered_L2_types"], v["type_coverage"], v["eligible_images"], v["kb_covered_images"], v["image_coverage"], v["g4_images"]]
                                                for k, v in s["coverage"].items()]), "",
         "Eligible = single instruments with a reliable L2 (G1 + G2 + G3). Uncovered (G3) types:", "",
         md_table(["L2", "L1", "Images", "Folders", "Speciality"], [[k, v["L1"], v["images"], v["folders"], ", ".join(v["speciality"])] for k, v in s["per_type"].items() if v["group"] == "G3"]), "",
         "Covered (G1 / G2) types:", "", md_table(["L2", "Group", "L1", "Images", "Folders"], [[k, v["group"], v["L1"], v["images"], v["folders"]] for k, v in s["per_type"].items() if v["group"] in ("G1", "G2")]), "",
         f"Dominance: {s['dominance']}", "",
         "## 5. Mapping status and object kinds", "", md_table(["Status", "Folders", "Images"], [[k, v["folders"], v["images"]] for k, v in s["mapping_status_counts"].items()]), "",
         md_table(["Object kind", "Folders", "Images"], [[k, v["folders"], v["images"]] for k, v in s["object_kind_counts"].items() if v["folders"]]), "",
         "## 6. Duplicates", "", f"Exact (sha256): {s['duplicates']['exact_groups']} groups, {s['duplicates']['images_in_exact_groups']} images; pair kinds {s['duplicates']['exact_pair_kinds']}. "
         f"Byte-identical images in different folders: {s['duplicates']['exact_cross_folder_sets']}.", "",
         f"pHash Hamming <= {s['audit_thresholds']['near_duplicate_max_hamming']}: {s['duplicates']['near_pairs']} pairs ({s['duplicates']['near_pair_kinds']}), "
         f"{s['duplicates']['near_groups']} connected groups covering {s['duplicates']['images_in_near_groups']} images. Most cross-label pairs join unrelated "
         "objects (needle holders and bone plates): on flat single-colour backgrounds with one thin object, the 64-bit pHash is dominated by the background, "
         "so these are candidates only and are not used as entity or statistical units.", "",
         "## 7. Leakage and previous exposure", "", md_table(["Comparison set", "Images", "Exact sha256 matches", "pHash candidates"],
                                                             [[k, v["n_images"], v["exact_sha256_matches"], v["phash_near_candidates"]] for k, v in s["cross_dataset"].items()]), "",
         f"* HOSPI retrieval pilot (2026-11-26): {s['previous_exposure']['pilot_images']} General_Major images in {s['previous_exposure']['pilot_folders']} folders "
         "were used as queries (DINOv2 kNN, failure analysis by eye). They are excluded (previously_exposed).",
         f"* Types exercised by the pilot: {', '.join(s['previous_exposure']['pilot_types'])}.",
         f"* Text files naming HOSPI: {len(s['previous_exposure']['text_files_naming_hospi'])} (coverage audit, pilot, KB reports, structure file).", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_html(path: Path, folders: dict, paths: list[str], rows: list[dict], root: Path, s: dict) -> None:
    by_folder = defaultdict(list)
    for r in rows:
        by_folder[r["raw_label_path"]].append(r)
    rnd = random.Random(0)
    order = sorted(paths, key=lambda p: (not folders[p]["review_required"], ht.GROUPS.index(folders[p]["experiment_group"]), p))
    css = ("body{font-family:sans-serif;font-size:13px;margin:16px} table{border-collapse:collapse} td,th{border:1px solid #ccc;padding:4px;vertical-align:top}"
           " .rev{background:#fff3cd} img{margin:1px;max-height:110px} .g{font-weight:bold}")
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>HOSPI phase-0 mapping review</title><style>{css}</style></head><body>",
           "<h1>HOSPI-Tools phase 0: mapping review</h1><p>Local review page (embeds dataset images; never commit). Rows needing review first "
           "(yellow), then by group. Thumbnails: up to 4 random images of the folder (seed 0).</p>",
           f"<p>Groups (images): {html.escape(str({g: v['images'] for g, v in s['groups'].items()}))}</p><table><tr><th>Folder</th><th>Images</th>"
           "<th>Kind / status</th><th>Proposed L1 / L2 / KB type</th><th>Group</th><th>Evidence / rationale</th><th>Samples</th></tr>"]
    for p in order:
        f = folders[p]
        imgs = by_folder.get(p, [])
        pick = rnd.sample(imgs, min(4 if f["experiment_group"] != "Excluded" else 2, len(imgs)))
        th = "".join(f"<img src='{thumb(root / r['image_path'])}'>" for r in pick)
        out.append(f"<tr class='{'rev' if f['review_required'] else ''}'><td>{html.escape(p)}</td><td>{f['n_images']}</td>"
                   f"<td>{f['object_kind']}<br>{f['mapping_status']}{'<br><b>REVIEW</b>' if f['review_required'] else ''}</td>"
                   f"<td>{html.escape(str(f['canonical_l1']))}<br>{html.escape(str(f['canonical_l2']))}<br>{html.escape(str(f['kb_type_id'] or f['candidates'] or ''))}"
                   f"{'<br>variant: ' + html.escape(str(f['raw_variant'])) if f['raw_variant'] else ''}</td><td class='g'>{f['experiment_group']}</td>"
                   f"<td>{html.escape(', '.join(f['mapping_evidence']))}<br>{html.escape(str(f['mapping_rationale'] or ''))}</td><td>{th}</td></tr>")
    out.append("</table></body></html>")
    path.write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

"""Build / verify the frozen UFG-SIC dual-view QA benchmark.

Outputs (benchmark_root):
  ufg_sic_dual_view_qa.jsonl   full records (images + question + answer + annotation status)
  questions.jsonl              inference input ONLY: sample_id, images (relative path, view, sha256), question
  ground_truth.jsonl           evaluation ONLY: sample_id, original_label, tray, L1, L2, L3, statuses
  benchmark_manifest.json      version, file hashes, image digest, counts, annotation hashes
  dataset_audit.json / .md     scan, pairing, integrity, duplicate and annotation audit

Rules: questions and answers come from the folder structure and the existing answer mapping only (no
LLM, no edits to the ground truth, no added specifications). Records are sorted by sample_id and
serialised deterministically, so a rebuild on another machine yields byte-identical JSONL files.
A frozen benchmark is never overwritten implicitly: `verify_benchmark` re-derives it and reports diffs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from ..common import dumps_line, git_info, read_json, rel_to_bench, sha256_text, utc_now, write_json
from .annotations import l3_evaluable, load_annotations
from .audit import check_images, find_duplicates
from .pairing import TRAYS, VIEWS, pair_folder, scan_tray

BENCHMARK_ID = "ufg_sic_dual_view_qa"
QUESTION = ("What surgical instrument is shown in the images? Identify its instrument family, "
            "instrument type, and specific variant.")
FILES = ("ufg_sic_dual_view_qa.jsonl", "questions.jsonl", "ground_truth.jsonl")
DEV_SUBSET = {"limit": 30, "seed": 42, "file": "dev30_seed42.json"}


def derive(dataset_root: Path, annotations_json: Path, annotations_csv: Path | None,
           tray_dirs: list[str] | None = None, decode: bool = True, near_threshold: int = 200, workers: int = 8) -> dict:
    """Scan + pair + audit + join with the answer mapping. Pure: writes nothing."""
    tray_dirs = tray_dirs or list(TRAYS)
    for t in tray_dirs:
        if not (dataset_root / t).is_dir():
            raise FileNotFoundError(f"tray directory not found: {dataset_root / t}")
    ann = load_annotations(annotations_json, annotations_csv)

    scans, pairs, issues = [], [], []
    for t in tray_dirs:
        for fs in scan_tray(dataset_root, t):
            scans.append(fs)
            p, iss = pair_folder(fs)
            pairs += p
            issues += iss
    all_files = sorted({p for fs in scans for v in VIEWS for lst in fs.files[v].values() for p in lst})
    images = check_images(dataset_root, all_files, decode=decode, workers=workers)
    dups = find_duplicates(images, near_threshold) if decode else None

    records, excluded = [], []
    seen_ids = Counter(p.sample_id for p in pairs)
    for p in sorted(pairs, key=lambda x: x.sample_id):
        key = f"{p.tray_dir}/{p.folder}"
        base = {"sample_id": p.sample_id, "tray_dir": p.tray_dir, "folder": p.folder, "pair_id": p.pair_id}
        if seen_ids[p.sample_id] > 1:
            excluded.append({**base, "reason": "sample_id_collision"})
            continue
        bad = [im["path"] for im in p.images if not images[im["path"]]["ok"]]
        if bad:
            excluded.append({**base, "reason": "corrupt_image", "paths": bad})
            continue
        e = ann["by_folder"].get(key)
        if e is None:
            excluded.append({**base, "reason": "missing_ground_truth"})
            continue
        records.append({
            "sample_id": p.sample_id, "dataset": "UFG-SIC", "tray": p.tray, "tray_name": TRAYS[p.tray_dir][1],
            "tray_dir": p.tray_dir, "folder": p.folder, "original_label": e["original_label"], "class_id": e["class_id"],
            "pair_id": p.pair_id,
            "images": [{"view": im["view"], "path": im["path"], "sha256": images[im["path"]]["sha256"]} for im in p.images],
            "question": QUESTION,
            "answer": dict(e["answer"]),
            "variant_status": e["variant_status"], "review_status": e["review_status"], "notes": e["notes"],
            "l3_evaluable": l3_evaluable(e),
        })
    for i in issues:
        excluded.append({"sample_id": None, **i, "reason": i["issue"]})
    mark_pair_duplicates(records)
    folders_scanned = {f"{fs.tray_dir}/{fs.folder}" for fs in scans}
    return {"records": records, "excluded": excluded, "scans": scans, "images": images, "duplicates": dups,
            "annotations": ann, "tray_dirs": tray_dirs,
            "folders_without_mapping": sorted(folders_scanned - set(ann["by_folder"])),
            "mapping_without_folder": sorted(k for k in ann["by_folder"] if k.split("/")[0] in tray_dirs and k not in folders_scanned)}


def mark_pair_duplicates(records: list[dict]) -> None:
    """Pair-level duplicates: samples whose topCam AND sideView files are byte-identical to another sample
    (e.g. the same physical images shipped in both the major and the minor tray folder). All records are
    kept (one per tray, as in the source dataset); `duplicate_group` = the smallest sample_id of the group
    lets the evaluation also report de-duplicated results. Samples sharing only one view are listed in
    `shares_view_with`."""
    by_pair, by_img = defaultdict(list), defaultdict(set)
    for r in records:
        by_pair[tuple(im["sha256"] for im in r["images"])].append(r["sample_id"])
        for im in r["images"]:
            by_img[im["sha256"]].add(r["sample_id"])
    group = {sid: min(ids) for ids in by_pair.values() if len(ids) > 1 for sid in ids}
    for r in records:
        r["duplicate_group"] = group.get(r["sample_id"])
        partial = set().union(*(by_img[im["sha256"]] for im in r["images"])) - {r["sample_id"]}
        partial -= {s for s, g in group.items() if g == r["duplicate_group"]} if r["duplicate_group"] else set()
        r["shares_view_with"] = sorted(partial)


def split_records(records: list[dict]) -> tuple[list[dict], list[dict]]:
    questions = [{"sample_id": r["sample_id"], "images": [dict(im) for im in r["images"]], "question": r["question"]}
                 for r in records]
    gt = [{"sample_id": r["sample_id"], "class_id": r["class_id"], "original_label": r["original_label"], "tray": r["tray"],
           "folder": r["folder"], "L1": r["answer"]["L1"], "L2": r["answer"]["L2"], "L3": r["answer"]["L3"],
           "variant_status": r["variant_status"], "review_status": r["review_status"], "l3_evaluable": r["l3_evaluable"],
           "duplicate_group": r["duplicate_group"], "notes": r["notes"]} for r in records]
    return questions, gt


def _jsonl_text(rows: list[dict]) -> str:
    return "".join(dumps_line(r) + "\n" for r in rows)


def images_digest(records: list[dict]) -> str:
    lines = sorted(f"{im['path']}\t{im['sha256']}" for r in records for im in r["images"])
    return sha256_text("\n".join(lines))


def audit_summary(d: dict) -> dict:
    recs, scans, images = d["records"], d["scans"], d["images"]
    per_folder = []
    valid_by_folder = Counter(f"{r['tray_dir']}/{r['folder']}" for r in recs)
    excl_by_folder = defaultdict(list)
    for e in d["excluded"]:
        excl_by_folder[f"{e['tray_dir']}/{e['folder']}"].append(e["reason"])
    for fs in scans:
        key = f"{fs.tray_dir}/{fs.folder}"
        e = d["annotations"]["by_folder"].get(key) or {}
        per_folder.append({"tray": TRAYS[fs.tray_dir][0], "folder": fs.folder, "class_id": e.get("class_id"),
                           "topCam_images": sum(len(v) for v in fs.files["topCam"].values()),
                           "sideView_images": sum(len(v) for v in fs.files["sideView"].values()),
                           "valid_pairs": valid_by_folder.get(key, 0), "excluded": dict(Counter(excl_by_folder.get(key, []))),
                           "unexpected_files": len(fs.unexpected), "missing_view_dirs": fs.missing_view_dirs})
    tray_stats = {}
    for t in d["tray_dirs"]:
        tk = TRAYS[t][0]
        rows = [p for p in per_folder if p["tray"] == tk]
        tray_stats[tk] = {"tray_dir": t, "tray_name": TRAYS[t][1], "class_folders": len(rows),
                          "topCam_images": sum(p["topCam_images"] for p in rows), "sideView_images": sum(p["sideView_images"] for p in rows),
                          "valid_pairs": sum(p["valid_pairs"] for p in rows),
                          "classes_with_valid_pairs": sum(1 for p in rows if p["valid_pairs"])}
    corrupt = [r for r in images.values() if not r["ok"]]
    reasons = Counter(e["reason"] for e in d["excluded"])
    ann_checks = d["annotations"]["checks"]
    unverified = sorted({(r["class_id"], r["original_label"], r["variant_status"], r["review_status"], r["notes"])
                         for r in recs if r["review_status"] != "draft_normalized" or r["variant_status"] != "specified"})
    dims = Counter(f"{r['width']}x{r['height']} {r['mode']}" for r in images.values() if r.get("width"))
    return {
        "trays": tray_stats,
        "totals": {"class_folders": len(scans), "images": len(images),
                   "topCam_images": sum(t["topCam_images"] for t in tray_stats.values()),
                   "sideView_images": sum(t["sideView_images"] for t in tray_stats.values()),
                   "valid_pairs": len(recs), "unpaired_or_excluded": sum(reasons.values()), "excluded_by_reason": dict(reasons),
                   "corrupt_images": len(corrupt), "unexpected_files": sum(len(fs.unexpected) for fs in scans),
                   "classes_in_experiment": len({r["class_id"] for r in recs}),
                   "class_folders_in_experiment": len({(r["tray_dir"], r["folder"]) for r in recs}),
                   "l3_evaluable_samples": sum(r["l3_evaluable"] for r in recs),
                   "l3_null_samples": sum(r["answer"]["L3"] is None for r in recs),
                   "samples_with_flagged_labels": sum(1 for r in recs if r["review_status"] != "draft_normalized" or r["variant_status"] == "needs_review"),
                   "samples_in_pair_duplicate_groups": sum(1 for r in recs if r["duplicate_group"]),
                   "pair_duplicate_groups": len({r["duplicate_group"] for r in recs if r["duplicate_group"]}),
                   "unique_samples_after_dedup": len({r["duplicate_group"] or r["sample_id"] for r in recs}),
                   "samples_sharing_one_view_only": sum(1 for r in recs if r["shares_view_with"])},
        "image_dimensions": dict(dims),
        "images_with_metadata_chunks": sum(1 for r in images.values() if r.get("has_metadata")),
        "per_folder": per_folder,
        "excluded": d["excluded"],
        "corrupt_images": [{"path": r["path"], "error": r["error"]} for r in corrupt],
        "unexpected_files": [u for fs in scans for u in fs.unexpected],
        "duplicates": d["duplicates"],
        "annotation_checks": {**ann_checks, "folders_without_mapping": d["folders_without_mapping"],
                              "mapping_without_folder": d["mapping_without_folder"]},
        "unverified_labels": [{"class_id": c, "original_label": o, "variant_status": v, "review_status": s, "notes": n}
                              for c, o, v, s, n in unverified],
        "family_counts": dict(Counter(r["answer"]["L1"] for r in recs)),
    }


def audit_markdown(a: dict, manifest: dict) -> str:
    t = a["totals"]
    L = [f"# UFG-SIC dual-view QA benchmark - dataset audit", "",
         f"Benchmark `{manifest['benchmark_id']}` v{manifest['benchmark_version']} - generated {manifest['created_at']}", "",
         "## Totals", "",
         "| metric | value |", "|---|---|"]
    for k, v in t.items():
        L.append(f"| {k} | {v} |")
    L += ["", "## Per tray", "", "| tray | name | class folders | topCam | sideView | valid pairs | classes with pairs |", "|---|---|---|---|---|---|---|"]
    for tk, s in a["trays"].items():
        L.append(f"| {tk} | {s['tray_name']} | {s['class_folders']} | {s['topCam_images']} | {s['sideView_images']} | {s['valid_pairs']} | {s['classes_with_valid_pairs']} |")
    L += ["", f"Image dimensions: {a['image_dimensions']}; images with metadata chunks: {a['images_with_metadata_chunks']}", ""]
    dup = a["duplicates"] or {}
    L += ["## Duplicates", "",
          f"* exact duplicate groups (SHA-256): {len(dup.get('exact_duplicate_groups', []))} "
          f"(across class folders: {len(dup.get('exact_duplicate_groups_cross_folder', []))})",
          f"* pair-level duplicate samples (both views byte-identical): {t['samples_in_pair_duplicate_groups']} samples in "
          f"{t['pair_duplicate_groups']} groups -> {t['unique_samples_after_dedup']} unique samples; sharing one view only: "
          f"{t['samples_sharing_one_view_only']}",
          f"* near-duplicate image pairs ({dup.get('dhash_bits')}-bit dHash, Hamming <= {dup.get('near_duplicate_threshold')}): within folder "
          f"{dup.get('near_duplicate_pairs_within_folder')}, across folders {len(dup.get('near_duplicate_pairs_cross_folder', []))}", ""]
    folders = Counter(" == ".join(sorted({"/".join(p.split("/")[:2]) for p in g})) for g in dup.get("exact_duplicate_groups_cross_folder", []))
    for k, v in folders.most_common():
        L.append(f"  * exact image copies ({v} images): {k}")
    for p in dup.get("near_duplicate_pairs_cross_folder", [])[:30]:
        L.append(f"  * near ({p['hamming']}): {p['a']} ~ {p['b']}")
    ac = a["annotation_checks"]
    L += ["", "## Ground-truth mapping checks", "",
          f"* answer file version: {ac.get('json_version')} (sha256 {str(ac.get('json_sha256'))[:12]})",
          f"* folders without mapping: {ac['folders_without_mapping'] or 'none'}",
          f"* mapping entries without folder: {ac['mapping_without_folder'] or 'none'}",
          f"* CSV vs JSON mismatches: {len(ac['csv_json_mismatches']) if ac.get('csv_json_mismatches') is not None else 'CSV not provided'}",
          f"* class_id with inconsistent answers across trays: {len(ac['inconsistent_class_answers'])}",
          f"* L2 under more than one L1: {ac['l2_with_multiple_l1'] or 'none'}",
          f"* identical normalized answers for different classes: {len(ac['identical_answers_for_different_classes'])}"]
    for x in ac["identical_answers_for_different_classes"]:
        L.append(f"  * {x['answer']} <- {x['class_ids']}")
    L += [f"* L2 types with both L3=null and specified-L3 classes: {ac['l2_with_null_and_specified_l3'] or 'none'}", "",
          f"Label policy (from the answer file): {ac.get('label_policy')}", "",
          "## Labels not yet verified (kept as-is; excluded from strict L3 scoring)", "",
          "| class_id | original label | variant_status | review_status | notes |", "|---|---|---|---|---|"]
    for u in a["unverified_labels"]:
        L.append(f"| {u['class_id']} | {u['original_label']} | {u['variant_status']} | {u['review_status']} | {u['notes']} |")
    L += ["", "## Excluded / unpaired", ""]
    if not a["excluded"]:
        L.append("none")
    for e in a["excluded"][:100]:
        L.append(f"* {e['reason']}: {e['tray_dir']}/{e['folder']} pair {e.get('pair_id')}")
    if a["unexpected_files"]:
        L += ["", "## Unexpected files", ""] + [f"* {u['path']}: {u['reason']}" for u in a["unexpected_files"][:100]]
    L += ["", "## Per class folder", "", "| tray | folder | class_id | topCam | sideView | valid pairs | excluded |", "|---|---|---|---|---|---|---|"]
    for p in a["per_folder"]:
        L.append(f"| {p['tray']} | {p['folder']} | {p['class_id']} | {p['topCam_images']} | {p['sideView_images']} | {p['valid_pairs']} | {p['excluded'] or ''} |")
    return "\n".join(L) + "\n"


def build_manifest(d: dict, texts: dict[str, str], version: str, dataset_root: Path, audit_sha: str | None) -> dict:
    recs = d["records"]
    ac = d["annotations"]["checks"]
    files = {n: {"sha256": sha256_text(texts[n]), "records": texts[n].count("\n")} for n in FILES}
    return {
        "benchmark_id": BENCHMARK_ID, "benchmark_version": version, "status": "frozen", "created_at": utc_now(),
        "dataset": "UFG-SIC (FGVC12 CVPR 2025)", "dataset_root_name": dataset_root.name, "tray_dirs": d["tray_dirs"],
        "views": list(VIEWS), "image_order": "Image 1 = topCam (top view), Image 2 = sideView (side view)",
        "pairing_rule": "same tray dir + same class folder + exact file-name prefix before _topCam/_sideView",
        "sample_id_rule": "ufg_{tray}_{sha256('UFG-SIC|'+tray_dir+'|'+folder)[:8]}_{pair_id}",
        "question": QUESTION,
        "ground_truth_version": {"answers_json_version": ac.get("json_version"), "answers_json_sha256": ac.get("json_sha256"),
                                 "answers_csv_sha256": ac.get("csv_sha256"), "ground_truth_sha256": files["ground_truth.jsonl"]["sha256"]},
        "files": files, "dataset_audit_json_sha256": audit_sha,
        "images_digest": images_digest(recs), "n_images": sum(len(r["images"]) for r in recs),
        "counts": {"samples": len(recs), "classes": len({r["class_id"] for r in recs}),
                   "class_folders": len({(r["tray_dir"], r["folder"]) for r in recs}),
                   "by_tray": dict(Counter(r["tray"] for r in recs)), "l3_evaluable": sum(r["l3_evaluable"] for r in recs),
                   "l3_null": sum(r["answer"]["L3"] is None for r in recs),
                   "flagged_labels": sum(1 for r in recs if r["review_status"] != "draft_normalized" or r["variant_status"] == "needs_review"),
                   "unique_samples_after_dedup": len({r["duplicate_group"] or r["sample_id"] for r in recs})},
        "content_hash": sha256_text(files["questions.jsonl"]["sha256"] + files["ground_truth.jsonl"]["sha256"]),
        "generator": {"script": "scripts/prepare_dataset.py", **{k: v for k, v in git_info().items() if k != "dirty_files"}},
    }


def write_benchmark(d: dict, out: Path, version: str, dataset_root: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    questions, gt = split_records(d["records"])
    texts = {"ufg_sic_dual_view_qa.jsonl": _jsonl_text(d["records"]), "questions.jsonl": _jsonl_text(questions),
             "ground_truth.jsonl": _jsonl_text(gt)}
    for n, txt in texts.items():
        (out / n).write_text(txt, encoding="utf-8")
    audit = audit_summary(d)
    manifest = build_manifest(d, texts, version, dataset_root, None)
    audit["benchmark"] = {"benchmark_id": BENCHMARK_ID, "benchmark_version": version, "created_at": manifest["created_at"]}
    write_json(out / "dataset_audit.json", audit)
    from ..common import sha256_file
    manifest["dataset_audit_json_sha256"] = sha256_file(out / "dataset_audit.json")
    (out / "dataset_audit.md").write_text(audit_markdown(audit, manifest), encoding="utf-8")
    # recorded development subset (seeded, tray/class round-robin, no byte-identical duplicates): the only
    # samples to look at while debugging pipelines; formal results are reported on the full benchmark
    from .questions import select
    dev = select(questions, limit=DEV_SUBSET["limit"], seed=DEV_SUBSET["seed"])
    dev_ids = [q["sample_id"] for q in dev]
    write_json(out / "splits" / DEV_SUBSET["file"], {"name": "dev30", **DEV_SUBSET, "benchmark_version": version, "sample_ids": dev_ids})
    manifest["dev_subset"] = {**DEV_SUBSET, "file": f"splits/{DEV_SUBSET['file']}", "n": len(dev_ids),
                              "sample_ids_sha256": sha256_text("\n".join(dev_ids)),
                              "usage": "python scripts/run_experiment.py --config <cfg> --sample-list benchmark/splits/" + DEV_SUBSET["file"]}
    write_json(out / "benchmark_manifest.json", manifest)
    return manifest


def verify_benchmark(d: dict, out: Path) -> dict:
    """Compare a freshly derived benchmark with the frozen files. Never writes into `out`."""
    manifest = read_json(out / "benchmark_manifest.json")
    questions, gt = split_records(d["records"])
    texts = {"ufg_sic_dual_view_qa.jsonl": _jsonl_text(d["records"]), "questions.jsonl": _jsonl_text(questions),
             "ground_truth.jsonl": _jsonl_text(gt)}
    rep = {"benchmark_version": manifest.get("benchmark_version"), "checked_at": utc_now(), "ok": True, "files": {}, "diffs": {}}
    for n in FILES:
        fp = out / n
        frozen_disk = fp.read_text(encoding="utf-8") if fp.exists() else None
        same_manifest = sha256_text(texts[n]) == manifest["files"][n]["sha256"]
        disk_ok = frozen_disk is not None and sha256_text(frozen_disk) == manifest["files"][n]["sha256"]
        rep["files"][n] = {"rederived_matches_manifest": same_manifest, "file_on_disk_matches_manifest": disk_ok}
        rep["ok"] &= same_manifest and disk_ok
    if images_digest(d["records"]) != manifest["images_digest"]:
        rep["ok"] = False
    rep["images_digest_matches"] = images_digest(d["records"]) == manifest["images_digest"]
    if not rep["ok"] and (out / "ufg_sic_dual_view_qa.jsonl").exists():
        from ..common import read_jsonl
        old = {r["sample_id"]: r for r in read_jsonl(out / "ufg_sic_dual_view_qa.jsonl")}
        new = {r["sample_id"]: r for r in d["records"]}
        rep["diffs"] = {"only_in_frozen": sorted(set(old) - set(new))[:200], "only_in_rederived": sorted(set(new) - set(old))[:200],
                        "changed": [{"sample_id": k, "fields": sorted(f for f in set(old[k]) | set(new[k]) if old[k].get(f) != new[k].get(f))}
                                    for k in sorted(set(old) & set(new)) if old[k] != new[k]][:200]}
    rep["benchmark_root"] = rel_to_bench(out)
    return rep

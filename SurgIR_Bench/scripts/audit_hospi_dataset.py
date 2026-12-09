#!/usr/bin/env python3
"""HOSPI external validation, phase 0: file inventory, image checks, duplicates and leakage audit.

  python scripts/audit_hospi_dataset.py [--dataset-root Hospitools_Dataset_DSLR] [--workers 8]

Reads every file of the dataset tree (not the folder names alone) and writes, all git-ignored:
  data/manifests/hospi_inventory_raw.jsonl   one row per image: label-free sample id, relative path, parsed folder levels,
                                             sha256, size, format, resolution, EXIF orientation, decode check, pHash / dHash,
                                             exact / near duplicate groups, previous exposure
  data/manifests/hospi_dirs.jsonl            every directory: depth, direct images, sub-directories, other files
  data/manifests/hospi_audit.json            duplicate and leakage results (inputs of the phase-0 report)
Hashes of the comparison sets (KB images, FineG references, UFG-SIC) are cached under data/hospi/_audit_cache.
No model is run, nothing is mapped to a class here (scripts/build_hospi_taxonomy.py does that).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import git_info, load_yaml, read_json, read_jsonl, resolve_path, utc_now, write_json, write_jsonl  # noqa: E402
from surgir_bench.dataset import hospi  # noqa: E402

PROTOCOL = "configs/hospi_external/protocol.yaml"
OWN_OUTPUT_PREFIXES = ("hospi_phase0_", "hospi_image_review", "hospi_frozen_kb", "ufgsic_single_view", "view_ablation_test_v2")
TEXT_EXTS = {".json", ".jsonl", ".csv", ".txt", ".md", ".yaml", ".yml", ".html", ".tsv", ".log"}


def hash_files(root: Path, rels: list[str], cache_path: Path, workers: int) -> dict[str, dict]:
    """image_record for each file, cached by (relative path, size, mtime)."""
    cache = {}
    if cache_path.exists():
        for r in read_jsonl(cache_path, tolerant=True):
            cache[(r["rel"], r["size"], r["mtime_ns"])] = r["record"]
    out, todo = {}, []
    stat = {}
    for rel in rels:
        st = (root / rel).stat()
        stat[rel] = (st.st_size, st.st_mtime_ns)
        hit = cache.get((rel, *stat[rel]))
        if hit is not None:
            out[rel] = hit
        else:
            todo.append(rel)
    if todo:
        tasks = [(str(root), r) for r in todo]
        if workers <= 1:
            done = map(hospi.record_task, tasks)
        else:
            pool = Pool(workers)
            done = pool.imap_unordered(hospi.record_task, tasks, chunksize=32)
        for k, (rel, rec) in enumerate(done, 1):
            out[rel] = rec
            if k % 2000 == 0:
                print(f"  {cache_path.stem}: {k}/{len(todo)} hashed", flush=True)
        if workers > 1:
            pool.close()
            pool.join()
        write_jsonl(cache_path, [{"rel": r, "size": stat[r][0], "mtime_ns": stat[r][1], "record": out[r]} for r in rels])
    return out


def image_files(root: Path, exclude: list[Path] = ()) -> list[str]:
    ex = [e.resolve() for e in exclude]
    rels = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in hospi.IMAGE_EXTS and not any(str(p.resolve()).startswith(str(e) + os.sep) for e in ex):
            rels.append(p.relative_to(root).as_posix())
    return sorted(rels)


def text_mentions(roots: list[Path], patterns: list[str], skip: list[Path]) -> dict:
    """Text files under roots whose content names HOSPI (file names / folder names of the dataset)."""
    pats = [p.lower().encode() for p in patterns]
    skip = [s.resolve() for s in skip]
    hits, scanned = defaultdict(list), 0
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in TEXT_EXTS or any(str(p.resolve()).startswith(str(s)) for s in skip):
                continue
            if any(part.startswith(OWN_OUTPUT_PREFIXES) for part in p.relative_to(r).parts):
                continue                                         # this study's own outputs (phase-0 reports, phase-2 runs)
            if p.stat().st_size > 500 * 2 ** 20:
                continue
            scanned += 1
            data = p.read_bytes().lower()
            found = [q.decode() for q in pats if q in data]
            if found:
                hits[str(p)].extend(found)
    return {"files_scanned": scanned, "files_with_mentions": {k: sorted(set(v)) for k, v in sorted(hits.items())}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--dataset-root", default=os.environ.get("SURGIR_HOSPI_ROOT"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--skip-text-search", action="store_true")
    a = ap.parse_args()
    proto = load_yaml(resolve_path(a.protocol))
    root = resolve_path(a.dataset_root or proto["dataset"]["root"])
    out_dir, cache_dir = resolve_path(proto["outputs"]["manifests"]), resolve_path(proto["outputs"]["audit_cache"])
    aud = proto["audit"]

    # ---- 1. full tree scan
    dirs, rels, others = hospi.scan_tree(root)
    print(f"{len(dirs)} directories, {len(rels)} image files, {len(others)} other files")
    recs = hash_files(root, rels, cache_dir / "hospi.jsonl", a.workers)

    # ---- 2. comparison sets (KB, references, UFG-SIC)
    comp = {}
    for name, p in aud["comparison_sets"].items():
        base = resolve_path(p)
        excl = [resolve_path(aud["comparison_sets"]["kb_v1_images"])] if name == "kb_later_versions" else []
        files = image_files(base, excl) if base.exists() else []
        comp[name] = {"root": p, "files": files, "records": hash_files(base, files, cache_dir / f"{name}.jsonl", a.workers) if files else {}}
        print(f"comparison set {name}: {len(files)} images")

    # ---- 3. rows, exact duplicates, near duplicates within HOSPI
    rows = []
    for rel in rels:
        rows.append({"sample_id": hospi.sample_id(rel), "image_path": rel, **hospi.parse_path(rel), **recs[rel]})
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise SystemExit("sample id collision")
    by_sha = defaultdict(list)
    for i, r in enumerate(rows):
        by_sha[r["image_sha256"]].append(i)
    exact_pairs = [(ix[0], j) for ix in by_sha.values() if len(ix) > 1 for j in ix[1:]]
    dup = hospi.component_ids([r["sample_id"] for r in rows], hospi.groups(len(rows), exact_pairs), "hdup-")
    valid = [i for i, r in enumerate(rows) if r["valid"]]
    ph = hospi.hex_to_u64([rows[i]["phash"] for i in valid])
    near = [(valid[i], valid[j], d) for i, j, d in hospi.near_pairs(ph, None, aud["near_duplicate_max_hamming"])]
    ndup = hospi.component_ids([r["sample_id"] for r in rows], hospi.groups(len(rows), near), "hnear-")
    for i, r in enumerate(rows):
        r["duplicate_group_id"], r["near_duplicate_group_id"] = dup[i], ndup[i]

    def pair_kind(i, j):
        a_, b_ = rows[i], rows[j]
        if a_["raw_label_path"] == b_["raw_label_path"]:
            return "same_folder"
        if a_["raw_label"] == b_["raw_label"]:
            return "same_label_other_folder"
        return "different_label"
    exact_kinds = Counter(pair_kind(i, j) for ix in by_sha.values() if len(ix) > 1 for i in ix for j in ix if i < j)
    near_kinds = Counter(pair_kind(i, j) for i, j, _ in near)
    cross_label_exact = sorted({tuple(sorted({rows[i]["raw_label_path"] for i in ix})) for ix in by_sha.values()
                                if len({rows[i]["raw_label_path"] for i in ix}) > 1})
    cross_label_near = Counter(tuple(sorted((rows[i]["raw_label_path"], rows[j]["raw_label_path"]))) for i, j, _ in near
                               if rows[i]["raw_label_path"] != rows[j]["raw_label_path"])

    # ---- 4. cross-dataset exact / near duplicates
    cross = {}
    for name, c in comp.items():
        recs_c = [(f, r) for f, r in c["records"].items() if r.get("valid")]
        sha_c = {r["image_sha256"]: f for f, r in c["records"].items()}
        exact_hits = [(rows[i]["sample_id"], sha_c[rows[i]["image_sha256"]]) for i in range(len(rows)) if rows[i]["image_sha256"] in sha_c]
        near_hits = []
        if recs_c:
            pc = hospi.hex_to_u64([r["phash"] for _, r in recs_c])
            for i, j, d in hospi.near_pairs(ph, pc, aud["cross_dataset_max_hamming"]):
                near_hits.append({"sample_id": rows[valid[i]]["sample_id"], "image_path": rows[valid[i]]["image_path"], "other": recs_c[j][0], "phash_hamming": d})
        cross[name] = {"root": c["root"], "n_images": len(c["files"]), "n_valid": len(recs_c), "exact_sha256_matches": exact_hits,
                       "phash_near_candidates": near_hits}
        print(f"  vs {name}: {len(exact_hits)} exact, {len(near_hits)} pHash<= {aud['cross_dataset_max_hamming']} candidates")

    # ---- 5. previous exposure (pilot) and text mentions
    pilot_paths = defaultdict(list)
    prefix = "SurgIR_Bench/" + Path(proto["dataset"]["root"]).name + "/"
    for p in aud["previous_exposure"]["pilot_predictions"]:
        pp = resolve_path(p)
        if pp.exists():
            for r in read_jsonl(pp):
                rel = r["path"].split(prefix, 1)[-1]
                pilot_paths[rel].append(p)
    idx = {r["image_path"]: r for r in rows}
    missing_pilot = sorted(p for p in pilot_paths if p not in idx)
    pilot_sha = {idx[p]["image_sha256"] for p in pilot_paths if p in idx}
    for r in rows:
        ev = []
        if r["image_path"] in pilot_paths:
            ev.append("hospi_retrieval_pilot_query")
        elif r["image_sha256"] in pilot_sha:
            ev.append("byte_identical_to_pilot_query")
        r["previously_exposed"] = bool(ev)
        r["exposure_evidence"] = ev
    mentions = None
    if not a.skip_text_search:
        roots = [resolve_path(p) for p in aud["previous_exposure"]["text_search_roots"]]
        mentions = text_mentions(roots, aud["previous_exposure"]["text_search_patterns"], [root])

    # ---- 6. write
    write_jsonl(out_dir / "hospi_inventory_raw.jsonl", rows)
    write_jsonl(out_dir / "hospi_dirs.jsonl", dirs)
    by_dom = defaultdict(lambda: {"directories": 0, "raw_labels": set(), "images": 0, "valid": 0, "unique_sha": set()})
    for d in dirs:
        if d["path"]:
            by_dom[d["path"].split("/")[0]]["directories"] += 1
    for r in rows:
        s = by_dom[r["speciality"]]
        s["images"] += 1
        s["valid"] += r["valid"]
        s["raw_labels"].add(r["raw_label_path"])
        if r["valid"]:
            s["unique_sha"].add(r["image_sha256"])
    stats = {k: {"directories": v["directories"], "raw_label_folders": len(v["raw_labels"]), "images": v["images"], "valid_images": v["valid"],
                 "unique_valid_images": len(v["unique_sha"])} for k, v in sorted(by_dom.items())}
    audit = {"version": hospi.VERSION, "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
             "protocol": a.protocol, "dataset_root_name": root.name, "thresholds": {k: aud[k] for k in ("hash_bits", "near_duplicate_max_hamming", "cross_dataset_max_hamming")},
             "tree": {"directories": len(dirs), "leaf_directories": sum(d["leaf"] for d in dirs), "empty_directories": [d["path"] for d in dirs if d["empty"]],
                      "non_leaf_with_images": [d["path"] for d in dirs if not d["leaf"] and d["n_images"]],
                      "leaf_without_images": [d["path"] for d in dirs if d["leaf"] and not d["n_images"]],
                      "depth_histogram": dict(sorted(Counter(d["depth"] for d in dirs).items())),
                      "image_folder_depth_histogram": dict(sorted(Counter(r["depth"] for r in rows).items())),
                      "other_files": others},
             "images": {"n": len(rows), "valid": sum(r["valid"] for r in rows), "invalid": [{"image_path": r["image_path"], "error": r["error"]} for r in rows if not r["valid"]],
                        "formats": dict(Counter(r["format"] for r in rows)), "modes": dict(Counter(r["mode"] for r in rows)),
                        "extensions": dict(Counter(r["image_path"].rsplit(".", 1)[-1] for r in rows)),
                        "resolutions": dict(Counter(f"{r['width']}x{r['height']}" for r in rows).most_common(20)),
                        "n_resolutions": len({(r["width"], r["height"]) for r in rows}),
                        "exif_orientation": {str(k): v for k, v in Counter(r["exif_orientation"] for r in rows).items()},
                        "file_name_patterns": dict(Counter("IMG_<n>" if r["file_prefix"] == "IMG_" else ("<label><n>" if r["file_seq"] is not None else "other")
                                                           for r in rows)),
                        "bytes_total": sum(r["bytes"] for r in rows)},
             "by_speciality": stats,
             "duplicates": {"exact_groups": len({r["duplicate_group_id"] for r in rows if r["duplicate_group_id"]}),
                            "images_in_exact_groups": sum(bool(r["duplicate_group_id"]) for r in rows),
                            "unique_valid_images": len({r["image_sha256"] for r in rows if r["valid"]}),
                            "exact_pair_kinds": dict(exact_kinds), "exact_cross_folder_sets": [list(x) for x in cross_label_exact],
                            "near_pairs": len(near), "near_pair_kinds": dict(near_kinds),
                            "near_groups": len({r["near_duplicate_group_id"] for r in rows if r["near_duplicate_group_id"]}),
                            "images_in_near_groups": sum(bool(r["near_duplicate_group_id"]) for r in rows),
                            "largest_near_groups": Counter(r["near_duplicate_group_id"] for r in rows if r["near_duplicate_group_id"]).most_common(10),
                            "near_cross_folder_pairs": [{"folders": list(k), "pairs": v} for k, v in cross_label_near.most_common()]},
             "cross_dataset": cross,
             "previous_exposure": {"pilot_images": sorted(pilot_paths), "pilot_images_missing_from_tree": missing_pilot,
                                   "pilot_folders": sorted({p.rsplit("/", 1)[0] for p in pilot_paths}),
                                   "images_flagged": sum(r["previously_exposed"] for r in rows), "text_mentions": mentions},
             "ground_truth_read": "folder names parsed into raw labels only; no mapping, no model"}
    write_json(out_dir / "hospi_audit.json", audit)
    print({k: audit["images"][k] for k in ("n", "valid")}, audit["by_speciality"])
    print("duplicates:", {k: audit["duplicates"][k] for k in ("exact_groups", "images_in_exact_groups", "unique_valid_images", "near_pairs", "near_groups")})
    print("exposure:", audit["previous_exposure"]["images_flagged"], "images;", "text files naming HOSPI:",
          len(mentions["files_with_mentions"]) if mentions else "skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())

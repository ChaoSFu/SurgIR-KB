#!/usr/bin/env python3
"""Build the retrieval dev / test splits: keep only samples whose GT type has FineG reference images, then split
them into dev and test inside every class (see src/surgir_bench/dataset/splits.py for the rules).

  python scripts/make_splits.py --dry-run                       # counts only, nothing written
  python scripts/make_splits.py                                 # writes benchmark/splits/{dev,test}_v2_seed42.json + manifest
  python scripts/make_splits.py --dev-units-per-class 3 --name v2k3 --dry-run

Benchmark construction side: reads ground_truth.jsonl, the SurgIR-KB label rules, the FineG KB reference images and the
frozen alias dictionary. Inference never reads these files; runs only receive the resulting sample list
(`run_experiment.py --sample-list`), and compare_runs.py restricts finished full runs to it (`--sample-list`).
Written splits are frozen: an existing split is never overwritten without --overwrite.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, utc_now, write_json)
from surgir_bench.dataset.splits import REASONS, class_eligibility, make_split, unit_of  # noqa: E402

REASON_TEXT = {"tray_not_selected": "tray not selected", "no_kb_type": "no KB type (label rules map it to no type)",
               "type_without_reference_images": "KB type without FineG reference images",
               "kb_name_not_scored_as_gt": "KB type name / aliases not scored as the GT L2 (frozen aliases)"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default="benchmark")
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."), help="SurgIR-KB repository root")
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    ap.add_argument("--trays", nargs="+", default=["major", "minor"], choices=["eye", "major", "minor"])
    ap.add_argument("--dev-units-per-class", type=int, default=2, help="image pairs per class in dev (duplicate pairs count once)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-dev", nargs="*", default=["benchmark/splits/dev30_seed42.json"],
                    help="sample lists already inspected during development: their eligible samples go to dev")
    ap.add_argument("--name", default="v2")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    bench, fineg, kb_root = resolve_path(a.benchmark), resolve_path(a.fineg_kb), resolve_path(a.kb_root)
    from surgir_bench.evaluation.normalization import load_aliases
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type, name_scores_as_gt
    gt = read_jsonl(bench / "ground_truth.jsonl")
    al = load_aliases(resolve_path(a.aliases))
    descs = {d["type_id"]: d for d in read_jsonl(fineg / "descriptions.jsonl")}
    n_refs = Counter(r["type_id"] for r in read_jsonl(fineg / "representatives.jsonl"))
    cmap = gt_class_to_kb_type(gt, kb_root)
    cls = class_eligibility(gt, a.trays, cmap, n_refs, lambda t, l2: name_scores_as_gt(descs.get(t) or {}, l2, al))
    eligible = {c for c, v in cls.items() if v["status"] == "eligible"}
    forced, forced_src = set(), []
    for f in a.force_dev or []:
        p = resolve_path(f)
        ids = read_json(p)["sample_ids"]
        forced |= set(ids)
        forced_src.append({"file": rel_to_bench(p), "sha256": sha256_file(p), "n": len(ids)})
    dev, test, per_class = make_split(gt, eligible, a.trays, forced, a.dev_units_per_class, a.seed)
    by_id = {g["sample_id"]: g for g in gt}
    pool_ids = set(dev) | set(test)
    dropped = [g for g in gt if g["sample_id"] not in pool_ids]
    why = Counter()
    for g in dropped:
        st = cls[g["class_id"]]["status"]
        why["tray_not_selected" if st == "eligible" or g["tray"] not in a.trays else st] += 1

    def side(ids):
        rows = [by_id[s] for s in ids]
        return {"samples": len(ids), "image_pairs": len({unit_of(r) for r in rows}), "classes": len({r["class_id"] for r in rows}),
                "by_tray": dict(sorted(Counter(r["tray"] for r in rows).items())), "by_L1": dict(sorted(Counter(r["L1"] for r in rows).items()))}

    counts = {"benchmark_samples": len(gt), "eligible_classes": len(eligible), "kept_samples": len(pool_ids),
              "dropped_samples": len(dropped), "dropped_by_reason": {r: why[r] for r in REASONS if why[r]},
              "dev": side(dev), "test": side(test),
              "forced_dev_samples_kept": len(forced & set(dev)), "forced_dev_samples_dropped": len(forced - pool_ids)}
    print(f"kept {len(pool_ids)}/{len(gt)} samples in {len(eligible)} classes; dropped {dict(why)}")
    print(f"dev  {counts['dev']['samples']} samples / {counts['dev']['image_pairs']} image pairs; by tray {counts['dev']['by_tray']}")
    print(f"test {counts['test']['samples']} samples / {counts['test']['image_pairs']} image pairs; by tray {counts['test']['by_tray']}")
    print(f"forced into dev: {counts['forced_dev_samples_kept']} kept, {counts['forced_dev_samples_dropped']} not eligible")
    if a.dry_run:
        return 0

    out = bench / "splits"
    stem = f"{a.name}_seed{a.seed}"
    files = {"dev": out / f"dev_{stem}.json", "test": out / f"test_{stem}.json", "manifest": out / f"splits_{stem}_manifest.json",
             "report": out / f"splits_{stem}.md"}
    if not a.overwrite and any(p.exists() for p in files.values()):
        print(f"split {stem} already exists (frozen) in {rel_to_bench(out)}; use --overwrite or another --name", file=sys.stderr)
        return 1
    bm = read_json(bench / "benchmark_manifest.json")
    fm = read_json(fineg / "fineg_kb_manifest.json")
    kb_git = git_info(kb_root)
    manifest = {
        "split_version": a.name, "created_at": utc_now(), "seed": a.seed, "dev_units_per_class": a.dev_units_per_class, "trays": a.trays,
        "criteria": ["tray in " + ", ".join(a.trays), "GT class maps to a SurgIR-KB type (audit label rules, unreviewed)",
                     "the type has FineG reference images", "the KB type name or an alias is scored L2-correct for the GT (frozen aliases)",
                     "dev/test split inside every class by image pair (duplicate groups never split); samples of the forced dev lists go to dev"],
        "inputs": {"benchmark_version": bm.get("benchmark_version"), "benchmark_content_hash": bm.get("content_hash"),
                   "ground_truth_sha256": sha256_file(bench / "ground_truth.jsonl"),
                   "fineg_kb_id": fm.get("fineg_kb_id"), "fineg_kb_content_hash": fm.get("content_hash"),
                   "aliases_version": al.version, "aliases_sha256": al.sha256,
                   "label_rules_sha256": sha256_file(kb_root / "configs/audit/label_rules.yaml"),
                   "taxonomy_sha256": sha256_file(kb_root / "configs/taxonomy.yaml"),
                   "surgir_kb_commit": kb_git.get("commit_sha"), "surgir_kb_dirty": kb_git.get("dirty"), "forced_dev": forced_src},
        "counts": counts,
        "files": {},
        "classes": [{**{k: v for k, v in c.items() if k != "trays"}, "trays": sorted(c["trays"]), **(per_class.get(cid) or {})}
                    for cid, c in sorted(cls.items())],
        "generator": {"script": "scripts/make_splits.py", **{k: v for k, v in git_info().items() if k != "dirty_files"}},
    }
    for part, ids in (("dev", dev), ("test", test)):
        write_json(files[part], {"name": f"{part}_{a.name}", "split_version": a.name, "seed": a.seed, "benchmark_version": bm.get("benchmark_version"),
                                 "n": len(ids), "sample_ids_sha256": sha256_text("\n".join(ids)), "manifest": files["manifest"].name, "sample_ids": ids})
        manifest["files"][part] = {"file": files[part].name, "n": len(ids), "sample_ids_sha256": sha256_text("\n".join(ids))}
    write_json(files["manifest"], manifest)
    files["report"].write_text(report(manifest), encoding="utf-8")
    for p in files.values():
        print(f"written: {rel_to_bench(p)}")
    return 0


def report(m: dict) -> str:
    c = m["counts"]
    L = [f"# Retrieval splits {m['split_version']} (seed {m['seed']})", "", "Criteria:", ""] + [f"* {x}" for x in m["criteria"]]
    L += ["", f"Kept {c['kept_samples']} of {c['benchmark_samples']} samples in {c['eligible_classes']} classes; dropped "
          + ", ".join(f"{n} ({REASON_TEXT[r]})" for r, n in c["dropped_by_reason"].items()) + ".", "",
          "| split | samples | image pairs | classes | by tray |", "|---|---|---|---|---|"]
    for part in ("dev", "test"):
        s = c[part]
        L.append(f"| {part} | {s['samples']} | {s['image_pairs']} | {s['classes']} | " + ", ".join(f"{k} {v}" for k, v in s["by_tray"].items()) + " |")
    L += ["", f"Forced into dev (already inspected): {c['forced_dev_samples_kept']} samples; not eligible: {c['forced_dev_samples_dropped']}.",
          "", "## Kept classes (GT -> KB mapping to review)", "",
          "| class_id | original label | GT L2 | KB type | refs | trays | dev | test |", "|---|---|---|---|---|---|---|---|"]
    for x in m["classes"]:
        if x["status"] == "eligible":
            L.append(f"| {x['class_id']} | {x['original_label']} | {x['L2']} | {x['kb_type']} | {x['n_refs']} | {','.join(x['trays'])} | "
                     f"{x['dev_samples']} | {x['test_samples']} |")
    L += ["", "## Dropped classes", "", "| class_id | original label | GT L2 | trays | samples | reason | KB type |", "|---|---|---|---|---|---|---|"]
    for x in sorted((x for x in m["classes"] if x["status"] != "eligible"), key=lambda x: (x["status"], x["class_id"])):
        L.append(f"| {x['class_id']} | {x['original_label']} | {x['L2']} | {','.join(x['trays'])} | {x['n_samples']} | "
                 f"{REASON_TEXT[x['status']]} | {x['kb_type'] or '-'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())

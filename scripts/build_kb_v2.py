#!/usr/bin/env python3
"""Build SurgIR-KB v2 (educational and discriminative layer) from the six fixed sources. KB v1 is never written.

  python scripts/build_kb_v2.py --stage all                 # acquire -> parse -> extract -> build -> compare -> review
  python scripts/build_kb_v2.py --stage acquire [--refresh] # polite fetch of the registered documents (cached, resumable)
  python scripts/build_kb_v2.py --stage parse               # segments + embedded images (images cached by the fetch log)
  python scripts/build_kb_v2.py --stage extract             # deterministic local extraction (configs/kb_v2/lexicon.yaml)
  python scripts/build_kb_v2.py --stage build               # records, contrasts, guidance, conflicts, review queue, manifest
  python scripts/build_kb_v2.py --stage compare             # KB v1 vs v2 + per-source contribution (reports/kb_v2/, local)
  python scripts/build_kb_v2.py --stage review              # local HTML review page (reports/kb_v2/kb_v2_review.html)

Outputs: data/kb_v2/{raw,manifests,derived,release}/ and reports/kb_v2/ (all git-ignored). Each stage reads the previous
stage's files, so any stage can be re-run alone. No LLM is called; no benchmark data is read.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.common.core import PROJECT_ROOT, load_yaml, read_jsonl  # noqa: E402
from surgir_kb.kb_v2 import build, compare, extract, pipeline, registry, release, review  # noqa: E402

REPORTS = PROJECT_ROOT / "reports" / "kb_v2"
STAGES = ("acquire", "parse", "extract", "build", "compare", "review")


def derived_bundle(reg: dict) -> dict:
    der = registry.storage(reg, "derived")
    return {k: read_jsonl(der / f"{k}.jsonl") for k in ("facts", "contrasts", "guidance", "aliases", "entities", "images")}


def v1_images() -> dict:
    v = PROJECT_ROOT / "data" / "processed" / "vision"
    full = {t.split(":", 1)[1] for r in read_jsonl(v / "global_rows.jsonl") for t in r.get("type_ids") or []}
    part = {t.split(":", 1)[1] for r in read_jsonl(v / "part_rows.jsonl") for t in r.get("type_ids") or []}
    return {"full": full, "part": part}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES + ("all",), required=True)
    ap.add_argument("--refresh", action="store_true", help="acquire: new snapshots even if a recent one exists")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    reg = registry.load_registry()
    tax = load_yaml(PROJECT_ROOT / "configs" / "taxonomy.yaml")
    stages = STAGES if a.stage == "all" else (a.stage,)
    before = registry.kb_v1_hash()
    for st in stages:
        if st == "acquire":
            res = pipeline.stage_acquire(reg, refresh=a.refresh)
            print("acquire:", [(r["source_id"], r["access_status"]) for r in res])
        elif st == "parse":
            print("parse:", pipeline.dump(pipeline.stage_parse(reg)))
        elif st == "extract":
            print("extract:", pipeline.dump(pipeline.stage_extract(reg)))
        elif st in ("build", "compare", "review"):
            d = derived_bundle(reg)
            built = build.build(d, lexicon=extract.load_lexicon())
            if st == "build":
                man = release.write(reg, built, d, tax)
                print("build:", pipeline.dump({k: man[k] for k in ("kb_version", "added_source_ids", "blocked_source_ids", "counts")}))
            rel = registry.storage(reg, "release")
            if st == "compare":
                man = json.loads((rel / "kb_v2_manifest.json").read_text())
                cmp = compare.compare(built, d, man, tax, v1_images())
                REPORTS.mkdir(parents=True, exist_ok=True)
                (REPORTS / "kb_v1_v2_comparison.json").write_text(json.dumps(cmp["metrics"], indent=1), encoding="utf-8")
                (REPORTS / "kb_source_contribution.json").write_text(json.dumps(cmp["source_contribution"], indent=1), encoding="utf-8")
                (REPORTS / "kb_coverage_details.json").write_text(json.dumps({k: cmp[k] for k in ("family_completeness", "attribute_coverage_v2",
                                                                                                    "types_without_contrast_v2")}, indent=1), encoding="utf-8")
                compare.write_csvs(REPORTS, cmp, built, read_jsonl(rel / "review_queue.jsonl"), built["gallery_types"])
                print("compare:", {k: (v if not isinstance(v, dict) else "...") for k, v in cmp["metrics"]["kb_v2"].items()})
            if st == "review":
                names = {t["id"]: t["name"] for t in tax["types"]}
                review.render(built, d, read_jsonl(rel / "source_registry.jsonl"), names, REPORTS / "kb_v2_review.html")
                print("review:", REPORTS / "kb_v2_review.html")
    after = registry.kb_v1_hash()
    if after != before:
        raise SystemExit(f"KB v1 content changed during the run: {before} -> {after}")
    print("KB v1 unchanged:", after["sha256"][:16], f"({after['n_files']} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

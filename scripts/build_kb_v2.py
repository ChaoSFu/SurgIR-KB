#!/usr/bin/env python3
"""Build SurgIR-KB v2 (educational and discriminative layer). KB v1 is never written; every run checks its hash.

Phase 1 (six fixed sources, rule extraction; the rule release data/kb_v2/release/ is frozen once built):
  --stage acquire | parse | extract | build | compare | review          (or --stage all)
Phase 2:
  --stage audit-sources                     access / scope / origin / authority / licence audit of S07-S14 (listed URLs only)
  --stage parse-phase2                      text of the audited phase-2 sources -> data/kb_v2/derived_phase2/
  --stage rules-new                         rule extraction over S01-S05 + phase-2 text -> release 'rules_plus_new'
  --stage llm-extract --llm-config FILE [--sources S01,S02,...] [--limit N] [--execute]
                                            LLM extraction (dry run without --execute) -> data/kb_v2/llm/<output_version>/
  --stage release --name NAME --from llm:VERSION[,llm:VERSION2]      KB release from LLM facts -> data/kb_v2/releases/NAME/
  --stage commons [--per-type N] [--max-types N]                     open-licence images from Wikimedia Commons
  --stage register-local --path FILE.pdf --id T01 --title TITLE      register a licensed local textbook (parsed only once
                                                                     its permissions are confirmed in the manifest)
  --stage compare-versions                  KB v1 / rules / rules_plus_new / LLM releases -> reports/kb_v2/kb_versions_comparison.*
  --stage review-queue [--release NAME]     prioritised human review page with decision export -> reports/kb_v2/
  --stage apply-reviews --file decisions.json   append reviewer decisions (history kept) -> data/kb_v2/reviews/review_log.jsonl
All outputs are git-ignored (data/kb_v2/, reports/kb_v2/). No benchmark image, GT, failure case or model result is read.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.common.core import PROJECT_ROOT, load_yaml, read_jsonl, write_jsonl  # noqa: E402
from surgir_kb.kb_v2 import (build, commons, compare, extract, llm_extract, local_books, permissions, pipeline, registry, release,  # noqa: E402
                             review, reviews, versions)

REPORTS = PROJECT_ROOT / "reports" / "kb_v2"
KB2 = PROJECT_ROOT / "data" / "kb_v2"
PHASE1 = ("acquire", "parse", "extract", "build", "compare", "review")
PHASE2 = ("audit-sources", "parse-phase2", "rules-new", "llm-extract", "release", "commons", "register-local", "compare-versions",
          "review-queue", "apply-reviews")


def derived_bundle(reg: dict, d: Path | None = None) -> dict:
    der = d or registry.storage(reg, "derived")
    return {k: read_jsonl(der / f"{k}.jsonl") if (der / f"{k}.jsonl").exists() else [] for k in ("facts", "contrasts", "guidance", "aliases", "entities", "images")}


def v1_images() -> dict:
    v = PROJECT_ROOT / "data" / "processed" / "vision"
    full = {t.split(":", 1)[1] for r in read_jsonl(v / "global_rows.jsonl") for t in r.get("type_ids") or []}
    part = {t.split(":", 1)[1] for r in read_jsonl(v / "part_rows.jsonl") for t in r.get("type_ids") or []}
    return {"full": full, "part": part}


def schema_lexicon() -> dict:
    lx = extract.load_lexicon()
    sch = llm_extract.load_schema()
    return {"attributes": {**{a: {"granularity": m["granularity"], "part": m["part"]} for a, m in sch["attributes"].items()}, **lx["attributes"]}}


def all_segments(reg: dict, ids: list[str]) -> list[dict]:
    segs = read_jsonl(registry.storage(reg, "derived") / "segments.jsonl")
    p2 = KB2 / "derived_phase2" / "segments.jsonl"
    segs += read_jsonl(p2) if p2.exists() else []
    for d in sorted((KB2 / "derived_local").glob("*/segments.jsonl")):
        segs += read_jsonl(d)
    return [s for s in segs if s["source_id"] in ids]


def write_release(reg, tax, name: str, bundle: dict, extraction: dict) -> dict:
    out = KB2 / "releases" / name
    if out.exists() and (out / "kb_v2_manifest.json").exists():
        old = json.loads((out / "kb_v2_manifest.json").read_text())
        hist = KB2 / "releases" / "_history"
        hist.mkdir(parents=True, exist_ok=True)
        (hist / f"{name}__{old['kb_version']}.json").write_text(json.dumps(old, indent=1), encoding="utf-8")   # keep the replaced manifest
    bundle = reviews.apply_to_bundle(bundle)                 # human decisions (if any): rejected items out, accepted verified
    built = build.build(bundle, lexicon=schema_lexicon())
    return release.write(reg, built, bundle, tax, out_dir=out, version=name, extraction=extraction)


def releases_available(reg) -> dict[str, Path]:
    out = {"rules_v1": registry.storage(reg, "release")}
    for d in sorted((KB2 / "releases").glob("*")):
        if (d / "kb_v2_manifest.json").exists() and not d.name.startswith("_"):
            out[d.name] = d
    return {k: v for k, v in out.items() if (v / "kb_v2_manifest.json").exists()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=PHASE1 + PHASE2 + ("all",), required=True)
    ap.add_argument("--refresh", action="store_true", help="acquire: new snapshots even if a recent one exists")
    ap.add_argument("--rebuild-rules", action="store_true", help="build: allow rebuilding the frozen rule release")
    ap.add_argument("--llm-config", help="llm-extract: configs/kb_v2/llm_extraction.local.yaml")
    ap.add_argument("--sources", help="llm-extract: comma-separated source ids (default S01-S05 + S08-S11 + registered textbooks)")
    ap.add_argument("--limit", type=int, help="llm-extract: first N chunks only (pilot)")
    ap.add_argument("--execute", action="store_true", help="llm-extract: actually call the endpoint (default: dry run)")
    ap.add_argument("--output-version", help="llm-extract: overrides output_version in the config (data/kb_v2/llm/<version>/)")
    ap.add_argument("--name", help="release: release name")
    ap.add_argument("--from", dest="src", help="release: llm:VERSION[,llm:VERSION2]")
    ap.add_argument("--release", default=None, help="review-queue: release name (default: newest)")
    ap.add_argument("--file", help="apply-reviews: exported decisions JSON")
    ap.add_argument("--path", help="register-local: PDF path")
    ap.add_argument("--id", help="register-local: textbook id (T01, T02, ...)")
    ap.add_argument("--title", help="register-local: title")
    ap.add_argument("--per-type", type=int, default=6)
    ap.add_argument("--max-types", type=int, default=40)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    reg = registry.load_full_registry()
    tax = load_yaml(PROJECT_ROOT / "configs" / "taxonomy.yaml")
    stages = PHASE1 if a.stage == "all" else (a.stage,)
    before = registry.kb_v1_hash()
    rep = PROJECT_ROOT / "SurgIR_Bench/knowledge/fineg_kb_v1/representatives.jsonl"     # the fixed 94-type space (type ids only)
    if a.stage in ("commons", "compare-versions") and not rep.exists():
        raise SystemExit(f"{a.stage} needs {rep.relative_to(PROJECT_ROOT)} (the fixed 94-type list); copy it from the machine that has it")
    gallery = sorted({r["type_id"].split(":", 1)[1] for r in read_jsonl(rep)}) if rep.exists() else []
    family_of = {t["id"]: t.get("family") for t in tax["types"]}
    for st in stages:
        if st == "acquire":
            print("acquire:", [(r["source_id"], r["access_status"]) for r in pipeline.stage_acquire(registry.load_registry(), refresh=a.refresh)])
        elif st == "parse":
            print("parse:", pipeline.dump(pipeline.stage_parse(registry.load_registry())))
        elif st == "extract":
            print("extract:", pipeline.dump(pipeline.stage_extract(registry.load_registry())))
        elif st in ("build", "compare", "review"):
            r1 = registry.load_registry()
            d = derived_bundle(r1)
            built = build.build(d, lexicon=extract.load_lexicon())
            rel = registry.storage(r1, "release")
            if st == "build":
                if (rel / "kb_v2_manifest.json").exists() and not a.rebuild_rules:
                    print("build: the rule release is frozen (data/kb_v2/release/); use --rebuild-rules to rebuild it on purpose")
                else:
                    man = release.write(r1, built, d, tax)
                    print("build:", pipeline.dump({k: man[k] for k in ("kb_version", "added_source_ids", "blocked_source_ids", "counts")}))
            if st == "compare":
                man = json.loads((rel / "kb_v2_manifest.json").read_text())
                cmp = compare.compare(built, d, man, tax, v1_images())
                REPORTS.mkdir(parents=True, exist_ok=True)
                (REPORTS / "kb_v1_v2_comparison.json").write_text(json.dumps(cmp["metrics"], indent=1), encoding="utf-8")
                (REPORTS / "kb_source_contribution.json").write_text(json.dumps(cmp["source_contribution"], indent=1), encoding="utf-8")
                compare.write_csvs(REPORTS, cmp, built, read_jsonl(rel / "review_queue.jsonl"), built["gallery_types"])
                print("compare: written to", REPORTS)
            if st == "review":
                names = {t["id"]: t["name"] for t in tax["types"]}
                review.render(built, d, read_jsonl(rel / "source_registry.jsonl"), names, REPORTS / "kb_v2_review.html")
                print("review:", REPORTS / "kb_v2_review.html")
        elif st == "audit-sources":
            print(pipeline.dump(pipeline.stage_audit_phase2(reg)))
        elif st == "parse-phase2":
            print(pipeline.dump(pipeline.stage_parse_phase2(reg)))
        elif st == "rules-new":
            out = KB2 / "derived_rules_plus_new"
            segs = all_segments(reg, ["S01", "S02", "S03", "S04", "S05", *registry.PHASE2_IDS])
            imgs = read_jsonl(registry.storage(reg, "derived") / "images.jsonl")
            ti = extract.TypeIndex(tax)
            ents = extract.build_entities(segs, imgs, ti)
            ex = extract.extract(segs, ents, ti, extract.load_lexicon(), {k: v["source_type"] for k, v in reg["sources"].items()})
            for f in ex["facts"]:
                s = reg["sources"][f["source_id"]]
                f.update(source_domain=s.get("domain", "human"), source_trust=s.get("trust"), knowledge_origin="source_fact")
            bundle = {**ex, "entities": list(ents.values()), "images": imgs}
            for k, v in bundle.items():
                write_jsonl(out / f"{k}.jsonl", v)
            man = write_release(reg, tax, "rules_plus_new", bundle, {"method": "deterministic rules (configs/kb_v2/lexicon.yaml)", "model": None})
            print("rules-new:", pipeline.dump(man["counts"]))
        elif st == "llm-extract":
            if not a.llm_config:
                raise SystemExit("--llm-config is required (copy configs/kb_v2/llm_extraction.example.yaml to configs/kb_v2/llm_extraction.local.yaml)")
            cfg = load_yaml(Path(a.llm_config))
            if a.output_version:
                cfg["output_version"] = a.output_version
            books = local_books.registered()
            reg_x = local_books.extend_registry(reg, books, permissions.load_manifest(cfg.get("source_permission_manifest")))
            ids = a.sources.split(",") if a.sources else ["S01", "S02", "S03", "S04", "S05", "S08", "S09", "S10", "S11", *books]
            res = llm_extract.run(cfg, reg_x, all_segments(reg_x, ids), ids, execute=a.execute, limit=a.limit)
            print("llm-extract:", pipeline.dump(res))
        elif st == "release":
            if not (a.name and a.src):
                raise SystemExit("--name and --from llm:VERSION[,llm:VERSION2] are required")
            bundle = {"facts": [], "contrasts": [], "guidance": [], "aliases": [], "entities": [], "images": read_jsonl(registry.storage(reg, "derived") / "images.jsonl")}
            runs = []
            for part in a.src.split(","):
                kind, ver = part.split(":", 1)
                if kind != "llm":
                    raise SystemExit("--from takes llm:VERSION items")
                d = llm_extract.load_version(ver)
                for k in ("facts", "contrasts", "guidance", "aliases", "entities"):
                    bundle[k] += d[k]
                rm = KB2 / "llm" / ver / "run_manifest.json"
                runs.append(json.loads(rm.read_text()) if rm.exists() else {"version": ver})
            model = sorted({f"{r.get('provider')}/{r.get('model_name')}" for r in runs})
            man = write_release(reg, tax, a.name, bundle, {"method": "LLM extraction (prompts/kb_v2_llm_facts_v1.txt) + deterministic validation",
                                                           "model": model, "prompt_version": llm_extract.PROMPT_VERSION,
                                                           "runs": [{k: r.get(k) for k in ("version", "created_at", "model_name", "endpoint_class", "facts")} for r in runs]})
            print("release:", pipeline.dump({"kb_version": man["kb_version"], **man["counts"]}))
        elif st == "commons":
            reg["fetch"]["max_requests_per_run"] = max(int(reg["fetch"]["max_requests_per_run"]), 1200)
            res = commons.harvest(reg, tax, set(gallery), per_type=a.per_type, max_types=a.max_types)
            out = KB2 / "commons"
            write_jsonl(out / "images.jsonl", res["images"])
            write_jsonl(out / "excluded.jsonl", res["excluded"])
            write_jsonl(out / "categories.jsonl", res["categories"])
            print("commons:", {"categories": len(res["categories"]), "open_images": len(res["images"]), "excluded": len(res["excluded"]), "requests": res["requests"]})
        elif st == "register-local":
            print(pipeline.dump(local_books.register(a.path, a.id, a.title)))
        elif st == "compare-versions":
            rels = releases_available(reg)
            rv = reviews.summary()
            res = versions.compare(rels, gallery, family_of, rv)
            com = KB2 / "commons" / "images.jsonl"
            res["commons_open_images"] = len(read_jsonl(com)) if com.exists() else 0
            REPORTS.mkdir(parents=True, exist_ok=True)
            (REPORTS / "kb_versions_comparison.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            (REPORTS / "kb_versions_comparison.md").write_text(reviews.versions_markdown(res), encoding="utf-8")
            print((REPORTS / "kb_versions_comparison.md").read_text())
        elif st == "review-queue":
            rels = releases_available(reg)
            name = a.release or list(rels)[-1]
            n = reviews.render_queue(rels[name], name, tax, REPORTS / f"kb_v2_review_queue_{name}.html")
            print(f"review-queue: {n} items -> {REPORTS / f'kb_v2_review_queue_{name}.html'}")
        elif st == "apply-reviews":
            if not a.file:
                raise SystemExit("--file decisions.json is required")
            print(pipeline.dump(reviews.apply(Path(a.file))))
    after = registry.kb_v1_hash()
    if after != before:
        raise SystemExit(f"KB v1 content changed during the run: {before} -> {after}")
    print("KB v1 unchanged:", after["sha256"][:16], f"({after['n_files']} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

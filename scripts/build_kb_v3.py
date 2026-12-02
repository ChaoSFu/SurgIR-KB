#!/usr/bin/env python
"""SurgIR-KB v3 - unified multimodal knowledge expansion (append-only; KB v1, KB v2 releases and LLM versions untouched).

Stages (each one alone; KB v1's content hash is checked before and after every run):
  registry       unified source registry + permissions  -> data/kb_v3/manifests/source_registry.jsonl, reports/kb_v3/
  audit-web      fetch the listed S08 / S09 chapter URLs and the S15 EyeRounds pages (robots, allow-list, no bypass)
  parse-web      S08 / S09 chapters (KB v2 parser) and S15 trays (structured parse; images as metadata only)
  parse-docs     local PDFs T01-T10: permission gate, section selection, page-aware segments, images, catalog rows
  qa             preprocessing quality report (segments, chunks, tokens, sections, images, products, duplicates)
  llm-extract    one source group (--group) through kb_v2.llm_extract (four stages, schema v2, permission-gated);
                 dry run unless --execute; output version v3_<group> unless --output-version
  release        KB v3 release (--name, --llm v3_existing_web,... ; --no-rules / --no-structured to leave parts out)
  compare        KB v1 / v2 rules / v3 metrics on the fixed 94 types and 313 same-family pairs, group contribution
  review-queue   unified review page for a release (one task per equivalent item)
The review decisions file goes through `scripts/build_kb_v2.py --stage apply-reviews --file FILE` (same log).
No benchmark image, GT, per-sample result, failure case or test_v2 file is read by any stage.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surgir_kb.common.core import PROJECT_ROOT, load_yaml, read_jsonl, write_jsonl  # noqa: E402
from surgir_kb.kb_v2 import extract, llm_extract, local_books, permissions, registry  # noqa: E402
from surgir_kb.kb_v3 import documents, fusion, metrics, review, sources, web  # noqa: E402

KB2 = PROJECT_ROOT / "data" / "kb_v2"
REPORTS = PROJECT_ROOT / "reports" / "kb_v3"
STAGES = ("registry", "audit-web", "parse-web", "parse-docs", "qa", "llm-extract", "release", "compare", "review-queue")
DEFAULT_MANIFEST = "configs/kb_v2/source_permissions.local.yaml"
V3_PROMPT, V3_SCHEMA = "kb_v3_llm_facts_v2", "configs/kb_v3/llm_schema_v2.yaml"


def v3_segments(reg: dict, ids: list[str]) -> list[dict]:
    """KB v2 segments (S01-S05; S10, S11) + v3 web chapters (S08, S09, S15) + local documents (T*)."""
    segs = read_jsonl(registry.storage(reg, "derived") / "segments.jsonl")
    p2 = KB2 / "derived_phase2" / "segments.jsonl"
    segs += [s for s in (read_jsonl(p2) if p2.exists() else []) if s["source_id"] not in ("S08", "S09")]   # v3 has their chapters
    w = sources.storage(reg["v3"], "derived") / "web" / "segments.jsonl"
    segs += read_jsonl(w) if w.exists() else []
    for d in sorted((KB2 / "derived_local").glob("*/segments.jsonl")):
        segs += read_jsonl(d)
    return [s for s in segs if s["source_id"] in ids]


def failed_chunks(version: str, output_version: str) -> set[str]:
    """Chunk ids a finished LLM version could not extract (invalid_json: e.g. the answer cut off at max_output_tokens)."""
    prev = KB2 / "llm" / version
    if not (prev / "run_manifest.json").exists():
        raise SystemExit(f"{prev} holds no finished run")
    if output_version == version:
        raise SystemExit("--output-version must be a new version, not the one being retried")
    return {e["chunk_id"] for e in read_jsonl(prev / "extractions.jsonl") if e["status"] != "success"}


def gallery_and_families(tax: dict) -> tuple[list[str], dict]:
    rep = PROJECT_ROOT / "SurgIR_Bench/knowledge/fineg_kb_v1/representatives.jsonl"
    if not rep.exists():
        raise SystemExit(f"{rep.relative_to(PROJECT_ROOT)} (the fixed 94-type list) is needed for this stage")
    return sorted({r["type_id"].split(":", 1)[1] for r in read_jsonl(rep)}), {t["id"]: t.get("family") for t in tax["types"]}


def qa(reg: dict, manifest: dict, max_chars: int = 6000) -> dict:
    ids = [s for g, v in reg["groups"].items() if g not in ("blocked", "open_media") for s in v]
    segs = v3_segments(reg, ids)
    out = {"sources": {}, "duplicates": {}}
    hashes = Counter(s.get("content_hash") or s["text"] for s in segs)
    for sid in ids:
        ss = [s for s in segs if s["source_id"] == sid]
        ck = llm_extract.chunks(ss, max_chars)
        d = permissions.decide(sid, reg["sources"][sid], "self_hosted", manifest)
        t = permissions.decide(sid, reg["sources"][sid], "third_party", manifest)
        row = {"group": sources.group_of(reg, sid), "segments": len(ss), "chars": sum(len(s["text"]) for s in ss), "chunks": len(ck),
               "approx_input_tokens": int(sum(len(c["text"]) for c in ck) / 3.5), "knowledge_kinds": dict(Counter(s.get("knowledge_kind", "instrument_text") for s in ss)),
               "segments_without_printed_page": sum(1 for s in ss if s.get("page") and not s.get("printed_page")),
               "duplicate_text_segments": sum(1 for s in ss if hashes[s.get("content_hash") or s["text"]] > 1),
               "self_hosted": d["allowed"], "third_party": t["allowed"], "gate_reason": d["reason"][:160]}
        dd = sources.storage(reg["v3"], "derived") / sid
        if dd.exists():
            secs = read_jsonl(dd / "sections.jsonl")
            row.update(sections={k: v for k, v in Counter(s["status"] for s in secs).items()}, images=len(read_jsonl(dd / "images.jsonl")),
                       products=len(read_jsonl(dd / "products.jsonl")))
        out["sources"][sid] = row
    books = read_jsonl(local_books.REG) if local_books.REG.exists() else []
    by_sha = Counter(b.get("sha256") for b in books if b.get("sha256"))
    out["duplicates"]["identical_local_files"] = [b["source_id"] for b in books if b.get("sha256") and by_sha[b["sha256"]] > 1]
    out["duplicates"]["karlmed_source_url"] = "T07 local file and its source URL are one document (not downloaded, counted once)"
    out["totals"] = {"segments": sum(r["segments"] for r in out["sources"].values()), "chunks": sum(r["chunks"] for r in out["sources"].values()),
                     "approx_input_tokens": sum(r["approx_input_tokens"] for r in out["sources"].values())}
    return out


def section_report(reg: dict) -> str:
    L = ["# PDF 章节筛选报告（KB v3）", "", "每份本地 PDF 的候选章节、筛选结果与理由（结构检查：词数 ≥ 120、结构术语 ≥ 2/百词、器械名词 ≥ 3）。不含原文。", ""]
    books = {r["source_id"]: r for r in (read_jsonl(local_books.REG) if local_books.REG.exists() else [])}
    for tid, d in reg["v3"]["documents"].items():
        b = books.get(tid, {})
        L += [f"## {tid} {d['document_title']}", "", f"* 状态：{b.get('status') or d.get('status')}；页数：{b.get('page_count')}；"
              f"片段：{b.get('segments')}；图片：{b.get('images')}；产品行：{b.get('products')}", ""]
        p = sources.storage(reg["v3"], "derived") / tid / "sections.jsonl"
        if p.exists():
            L += ["| 章节 | PDF 页 | 类型 | 结果 | 依据 | 词数 | 结构术语/百词 | 器械名词 |", "|---|---|---|---|---|---|---|---|"]
            for s in read_jsonl(p):
                c = s.get("check") or {}
                L.append(f"| {s['title'][:70]} | {s['start_page']}-{s['end_page']} | {s.get('kind') or '—'} | {s['status']} | {s['reason'][:80]} | "
                         f"{c.get('words', '—')} | {c.get('per_100_words', '—')} | {c.get('instrument_nouns', '—')} |")
            L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--sources", help="audit-web / parse-docs: comma-separated ids")
    ap.add_argument("--group", help="llm-extract: existing_web | additional_web | textbook | manufacturer_catalog | ophthalmic_education")
    ap.add_argument("--llm-config", help="llm-extract: configs/kb_v2/llm_extraction.local.yaml")
    ap.add_argument("--limit", type=int, help="llm-extract: first N chunks (pilot)")
    ap.add_argument("--execute", action="store_true", help="llm-extract: call the endpoint (default: dry run)")
    ap.add_argument("--output-version", help="llm-extract: default v3_<group>")
    ap.add_argument("--retry-failed-from", help="llm-extract: run only the chunks this finished version could not extract "
                                                "(status other than success); the output version must be a new one")
    ap.add_argument("--name", default="kb_v3", help="release / review-queue: release name")
    ap.add_argument("--llm", default="", help="release: comma-separated LLM versions (e.g. v3_existing_web,v3_textbook)")
    ap.add_argument("--no-rules", action="store_true")
    ap.add_argument("--no-structured", action="store_true")
    ap.add_argument("--rules-on-new", action="store_true", help="release: add the KB v2 rule lexicon over the new sources (baseline only)")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    a = ap.parse_args()
    reg = sources.load()
    tax = load_yaml(PROJECT_ROOT / "configs" / "taxonomy.yaml")
    manifest = permissions.load_manifest(a.manifest)
    before = registry.kb_v1_hash()
    REPORTS.mkdir(parents=True, exist_ok=True)
    if a.stage == "registry":
        rows = sources.unified_rows(reg, manifest)
        write_jsonl(sources.storage(reg["v3"], "manifests") / "source_registry.jsonl", rows)
        (REPORTS / "source_registry.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({r["source_id"]: [r["source_group"], r["access_status"], r["extraction_status"]] for r in rows}, ensure_ascii=False, indent=0))
    elif a.stage == "audit-web":
        sources.audit_web(reg, (a.sources or "S08,S09,S15").split(","))
    elif a.stage == "parse-web":
        web.parse_all(reg)
    elif a.stage == "parse-docs":
        ti = extract.TypeIndex(tax)
        for tid in (a.sources.split(",") if a.sources else list(reg["v3"]["documents"])):
            documents.register(reg, tid, manifest, ti)
        (REPORTS / "pdf_section_report.md").write_text(section_report(reg), encoding="utf-8")
    elif a.stage == "qa":
        res = qa(reg, manifest)
        (REPORTS / "preprocessing_qa.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        (REPORTS / "pdf_section_report.md").write_text(section_report(reg), encoding="utf-8")
        print(json.dumps(res["totals"]), "->", REPORTS / "preprocessing_qa.json")
    elif a.stage == "llm-extract":
        if not (a.group and a.llm_config):
            raise SystemExit("--group and --llm-config are required")
        ids = [s for s in reg["groups"][a.group] if s not in reg["groups"]["blocked"]]
        cfg = load_yaml(Path(a.llm_config))
        cfg.setdefault("prompt", V3_PROMPT)
        cfg.setdefault("schema", V3_SCHEMA)
        cfg["output_version"] = a.output_version or f"v3_{a.group}"
        cfg.setdefault("source_permission_manifest", a.manifest)
        only = None
        if a.retry_failed_from:
            only = failed_chunks(a.retry_failed_from, cfg["output_version"])
            cfg["retry_of"] = {"version": a.retry_failed_from, "chunks": sorted(only)}
        if only == set():
            print(f"{a.retry_failed_from}: every chunk was extracted, nothing to retry")
        else:
            res = llm_extract.run(cfg, reg, v3_segments(reg, ids), ids, execute=a.execute, limit=a.limit, only_chunks=only)
            print(json.dumps(res, indent=1, ensure_ascii=False, default=str)[:6000])
    elif a.stage == "release":
        new_ids = [x for g in ("additional_web", "textbook", "manufacturer_catalog", "ophthalmic_education") for x in reg["groups"][g]
                   if x not in ("S10", "S11")]                      # S10 / S11 are already in the KB v2 rule facts
        fusion.release_v3(reg, tax, a.name, [v for v in a.llm.split(",") if v], with_rules=not a.no_rules, with_structured=not a.no_structured,
                          rules_new_segments=[s for s in v3_segments(reg, new_ids) if s.get("knowledge_kind", "instrument_text") == "instrument_text"]
                          if a.rules_on_new else None)
    elif a.stage == "compare":
        gallery, fam = gallery_and_families(tax)
        rels = {"kb_v2_rules_v1": registry.storage(reg, "release")}
        p = KB2 / "releases" / "rules_plus_new"
        if (p / "kb_v2_manifest.json").exists():
            rels["kb_v2_rules_plus_new"] = p
        for d in sorted(sources.storage(reg["v3"], "releases").glob("*")):
            if (d / "kb_v3_manifest.json").exists() and not d.name.startswith("_"):
                rels[d.name] = d
        res = metrics.compare(rels, gallery, fam, fusion.text_attributes(), [rels["kb_v2_rules_v1"]] + ([rels["kb_v2_rules_plus_new"]] if "kb_v2_rules_plus_new" in rels else []))
        (REPORTS / "kb_v1_v2_v3_comparison.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        print(json.dumps({k: (v.get("supported") if isinstance(v, dict) and "supported" in v else v) for k, v in res.items()}, indent=1, ensure_ascii=False)[:5000])
    elif a.stage == "review-queue":
        gallery, _ = gallery_and_families(tax)
        rel = sources.storage(reg["v3"], "releases") / a.name
        names = {t["id"]: t["name"] for t in tax["types"]}
        n = review.render(rel, a.name, set(gallery), names, REPORTS / f"kb_v3_review_queue_{a.name}.html")
        print(f"review-queue: {n} items -> {REPORTS / f'kb_v3_review_queue_{a.name}.html'}")
    after = registry.kb_v1_hash()
    if after != before:
        raise SystemExit(f"KB v1 content changed during the run: {before} -> {after}")
    print("KB v1 unchanged:", after["sha256"][:16], f"({after['n_files']} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

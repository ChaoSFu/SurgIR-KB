"""Stage orchestration: audit -> prepare -> extract -> aggregate -> validate -> index.

All stages write to <output.root>/staging/. Only `index` publishes, and only a staging build that passed
validation (same build hash): the release files are written to <root>/releases/<version>/ and copied into <root>/
with the manifest written last; the previous release stays in releases/. A failed or partial build therefore
never overwrites the published knowledge base. Indexes are built into a temporary directory and swapped in.
"""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path

import hashlib

from ..common.core import PROJECT_ROOT, load_yaml, read_json, read_jsonl, sha256_text, utc_now, write_json, write_jsonl
from .schema import SourceDocument, TEXT_KB_SCHEMA_VERSION, TextFact
from .vocabulary import load_vocab

DEFAULT_CONFIG = PROJECT_ROOT / "configs/text_kb.example.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
RELEASE_FILES = ("sources.jsonl", "source_facts.jsonl", "product_cards.jsonl", "family_cards.jsonl", "type_cards.jsonl", "variant_cards.jsonl",
                 "retrieval_corpus.jsonl", "image_text_links.jsonl", "unresolved_conflicts.jsonl", "review_queue.jsonl", "name_dictionary.jsonl",
                 "rejected_facts.jsonl")


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path | None) -> dict:
    cfg = load_yaml(DEFAULT_CONFIG)
    if path and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        cfg = _merge(cfg, load_yaml(path))
    return cfg


class Paths:
    def __init__(self, cfg: dict, root: Path = PROJECT_ROOT, kb_root: Path | None = None):
        o = cfg.get("output") or {}
        self.kb_root = kb_root or root                      # where data/processed + data/manifests are read from
        self.root = _abs(o.get("root", "data/text_knowledge"), root)
        self.staging = self.root / "staging"
        self.index = _abs(o.get("index_root", "indexes/text"), root)
        self.reports = _abs(o.get("report_root", "reports/text_kb"), root)
        self.llm = self.root / "llm"


def _abs(p, root):
    q = Path(p)
    return q if q.is_absolute() else root / q


# ------------------------------------------------------------------------------------------------ stages
def stage_audit(cfg: dict, P: Paths, kb_root: Path | None = None) -> dict:
    kb_root = kb_root or P.kb_root
    from .audit import source_audit
    from .sources import build_source_documents
    vocab = load_vocab()
    docs = build_source_documents(vocab.admin_labels, kb_root)
    rep = source_audit(docs, kb_root)
    write_json(P.reports / "source_audit.json", rep)
    return rep


def stage_prepare(cfg: dict, P: Paths, kb_root: Path | None = None) -> dict:
    kb_root = kb_root or P.kb_root
    from .deterministic import legacy_to_text_facts
    from .sources import build_source_documents
    vocab = load_vocab()
    docs = build_source_documents(vocab.admin_labels, kb_root)
    legacy = read_jsonl(kb_root / "data/processed/facts.jsonl")
    facts, rejected = legacy_to_text_facts({d.product_id: d for d in docs}, legacy, vocab)
    P.staging.mkdir(parents=True, exist_ok=True)
    write_jsonl(P.staging / "source_documents.jsonl", [d.model_dump() for d in docs])
    write_jsonl(P.staging / "sources.jsonl", [f.model_dump() for d in docs for f in d.fields])
    write_jsonl(P.staging / "facts_rule.jsonl", [f.model_dump() for f in facts])
    write_jsonl(P.staging / "rejected_facts_rule.jsonl", rejected)
    return {"products": len(docs), "source_fields": sum(len(d.fields) for d in docs), "rule_facts": len(facts), "rule_facts_rejected": len(rejected),
            "rejection_reasons": dict(Counter(r["reason"] for r in rejected))}


def load_docs(P: Paths) -> list[SourceDocument]:
    p = P.staging / "source_documents.jsonl"
    if not p.exists():
        raise FileNotFoundError("staging/source_documents.jsonl missing - run --stage prepare first")
    return [SourceDocument.model_validate(r) for r in read_jsonl(p)]


def stage_extract(cfg: dict, P: Paths, limit: int | None = None, resume: bool = True, yes: bool = False, responder=None, log=print,
                  sample: str | None = None) -> dict:
    from .extract import run_extraction
    from .llm import TextKBLLMClient
    lc = cfg.get("llm") or {}
    if not lc.get("enabled", True):
        return {"skipped": "llm.enabled is false"}
    client = TextKBLLMClient(lc, P.llm / "cache.sqlite", P.llm / "usage_ledger.jsonl", (cfg.get("extraction") or {}).get("cache_enabled", True), responder)
    rep = run_extraction(load_docs(P), load_vocab(), cfg, client, P.staging, limit=limit, resume=resume, yes=yes, log=log, sample=sample,
                         seed=int((cfg.get("review") or {}).get("seed", 42)))
    write_json(P.reports / "extraction_report.json", {**rep, "created_at": utc_now()})
    return rep


def stage_aggregate(cfg: dict, P: Paths) -> dict:
    from .aggregate import aggregate
    from .corpus import build_corpus, image_text_links
    from .extract import current_llm_facts
    vocab = load_vocab()
    docs = load_docs(P)
    rule = [TextFact.model_validate(r) for r in read_jsonl(P.staging / "facts_rule.jsonl")]
    llm, llm_rej, llm_sum = current_llm_facts(P.staging)
    facts = {f.fact_id: f for f in rule + llm}
    cards = aggregate(docs, list(facts.values()), vocab)
    corpus, counts = build_corpus(cards, vocab, "pending")
    build_hash = sha256_text(json.dumps(sorted(facts), ensure_ascii=False) + "".join(d.source_hash for d in docs) + vocab.version +
                             sha256_text("\n".join(d.document_id + "\t" + d.text for d in corpus)))[:12]
    version = f"text_kb-{TEXT_KB_SCHEMA_VERSION}+{build_hash}"
    for d in corpus:
        d.knowledge_version = version
    roles = {}
    im = P.kb_root / "data/manifests/images.jsonl"
    if im.exists():
        roles = {r["image_id"]: r.get("image_role") for r in read_jsonl(im)}
    links = image_text_links(cards, roles)
    S = P.staging
    write_jsonl(S / "source_facts.jsonl", [f.model_dump() for f in facts.values()])
    for name in ("product_cards", "variant_cards", "type_cards", "family_cards"):
        write_jsonl(S / f"{name}.jsonl", [c.model_dump() for c in cards[name].values()])
    write_jsonl(S / "retrieval_corpus.jsonl", [d.model_dump() for d in corpus])
    write_jsonl(S / "image_text_links.jsonl", links)
    write_jsonl(S / "unresolved_conflicts.jsonl", cards["conflicts"])
    write_jsonl(S / "review_queue.jsonl", cards["review_queue"])
    write_jsonl(S / "name_dictionary.jsonl", cards["name_dictionary"])
    write_jsonl(S / "rejected_facts.jsonl", read_jsonl(S / "rejected_facts_rule.jsonl") + llm_rej)
    by_method = Counter(f.extraction_method.split(":")[0] for f in facts.values())
    manifest = {"knowledge_version": version, "build_hash": build_hash, "built_at": utc_now(), "schema_version": TEXT_KB_SCHEMA_VERSION,
                "vocabulary_version": vocab.version, "taxonomy_version": cards["taxonomy_version"], "status": "staging",
                "sources": {"products": len(docs), "source_fields": sum(len(d.fields) for d in docs)},
                "facts": {"total": len(facts), "by_method": dict(by_method), "llm_rejected": len(llm_rej)},
                "llm_extraction": {**llm_sum, "status": "not_run" if not llm_sum["products_extracted"] else "partial_or_complete"},
                "cards": counts, "corpus_documents": len(corpus), "image_text_links": len(links),
                "unresolved_conflicts": len(cards["conflicts"]), "review_queue": len(cards["review_queue"]),
                "review_status": "unreviewed (automatic checks only)",
                "files": {n: sha256_file(S / n) for n in RELEASE_FILES if (S / n).exists()}}
    write_json(S / "build_manifest.json", manifest)
    return {k: manifest[k] for k in ("knowledge_version", "facts", "llm_extraction", "cards", "corpus_documents", "unresolved_conflicts", "review_queue")}


def stage_validate(cfg: dict, P: Paths, allow_mock: bool = False) -> dict:
    from .validate import review_samples, validate_build
    m = read_json(P.staging / "build_manifest.json")
    if not m:
        raise FileNotFoundError("staging/build_manifest.json missing - run --stage aggregate first")
    rep = validate_build(P.staging, allow_mock=allow_mock, images_manifest=P.kb_root / "data/manifests/images.jsonl")
    rep.update(knowledge_version=m["knowledge_version"], build_hash=m["build_hash"], validated_at=utc_now())
    rv = cfg.get("review") or {}
    rep["manual_review_samples"] = review_samples(P.staging, P.reports / "manual_review_samples.csv", rv.get("sample_size", 60), rv.get("seed", 42),
                                                  P.kb_root)
    write_json(P.reports / "validation_report.json", rep)
    write_json(P.staging / "validation_status.json", {"passed": rep["passed"], "build_hash": m["build_hash"], "files": m["files"],
                                                       "validated_at": rep["validated_at"]})
    return {"passed": rep["passed"], "failed_checks": [k for k, v in rep["checks"].items() if v["status"] == "fail"],
            "warnings": {k: v["n_violations"] for k, v in rep["checks"].items() if v["status"] == "warn"}, "stats": rep["stats"]}


def stage_index(cfg: dict, P: Paths) -> dict:
    st = read_json(P.staging / "validation_status.json")
    m = read_json(P.staging / "build_manifest.json")
    if not st or not st.get("passed") or st.get("build_hash") != (m or {}).get("build_hash"):
        raise RuntimeError("the staging build has not passed validation (run --stage validate); nothing was published")
    changed = [n for n, h in st["files"].items() if sha256_file(P.staging / n) != h]
    if changed:
        raise RuntimeError(f"staging files changed after validation: {changed}; re-run validate")
    version = m["knowledge_version"]
    rel = P.root / "releases" / version
    rel.mkdir(parents=True, exist_ok=True)
    for n in RELEASE_FILES:
        if (P.staging / n).exists():
            shutil.copy2(P.staging / n, rel / n)
    manifest = {**m, "status": "released", "released_at": utc_now(), "validation": {"passed": True, "validated_at": st["validated_at"]}}
    write_json(rel / "knowledge_manifest.json", manifest)
    old = read_json(P.root / "knowledge_manifest.json")
    for n in RELEASE_FILES:                                   # copy into the top level; manifest last
        if (rel / n).exists():
            tmp = P.root / f".{n}.tmp"
            shutil.copy2(rel / n, tmp)
            os.replace(tmp, P.root / n)
    write_json(P.root / "knowledge_manifest.json", manifest)
    idx = _build_indexes(cfg, P, version)
    return {"published": version, "previous": (old or {}).get("knowledge_version"), "release_dir": str(rel), "indexes": idx}


def _build_indexes(cfg: dict, P: Paths, version: str) -> dict:
    from .retrieval import BM25Index, DenseIndex, EmbeddingClient
    corpus = read_jsonl(P.root / "retrieval_corpus.jsonl")
    tmp = P.index.parent / (P.index.name + ".tmp_build")
    if tmp.exists():
        shutil.rmtree(tmp)
    BM25Index().fit([(d["document_id"], d["text"]) for d in corpus]).save(tmp / "bm25")
    write_json(tmp / "bm25" / "meta.json", {"knowledge_version": version, "n_docs": len(corpus), "built_at": utc_now()})
    out = {"bm25_docs": len(corpus), "dense": "disabled"}
    ec = cfg.get("embedding") or {}
    if ec.get("enabled"):
        emb = EmbeddingClient(ec)
        vec = emb.embed([d["text"] for d in corpus])
        DenseIndex([d["document_id"] for d in corpus], vec, {"knowledge_version": version, "embedding": emb.describe(),
                                                              "dim": int(vec.shape[1])}).save(tmp / "dense")
        out["dense"] = {"docs": len(corpus), "dim": int(vec.shape[1])}
    if P.index.exists():
        shutil.rmtree(P.index)
    P.index.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, P.index)
    return out


def write_report(P: Paths) -> Path:
    """Statistics-only Markdown report (no manufacturer text)."""
    a = read_json(P.reports / "source_audit.json") or {}
    v = read_json(P.reports / "validation_report.json") or {}
    e = read_json(P.reports / "extraction_report.json") or {}
    m = read_json(P.root / "knowledge_manifest.json") or read_json(P.staging / "build_manifest.json") or {}
    L = ["# SurgIR-KB Text Knowledge Base - build report", "", f"knowledge version: `{m.get('knowledge_version')}` ({m.get('status')})", ""]
    if a:
        L += ["## Source audit", "", "| manufacturer | products | SKUs | knowledge fields | description completeness | structured spec completeness | with images | typed |",
              "|---|---|---|---|---|---|---|---|"]
        for k, s in a["manufacturers"].items():
            L.append(f"| {k} | {s['products']} | {s['skus']} | {s['knowledge_relevant_fields']} | {s['description_completeness']} | "
                     f"{s['structured_spec_completeness']} | {s['products_with_images']} | {s['products_with_instrument_type']} |")
        L += ["", "Known issues:", ""] + [f"* {x}" for x in a["known_issues"]]
    if m:
        L += ["", "## Knowledge base", "", f"* facts: {json.dumps(m.get('facts'))}", f"* LLM extraction: {json.dumps(m.get('llm_extraction'))}",
              f"* cards: {json.dumps(m.get('cards'))}", f"* corpus documents: {m.get('corpus_documents')}, image-text links: {m.get('image_text_links')}",
              f"* unresolved conflicts: {m.get('unresolved_conflicts')}, review queue: {m.get('review_queue')}", f"* review status: {m.get('review_status')}"]
    if e:
        L += ["", "## LLM extraction", "", f"* plan: {json.dumps(e.get('plan'))}", f"* stats: {json.dumps(e.get('stats'))}",
              f"* model: {e.get('model')}, method: {e.get('method')}"]
    if v:
        L += ["", f"## Validation: {'PASSED' if v.get('passed') else 'FAILED'}", "", "| check | severity | status | violations |", "|---|---|---|---|"]
        for k, c in v["checks"].items():
            L.append(f"| {k} | {c['severity']} | {c['status']} | {c['n_violations']} |")
        L += ["", v.get("note", ""), f"Manual review samples: {v.get('manual_review_samples')} rows (reports/text_kb/manual_review_samples.csv, local only)."]
    p = P.reports / "report.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p

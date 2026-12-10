"""Phase 9A: preparation of the LLM-assisted G3 extraction (round-1 product-level pipeline, reused unchanged).

* The historical pipeline is surgir_kb.text_kb (prompt text_knowledge_extraction_v2, strict JSON schema, source
  verification of every fact, SQLite cache, usage ledger). It reads <kb_root>/data/processed/products/*.jsonl,
  <kb_root>/data/processed/facts.jsonl and <kb_root>/data/manifests/images.jsonl; here kb_root is a read-only *view* of
  the G3 storage (filtered copies, never the KB v1 files), and every output goes to data/kb_extension_g3/text_kb_llm/.
* Batch = G3 products whose source allows third-party LLM processing under the owner's KB v3 policy and whose product
  identity is not under review (AMBIGUOUS products are never sent: the LLM must not resolve an identity).
* Images are never sent. Real calls need --owner-approved and the API key from the environment (never stored).
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, write_jsonl
from . import CONFIG_DIR, DATA_DIR

LLM_DIR = PROJECT_ROOT / "data" / "kb_extension_g3_llm_v1"      # the candidate version kb_v1_extended_g3_llm_v1 (rule version untouched)
OUT = LLM_DIR / "text_kb_llm"
VIEW = LLM_DIR / "view"
SOURCE_FILE = {"aesculap": "G3-S01", "kls_martin": "G3-S02", "sklar": "G3-S03"}
KB_V3_MANUFACTURER = {"G3-S01": "M01", "G3-S02": "M03", "G3-S03": "M02"}    # same sites as the KB v1 manufacturers


def llm_permission(registry: dict) -> dict:
    """Per G3 source: may its text be sent to a third-party LLM? Decided by the owner's KB v3 llm_policy (2026-12-01)
    for the same manufacturer sites, and by the G3 registry statuses for every other source."""
    v3 = load_yaml(PROJECT_ROOT / "configs" / "kb_v3" / "sources_v3.yaml")["llm_policy"]
    allowed = set(v3["third_party_llm_allowed"])
    out = {}
    for sid, s in registry["sources"].items():
        if sid in KB_V3_MANUFACTURER:
            ok = KB_V3_MANUFACTURER[sid] in allowed and s["local_research_use_status"] == "allowed_local_research"
            out[sid] = {"third_party_llm": "allowed_by_owner_policy" if ok else "not_allowed",
                        "basis": f"KB v3 llm_policy ({v3['decided_by']}): {KB_V3_MANUFACTURER[sid]} listed; terms do not prohibit AI use; non-commercial research"}
        elif s["automated_extraction_status"] == "not_allowed":
            out[sid] = {"third_party_llm": "not_allowed", "basis": "terms prohibit automated access / data mining"}
        elif s["local_research_use_status"] == "allowed_local_research":
            out[sid] = {"third_party_llm": "not_needed", "basis": "local document already registered; only incidental G3 mentions (no extraction planned)"}
        else:
            out[sid] = {"third_party_llm": "PERMISSION_BLOCKED" if s["local_research_use_status"] == "pending_permission" else "UNAVAILABLE",
                        "basis": f"local research use {s['local_research_use_status']}; nothing acquired"}
    return out


def build_view(registry: dict) -> dict:
    """Filtered read-only copies in the layout the text-KB pipeline expects. -> batch statistics."""
    perm = llm_permission(registry)
    review = {r["product_id"] for r in read_jsonl(DATA_DIR / "review" / "identity_decisions.jsonl") if r.get("decision") != "confirmed"}
    norm = {n["product_id"]: n for n in read_jsonl(DATA_DIR / "semantic" / "normalized_products_g3.jsonl")}
    if VIEW.exists():
        shutil.rmtree(VIEW)
    (VIEW / "data" / "processed" / "products").mkdir(parents=True)
    (VIEW / "data" / "manifests").mkdir(parents=True)
    stats = Counter()
    keep = set()
    for src, sid in SOURCE_FILE.items():
        rows = []
        for p in read_jsonl(DATA_DIR / "processed" / "products" / f"{src}.jsonl"):
            if p["product_id"] not in norm:
                stats["dropped_not_g3_typed"] += 1
                continue
            if p["product_id"] in review:
                stats["dropped_identity_under_review"] += 1
                continue
            if perm[sid]["third_party_llm"] != "allowed_by_owner_policy":
                stats[f"dropped_permission_{sid}"] += 1
                continue
            rows.append(p)
            keep.add(p["product_id"])
            stats[f"batch_{sid}"] += 1
        write_jsonl(VIEW / "data" / "processed" / "products" / f"{src}.jsonl", rows)
    write_jsonl(VIEW / "data" / "processed" / "facts.jsonl",
                [f for f in read_jsonl(DATA_DIR / "semantic" / "facts_g3.jsonl") if f["product_id"] in keep])
    write_jsonl(VIEW / "data" / "processed" / "normalized_products.jsonl",
                [{"product_id": pid, "canonical_type_id": norm[pid]["g3_type_id"], "family": None} for pid in sorted(keep)])
    write_jsonl(VIEW / "data" / "manifests" / "images.jsonl", [])                          # images are never sent
    return {"permission": perm, "batch": dict(stats), "products": len(keep)}


def text_kb_config(local_config: Path | None) -> dict:
    """The historical text-KB configuration (local file if present, else the template) with G3 output paths."""
    from ..text_kb.pipeline import load_config
    cfg = load_config(local_config if local_config and local_config.exists() else None)
    cfg = json.loads(json.dumps(cfg))
    cfg.setdefault("output", {}).update(root=str(OUT), report_root=str(OUT / "reports"), index_root=str(OUT / "index"))
    return cfg


def historical_rates() -> dict:
    """Round-1 averages from its own ledger and staged documents (tokens per character of request; output per call)."""
    from ..text_kb.extract import load_prompt, user_message
    from ..text_kb.schema import SourceDocument
    from ..text_kb.vocabulary import load_vocab
    led = read_jsonl(PROJECT_ROOT / "data" / "text_knowledge" / "llm" / "usage_ledger.jsonl")
    u = Counter()
    cost = 0.0
    for x in led:
        for k, v in (x.get("usage") or {}).items():
            if isinstance(v, (int, float)):
                u[k] += v
        cost += x.get("cost_usd") or 0.0
    vocab = load_vocab()
    system, _ = load_prompt("v2", vocab)
    docs = [SourceDocument.model_validate(r) for r in read_jsonl(PROJECT_ROOT / "data" / "text_knowledge" / "staging" / "source_documents.jsonl")]
    sel = [d for d in docs if any(f.knowledge_relevant for f in d.fields)]
    chars = sum(len(system) + len(user_message(d)) for d in sel)
    n = len(led)
    return {"calls": n, "input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"], "reasoning_tokens": u["reasoning_tokens"],
            "ledger_cost_usd": round(cost, 2), "docs_with_relevant_fields": len(sel), "request_chars": chars,
            "input_tokens_per_char": u["input_tokens"] / chars if chars else None,
            "output_tokens_per_call": u["output_tokens"] / n if n else None, "cost_per_call_usd": cost / n if n else None,
            "max_output_tokens_per_call": max(((x.get("usage") or {}).get("output_tokens") or 0) for x in led) if led else None}


def estimate(docs: list, hist: dict) -> dict:
    from ..text_kb.extract import load_prompt, user_message
    from ..text_kb.vocabulary import load_vocab
    system, _ = load_prompt("v2", load_vocab())
    sel = [d for d in docs if any(f.knowledge_relevant for f in d.fields)]
    chars = [len(system) + len(user_message(d)) for d in sel]
    inp = sum(chars) * hist["input_tokens_per_char"]
    out = len(sel) * hist["output_tokens_per_call"]
    worst = len(sel) * hist["max_output_tokens_per_call"]
    per_tok = hist["ledger_cost_usd"] / (hist["input_tokens"] + hist["output_tokens"]) if hist["input_tokens"] else None
    return {"calls": len(sel), "input_tokens_est": round(inp), "output_tokens_est": round(out), "output_tokens_upper": worst,
            "cost_usd_est_by_call": round(len(sel) * hist["cost_per_call_usd"], 2),
            "cost_usd_est_by_tokens": round((inp + out) * per_tok, 2) if per_tok else None,
            "cost_usd_upper": round((inp + worst) * per_tok, 2) if per_tok else None,
            "note": "rates from the round-1 qwen4-max ledger (same prompt v2, same model); the provider's current price is not checked"}

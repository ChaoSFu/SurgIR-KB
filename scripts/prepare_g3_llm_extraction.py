#!/usr/bin/env python3
"""Phase 9A: LLM-assisted G3 extraction - permission audit, preparation, mock dry-run, cost estimate (no API call).

    python scripts/prepare_g3_llm_extraction.py permissions
    python scripts/prepare_g3_llm_extraction.py prepare        # read-only view + staged source documents (round-1 pipeline)
    python scripts/prepare_g3_llm_extraction.py dry-run        # mock provider: exercises parsing + source verification
    python scripts/prepare_g3_llm_extraction.py estimate       # calls, tokens and cost from the round-1 qwen4-max ledger
    python scripts/prepare_g3_llm_extraction.py extract --config configs/text_kb.local.yaml --owner-approved "<who, when>"

`extract` is the real qwen4-max run (round-1 pipeline, prompt v2, temperature 0, same schema / cache / validation). It is
refused without --owner-approved and without the API key in the environment variable named by the config; it is never
run by this phase. Outputs: data/kb_extension_g3_llm_v1/ (git-ignored; the rule version kb_v1_extended_g3 is untouched).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.common.core import PROJECT_ROOT, read_jsonl, utc_now, write_json  # noqa: E402
from surgir_kb.kb_extension_g3 import llm_prep as L  # noqa: E402
from surgir_kb.kb_extension_g3.sources import load_registry  # noqa: E402


def mock_responder(system: str, user: str) -> str:
    """Quote the product name field as instrument_type (exercises source verification without any model)."""
    doc = json.loads(user.split("<source_document>\n", 1)[1].rsplit("\n</source_document>", 1)[0])
    f = next((x for x in doc["fields"] if x["label"] == "product_name"), doc["fields"][0])
    return json.dumps({"instrument_type": {"value": f["text"][:60], "supporting_text": f["text"][:60], "field_id": f["field_id"]},
                       "facts": [], "aliases": [], "unknown_attributes": []})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["permissions", "prepare", "dry-run", "estimate", "extract", "compare", "review", "review-import"])
    ap.add_argument("--decisions", default=None, help="review-import: the JSON exported from the review page")
    ap.add_argument("--config", default="configs/text_kb.local.yaml")
    ap.add_argument("--owner-approved", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from surgir_kb.text_kb.pipeline import Paths, stage_extract, stage_prepare
    reg = load_registry()
    cfg = L.text_kb_config(PROJECT_ROOT / a.config)
    if a.step == "permissions":
        print(json.dumps(L.llm_permission(reg), indent=1))
        return 0
    if a.step == "prepare":
        view = L.build_view(reg)
        P = Paths(cfg, PROJECT_ROOT, L.VIEW)
        rep = stage_prepare(cfg, P, L.VIEW)
        write_json(L.LLM_DIR / "prepare_report.json", {"created_at": utc_now(), "view": view, "prepare": rep})
        print(json.dumps({"view": {k: v for k, v in view.items() if k != "permission"}, "prepare": rep}, indent=1))
        return 0
    if a.step == "dry-run":
        dcfg = json.loads(json.dumps(cfg))
        dcfg["llm"] = {**dcfg.get("llm", {}), "provider": "mock", "model_name": "mock", "enabled": True}
        dcfg["output"]["root"] = str(L.LLM_DIR / "dry_run")
        P = Paths(dcfg, PROJECT_ROOT, L.VIEW)
        P.staging.mkdir(parents=True, exist_ok=True)
        src = L.OUT / "staging" / "source_documents.jsonl"
        if not src.exists():
            raise SystemExit("run `prepare` first")
        (P.staging / "source_documents.jsonl").write_text(src.read_text())
        rep = stage_extract(dcfg, P, limit=a.limit, yes=True, responder=mock_responder, log=lambda *x: None)
        recs = read_jsonl(P.staging / "extractions.jsonl")
        out = {"created_at": utc_now(), "provider": "mock (never a release input)", "report": {k: v for k, v in rep.items() if not isinstance(v, (list, dict)) or k in ("by_status",)},
               "records": len(recs), "status": dict(__import__("collections").Counter(r["status"] for r in recs)),
               "accepted_quotes": sum(r.get("n_facts_accepted", 0) for r in recs)}
        write_json(L.LLM_DIR / "dry_run_report.json", out)
        print(json.dumps(out, indent=1))
        return 0
    if a.step == "estimate":
        from surgir_kb.text_kb.schema import SourceDocument
        docs = [SourceDocument.model_validate(r) for r in read_jsonl(L.OUT / "staging" / "source_documents.jsonl")]
        hist = L.historical_rates()
        est = L.estimate(docs, hist)
        write_json(L.LLM_DIR / "cost_estimate.json", {"created_at": utc_now(), "historical": hist, "estimate": est})
        print(json.dumps({"historical": hist, "estimate": est}, indent=1))
        return 0
    if a.step == "compare":
        from surgir_kb.common.core import write_jsonl
        from surgir_kb.kb_extension_g3 import llm_compare
        recs = read_jsonl(L.OUT / "staging" / "extractions.jsonl")
        res = llm_compare.compare(L.OUT / "staging", recs)
        write_json(L.LLM_DIR / "rules_vs_llm.json", {"created_at": utc_now(), **res["summary"]})
        write_jsonl(L.LLM_DIR / "candidate_type_profiles.jsonl",            # local candidate knowledge: never indexed before review
                    [{"type_id": t, "method": m, "attributes": p} for m, prof in res["profiles"].items() for t, p in sorted(prof.items())])
        print(json.dumps(res["summary"], indent=1))
        return 0
    if a.step in ("review", "review-import"):
        from surgir_kb.common.core import load_yaml, write_jsonl
        from surgir_kb.kb_extension_g3 import CONFIG_DIR, DATA_DIR
        from surgir_kb.kb_extension_g3 import llm_compare, llm_review
        recs = read_jsonl(L.OUT / "staging" / "extractions.jsonl")
        ctx = llm_compare.load_context()
        defs = {t["id"]: t for t in load_yaml(CONFIG_DIR / "g3_type_definitions.yaml")["types"]}
        products = {n["product_id"]: n for n in read_jsonl(DATA_DIR / "semantic" / "normalized_products_g3.jsonl")}
        refs = read_jsonl(DATA_DIR / "visual" / "reference_records.jsonl")
        items = llm_review.build_items(recs, read_jsonl(L.OUT / "staging" / "facts_rule.jsonl"), ctx["ptype"], ctx["fam"], defs, products, refs)
        rdir = L.LLM_DIR / "review"                                        # local only (under data/): manufacturer text and images
        if a.step == "review":
            write_jsonl(rdir / "review_items.jsonl", items)
            build = llm_review.render_html(items, llm_review.context_facts(recs, ctx["ptype"]), defs, refs, rdir / "llm_knowledge_review.html")
            print(json.dumps({"build_id": build, "items": len(items), "page": str((rdir / "llm_knowledge_review.html").relative_to(PROJECT_ROOT))}))
            return 0
        if not a.decisions:
            sys.exit("review-import needs --decisions <exported JSON>")
        res = llm_review.import_decisions(json.loads(Path(a.decisions).read_text()), items)
        write_jsonl(rdir / "decisions.jsonl", res["accepted"])
        write_json(rdir / "decisions_import_report.json", {"created_at": utc_now(), "source": Path(a.decisions).name,
                                                           **{k: v for k, v in res.items() if k != "accepted"}, "n_accepted": len(res["accepted"])})
        print(json.dumps({"accepted": len(res["accepted"]), "refused": res["refused"], "undecided": res["n_undecided"]}, ensure_ascii=False))
        return 0
    # ---------------------------------------------------------------- real extraction (owner approval required)
    if not a.owner_approved:
        raise SystemExit("refused: the real qwen4-max extraction needs --owner-approved '<who, when>' (Phase 9A stops before it)")
    key_env = (cfg.get("llm") or {}).get("api_key_env", "TEXT_KB_API_KEY")
    if not os.environ.get(key_env):
        raise SystemExit(f"the API key is read only from ${key_env}; it is not set")
    P = Paths(cfg, PROJECT_ROOT, L.VIEW)
    rep = stage_extract(cfg, P, limit=a.limit, yes=True)
    write_json(L.LLM_DIR / "extract_report.json", {"created_at": utc_now(), "owner_approved": a.owner_approved, "report": rep})
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

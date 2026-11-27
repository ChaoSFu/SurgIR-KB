#!/usr/bin/env python3
"""Build the SurgIR-KB Text Knowledge Base, stage by stage.

  python scripts/build_text_kb.py --config configs/text_kb.example.yaml --stage audit
  python scripts/build_text_kb.py --config configs/text_kb.example.yaml --stage prepare
  python scripts/build_text_kb.py --config configs/text_kb.local.yaml --stage extract --limit 10
  python scripts/build_text_kb.py --config configs/text_kb.local.yaml --stage extract --resume --yes
  python scripts/build_text_kb.py --config configs/text_kb.local.yaml --stage aggregate
  python scripts/build_text_kb.py --config configs/text_kb.local.yaml --stage validate
  python scripts/build_text_kb.py --config configs/text_kb.local.yaml --stage index

Stages write to <output.root>/staging/; only `index` publishes, and only a build that passed validation.
Without an API key every stage except `extract` runs (the knowledge base then contains rule-based facts only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.text_kb import pipeline as pl  # noqa: E402
from surgir_kb.text_kb.llm import BudgetStop, LLMConfigError  # noqa: E402

STAGES = ["audit", "prepare", "extract", "aggregate", "validate", "index"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(pl.DEFAULT_CONFIG))
    ap.add_argument("--stage", required=True, choices=STAGES + ["all"])
    ap.add_argument("--limit", type=int, help="extract: at most N pending products")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--resume", dest="resume", action="store_true", default=True, help="extract: skip products already extracted with the same model/prompt/source (default)")
    g.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--sample", choices=["stratified"], help="extract: representative order (family x manufacturer round-robin) before --limit")
    ap.add_argument("--yes", action="store_true", help="extract: authorise runs above extraction.confirm_threshold products")
    a = ap.parse_args()
    cfg = pl.load_config(Path(a.config))
    P = pl.Paths(cfg)
    stages = STAGES if a.stage == "all" else [a.stage]
    for s in stages:
        print(f"== stage {s}")
        try:
            if s == "audit":
                r = pl.stage_audit(cfg, P)
                r = {"totals": r["totals"], "manufacturers": {k: {x: v[x] for x in ("products", "description_completeness", "structured_spec_completeness",
                                                                                     "products_with_images", "products_with_instrument_type")}
                                                              for k, v in r["manufacturers"].items()}}
            elif s == "prepare":
                r = pl.stage_prepare(cfg, P)
            elif s == "extract":
                r = pl.stage_extract(cfg, P, limit=a.limit, resume=a.resume, yes=a.yes, sample=a.sample)
            elif s == "aggregate":
                r = pl.stage_aggregate(cfg, P)
            elif s == "validate":
                r = pl.stage_validate(cfg, P)
            else:
                r = pl.stage_index(cfg, P)
        except (LLMConfigError, BudgetStop) as e:
            print(f"STOPPED ({type(e).__name__}): {e}", file=sys.stderr)
            if a.stage == "all" and s == "extract":
                print("continuing without LLM extraction (rule-based facts only)", file=sys.stderr)
                continue
            return 2
        except (RuntimeError, FileNotFoundError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(json.dumps(r, indent=1, ensure_ascii=False, default=str)[:4000])
        pl.write_report(P)
        if s == "validate" and not r["passed"]:
            print("validation FAILED - nothing will be published; see reports/text_kb/validation_report.json", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""KB v1 type-text quality audit (multimodal retrieval study, phase 2): record, never overwrite. No GT, no model.

  python scripts/kb_quality_audit_p2.py     # -> docs/kb_quality_review_p2.csv (review list) + reports/kb_quality_p2.json (local)

Checks the R13 / E4-New text inventory of the 94 gallery types (KB v1 type cards, retrieval/multigranular.py) for
  common_variable_disagree  an attribute in common_attributes whose variable_attributes list other values (the type
                            text keeps the common value only, e.g. a needle-holder lock)
  top3_truncation           variant values dropped by the "3 most frequent values" rule
  variants_merged           mutually exclusive values merged into one "x or y" text
  narrow_common_support     a "common" value documented by under half of the type's products (all documenting products
                            agree, but most products say nothing): applicability to the whole type is not established
and how the KB v3 release (read-only) represents the same (type, attribute): its scopes, evidence tiers and conflicts,
plus KB v3 statements that contradict a KB v1 value. Every row is an item for human review in the KB v3 audit; no
knowledge is changed, and nothing is selected by benchmark results.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.retrieval import multigranular as mg  # noqa: E402
from surgir_bench.retrieval import type_text  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

EXCLUSIVE = {"curvature": {"straight", "curved", "angled"}, "jaw_surface": {"smooth", "serrated"}, "tip_profile": {"blunt/blunt", "sharp/sharp", "sharp/blunt"},
             "locking_mechanism": {"ratchet", "none", "locking catch"}, "prong_tip": {"blunt", "sharp"}, "working_end_type": {"blade", "prong"}}


def val(v) -> str:
    return type_text._value({"True": True, "False": False}.get(v, v) if isinstance(v, str) else v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--kb-v3-release", default="data/kb_v3/releases/kb_v3_qwen4max")
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--csv", default="docs/kb_quality_review_p2.csv")
    ap.add_argument("--out", default="reports/kb_quality_p2.json")
    a = ap.parse_args()
    kb = resolve_path(a.kb_root)
    types = sorted({r["type_id"] for r in load_fineg_kb(resolve_path(a.fineg_kb)).reps})
    cards = {c["instrument_type_id"]: c for c in read_jsonl(kb / "data/knowledge_cards/instrument_type_cards.jsonl")}
    rel = kb / a.kb_v3_release
    lm = load_yaml(kb / "configs/text_kb/attributes.yaml")["legacy_map"]
    v3 = defaultdict(list)
    for c in read_jsonl(rel / "claims.jsonl"):
        v3[(f"type:{c['instrument_type_id']}", c["attribute"])].append(c)
    conflicts = {(f"type:{c['instrument_type_id']}", c["attribute"]) for c in read_jsonl(rel / "conflicts.jsonl")}

    def v3_status(t, attr):
        v3a = (lm.get(attr) or {}).get("attribute", attr)
        cl = v3[(t, v3a)]
        if not cl:
            return v3a, "no KB v3 claim"
        by = Counter(f"{c['value']}:{c['polarity']}:{c['scope']}:{c['evidence_tier']}" for c in cl)
        return v3a, ("CONFLICT recorded; " if (t, v3a) in conflicts else "") + "; ".join(f"{k} x{n}" for k, n in sorted(by.items()))

    rows = []
    for t in types:
        c = cards[t]
        inv = {x["attribute"]: x for x in mg.attribute_values(c)}
        common = {}
        for x in c.get("common_attributes") or []:
            if x["attribute"] in type_text.VISUAL_ATTRIBUTES and x["attribute"] not in common:
                common[x["attribute"]] = x
        for x in c.get("variable_attributes") or []:
            at = x["attribute"]
            if at not in type_text.VISUAL_ATTRIBUTES:
                continue
            vals = x.get("values") or {}
            if at in common:
                other = sorted({val(v) for v in vals} - {val(common[at]["value"])})
                if other:
                    rows.append((t, "common_variable_disagree", at, f"text: {val(common[at]['value'])}; variable values {dict(vals)}"))
            elif len(vals) > 3:
                kept = [k for k, _ in sorted(vals.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
                rows.append((t, "top3_truncation", at, f"kept {kept}; dropped {sorted(set(vals) - set(kept))}"))
        for at, x in inv.items():
            vs = {val(v) for v in x["values"]}
            if len(vs & EXCLUSIVE.get(at, set())) > 1:
                rows.append((t, "variants_merged", at, f"text: {' or '.join(val(v) for v in x['values'])}"))
        for at, x in common.items():
            s = x.get("support") or {}
            if s.get("n_products") and s.get("n_with_value") is not None and s["n_with_value"] / s["n_products"] < 0.5:
                rows.append((t, "narrow_common_support", at, f"value {val(x['value'])}: {s['n_with_value']} of {s['n_products']} products, "
                                                             f"{len(s.get('manufacturers') or [])} manufacturer(s)"))
    p2 = resolve_path("retrieval/p2text_dev_v2/knowledge_log.json")
    if p2.exists():
        for d in read_json(p2)["kb_v3"]["differs_from_k1"]:
            if d["contradiction"]:
                rows.append((d["type"], "kb_v3_contradicts_kb_v1", d["attribute"], f"KB v3 {d['kb_v3']}; KB v1 {d['kb_v1']}"))
    out_rows = []
    for t, issue, at, detail in rows:
        v3a, st = v3_status(t, at)
        out_rows.append({"type_id": t, "canonical_name": cards[t]["canonical_name"], "issue": issue, "attribute": at, "detail": detail,
                         "kb_v3_attribute": v3a, "kb_v3_status": st, "action": "review in the KB v3 audit; KB v1 unchanged"})
    path = resolve_path(a.csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    summary = {"created_at": utc_now(), "types": len(types), "rows": len(out_rows), "by_issue": dict(Counter(r["issue"] for r in out_rows)),
               "types_by_issue": {i: len({r["type_id"] for r in out_rows if r["issue"] == i}) for i in sorted({r["issue"] for r in out_rows})},
               "kb_v3_conflict_recorded": sum("CONFLICT" in r["kb_v3_status"] for r in out_rows),
               "kb_v3_variant_or_sku_scope": sum(("variant_specific" in r["kb_v3_status"] or "sku_specific" in r["kb_v3_status"]) for r in out_rows),
               "kb_v3_release": {"path": a.kb_v3_release, "claims_sha256": sha256_file(rel / "claims.jsonl")},
               "common_visual_slots": sum(1 for t in types for x in {y["attribute"]: y for y in cards[t].get("common_attributes") or []
                                                                     if y["attribute"] in type_text.VISUAL_ATTRIBUTES}.values())}
    write_json(resolve_path(a.out), {"summary": summary, "rows": out_rows})
    print(summary)
    print(f"written: {rel_to_bench(path)}, {rel_to_bench(resolve_path(a.out))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

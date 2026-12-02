#!/usr/bin/env python3
"""Audit of the SigLIP2 type texts (multimodal retrieval study, phase 1, step 1). Reads KB v1 only; no images, no GT.

  python scripts/type_text_audit.py                       # -> reports/type_text_audit.{md,json} (local, git-ignored)

For the 94 gallery types: every R13 text (type_text_v1) with its KB v1 source field, the number of texts, the SigLIP2
token count of every lower-cased text (with the end-of-sequence token, as encoded), the share above the model's fixed
length (64) and what truncation would cut, values dropped by the 3-values rule, coverage of name, alias, family and the
four semantic groups (retrieval/multigranular.py), and checks for variant conflicts, repeated semantics and mixed
granularity inside the single mean text embedding of R13. The tokenizer loads from local files only.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, load_yaml, read_jsonl, rel_to_bench, resolve_path, sha256_file, write_json  # noqa: E402
from surgir_bench.retrieval import multigranular as mg  # noqa: E402
from surgir_bench.retrieval import type_text  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

CARDS = "data/knowledge_cards/instrument_type_cards.jsonl"
NAMES = "data/text_knowledge/name_dictionary.jsonl"
# pairs of R13 attributes that describe the same structure twice (checked when both are on one card)
OVERLAPS = [("toothed", "teeth_pattern"), ("jaw_design", "working_end_type"), ("jaw_surface", "toothed"), ("prong_count", "working_end_type"),
            ("serration_pattern", "jaw_surface"), ("serration_extent", "jaw_surface"), ("fenestrated", "jaw_design")]
# values of one attribute that cannot hold on the same instrument (variant conflicts once merged into one 'x or y' text)
EXCLUSIVE = {"curvature": {"straight", "curved", "angled"}, "jaw_surface": {"smooth", "serrated"}, "tip_profile": {"blunt/blunt", "sharp/sharp", "sharp/blunt"},
             "locking_mechanism": {"ratchet", "none", "locking catch"}, "prong_tip": {"blunt", "sharp"}, "working_end_type": {"blade", "prong"}}


def load_tokenizer(cfg: dict):
    from transformers import AutoTokenizer
    src = cfg.get("model_path") or cfg["model_id"]
    kw = {"local_files_only": bool(cfg.get("local_files_only", True))}
    if not cfg.get("model_path"):
        kw.update(revision=cfg.get("model_revision"), cache_dir=cfg.get("cache_dir"))
    return AutoTokenizer.from_pretrained(src, **kw)


def val(v) -> str:
    """type_text._value, with the catalogue strings "True" / "False" read as the booleans they stand for."""
    return type_text._value({"True": True, "False": False}.get(v, v) if isinstance(v, str) else v)


def squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def source_of(x: dict) -> str:
    if x["kind"] == "name":
        return f"{CARDS}: canonical_name" if x.get("_canonical") else f"{NAMES}: verified_aliases"
    if x["kind"] == "family":
        return f"{CARDS}: canonical_name + family_name"
    field = "common_attributes" if x.get("evidence") == "all documenting products agree" else "variable_attributes"
    return f"{CARDS}: {field}.{x['attribute']}"


def audit(cards: list[dict], names: list[dict], types: list[str], tok, max_len: int) -> dict:
    by_card = {c["instrument_type_id"].replace("type.", "type:", 1): c for c in cards}
    r13, _ = type_text.build(cards, names, types)
    mgt, mg_cov = mg.build(cards, names, types)

    def ntok(s):
        return len(tok(s.lower(), padding=False, truncation=False)["input_ids"])

    def cut(s):
        ids = tok(s.lower(), padding=False, truncation=False)["input_ids"]
        return tok.decode(ids[max_len:]) if len(ids) > max_len else ""

    per_type, all_tok, mg_tok = {}, [], []
    alias_owner = {}
    for t in types:
        card = by_card[t]
        rows = []
        for k, x in enumerate(r13[t]):
            x = dict(x, _canonical=(k == 0))
            n = ntok(x["text"])
            all_tok.append(n)
            group = "identity" if x["kind"] in ("name", "family") else mg.ATTRIBUTE_GROUP[x["attribute"]]
            rows.append({"text": x["text"], "kind": x["kind"], "group": group, "attribute": x.get("attribute"), "source": source_of(x),
                         "evidence": x.get("evidence"), "tokens": n, "over_limit": n > max_len, "truncated_part": cut(x["text"])})
        mg_rows = [{"text": x["text"], "group": x["group"], "tokens": ntok(x["text"]),
                    "alternatives": [{"text": a, "tokens": ntok(a)} for a in x.get("alternatives", [])]} for x in mgt[t]]
        mg_tok += [r["tokens"] for r in mg_rows] + [a["tokens"] for r in mg_rows for a in r["alternatives"]]
        dropped = []
        for a in card.get("variable_attributes") or []:
            if a["attribute"] in type_text.VISUAL_ATTRIBUTES and len(a.get("values") or {}) > 3:
                kept = {v for v, _ in sorted(a["values"].items(), key=lambda kv: (-kv[1], kv[0]))[:3]}
                dropped.append({"attribute": a["attribute"], "dropped_values": sorted(set(a["values"]) - kept)})
        attrs = {r["attribute"]: r for r in mg.attribute_values(card)}
        conflicts = []
        for a, r in attrs.items():
            vals = {type_text._value(v) for v in r["values"]}
            excl = vals & EXCLUSIVE.get(a, set())
            if len(excl) > 1:
                conflicts.append({"attribute": a, "values": sorted(vals), "exclusive": sorted(excl)})
        ms_conflicts = []
        for a in card.get("manufacturer_specific_attributes") or []:
            if a["attribute"] in attrs:
                vals = {type_text._value(v) for v in attrs[a["attribute"]]["values"]}
                other = {val(v) for v in a.get("values") or []} - vals
                if other:
                    ms_conflicts.append({"attribute": a["attribute"], "manufacturer": a.get("manufacturer"), "values_not_in_text": sorted(other)})
        common_vs_variable = []
        common = {a["attribute"]: type_text._value(a["value"]) for a in card.get("common_attributes") or [] if a["attribute"] in type_text.VISUAL_ATTRIBUTES}
        for a in card.get("variable_attributes") or []:
            if a["attribute"] in common:
                other = sorted({val(v) for v in a.get("values") or {}} - {common[a["attribute"]]})
                if other:
                    common_vs_variable.append({"attribute": a["attribute"], "text_value": common[a["attribute"]], "variable_values": a.get("values"),
                                               "values_not_in_text": other})
        names_t = [r["text"] for r in rows if r["kind"] == "name"]
        dup_names = [s for s, n in Counter(squash(s) for s in names_t).items() if n > 1]
        overlaps = [f"{a} + {b}" for a, b in OVERLAPS if a in attrs and b in attrs]
        for r in rows:
            if r["kind"] == "name":
                alias_owner.setdefault(squash(r["text"]), set()).add(t)
        groups = Counter(r["group"] for r in rows)
        per_type[t] = {"canonical_name": card["canonical_name"], "family": card.get("family"), "family_name": card.get("family_name"),
                       "review_status": card.get("review_status"), "n_texts": len(rows), "texts": rows, "mg_texts": mg_rows,
                       "coverage": {"name": True, "n_verified_aliases": sum(1 for r in rows if r["kind"] == "name") - 1,
                                    "family": any(r["kind"] == "family" for r in rows),
                                    "groups": {g: groups.get(g, 0) for g in mg.GROUPS},
                                    "attributes": sorted(attrs)},
                       "identity_share_of_mean": round(groups.get("identity", 0) / len(rows), 3),
                       "values_dropped_by_top3_rule": dropped, "variant_conflicts": conflicts,
                       "manufacturer_specific_values_not_in_text": ms_conflicts, "common_and_variable_disagree": common_vs_variable,
                       "repeated_names_after_normalising": dup_names, "overlapping_attributes": overlaps}
    shared_names = {s: sorted(ts) for s, ts in alias_owner.items() if len(ts) > 1}
    morph_profile = Counter(tuple(sorted(r["text"] for r in v["mg_texts"] if r["group"] != "identity")) for v in per_type.values())
    same_profile = {t: morph_profile[tuple(sorted(r["text"] for r in v["mg_texts"] if r["group"] != "identity"))]
                    for t, v in per_type.items() if any(r["group"] != "identity" for r in v["mg_texts"])}
    shares = [v["identity_share_of_mean"] for v in per_type.values()]
    summary = {
        "types": len(types), "texts": len(all_tok),
        "texts_per_type": dict(sorted(Counter(v["n_texts"] for v in per_type.values()).items())),
        "tokens": {"min": min(all_tok), "median": sorted(all_tok)[len(all_tok) // 2], "max": max(all_tok), "max_length": max_len,
                   "over_limit": sum(n > max_len for n in all_tok), "over_limit_share": round(sum(n > max_len for n in all_tok) / len(all_tok), 4),
                   "histogram": dict(sorted(Counter(all_tok).items()))},
        "mg_tokens": {"texts": len(mg_tok), "max": max(mg_tok), "over_limit": sum(n > max_len for n in mg_tok)},
        "truncated_texts": [{"type": t, "text": r["text"], "cut": r["truncated_part"]} for t, v in per_type.items() for r in v["texts"] if r["over_limit"]],
        "coverage": {"name": len(types), "verified_alias": sum(1 for v in per_type.values() if v["coverage"]["n_verified_aliases"]),
                     "family": sum(1 for v in per_type.values() if v["coverage"]["family"]),
                     "groups": {g: sum(1 for v in per_type.values() if v["coverage"]["groups"][g]) for g in mg.GROUPS},
                     "any_morphology": sum(1 for v in per_type.values() if any(v["coverage"]["groups"][g] for g in mg.MORPH_GROUPS)),
                     "group_profiles": dict(Counter("+".join(g for g in mg.MORPH_GROUPS if v["coverage"]["groups"][g]) or "none"
                                                    for v in per_type.values()).most_common()),
                     "attributes": dict(Counter(a for v in per_type.values() for a in v["coverage"]["attributes"]).most_common())},
        "mg_coverage": mg_cov,
        "aggregation": {"r13": "per type: mean of the L2-normalised text embeddings, then L2-normalised again (retrieval_stage3.py: "
                               "T[j] = l2n(E[rows_t].mean(axis=0))); each text embedding is L2-normalised in SigLIP2Encoder.encode_texts",
                        "identity_share_of_mean": {"min": min(shares), "median": sorted(shares)[len(shares) // 2], "max": max(shares),
                                                   "types_identity_only": sum(1 for s in shares if s == 1.0),
                                                   "types_identity_at_least_half": sum(1 for s in shares if s >= 0.5)}},
        "checks": {"types_with_variant_conflicts": sum(1 for v in per_type.values() if v["variant_conflicts"]),
                   "variant_conflicts_by_attribute": dict(Counter(c["attribute"] for v in per_type.values() for c in v["variant_conflicts"])),
                   "types_with_values_dropped_by_top3_rule": sum(1 for v in per_type.values() if v["values_dropped_by_top3_rule"]),
                   "types_where_common_and_variable_disagree": sum(1 for v in per_type.values() if v["common_and_variable_disagree"]),
                   "types_with_manufacturer_specific_values_not_in_text": sum(1 for v in per_type.values() if v["manufacturer_specific_values_not_in_text"]),
                   "types_with_repeated_names": sum(1 for v in per_type.values() if v["repeated_names_after_normalising"]),
                   "names_shared_by_several_types": shared_names,
                   "types_with_overlapping_attributes": sum(1 for v in per_type.values() if v["overlapping_attributes"]),
                   "overlapping_attribute_pairs": dict(Counter(o for v in per_type.values() for o in v["overlapping_attributes"])),
                   "types_sharing_their_morphology_texts_with_another_type": sum(1 for n in same_profile.values() if n > 1),
                   "largest_identical_morphology_profile": max(same_profile.values()) if same_profile else 0}}
    return {"summary": summary, "per_type": per_type}


def markdown(rep: dict) -> str:
    s = rep["summary"]
    L = ["# SigLIP2 type-text audit (KB v1, 94 gallery types)", "",
         "Local file: holds KB-derived text. Not for the public repository.", "",
         f"* texts: {s['texts']}; per type: {s['texts_per_type']}",
         f"* tokens (lower-cased, with EOS): {s['tokens']}",
         f"* multi-granular texts: {s['mg_tokens']}",
         f"* truncated texts: {len(s['truncated_texts'])}",
         f"* coverage: {s['coverage']}", f"* aggregation: {s['aggregation']}", f"* checks: {s['checks']}", ""]
    for t, v in rep["per_type"].items():
        c = v["coverage"]
        L += [f"## {v['canonical_name']} (`{t}`, {v['family_name']})", "",
              f"{v['n_texts']} texts; aliases {c['n_verified_aliases']}; groups {c['groups']}; identity share {v['identity_share_of_mean']}", "",
              "| text | group | tokens | source |", "|---|---|---|---|"]
        L += [f"| {r['text']} | {r['group']} | {r['tokens']} | {r['source']} |" for r in v["texts"]]
        L += ["", "Multi-granular: " + "; ".join(f"[{r['group']}] {r['text']}" for r in v["mg_texts"] if r["group"] != "identity") or "-"]
        for k in ("variant_conflicts", "values_dropped_by_top3_rule", "common_and_variable_disagree", "manufacturer_specific_values_not_in_text",
                  "repeated_names_after_normalising",
                  "overlapping_attributes"):
            if v[k]:
                L.append(f"* {k}: {v[k]}")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--config", default="configs/retrieval_stage3.yaml", help="SigLIP2 settings (tokenizer, text length)")
    ap.add_argument("--siglip2-path", help="local SigLIP2 snapshot (overrides the config)")
    ap.add_argument("--out", default="reports/type_text_audit.md")
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(a.config))["encoders"]["siglip2"]
    if a.siglip2_path:
        cfg["model_path"] = a.siglip2_path
    kb = resolve_path(a.kb_root)
    types = sorted({r["type_id"] for r in load_fineg_kb(resolve_path(a.fineg_kb)).reps})
    rep = audit(read_jsonl(kb / CARDS), read_jsonl(kb / NAMES), types, load_tokenizer(cfg), int(cfg["text_max_length"]))
    rep["inputs"] = {"type_cards_sha256": sha256_file(kb / CARDS), "name_dictionary_sha256": sha256_file(kb / NAMES),
                     "tokenizer": {k: cfg.get(k) for k in ("model_id", "model_revision", "model_path", "text_max_length")}}
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print({k: rep["summary"][k] for k in ("types", "texts", "tokens", "coverage", "checks")})
    print(f"written: {rel_to_bench(out)} (+ .json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

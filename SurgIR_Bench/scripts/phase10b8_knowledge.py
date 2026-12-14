#!/usr/bin/env python3
"""Phase 10B.8 D05 KB check and rule-based failure labels of the focus confusion pairs (docs/phase10b8_protocol.md section 7).
Reads the KB (read only) and the per-split analysis outputs; no model, no image.

  python scripts/phase10b8_knowledge.py     # after phase10b8_analysis.py --split dev and --split test -> reports/phase10b8_knowledge.json
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, utc_now, write_json  # noqa: E402

CONFIG = "configs/phase10b8.yaml"
AN = __import__("phase10b8_analysis")


def kb_check(gt_kb: list[str], cf_kb: list[str], idx: list[dict], pairs: dict, cards: list[dict], reps: list[dict]) -> dict:
    """Type-level knowledge for one (GT evaluation type, confuser evaluation type) pair over their KB member types."""
    by = {}
    for e in idx:
        by.setdefault(e["type_id"], []).append(e)
    diff_attrs, diff_rows = set(), []
    for x in gt_kb:
        for y in cf_kb:
            d = pairs.get(f"{x}|{y}") or pairs.get(f"{y}|{x}") or {}
            for dim, v in d.items():
                for at in v["attributes"]:
                    diff_attrs.add(at["attribute"])
                    diff_rows.append({"dimension": dim, "region": v["region"], "attribute": at["attribute"], "gt_values": at.get(x), "confuser_values": at.get(y)})
    card_diff = set()
    for cd in cards:
        if cd.get("level") != "type_vs_type":
            continue
        ts = set(cd["candidate_type_ids"])
        if ts & set(gt_kb) and ts & set(cf_kb):
            card_diff |= {a["attribute"] for a in cd.get("discriminative_attributes") or [] if a.get("comparison") == "different"}
    comparable = []
    for x in gt_kb:
        for y in cf_kb:
            ax = {e["attribute"]: e for e in by.get(x, [])}
            ay = {e["attribute"]: e for e in by.get(y, [])}
            for at in sorted(set(ax) & set(ay)):
                if set(ax[at]["values"]) != set(ay[at]["values"]):
                    comparable.append({"attribute": at, "gt_values": ax[at]["values"], "confuser_values": ay[at]["values"],
                                       "visually_observable": bool(ax[at]["visually_observable"] and ay[at]["visually_observable"]),
                                       "usable_both": bool(ax[at]["usable"] and ay[at]["usable"]), "region": ax[at]["region"],
                                       "excluded_because": [ax[at]["exclusion"], ay[at]["exclusion"]]})
    conflicts = [{"type": e["type_id"], "attribute": e["attribute"], "scope": e["scope"], "conflict": e["conflict"], "internal_conflict": e["internal_conflict"]}
                 for t in gt_kb + cf_kb for e in by.get(t, []) if e["conflict"] or e["internal_conflict"]]
    usable = {t: sorted({e["attribute"] for e in by.get(t, []) if e["usable"]}) for t in gt_kb + cf_kb}
    refc = {t: Counter(r.get("modality") for r in reps if r["type_id"] == t) for t in gt_kb + cf_kb}
    side = lambda ts: (sum(sum(refc[t].values()) for t in ts), sum(refc[t].get("photo", 0) for t in ts))  # noqa: E731
    (gr, gp), (cr, cp) = side(gt_kb), side(cf_kb)
    return {"differing_attributes": sorted(diff_attrs), "differing_rows": diff_rows, "card_different_attributes": sorted(card_diff),
            "comparable_value_differences": comparable, "variant_conflicts": conflicts, "usable_attributes": usable,
            "references": {"gt": {"images": gr, "photos": gp}, "confuser": {"images": cr, "photos": cp},
                           "per_type": {t: dict(v) for t, v in refc.items()}},
            "min_refs": min(gr, cr), "min_photos": min(gp, cp),
            "differing_observable_non_fine": sorted(a for a in diff_attrs if a not in AN.FINE),
            "differing_fine_only": bool(diff_attrs) and all(a in AN.FINE for a in diff_attrs)}


def main() -> int:
    cfg = load_yaml(resolve_path(CONFIG))
    K = cfg["knowledge"]
    idx = read_jsonl(resolve_path(K["attribute_index"]["path"]))
    pairs = read_json(resolve_path(K["type_pairs"]["path"]))
    cards = read_jsonl(resolve_path(K["discriminative_cards"]["path"]))
    from surgir_bench.retrieval import frozen_r14 as F
    reps = F.load_fineg_kb(resolve_path(F.FINEG_KB)).reps
    out = {"created_at": utc_now(), "retrospective_diagnostic": True, "fine_attributes": sorted(AN.FINE), "pairs": {}}
    for split in ("dev", "test"):
        R = read_json(resolve_path(f"reports/phase10b8_{split}.json"))
        for p in R["d05"]["focus_pairs"]:
            key = f"{p['gt']} -> {p['confuser']}"
            if key not in out["pairs"]:
                kb = kb_check(p["gt_kb_types"], p["confuser_kb_types"], idx, pairs, cards, reps)
                out["pairs"][key] = {"gt": p["gt"], "confuser": p["confuser"], "same_family": p["same_family"], "gt_family": p["gt_family"],
                                     "confuser_family": p["confuser_family"], "predefined": p["predefined"], "kb": kb, "splits": {}}
            kb = out["pairs"][key]["kb"]
            f = {"merged_type_involved": p["gt"].startswith("merged:") or p["confuser"].startswith("merged:"),
                 "differing_attributes": kb["differing_attributes"], "card_different_attributes": kb["card_different_attributes"],
                 "min_refs": kb["min_refs"], "min_photos": kb["min_photos"], "branch_win": p["branch_win"], "f_t02_errors": p["errors"]["C07"]}
            out["pairs"][key]["splits"][split] = {"gt_queries": p["gt_queries"], "unique_images": p["unique_images"], "errors": p["errors"],
                                                  "reverse_errors": p["reverse_errors"], "branch_win": p["branch_win"], "labels": AN.classify_pair(f)}
    lab = {sp: Counter(l for v in out["pairs"].values() if sp in v["splits"] for l in v["splits"][sp]["labels"]) for sp in ("dev", "test")}
    out["label_counts"] = {sp: dict(v) for sp, v in lab.items()}
    out["pairs_with_observable_differences"] = sum(bool(v["kb"]["differing_observable_non_fine"]) for v in out["pairs"].values())
    out["pairs_total"] = len(out["pairs"])
    write_json(resolve_path("reports/phase10b8_knowledge.json"), out)
    print(out["pairs_total"], "pairs;", out["label_counts"], "observable non-fine differences:", out["pairs_with_observable_differences"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

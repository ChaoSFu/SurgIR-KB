"""Evaluation-side diagnostics for retrieval-augmented runs (E3 FineG-RAG). Never used at inference.

GT class -> SurgIR-KB type uses the KB's AUDIT-ONLY label rules (configs/audit/label_rules.yaml, rule-based and
unreviewed; 86 of 95 UFG-SIC classes map to a KB type). KB types are coarser than some UFG-SIC types
(e.g. one 'Westcott Scissors' type for Westcott stitch and tenotomy scissors), so a type hit is a hit at KB granularity.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

from .normalization import Aliases, l2_canonical, l2_match


def gt_class_to_kb_type(gt_rows: list[dict], kb_root: Path) -> dict[str, str | None]:
    src = str(kb_root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from surgir_kb.audit.coverage import _rules, parse_label
    rules = _rules()
    out = {}
    for g in gt_rows:
        if g["class_id"] not in out:
            pl = parse_label({"dataset": "UFG-SIC", "label": g["original_label"], "groups": []}, rules)
            out[g["class_id"]] = (pl.get("mapping") or {}).get("canonical_type_id")
    return out


def _rate(n, d):
    return round(n / d, 4) if d else None


def type_name_forms(desc: dict, al: Aliases) -> set[str]:
    names = [desc.get("canonical_name")] + list(desc.get("aliases") or [])
    return {f for f in (l2_canonical(n, al) for n in names if n) if f}


def name_scores_as_gt(desc: dict, gt_l2: str, al: Aliases) -> bool:
    """Would copying the KB type name (or one of its KB aliases) be scored correct for this GT type?"""
    return any(l2_match(n, None, gt_l2, al) for n in [desc.get("canonical_name")] + list(desc.get("aliases") or []) if n)


def retrieval_diagnostics(rows: list[dict], preds: dict[str, dict], gt: dict[str, dict], kb_root: Path,
                          descriptions: dict[str, dict], al: Aliases) -> dict:
    cmap = gt_class_to_kb_type(list(gt.values()), kb_root)
    out = {"mapping": "GT class -> KB type via SurgIR-KB audit-only label rules (unreviewed)",
           "classes_mappable": sum(1 for v in cmap.values() if v), "classes_total": len(cmap)}
    acc = defaultdict(lambda: [0, 0])
    per_tray = defaultdict(lambda: [0, 0])
    n = dict(mappable=0, g1_hit=0, shown_hit=0, top5_hit=0, valid=0, follow_g1=0, follow_g1_wrong=0, g1_name_ok=0)
    for r in rows:
        rec = preds.get(r["sample_id"]) or {}
        ret = rec.get("retrieval")
        if not ret or not ret.get("groups"):
            continue
        gt_type = cmap.get(r["class_id"])
        g1 = ret["groups"][0]["type_id"]
        shown = [g["type_id"] for g in ret["groups"]]
        top5 = [t["type_id"] for t in ret.get("type_ranking_top5") or []]
        if gt_type:
            n["mappable"] += 1
            hit1, hits = g1 == gt_type, gt_type in shown
            n["g1_hit"] += hit1
            n["shown_hit"] += hits
            n["top5_hit"] += gt_type in top5
            per_tray[r["tray"]][0] += hit1
            per_tray[r["tray"]][1] += 1
            key = "group1_hit" if hit1 else "group1_miss"
            acc[key][0] += bool(r["L2"]["correct"])
            acc[key][1] += 1
        d1 = descriptions.get(g1) or {}
        n["g1_name_ok"] += name_scores_as_gt(d1, r["gt"]["L2"], al)
        if r["valid"]:
            n["valid"] += 1
            pc = r["L2"]["pred_canonical"]
            if pc and pc in type_name_forms(d1, al):
                n["follow_g1"] += 1
                n["follow_g1_wrong"] += not r["L2"]["correct"]
    out.update({
        "samples_with_retrieval": sum(1 for r in rows if (preds.get(r["sample_id"]) or {}).get("retrieval")),
        "type_hit_group1": {"rate": _rate(n["g1_hit"], n["mappable"]), "n": n["g1_hit"], "of_mappable": n["mappable"]},
        "type_hit_any_shown_group": {"rate": _rate(n["shown_hit"], n["mappable"]), "n": n["shown_hit"], "of_mappable": n["mappable"]},
        "type_hit_top5_ranking": {"rate": _rate(n["top5_hit"], n["mappable"]), "n": n["top5_hit"], "of_mappable": n["mappable"]},
        "type_hit_group1_by_tray": {t: {"rate": _rate(a, b), "n": a, "of": b} for t, (a, b) in sorted(per_tray.items())},
        "L2_accuracy_given_group1_hit": {"rate": _rate(*acc["group1_hit"]), "n_correct": acc["group1_hit"][0], "of": acc["group1_hit"][1]},
        "L2_accuracy_given_group1_miss": {"rate": _rate(*acc["group1_miss"]), "n_correct": acc["group1_miss"][0], "of": acc["group1_miss"][1]},
        "prediction_follows_group1_type": {"rate": _rate(n["follow_g1"], n["valid"]), "n": n["follow_g1"], "of_valid": n["valid"],
                                           "of_which_wrong": n["follow_g1_wrong"]},
        "group1_name_would_score_correct": {"rate": _rate(n["g1_name_ok"], len(rows)), "n": n["g1_name_ok"], "of": len(rows),
                                            "note": "copying the retrieved KB type name / alias would be scored L2-correct (aliases frozen)"},
    })
    return out


def retrieval_only_report(retrieval: dict[str, dict], gt: dict[str, dict], kb_root: Path, descriptions: dict[str, dict],
                          al: Aliases, sample_ids: list[str], ks=(1, 3, 5)) -> dict:
    """Retrieval accuracy without any VLM call (top-k image ranking / type ranking vs GT)."""
    cmap = gt_class_to_kb_type(list(gt.values()), kb_root)
    rows = [(sid, gt[sid], retrieval[sid]) for sid in sample_ids if sid in retrieval]
    mappable = [(sid, g, r) for sid, g, r in rows if cmap.get(g["class_id"])]
    res = {"n_samples": len(rows), "n_mappable": len(mappable), "classes_mappable": sum(1 for v in cmap.values() if v)}
    for k in ks:
        hit_img = sum(cmap[g["class_id"]] in [x["type_id"] for x in r["images"][:k]] for _, g, r in mappable)
        hit_type = sum(cmap[g["class_id"]] in [x["type_id"] for x in r["types"][:k]] for _, g, r in mappable)
        res[f"type_hit_in_top{k}_images"] = {"rate": _rate(hit_img, len(mappable)), "n": hit_img}
        res[f"type_hit_in_top{k}_types"] = {"rate": _rate(hit_type, len(mappable)), "n": hit_type}
    name_ok = sum(name_scores_as_gt(descriptions.get(r["images"][0]["type_id"]) or {}, g["L2"], al) for _, g, r in rows)
    res["top1_name_would_score_L2_correct"] = {"rate": _rate(name_ok, len(rows)), "n": name_ok, "of": len(rows)}
    by_tray = defaultdict(lambda: [0, 0])
    for _, g, r in mappable:
        by_tray[g["tray"]][0] += r["images"][0]["type_id"] == cmap[g["class_id"]]
        by_tray[g["tray"]][1] += 1
    res["top1_type_hit_by_tray"] = {t: {"rate": _rate(a, b), "n": a, "of": b} for t, (a, b) in sorted(by_tray.items())}
    from collections import Counter
    res["most_retrieved_top1_types"] = Counter(r["images"][0]["type_id"] for _, _, r in rows).most_common(10)
    return res

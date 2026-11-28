"""Evaluation-side diagnostics for retrieval-augmented runs (E3 FineG-RAG). Never used at inference.

GT class -> SurgIR-KB type uses the KB's AUDIT-ONLY label rules (configs/audit/label_rules.yaml, rule-based and
unreviewed; 86 of 95 UFG-SIC classes map to a KB type). KB types are coarser than some UFG-SIC types
(e.g. one 'Westcott Scissors' type for Westcott stitch and tenotomy scissors), so a type hit is a hit at KB granularity.
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .normalization import Aliases, fold, l1_family, l2_canonical, l2_match

_NUM = re.compile(r"(\d+)\s*[- ]\s*(\d+)\s*/\s*(\d+)|(?<![\d./])(\d+)\s*/\s*(\d+)(?![\d/])|(\d*\.\d+|\d+)")


def numbers(text) -> set[float]:
    """Numbers in a text (mixed fractions 5-1/2, fractions, decimals); single digits are ignored (too generic)."""
    out = set()
    for m in _NUM.finditer(fold(str(text or "")).replace(",", ".")):
        if m.group(1):
            out.add(round(int(m.group(1)) + int(m.group(2)) / int(m.group(3)), 4))
        elif m.group(4):
            if int(m.group(5)):
                out.add(round(int(m.group(4)) / int(m.group(5)), 4))
        else:
            x = float(m.group(6))
            if x >= 10 or "." in m.group(6):
                out.add(round(x, 4))
    return out


def kb_taxonomy(kb_root: Path) -> tuple[dict[str, str], dict[str, str]]:
    """(type_id -> KB family, KB family -> KB group) from the SurgIR-KB taxonomy (configs/taxonomy.yaml)."""
    import yaml
    t = yaml.safe_load(open(kb_root / "configs/taxonomy.yaml", encoding="utf-8"))
    return {f"type:{x['id']}": x.get("family") for x in t["types"]}, {k: v.get("group") for k, v in t["families"].items()}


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
    type_family, fam_group = kb_taxonomy(kb_root)
    out = {"mapping": "GT class -> KB type via SurgIR-KB audit-only label rules (unreviewed)",
           "classes_mappable": sum(1 for v in cmap.values() if v), "classes_total": len(cmap)}
    fam = dict(family=0, group=0, copied_l1=0, l3_num=0, l3_num_ref=0, l3_num_ref_wrong=0)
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
        d1 = descriptions.get(g1) or {}
        fam["copied_l1"] += l1_family(d1.get("family_name"), al) == r["gt"]["L1"]
        if r["valid"]:
            pn = numbers((r.get("prediction") or {}).get("L3"))
            if pn:
                fam["l3_num"] += 1
                ref = set().union(*(numbers(g.get("description")) for g in ret["groups"]))
                if pn & ref:
                    fam["l3_num_ref"] += 1
                    fam["l3_num_ref_wrong"] += not bool(r["L3"].get("strict_any"))
        if gt_type:
            n["mappable"] += 1
            fam["family"] += type_family.get(g1) is not None and type_family.get(g1) == type_family.get(gt_type)
            fam["group"] += fam_group.get(type_family.get(g1)) is not None and fam_group.get(type_family.get(g1)) == fam_group.get(type_family.get(gt_type))
            hit1, hits = g1 == gt_type, gt_type in shown
            n["g1_hit"] += hit1
            n["shown_hit"] += hits
            n["top5_hit"] += gt_type in top5
            per_tray[r["tray"]][0] += hit1
            per_tray[r["tray"]][1] += 1
            key = "group1_hit" if hit1 else "group1_miss"
            acc[key][0] += bool(r["L2"]["correct"])
            acc[key][1] += 1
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
        "kb_family_hit_group1": {"rate": _rate(fam["family"], n["mappable"]), "n": fam["family"], "of_mappable": n["mappable"],
                                 "note": "retrieved type in the same SurgIR-KB taxonomy family as the GT type (e.g. hemostatic_forceps)"},
        "kb_group_hit_group1": {"rate": _rate(fam["group"], n["mappable"]), "n": fam["group"], "of_mappable": n["mappable"],
                                "note": "same SurgIR-KB taxonomy group (forceps / clamps / scissors / retractors ...)"},
        "copied_family_would_score_L1": {"rate": _rate(fam["copied_l1"], len(rows)), "n": fam["copied_l1"], "of": len(rows),
                                         "note": "the retrieved type's KB family name, scored as an L1 answer with the frozen aliases"},
        "L3_numbers_found_in_reference": {"n": fam["l3_num_ref"], "of_valid_with_L3_numbers": fam["l3_num"],
                                          "of_which_L3_not_correct": fam["l3_num_ref_wrong"],
                                          "note": "predicted L3 states a number (>= 10 or decimal / fraction) that occurs in a shown reference description"},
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
    type_family, fam_group = kb_taxonomy(kb_root)
    f1 = sum(type_family.get(r["images"][0]["type_id"]) == type_family.get(cmap[g["class_id"]]) for _, g, r in mappable)
    g1 = sum(fam_group.get(type_family.get(r["images"][0]["type_id"])) == fam_group.get(type_family.get(cmap[g["class_id"]])) for _, g, r in mappable)
    res["kb_family_hit_top1"] = {"rate": _rate(f1, len(mappable)), "n": f1}
    res["kb_group_hit_top1"] = {"rate": _rate(g1, len(mappable)), "n": g1}
    cl1 = sum(l1_family((descriptions.get(r["images"][0]["type_id"]) or {}).get("family_name"), al) == g["L1"] for _, g, r in rows)
    res["top1_family_name_would_score_L1"] = {"rate": _rate(cl1, len(rows)), "n": cl1, "of": len(rows)}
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


def _str_list(v) -> list[str]:
    return [x for x in (v if isinstance(v, list) else [v]) if isinstance(x, str)]


def text_retrieval_diagnostics(rows: list[dict], preds: dict[str, dict], gt: dict[str, dict], kb_root: Path, al: Aliases) -> dict:
    """E2 (text RAG): did the text query find the GT type, did the answer follow the top entry, and did retrieval change
    the model's own first candidate name (from the describe call)? Evaluation only."""
    cmap = gt_class_to_kb_type(list(gt.values()), kb_root)
    type_family, fam_group = kb_taxonomy(kb_root)
    to_kb = lambda t: ("type:" + t.split(".", 1)[1]) if t and t.startswith("type.") else t      # noqa: E731
    c = defaultdict(int)
    acc = defaultdict(lambda: [0, 0])
    sources, reasons = Counter(), Counter()
    for r in rows:
        rec = preds.get(r["sample_id"]) or {}
        ret = rec.get("retrieval")
        if ret is None:
            continue
        c["with_retrieval"] += 1
        desc = rec.get("description") or {}
        c["description_parsed"] += desc.get("parsed") is not None
        docs = ret.get("docs") or []
        c["empty_retrieval"] += not docs
        sources[desc.get("query_source") or "unrecorded"] += 1
        if not docs:
            reasons[ret.get("empty_reason") or "unrecorded"] += 1
        if ret.get("query_mode") == "description":          # does a description-only query still name the model's own candidates?
            names = [x.strip().lower() for x in _str_list((desc.get("parsed") or {}).get("candidate_names")) if len(x.strip()) >= 4]
            q = (ret.get("query") or "").lower()
            c["desc_only"] += 1
            c["desc_names"] += any(n in q for n in names)
        gt_type = cmap.get(r["class_id"])
        t1 = to_kb(docs[0]["instrument_type_id"]) if docs else None
        shown = [to_kb(d["instrument_type_id"]) for d in docs if d.get("instrument_type_id")]
        if gt_type:
            c["mappable"] += 1
            c["hit1"] += t1 == gt_type
            c["hitk"] += gt_type in shown
            c["fam1"] += t1 is not None and type_family.get(t1) is not None and type_family.get(t1) == type_family.get(gt_type)
            c["grp1"] += t1 is not None and fam_group.get(type_family.get(t1)) is not None and \
                fam_group.get(type_family.get(t1)) == fam_group.get(type_family.get(gt_type))
            k = "hit" if gt_type in shown else "miss"
            acc[k][0] += bool(r["L2"]["correct"])
            acc[k][1] += 1
        if r["valid"] and docs:
            c["valid"] += 1
            forms = type_name_forms({"canonical_name": docs[0].get("type_name"), "aliases": docs[0].get("type_aliases")}, al)
            if r["L2"]["pred_canonical"] and r["L2"]["pred_canonical"] in forms:
                c["follow"] += 1
                c["follow_wrong"] += not r["L2"]["correct"]
        cands = (desc.get("parsed") or {}).get("candidate_names") or []
        cands = cands if isinstance(cands, list) else [cands]
        if r["valid"]:
            first_ok = bool(cands) and l2_match(str(cands[0]), None, r["gt"]["L2"], al)
            c["cand_ok"] += first_ok
            c["cand_total"] += 1
            c["rag_fixed"] += (not first_ok) and r["L2"]["correct"]
            c["rag_broke"] += first_ok and not r["L2"]["correct"]
    m = c["mappable"]
    return {
        "mapping": "GT class -> KB type via SurgIR-KB audit-only label rules (unreviewed)",
        "samples_with_retrieval": c["with_retrieval"], "description_json_parsed": c["description_parsed"], "empty_retrieval": c["empty_retrieval"],
        "query_sources": dict(sources), "empty_retrieval_reasons": dict(reasons),
        **({"description_query_names_a_candidate": {"n": c["desc_names"], "of": c["desc_only"],
                                                     "note": "query_mode description: the query contains one of the model's own candidate "
                                                             "names verbatim (case-insensitive; a lower bound) - these samples are not a "
                                                             "clean description-only ablation"}} if c["desc_only"] else {}),
        "type_hit_group1": {"rate": _rate(c["hit1"], m), "n": c["hit1"], "of_mappable": m, "note": "top-1 retrieved text entry has the GT type"},
        "type_hit_any_shown_group": {"rate": _rate(c["hitk"], m), "n": c["hitk"], "of_mappable": m, "note": "GT type among the top-k entries shown"},
        "kb_family_hit_group1": {"rate": _rate(c["fam1"], m), "n": c["fam1"], "of_mappable": m},
        "kb_group_hit_group1": {"rate": _rate(c["grp1"], m), "n": c["grp1"], "of_mappable": m},
        "L2_accuracy_given_group1_hit": {"rate": _rate(*acc["hit"]), "n_correct": acc["hit"][0], "of": acc["hit"][1],
                                         "note": "GT type among the shown entries"},
        "L2_accuracy_given_group1_miss": {"rate": _rate(*acc["miss"]), "n_correct": acc["miss"][0], "of": acc["miss"][1]},
        "prediction_follows_group1_type": {"rate": _rate(c["follow"], c["valid"]), "n": c["follow"], "of_valid": c["valid"],
                                           "of_which_wrong": c["follow_wrong"]},
        "own_first_candidate_L2_correct": {"rate": _rate(c["cand_ok"], c["cand_total"]), "n": c["cand_ok"], "of_valid": c["cand_total"],
                                           "note": "first candidate name of the describe call (before retrieval), scored as L2"},
        "retrieval_fixed_answer": {"n": c["rag_fixed"], "note": "first candidate wrong -> final L2 correct"},
        "retrieval_broke_answer": {"n": c["rag_broke"], "note": "first candidate correct -> final L2 wrong"},
    }


def _p95(xs: list[float]):
    if not xs:
        return None
    s = sorted(xs)
    return round(s[max(0, -(-95 * len(s) // 100) - 1)], 1)


def ad_vrag_diagnostics(rows: list[dict], preds: dict[str, dict], gt: dict[str, dict], kb_root: Path,
                        descriptions: dict[str, dict], al: Aliases) -> dict:
    """E4 AD-VRAG, evaluation side only: the evidence funnel with denominators at every layer
    (mappable -> KB has a reference -> in the candidate pool -> difference card available -> feature observed -> L2 correct),
    trigger / path / fallback counts, observation outcomes, candidate following, calls and latency."""
    from collections import Counter
    cmap = gt_class_to_kb_type(list(gt.values()), kb_root)
    kb_types = set(descriptions)
    paths, fallbacks, obs_status, f, follow = Counter(), Counter(), Counter(), Counter(), Counter()
    acc = defaultdict(lambda: [0, 0])
    calls, lat, agree, l3num = [], [], [0, 0], [0, 0]
    for r in rows:
        rec = preds.get(r["sample_id"]) or {}
        t = rec.get("ad_vrag")
        if not t:
            continue
        f["with_trace"] += 1
        f["triggered"] += bool((t.get("trigger") or {}).get("triggered"))
        paths[t.get("path") or "no_answer_call"] += 1
        if t.get("fallback_reason"):
            fallbacks[t["fallback_reason"]] += 1
        calls.append(int(t.get("n_calls") or 1))
        if rec.get("latency_ms") is not None:
            lat.append(float(rec["latency_ms"]))
        for e in t.get("observations") or []:
            obs_status[e["status"].split(":")[0]] += 1
        pool = [c["type_id"] for c in t.get("pool") or []]
        gt_type, correct = cmap.get(r["class_id"]), bool(r["L2"]["correct"])
        acc[f"path_{t.get('path') or 'no_answer_call'}"][0] += correct
        acc[f"path_{t.get('path') or 'no_answer_call'}"][1] += 1
        if gt_type:
            f["mappable"] += 1
            hit = gt_type in pool
            acc["pool_hit" if hit else "pool_miss"][0] += correct
            acc["pool_hit" if hit else "pool_miss"][1] += 1
            acc["candidate1_hit" if pool[:1] == [gt_type] else "candidate1_miss"][0] += correct
            acc["candidate1_hit" if pool[:1] == [gt_type] else "candidate1_miss"][1] += 1
            if gt_type in kb_types:
                f["kb_has_reference"] += 1
                if hit:
                    f["pool_hit"] += 1
                    ev = [a for a in t.get("evidence_candidates") or [] if gt_type in {c["type_id"] for c in a["candidates"]}]
                    if ev:
                        f["card_available"] += 1
                        obs = {e["attribute"]: e for e in t.get("observations") or []}
                        seen = [a for a in ev if (obs.get(a["attribute"]) or {}).get("status") == "observed"]
                        if seen:
                            f["feature_observed"] += 1
                            f["final_L2_correct"] += correct
                            for a in seen:
                                gv = next(c["values"] for c in a["candidates"] if c["type_id"] == gt_type)
                                agree[1] += 1
                                agree[0] += obs[a["attribute"]]["value"] in gv
        if r["valid"]:
            follow["valid"] += 1
            pc = r["L2"]["pred_canonical"]
            k = next((i for i, tid in enumerate(pool) if pc and pc in type_name_forms(descriptions.get(tid) or {}, al)), None)
            if k is not None:
                follow["any"] += 1
                follow["first"] += k == 0
                follow["wrong"] += not correct
                follow["outside_pool_gt"] += bool(gt_type) and gt_type not in pool
            l3num[1] += 1
            l3num[0] += bool(numbers((r.get("prediction") or {}).get("L3")))
        follow["name_upper_bound"] += any(name_scores_as_gt(descriptions.get(tid) or {}, r["gt"]["L2"], al) for tid in pool)
    layers = ["mappable", "kb_has_reference", "pool_hit", "card_available", "feature_observed", "final_L2_correct"]
    funnel, prev = {"samples": {"n": len(rows)}}, len(rows)
    for k in layers:
        funnel[k] = {"n": f[k], "of_previous": prev, "rate": _rate(f[k], prev)}
        prev = f[k]
    n_obs = sum(obs_status.values())
    return {
        "mapping": "GT class -> KB type via SurgIR-KB audit-only label rules (unreviewed)",
        "samples_with_trace": f["with_trace"],
        "evidence_funnel": funnel,
        "trigger_rate": {"rate": _rate(f["triggered"], f["with_trace"]), "n": f["triggered"], "of": f["with_trace"]},
        "paths": dict(paths), "fallback_reasons": dict(fallbacks),
        "observation_outcomes": {"counts": dict(obs_status), "failure_rate": _rate(n_obs - obs_status.get("observed", 0), n_obs), "of": n_obs},
        "observed_value_matches_gt_type": {"rate": _rate(*agree), "n": agree[0], "of": agree[1],
                                           "note": "observed feature value is one of the GT type's documented values (GT type in the verified pair)"},
        "L2_accuracy_given_pool_hit": {"rate": _rate(*acc["pool_hit"]), "n_correct": acc["pool_hit"][0], "of": acc["pool_hit"][1]},
        "L2_accuracy_given_pool_miss": {"rate": _rate(*acc["pool_miss"]), "n_correct": acc["pool_miss"][0], "of": acc["pool_miss"][1]},
        "L2_accuracy_given_candidate1_hit": {"rate": _rate(*acc["candidate1_hit"]), "n_correct": acc["candidate1_hit"][0], "of": acc["candidate1_hit"][1]},
        "L2_accuracy_given_candidate1_miss": {"rate": _rate(*acc["candidate1_miss"]), "n_correct": acc["candidate1_miss"][0], "of": acc["candidate1_miss"][1]},
        "L2_accuracy_by_path": {k[5:]: {"rate": _rate(*v), "n_correct": v[0], "of": v[1]} for k, v in sorted(acc.items()) if k.startswith("path_")},
        "prediction_follows_a_candidate": {"rate": _rate(follow["any"], follow["valid"]), "n": follow["any"], "of_valid": follow["valid"],
                                           "of_which_candidate1": follow["first"], "of_which_wrong": follow["wrong"],
                                           "of_which_gt_type_not_in_pool": follow["outside_pool_gt"]},
        "pool_name_would_score_correct": {"rate": _rate(follow["name_upper_bound"], len(rows)), "n": follow["name_upper_bound"], "of": len(rows),
                                          "note": "upper bound: some candidate's KB name / alias would be scored L2-correct (aliases frozen)"},
        "L3_with_numbers": {"n": l3num[0], "of_valid": l3num[1],
                            "note": "numbers in the predicted L3; the tray images carry no scale, so sizes have no observable basis"},
        "calls_per_sample": {"mean": round(sum(calls) / len(calls), 3) if calls else None, "two_calls": sum(1 for c in calls if c == 2)},
        "latency_ms": {"mean": round(sum(lat) / len(lat), 1) if lat else None, "p95": _p95(lat)},
    }

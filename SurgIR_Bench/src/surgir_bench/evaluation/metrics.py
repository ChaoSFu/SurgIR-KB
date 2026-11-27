"""Aggregate metrics over scored samples. Every rate is reported with its numerator and denominator.

e2e   : end-to-end - every selected sample; inference / parse failures count as not recognised
valid : only samples with a parsed prediction (status success)
"""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict

from .normalization import REPORT_GROUPS
from .scoring import ERROR_TYPES, attribute_rows


def rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def acc(rows: list[dict], pred, scope=lambda r: True) -> dict:
    base = [r for r in rows if scope(r)]
    val = [r for r in base if r["valid"]]
    n_ok = sum(1 for r in base if pred(r))
    return {"e2e": rate(n_ok, len(base)), "valid": rate(sum(1 for r in val if pred(r)), len(val)),
            "n_correct": n_ok, "n_e2e": len(base), "n_valid": len(val)}


def macro_f1(gold: list[str], pred: list[str]) -> dict:
    labels = sorted(set(gold))
    f1s = []
    for lab in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, pred) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, pred) if g == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {"macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else None, "n_labels": len(labels), "n_samples": len(gold)}


def _pred_label(r: dict, level: str) -> str:
    if not r["valid"]:
        return "__invalid__"
    if level == "L1":
        if r["L1"]["unknown"] or r["L1"]["missing"]:
            return "__unknown__"
        return r["L1"]["pred_family"] or "__other__"
    if level == "L2":
        if r["L2"]["unknown"] or r["L2"]["missing"]:
            return "__unknown__"
        return r["L2"]["pred_vocab"] or "__other__"
    return r["pred_class"] or "__other__"


def core_metrics(rows: list[dict]) -> dict:
    l3s = lambda r: r["l3_evaluable"]                                      # noqa: E731
    return {
        "n_samples": len(rows), "n_valid": sum(r["valid"] for r in rows),
        "L1_accuracy": acc(rows, lambda r: r["L1"]["correct"]),
        "L2_accuracy": acc(rows, lambda r: r["L2"]["correct"]),
        "L3_strict_accuracy": acc(rows, lambda r: bool(r["L3"]["strict"]), l3s),
        "L3_strict_given_L2_correct": acc(rows, lambda r: bool(r["L3"]["strict"]), lambda r: r["l3_evaluable"] and r["L2"]["correct"]),
        "full_identity_accuracy": acc(rows, lambda r: bool(r["identity_correct"]), l3s),
        "hierarchical_exact_match": acc(rows, lambda r: r["hierarchical_exact"]),
    }


def overall_metrics(rows: list[dict]) -> dict:
    n = len(rows)
    m = core_metrics(rows)
    valid = [r for r in rows if r["valid"]]
    st = Counter(r["status"] for r in rows)
    m["status_counts"] = dict(st)
    m["inference_failure_rate"] = {"value": rate(st.get("inference_error", 0) + st.get("missing", 0), n),
                                   "n": st.get("inference_error", 0) + st.get("missing", 0), "of": n}
    responses = [r for r in rows if r["status"] in ("success", "parse_error")]
    m["json_parse_failure_rate"] = {"value": rate(st.get("parse_error", 0), len(responses)), "n": st.get("parse_error", 0),
                                    "of_responses": len(responses), "of_all": n, "value_of_all": rate(st.get("parse_error", 0), n)}
    m["format_noncompliance_rate"] = {"value": rate(sum(1 for r in responses if not r["format_compliant"]), len(responses)),
                                      "n": sum(1 for r in responses if not r["format_compliant"]), "of_responses": len(responses),
                                      "note": "response was not exactly one JSON object (object extracted from surrounding text)"}
    tr = [r for r in responses if r.get("output_truncated")]
    m["output_truncated_rate"] = {"value": rate(len(tr), len(responses)), "n": len(tr), "of_responses": len(responses),
                                  "n_parse_error": sum(1 for r in tr if r["status"] == "parse_error"),
                                  "note": "answer reached the output-token limit (never re-requested)"}
    m["partial_json_rate"] = {"value": rate(sum(1 for r in valid if r.get("parse_status") == "partial"), len(valid)),
                              "n": sum(1 for r in valid if r.get("parse_status") == "partial"), "of_valid": len(valid)}
    for lv in ("L1", "L2", "L3"):
        u = sum(1 for r in valid if r[lv]["unknown"])
        mi = sum(1 for r in valid if r[lv]["missing"])
        m[f"unknown_rate_{lv}"] = {"e2e": rate(u, n), "valid": rate(u, len(valid)), "n_unknown": u, "n_missing_key": mi,
                                   "n_e2e": n, "n_valid": len(valid)}
    m["L1_accuracy_clamps_forceps_merged (diagnostic)"] = acc(rows, lambda r: r["L1"]["correct_merged"])
    m["L2_correct_but_L1_wrong"] = sum(1 for r in valid if r["L2"]["correct"] and not r["L1"]["correct"])
    flagged = [r for r in rows if r["L3"]["strict_any"] is not None]
    m["L3_strict_accuracy_incl_unverified_labels (sensitivity)"] = acc(flagged, lambda r: bool(r["L3"]["strict_any"]))
    m["L3_length_exact_conversion (sensitivity)"] = acc(
        [r for r in rows if r["l3_evaluable"] and r["L3"]["gt_attributes"] and "length_mm" in r["L3"]["gt_attributes"]],
        lambda r: bool(r["L3"]["length_exact"]))
    m["extra_predicted_attribute_rate"] = {"value": rate(sum(1 for r in valid if r["l3_evaluable"] and r["L3"]["extra_predicted"]),
                                                         sum(1 for r in valid if r["l3_evaluable"])),
                                           "note": "valid L3-evaluable samples whose L3 states attributes the GT does not specify (not penalised)"}
    for lv in ("L1", "L2", "class"):
        gold = [r["gt"]["L1"] if lv == "L1" else r["gt"]["L2"] if lv == "L2" else r["class_id"] for r in rows]
        m[f"{lv}_macro_f1"] = macro_f1(gold, [_pred_label(r, lv) for r in rows])
    lat = [r["latency_ms"] for r in rows if r["latency_ms"] is not None and r["status"] != "inference_error"]
    m["latency_ms"] = {"mean": round(statistics.mean(lat), 1) if lat else None, "median": round(statistics.median(lat), 1) if lat else None,
                       "p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1) if lat else None, "n": len(lat)}
    tok = {}
    for k in ("input_tokens", "output_tokens", "reasoning_tokens"):
        vals = [r[k] for r in rows if r[k] is not None]
        tok[k] = {"sum": sum(vals) if vals else None, "mean": round(sum(vals) / len(vals), 1) if vals else None, "n_reported": len(vals)}
    m["token_usage"] = tok
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    m["cost_usd"] = {"sum": round(sum(costs), 4) if costs else None, "n_reported": len(costs), "of": n,
                     "note": None if costs else "cost not reported by the backend (null, not estimated)"}
    m["error_types"] = {k: sum(1 for r in rows if r["error_type"] == k) for k in ERROR_TYPES}
    return m


def attribute_metrics(rows: list[dict]) -> list[dict]:
    per_key = defaultdict(Counter)
    per_group = defaultdict(Counter)
    valid_key = defaultdict(Counter)
    valid_group = defaultdict(Counter)
    for r in rows:
        for k, g, st in attribute_rows(r):
            per_key[k][st] += 1
            per_group[g][st] += 1
            if r["valid"]:
                valid_key[k][st] += 1
                valid_group[g][st] += 1
    out = []
    for g in REPORT_GROUPS:
        c, v = per_group.get(g, Counter()), valid_group.get(g, Counter())
        n = sum(c.values())
        out.append({"level": "group", "attribute": g, "n_e2e": n, "correct": c["correct"], "wrong": c["wrong"], "missing": c["missing"],
                    "accuracy_e2e": rate(c["correct"], n), "n_valid": sum(v.values()), "accuracy_valid": rate(v["correct"], sum(v.values()))})
    for k in sorted(per_key):
        c, v = per_key[k], valid_key[k]
        n = sum(c.values())
        out.append({"level": "attribute", "attribute": k, "n_e2e": n, "correct": c["correct"], "wrong": c["wrong"], "missing": c["missing"],
                    "accuracy_e2e": rate(c["correct"], n), "n_valid": sum(v.values()), "accuracy_valid": rate(v["correct"], sum(v.values()))})
    return out


def grouped(rows: list[dict], key) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    out = []
    for g in sorted(groups, key=str):
        rs = groups[g]
        cm = core_metrics(rs)
        out.append({"group": g, "n": len(rs), "n_valid": cm["n_valid"],
                    **{f"{k}_e2e": v["e2e"] for k, v in cm.items() if isinstance(v, dict)},
                    **{f"{k}_n": v["n_e2e"] for k, v in cm.items() if isinstance(v, dict) and k.startswith("L3")},
                    "unknown_L2": sum(1 for r in rs if r["L2"]["unknown"]),
                    "invalid": sum(1 for r in rs if not r["valid"])})
    return out


def dedup(rows: list[dict]) -> list[dict]:
    """One sample per pair-level duplicate group (byte-identical images in two trays)."""
    return [r for r in rows if not r.get("duplicate_group") or r["duplicate_group"] == r["sample_id"]]

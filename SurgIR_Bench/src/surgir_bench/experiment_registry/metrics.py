"""Metric normalisers: every evaluator family of the project wrote its own key names. These functions map a source
metric block onto registry metric fields. They only copy values that exist; a missing metric stays None.
"""
from __future__ import annotations

from typing import Any


def _num(v: Any) -> float | int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return v
    return None


def put(out: dict[str, Any], field: str, value: Any) -> None:
    v = _num(value)
    if v is not None:
        out[field] = float(v) if field not in INT_FIELDS else int(v)


INT_FIELDS = {"corrected", "corrupted", "net_correction", "n_records", "n_unique_images", "n_unique_image_pairs"}

# flat keys used by the Phase 8 / 10 / HOSPI-3 / G3 evaluators (knowledge_utilization.evaluation)
FLAT = {
    "L1_acc": "l1_accuracy", "L2_acc": "l2_accuracy", "L3_acc": "l3_accuracy", "L1_macro_f1": "l1_macro_f1",
    "L2_macro_f1": "l2_macro_f1", "macro_recall": "macro_recall", "macro_precision": "macro_precision", "MRR": "mrr",
    "R@1": "recall_at_1", "R@3": "recall_at_3", "R@5": "recall_at_5", "R@10": "recall_at_10", "R@20": "recall_at_20",
    "unique_pair_L2_acc": "unique_pair_l2_accuracy", "unique_image_L2_acc": "unique_image_l2_accuracy",
    "L2_acc_unique": "unique_pair_l2_accuracy",
}


def flat(block: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(block, dict):
        return out
    for k, f in FLAT.items():
        if k in block:
            put(out, f, block[k])
    if "n" in block:
        put(out, "n_records", block["n"])
    extra = {}
    for k in ("folder_macro_L2_acc", "n_folders", "knowledge_coverage", "uncovered_error_rate"):
        if _num(block.get(k)) is not None:
            extra[k] = block[k]
    if extra:
        out["extra_metrics"] = extra
    return out


def bp1_level(block: dict[str, Any] | None) -> dict[str, Any]:
    """BP1 / unified evaluator: {L2: {n, accuracy, macro_f1, ...}, L1: {...}}."""
    out: dict[str, Any] = {}
    if not isinstance(block, dict):
        return out
    l2, l1 = block.get("L2") or {}, block.get("L1") or {}
    put(out, "l2_accuracy", l2.get("accuracy"))
    put(out, "l2_macro_f1", l2.get("macro_f1"))
    put(out, "l1_accuracy", l1.get("accuracy"))
    put(out, "l1_macro_f1", l1.get("macro_f1"))
    put(out, "n_records", l2.get("n"))
    extra = {}
    for lvl, b in (("L2", l2), ("L1", l1)):
        if _num(b.get("predicted_outside_labels")) is not None:
            extra[f"{lvl}_predicted_outside_labels"] = b["predicted_outside_labels"]
        if _num(b.get("n_labels")) is not None:
            extra[f"{lvl}_n_labels"] = b["n_labels"]
    if extra:
        out["extra_metrics"] = extra
    return out


def ranking(block: dict[str, Any] | None, prefix: str = "") -> dict[str, Any]:
    """{R@1.., MRR} ranking block (eval_type / kb_type sub-blocks of the unified evaluator)."""
    out: dict[str, Any] = {}
    if not isinstance(block, dict):
        return out
    for k, f in (("R@1", "recall_at_1"), ("R@3", "recall_at_3"), ("R@5", "recall_at_5"), ("R@10", "recall_at_10"),
                 ("R@20", "recall_at_20"), ("MRR", "mrr")):
        if k in block:
            put(out, f, block[k])
    return out


def stage_retrieval(block: dict[str, Any] | None) -> dict[str, Any]:
    """retrieval_stage{1,2,3} / mg / p2 text: {n, recall: {1: .., 5: ..}, macro_recall: {5, 20}, mrr, median_rank}."""
    out: dict[str, Any] = {}
    if not isinstance(block, dict):
        return out
    rec = block.get("recall") or {}
    for k, f in (("1", "recall_at_1"), ("3", "recall_at_3"), ("5", "recall_at_5"), ("10", "recall_at_10"),
                 ("20", "recall_at_20")):
        if k in rec:
            put(out, f, rec[k])
    put(out, "mrr", block.get("mrr"))
    put(out, "n_records", block.get("n"))
    if "recall_at_1" in out:
        out["l2_accuracy"] = out["recall_at_1"]   # top-1 KB type == predicted type (KB-type basis)
    extra = {}
    mr = block.get("macro_recall") or {}
    for k in ("5", "20"):
        if _num(mr.get(k)) is not None:
            extra[f"macro_R@{k}"] = mr[k]
    if _num(block.get("median_rank")) is not None:
        extra["median_rank"] = block["median_rank"]
    if extra:
        out["extra_metrics"] = extra
    return out


def strict_recognition(block: dict[str, Any] | None) -> dict[str, Any]:
    """E4-New / P3 / TV2 / NG strict recognition blocks: {L1, L2, L3, HEM, L2T, gt_in_*, ...}."""
    out: dict[str, Any] = {}
    if not isinstance(block, dict):
        return out
    put(out, "l1_accuracy", block.get("L1"))
    put(out, "l2_accuracy", block.get("L2"))
    put(out, "l3_accuracy", block.get("L3"))
    for k in ("gt_in_candidates", "gt_in_top5", "gt_in_set", "pool_coverage", "final_coverage"):
        if _num(block.get(k)) is not None:
            put(out, "candidate_gt_coverage", block[k])
            break
    n = block.get("n") or block.get("L2_n")
    put(out, "n_records", n)
    extra = {}
    for k in ("HEM", "L2T", "L2_type_level", "L2_given_in", "L2_given_out", "L2_given_gt_in_top5", "L2_given_in_final",
              "answer_in_candidates", "unknown", "invalid", "L3_n", "top1_type_R@1", "top1_strict_L2", "vlm_L2"):
        if _num(block.get(k)) is not None:
            extra[k] = block[k]
    if extra:
        out["extra_metrics"] = extra
    return out


def e_series_overall(overall: dict[str, Any] | None) -> dict[str, Any]:
    """metrics.json 'overall' of the E1-E4 runner (strict evaluator, aliases_v2)."""
    out: dict[str, Any] = {}
    if not isinstance(overall, dict):
        return out

    def val(k):
        b = overall.get(k)
        if isinstance(b, dict):
            for key in ("value", "e2e", "accuracy", "rate"):
                if _num(b.get(key)) is not None:
                    return b[key]
        return _num(b)
    put(out, "l1_accuracy", val("L1_accuracy"))
    put(out, "l2_accuracy", val("L2_accuracy"))
    put(out, "l3_accuracy", val("L3_strict_accuracy"))
    put(out, "n_records", overall.get("n_samples"))
    extra = {}
    for k in ("full_identity_accuracy", "hierarchical_exact_match", "inference_failure_rate"):
        v = val(k)
        if v is not None:
            extra[k] = v
    if extra:
        out["extra_metrics"] = extra
    return out


def merge(*blocks: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    for b in blocks:
        for k, v in b.items():
            if k == "extra_metrics":
                extra.update(v)
            elif v is not None and out.get(k) is None:
                out[k] = v
    if extra:
        out["extra_metrics"] = extra
    return out

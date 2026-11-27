"""Per-sample scoring of one prediction record against its ground truth (frozen rules)."""
from __future__ import annotations

from ..methods.parsing import parse_response
from .normalization import (SIZE_KEYS, Aliases, attribute_group, compare_l3, is_unknown, l1_family, l2_canonical,
                            l2_match, l2_to_vocab, parse_l3)

MERGED_L1 = {"Clamps": "Clamps/Forceps", "Forceps": "Clamps/Forceps"}      # diagnostic only

ERROR_TYPES = ["correct", "invalid_response", "unknown_prediction", "wrong_family", "correct_family_wrong_type",
               "incorrect_curvature", "incorrect_size", "correct_type_wrong_variant", "missing_variant_attribute"]
ERROR_LABELS = {"correct": "Correct", "invalid_response": "Invalid Response", "unknown_prediction": "Unknown Prediction",
                "wrong_family": "Wrong Instrument Family", "correct_family_wrong_type": "Correct Family but Wrong Type",
                "incorrect_curvature": "Incorrect Curvature", "incorrect_size": "Incorrect Size",
                "correct_type_wrong_variant": "Correct Type but Wrong Variant", "missing_variant_attribute": "Missing Variant Attribute"}


def class_signature(gt_rows: list[dict]) -> dict[str, dict]:
    """class_id -> {L2, attributes (parsed GT L3 incl. flagged ones), label} for class-level mapping."""
    out = {}
    for r in gt_rows:
        if r["class_id"] in out:
            continue
        out[r["class_id"]] = {"L2": r["L2"], "attributes": parse_l3(r["L3"])["attributes"] if r["L3"] else {},
                              "parsed": parse_l3(r["L3"]), "label": f"{r['L2']} | {r['L3'] or '-'}"}
    return out


def map_class(pred_l2_vocab: str | None, pred_l3_parsed: dict, classes: dict[str, dict], al: Aliases) -> str | None:
    """Predicted class = the class with the predicted L2 whose (non-empty) GT L3 attributes all match the
    prediction; the most specific match wins; ties -> '__ambiguous__'; L2 matched but no variant -> '__other_variant__'."""
    if not pred_l2_vocab:
        return None
    cands = []
    for cid, c in classes.items():
        if c["L2"] != pred_l2_vocab:
            continue
        if not c["attributes"]:
            cands.append((0, cid))
        elif compare_l3(c["parsed"], pred_l3_parsed, al.l3_policy)["strict"]:
            cands.append((len(c["attributes"]), cid))
    if not cands:
        return "__other_variant__"
    cands.sort(reverse=True)
    if len(cands) > 1 and cands[0][0] == cands[1][0]:
        return "__ambiguous__"
    return cands[0][1]


def output_truncated(rec: dict | None) -> bool:
    """The (final) answer stopped at the output-token limit (local: no EOS within max_new_tokens; API: finish_reason length)."""
    return bool(rec) and ((rec.get("extra") or {}).get("finish_reason") in ("length", "max_tokens"))


def score_sample(gt: dict, rec: dict | None, al: Aliases, classes: dict[str, dict]) -> dict:
    status = rec["status"] if rec else "missing"
    out = {"sample_id": gt["sample_id"], "tray": gt["tray"], "class_id": gt["class_id"], "original_label": gt["original_label"],
           "gt": {"L1": gt["L1"], "L2": gt["L2"], "L3": gt["L3"]}, "variant_status": gt["variant_status"],
           "review_status": gt["review_status"], "l3_evaluable": gt["l3_evaluable"], "duplicate_group": gt.get("duplicate_group"),
           "status": status, "prediction": None, "format_compliant": None,
           "latency_ms": rec.get("latency_ms") if rec else None, "input_tokens": rec.get("input_tokens") if rec else None,
           "output_tokens": rec.get("output_tokens") if rec else None, "reasoning_tokens": rec.get("reasoning_tokens") if rec else None,
           "cost_usd": rec.get("cost_usd") if rec else None,
           "output_truncated": output_truncated(rec)}
    valid = False
    pred = None
    if rec and rec.get("raw_response") is not None and status in ("success", "parse_error"):
        parsed = parse_response(rec["raw_response"])              # re-parse from raw text with the frozen parser
        out["format_compliant"] = parsed["format_compliant"]
        out["parse_status"] = parsed["status"]
        if parsed["status"] in ("ok", "partial"):
            valid, pred = True, parsed["prediction"]
            out["status"] = "success"
        else:
            out["status"] = "parse_error"
    out["valid"] = valid
    out["prediction"] = pred
    p = pred or {}
    # ---- L1
    fam = l1_family(p.get("L1"), al) if valid else None
    l1 = {"pred_family": fam, "unknown": valid and is_unknown(p.get("L1")), "missing": valid and p.get("L1") is None,
          "correct": valid and fam == gt["L1"]}
    l1["correct_merged"] = valid and fam is not None and MERGED_L1.get(fam, fam) == MERGED_L1.get(gt["L1"], gt["L1"])
    # ---- L2
    l2 = {"pred_canonical": l2_canonical(p.get("L2"), al, fam) if valid else None,
          "pred_vocab": l2_to_vocab(p.get("L2"), fam, al) if valid else None,
          "unknown": valid and is_unknown(p.get("L2")), "missing": valid and p.get("L2") is None,
          "correct": valid and l2_match(p.get("L2"), fam, gt["L2"], al)}
    # ---- L3
    gt_l3 = parse_l3(gt["L3"]) if gt["L3"] else None
    pred_l3 = parse_l3(p.get("L3")) if valid else parse_l3(None)
    l3 = {"evaluated": bool(gt["l3_evaluable"]), "gt_attributes": gt_l3["attributes"] if gt_l3 else None,
          "pred_attributes": pred_l3["attributes"], "pred_unparsed": pred_l3["unparsed"],
          "unknown": valid and pred_l3["unknown"], "missing": valid and p.get("L3") is None}
    if gt_l3:
        cmp = compare_l3(gt_l3, pred_l3, al.l3_policy)
        l3.update(per_attribute=cmp["per_attribute"], strict_any=cmp["strict"], wrong=cmp["wrong"], missing_attrs=cmp["missing"],
                  extra_predicted=cmp["extra_predicted"], length_exact=cmp["length_exact"])
        l3["strict"] = cmp["strict"] if gt["l3_evaluable"] else None
    else:
        l3.update(per_attribute={}, strict=None, strict_any=None, wrong=[], missing_attrs=[], extra_predicted=sorted(pred_l3["attributes"]),
                  length_exact=None)
    out.update(L1=l1, L2=l2, L3=l3)
    out["identity_correct"] = (l2["correct"] and bool(l3["strict"])) if gt["l3_evaluable"] else None
    out["hierarchical_exact"] = l1["correct"] and l2["correct"] and (bool(l3["strict"]) if gt["l3_evaluable"] else True)
    out["pred_class"] = map_class(l2["pred_vocab"], pred_l3, classes, al) if valid else None
    out["error_type"], out["error_flags"] = error_type(out)
    return out


def error_type(s: dict) -> tuple[str, list[str]]:
    flags = []
    if not s["valid"]:
        return "invalid_response", ["invalid_response"]
    l1, l2, l3 = s["L1"], s["L2"], s["L3"]
    if l1["unknown"] or l1["missing"]:
        flags.append("unknown_L1")
    elif not l1["correct"]:
        flags.append("wrong_family")
    if l2["unknown"] or l2["missing"]:
        flags.append("unknown_L2")
    elif not l2["correct"]:
        flags.append("wrong_type")
    if l3["evaluated"]:
        if l3["unknown"] or l3["missing"]:
            flags.append("unknown_L3")
        wrong = set(l3["wrong"])
        if "curvature" in wrong:
            flags.append("incorrect_curvature")
        if wrong & SIZE_KEYS:
            flags.append("incorrect_size")
        if wrong - {"curvature"} - SIZE_KEYS:
            flags.append("wrong_other_attribute")
        if l3["missing_attrs"] and not (l3["unknown"] or l3["missing"]):
            flags.append("missing_variant_attribute")
    if "unknown_L1" in flags:
        return "unknown_prediction", flags
    if "wrong_family" in flags:
        return "wrong_family", flags
    if "unknown_L2" in flags:
        return "unknown_prediction", flags
    if "wrong_type" in flags:
        return "correct_family_wrong_type", flags
    if not l3["evaluated"] or l3["strict"]:
        return "correct", flags
    if "unknown_L3" in flags:
        return "unknown_prediction", flags
    for t in ("incorrect_curvature", "incorrect_size"):
        if t in flags:
            return t, flags
    if "wrong_other_attribute" in flags:
        return "correct_type_wrong_variant", flags
    return "missing_variant_attribute", flags


def attribute_rows(s: dict) -> list[tuple[str, str, str]]:
    """(attribute key, report group, correct|wrong|missing) for the L3-evaluable GT attributes of one sample."""
    if not s["L3"]["evaluated"] or not s["L3"]["gt_attributes"]:
        return []
    per = s["L3"]["per_attribute"]
    return [(k, attribute_group(k), per.get(k, "missing")) for k in s["L3"]["gt_attributes"]]

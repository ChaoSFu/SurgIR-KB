"""Read and check the existing three-level answer mapping (build time only).

Inputs (never modified, never completed by an LLM):
  annotations/UFG_SIC_hierarchical_answers.json  - keys: classes[], folder_mapping[] (+ policy metadata)
  annotations/UFG_SIC_folder_answers.csv         - one row per tray/class folder (UTF-8 with BOM)

The JSON `folder_mapping` is the primary source; the CSV must agree with it field by field.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from ..common import read_json, sha256_file

LEVELS = ("L1", "L2", "L3")
_STATUS_FIELDS = ("variant_status", "review_status")


def _norm_l3(v):
    return None if v is None or (isinstance(v, str) and v.strip() == "") else v


def load_annotations(json_path: Path, csv_path: Path | None) -> dict:
    """Returns {"meta", "by_folder": {'<tray_dir>/<folder>': entry}, "classes", "checks"}."""
    raw = read_json(json_path)
    required = {"classes", "folder_mapping"}
    if not isinstance(raw, dict) or not required <= set(raw):
        raise ValueError(f"{json_path}: expected a JSON object with keys {sorted(required)}, got "
                         f"{sorted(raw) if isinstance(raw, dict) else type(raw).__name__}")
    by_folder: dict[str, dict] = {}
    problems: list[dict] = []
    for m in raw["folder_mapping"]:
        key = m["folder"]
        if key in by_folder:
            problems.append({"check": "duplicate_folder_entry", "folder": key})
            continue
        ans = m.get("answer") or {}
        by_folder[key] = {"folder_key": key, "class_id": m["class_id"], "original_label": m["original_label"],
                          "answer": {"L1": ans.get("L1"), "L2": ans.get("L2"), "L3": _norm_l3(ans.get("L3"))},
                          "variant_status": m.get("variant_status"), "review_status": m.get("review_status"),
                          "notes": m.get("notes") or ""}
    classes = {c["class_id"]: c for c in raw["classes"]}

    checks: dict = {"json_sha256": sha256_file(json_path), "json_version": raw.get("version"),
                    "label_policy": raw.get("label_policy"), "n_classes": len(classes), "n_folder_entries": len(by_folder)}

    # 1) CSV must agree with the JSON folder mapping
    if csv_path is not None and Path(csv_path).exists():
        checks["csv_sha256"] = sha256_file(csv_path)
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        csv_keys = {r["folder"] for r in rows}
        mism = []
        for r in rows:
            e = by_folder.get(r["folder"])
            if e is None:
                mism.append({"folder": r["folder"], "field": "*", "issue": "in CSV but not in JSON"})
                continue
            for fld in ("class_id", "original_label", *_STATUS_FIELDS):
                if (r.get(fld) or "") != (e[fld] or ""):
                    mism.append({"folder": r["folder"], "field": fld, "csv": r.get(fld), "json": e[fld]})
            for lv in LEVELS:
                if _norm_l3(r.get(lv)) != e["answer"][lv]:
                    mism.append({"folder": r["folder"], "field": lv, "csv": r.get(lv), "json": e["answer"][lv]})
        for k in sorted(set(by_folder) - csv_keys):
            mism.append({"folder": k, "field": "*", "issue": "in JSON but not in CSV"})
        checks["csv_rows"] = len(rows)
        checks["csv_json_mismatches"] = mism
    else:
        checks["csv_sha256"] = None
        checks["csv_json_mismatches"] = None

    # 2) the same class_id must carry the same answer in every tray
    per_class = defaultdict(set)
    for e in by_folder.values():
        per_class[e["class_id"]].add((e["answer"]["L1"], e["answer"]["L2"], e["answer"]["L3"], e["variant_status"], e["review_status"]))
    checks["inconsistent_class_answers"] = [{"class_id": c, "answers": sorted(map(list, v), key=str)} for c, v in per_class.items() if len(v) > 1]
    for cid, c in classes.items():
        a = c.get("answer") or {}
        folder_answers = per_class.get(cid)
        if folder_answers and (a.get("L1"), a.get("L2"), _norm_l3(a.get("L3"))) not in {x[:3] for x in folder_answers}:
            problems.append({"check": "classes_vs_folder_mapping", "class_id": cid})

    # 3) hierarchy: each L2 must sit under exactly one L1
    l2_parents = defaultdict(set)
    for e in by_folder.values():
        l2_parents[e["answer"]["L2"]].add(e["answer"]["L1"])
    checks["l2_with_multiple_l1"] = {k: sorted(v) for k, v in l2_parents.items() if len(v) > 1}

    # 4) indistinguishable classes: different class_ids with an identical normalized answer
    by_answer = defaultdict(set)
    for e in by_folder.values():
        by_answer[(e["answer"]["L1"], e["answer"]["L2"], e["answer"]["L3"])].add(e["class_id"])
    checks["identical_answers_for_different_classes"] = [
        {"answer": {"L1": k[0], "L2": k[1], "L3": k[2]}, "class_ids": sorted(v)} for k, v in by_answer.items() if len(v) > 1]
    # L2 types that have both a variant-less class and variant-specific classes (L3 null vs specified)
    l3_kinds = defaultdict(set)
    for e in by_folder.values():
        l3_kinds[e["answer"]["L2"]].add(e["answer"]["L3"] is None)
    checks["l2_with_null_and_specified_l3"] = sorted(k for k, v in l3_kinds.items() if v == {True, False})
    checks["problems"] = problems
    return {"meta": {k: raw.get(k) for k in raw if k not in ("classes", "folder_mapping")},
            "by_folder": by_folder, "classes": classes, "checks": checks}


def l3_evaluable(entry: dict) -> bool:
    """Strict L3 is scored only for explicit, non-flagged variants (label_policy: adjudicate flagged rows first)."""
    return (entry.get("answer", {}).get("L3") is not None and entry.get("variant_status") == "specified"
            and entry.get("review_status") == "draft_normalized")

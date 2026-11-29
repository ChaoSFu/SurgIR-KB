"""Benchmark splits for the retrieval experiments (benchmark construction side; reads ground truth, never used by inference).

A class is *eligible* when retrieval can answer it at all:
  1. its tray is selected (e.g. major + minor; the eye tray is outside the catalogue scope of the KB);
  2. the GT class maps to a SurgIR-KB type (audit label rules);
  3. that type has FineG reference images (the candidate pool of E3 / E4 can contain it);
  4. the KB name or an alias of the type is scored L2-correct for the GT class with the frozen alias dictionary
     (copying the retrieved correct type must be able to count as correct).

Eligible samples are split into dev and test inside every class. The unit is the image pair: samples of one
duplicate group (byte-identical images kept in both trays) always go to the same side. Samples that were already
inspected on an earlier dev split are forced into dev; the remaining dev units of a class are drawn with a seeded,
class-specific shuffle up to `dev_units_per_class`. Everything else is test.
"""
from __future__ import annotations

import random
from collections import defaultdict

REASONS = ("tray_not_selected", "no_kb_type", "type_without_reference_images", "kb_name_not_scored_as_gt")


def unit_of(row: dict) -> str:
    return row.get("duplicate_group") or row["sample_id"]


def class_eligibility(gt_rows: list[dict], trays: list[str], cmap: dict[str, str | None], n_refs: dict[str, int],
                      name_ok) -> dict[str, dict]:
    """-> {class_id: {status: eligible | <reason>, kb_type, n_refs, ...}}; `name_ok(kb_type, gt_l2)` -> bool."""
    out: dict[str, dict] = {}
    for g in gt_rows:
        c = out.get(g["class_id"])
        if c is None:
            t = cmap.get(g["class_id"])
            c = out[g["class_id"]] = {"class_id": g["class_id"], "original_label": g["original_label"], "L1": g["L1"], "L2": g["L2"],
                                      "kb_type": t, "n_refs": n_refs.get(t, 0) if t else 0, "trays": set(), "n_samples": 0}
            if not t:
                c["status"] = "no_kb_type"
            elif not c["n_refs"]:
                c["status"] = "type_without_reference_images"
            elif not name_ok(t, g["L2"]):
                c["status"] = "kb_name_not_scored_as_gt"
            else:
                c["status"] = "eligible"
        c["trays"].add(g["tray"])
        c["n_samples"] += 1
    for c in out.values():
        if c["status"] == "eligible" and not (c["trays"] & set(trays)):
            c["status"] = "tray_not_selected"
    return out


def make_split(gt_rows: list[dict], eligible: set[str], trays: list[str], forced_dev: set[str], dev_units_per_class: int,
               seed: int) -> tuple[list[str], list[str], dict[str, dict]]:
    """-> (dev sample ids, test sample ids, per-class assignment). Both id lists are sorted (benchmark order)."""
    pool = [g for g in gt_rows if g["class_id"] in eligible and g["tray"] in set(trays)]
    units: dict[str, list[dict]] = defaultdict(list)
    for g in pool:
        units[unit_of(g)].append(g)
    unit_class = {}
    for u, rows in units.items():
        classes = {r["class_id"] for r in rows}
        if len(classes) != 1:
            raise ValueError(f"duplicate group {u} spans several classes: {sorted(classes)}")
        unit_class[u] = classes.pop()
    by_class: dict[str, list[str]] = defaultdict(list)
    for u in sorted(units):
        by_class[unit_class[u]].append(u)
    forced_units = {unit_of(g) for g in pool if g["sample_id"] in forced_dev}
    dev_units, info = set(), {}
    for cid, us in sorted(by_class.items()):
        forced = [u for u in us if u in forced_units]
        rest = [u for u in us if u not in forced_units]
        random.Random(f"{seed}:{cid}").shuffle(rest)
        take = forced + rest[:max(0, dev_units_per_class - len(forced))]
        if len(take) >= len(us):                       # always leave test units for every class
            take = take[:max(0, len(us) - 1)]
        dev_units.update(take)
        info[cid] = {"units": len(us), "dev_units": len(take), "forced_dev_units": len(forced),
                     "dev_samples": sum(len(units[u]) for u in take), "test_samples": sum(len(units[u]) for u in us if u not in take)}
    dev = sorted(g["sample_id"] for g in pool if unit_of(g) in dev_units)
    test = sorted(g["sample_id"] for g in pool if unit_of(g) not in dev_units)
    return dev, test, info

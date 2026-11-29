"""Retrieval dev / test splits: class eligibility and the within-class split by image pair (offline, synthetic rows)."""
from __future__ import annotations

import pytest

from surgir_bench.dataset.splits import class_eligibility, make_split, unit_of


def _rows():
    rows = []
    def add(cid, tray, n, l2, dup_from=None):
        for i in range(n):
            sid = f"{tray}_{cid}_{i:02d}"
            rows.append({"sample_id": sid, "class_id": cid, "original_label": cid.upper(), "L1": "X", "L2": l2, "tray": tray,
                         "duplicate_group": None if dup_from is None else f"major_{cid}_{i:02d}"})
    add("a", "major", 10, "Kelly Clamp")
    add("a", "minor", 10, "Kelly Clamp", dup_from="major")       # byte-identical copies of the major images
    for r in rows:
        if r["class_id"] == "a" and r["tray"] == "major":
            r["duplicate_group"] = r["sample_id"]
    add("b", "minor", 10, "Senn Retractor")
    add("c", "minor", 10, "Vein Retractor")                       # no KB type
    add("d", "minor", 10, "Army-Navy Retractor")                  # type without reference images
    add("e", "major", 10, "Edna Clamp")                           # KB name not scored as GT
    add("f", "eye", 10, "Sinskey Hook")                           # eligible type, tray not selected
    add("g", "minor", 2, "Mayo Scissors")                         # tiny class
    return rows


CMAP = {"a": "type:kelly", "b": "type:senn", "c": None, "d": "type:army_navy", "e": "type:towel", "f": "type:sinskey", "g": "type:mayo"}
REFS = {"type:kelly": 5, "type:senn": 5, "type:towel": 5, "type:sinskey": 2, "type:mayo": 5}


def test_class_eligibility_reasons():
    cls = class_eligibility(_rows(), ["major", "minor"], CMAP, REFS, lambda t, l2: t != "type:towel")
    st = {k: v["status"] for k, v in cls.items()}
    assert st == {"a": "eligible", "b": "eligible", "c": "no_kb_type", "d": "type_without_reference_images",
                  "e": "kb_name_not_scored_as_gt", "f": "tray_not_selected", "g": "eligible"}
    assert cls["a"]["trays"] == {"major", "minor"} and cls["a"]["n_samples"] == 20


def test_split_keeps_duplicate_pairs_together_and_forces_inspected_samples():
    rows = _rows()
    forced = {"minor_a_03", "eye_f_00"}                            # an inspected minor copy, and an ineligible sample
    dev, test, info = make_split(rows, {"a", "b", "g"}, ["major", "minor"], forced, 2, seed=42)
    by = {r["sample_id"]: r for r in rows}
    assert not set(dev) & set(test) and dev == sorted(dev) and test == sorted(test)
    assert len(dev) + len(test) == 20 + 10 + 2
    side = {}
    for s in dev + test:
        u = unit_of(by[s])
        assert side.setdefault(u, s in dev) == (s in dev)          # both copies of a pair on the same side
    assert {"major_a_03", "minor_a_03"} <= set(dev) and "eye_f_00" not in dev + test
    assert info["a"] == {"units": 10, "dev_units": 2, "forced_dev_units": 1, "dev_samples": 4, "test_samples": 16}
    assert info["b"]["dev_units"] == 2 and info["g"]["dev_units"] == 1 and info["g"]["test_samples"] == 1   # a test unit is always left
    assert make_split(rows, {"a", "b", "g"}, ["major", "minor"], forced, 2, seed=42) == (dev, test, info)    # deterministic
    assert make_split(rows, {"a", "b", "g"}, ["major", "minor"], forced, 2, seed=7)[0] != dev


def test_split_refuses_a_duplicate_group_across_classes():
    rows = _rows()
    next(r for r in rows if r["class_id"] == "b")["duplicate_group"] = "major_a_00"
    with pytest.raises(ValueError, match="spans several classes"):
        make_split(rows, {"a", "b"}, ["major", "minor"], set(), 2, seed=0)
